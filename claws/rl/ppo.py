"""PPO on the WM state S, trained inside the world model (--env wm; conditional models receive hardware inputs from ALE) or in
ALE (--env ale, the control). Evaluation of the saved agent always plays full games in ALE (evaluate.py).

CleanRL's Atari PPO settings (clip 0.1, entropy 0.01, value 0.5, lr 2.5e-4 annealed, gamma 0.99, GAE 0.95, 4 epochs,
grad norm 0.5, rewards clipped to their sign, a lost life ends the learning episode), with many more environments
(the WM runs batched on the GPU). The observation is S itself: closed under the dynamics, so no frame stack.
Encoder per byte: a learned embedding of (position, value), its 8 bits and value / 255; then an MLP.

  python -m claws.rl.ppo --game upndown --env wm --steps 10000000 --device cuda:0 --out runs/upndown

--obs pixels: the observation is the usual stacked 84 x 84 grayscale frames instead (pixels.py; in the WM drawn by
the game's renderer from the WM's state) and the agent is CleanRL's Nature CNN; everything else is unchanged.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from claws.rl.kenv import KWMEnv, takes_k
from claws.rl.wm_env import ALEEnv, WMEnv


def layer(m, std=np.sqrt(2), bias=0.):
    nn.init.orthogonal_(m.weight, std)
    nn.init.constant_(m.bias, bias)
    return m


class Agent(nn.Module):
    def __init__(self, width, actions, emb=16, hidden=512):
        super().__init__()
        self.width, self.actions = width, actions
        self.embed = nn.Embedding(width * 256, emb)
        self.register_buffer('offset', torch.arange(width) * 256, persistent=False)
        self.register_buffer('bits', 2 ** torch.arange(8), persistent=False)
        self.body = nn.Sequential(layer(nn.Linear(width * (emb + 9), hidden)), nn.ReLU(),
                                  layer(nn.Linear(hidden, hidden)), nn.ReLU())
        self.actor = layer(nn.Linear(hidden, actions), std=.01)
        self.critic = layer(nn.Linear(hidden, 1), std=1.)

    def features(self, s):
        s = s.long()
        bits = ((s[..., None] & self.bits) > 0).float()
        x = torch.cat([self.embed(s + self.offset), bits, s[..., None].float() / 255], -1)
        return self.body(x.flatten(1))

    def value(self, s):
        return self.critic(self.features(s)).squeeze(-1)

    def act_value(self, s, a=None):
        h = self.features(s)
        dist = torch.distributions.Categorical(logits=self.actor(h))
        if a is None:
            a = dist.sample()
        return a, dist.log_prob(a), dist.entropy(), self.critic(h).squeeze(-1)

    @torch.no_grad()
    def act(self, s):
        return torch.distributions.Categorical(logits=self.actor(self.features(s))).sample()


class PixelAgent(Agent):
    """CleanRL's Atari CNN on 4 stacked 84 x 84 frames (uint8)."""

    def __init__(self, actions, hidden=512):
        nn.Module.__init__(self)
        self.actions = actions
        self.body = nn.Sequential(layer(nn.Conv2d(4, 32, 8, stride=4)), nn.ReLU(), layer(nn.Conv2d(32, 64, 4, stride=2)),
                                  nn.ReLU(), layer(nn.Conv2d(64, 64, 3, stride=1)), nn.ReLU(), nn.Flatten(),
                                  layer(nn.Linear(64 * 7 * 7, hidden)), nn.ReLU())
        self.actor = layer(nn.Linear(hidden, actions), std=.01)
        self.critic = layer(nn.Linear(hidden, 1), std=1.)

    def features(self, s):
        return self.body(s.float() / 255)


def load_agent(path, device):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    agent = (PixelAgent(ck['actions']) if ck.get('obs') == 'pixels' else Agent(ck['width'], ck['actions'])).to(device)
    agent.load_state_dict(ck['model'])
    return agent.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--game', required=True)
    ap.add_argument('--env', choices=('wm', 'ale'), required=True)
    ap.add_argument('--obs', choices=('state', 'pixels'), default='state')
    ap.add_argument('--steps', type=int, default=10_000_000, help='agent steps (4 frames each)')
    ap.add_argument('--envs', type=int, default=512)
    ap.add_argument('--rollout', type=int, default=64)
    ap.add_argument('--minibatches', type=int, default=8)
    ap.add_argument('--epochs', type=int, default=4)
    ap.add_argument('--lr', type=float, default=2.5e-4)
    ap.add_argument('--gamma', type=float, default=.99)
    ap.add_argument('--lam', type=float, default=.95)
    ap.add_argument('--clip', type=float, default=.1)
    ap.add_argument('--ent', type=float, default=.01)
    ap.add_argument('--vf', type=float, default=.5)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--workers', type=int, default=32, help='ALE processes for the emulator or conditional inputs')
    ap.add_argument('--save-every', type=int, default=1_000_000)
    ap.add_argument('--wandb', default='disabled', choices=('online', 'offline', 'disabled'))
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    batch = a.envs * a.rollout
    if min(a.envs, a.workers, a.rollout, a.epochs, a.minibatches) < 1 or a.steps < batch:
        ap.error('Use positive counts and at least one complete rollout (--steps >= --envs * --rollout)')
    if batch % a.minibatches or batch // a.minibatches < 2:
        ap.error('Split each rollout into equal minibatches of at least two samples')
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device(a.device)
    if a.obs == 'pixels':
        from claws.rl.pixels import PixelALEEnv, PixelWMEnv
        if a.env == 'wm' and takes_k(a.game):
            ap.error(f'{a.game}: pixel observations are supported for autonomous world models only')
        env = (PixelWMEnv(a.game, a.envs, device, a.seed) if a.env == 'wm'
               else PixelALEEnv(a.game, a.envs, device, a.seed, workers=a.workers))
        torch.manual_seed(a.seed)  # loading a WM (world_model.build) reseeds torch with the WM's training seed
        agent = PixelAgent(env.num_actions).to(device)
    else:
        Wm = (lambda *x: KWMEnv(*x, workers=a.workers)) if takes_k(a.game) else WMEnv
        env = (Wm(a.game, a.envs, device, a.seed) if a.env == 'wm'
               else ALEEnv(a.game, a.envs, device, a.seed, workers=a.workers))
        torch.manual_seed(a.seed)  # loading a WM (world_model.build) reseeds torch with the WM's training seed
        agent = Agent(env.width, env.num_actions).to(device)
    opt = torch.optim.Adam(agent.parameters(), lr=a.lr, eps=1e-5)
    px = '-pixels' if a.obs == 'pixels' else ''
    name = f'ppo{px}-{a.env}-{a.game}-s{a.seed}-n{a.envs}x{a.rollout}-{a.steps // 1_000_000}M'
    run = None
    if a.wandb != 'disabled':
        import wandb
        run = wandb.init(project='claws', group=f'ppo-in-wm{px}', name=name, mode=a.wandb,
                         config=dict(vars(a), out=str(a.out)), dir=str(a.out))
    (a.out / 'config.json').write_text(json.dumps(dict(vars(a), out=str(a.out), wandb=run.url if run else None),
                                                  indent=1))
    T, N = a.rollout, a.envs
    obs = torch.zeros((T, N) + getattr(env, 'obs_shape', (env.width,)), dtype=torch.uint8, device=device)
    acts = torch.zeros(T, N, dtype=torch.long, device=device)
    logp = torch.zeros(T, N, device=device)
    rews = torch.zeros(T, N, device=device)
    dones = torch.zeros(T, N, device=device)
    vals = torch.zeros(T, N, device=device)
    s = env.reset().clone()
    done = torch.zeros(N, device=device)
    updates = a.steps // (T * N)
    episodes, t0, step = [], time.time(), 0
    log = open(a.out / 'episodes.jsonl', 'a')
    next_save = a.save_every
    for u in range(updates):
        for g in opt.param_groups:
            g['lr'] = a.lr * (1 - u / updates)
        for t in range(T):
            obs[t], dones[t] = s, done
            with torch.no_grad():
                act, lp, _, v = agent.act_value(s)
            acts[t], logp[t], vals[t] = act, lp, v
            s, r, d, end, finished = env.step(act)
            s = s.clone()
            rews[t], done = torch.sign(r), d.float()
            for i, ret, n in finished:
                episodes.append(ret)
                log.write(json.dumps(dict(step=step + (t + 1) * N, ret=ret, len=n)) + '\n')
        step += T * N
        with torch.no_grad():
            nv = agent.value(s)
            adv = torch.zeros_like(rews)
            last = 0
            for t in reversed(range(T)):
                nonterm = 1 - (done if t == T - 1 else dones[t + 1])
                nextv = nv if t == T - 1 else vals[t + 1]
                delta = rews[t] + a.gamma * nextv * nonterm - vals[t]
                adv[t] = last = delta + a.gamma * a.lam * nonterm * last
            ret_ = adv + vals
        b_obs, b_act, b_logp = obs.flatten(0, 1), acts.flatten(), logp.flatten()
        b_adv, b_ret, b_val = adv.flatten(), ret_.flatten(), vals.flatten()
        mb = T * N // a.minibatches
        stats = []
        for _ in range(a.epochs):
            perm = torch.randperm(T * N, device=device)
            for k in range(a.minibatches):
                j = perm[k * mb:(k + 1) * mb]
                _, nlp, ent, nv_ = agent.act_value(b_obs[j], b_act[j])
                ratio = (nlp - b_logp[j]).exp()
                ad = b_adv[j]
                ad = (ad - ad.mean()) / (ad.std() + 1e-8)
                pg = torch.max(-ad * ratio, -ad * ratio.clamp(1 - a.clip, 1 + a.clip)).mean()
                vc = b_val[j] + (nv_ - b_val[j]).clamp(-a.clip, a.clip)
                vl = .5 * torch.max((nv_ - b_ret[j]) ** 2, (vc - b_ret[j]) ** 2).mean()
                loss = pg - a.ent * ent.mean() + a.vf * vl
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), .5)
                opt.step()
                stats.append((pg.item(), vl.item(), ent.mean().item(),
                              ((ratio - 1).abs() > a.clip).float().mean().item()))
        pg, vl, en, cf = np.mean(stats, 0)
        recent = episodes[-100:]
        sps = step / (time.time() - t0)
        if run is not None:
            run.log(dict(step=step, return_mean=np.mean(recent) if recent else None, episodes=len(episodes),
                         pg_loss=pg, v_loss=vl, entropy=en, clipfrac=cf, sps=sps, lr=opt.param_groups[0]['lr']),
                    step=step)
        if u % 10 == 0:
            score = f'{np.mean(recent):8.1f}' if recent else 'pending'
            print(f'{step:>10d} return {score} ({len(episodes)} eps) '
                  f'ent {en:.2f} {sps:.0f} steps/s', flush=True)
        if step >= next_save or u == updates - 1:
            ck = dict(model=agent.state_dict(), width=env.width, actions=env.num_actions, game=a.game,
                      env=a.env, obs=a.obs, step=step, args=vars(a) | dict(out=str(a.out)))
            torch.save(ck, a.out / f'agent_{step // 1_000_000:03d}M.pt' if u < updates - 1 else a.out / 'agent.pt')
            next_save += a.save_every
    log.close()
    if hasattr(env, 'close'):
        env.close()
    if run is not None:
        run.finish()


if __name__ == '__main__':
    main()
