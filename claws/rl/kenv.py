"""The world model of a game whose WM also reads per-frame hardware values k, as a batched environment.

Five of the games here (Alien, H.E.R.O., Krull, Kung-Fu Master, Q*bert) have a WM that takes, besides the state and the
action, a vector k per frame: emulator bytes (TIA / CPU fields of the snapshot, interface.condition of the config) that
the WM reads but does not predict. These worlds are therefore not autonomous.

The offline evaluation feeds each model the k recorded from ALE. Here a shadow ALE per environment receives the same
actions and supplies k for every frame; the WM computes everything else and the policy sees only the WM's state. k
never depends on the WM's output, so the shadow ALE steps the whole agent step (4 frames) on its own and the WM then
steps through those 4 frames with their k: one round trip per agent step.

Protocol as WMEnv (wm_env.py): 4 frames per agent step, no sticky actions, 1 + (0..29) + 4 no-op frames at the start,
at most 27,000 agent steps, ALE's reward / game over / lives read from the WM's state (readouts.py). Differences:
the WM starts from the shadow ALE's state after the no-op start (WMEnv lets the WM play the no-op frames after the
domain entry), and frames up to the domain entry F are ALE's, as in WMEnv. If the shadow ALE's game ends before the
WM's, ALE stays frozen and so do its hardware bytes.
"""
import multiprocessing as mp

import numpy as np
import torch

from claws.model.world_model import autocast, load
from claws.rl.models import MODELS, config, layout
from claws.rl.readouts import Readout
from claws.rl import kworker
from claws.rl.wm_env import FRAMES, MAX_STEPS, startup


def takes_k(game):
    return bool(config(game).get('condition_width'))


def hardware(game):
    """Positions of the k bytes in the full state."""
    cfg = config(game)
    cond = cfg['interface']['condition']
    positions = [int(i) for i in cond['hardware_state_positions']]
    if len(positions) != cfg['condition_width'] or int(cond.get('step_condition_width', 0)):
        raise SystemExit(f'{game}: k layout {len(positions)} wide, the WM takes {cfg["condition_width"]}')
    return positions


class KWMEnv:
    """WMEnv's interface (reset / step / n / target / num_actions / width) for a WM that reads k (see the module
    docstring). Also keeps the shadow ALE's state, reward and game over of the last step (ale_state, ale_reward,
    ale_over) for lockstep checks. auto_reset=False leaves finished games for the caller (lockstep)."""

    def __init__(self, game, n, device, seed=0, workers=32, max_steps=MAX_STEPS, compile=True, auto_reset=True):
        self.game, self.n, self.device, self.max_steps, self.auto_reset = game, n, torch.device(device), max_steps, auto_reset
        torch.backends.cuda.matmul.allow_tf32 = False
        self.model, ck = load(MODELS[game][0], self.device, 'ema')
        self.profile = ck['config']['training']
        self.target, _, self.actions = layout(game)
        ci = ck['config']['interface']
        if list(ci['target_indices']) != self.target:
            raise SystemExit(f'{game}: checkpoint and config.json disagree on the target bytes')
        hw = hardware(game)
        if ck['config']['condition_width'] != len(hw):
            raise SystemExit(f'{game}: checkpoint takes k of width {ck["config"]["condition_width"]}')
        self.readout = Readout(game, self.target)
        self.num_actions, self.width = len(self.actions), len(self.target)
        _, _, self.entry_frame = startup(game)
        compile = compile and self.device.type == "cuda"
        if compile:
            torch._dynamo.config.recompile_limit = torch._dynamo.config.cache_size_limit = 64
        self.fwd = torch.compile(self.model, dynamic=False) if compile else self.model
        workers = min(workers, n)
        seeds = np.array_split((np.arange(n) + 100_003 * (seed + 1)) % (1 << 30), workers)
        self.pipes, self.procs, self.owner = [], [], []
        ctx = mp.get_context('spawn')
        for sd in seeds:
            a, b = ctx.Pipe()
            p = ctx.Process(target=kworker.run, args=(b, game, sd.tolist(), hw, self.entry_frame), daemon=True)
            p.start()
            self.pipes.append(a)
            self.procs.append(p)
        for w, sd in enumerate(seeds):
            self.owner += [(w, j) for j in range(len(sd))]
        self.split = np.cumsum([len(s) for s in seeds])[:-1]
        z = lambda dt=torch.long: torch.zeros(n, dtype=dt, device=self.device)  # noqa: E731
        self.state = torch.zeros(n, self.width, dtype=torch.uint8, device=self.device)
        self.ale_state = self.state.clone()
        self.frame, self.steps, self.lives, self.ret = z(), z(), z(), z(torch.float32)
        self.ale_reward, self.ale_over = z(torch.float32), z(torch.bool)

    @torch.no_grad()
    def transition(self, s, a, k):
        with autocast(self.device, self.profile):
            return self.fwd(s, a, k).argmax(-1).to(torch.uint8)

    def _reset(self, idx):
        idx = [int(i) for i in idx]
        per = {}
        for i in idx:
            per.setdefault(self.owner[i][0], []).append(i)
        for w, ii in per.items():
            self.pipes[w].send(('reset', [self.owner[i][1] for i in ii]))
        for w, ii in per.items():
            for i, (s, frame) in zip(ii, self.pipes[w].recv()):
                self.state[i] = self.ale_state[i] = torch.from_numpy(s).to(self.device)
                self.frame[i] = frame
        t = torch.tensor(idx, device=self.device)
        self.steps[t], self.ret[t] = 0, 0
        self.lives[t] = self.readout.lives(self.state[t])

    def reset(self):
        self._reset(range(self.n))
        return self.state

    @torch.no_grad()
    def step(self, actions):
        """-> (S, raw reward, life lost or game over, game over or time limit, finished [(env, return, steps)])."""
        a_np = actions.cpu().numpy()
        for p, x in zip(self.pipes, np.split(a_np, self.split)):
            p.send(('step', x))
        out = [o for p in self.pipes for o in p.recv()]
        dev = self.device
        k = torch.tensor(np.stack([o[0] for o in out]), device=dev)
        self.ale_state = torch.tensor(np.stack([o[1] for o in out]), device=dev)
        frame0 = torch.tensor([o[2] for o in out], device=dev)
        self.ale_over = torch.tensor([o[3] for o in out], device=dev)
        self.ale_reward = torch.tensor([o[4] for o in out], dtype=torch.float32, device=dev)
        pre = None
        if any(o[5] is not None for o in out):
            pre = torch.zeros(self.n, FRAMES, self.width, dtype=torch.uint8, device=dev)
            for i, o in enumerate(out):
                if o[5] is not None:
                    pre[i, :len(o[5])] = torch.from_numpy(o[5]).to(dev)
        a = actions.to(dev, torch.uint8)
        s = self.state
        rew = torch.zeros(self.n, device=dev)
        over = torch.zeros(self.n, dtype=torch.bool, device=dev)
        for f in range(FRAMES):
            nxt = self.transition(s, a, k[:, f])
            if pre is not None:
                nxt = torch.where((frame0 + f <= self.entry_frame)[:, None], pre[:, f], nxt)
            live = ~over
            rew += torch.where(live, self.readout.reward(s, nxt).float(), 0.)
            over |= live & self.readout.terminal(nxt, s)
            s = torch.where(live[:, None], nxt, s)
        self.state = s
        self.frame = frame0 + FRAMES
        self.ret += rew
        self.steps += 1
        lives = self.readout.lives(s)
        lost = lives < self.lives
        self.lives = lives
        end = over | (self.steps >= self.max_steps)
        finished = [(i, float(self.ret[i]), int(self.steps[i])) for i in end.nonzero().flatten().tolist()]
        if self.auto_reset and end.any():
            self._reset(end.nonzero().flatten().tolist())
        return self.state, rew, lost | end, end, finished

    def close(self):
        for p in self.pipes:
            p.send(('close', None))
            p.close()
        for proc in self.procs:
            proc.join()


def lockstep(game, n, device, seed, agent=None, max_steps=MAX_STEPS):
    """lockstep.run for a WM that reads k: the agent acts on the shadow ALE's state, both worlds get its action and
    the WM gets ALE's k; the WM never sees ALE's state after the start. Same result fields as lockstep.run."""
    env = KWMEnv(game, n, device, seed, auto_reset=False, max_steps=max_steps + 1)
    env.reset()
    rng = np.random.default_rng(seed)
    first = dict(state=[None] * n, reward=[None] * n, end=[None] * n)
    alive = np.ones(n, bool)
    wm_alive = np.ones(n, bool)
    ret_ale, ret_wm, steps = np.zeros(n), np.zeros(n), np.zeros(n, int)
    a, left = np.zeros(n, int), np.zeros(n, int)
    obs = env.ale_state.clone()
    t = 0
    while alive.any() and t < max_steps:
        if agent is None:
            new = left == 0
            a[new] = rng.integers(env.num_actions, size=new.sum())
            left[new] = rng.integers(1, 9, size=new.sum())
            left -= 1
        else:
            a = agent.act(obs).cpu().numpy()
        _, rew, _, over, _ = env.step(torch.tensor(a, device=env.device))
        t += 1
        wm, ale = env.state.cpu().numpy(), env.ale_state.cpu().numpy()
        r_ale, o_ale, r_wm, o_wm = (env.ale_reward.cpu().numpy(), env.ale_over.cpu().numpy(), rew.cpu().numpy(),
                                    over.cpu().numpy())
        for i in np.flatnonzero(alive):
            ret_ale[i] += r_ale[i]
            steps[i] = t
            if wm_alive[i]:
                ret_wm[i] += r_wm[i]
                if first['state'][i] is None and not (wm[i] == ale[i]).all():
                    first['state'][i] = t
                if first['reward'][i] is None and r_wm[i] != r_ale[i]:
                    first['reward'][i] = t
                if first['end'][i] is None and bool(o_wm[i]) != bool(o_ale[i]):
                    first['end'][i] = t
                if o_wm[i]:
                    wm_alive[i] = False
            if o_ale[i]:
                alive[i] = False
        obs = env.ale_state.clone()
    env.close()
    return dict(game=game, games=n, steps=steps.tolist(), ale_return=ret_ale.tolist(), wm_return=ret_wm.tolist(),
                first_state_diff=first['state'], first_reward_diff=first['reward'], first_end_diff=first['end'],
                exact_games=int(sum(x is None for x in first['state'])), k_from='shadow ALE')
