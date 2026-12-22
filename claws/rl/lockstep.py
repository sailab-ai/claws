"""The WM environment and ALE side by side under the same actions, from the same no-op start, open loop: the WM
never sees ALE's state after the start. Per game: the first agent step whose S, reward or game end differs.
Actions come from a random-macro policy (an action held 1-8 agent steps) or a saved PPO agent (--agent).

  python -m claws.rl.lockstep --game upndown --games 64 --device cuda:0 --out lock.json
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from claws.ale.state import Codec, episode_start
from claws.rl.models import layout
from claws.rl.traces import full_state, rom
from claws.rl.wm_env import FRAMES, MAX_STEPS, WMEnv


def run(game, n, device, seed, agent=None, max_steps=MAX_STEPS):
    env = WMEnv(game, n, device, seed)
    target, actions = env.target, env.actions
    _, live, _ = layout(game)
    rng = np.random.default_rng(seed)
    noops = rng.integers(0, 30, n)
    env.reset(noops=torch.tensor(noops))
    ales, codecs = [], []
    for i in range(n):
        ale = episode_start(rom(game))
        for _ in range(1 + int(noops[i]) + FRAMES):
            ale.act(actions[0])
        ales.append(ale)
        codecs.append(Codec(ale))
    true = np.stack([full_state(a, c, live)[target] for a, c in zip(ales, codecs)])
    first = dict(state=[None] * n, reward=[None] * n, end=[None] * n)
    if not (env.state.cpu().numpy() == true).all(1).all():
        bad = np.flatnonzero(~(env.state.cpu().numpy() == true).all(1))
        for i in bad:
            first['state'][i] = 0
    alive = np.ones(n, bool)
    ret_ale, ret_wm, steps = np.zeros(n), np.zeros(n), np.zeros(n, int)
    wm_alive = torch.ones(n, dtype=torch.bool, device=env.device)
    a, left = np.zeros(n, int), np.zeros(n, int)
    obs = torch.tensor(true, device=env.device)
    t = 0
    while alive.any() and t < max_steps:
        if agent is None:
            new = left == 0
            a[new] = rng.integers(len(actions), size=new.sum())
            left[new] = rng.integers(1, 9, size=new.sum())
            left -= 1
        else:
            a = agent.act(obs).cpu().numpy()  # the policy sees ALE's state; both worlds get its action
        idx = torch.arange(n, device=env.device)
        rew, over = env.frames(idx, torch.tensor(a, device=env.device, dtype=torch.uint8),
                               torch.full((n,), FRAMES, device=env.device))
        wm_state = env.state.cpu().numpy()
        t += 1
        for i in np.flatnonzero(alive):
            r = 0
            for _ in range(FRAMES):
                r += ales[i].act(actions[int(a[i])])
                if ales[i].game_over():
                    break
            ret_ale[i] += r
            steps[i] = t
            s = full_state(ales[i], codecs[i], live)[target]
            true[i] = s
            if wm_alive[i]:
                ret_wm[i] += float(rew[i])
                if first['state'][i] is None and not (wm_state[i] == s).all():
                    first['state'][i] = t
                if first['reward'][i] is None and float(rew[i]) != r:
                    first['reward'][i] = t
                if first['end'][i] is None and bool(over[i]) != ales[i].game_over():
                    first['end'][i] = t
                if over[i]:
                    wm_alive[i] = False
            if ales[i].game_over():
                alive[i] = False
        obs = torch.tensor(true, device=env.device)
    return dict(game=game, games=n, steps=steps.tolist(), ale_return=ret_ale.tolist(), wm_return=ret_wm.tolist(),
                first_state_diff=first['state'], first_reward_diff=first['reward'], first_end_diff=first['end'],
                exact_games=int(sum(x is None for x in first['state'])))


def speed(game, n, device, steps=50):
    env = WMEnv(game, n, device)
    env.reset()
    a = torch.randint(0, env.num_actions, (n,), device=env.device)
    env.step(a)
    if env.device.type == "cuda":
        torch.cuda.synchronize(env.device)
    t0 = time.time()
    for _ in range(steps):
        env.step(torch.randint(0, env.num_actions, (n,), device=env.device))
    if env.device.type == "cuda":
        torch.cuda.synchronize(env.device)
    return n * steps / (time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--game', required=True)
    ap.add_argument('--games', type=int, default=64)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--max-steps', type=int, default=MAX_STEPS)
    ap.add_argument('--speed', type=int, nargs='*', default=[])
    ap.add_argument('--agent', type=Path)
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    for n in a.speed:
        print(f'{a.game} n={n}: {speed(a.game, n, a.device):.0f} agent steps/s', flush=True)
    agent = None
    if a.agent:
        from claws.rl.ppo import load_agent
        agent = load_agent(a.agent, a.device)
    from claws.rl.kenv import lockstep, takes_k  # WMs that read per-frame hardware values (kenv.py)
    res = (lockstep if takes_k(a.game) else run)(a.game, a.games, a.device, a.seed, agent, a.max_steps)
    d = [x for x in res['first_state_diff'] if x is not None]
    print(f"{a.game}: exact {res['exact_games']}/{a.games}; first S diff median {np.median(d) if d else '-'}; "
          f"reward diffs {sum(x is not None for x in res['first_reward_diff'])}; "
          f"end diffs {sum(x is not None for x in res['first_end_diff'])}; "
          f"ALE return {np.mean(res['ale_return']):.1f} WM return {np.mean(res['wm_return']):.1f}", flush=True)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res))


if __name__ == '__main__':
    main()
