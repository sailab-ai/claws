"""A saved PPO agent plays full games: --games in ALE (the score that counts) and as many in the WM.

ALE games use ALE's own reward and game over. On every ALE agent step the readouts on S (readouts.py, with the
substitutes the WM needs) are checked against ALE: reward over the step and game over.

  python -m claws.rl.evaluate --agent RUN/agent.pt --games 64 --device cuda:0 --out RUN/eval.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from claws.rl.kenv import KWMEnv, takes_k
from claws.rl.ppo import load_agent
from claws.rl.readouts import Readout
from claws.rl.wm_env import ALEEnv, WMEnv


def play(env, agent, games):
    """Each of the env's games plays one episode; envs that finish keep playing but are not counted again."""
    s = env.reset().clone()
    done = np.zeros(env.n, bool)
    out = [None] * env.n
    checks = dict(steps=0, reward_wrong=0, end_wrong=0)
    readout = Readout(env.game, env.target) if type(env) is ALEEnv else None  # pixel envs: not re-checked here
    prev = s.clone()
    while not done.all():
        a = agent.act(s)
        s, r, _, end, finished = env.step(a)
        s = s.clone()
        if readout is not None:
            full = torch.tensor(env.full[:, env.target], device=s.device)
            live = torch.tensor(~done, device=s.device)
            rr = readout.reward(prev, full).float()
            te = readout.terminal(full, prev)
            ended = torch.tensor([env.full[i, -1] == 1 for i in range(env.n)], device=s.device)
            checks['steps'] += int(live.sum())
            checks['reward_wrong'] += int(((rr != r) & live).sum())
            checks['end_wrong'] += int(((te != ended) & live & (end == ended)).sum())
        for i, ret, n in finished:
            if not done[i]:
                out[i], done[i] = dict(ret=ret, steps=n), True
        prev = s.clone()
    return out[:games], checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--agent', type=Path, required=True)
    ap.add_argument('--games', type=int, default=64)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--workers', type=int, default=32)
    ap.add_argument('--seed', type=int, default=12345)
    ap.add_argument('--no-wm', action='store_true')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    agent = load_agent(a.agent, a.device)
    ck = torch.load(a.agent, map_location='cpu', weights_only=True)
    game = ck['game']
    res = dict(agent=str(a.agent), game=game, games=a.games)
    Ale, Wm = ALEEnv, WMEnv
    if ck.get('obs') == 'pixels':
        from claws.rl.pixels import PixelALEEnv as Ale, PixelWMEnv as Wm
    ale = Ale(game, a.games, a.device, a.seed, workers=min(a.workers, a.games))
    eps, checks = play(ale, agent, a.games)
    ale.close()
    res['ale'] = dict(returns=[e['ret'] for e in eps], steps=[e['steps'] for e in eps], readout_check=checks)
    if not a.no_wm:
        k = takes_k(game)
        if k and ck.get('obs') == 'pixels':
            raise SystemExit(f'{game}: pixel observations are supported for autonomous world models only')
        wm = (KWMEnv(game, a.games, a.device, a.seed, workers=min(a.workers, a.games)) if k
              else Wm(game, a.games, a.device, a.seed))
        eps, _ = play(wm, agent, a.games)
        if k:
            res['k_from'] = 'shadow ALE'
            wm.close()
        res['wm'] = dict(returns=[e['ret'] for e in eps], steps=[e['steps'] for e in eps])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res))
    for k in ('ale', 'wm'):
        if k in res:
            r = np.array(res[k]['returns'])
            print(f'{game} {k}: {r.mean():.1f} +- {r.std() / np.sqrt(len(r)):.1f} (n={len(r)})', flush=True)
    print('readout check', checks)


if __name__ == '__main__':
    main()
