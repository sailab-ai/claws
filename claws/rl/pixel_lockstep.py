"""Pixel lockstep: the WM + renderer (PixelWMEnv) and ALE under the same actions from the same no-op start, open
loop (the WM never sees ALE after the start). A pixel agent (--agent) acts on ALE's observation; both worlds get its
action. Per game: whether the WM state equals ALE's at every step (as lockstep.py), and the frames: the share of agent
steps whose full-resolution observation frame (max of the step's last two grayscale screens, 210 x 160) is pixel-exact,
the first step where it is not, and the share of 84 x 84 observation pixels that differ.

  python -m claws.rl.pixel_lockstep --game upndown --games 16 --device cuda:0 --out lock.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from claws.ale.state import Codec, episode_start
from claws.rl.models import layout
from claws.rl.pixels import GRAY_NP, STACK, PixelWMEnv, to84
from claws.rl.traces import full_state, rom
from claws.rl.wm_env import FRAMES, MAX_STEPS


def run(game, n, device, seed, agent=None, max_steps=MAX_STEPS):
    env = PixelWMEnv(game, n, device, seed)
    target, actions = env.target, env.actions
    _, live, _ = layout(game)
    rng = np.random.default_rng(seed)
    noops = rng.integers(0, 30, n)
    env.reset(noops=torch.tensor(noops, device=env.device))
    ales, codecs, scr = [], [], np.zeros((n, 2, 210, 160), np.uint8)
    for i in range(n):
        ale = episode_start(rom(game))
        for _ in range(1 + int(noops[i]) + FRAMES):
            ale.act(actions[0])
            scr[i] = scr[i, 1], GRAY_NP[ale.getScreen()]
        ales.append(ale)
        codecs.append(Codec(ale))
    stack = to84(torch.tensor(scr.max(1), device=env.device))[:, None].repeat(1, STACK, 1, 1)
    first = dict(state=[None] * n, frame=[None] * n)
    exact_frames, steps_alive, px_diff = np.zeros(n, int), np.zeros(n, int), np.zeros(n)
    alive = np.ones(n, bool)
    ret_ale, ret_wm = np.zeros(n), np.zeros(n)
    wm_alive = np.ones(n, bool)
    a, left = np.zeros(n, int), np.zeros(n, int)
    t = 0
    while alive.any() and t < max_steps:
        if agent is None:
            new = left == 0
            a[new] = rng.integers(len(actions), size=new.sum())
            left[new] = rng.integers(1, 9, size=new.sum())
            left -= 1
        else:
            a = agent.act(stack).cpu().numpy()
        idx = torch.arange(n, device=env.device)
        rew, over = env.frames(idx, torch.tensor(a, device=env.device, dtype=torch.uint8),
                               torch.full((n,), FRAMES, device=env.device))
        wm_state, wm_screen = env.state.cpu().numpy(), env.screen.cpu().numpy()
        wm_obs = env.stack[:, -1]
        t += 1
        for i in np.flatnonzero(alive):
            r = 0
            for _ in range(FRAMES):
                r += ales[i].act(actions[int(a[i])])
                scr[i] = scr[i, 1], GRAY_NP[ales[i].getScreen()]
                if ales[i].game_over():
                    break
            ret_ale[i] += r
            if wm_alive[i]:
                ret_wm[i] += float(rew[i])
                s = full_state(ales[i], codecs[i], live)[target]
                if first['state'][i] is None and not (wm_state[i] == s).all():
                    first['state'][i] = t
                same = (wm_screen[i] == scr[i].max(0)).all()
                exact_frames[i] += same
                steps_alive[i] += 1
                if first['frame'][i] is None and not same:
                    first['frame'][i] = t
                if over[i]:
                    wm_alive[i] = False
            if ales[i].game_over():
                alive[i] = False
        new = to84(torch.tensor(scr.max(1), device=env.device))
        px_diff += ((new != wm_obs).float().mean((1, 2)).cpu().numpy()) * wm_alive
        stack = torch.cat([stack[:, 1:], new[:, None]], 1)
    return dict(game=game, games=n, ale_return=ret_ale.tolist(), wm_return=ret_wm.tolist(),
                first_state_diff=first['state'], first_frame_diff=first['frame'],
                exact_games=int(sum(x is None for x in first['state'])),
                exact_frame_share=(exact_frames / np.maximum(steps_alive, 1)).tolist(),
                obs_pixel_diff=(px_diff / np.maximum(steps_alive, 1)).tolist(), steps=steps_alive.tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--game', required=True)
    ap.add_argument('--games', type=int, default=32)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--max-steps', type=int, default=MAX_STEPS)
    ap.add_argument('--agent', type=Path)
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    agent = None
    if a.agent:
        from claws.rl.ppo import load_agent
        agent = load_agent(a.agent, a.device)
    res = run(a.game, a.games, a.device, a.seed, agent, a.max_steps)
    d = [x for x in res['first_state_diff'] if x is not None]
    print(f"{a.game}: state exact {res['exact_games']}/{a.games} (first diff median {np.median(d) if d else '-'}); "
          f"frames pixel-exact {np.mean(res['exact_frame_share']):.4f} of steps; 84x84 pixels differing "
          f"{np.mean(res['obs_pixel_diff']):.5f}; ALE return {np.mean(res['ale_return']):.1f} "
          f"WM return {np.mean(res['wm_return']):.1f}", flush=True)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res))


if __name__ == '__main__':
    main()
