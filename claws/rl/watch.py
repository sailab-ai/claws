"""Watch an agent play inside the learned game, next to the original.

The agent sees and acts on the world model's state only. The emulator receives the same actions and is never consulted.
Writes a GIF: original game | Claws | pixels that differ.

  python -m claws.rl.watch --out upndown.gif
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from claws.ale.state import Codec, episode_start
from claws.rl.models import ROOT, layout
from claws.rl.pixels import _RGB, Renderer
from claws.rl.ppo import load_agent
from claws.rl.traces import full_state, rom
from claws.rl.wm_env import FRAMES, WMEnv

PALETTE = np.zeros((256, 3), np.uint8)
for i, rgb in _RGB.items():
    PALETTE[int(i)] = PALETTE[int(i) + 1] = rgb


@torch.no_grad()
def play(game, agent, seconds, device, seed):
    env = WMEnv(game, 1, device, seed, compile=False)
    target, live, actions = layout(game)
    renderer = Renderer(game, target, live, env.device, compile=False)
    agent = load_agent(agent, device)
    env.reset(noops=torch.zeros(1, dtype=torch.long, device=env.device))
    ale = episode_start(rom(game))
    for _ in range(1 + FRAMES):
        ale.act(actions[0])
    codec = Codec(ale)
    s, frame = env.state.clone(), env.frame.clone()
    pictures, wrong_states, wrong_pixels, score = [], 0, 0, 0
    for _ in range(int(seconds * 60 / FRAMES)):
        a = agent.act(s)
        before2 = before = None
        for _ in range(FRAMES):
            before2, before, s = before, s, env.advance(s, frame, a.to(torch.uint8))
            frame = frame + 1
            score += ale.act(actions[int(a)])
            wrong_states += not np.array_equal(s[0].cpu().numpy(), full_state(ale, codec, live)[target])
        original = PALETTE[ale.getScreen()]
        learned = PALETTE[renderer.classes(s, before, before2)[0].cpu().numpy()]
        differ = (original != learned).any(-1)
        wrong_pixels += int(differ.sum())
        pictures.append(np.concatenate([original, learned, differ[..., None] * np.uint8([255, 75, 62])], 1))
        if ale.game_over():
            break
    print(f'{game}: {len(pictures) * FRAMES} frames, score {score}, {wrong_states} wrong states, '
          f'{wrong_pixels} wrong pixels in {len(pictures)} pictures')
    return pictures


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--game', default='upndown')
    p.add_argument('--agent', type=Path, help='a state agent (default: the released seed 0)')
    p.add_argument('--seconds', type=float, default=20, help='game time')
    p.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', type=Path, default=Path('watch.gif'))
    a = p.parse_args()
    torch.manual_seed(a.seed)
    agent = a.agent or ROOT / 'assets' / 'agents' / a.game / 's0.pt'
    pictures = [Image.fromarray(x).resize((x.shape[1] * 2, x.shape[0] * 2), Image.NEAREST)
                for x in play(a.game, agent, a.seconds, a.device, a.seed)]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    pictures[0].save(a.out, save_all=True, append_images=pictures[1:], duration=round(1000 * FRAMES / 60), loop=0)
    print(f'wrote {a.out}')


if __name__ == '__main__':
    main()
