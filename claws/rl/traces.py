"""ALE games played by a random-macro policy (an action held 1-32 frames), recorded frame by frame in the WM's full
state layout (RAM128 ++ the WM's live payload bytes ++ game-over byte) with ALE's reward, game over and lives.
Used to check the readouts (readouts.py) against ALE itself.

  python -m claws.rl.traces --games pong freeway --episodes 32 --out runs/traces
"""
import argparse
import multiprocessing as mp
from pathlib import Path

import numpy as np

from claws.ale.game import load_game
from claws.ale.state import Codec, episode_start, payload
from claws.rl.models import layout


def rom(game):
    return load_game(game).spec['rom']


def full_state(ale, codec, live):
    words = np.frombuffer(payload(ale), 'u1')
    return np.r_[words[codec.ram_bytes], words[live], np.uint8(ale.game_over())].astype('u1')


def episode(args):
    game, seed, max_frames = args
    _, live, actions = layout(game)
    rng = np.random.default_rng(seed)
    ale = episode_start(rom(game), seed)
    codec = Codec(ale)
    states, rewards, overs, lives, acts = [full_state(ale, codec, live)], [], [], [ale.lives()], []
    a, left = 0, 0
    for _ in range(max_frames):
        if left == 0:
            a, left = int(rng.integers(len(actions))), int(rng.integers(1, 33))
        left -= 1
        rewards.append(ale.act(actions[a]))
        acts.append(a)
        states.append(full_state(ale, codec, live))
        overs.append(ale.game_over())
        lives.append(ale.lives())
        if ale.game_over():
            break
    return dict(states=np.asarray(states, 'u1'), actions=np.asarray(acts, 'u1'), rewards=np.asarray(rewards, 'i4'),
                over=np.asarray(overs, bool), lives=np.asarray(lives, 'i4'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', nargs='+', required=True)
    ap.add_argument('--episodes', type=int, default=32)
    ap.add_argument('--max-frames', type=int, default=30000)
    ap.add_argument('--workers', type=int, default=32)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with mp.get_context('spawn').Pool(a.workers) as pool:
        for game in a.games:
            eps = pool.map(episode, [(game, 1000 + i, a.max_frames) for i in range(a.episodes)])
            np.savez_compressed(a.out / f'{game}.npz', **{f'{k}_{i}': e[k] for i, e in enumerate(eps) for k in e})
            print(game, 'frames', sum(len(e['actions']) for e in eps), 'game overs', sum(e['over'][-1] for e in eps),
                  flush=True)


if __name__ == '__main__':
    main()
