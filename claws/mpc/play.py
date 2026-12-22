"""Record planner (or random) games from reset, one npz per game.

  python -m claws.mpc.play --game pong --episodes 8 --frames 20000 --workers 8 --out runs/traces

Each game: NOOP until input takes effect, a seeded 128-384 frame random-macro warm-up, then one policy of
policy.POLICIES until game over, scope exit or --frames. Files hold states [T+1], actions [T] and rewards [T]
(claws.ale full states); claws.render.data and claws.ale.repair read them.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
import random

import numpy as np

from ..ale import games, load_game
from .policy import POLICIES


def play(job):
    name, index, mode, frames, namespace, out = job
    game = load_game(name)
    policy = game.make_policy(namespace, index)
    warm = random.Random(f'{namespace}/{index}/warmup').randint(128, 384)
    state = game.reset_state()
    states, actions, rewards = [state], [], []
    first_active = current = None
    for t in range(frames):
        if first_active is None and game.input_active(state[None])[0]:
            first_active = t
        want = 'noop' if first_active is None else 'warmup' if t < first_active + warm else mode
        if want != current:
            policy.switch(want)
            current = want
        action = policy.action(state)
        following, _, reward, ended = game.step(state[None], [action])
        state = following[0]
        states.append(state)
        actions.append(action)
        rewards.append(int(reward[0]))
        if ended[0]:
            break
    np.savez_compressed(Path(out) / f'{name}_{index:03d}.npz', states=np.asarray(states, 'u1'),
                        actions=np.asarray(actions, 'u1'), rewards=np.asarray(rewards, 'i4'))
    return index, len(actions), sum(rewards)


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--game', required=True, choices=games())
    p.add_argument('--episodes', type=int, default=8)
    p.add_argument('--frames', type=int, default=20000)
    p.add_argument('--mode', choices=POLICIES, default='mpc')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--seed-namespace', default='play')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [(a.game, i, a.mode, a.frames, a.seed_namespace, str(a.out)) for i in range(a.episodes)]
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context('spawn')) as pool:
        for index, frames, reward in pool.map(play, jobs):
            print(f'{a.game} {index}: {frames} frames, reward {reward}', flush=True)


if __name__ == '__main__':
    main()
