"""The unified adapter: deterministic reset, batched step == single step, free-run replay == frame-by-frame rebuild."""
import random

import numpy as np
import pytest

from claws.ale import load_game


@pytest.mark.parametrize('name', ['alien', 'qbert', 'krull'])
def test_replay_matches_stepwise(name):
    game = load_game(name)
    state = game.reset_state()
    assert np.array_equal(state, load_game(name).reset_state())
    rng = random.Random(1)
    actions = [rng.choice(game.actions) for _ in range(400)]
    states = [state]
    for a in actions:
        state = game.step(state[None], [a])[0][0]
        states.append(state)
    replayed = game.replay(states[0], actions)[0]
    assert np.array_equal(replayed, np.asarray(states))
    batch = np.asarray(states[100:110])
    together = game.step(batch, actions[100:110])[0]
    single = np.asarray([game.step(batch[i:i + 1], actions[100 + i:101 + i])[0][0] for i in range(10)])
    assert np.array_equal(together, single)
