"""Every shipped planner returns legal actions and is reproducible from its seed."""
import random

import pytest

from claws.ale import games, load_game


@pytest.mark.parametrize('name', games())
def test_planner(name):
    game = load_game(name)
    state = game.reset_state()
    rng = random.Random(0)
    for _ in range(200):
        state = game.step(state[None], [rng.choice(game.actions)])[0][0]
    plans = [game.make_planner().plan(state, random.Random(1)) for _ in range(2)]
    assert plans[0] == plans[1]
    assert plans[0] and set(plans[0]) <= set(game.actions)
