"""The cached incumbent must score exactly like a fresh simulation of the same actions from the new root
(its remaining values are re-discounted from the new root; sync and dedup compare the full compact state)."""
import random

import numpy as np
import pytest

from claws.ale import load_game
from claws.mpc.halving import Track


@pytest.mark.parametrize('name', ['alien', 'breakout'])
def test_shifted_incumbent_matches_fresh_simulation(name, monkeypatch):
    monkeypatch.setenv('MPC_OVERRIDE', '{"lazy": 1}')
    game = load_game(name)
    mpc = game.make_planner()
    search = mpc.search
    state = game.reset_state()
    for _ in range(300):
        state = game.step(state[None], [game.actions[-1]])[0][0]
    actions = mpc.plan(state, random.Random(0))
    old = search.incumbent
    for a in actions:
        state = game.step(state[None], [a])[0][0]
    assert np.array_equal(old.commit_state, state)
    shifted = search._shift_incumbent(game._restore(state), state)
    assert shifted is not None
    ale = game._restore(state)
    fresh = Track('fresh')
    lives, prog = mpc._root(state[:128])
    fresh.snap = (ale.cloneState(), state[:128].copy(), lives, prog, None)
    search._run(ale, fresh, list(old.acts[mpc.commit:]))
    n = min(len(fresh.cum), len(shifted.cum)) - 1
    assert n > 100 and abs(fresh.cum[n]) > 1e-6
    np.testing.assert_allclose(shifted.cum[:n + 1], fresh.cum[:n + 1], rtol=1e-9, atol=1e-6)
    for h in (mpc.horizon, n):
        assert search._score(shifted, h) == pytest.approx(search._score(fresh, h), rel=1e-9, abs=1e-6)


@pytest.mark.parametrize('name', ['gopher', 'upndown'])
def test_branched_and_rejoined_mutants_match_fresh_simulation(name, monkeypatch):
    """Mutants that start at an incumbent snapshot, or copy the incumbent's rest after rejoining it, must equal a
    fresh simulation of their actions from the root."""
    monkeypatch.setenv('MPC_OVERRIDE', '{"snap_every": 16, "controller": false, "mutants": 8}')
    game = load_game(name)
    mpc = game.make_planner()
    search = mpc.search
    tracks = []
    run = search._run

    def spy(ale, track, actions):
        run(ale, track, actions)
        if track.kind == 'mutant':
            tracks.append(track)
    monkeypatch.setattr(search, '_run', spy)
    state = game.reset_state()
    for _ in range(300):
        state = game.step(state[None], [game.actions[-1]])[0][0]
    rng = random.Random(0)
    checked = 0
    for _ in range(12):
        tracks.clear()
        root = state.copy()
        actions = mpc.plan(state, rng)
        for track in {id(t): t for t in tracks}.values():
            ale = game._restore(root)
            fresh = Track('fresh')
            lives, prog = mpc._root(root[:128])
            fresh.snap = (ale.cloneState(), root[:128].copy(), lives, prog, None)
            run(ale, fresh, list(track.acts))
            assert fresh.length == track.length
            assert fresh.deaths == track.deaths and fresh.over == track.over
            assert np.array_equal(fresh.compact, track.compact)
            np.testing.assert_allclose(fresh.cum, track.cum, rtol=1e-9, atol=1e-6)
            checked += 1
        for a in actions:
            state = game.step(state[None], [a])[0][0]
    assert checked > 50


def test_controller_state_follows_the_executed_frames(monkeypatch):
    """Controller mode: the controller the planner carries to each new root equals one stepped along the executed
    frames, and the cached incumbent (recorded actions) equals a fresh simulation."""
    monkeypatch.setenv('MPC_OVERRIDE', '{"controller": true, "horizon": 64, "max_horizon": 128, "trust": 64, '
                                        '"commit": 8, "random": 2, "mutants": 4}')
    from collections import deque
    from claws.mpc.games import kangaroo as parts
    game = load_game('kangaroo')
    mpc = game.make_planner()
    state = game.reset_state()
    for _ in range(300):
        state = game.step(state[None], [game.actions[1]])[0][0]
    reference, history = parts.controller(game.actions), deque([state[:128].copy()], maxlen=mpc.history)
    rng = random.Random(0)
    for _ in range(12):
        actions = mpc.plan(state, rng)
        for a in actions:
            reference.act(history)
            state = game.step(state[None], [a])[0][0]
            history.append(state[:128].copy())
        carried, carried_history = mpc.search.root_ctl
        assert vars(carried) == vars(reference)
        assert len(carried_history) == len(history) and all(np.array_equal(a, b) for a, b in zip(carried_history, history))
    shifted = mpc.search._shift_incumbent(game._restore(state), state)
    assert shifted is not None
    ale = game._restore(state)
    fresh = Track('fresh')
    lives, prog = mpc._root(state[:128])
    fresh.snap = (ale.cloneState(), state[:128].copy(), lives, prog, None)
    mpc.search._run(ale, fresh, list(shifted.acts))
    n = min(fresh.length, shifted.length)
    np.testing.assert_allclose(shifted.cum[:n + 1], fresh.cum[:n + 1], rtol=1e-9, atol=1e-6)
