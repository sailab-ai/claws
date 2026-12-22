"""Portable layouts, distribution metadata and CPU checks for downloaded checkpoints."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GAMES = ('upndown', 'kungfumaster', 'qbert', 'hero')


def test_records():
    rows = json.loads((ROOT / 'records/state_ppo.json').read_text())
    manifest = json.loads((ROOT / 'records/assets.json').read_text())
    assert set(rows) == set(GAMES)
    for game, runs in rows.items():
        assert [r['seed'] for r in runs] == [0, 1, 2]
        assert manifest[f'{game}-wm.pt']['kind'] == 'world'
        for r in runs:
            assert r['steps'] == 10_000_000 // (512 * 64) * 512 * 64
            assert len(r['ale_returns']) == 64
            assert manifest[f"{game}-s{r['seed']}.pt"]['kind'] == 'policy'


def test_state_layouts():
    from claws.ale import games, load_game
    from claws.rl.models import layout
    for game in games():
        target, live, actions = layout(game)
        assert len(target) == len(set(target))
        assert min(target) >= 0 and max(target) <= 128 + len(live)
        assert actions == list(load_game(game).actions)


def test_condition_layouts():
    pytest.importorskip('torch')
    pytest.importorskip('x_transformers')
    from claws.rl.kenv import hardware, takes_k
    from claws.rl.models import MODELS, layout
    from claws.rl.readouts import Readout
    for g in MODELS:
        Readout(g, layout(g)[0])
    widths = {g: len(hardware(g)) for g in MODELS if takes_k(g)}
    assert widths == dict(alien=4, hero=8, krull=8, kungfumaster=4, qbert=4)


@pytest.mark.parametrize('game', GAMES)
def test_ppo_checkpoint(game):
    if not (ROOT / 'assets/models' / game / 'ema_only.pt').exists():
        pytest.skip('Optional asset, fetch with python scripts/fetch.py --all')
    pytest.importorskip('torch')
    pytest.importorskip('x_transformers')
    import torch
    from claws.rl.kenv import KWMEnv, takes_k
    from claws.rl.ppo import load_agent
    from claws.rl.wm_env import WMEnv

    torch.set_num_threads(min(2, torch.get_num_threads()))
    env = KWMEnv(game, 2, 'cpu', workers=1) if takes_k(game) else WMEnv(game, 2, 'cpu')
    try:
        s = env.reset()
        for seed in range(3):
            agent = load_agent(ROOT / f'assets/agents/{game}/s{seed}.pt', 'cpu')
            assert agent.width == env.width and agent.actions == env.num_actions
            s, reward, done, end, _ = env.step(agent.act(s))
            assert s.shape == (2, env.width) and s.dtype == torch.uint8
            assert reward.isfinite().all()
            assert done.shape == end.shape == (2,)
    finally:
        if hasattr(env, 'close'):
            env.close()
