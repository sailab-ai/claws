"""Per-game observation layouts and local world-model exports for PPO."""
import json
import os
from pathlib import Path

from claws.ale import games


ROOT = Path(__file__).resolve().parents[2]
ASSETS = Path(os.getenv('CLAWS_MODELS', ROOT / 'assets' / 'models'))
LAYOUTS = Path(__file__).parent / 'layouts'


def _paths(game):
    folder = ASSETS / game
    ckpt = folder / 'ema_only.pt'
    if not ckpt.exists() and (folder / 'last.pt').exists():
        ckpt = folder / 'last.pt'
    cfg = folder / 'config.json'
    if not cfg.exists():
        cfg = LAYOUTS / game / 'config.json'
    return ckpt, cfg


MODELS = {g: _paths(g) for g in games()}


def config(game):
    if game not in MODELS:
        raise ValueError(f'Unknown game {game!r}. Choose from {", ".join(MODELS)}')
    return json.loads(MODELS[game][1].read_text())


def layout(game):
    """(target_indices, live payload offsets, action set) of the game's WM."""
    cfg = config(game)
    info = cfg['protocol']['game_info']
    i = cfg['interface']
    return list(i['target_indices']), list(info['provenance']['live']), list(info['actions'])
