"""Paths, hashing, atomic JSON, the game factory and the frozen study (protocol + every stage output)."""
from datetime import datetime, timezone
import hashlib
from importlib import import_module
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from ..utils import seed_int  # noqa: F401  (re-exported for the stages)

ROOT = Path(__file__).resolve().parents[2]


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp.{os.getpid()}')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    tmp.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def save_npz(path, **values):
    path = Path(path)
    tmp = path.with_name(path.stem + f'.tmp.{os.getpid()}.npz')
    np.savez_compressed(tmp, **values)
    tmp.replace(path)


def arrays(folder, keys, mmap=True):
    return {key: np.load(Path(folder) / f'{key}.npy', mmap_mode='r' if mmap else None) for key in keys}


def packed(x):
    """One opaque record per row, for exact-row set operations."""
    x = np.ascontiguousarray(x)
    return x.view(f'V{x.shape[1]}').ravel()


def code_hashes():
    package = ROOT / 'claws'
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(package.rglob('*.py'))}


def git_head():
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def make_game(name):
    """An ALE game by spec name, or 'module:Class' for a non-ALE game (the synthetic test game)."""
    if ':' in name:
        module, cls = name.split(':')
        return getattr(import_module(module), cls)()
    from ..ale import load_game
    return load_game(name)


class NoTracker:
    """The part of a W&B run the stages use, doing nothing."""

    def __init__(self):
        self.summary = {}

    def log(self, *args, **kwargs):
        pass

    def finish(self):
        pass


class Study:
    """One experiment directory: protocol.json + one game + every stage output."""

    def __init__(self, path):
        self.root = Path(path).resolve()
        self.protocol = read(self.root / 'protocol.json')
        lock = self.root / 'protocol.lock.json'
        if lock.exists() and read(lock)['protocol_sha256'] != sha(self.root / 'protocol.json'):
            raise ValueError('protocol.json changed after the study was locked; start a new study')
        self.game = make_game(self.protocol['game'])

    def __getitem__(self, key):
        return self.protocol[key]

    def path(self, *parts):
        return self.root.joinpath(*map(str, parts))

    def lock(self):
        """Freeze the protocol before the first stage writes data."""
        lock = self.root / 'protocol.lock.json'
        if not lock.exists():
            write_json(lock, dict(protocol_sha256=sha(self.root / 'protocol.json'), git_head=git_head(),
                                  game=self.game.provenance(), locked_utc=utc()))
        return read(lock)

    @property
    def protocol_sha(self):
        return sha(self.root / 'protocol.json')

    def tracker(self, name, out, config):
        """A Weights & Biases run for one stage when WANDB_MODE is set to anything but "disabled"; otherwise a
        stand-in that records nothing. Stages also write their progress and results as JSON either way."""
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        if os.environ.get('WANDB_MODE', 'disabled') == 'disabled':
            return NoTracker()
        import wandb
        receipt = out / 'wandb.json'
        old = read(receipt) if receipt.exists() else {}
        w = self.protocol['wandb']
        run = wandb.init(entity=w['entity'], project=w['project'], group=w['group'], name=name, dir=str(out),
                         id=old.get('id'), resume='allow', config=config)
        if run.url:
            write_json(receipt, dict(id=run.id, url=run.url))
        return run
