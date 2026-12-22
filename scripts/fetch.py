"""Download released checkpoints and verify their SHA-256 (records/assets.json)."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
URL = 'https://github.com/sailab-ai/claws/releases/download/v0.1.0/'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def fetch(name, item, source=None):
    path = ROOT / item['path']
    if path.exists():
        if digest(path) != item['sha256']:
            raise SystemExit(f'Refusing to replace a different file at {path}. Move it first.')
        print(f"Verified {item['path']}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / name
        if source:
            shutil.copyfile(source / name, staged)
        else:
            with urlopen(URL + name) as response, staged.open('wb') as out:
                shutil.copyfileobj(response, out)
        if digest(staged) != item['sha256']:
            raise SystemExit(f'Checksum mismatch for {name}')
        staged.replace(path)
    print(f"Installed {item['path']}", flush=True)


def main():
    manifest = json.loads((ROOT / 'records/assets.json').read_text())
    games = sorted({v['game'] for v in manifest.values() if v['kind'] == 'world'})
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('games', nargs='*', help=' '.join(games))
    p.add_argument('--policies-only', action='store_true', help='only the three state PPO agents per game')
    p.add_argument('--pixels', action='store_true', help="also the Up'n Down renderer (with its world model and agents)")
    p.add_argument('--all', action='store_true', help='every released file')
    p.add_argument('--from-dir', type=Path, help='directory of already downloaded release files')
    a = p.parse_args()
    wanted = set(games if a.all else a.games) | ({'upndown'} if a.pixels else set())
    if wanted - set(games) or not wanted:
        p.error('Choose from: ' + ', '.join(games) + ', or pass --all')
    kinds = {'policy'} if a.policies_only else {'policy', 'world'}
    if a.pixels or a.all:
        kinds |= {'renderer', 'rules'}
    for name, item in manifest.items():
        if item['game'] in wanted and item['kind'] in kinds:
            fetch(name, item, a.from_dir)


if __name__ == '__main__':
    main()
