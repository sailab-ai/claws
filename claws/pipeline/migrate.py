"""Spec repairs during collection: repair the spec on failing trajectories, then re-encode the study.

A bank source or a rollout whose step-by-step rebuilt trajectory differs from its free replay shows that the spec
misses a live field the game uses in some rare frame. repair_and_migrate() repairs the spec on those trajectories
(each as a natural game from reset; claws.ale.repair), writes it into this checkout's spec, and re-encodes what
the study already holds with the new state layout:

  bank      every source is a natural game from reset: replay its actions with the new spec
  roots     a root is a bank frame: take it from the migrated source
  rollouts  replay each rollout's actions from its migrated root

Every replay must reproduce the stored RAM, rewards, terminal flags, step conditions and the old live bytes
exactly; only the added live fields are new. The protocol's game information is updated and the lock records each
migration. Datasets and the closure audit must not exist yet.

  python -m claws.pipeline migrate --study S --workers N
"""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from .common import Study, git_head, read, save_npz, sha, sha256_bytes, utc, write_json


def _check(game, old_states, new_states, old_live, where):
    if not (np.array_equal(new_states[:, :128], old_states[:, :128]) and np.array_equal(new_states[:, -1], old_states[:, -1])):
        raise RuntimeError(f'{where}: replay with the new spec does not reproduce RAM / terminal')
    for j, offset in enumerate(old_live):
        if not np.array_equal(new_states[:, 128 + game.live.index(offset)], old_states[:, 128 + j]):
            raise RuntimeError(f'{where}: old live byte {offset} differs')


def migrate_source(task):
    root, path, old_live = task
    game = Study(root).game
    record = read(path.replace('.npz', '.json'))
    if record.get('migrated_to_live') == list(game.live):
        return 'already'
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files}
    new, _, rewards, ended = game.replay(game.reset_state(0), arrays['raw_actions'])
    if not (np.array_equal(rewards, arrays['reward']) and np.array_equal(ended, arrays['terminal'])):
        raise RuntimeError(f'{path}: rewards or terminal flags differ')
    _check(game, arrays['full_states'], new, old_live, path)
    arrays['full_states'] = new
    save_npz(path, **arrays)
    record.update(sha256=sha(path), trajectory_sha256=sha256_bytes(new.tobytes()),
                  migrated_to_live=list(game.live), migrated_from_live=list(old_live), migrated_utc=utc())
    write_json(path.replace('.npz', '.json'), record)
    return 'migrated'


def migrate_rollout(task):
    root, path, old_live, root_hex = task
    game = Study(root).game
    record = read(path.replace('.npz', '.json'))
    if record.get('migrated_to_live') == list(game.live):
        return 'already'
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files}
    start = np.frombuffer(bytes.fromhex(root_hex), 'u1').copy()
    new, conditions, rewards, ended = game.replay(start, arrays['a'])
    if not (np.array_equal(rewards, arrays['reward']) and np.array_equal(ended, arrays['terminal'])
            and np.array_equal(conditions, arrays['condition'])):
        raise RuntimeError(f'{path}: rewards, terminal flags or step conditions differ')
    old = np.r_[arrays['state'], arrays['following'][-1:]]
    _check(game, old, new, old_live, path)
    arrays['state'], arrays['following'] = new[:-1], new[1:]
    save_npz(path, **arrays)
    record.update(sha256=sha(path), root_state_hex=root_hex, migrated_to_live=list(game.live),
                  migrated_from_live=list(old_live), migrated_utc=utc())
    write_json(path.replace('.npz', '.json'), record)
    return 'migrated'


def migrate_roots(study, old_live):
    game = study.game
    hexes = {}
    for path in sorted(study.path('roots').glob('*.json')):
        doc = read(path)
        for r in doc['roots']:
            with np.load(study.path('bank', r['split'], f"source_{r['source']:05d}.npz")) as z:
                new = z['full_states'][r['frame']]
            old = np.frombuffer(bytes.fromhex(r['state']), 'u1')
            if len(old) != len(new):
                _check(game, old[None], new[None], old_live, f"{path.name} root {r['id']}")
            r['state'] = new.tobytes().hex()
        doc['migrated_utc'] = utc()
        write_json(path, doc)
        hexes[path.stem] = {r['id']: r['state'] for r in doc['roots']}
    return hexes


def main(root, workers):
    study = Study(root)
    if study.path('data').exists() or study.path('closure').exists():
        raise RuntimeError('Datasets or a closure audit exist; migrate before them')
    game = study.game
    old_live = [int(i) for i in study['game_info']['provenance']['live']]
    if not set(old_live) <= set(game.live):
        raise RuntimeError('The current spec must keep every old live field')
    counts = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
        files = sorted(str(p) for p in study.path('bank').glob('*/source_*.npz'))
        out = list(pool.map(migrate_source, [(str(study.root), f, old_live) for f in files], chunksize=4))
        counts['bank'] = {k: out.count(k) for k in ('migrated', 'already')}
        if study.path('roots').exists():
            hexes = migrate_roots(study, old_live)
            tasks = []
            for name, by_id in hexes.items():
                for p in sorted(study.path('rollouts', name).glob('root_*.npz')):
                    tasks.append((str(study.root), str(p), old_live, by_id[int(p.stem.split('_')[1])]))
            out = list(pool.map(migrate_rollout, tasks, chunksize=8))
            counts['rollouts'] = {k: out.count(k) for k in ('migrated', 'already')}
    lock = read(study.path('protocol.lock.json'))
    protocol = dict(study.protocol)
    protocol['game_info'] = dict(protocol['game_info'], state_width=game.state_width, provenance=game.provenance())
    write_json(study.path('protocol.json'), protocol)
    new_sha = sha(study.path('protocol.json'))
    write_json(study.path('protocol.lock.json'), dict(
        protocol_sha256=new_sha, git_head=git_head(), game=game.provenance(), locked_utc=lock['locked_utc'],
        migrations=lock.get('migrations', []) + [dict(utc=utc(), from_live=old_live, to_live=list(game.live),
                                                     counts=counts, previous_lock=lock)]))
    for complete in study.path('rollouts').glob('*/complete.json') if study.path('rollouts').exists() else []:
        doc = read(complete)
        doc.update(roots_sha256=sha(study.path('roots', f"{doc['set']}.json")), protocol_sha256=new_sha,
                   migrated_utc=utc())
        write_json(complete, doc)
    print(json.dumps(dict(counts, live=len(game.live) // 4)), flush=True)
    return counts


def repair_and_migrate(study, files, label, workers):
    """Repair the spec on failing natural trajectories from reset, write it, migrate the study, set the files aside."""
    from ..ale.game import SPECS
    from ..ale.repair import repair_live
    game = study.game
    live, history, accepted = repair_live(game.spec['rom'], list(game.live), files, workers)
    if not accepted or live == list(game.live):
        raise RuntimeError(f'Spec repair did not close the failing trajectories: {history[-1]}')
    path = SPECS / f'{game.name}.json'
    spec = json.loads(path.read_text())
    spec['live'] = live
    spec.setdefault('provenance', {}).setdefault('bank_repairs', []).append(dict(
        study=str(study.root), trajectories=label, live_fields=history[-1]['live_fields'],
        rule='claws.ale.repair (single fields, then minimal combinations) on the failing trajectories', utc=utc()))
    path.write_text(json.dumps(spec, indent=2) + '\n')
    print('spec repaired:', history[-1]['live_fields'], flush=True)
    main(study.root, workers)
    for f in files:
        Path(f).rename(Path(f).with_name('repaired_' + Path(f).name))
    return history
