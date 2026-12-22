"""Model arrays per root set: x, y (target bytes), a (dense), k (conditions), full state, lineage.

k = the hardware bytes the game's spec gives the model (condition_indices), then the per-frame condition the
simulator returns with the step (the synthetic test game's hidden draw; empty for ALE games). The interface (target and
condition layout) is written into the manifest: it can be re-derived from the frozen rollouts after a new closure
audit, without collecting again.
"""
import time

import numpy as np

from .common import Study, read, sha, utc, write_json


def hardware(game):
    return tuple(getattr(game, 'condition_indices', ()))


def interface(game):
    return dict(target_indices=list(game.target_indices), condition=dict(
        hardware_state_positions=list(hardware(game)), step_condition_width=game.condition_width,
        layout='k = state[hardware_state_positions] ++ step condition'))


def conditions(game, states, step_condition):
    """The k column: hardware bytes of the current states ++ step condition."""
    return np.concatenate([np.asarray(states)[:, list(hardware(game))], np.asarray(step_condition)],
                          axis=1).astype('u1')


def check_interface(study):
    """Arrays built later (supplements) must use the target bytes the datasets were built with."""
    recorded = read(study.path('data', 'd0', 'manifest.json'))['interface']['target_indices']
    if recorded != list(study.game.target_indices):
        raise ValueError('The game target differs from the one the datasets were built with')


def specs(game, n):
    width = len(hardware(game)) + game.condition_width
    return dict(x=('u1', (n, game.target_width)), y=('u1', (n, game.target_width)), a=('u1', (n,)),
                k=('u1', (n, width)), state=('u1', (n, game.state_width)),
                reward=('i4', (n,)), terminal=('?', (n,)), segment=('u1', (n,)), trajectory=('i4', (n,)),
                step=('u4', (n,)), root=('i4', (n,)), source=('i4', (n,)))


def assemble(root_dir, name):
    study = Study(root_dir)
    game = study.game
    out = study.path('data', name)
    if (out / 'manifest.json').exists():
        return read(out / 'manifest.json')
    complete = read(study.path('rollouts', name, 'complete.json'))
    roots = read(study.path('roots', f'{name}.json'))['roots']
    n = complete['rows']
    out.mkdir(parents=True, exist_ok=True)
    data = {key: np.lib.format.open_memmap(out / f'{key}.npy', mode='w+', dtype=d, shape=s)
            for key, (d, s) in specs(game, n).items()}
    cursor = 0
    began = time.monotonic()
    for t, r in enumerate(roots):
        path = study.path('rollouts', name, f'root_{r["id"]:06d}.npz')
        record = read(path.with_suffix('.json'))
        if sha(path) != record['sha256']:
            raise ValueError(f'Changed rollout {path}')
        with np.load(path) as z:
            rows = len(z['a'])
            sl = slice(cursor, cursor + rows)
            data['x'][sl] = game.project(z['state'])
            data['y'][sl] = game.project(z['following'])
            data['a'][sl] = game.dense(z['a'])
            data['k'][sl] = conditions(game, z['state'], z['condition'])
            for key in ('state', 'reward', 'terminal', 'segment'):
                data[key][sl] = z[key]
            data['trajectory'][sl] = t
            data['step'][sl] = np.arange(rows)
            data['root'][sl] = r['id']
            data['source'][sl] = r['source']
            if rows > 1 and not np.array_equal(data['y'][cursor:cursor + rows - 1], data['x'][cursor + 1:cursor + rows]):
                raise ValueError('Temporal discontinuity inside a rollout')
        cursor += rows
    if cursor != n:
        raise ValueError('Row count differs from the rollout manifest')
    for value in data.values():
        value.flush()
    manifest = dict(set=name, rows=n, trajectories=len(roots), sources=len({r['source'] for r in roots}),
                    split=study['sets'][name]['split'], arrays=list(data),
                    array_sha256={key: sha(out / f'{key}.npy') for key in data},
                    rollouts_sha256=sha(study.path('rollouts', name, 'complete.json')),
                    game=study.game.provenance(), interface=interface(game), protocol_sha256=study.protocol_sha,
                    created_utc=utc(), seconds=time.monotonic() - began)
    write_json(out / 'manifest.json', manifest)
    return manifest


def conflicts(study, names):
    """Identical model inputs (x, a, k) must have identical targets."""
    values, targets = [], []
    for name in names:
        d = {key: np.load(study.path('data', name, f'{key}.npy'), mmap_mode='r') for key in ('x', 'a', 'k', 'y')}
        values.append(np.c_[d['x'], d['a'], d['k']])
        targets.append(np.asarray(d['y']))
    x = np.ascontiguousarray(np.concatenate(values))
    y = np.concatenate(targets)
    keys = x.view(np.dtype((np.void, x.shape[1]))).reshape(-1)
    order = np.argsort(keys, kind='stable')
    equal = keys[order[:-1]] == keys[order[1:]]
    candidate = np.flatnonzero(equal)
    bad = []
    for begin in range(0, len(candidate), 100000):
        pos = candidate[begin:begin + 100000]
        wrong = np.any(y[order[pos]] != y[order[pos + 1]], axis=1)
        bad.extend(zip(order[pos[wrong]].tolist(), order[pos[wrong] + 1].tolist()))
    return dict(sets=names, rows=len(x), duplicate_adjacent_inputs=int(equal.sum()),
                unique_inputs=int(len(x) - equal.sum()), conflicting_adjacent_pairs=len(bad), examples=bad[:10])


def main(root_dir, names):
    study = Study(root_dir)
    for name in names:
        m = assemble(root_dir, name)
        print(name, m['rows'], 'rows', m['trajectories'], 'trajectories', flush=True)
    if all(study.path('data', s, 'manifest.json').exists() for c in study['conflict_checks'] for s in c):
        result = {'+'.join(c): conflicts(study, c) for c in study['conflict_checks']}
        write_json(study.path('data', 'conflicts.json'), result)
        if any(r['conflicting_adjacent_pairs'] for r in result.values()):
            raise ValueError('Transition conflicts: the model input is not sufficient; see data/conflicts.json')
        print({k: v['unique_inputs'] for k, v in result.items()}, flush=True)
