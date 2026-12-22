"""D0 coverage, pool eligibility and D0-only teacher scores."""
import time

import numpy as np

from .common import Study, arrays, packed, read, sha, utc, write_json
from .interactions import independent_counts, merge_keys, signatures

CHUNK = 250000


def prepare(root_dir):
    study = Study(root_dir)
    out = study.path('catalog')
    if (out / 'complete.json').exists():
        return read(out / 'complete.json')
    sel = study['selection']
    run = study.tracker('catalog', out, sel)
    began = time.monotonic()
    try:
        d0 = arrays(study.path('data', 'd0'), ['x', 'y'])
        frequency = (np.asarray(d0['x']) != np.asarray(d0['y'])).mean(0)
        classes0 = merge_keys(signatures(d0['x'], d0['y']), frequency, sel['class_bytes'])
        support = independent_counts(classes0, d0['x'])
        reserved = np.unique(np.concatenate([packed(np.load(study.path('data', s, 'x.npy'), mmap_mode='r'))
                                             for s in sel['reserved_sets']]))
        np.save(out / 'reserved_states.npy', reserved)
        pool = arrays(study.path('data', 'pool'), ['x', 'y', 'state'])
        pool_split = read(study.path('data', 'pool', 'manifest.json'))['split']
        if pool_split != 'train':
            raise ValueError('The candidate pool must come from the train bank only')
        n = len(pool['x'])
        classes = np.lib.format.open_memmap(out / 'classes.npy', mode='w+', dtype='u8', shape=(n,))
        eligible = np.lib.format.open_memmap(out / 'eligible.npy', mode='w+', dtype='?', shape=(n,))
        for begin in range(0, n, CHUNK):
            sl = slice(begin, min(n, begin + CHUNK))
            nonterminal = ~study.game.terminal(np.asarray(pool['state'][sl]))
            eligible[sl] = nonterminal & ~np.isin(packed(pool['x'][sl]), reserved)
            classes[sl] = merge_keys(signatures(pool['x'][sl], pool['y'][sl]), frequency, sel['class_bytes'])
            run.log(dict(rows=sl.stop))
        classes.flush()
        eligible.flush()
        result = dict(rows=n, eligible_rows=int(eligible.sum()), change_frequency=frequency.tolist(),
                      existing_independent_states=support, D0_classes=len(support), reserved_states=len(reserved),
                      reserved_sets=sel['reserved_sets'], exclusion=sel['rules']['exclusion'],
                      pool_manifest_sha256=sha(study.path('data', 'pool', 'manifest.json')),
                      data_manifests={s: sha(study.path('data', s, 'manifest.json')) for s in sel['reserved_sets']},
                      hashes={p.name: sha(p) for p in out.glob('*.npy')}, protocol_sha256=study.protocol_sha,
                      completed_utc=utc(),
                      seconds=time.monotonic() - began)
        write_json(out / 'complete.json', result)
        run.summary.update(dict(rows=n, eligible_rows=result['eligible_rows']))
        print({k: result[k] for k in ('rows', 'eligible_rows', 'D0_classes', 'reserved_states')}, flush=True)
        return result
    finally:
        run.finish()


def teacher_path(study):
    return study.path('runs', 'teacher', 'last.pt')


def score(root_dir, rank, world, batch):
    import torch
    from ..model.world_model import autocast, load
    study = Study(root_dir)
    device = torch.device('cuda', 0) if torch.cuda.is_available() else torch.device('cpu')
    torch.backends.cuda.matmul.allow_tf32 = False
    run_dir = study.path('runs', 'teacher')
    complete = read(run_dir / 'complete.json')
    if not complete['completed'] or complete['checkpoint_sha256'] != sha(teacher_path(study)):
        raise ValueError('Teacher run incomplete or checkpoint changed')
    model, payload = load(teacher_path(study), device, 'ema')
    if payload['config']['arm'] != 'd0':
        raise ValueError('Teacher must be trained on D0 only')
    profile = payload['config']['training']
    forward = torch.compile(model) if profile.get('compile') and device.type == 'cuda' else model
    eligible = np.load(study.path('catalog', 'eligible.npy'), mmap_mode='r')
    ids = np.array_split(np.flatnonzero(eligible), world)[rank]
    pool = arrays(study.path('data', 'pool'), ['x', 'y', 'a', 'k'])
    confidence = np.empty(len(ids), 'f4')
    wrong = np.empty(len(ids), '?')
    out = study.path('confidence')
    out.mkdir(exist_ok=True)
    began = last = time.monotonic()
    with torch.inference_mode():
        for begin in range(0, len(ids), batch):
            take = ids[begin:begin + batch]
            count = len(take)
            padded = np.resize(take, batch)  # fixed shapes: one compiled graph
            x, a, k, y = (torch.tensor(np.asarray(pool[key][padded]), device=device) for key in ('x', 'a', 'k', 'y'))
            with autocast(device, profile):
                logits = forward(x, a, k)
            probabilities = logits.float().softmax(-1).gather(2, y.long()[:, :, None]).squeeze(-1)
            confidence[begin:begin + count] = probabilities.amin(1)[:count].cpu().numpy()
            wrong[begin:begin + count] = (logits.argmax(-1) != y).any(1)[:count].cpu().numpy()
            if time.monotonic() - last > 30:
                write_json(out / f'progress_{rank}.json', dict(rows=begin + count, total=len(ids),
                                                              seconds=time.monotonic() - began))
                last = time.monotonic()
    np.savez(out / f'shard_{rank}.npz', ids=ids, p_true_min=confidence, wrong=wrong)
    write_json(out / f'shard_{rank}.json', dict(rows=len(ids), sha256=sha(out / f'shard_{rank}.npz'),
               teacher_sha256=sha(teacher_path(study)), completed_utc=utc(), seconds=time.monotonic() - began))


def merge(root_dir, world):
    study = Study(root_dir)
    n = read(study.path('catalog', 'complete.json'))['rows']
    confidence = np.ones(n, 'f4')
    wrong = np.zeros(n, '?')
    seen = np.zeros(n, '?')
    teacher = sha(teacher_path(study))
    for rank in range(world):
        path = study.path('confidence', f'shard_{rank}.npz')
        record = read(path.with_suffix('.json'))
        if sha(path) != record['sha256'] or record['teacher_sha256'] != teacher:
            raise ValueError('Teacher score shard changed')
        with np.load(path) as z:
            ids = z['ids']
            if seen[ids].any():
                raise ValueError('Overlapping score shards')
            confidence[ids] = z['p_true_min']
            wrong[ids] = z['wrong']
            seen[ids] = True
    eligible = np.load(study.path('catalog', 'eligible.npy'))
    if not np.array_equal(seen, eligible):
        raise ValueError('Teacher scoring did not cover every eligible row')
    np.save(study.path('confidence', 'p_true_min.npy'), confidence)
    np.save(study.path('confidence', 'wrong.npy'), wrong)
    threshold = study['selection']['uncertain_threshold']
    result = dict(rows=n, scored=int(seen.sum()), uncertain_rows=int(((confidence < threshold) & eligible).sum()),
                  wrong_rows=int(wrong.sum()), teacher_sha256=teacher,
                  hashes={k: sha(study.path('confidence', f'{k}.npy')) for k in ('p_true_min', 'wrong')},
                  completed_utc=utc())
    write_json(study.path('confidence', 'complete.json'), result)
    print({k: result[k] for k in ('scored', 'uncertain_rows', 'wrong_rows')}, flush=True)
