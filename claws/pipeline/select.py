"""Selection of natural pool states (rare transitions, teacher-uncertain states, background), then every-legal-action
expansion of each selected state."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np

from .common import Study, arrays, packed, read, sha, utc, write_json
from .dataset import check_interface, conditions
from .interactions import allocate_budget, balanced_pick


def background(rng, eligible, x, used, count):
    picked = []
    for index in rng.permutation(eligible):
        if len(picked) == count:
            break
        key = x[index].tobytes()
        if key in used:
            continue
        used.add(key)
        picked.append(int(index))
    if len(picked) != count:
        raise ValueError('Insufficient natural background in the pool')
    return picked


def choose(root_dir, arm):
    study = Study(root_dir)
    out = study.path('selection', arm)
    if (out / 'complete.json').exists():
        return read(out / 'complete.json')
    sel = study['selection']
    spec = sel['arms'][arm]
    out.mkdir(parents=True, exist_ok=True)
    run = study.tracker(f'selection-{arm}', out, dict(sel, arm=arm, **spec))
    try:
        pool = arrays(study.path('data', 'pool'), ['x', 'source', 'root'])
        x = np.asarray(pool['x'])
        classes = np.load(study.path('catalog', 'classes.npy'), mmap_mode='r')
        eligible = np.load(study.path('catalog', 'eligible.npy'))
        eligible = np.flatnonzero(eligible)
        groups = spec['states']
        rng = np.random.default_rng(spec['seed'])
        redistribution, uncertain, labels, positive = [], np.zeros(0, 'i8'), np.zeros(0, 'u8'), np.zeros(0, 'i8')
        teacher = None
        if spec['positive_fraction'] == 0 and not spec['uncertain']:
            used = set()
            rest = background(rng, eligible, x, used, groups)
        else:
            confidence = np.load(study.path('confidence', 'p_true_min.npy'), mmap_mode='r')
            wrong = np.load(study.path('confidence', 'wrong.npy'), mmap_mode='r')
            teacher = read(study.path('confidence', 'complete.json'))['teacher_sha256']
            if spec['uncertain']:
                uncertain = eligible[confidence[eligible] < sel['uncertain_threshold']]
                uncertain = uncertain[np.argsort(confidence[uncertain], kind='stable')]
                _, first = np.unique(packed(x[uncertain]), return_index=True)  # most uncertain copy of each state
                uncertain = uncertain[np.sort(first)][:int(groups * spec['uncertain_fraction'])]
            used = {x[i].tobytes() for i in uncertain}
            if spec['positive_fraction'] > 0:
                coverage = read(study.path('catalog', 'complete.json'))['existing_independent_states']
                plan = allocate_budget(classes[eligible], wrong[eligible], {int(k): v for k, v in coverage.items()},
                                       groups, spec['positive_fraction'], sel['class_cap_fraction'])
                write_json(out / 'categories.json', plan)
                budgets = {r['key']: r['positive_state_budget'] for r in plan['targets']}
                positive, labels, missing = balanced_pick(eligible, classes, pool['source'], budgets, x,
                                                          spec['seed'] + 10, used)
                exhausted = set()
                for attempt in range(len(budgets) + 1):
                    short = sum(missing.values())
                    if not short:
                        break
                    exhausted.update(k for k, v in missing.items() if v)
                    donors = {k: v for k, v in budgets.items() if k not in exhausted and v}
                    if not donors:
                        break
                    total = sum(donors.values())
                    extra = {k: int(short * v / total) for k, v in donors.items()}
                    for key in sorted(donors, key=lambda k: (-donors[k], k))[:short - sum(extra.values())]:
                        extra[key] += 1
                    more, keys, missing = balanced_pick(eligible, classes, pool['source'], extra, x,
                                                        spec['seed'] + 11 + attempt, used)
                    positive = np.r_[positive, more]
                    labels = np.r_[labels, keys]
                    redistribution.append(dict(shortfall=short, added=len(more)))
                if len(positive) != plan['positive_budget']:
                    write_json(out / 'shortfall.json', dict(required=plan['positive_budget'], available=len(positive),
                                                            expand_pool_required=True, background_fill=False))
                    raise ValueError('Not enough independent class positives; expand the natural pool')
            rest = background(rng, eligible, x, used, groups - len(positive) - len(uncertain))
        ids = np.r_[positive, uncertain, np.asarray(rest, 'i8')].astype('i8')
        roles = np.array(['positive'] * len(positive) + ['uncertain'] * len(uncertain) + ['background'] * len(rest))
        if len(ids) != groups or len(np.unique(packed(x[ids]))) != groups:
            raise ValueError('Selection size or uniqueness failed')
        np.save(out / 'ids.npy', ids)
        np.save(out / 'roles.npy', roles)
        np.save(out / 'positive_classes.npy', labels)
        result = dict(arm=arm, spec=spec, states=groups, rows=groups * len(study.game.actions),
                      role_counts=dict(Counter(roles.tolist())), positive_shortfall_redistribution=redistribution,
                      eligible_rows=len(eligible), sources=len(np.unique(pool['source'][ids])),
                      roots=len(np.unique(pool['root'][ids])), teacher_sha256=teacher,
                      catalog_sha256=sha(study.path('catalog', 'complete.json')),
                      deduplication='Exact projected state, before all-action expansion',
                      hashes={q.name: sha(q) for q in out.glob('*.npy')}, completed_utc=utc())
        write_json(out / 'complete.json', result)
        run.summary.update(dict(states=groups, **result['role_counts']))
        print(arm, result['role_counts'], flush=True)
        return result
    finally:
        run.finish()


def expand_root(task):
    root_dir, root_id, jobs = task
    study = Study(root_dir)
    game = study.game
    pool = arrays(study.path('data', 'pool'), ['state', 'y', 'k', 'step'])
    record = read(study.path('rollouts', 'pool', f'root_{root_id:06d}.json'))
    if sha(study.path('rollouts', 'pool', f'root_{root_id:06d}.npz')) != record['sha256']:
        raise ValueError('Natural ancestor changed')
    last = max(int(pool['step'][i]) for _, i in jobs)
    initial = np.frombuffer(bytes.fromhex(record['root_state_hex']), 'u1')
    states, k, _, _ = game.replay(initial, np.asarray(record['action_path'][:last + 1], 'u1'))
    k = conditions(game, states[:-1], k)
    for _, index in jobs:
        frame = int(pool['step'][index])
        if not (np.array_equal(states[frame], pool['state'][index])
                and np.array_equal(game.project(states[frame + 1]), pool['y'][index])
                and np.array_equal(k[frame], pool['k'][index])):
            raise ValueError('Selected state fails natural ancestry replay')
    indices = np.asarray([i for _, i in jobs], 'i8')
    m = len(game.actions)
    before = np.repeat(np.asarray(pool['state'][indices]), m, axis=0)
    raw = np.tile(np.asarray(game.actions, 'u1'), len(indices))
    following, condition, reward, terminal = game.step(before, raw)
    rows = (np.asarray([g for g, _ in jobs])[:, None] * m + np.arange(m)).ravel()
    return rows, dict(x=game.project(before), y=game.project(following),
                      a=np.tile(np.arange(m, dtype='u1'), len(indices)), k=conditions(game, before, condition),
                      reward=reward, terminal=terminal, state=before)


def expand(root_dir, arm, workers):
    study = Study(root_dir)
    game = study.game
    out = study.path('supplements', arm)
    if (out / 'manifest.json').exists():
        return read(out / 'manifest.json')
    check_interface(study)
    ids = np.load(study.path('selection', arm, 'ids.npy'))
    pool = arrays(study.path('data', 'pool'), ['root', 'source', 'x', 'k'])
    m = len(game.actions)
    n = len(ids) * m
    out.mkdir(parents=True, exist_ok=True)
    shapes = dict(x=('u1', (game.target_width,)), y=('u1', (game.target_width,)), a=('u1', ()),
                  k=('u1', (pool['k'].shape[1],)), reward=('i4', ()), terminal=('?', ()),
                  state=('u1', (game.state_width,)))
    values = {key: np.lib.format.open_memmap(out / f'{key}.npy', mode='w+', dtype=d, shape=(n, *s))
              for key, (d, s) in shapes.items()}
    by_root = defaultdict(list)
    for group, index in enumerate(ids):
        by_root[int(pool['root'][index])].append((group, int(index)))
    run = study.tracker(f'expansion-{arm}', out, dict(states=len(ids), actions=list(game.actions),
                        selection_sha256=sha(study.path('selection', arm, 'complete.json'))))
    try:
        tasks = [(str(study.root), r, jobs) for r, jobs in sorted(by_root.items())]
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as executor:
            for i, (rows, columns) in enumerate(executor.map(expand_root, tasks)):
                for key in values:
                    values[key][rows] = columns[key]
                if i % 64 == 0:
                    run.log(dict(roots_completed=i + 1))
        for value in values.values():
            value.flush()
        np.save(out / 'candidate_ids.npy', ids)
        np.save(out / 'source.npy', np.asarray(pool['source'][ids]))
        manifest = dict(arm=arm, states=len(ids), rows=n, actions_dense_to_raw=list(game.actions),
                        natural_ancestry_replay_verified=True, every_selected_state_all_actions=True,
                        selection_sha256=sha(study.path('selection', arm, 'complete.json')),
                        game=game.provenance(), target_indices=list(game.target_indices), arrays=list(values),
                        hashes={p.name: sha(p) for p in out.glob('*.npy')},
                        completed_utc=utc())
        write_json(out / 'manifest.json', manifest)
        print(arm, n, 'rows', flush=True)
        return manifest
    finally:
        run.finish()
