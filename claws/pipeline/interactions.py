"""Target change signatures, rare-byte classes, budgets and source-balanced picks."""
from collections import Counter, defaultdict

import numpy as np

from .common import packed


def signatures(x, y):
    if x.shape != y.shape or x.ndim != 2:
        raise ValueError('Expected matching projected states')
    return np.packbits(np.asarray(x) != np.asarray(y), axis=1, bitorder='little')


def merge_keys(raw, change_frequency, class_bytes=2):
    """Keep the class_bytes rarest changed targets; collision-free integer IDs (1-based targets)."""
    width = len(change_frequency)
    base = width + 1
    if base ** class_bytes >= 2 ** 64:
        raise ValueError('Class key does not fit in uint64')
    unique, inverse = np.unique(packed(raw), return_inverse=True)
    changed = np.unpackbits(unique.view('u1').reshape(-1, raw.shape[1]), axis=1,
                            bitorder='little')[:, :width].astype(bool)
    order = np.argsort(change_frequency, kind='stable')
    mapping = np.zeros(len(unique), dtype='u8')
    for i, mask in enumerate(changed):
        anchors = np.flatnonzero(mask[order])[:class_bytes]
        key = 0
        for index in sorted(int(order[a]) + 1 for a in anchors):
            key = key * base + index
        mapping[i] = key
    return mapping[np.ravel(inverse)]


def independent_counts(keys, x):
    records = np.empty(len(keys), dtype=[('class', '<u8'), ('state', f'V{x.shape[1]}')])
    records['class'] = keys
    records['state'] = packed(x)
    labels, counts = np.unique(np.unique(records)['class'], return_counts=True)
    return {int(k): int(n) for k, n in zip(labels, counts)}


def allocate_budget(keys, bad, coverage, groups, positive_fraction, cap_fraction=.10):
    labels, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    errors = np.bincount(inverse, weights=bad, minlength=len(labels)).astype(int)
    shrinkage = max(1., float(np.quantile(counts, .75)))
    rows = []
    for key, n, wrong in zip(labels, counts, errors):
        existing = int(coverage.get(int(key), 0))
        priority = wrong / (n + shrinkage) / np.sqrt(existing + shrinkage)
        rows.append(dict(key=int(key), observed_rows=int(n), wrong_rows=int(wrong),
                         error_rate=float(wrong / n), existing_independent_states=existing,
                         priority=float(priority)))
    targets = [r for r in rows if r['wrong_rows']]
    if not targets:
        raise ValueError('No unstable class found on the training candidate pool')
    budget = int(groups * positive_fraction)
    weights = np.array([r['priority'] for r in targets])
    weights /= weights.sum()
    allocation = np.zeros(len(targets), dtype='i8')
    cap = max(1, int(groups * cap_fraction))
    for _ in range(budget):
        possible = allocation < cap
        if not possible.any():
            possible[:] = True
        index = np.argmax(np.where(possible, weights / (allocation + 1), -1))
        allocation[index] += 1
    for row, count in zip(targets, allocation):
        row['positive_state_budget'] = int(count)
    return dict(classes=rows, targets=targets, positive_budget=budget, rate_shrinkage=shrinkage,
                rule='errors/(class rows + Q75 class size)/sqrt(D0 independent states + Q75 class size)')


def balanced_pick(ids, classes, sources, budgets, x, seed, used):
    rng = np.random.default_rng(seed)
    selected, labels, missing = [], [], {}
    for category, budget in sorted(budgets.items(), key=lambda item: (-item[1], item[0])):
        if not budget:
            missing[int(category)] = 0
            continue
        members = ids[classes[ids] == category]
        by_source = defaultdict(list)
        for index in rng.permutation(members):
            by_source[int(sources[index])].append(int(index))
        order = rng.permutation(list(by_source))
        cap = max(1, int(np.ceil(budget * max(.05, 1 / max(1, len(order))))))
        cursor = Counter()
        chosen = 0
        while chosen < budget:
            added = 0
            for source in order:
                if chosen == budget:
                    break
                if cursor[source] >= cap:
                    continue
                values = by_source[source]
                while values:
                    index = values.pop()
                    key = x[index].tobytes()
                    if key in used:
                        continue
                    used.add(key)
                    selected.append(index)
                    labels.append(category)
                    cursor[source] += 1
                    chosen += 1
                    added += 1
                    break
            if not added:
                break
        missing[int(category)] = budget - chosen
    return np.asarray(selected, 'i8'), np.asarray(labels, 'u8'), missing
