"""Post-training decomposition with a game-independent event definition.

Event bytes = targets whose D0 change frequency lies in (0, event_max_change_frequency].
A row is an event if any event byte changes; an entry if an event byte leaves its D0 modal value.
"""
import numpy as np

from .common import read, sha, utc, write_json


def event_spec(study):
    path = study.path('data', 'd0', 'events.json')
    if path.exists():
        return read(path)
    x = np.load(study.path('data', 'd0', 'x.npy'), mmap_mode='r')
    y = np.load(study.path('data', 'd0', 'y.npy'), mmap_mode='r')
    frequency = np.zeros(x.shape[1])
    counts = np.zeros((x.shape[1], 256), 'i8')
    for begin in range(0, len(x), 1000000):
        a, b = np.asarray(x[begin:begin + 1000000]), np.asarray(y[begin:begin + 1000000])
        frequency += (a != b).sum(0)
        for j in range(x.shape[1]):
            counts[j] += np.bincount(a[:, j], minlength=256)
    frequency /= len(x)
    limit = study['evaluation']['event_max_change_frequency']
    events = [int(j) for j in np.flatnonzero((frequency > 0) & (frequency <= limit))]
    spec = dict(event_targets=events, modes=[int(counts[j].argmax()) for j in events],
                change_frequency=[float(frequency[j]) for j in events], limit=limit,
                rule=study['evaluation']['event_rule'], entry_rule=study['evaluation']['entry_rule'],
                d0_manifest_sha256=sha(study.path('data', 'd0', 'manifest.json')), created_utc=utc())
    write_json(path, spec)
    return spec


def decompose(x, y, prediction, spec):
    x, y, prediction = np.asarray(x), np.asarray(y), np.asarray(prediction)
    errors = prediction != y
    wrong = errors.any(1)
    watched = np.asarray(spec['event_targets'], 'i8')
    modes = np.asarray(spec['modes'], 'u1')
    changed = y[:, watched] != x[:, watched]
    predicted = prediction[:, watched] != x[:, watched]
    event = changed.any(1)
    entry = ((x[:, watched] == modes) & (y[:, watched] != modes)).any(1)
    groups = {}
    for name, mask in [('event', event), ('non_event', ~event), ('event_entry', entry)]:
        count = int(mask.sum())
        bad = int((wrong & mask).sum())
        groups[name] = dict(rows=count, wrong_rows=bad, wrong_rate=bad / count if count else None)
    fields = {}
    for j in watched.tolist():
        c = x[:, j] != y[:, j]
        old = prediction[:, j] == x[:, j]
        bad = errors[:, j]
        fields[str(j)] = dict(wrong=int(bad.sum()), missed_update=int((bad & c & old).sum()),
                              spurious_update=int((bad & ~c).sum()), wrong_updated_value=int((bad & c & ~old).sum()))
    return dict(rows=len(x), wrong_rows=int(wrong.sum()), wrong_rate=float(wrong.mean()) if len(x) else None,
                byte_errors=errors.sum(0).tolist(), groups=groups,
                false_positive_rows=int((~event & predicted.any(1)).sum()),
                missed_event_rows=int((event & (changed & ~predicted).any(1)).sum()),
                missed_entire_event_rows=int((event & ~predicted.any(1)).sum()),
                event_byte_patterns=fields, event_targets=spec['event_targets'],
                event_rule=spec['rule'], entry_rule=spec['entry_rule'])
