"""Frozen root sets: uniform bank source, then uniform eligible frame.

Sets drawn from the same split never share a (source, frame). Each root keeps its full state.
"""
import random

import numpy as np

from .common import Study, read, sha, utc, write_json


class Sampler:
    def __init__(self, study, split):
        with np.load(study.path('bank', f'index_{split}.npz')) as z:
            self.frames, self.offsets, self.sources = z['frames'], z['offsets'], z['sources']
        self.study, self.split = study, split
        self.used = set()
        self.nonempty = [i for i in range(len(self.sources)) if self.offsets[i + 1] > self.offsets[i]]
        if not self.nonempty:
            raise ValueError(f'No eligible bank frames in {split}')

    def candidates(self, i):
        return self.frames[self.offsets[i]:self.offsets[i + 1]]

    def draw(self, rng, i=None):
        while True:
            source = rng.choice(self.nonempty) if i is None else i
            frames = self.candidates(source)
            frame = int(frames[rng.randrange(len(frames))])
            if (source, frame) not in self.used:
                break
            # Resample the frame inside the chosen source (keeps two-stage sampling uniform over sources).
            remaining = [int(f) for f in frames if (source, int(f)) not in self.used]
            if remaining:
                frame = remaining[rng.randrange(len(remaining))]
                break
            if i is not None:
                raise RuntimeError(f'Source {source} has no unused eligible frame')
        self.used.add((source, frame))
        return source, frame

    def state(self, source, frame):
        index = int(self.sources[source])
        with np.load(self.study.path('bank', self.split, f'source_{index:05d}.npz')) as z:
            return index, z['full_states'][frame]


def draw(root):
    study = Study(root)
    samplers = {}
    summary = {}
    for name, spec in study['sets'].items():
        out = study.path('roots', f'{name}.json')
        split = spec['split']
        sampler = samplers.setdefault(split, Sampler(study, split))
        if out.exists():
            for r in read(out)['roots']:
                sampler.used.add((r['source_position'], r['frame']))
            continue
        rng = random.Random(f"{study['namespace']}/roots/{name}")
        if 'per_source' in spec:
            picks = [sampler.draw(rng, i) for i in sampler.nonempty for _ in range(spec['per_source'])]
        else:
            picks = [sampler.draw(rng) for _ in range(spec['roots'])]
        roots = []
        for i, (position, frame) in enumerate(picks):
            source, state = sampler.state(position, frame)
            roots.append(dict(id=i, split=split, source=source, source_position=position, frame=frame,
                              state=state.tobytes().hex()))
        write_json(out, dict(set=name, split=split, roots=roots, sampling=(
            'every source, per_source frames each' if 'per_source' in spec else 'uniform source then uniform frame'),
            without_replacement_within_split=True, bank_index_sha256=sha(study.path('bank', f'index_{split}.npz')),
            created_utc=utc()))
        summary[name] = dict(roots=len(roots), sources=len({r['source'] for r in roots}))
    print(summary, flush=True)
    return summary
