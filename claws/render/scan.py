"""Which state bytes change the screen? A sensitivity scan on natural states.

For sampled natural states t >= 1 and one random legal action each: step the rebuilt state, then for every byte of
the renderer state (RAM and the live / screen_live hardware fields) with more than one natural value, resample it
uniformly over its other natural values and step again with the same action. A byte's score is the fraction of
samples whose drawn screen changed; the mean changed-pixel count shows how much it changed.

--write sets the render spec's input: every state column that changed the screen (the model reads only these), and
pixel_bytes: the RAM bytes among them that counterfactual sampling resamples, except rare-phase bytes, which stay
natural (natural_bytes) but are still input. A rare-phase byte redraws most of the screen (mean changed pixels > --phase-pixels) and sits
at one value in at least --phase-share of natural frames, such as a level-transition timer. Resampling it uniformly
would turn most of the data into that rare phase. Check the result by eye on a grid of counterfactual frames.

--coupled sets the spec's coupled_bytes (and skips the scan): groups of pixel bytes that the game keeps equal, such
as copies of one timer. Two pixel bytes are coupled when they are equal in at least --min-equal of natural frames and
at least --lift times more often than independent uniform sampling would make them. Groups are connected components.
Independent sampling would almost never produce these equal combinations, so data.sample() makes them equal half
the time.

  python -m claws.render.scan --game qbert --traces 'DIR/qbert_00[0-6].npz' --samples 400 --out scan.json --write
  python -m claws.render.scan --game qbert --traces 'DIR/qbert_00[0-6].npz' --out coupled.json --coupled
"""
import argparse
import glob
import itertools
import json
import multiprocessing as mp

import numpy as np

from ..utils import seed_int
from .data import SPECS, RenderSim, natural_job

G = {}


def scan_job(job):
    name, rows = job
    sim = RenderSim(name)
    states, support = G['states'], G['support']
    rng = np.random.default_rng(seed_int('render-scan', name, rows[0]))
    changed, pixels = np.zeros(sim.width), np.zeros(sim.width)
    for r in rows:
        base, a = states[r], [rng.choice(sim.game.actions)]
        _, ref, _ = sim.step(base, a)
        for i in range(sim.width):
            other = support[i][support[i] != base[i]]
            if not len(other):
                continue
            s = base.copy()
            s[i] = other[rng.integers(len(other))]
            try:
                _, scr, _ = sim.step(s, a)
            except RuntimeError:  # Stella rejected the rebuilt payload (a hardware field value out of context)
                continue
            d = int((scr != ref).sum())
            changed[i] += d > 0
            pixels[i] += d
    return changed, pixels


def coupled_groups(states, pixel_bytes, min_equal=.3, lift=5.):
    support = {b: np.unique(states[:, b]) for b in pixel_bytes}
    parent = {b: b for b in pixel_bytes}

    def root(x):
        while parent[x] != x:
            x = parent[x]
        return x

    pairs = []
    for i, j in itertools.combinations(pixel_bytes, 2):
        common = np.intersect1d(support[i], support[j])
        independent = len(common) / (len(support[i]) * len(support[j]))
        equal = float(np.mean(states[:, i] == states[:, j]))
        if len(common) > 1 and equal >= min_equal and equal > lift * independent:
            pairs.append(dict(bytes=[int(i), int(j)], equal=round(equal, 3), independent=round(independent, 4)))
            parent[root(i)] = root(j)
    groups = {}
    for b in sorted({b for q in pairs for b in q['bytes']}):
        groups.setdefault(root(b), []).append(b)
    return sorted(groups.values()), pairs


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--game', required=True)
    p.add_argument('--traces', required=True)
    p.add_argument('--samples', type=int, default=400)
    p.add_argument('--workers', type=int, default=40)
    p.add_argument('--out', required=True)
    p.add_argument('--write', action='store_true', help='write pixel_bytes and natural_bytes into the render spec')
    p.add_argument('--phase-pixels', type=float, default=3000)
    p.add_argument('--phase-share', type=float, default=.85)
    p.add_argument('--coupled', action='store_true', help='only find coupled pixel bytes and write coupled_bytes')
    p.add_argument('--min-equal', type=float, default=.3)
    p.add_argument('--lift', type=float, default=5.)
    a = p.parse_args()
    files = sorted(glob.glob(a.traces))
    ctx = mp.get_context('fork')
    with ctx.Pool(min(a.workers, len(files))) as pool:
        rows = pool.map(natural_job, [(a.game, f) for f in files])
    states = np.concatenate([r['states'][1:r['frames']] for r in rows])  # never the last (maybe terminal) frame
    if a.coupled:
        path = SPECS / f'{a.game}.json'
        spec = json.loads(path.read_text())
        groups, pairs = coupled_groups(states, spec['pixel_bytes'], a.min_equal, a.lift)
        json.dump(dict(game=a.game, traces=files, groups=groups, pairs=pairs), open(a.out, 'w'), indent=1)
        spec['coupled_bytes'] = groups
        spec.setdefault('provenance', {})['coupled_bytes'] = (
            f'python -m claws.render.scan --coupled on {len(files)} traces '
            f'(equal in >= {a.min_equal:g} of natural frames and > {a.lift:g}x independent sampling)')
        path.write_text(json.dumps(spec, indent=1) + '\n')
        print(f'{len(pairs)} coupled pairs; groups {groups}')
        return
    sim = RenderSim(a.game)
    G['states'] = states
    G['support'] = [np.unique(states[:, i]) for i in range(sim.width)]
    pick = np.random.default_rng(0).choice(len(states), a.samples, replace=False)
    jobs = [(a.game, list(c)) for c in np.array_split(pick, a.workers)]
    with ctx.Pool(a.workers) as pool:
        res = pool.map(scan_job, jobs)
    changed, pixels = sum(r[0] for r in res), sum(r[1] for r in res)
    share = [np.unique(states[:, i], return_counts=True)[1].max() / len(states) for i in range(sim.width)]
    label = [f'RAM[{i}]' if i < 128 else sim._codec.label(sim.fields[i - 128]) for i in range(sim.width)]
    table = [dict(byte=i, label=label[i], values=len(G['support'][i]), lo=int(G['support'][i].min()), hi=int(G['support'][i].max()),
                  changed=round(changed[i] / a.samples, 4), mean_pixels=round(pixels[i] / max(changed[i], 1), 1),
                  top_share=round(float(share[i]), 3))
             for i in range(sim.width)]
    for t in sorted(table, key=lambda t: -t['changed']):
        if t['changed'] > 0:
            print(t)
    json.dump(dict(game=a.game, traces=files, samples=a.samples, table=table), open(a.out, 'w'), indent=1)
    if a.write:
        ram = [t for t in table if t['byte'] < 128]
        phase = [t['byte'] for t in ram if t['changed'] > 0 and t['mean_pixels'] > a.phase_pixels
                 and t['top_share'] >= a.phase_share]
        path = SPECS / f'{a.game}.json'
        spec = json.loads(path.read_text())
        spec['pixel_bytes'] = [t['byte'] for t in ram if t['changed'] > 0 and t['byte'] not in phase]
        spec['natural_bytes'] = phase
        spec['input'] = [t['byte'] for t in table if t['changed'] > 0]
        spec['input_labels'] = [t['label'] for t in table if t['changed'] > 0]
        spec.setdefault('provenance', {})['pixel_bytes'] = (
            f'python -m claws.render.scan --samples {a.samples} --write on {len(files)} traces '
            f'(phase: > {a.phase_pixels:g} pixels and top share >= {a.phase_share:g})')
        path.write_text(json.dumps(spec, indent=1) + '\n')
        print(f'{len(spec["input"])} input columns of {sim.width}; {len(spec["pixel_bytes"])} pixel bytes; '
              f'natural (phase) bytes {phase}')


if __name__ == '__main__':
    main()
