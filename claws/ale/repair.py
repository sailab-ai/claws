"""Exhaustive check (and repair) of an ALE spec's live fields along natural trajectories.

The sampled audit (audit.py) can miss rare frames such as level transitions. This tool replays whole
trajectories from reset in plain ALE and, at EVERY frame t >= 1, rebuilds the state from its compact form (RAM + the
live fields, written into the warm template exactly as game.py does), steps it with the natural action and
compares RAM + live fields, reward and game over with the natural next frame.

For each failing frame it records which single 4-byte fields (among those in which the natural state differs from
the template) make the frame exact, and a minimal sufficient set: start from all those fields and drop each one
that is not needed (some frames need several at once, e.g. CPU fields on a frame whose boundary falls mid-kernel).
--repair adds the union of the failing frames' minimal sets and rescans, until every frame passes. Adding single
fields one at a time is not monotone (a field from the natural state can make a partly rebuilt hardware state
inconsistent), while the union of sufficient sets converges: the complete natural snapshot is always exact.
With --screen, a frame is exact only if the screen drawn while stepping matches too, so pixel-only hardware
fields (TIA registers kept across frames) are found as well.

  python -m claws.ale.repair --rom alien --traces 'DIR/*.npz' [--live 6806,...] [--repair] --out f.json
  (trace npz from reset: 'actions' or 'raw_actions'; the live offsets default to the spec of the rom)
"""
import argparse
import glob
import json
import multiprocessing as mp
from collections import Counter
from pathlib import Path

import numpy as np

from .state import Codec, episode_start, make_ale, payload, reconstruct

SPECS = Path(__file__).resolve().parent / 'specs'


def spec_live(rom):
    for p in SPECS.glob('*.json'):
        spec = json.loads(p.read_text())
        if spec['rom'] == rom:
            return p.stem, [int(o) for o in spec['live']]
    raise KeyError(rom)


def scan(job):
    rom, path, live, screen = (*job, False) if len(job) == 3 else job
    z = np.load(path)
    actions = z['actions'] if 'actions' in z.files else z['raw_actions']
    recorded = z['ram'] if 'ram' in z.files else (z['full_states'][:, :128] if 'full_states' in z.files else None)
    diverged = None  # first frame where the recorded (adapter-produced) RAM differs from natural ALE
    natural, warm = episode_start(rom), make_ale(rom)
    codec, template = Codec(natural), payload(warm)
    tw = np.frombuffer(template, 'u1')
    noop = int(natural.getMinimalActionSet()[0])
    failures, fixes, combos, n = [], Counter(), Counter(), 0
    for t, a in enumerate(actions):
        if recorded is not None and diverged is None and not np.array_equal(np.asarray(natural.getRAM()), recorded[t]):
            diverged = t
        body = payload(natural)
        r = natural.act(int(a))
        nxt, over = np.frombuffer(payload(natural), 'u1'), natural.game_over()
        shown = natural.getScreen() if screen else None
        if t == 0:
            continue  # the reset frame is reproduced cold, never restored
        n += 1
        s = np.frombuffer(body, 'u1')

        def exact(extra):
            fields = list(live) + list(extra)
            use = np.r_[codec.ram_bytes, np.asarray(fields, int)].astype(int)
            try:
                warm.restoreState(codec.state(template))  # the simulator's canonical restore (game.py)
                warm.act(noop)
                warm.restoreState(codec.state(reconstruct(template, codec, fields, s[use])))
            except RuntimeError:  # Stella rejected the rebuilt payload
                return False
            rr = warm.act(int(a))
            got = np.frombuffer(payload(warm), 'u1')
            return (np.array_equal(got[use], nxt[use]) and rr == r and warm.game_over() == over
                    and (shown is None or np.array_equal(warm.getScreen(), shown)))

        if exact([]):
            continue
        fields = sorted({codec.word(int(i)) for i in np.flatnonzero(s != tw)
                         if not (codec.ram_offset <= i < codec.ram_offset + 512) and int(i) not in live})
        good = [f[0] for f in fields if exact(list(f))]
        combo = []
        if exact([i for f in fields for i in f]):
            combo = list(fields)
            for f in list(combo):
                trial = [g for g in combo if g != f]
                if exact([i for g in trial for i in g]):
                    combo = trial
            combos[tuple(f[0] for f in combo)] += 1
        failures.append(dict(t=t, fixes=[codec.label(f) for f in good], combination=[codec.label(f[0]) for f in combo]))
        fixes.update(good)
    return dict(path=Path(path).name, frames=n, failures=failures, fixes=dict(fixes),
                combinations={','.join(map(str, k)): v for k, v in combos.items()}, recorded_diverges_at=diverged)


def check(rom, live, files, workers, screen=False):
    with mp.get_context('fork').Pool(workers) as pool:
        rows = pool.map(scan, [(rom, f, live, screen) for f in files], chunksize=1)
    fixes, combos = Counter(), Counter()
    for r in rows:
        fixes.update({int(k): v for k, v in r['fixes'].items()})
        combos.update({tuple(int(x) for x in k.split(',')): v for k, v in r['combinations'].items() if k})
    return rows, fixes, combos


def repair_live(rom, live, files, workers, repair=True, max_rounds=20, screen=False):
    """Check (and with repair, extend) a live set on trajectories; returns (live, history, accepted)."""
    codec = Codec(make_ale(rom, warm=False))
    live, history = list(live), []
    for _ in range(max_rounds):
        rows, fixes, combos = check(rom, live, files, workers, screen)
        failing = sum(len(r['failures']) for r in rows)
        history.append(dict(live_fields=[codec.label(o) for o in live[::4]], frames=sum(r['frames'] for r in rows),
                            failing_frames=failing,
                            recorded_divergence={r['path']: r['recorded_diverges_at'] for r in rows
                                                 if r['recorded_diverges_at'] is not None},
                            first=[(r['path'], r['failures'][0]) for r in rows if r['failures']][:5],
                            fixes={codec.label(k): v for k, v in fixes.most_common(8)},
                            combinations={'+'.join(codec.label(o) for o in k): v for k, v in combos.most_common(4)}))
        print(history[-1]['failing_frames'], 'failing frames;', history[-1]['fixes'], history[-1]['combinations'],
              flush=True)
        if not failing or not repair or not (fixes or combos):
            break
        add = sorted({o for k in combos for o in k}) or [fixes.most_common(1)[0][0]]
        live = sorted(set(live) | {i for o in add for i in codec.word(o)})
    return live, history, history[-1]['failing_frames'] == 0


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--rom', required=True)
    p.add_argument('--traces', required=True, nargs='+', help='glob(s) of trajectory npz files from reset')
    p.add_argument('--live', help='comma-separated live payload offsets (default: the spec)')
    p.add_argument('--repair', action='store_true')
    p.add_argument('--screen', action='store_true', help='a frame is exact only if its screen matches too')
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    name, live = spec_live(a.rom)
    if a.live:
        live = [int(x) for x in a.live.split(',')]
    files = sorted(f for g in a.traces for f in glob.glob(g))
    live, history, accepted = repair_live(a.rom, live, files, a.workers, a.repair, screen=a.screen)
    Path(a.out).write_text(json.dumps(dict(rom=a.rom, spec=name, traces=files, live=live, screen=a.screen, accepted=accepted,
                                           history=history), indent=1))


if __name__ == '__main__':
    main()
