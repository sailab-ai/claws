"""Target-byte selection by closure audit on the study's frozen rollouts (ALE games).

Question: do the selected RAM bytes, the conditions (the live hardware bytes of the current state, plus any step
condition) and the action determine the next selected bytes and the terminal flag? Each check rebuilds the state
from a fixed template (the reset state) with only the selected RAM bytes and the hardware bytes copied in, executes
one frame in the real simulator and compares with the recorded next frame.

  single-step : template + true selected and hardware bytes at frame t -> must reproduce frame t+1.
  recursive   : windows of H frames that feed back only the selected bytes; the hardware bytes come from the
                recording at every frame, as the model receives them as conditions.
  eliminate   : start from all 128 RAM bytes and drop, in index order, each byte whose omission keeps every
                single-step check on the fit rows exact.
  greedy      : start from --keep / --exclude and add back the omitted byte that removes the most failures.

Fit rows come from the D0 rollouts (train sources); held-out rows and windows from the dev rollouts (other
sources). If the held-out check fails (an eliminated byte matters only in situations the fit rows lack), the failing
held-out rows join the fit rows, bytes are added back greedily until those rows are exact, and the result is
validated on the final rollouts (rows and windows never used before); it is accepted only if that validation is
exact. Outcomes: exact; closure_failure; condition_mismatch (the step condition differs); unsupported (the
simulator rejected the rebuilt state). Every non-exact outcome is a failure. A selection is accepted only with zero
held-out failures; --write-spec then stores it as the spec's "target", with every live hardware byte as a condition.

  python -m claws.pipeline closure --study S --eliminate [--write-spec]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
import json
import multiprocessing as mp
import time

import numpy as np

from .common import Study, sha, utc, write_json

G = {}  # filled before forking the workers


class WorkerCrash(Exception):
    pass


class Pool:
    """Fork workers that survive a crash: a rebuilt state with omitted bytes can make the emulator abort its
    process. The call then raises WorkerCrash instead of waiting forever for the lost task, and the pool is
    rebuilt for the next call."""

    def __init__(self, workers):
        self.workers = workers
        self.executor = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('fork'))

    def map(self, fn, tasks, chunksize=1):
        try:
            return list(self.executor.map(fn, tasks, chunksize=chunksize))
        except BrokenProcessPool:
            self.executor.shutdown(wait=False, cancel_futures=True)
            self.executor = ProcessPoolExecutor(max_workers=self.workers, mp_context=mp.get_context('fork'))
            raise WorkerCrash

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.executor.shutdown(wait=True, cancel_futures=True)


def rows(study, name, limit, rng):
    """(state, action, following, step condition) rows sampled uniformly from a rollout set."""
    files = sorted(study.path('rollouts', name).glob('root_*.npz'))
    parts = []
    for f in files:
        with np.load(f) as z:
            if len(z['a']):
                parts.append((z['state'], z['a'], z['following'], z['condition']))
    s, a, f, k = (np.concatenate([p[i] for p in parts]) for i in range(4))
    take = np.sort(rng.choice(len(a), min(limit, len(a)), replace=False))
    return s[take], a[take], f[take], k[take]


def windows(study, name, horizon, count, rng):
    """Recorded sequences of horizon frames (states [H+1], actions [H], step conditions [H])."""
    long = []
    for f in sorted(study.path('rollouts', name).glob('root_*.npz')):
        with np.load(f) as z:
            if len(z['a']) >= horizon:
                long.append(f)
    out = []
    for i in rng.choice(len(long), min(count, len(long)), replace=False):
        with np.load(long[i]) as z:
            n = len(z['a'])
            start = int(rng.integers(0, n - horizon + 1))
            states = np.r_[z['state'][start:start + horizon], z['following'][start + horizon - 1:start + horizon]]
            out.append((long[i].name, start, states, z['a'][start:start + horizon],
                        z['condition'][start:start + horizon]))
    return out


def execute(game, states, actions):
    """Batched step; rows the simulator rejects are executed alone and marked unsupported."""
    try:
        nxt, k, _, _ = game.step(states, actions)
        return nxt, k, np.zeros(len(states), bool)
    except Exception:
        nxt = np.zeros_like(states)
        k = np.zeros((len(states), game.condition_width), 'u1')
        bad = np.zeros(len(states), bool)
        for i in range(len(states)):
            try:
                a, b, _, _ = game.step(states[i:i + 1], actions[i:i + 1])
                nxt[i], k[i] = a[0], b[0]
            except Exception:
                bad[i] = True
        return nxt, k, bad


def rebuild(template, states, selected):
    z = np.repeat(template[None], len(states), 0)
    keep = list(selected) + list(G['hardware'])
    z[:, keep] = states[:, keep]
    return z


def check_chunk(task):
    """Single-step outcome counts of one chunk of rows; stop at the first failure when asked."""
    which, lo, hi, selected, stop_early = task
    game, template = G['game'], G['template']
    states, actions, following, conditions = (x[lo:hi] for x in G[which])
    result = dict(rows=0, exact=0, closure_failure=0, condition_mismatch=0, unsupported=0, failing_bytes={})
    for b in range(0, hi - lo, 256):
        sl = slice(b, min(b + 256, hi - lo))
        nxt, k, bad = execute(game, rebuild(template, states[sl], selected), actions[sl])
        cond_ok = (k == conditions[sl]).all(1)
        wrong = nxt[:, selected] != following[sl][:, selected]
        term_wrong = game.terminal(nxt) != game.terminal(following[sl])
        fail = ~bad & cond_ok & (wrong.any(1) | term_wrong)
        result['rows'] += len(nxt)
        result['exact'] += int((~bad & cond_ok & ~fail).sum())
        result['closure_failure'] += int(fail.sum())
        result['condition_mismatch'] += int((~bad & ~cond_ok).sum())
        result['unsupported'] += int(bad.sum())
        for j, c in enumerate(wrong[fail].sum(0)):
            if c:
                result['failing_bytes'][int(selected[j])] = result['failing_bytes'].get(int(selected[j]), 0) + int(c)
        if term_wrong[fail].any():
            result['failing_bytes']['terminal'] = result['failing_bytes'].get('terminal', 0) + int(term_wrong[fail].sum())
        if stop_early and result['rows'] > result['exact']:
            break
    return result


def single_step(pool, which, selected, workers, stop_early=False):
    n = len(G[which][1])
    cuts = np.linspace(0, n, workers + 1).astype(int)
    try:
        parts = pool.map(check_chunk, [(which, int(lo), int(hi), list(selected), stop_early)
                                       for lo, hi in zip(cuts[:-1], cuts[1:]) if hi > lo])
    except WorkerCrash:  # some rebuilt state crashed the emulator: this selection is not closed
        return dict(rows=n, exact=0, closure_failure=0, condition_mismatch=0, unsupported=n, failures=n,
                    failing_bytes={}, worker_crash=True)
    total = dict(rows=0, exact=0, closure_failure=0, condition_mismatch=0, unsupported=0, failing_bytes={})
    for p in parts:
        for key in ('rows', 'exact', 'closure_failure', 'condition_mismatch', 'unsupported'):
            total[key] += p[key]
        for b, c in p['failing_bytes'].items():
            total['failing_bytes'][b] = total['failing_bytes'].get(b, 0) + c
    total['failures'] = total['rows'] - total['exact']
    total['failing_bytes'] = {str(b): c for b, c in sorted(total['failing_bytes'].items(), key=lambda x: -x[1])}
    return total


def window_outcome(task):
    index, selected = task
    game, template, hw = G['game'], G['template'], list(G['hardware'])
    name, start, states, actions, conditions = G['windows'][index]
    z = template.copy()
    z[list(selected)] = states[0, list(selected)]
    for t in range(len(actions)):
        z[hw] = states[t, hw]
        nxt, k, bad = execute(game, z[None], actions[t:t + 1])
        if bad[0]:
            return dict(file=name, start=start, outcome='unsupported', first_frame=t)
        if not np.array_equal(k[0], conditions[t]):
            return dict(file=name, start=start, outcome='condition_mismatch', first_frame=t)
        if not (np.array_equal(nxt[0, list(selected)], states[t + 1, list(selected)])
                and game.terminal(nxt)[0] == game.terminal(states[t + 1:t + 2])[0]):
            return dict(file=name, start=start, outcome='closure_failure', first_frame=t)
        z = template.copy()
        z[list(selected)] = nxt[0, list(selected)]
    return dict(file=name, start=start, outcome='exact', first_frame=None)


def recursive(pool, selected):
    try:
        return pool.map(window_outcome, [(i, selected) for i in range(len(G['windows']))], chunksize=1)
    except WorkerCrash:
        return [dict(file=w[0], start=w[1], outcome='unsupported', first_frame=None) for w in G['windows']]


def audit(root, start, eliminate=False, greedy=False, samples=20000, horizon=512, window_count=64, workers=32,
          seed=0, max_additions=32):
    study = Study(root)
    game = study.game
    began = time.monotonic()
    rng = np.random.default_rng(seed)
    G.update(game=game, template=np.asarray(game.reset_state(0), 'u1'),
             hardware=tuple(range(128, 128 + len(getattr(game, 'live', ())))),
             fit=rows(study, 'd0', samples, rng), held=rows(study, 'dev', samples, rng))
    G['windows'] = windows(study, 'dev', horizon, window_count, rng)
    selected = sorted(start)
    history = []
    with Pool(workers) as pool:
        history.append(dict(step='start', selected=len(selected), **single_step(pool, 'fit', selected, workers)))
        print({k: v for k, v in history[-1].items() if k != 'failing_bytes'}, flush=True)
        if eliminate:
            if history[-1]['failures']:
                raise RuntimeError('The starting selection is not closed on the fit rows; cannot eliminate')
            for j in list(selected):
                trial = [i for i in selected if i != j]
                if single_step(pool, 'fit', trial, workers, stop_early=True)['failures'] == 0:
                    selected = trial
                    history.append(dict(step='removed', byte=j, selected=len(selected)))
                    print(history[-1], flush=True)
        if greedy:
            failures = history[-1]['failures']
            while failures and len(history) <= max_additions:
                omitted = [i for i in range(128) if i not in selected]
                trials = {j: single_step(pool, 'fit', sorted(selected + [j]), workers)['failures'] for j in omitted}
                best = min(trials, key=lambda j: (trials[j], j))
                if trials[best] >= failures:
                    break
                selected, failures = sorted(selected + [best]), trials[best]
                history.append(dict(step='added', byte=best, selected=len(selected), failures=failures))
                print(history[-1], flush=True)
        fit = single_step(pool, 'fit', selected, workers)
        held = single_step(pool, 'held', selected, workers)
        wins = recursive(pool, selected)
    counts = {o: sum(w['outcome'] == o for w in wins)
              for o in ('exact', 'closure_failure', 'condition_mismatch', 'unsupported')}
    validation = None
    if held['failures'] or counts['exact'] < len(wins):
        # Rare situations missing from the fit rows: add bytes back on fit + held-out rows, validate on final.
        G['both'] = tuple(np.concatenate([a, b]) for a, b in zip(G['fit'], G['held']))
        G['final'] = rows(study, 'final', samples, rng)
        G['windows'] = windows(study, 'final', horizon, window_count, rng)
        with Pool(workers) as pool:
            failures = single_step(pool, 'both', selected, workers)['failures']
            while failures:
                omitted = [i for i in range(128) if i not in selected]
                trials = {j: single_step(pool, 'both', sorted(selected + [j]), workers)['failures'] for j in omitted}
                best = min(trials, key=lambda j: (trials[j], j))
                if trials[best] >= failures:
                    break
                selected, failures = sorted(selected + [best]), trials[best]
                history.append(dict(step='added_for_heldout', byte=best, selected=len(selected), failures=failures))
                print(history[-1], flush=True)
            fit = single_step(pool, 'fit', selected, workers)
            held = single_step(pool, 'held', selected, workers)
            final = single_step(pool, 'final', selected, workers)
            vwins = recursive(pool, selected)
        vcounts = {o: sum(w['outcome'] == o for w in vwins)
                   for o in ('exact', 'closure_failure', 'condition_mismatch', 'unsupported')}
        validation = dict(source='rollouts/final', single_step=final,
                          recursive=dict(windows=len(vwins), horizon=horizon, failures=len(vwins) - vcounts['exact'],
                                         **vcounts, failing=[w for w in vwins if w['outcome'] != 'exact'][:10]),
                          heldout_failures_before=history and [h for h in history if h['step'] == 'added_for_heldout'])
    result = dict(
        game=game.name, study=str(study.root), selected=selected, omitted=[i for i in range(128) if i not in selected],
        hardware_conditions=list(G['hardware']), template='reset_state()',
        history=history,
        fit_single_step=fit, heldout_single_step=held,
        heldout_recursive=dict(windows=len(wins), horizon=horizon, failures=len(wins) - counts['exact'], **counts,
                               failing=[w for w in wins if w['outcome'] != 'exact'][:10]),
        rows=dict(fit=len(G['fit'][1]), heldout=len(G['held'][1])), sources=dict(fit='rollouts/d0', heldout='rollouts/dev'),
        rule='Accept when held-out single-step and recursive checks have zero failures; after a held-out repair, '
             'when the final-split validation has zero failures',
        validation=validation, game_provenance=game.provenance(), seconds=time.monotonic() - began, created_utc=utc())
    if validation is None:
        result['accepted'] = held['failures'] == 0 and counts['exact'] == len(wins) and len(wins) > 0
    else:
        result['accepted'] = (fit['failures'] == 0 and held['failures'] == 0
                              and validation['single_step']['failures'] == 0
                              and validation['recursive']['failures'] == 0 and validation['recursive']['windows'] > 0)
    return result


def write_spec(game, result, out):
    """Store an accepted selection as the spec's target, with its audit file and hash."""
    from ..ale.game import SPECS
    path = SPECS / f'{game.name}.json'
    spec = json.loads(path.read_text())
    spec['target'] = result['selected']
    spec.pop('target_live', None)
    spec.pop('condition', None)  # the audit gave every live hardware byte: so must the model's interface
    spec.setdefault('provenance', {})['target_audit'] = dict(file=str(out), sha256=sha(out),
                                                             rule='claws.pipeline.closure --eliminate')
    path.write_text(json.dumps(spec, indent=2) + '\n')
    return path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--study', required=True)
    p.add_argument('--eliminate', action='store_true')
    p.add_argument('--greedy', action='store_true')
    p.add_argument('--keep', help='comma-separated RAM positions to start from (default: all 128)')
    p.add_argument('--samples', type=int, default=20000)
    p.add_argument('--horizon', type=int, default=512)
    p.add_argument('--windows', type=int, default=64)
    p.add_argument('--workers', type=int, default=32)
    p.add_argument('--out')
    p.add_argument('--write-spec', action='store_true')
    a = p.parse_args(argv)
    study = Study(a.study)
    start = [int(x) for x in a.keep.split(',')] if a.keep else list(range(128))
    out = a.out or study.path('closure', 'audit.json')
    result = audit(a.study, start, a.eliminate, a.greedy, a.samples, a.horizon, a.windows, a.workers)
    write_json(out, result)
    print(json.dumps({k: result[k] for k in ('accepted', 'heldout_single_step', 'heldout_recursive')}, indent=1))
    print('selected', len(result['selected']), result['selected'])
    if a.write_spec:
        if not result['accepted']:
            raise SystemExit('Not accepted; the spec is unchanged')
        print('wrote', write_spec(study.game, result, out))
    return 0 if result['accepted'] else 1
