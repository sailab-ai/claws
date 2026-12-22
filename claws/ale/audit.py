"""Which non-RAM bytes of an ALE snapshot must a compact state carry?

Natural states: bank sources (raw_actions) replayed in ALE from the standard reset, with the replayed RAM
checked frame by frame against the bank's own full states. Template: the reset payload.

Units are whole 4-byte serializer fields (a byte-level mix can form an invalid bool pattern, which
Stella rejects). For a live set A, a (state, action) pair is exact when reconstruct(template, RAM + A of the state), stepped
with the action, gives the same RAM + A, reward, game_over and lives as the true snapshot. Backward
elimination on train sources starts from every non-RAM offset that ever differs from the template.
Held-out sources then check: every action from sampled states, H-frame windows rebuilt from the compact
state every frame, and the same windows run freely from one reconstruction.

  python -m claws.ale.audit --rom kung_fu_master --bank BANK --out audit.json [--generate FRAMES]

Restore equivalence: restoring each sampled natural frame into a warm instance and replaying its natural
action must give the natural next payload byte for byte (the reset frame is checked separately).

Without a bank, --generate FRAMES first writes ALE-only sources (random macro actions of 1-32 frames from
reset, until game over or FRAMES) into --bank; they have no independent RAM reference.
"""
import argparse
import json
import multiprocessing as mp
import random
import time
from pathlib import Path

import numpy as np

from .state import Codec, make_ale, payload, reconstruct

G = {}  # filled before forking the elimination workers


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def sources(bank, split, count, seed):
    files = sorted((Path(bank) / split).glob('source_*.npz'))
    random.Random(f'{seed}/{split}').shuffle(files)
    return files[:count]


def generate_source(task):
    rom, path, frames, seed = task
    ale = make_ale(rom, warm=False)
    legal = [int(a) for a in ale.getMinimalActionSet()]
    rng = random.Random(f'{seed}/{path.parent.name}/{path.name}')
    states, actions = [np.asarray(ale.getRAM(), 'u1')], []
    while len(actions) < frames and not ale.game_over():
        a, n = rng.choice(legal), rng.randint(1, 32)
        for _ in range(min(n, frames - len(actions))):
            ale.act(a)
            actions.append(a)
            states.append(np.asarray(ale.getRAM(), 'u1'))
            if ale.game_over():
                break
    np.savez(path, raw_actions=np.asarray(actions, 'u1'), full_states=np.asarray(states, 'u1'))


def generate_bank(rom, bank, train, dev, frames, workers, seed):
    tasks = []
    for split, count in (('train', train), ('dev', dev)):
        (Path(bank) / split).mkdir(parents=True, exist_ok=True)
        tasks += [(rom, Path(bank) / split / f'source_{i:05d}.npz', frames, seed) for i in range(count)]
    run_pool(generate_source, tasks, workers)


def replay(task):
    """Replay one bank source in ALE; return sampled states, their all-action successors and windows."""
    rom, path, states, windows, horizon, early, seed = task
    z = np.load(path, allow_pickle=False)
    mismatch_first = None
    actions, expected = z['raw_actions'], z['full_states'][:, :128]
    ale = make_ale(rom, warm=False)
    codec, legal = Codec(ale), [int(a) for a in ale.getMinimalActionSet()]
    rng = random.Random(f'{seed}/{path.name}')
    n = len(actions)
    # Uniform frames plus every startup frame 1..early-1: power-on/bootstrap frames are rare but the
    # simulator steps through them from reset (the reset frame itself is reproduced cold, never restored).
    picks = set(rng.sample(range(n), min(states, n))) | set(range(1, min(early, n)))
    starts = sorted(rng.sample(range(0, max(1, n - horizon)), min(windows, max(0, n - horizon))))
    if starts and n > horizon + 1:
        starts[0] = 1  # one held-out window always covers the startup frames
    want = set()
    for s in starts:
        want.update(range(s, s + horizon + 1))
    bodies, outcome, mismatch = {}, [], 0
    for t in range(n + 1):
        if not np.array_equal(np.asarray(ale.getRAM(), 'u1'), expected[t]):
            mismatch += 1
            mismatch_first = t if mismatch_first is None else mismatch_first
        if t in picks or t - 1 in picks or t in want or t <= 1:
            bodies[t] = payload(ale)
        if t < n:
            outcome.append((ale.act(int(actions[t])), ale.game_over(), ale.lives()))
    natural = sum(_restore_step(ale, codec, bodies[t], int(actions[t])) != bodies[t + 1] for t in picks if t)
    reset_equivalent = n == 0 or _restore_step(ale, codec, bodies[0], int(actions[0])) == bodies[1]
    sample, nexts, results = [], [], []
    for t in sorted(picks):
        sample.append(np.frombuffer(bodies[t], 'u1'))
        row_next, row_res = [], []
        for a in legal:
            ale.restoreState(codec.state(bodies[t]))
            r = ale.act(a)
            row_next.append(np.frombuffer(payload(ale), 'u1'))
            row_res.append((r, ale.game_over(), ale.lives()))
        nexts.append(np.asarray(row_next))
        results.append(row_res)
    wins = [dict(start=s, actions=actions[s:s + horizon].astype('u1'),
                 bodies=np.asarray([np.frombuffer(bodies[t], 'u1') for t in range(s, s + horizon + 1)]),
                 results=np.asarray(outcome[s:s + horizon])) for s in starts]
    return dict(path=path.name, frames=n, ram_mismatch_frames=mismatch, first_mismatch=mismatch_first,
                natural_restore_mismatch=int(natural), reset_restore_equivalent=bool(reset_equivalent), legal=legal, picks=sorted(picks),
                sample=np.asarray(sample).reshape(-1, codec.width), nexts=np.asarray(nexts).reshape(-1, len(legal), codec.width),
                results=np.asarray(results).reshape(-1, len(legal), 3), windows=wins)


def _restore_step(ale, codec, body, action):
    ale.restoreState(codec.state(body))
    ale.act(action)
    return payload(ale)


def _ale():
    if 'ale' not in G:
        G['ale'] = make_ale(G['rom'])
    return G['ale']


def restore(ale, codec, body):
    try:
        ale.restoreState(codec.state(body))
        return True
    except RuntimeError:  # Stella rejected the reconstructed payload
        return False


def step_failures(task):
    """Failures of a live set on one shard of (state, every action) pairs; stop early if asked."""
    shard, live, stop_early = task
    ale, codec, template = _ale(), G['codec'], G['template']
    sample, nexts, results = G['shards'][shard]
    cols = np.r_[codec.ram_bytes, np.asarray(live, int)].astype(int)
    failures = 0
    for i in range(len(sample)):
        body = reconstruct(template, codec, live, sample[i, cols])
        for j, a in enumerate(G['legal']):
            if not restore(ale, codec, body):
                failures += len(G['legal']) - j
                if stop_early:
                    return failures
                break
            r = ale.act(a)
            got = np.frombuffer(payload(ale), 'u1')
            if not (np.array_equal(got[cols], nexts[i, j, cols])
                    and (r, ale.game_over(), ale.lives()) == tuple(results[i, j])):
                failures += 1
                if stop_early:
                    return failures
    return failures


def window_failures(task):
    """(rebuilt-every-frame failing frames, free-run failing frames) for one held-out window."""
    index, live = task
    ale, codec, template = _ale(), G['codec'], G['template']
    w = G['windows'][index]
    cols = np.r_[codec.ram_bytes, np.asarray(live, int)].astype(int)
    rebuilt = free = 0
    current = w['bodies'][0]
    if not restore(ale, codec, reconstruct(template, codec, live, current[cols])):
        return len(w['actions']), len(w['actions'])
    free_state = ale.cloneState()
    for t, a in enumerate(w['actions']):
        truth, expect = w['bodies'][t + 1], tuple(w['results'][t])
        if not restore(ale, codec, reconstruct(template, codec, live, current[cols])):
            rebuilt += 1
            current = truth
            continue
        r = ale.act(int(a))
        got = np.frombuffer(payload(ale), 'u1')
        ok = np.array_equal(got[cols], truth[cols]) and (r, ale.game_over(), ale.lives()) == expect
        rebuilt += int(not ok)
        current = got if ok else truth  # count each frame independently
        ale.restoreState(free_state)
        r = ale.act(int(a))
        free_state = ale.cloneState()
        got = np.frombuffer(payload(ale), 'u1')
        free += int(not (np.array_equal(got[cols], truth[cols]) and (r, ale.game_over(), ale.lives()) == expect))
    return rebuilt, free


def run_pool(fn, tasks, workers):
    with mp.get_context('fork').Pool(workers) as pool:
        return pool.map(fn, tasks, chunksize=1)


def shard(sample, nexts, results, parts):
    cuts = np.array_split(np.arange(len(sample)), parts)
    return [(sample[c], nexts[c], results[c]) for c in cuts if len(c)]


def audit(rom, bank, out, train_sources=96, dev_sources=32, states=48, dev_states=32, windows=2, horizon=512,
          workers=32, seed='ale-audit-v1', early=64):
    started = time.time()
    ale = make_ale(rom)
    codec, template = Codec(ale), payload(ale)
    G.update(rom=rom, codec=codec, template=template)
    split = {'train': sources(bank, 'train', train_sources, seed), 'dev': sources(bank, 'dev', dev_sources, seed)}
    replays = {}
    for name, files in split.items():
        k, w = (states, 0) if name == 'train' else (dev_states, windows)
        replays[name] = run_pool(replay, [(rom, f, k, w, horizon, early, seed) for f in files], workers)
    report = dict(rom=rom, bank=str(bank), seed=seed, early_frames=early, payload_width=codec.width, ram_offset=codec.ram_offset,
                  sections=codec.sections, template='payload after loadROM + one NOOP (warm instance)',
                  sources={name: [x['path'] for x in r] for name, r in replays.items()},
                  replay={name: dict(sources=len(r), frames=int(sum(x['frames'] for x in r)),
                                     ram_mismatch_frames=int(sum(x['ram_mismatch_frames'] for x in r)),
                                     diverging_sources={x['path']: x['first_mismatch'] for x in r
                                                        if x['first_mismatch'] is not None},
                                     natural_restore_mismatch=int(sum(x['natural_restore_mismatch'] for x in r)),
                                     reset_restore_equivalent=int(sum(x['reset_restore_equivalent'] for x in r)))
                          for name, r in replays.items()})
    legal = replays['train'][0]['legal']
    G['legal'] = legal
    train = [np.concatenate([x[key] for x in replays['train']]) for key in ('sample', 'nexts', 'results')]
    dev = [np.concatenate([x[key] for x in replays['dev']]) for key in ('sample', 'nexts', 'results')]
    t = np.frombuffer(template, 'u1')
    differs = (train[0] != t).any(0) | (train[1] != t).any((0, 1))
    differs[codec.ram_offset:codec.ram_offset + 512] = False
    units = sorted({codec.word(int(i)) for i in np.flatnonzero(differs)})
    candidates = [i for u in units for i in u]
    report['candidates'] = {str(u[0]): codec.label(u[0]) for u in units}

    G['shards'] = shard(*train, workers)
    parts = range(len(G['shards']))

    def total(live, stop_early=False):
        return sum(run_pool(step_failures, [(p, live, stop_early) for p in parts], workers))

    report['train_pairs'] = int(len(train[0]) * len(legal))
    report['train_failures_ram_only'] = total([])
    report['train_failures_all_candidates'] = total(candidates)
    live = list(candidates)
    trace = []
    for u in units:
        trial = [x for x in live if x not in u]
        failures = total(trial, stop_early=True)
        trace.append(dict(offset=u[0], label=codec.label(u[0]), removable=failures == 0))
        if failures == 0:
            live = trial
    report['elimination'] = trace
    report['live'] = {str(i): codec.label(i) for i in live[::4]}
    report['live_offsets'] = live
    report['train_failures_live'] = total(live)

    G['shards'] = shard(*dev, workers)
    parts = range(len(G['shards']))
    G['windows'] = [w for x in replays['dev'] for w in x['windows']]
    report['dev_pairs'] = int(len(dev[0]) * len(legal))
    report['dev_failures_ram_only'] = total([])
    report['dev_failures_live'] = total(live)
    wins = run_pool(window_failures, [(i, live) for i in range(len(G['windows']))], workers)
    report['dev_windows'] = dict(count=len(wins), horizon=horizon,
                                 rebuilt_failing_frames=int(sum(a for a, _ in wins)),
                                 rebuilt_exact_windows=int(sum(a == 0 for a, _ in wins)),
                                 free_failing_frames=int(sum(b for _, b in wins)),
                                 free_exact_windows=int(sum(b == 0 for _, b in wins)))
    wins_ram = run_pool(window_failures, [(i, []) for i in range(len(G['windows']))], workers)
    report['dev_windows_ram_only'] = dict(rebuilt_exact_windows=int(sum(a == 0 for a, _ in wins_ram)),
                                          free_exact_windows=int(sum(b == 0 for _, b in wins_ram)))
    # Bank-vs-ALE replay agreement is reported separately: ALE is the reference simulator.
    report['bank_replay_exact'] = bool(report['replay']['train']['ram_mismatch_frames'] == 0
                                       and report['replay']['dev']['ram_mismatch_frames'] == 0)
    report['accepted'] = bool(report['replay']['train']['natural_restore_mismatch'] == 0
                              and report['replay']['dev']['natural_restore_mismatch'] == 0
                              and report['train_failures_live'] == 0 and report['dev_failures_live'] == 0
                              and report['dev_windows']['rebuilt_failing_frames'] == 0
                              and report['dev_windows']['free_failing_frames'] == 0)
    report['seconds'] = time.time() - started
    write_json(out, report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--rom', required=True)
    p.add_argument('--bank', required=True, help='directory with train/ and dev/ source_*.npz (raw_actions, full_states)')
    p.add_argument('--out', required=True)
    p.add_argument('--train-sources', type=int, default=96)
    p.add_argument('--dev-sources', type=int, default=32)
    p.add_argument('--states', type=int, default=48)
    p.add_argument('--dev-states', type=int, default=32)
    p.add_argument('--windows', type=int, default=2)
    p.add_argument('--horizon', type=int, default=512)
    p.add_argument('--early', type=int, default=64, help='Always sample startup frames 1..EARLY-1')
    p.add_argument('--workers', type=int, default=32)
    p.add_argument('--generate', type=int, default=0, metavar='FRAMES',
                   help='First write ALE random-macro sources into --bank (no bank available)')
    a = p.parse_args()
    if a.generate:
        generate_bank(a.rom, a.bank, a.train_sources, a.dev_sources, a.generate, a.workers, 'ale-audit-v1')
    report = audit(a.rom, a.bank, a.out, a.train_sources, a.dev_sources, a.states, a.dev_states, a.windows,
                   a.horizon, a.workers, early=a.early)
    print({k: report[k] for k in ('accepted', 'bank_replay_exact', 'live', 'train_failures_ram_only', 'train_failures_live',
                                  'dev_failures_live', 'dev_windows', 'replay')})


if __name__ == '__main__':
    main()
