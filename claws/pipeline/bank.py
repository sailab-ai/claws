"""State bank: independent sources from reset, split train/dev/final by source.

A source whose step-by-step rebuilt trajectory differs from its free replay shows that the spec misses a live field
the game uses in some rare frame. Its actions are kept (failed_source_*.npz); after the round, the spec is repaired
on those trajectories (claws.ale.repair, written into this checkout's spec), the accepted sources are migrated
to the new state layout (migrate.py) and the failed sources are collected again. At most three repair rounds.

Each source: noop until input takes effect, a seed-determined random-macro warm-up, then one
frozen MPC-family policy (the full planner) until natural terminal, scope exit or the frame cap. Bank frames are only roots,
never training rows. Every source is independently replayed before it is accepted.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import random
import time

import numpy as np

from ..mpc.policy import MODES
from .common import Study, read, save_npz, seed_int, sha, sha256_bytes, utc, write_json

SPLITS = ('train', 'dev', 'final')


def assignment(study, split):
    """Exact policy quotas over a split's sources, in a seeded order."""
    cfg = study['bank']
    n = cfg['sources'][split]
    names = sorted(cfg['policy_weights'])
    counts = {p: int(n * cfg['policy_weights'][p]) for p in names}
    for p in sorted(names, key=lambda p: (-cfg['policy_weights'][p], p))[:n - sum(counts.values())]:
        counts[p] += 1
    order = [p for p in names for _ in range(counts[p])]
    random.Random(f"{study['namespace']}/bank/{split}/assignment").shuffle(order)
    return order


def collect_source(task):
    root, split, index, policy_id = task
    study = Study(root)
    game = study.game
    cfg = study['bank']
    folder = study.path('bank', split)
    destination = folder / f'source_{index:05d}.npz'
    if destination.exists() and destination.with_suffix('.json').exists():
        record = read(destination.with_suffix('.json'))
        if sha(destination) != record['sha256']:
            raise ValueError(f'Changed bank source {destination}')
        return record
    namespace = f"{study['namespace']}/bank/{split}"
    reset_seed = seed_int(namespace, index, 'reset') % (2 ** 31 - 1)
    state = np.asarray(game.reset_state(reset_seed), 'u1')
    policy = game.make_policy(f'{namespace}/policy', index, cfg.get('planner_override') or None)
    warmup = random.Random(f'{namespace}/{index}/warmup').randint(*cfg['warmup_frames'])
    states, actions, segments, rewards, ended = [state], [], [], [], []
    first_active = None
    mode = None
    stop = 'cap'
    started = time.monotonic()
    for t in range(cfg['max_frames']):
        if game.terminal(state[None])[0]:
            stop = 'terminal'
            break
        if first_active is None and game.input_active(state[None])[0]:
            first_active = t
        if first_active is None:
            want = 'noop'
            if t >= cfg['startup_cap']:
                raise RuntimeError(f'Input never became active within {t} frames')
        else:
            want = 'warmup' if t < first_active + warmup else policy_id
        if want != mode:
            policy.switch(want)
            mode = want
        action = policy.action(state)
        following, _, reward, done = game.step(state[None], [action])
        state = following[0]
        states.append(state)
        actions.append(action)
        segments.append(MODES.index(mode))
        rewards.append(reward[0])
        ended.append(done[0])
        if done[0]:
            stop = 'terminal'
            break
    states = np.asarray(states, 'u1')
    actions = np.asarray(actions, 'u1')
    rewards = np.asarray(rewards, 'i4')
    ended = np.asarray(ended, bool)
    again, _, rr, tt = game.replay(states[0], actions)
    folder.mkdir(parents=True, exist_ok=True)
    unrestorable = None
    if not (np.array_equal(again, states) and np.array_equal(rr, rewards) and np.array_equal(tt, ended)):
        bad = np.flatnonzero((again != states).any(1))
        first = int(bad[0]) if len(bad) else None
        if first is not None and game.unrestorable(states[0], actions, first - 1):
            # The natural next state is not determined by any saved state: keep the exact prefix before it.
            unrestorable = first - 1
            states, actions = states[:first], actions[:first - 1]
            segments, rewards, ended = segments[:first - 1], rewards[:first - 1], ended[:first - 1]
            stop = 'unrestorable'
        else:
            save_npz(folder / f'failed_source_{index:05d}.npz', actions=actions)
            return dict(split=split, index=index, policy=policy_id, rows=len(actions), failed=True,
                        first_divergence=first)
    save_npz(destination, full_states=states, raw_actions=actions, segment=np.asarray(segments, 'u1'),
             reward=rewards, terminal=ended)
    record = dict(split=split, index=index, policy=policy_id, rows=len(actions), first_active=first_active,
                  warmup_frames=warmup, reset_seed=reset_seed, stop=stop, sha256=sha(destination),
                  trajectory_sha256=sha256_bytes(states.tobytes()), replay_verified=True, unrestorable_frame=unrestorable,
                  cost=dict(getattr(policy, 'cost', {})), seconds=time.monotonic() - started,
                  created_utc=utc())
    write_json(destination.with_suffix('.json'), record)
    return record


def eligible_frames(game, states, first_active):
    """Root rule shared by roots and evaluation windows."""
    before = states[:-1]
    if first_active is None:
        return np.zeros(0, 'u4')
    keep = ~game.terminal(before)
    keep[:first_active] = False
    return np.flatnonzero(keep).astype('u4')


def build_index(study):
    out = study.path('bank', 'index.json')
    if out.exists():
        return read(out)
    result = {}
    for split in SPLITS:
        records = [read(p) for p in sorted(study.path('bank', split).glob('source_*.json'))]
        frames, offsets = [], [0]
        for r in records:
            with np.load(study.path('bank', split, f"source_{r['index']:05d}.npz")) as z:
                f = eligible_frames(study.game, z['full_states'], r['first_active'])
            frames.append(f)
            offsets.append(offsets[-1] + len(f))
        np.savez(study.path('bank', f'index_{split}.npz'), frames=np.concatenate(frames),
                 offsets=np.asarray(offsets, 'i8'), sources=np.asarray([r['index'] for r in records], 'i4'))
        digests = Counter(r['trajectory_sha256'] for r in records)
        result[split] = dict(
            sources=len(records), rows=sum(r['rows'] for r in records), eligible_frames=offsets[-1],
            empty_sources=sum(len(f) == 0 for f in frames),
            stops=dict(Counter(r['stop'] for r in records)), policies=dict(Counter(r['policy'] for r in records)),
            duplicate_trajectories=sum(c - 1 for c in digests.values()),
            rows_quantiles=np.quantile([r['rows'] for r in records], [0, .25, .5, .75, 1]).tolist(),
            index_sha256=sha(study.path('bank', f'index_{split}.npz')))
    write_json(out, dict(splits=result, root_rule=study['bank']['root_rule'], created_utc=utc()))
    return read(out)


def repair_spec(study, failed, workers):
    """Repair the spec on the failed sources (natural games from reset) and migrate the bank."""
    from .migrate import repair_and_migrate
    files = [str(study.path('bank', r['split'], f"failed_source_{r['index']:05d}.npz")) for r in failed]
    return repair_and_migrate(study, files, [f"bank {r['split']}/{r['index']}" for r in failed], workers)


def main(root, workers, rounds=3):
    study = Study(root)
    study.lock()
    run = study.tracker('bank', study.path('bank'), dict(study['bank'], workers=workers))
    began = time.monotonic()
    try:
        for round_ in range(rounds + 1):
            study = Study(root)  # the spec may have been repaired
            tasks = [(str(study.root), split, i, policy) for split in SPLITS
                     for i, policy in enumerate(assignment(study, split))]
            done = []
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
                for record in pool.map(collect_source, tasks, chunksize=1):
                    done.append(record)
                    if len(done) % 32 == 0 or len(done) == len(tasks):
                        row = dict(sources=len(done), rows=sum(r['rows'] for r in done),
                                   failed=sum(bool(r.get('failed')) for r in done), seconds=time.monotonic() - began)
                        run.log(row)
                        print(row, flush=True)
            failed = [r for r in done if r.get('failed')]
            if not failed:
                break
            write_json(study.path('bank', f'failures_round{round_}.json'), failed)
            if round_ == rounds:
                raise RuntimeError(f'{len(failed)} bank sources still fail after {rounds} spec repairs')
            print(f'round {round_}: {len(failed)} sources fail the replay; repairing the spec', flush=True)
            repair_spec(study, failed, workers)
        study = Study(root)
        index = build_index(study)
        run.summary.update({f'{s}/eligible_frames': v['eligible_frames'] for s, v in index['splits'].items()})
        print(index['splits'], flush=True)
    finally:
        run.finish()
