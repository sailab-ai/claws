"""Natural rollouts from frozen roots with within-rollout policy switching.

The rollout is cut into segments of uniform segment_frames length; each segment draws its policy
independently from schedule.weights. On a switch the policy's pending plan/macro is cleared.
The schedule only counts frames. Every rollout is independently replayed before it is accepted; a rollout that
fails keeps its actions from reset (its bank source's actions up to the root, then its own), and after the round
the spec is repaired on those trajectories and the study is migrated (migrate.py) before the failed rollouts are
collected again (at most three rounds).
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import random
import time

import numpy as np

from ..mpc.policy import POLICIES
from .common import Study, read, save_npz, sha, utc, write_json


def namespace(study, name):
    spec = study['sets'][name]
    return spec.get('namespace', f"{study['namespace']}/{name}")


def collect_root(task):
    root_dir, name, root = task
    study = Study(root_dir)
    game = study.game
    spec = study['sets'][name]
    schedule_cfg = spec['schedule']
    if set(schedule_cfg['weights']) - set(POLICIES):
        raise ValueError('Unknown policy in schedule')
    # Canonical order (JSON key order is not stable): the draw -> policy map must not depend on it.
    policies = [p for p in POLICIES if p in schedule_cfg['weights']]
    weights = [schedule_cfg['weights'][p] for p in policies]
    folder = study.path('rollouts', name)
    destination = folder / f'root_{root["id"]:06d}.npz'
    if destination.exists() and destination.with_suffix('.json').exists():
        record = read(destination.with_suffix('.json'))
        if sha(destination) != record['sha256']:
            raise ValueError(f'Changed rollout {destination}')
        return record
    ns = namespace(study, name)
    policy = game.make_policy(ns, root['id'], spec.get('planner_override') or None)
    schedule = random.Random(f'{ns}/schedule/{root["id"]}')
    state = np.frombuffer(bytes.fromhex(root['state']), 'u1').copy()
    states = [state]
    actions, conditions, rewards, ended, segments = [], [], [], [], []
    remaining = 0
    started = time.monotonic()
    for _ in range(spec['horizon']):
        if game.terminal(state[None])[0]:
            break
        if remaining == 0:
            policy.switch(schedule.choices(policies, weights)[0])
            remaining = schedule.randint(*schedule_cfg['segment_frames'])
        segment = policy.mode
        action = policy.action(state)
        remaining -= 1
        following, condition, reward, done = game.step(state[None], [action])
        state = following[0]
        states.append(state)
        actions.append(action)
        conditions.append(condition[0])
        rewards.append(reward[0])
        ended.append(done[0])
        segments.append(POLICIES.index(segment))
        if done[0]:
            break
    states = np.asarray(states, 'u1')
    actions = np.asarray(actions, 'u1')
    n = len(actions)
    conditions = np.asarray(conditions, 'u1').reshape(n, game.condition_width)
    rewards = np.asarray(rewards, 'i4')
    ended = np.asarray(ended, bool)
    again, cc, rr, tt = game.replay(states[0], actions)
    folder.mkdir(parents=True, exist_ok=True)
    unrestorable = None
    if not (np.array_equal(again, states) and np.array_equal(cc, conditions)
            and np.array_equal(rr, rewards) and np.array_equal(tt, ended)):
        bad = np.flatnonzero((again != states).any(1))
        first = int(bad[0]) if len(bad) else None
        if first is not None and game.unrestorable(states[0], actions, first - 1):
            # The natural next state is not determined by any saved state: keep the exact prefix before it.
            unrestorable = first - 1
            n = first - 1
            states, actions, conditions = states[:first], actions[:n], conditions[:n]
            rewards, ended, segments = rewards[:n], ended[:n], segments[:n]
        else:
            with np.load(study.path('bank', root['split'], f"source_{root['source']:05d}.npz")) as z:
                prefix = z['raw_actions'][:root['frame']]
            save_npz(folder / f'failed_root_{root["id"]:06d}.npz', actions=np.r_[prefix, actions].astype('u1'))
            return dict(root={k: v for k, v in root.items() if k != 'state'}, rows=n, failed=True)
    save_npz(destination, state=states[:-1], following=states[1:], a=actions, condition=conditions,
             reward=rewards, terminal=ended, segment=np.asarray(segments, 'u1'))
    final_terminal = bool(n and ended[-1]) or bool(game.terminal(states[-1:])[0])
    record = dict(root={k: v for k, v in root.items() if k != 'state'}, rows=n, sha256=sha(destination),
                  root_state_hex=root['state'], action_path=actions.tolist(),
                  segment_rows={p: int(c) for p, c in zip(POLICIES, np.bincount(segments, minlength=len(POLICIES)))},
                  stop='unrestorable' if unrestorable is not None else 'terminal' if final_terminal
                  else 'horizon' if n == spec['horizon'] else 'other', unrestorable_frame=unrestorable,
                  replay_verified=True, cost=dict(getattr(policy, 'cost', {})),
                  seconds=time.monotonic() - started, created_utc=utc())
    write_json(destination.with_suffix('.json'), record)
    return record


def main(root_dir, name, workers, rounds=3):
    study = Study(root_dir)
    complete = study.path('rollouts', name, 'complete.json')
    if complete.exists():
        print(read(complete), flush=True)
        return
    roots = read(study.path('roots', f'{name}.json'))['roots']
    run = study.tracker(f'rollouts-{name}', study.path('rollouts', name), dict(
        study['sets'][name], set=name, root_count=len(roots), roots_sha256=sha(study.path('roots', f'{name}.json'))))
    began = time.monotonic()
    try:
        for round_ in range(rounds + 1):
            study = Study(root_dir)  # the spec and the roots may have been migrated
            roots = read(study.path('roots', f'{name}.json'))['roots']
            records = []
            tasks = [(str(study.root), name, r) for r in roots]
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
                for record in pool.map(collect_root, tasks, chunksize=1):
                    records.append(record)
                    if len(records) % 64 == 0 or len(records) == len(roots):
                        row = dict(roots=len(records), rows=sum(r['rows'] for r in records),
                                   failed=sum(bool(r.get('failed')) for r in records), seconds=time.monotonic() - began)
                        write_json(study.path('rollouts', name, 'progress.json'), row)
                        run.log(row)
                        print(row, flush=True)
            failed = [r for r in records if r.get('failed')]
            if not failed:
                break
            write_json(study.path('rollouts', name, f'failures_round{round_}.json'), failed)
            if round_ == rounds:
                raise RuntimeError(f'{len(failed)} rollouts of {name} still fail after {rounds} spec repairs')
            print(f'round {round_}: {len(failed)} rollouts of {name} fail the replay; repairing the spec', flush=True)
            from .migrate import repair_and_migrate
            files = [str(study.path('rollouts', name, f"failed_root_{r['root']['id']:06d}.npz")) for r in failed]
            repair_and_migrate(study, files, [f"rollout {name}/{r['root']['id']}" for r in failed], workers)
        study = Study(root_dir)
        write_json(complete, dict(
            set=name, roots=len(records), rows=sum(r['rows'] for r in records),
            policy_rows={p: sum(r['segment_rows'][p] for r in records) for p in POLICIES},
            stops=dict(Counter(r['stop'] for r in records)), roots_sha256=sha(study.path('roots', f'{name}.json')),
            protocol_sha256=study.protocol_sha, completed_utc=utc(), seconds=time.monotonic() - began))
        run.summary.update(dict(rows=sum(r['rows'] for r in records)))
    finally:
        run.finish()
