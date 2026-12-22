"""Fixed-final raw/EMA evaluation on dev/final: single-step decomposition and literal autoregressive H."""
import time

import numpy as np
import torch

from .common import arrays, read, sha, utc, write_json
from .metrics import decompose, event_spec
from ..model.world_model import autocast


def trajectories(data):
    order = np.lexsort((data['step'], data['trajectory']))
    starts = np.r_[0, np.flatnonzero(np.diff(data['trajectory'][order])) + 1]
    ends = np.r_[starts[1:], len(order)]
    groups = [order[b:e] for b, e in zip(starts, ends)]
    for rows in groups:
        assert np.array_equal(data['step'][rows], np.arange(len(rows)))
    return groups


@torch.inference_mode()
def predictions(forward, data, begin, end, device, profile, batch=256):
    result = np.empty((end - begin, data['y'].shape[1]), 'u1')
    for start in range(begin, end, batch):
        ids = np.arange(start, min(end, start + batch))
        take = np.resize(ids, batch)
        x, a, k = (torch.tensor(np.asarray(data[key][take]), device=device) for key in ('x', 'a', 'k'))
        with autocast(device, profile):
            pred = forward(x, a, k).argmax(-1)
        result[start - begin:start - begin + len(ids)] = pred[:len(ids)].cpu().numpy()
    return result


@torch.inference_mode()
def autoregressive(forward, data, windows, device, profile, horizon, batch=256):
    """Each window: true state at its first row, then the model's own outputs; true action/condition each frame."""
    result = []
    width, slots = data['x'].shape[1], data['k'].shape[1]
    for begin in range(0, len(windows), batch):
        part = windows[begin:begin + batch]
        rows = np.stack([w[:horizon] for w in part])
        n = len(part)
        state = torch.zeros((batch, width), dtype=torch.uint8, device=device)
        state[:n] = torch.tensor(np.asarray(data['x'][rows[:, 0]]), device=device)
        actions = torch.zeros(batch, dtype=torch.uint8, device=device)
        conditions = torch.full((batch, slots), 255, dtype=torch.uint8, device=device)
        truth_a = torch.tensor(np.asarray(data['a'][rows]), device=device)
        truth_k = torch.tensor(np.asarray(data['k'][rows]), device=device)
        truth_y = torch.tensor(np.asarray(data['y'][rows]), device=device)
        first = torch.zeros(n, dtype=torch.int32, device=device)
        for t in range(horizon):
            actions[:n] = truth_a[:, t]
            conditions[:n] = truth_k[:, t]
            with autocast(device, profile):
                pred = forward(state, actions, conditions).argmax(-1).to(torch.uint8)
            bad = (pred[:n] != truth_y[:, t]).any(1) & (first == 0)
            first[bad] = t + 1
            state = pred
            if bool((first != 0).all()):
                break
        result.extend(dict(first_error=int(e) if e else None, exact=not bool(e)) for e in first.cpu().tolist())
    return result


def evaluate(study, model, forward, ema, cfg, run_out, d):
    out = run_out / 'evaluation'
    out.mkdir(exist_ok=True)
    spec = event_spec(study) if d.rank == 0 else None
    d.barrier()
    spec = event_spec(study)
    horizon = study['evaluation']['horizon']
    profile = cfg['training']
    run = study.tracker(f'{run_out.name}-evaluation', out, dict(
        checkpoint_sha256=sha(run_out / 'last.pt'), weights=study['evaluation']['weights'],
        horizon=horizon, event_targets=spec['event_targets'])) if d.rank == 0 else None
    raw = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    model.eval()
    summary = {}
    began = time.monotonic()
    for weights in study['evaluation']['weights']:
        model.load_state_dict(ema.shadow if weights == 'ema' else raw)
        for split in study['evaluation']['splits']:
            folder = study.path('data', split)
            data = arrays(folder, ['x', 'y', 'a', 'k', 'trajectory', 'step'])
            n = len(data['a'])
            begin, end = n * d.rank // d.world, n * (d.rank + 1) // d.world
            target = out / weights / split
            target.mkdir(parents=True, exist_ok=True)
            np.save(target / f'prediction_rank_{d.rank}.npy', predictions(forward, data, begin, end, d.device, profile))
            groups = [g for g in trajectories(data) if len(g) >= horizon]
            mine = groups[d.rank::d.world]
            write_json(target / f'H_rank_{d.rank}.json', autoregressive(forward, data, mine, d.device, profile, horizon))
            d.barrier()
            if d.rank == 0:
                prediction = np.concatenate([np.load(target / f'prediction_rank_{i}.npy') for i in range(d.world)])
                result = decompose(data['x'], data['y'], prediction, spec)
                parts = [read(target / f'H_rank_{i}.json') for i in range(d.world)]
                records = [parts[i % d.world][i // d.world] for i in range(len(groups))]
                exact = sum(r['exact'] for r in records)
                result[f'H{horizon}'] = dict(exact=exact, eligible=len(records),
                                             right_censored=len(trajectories(data)) - len(records),
                                             rate=exact / len(records) if records else None,
                                             evaluation='Literal autoregressive rollout from the first frame; true action/condition')
                result.update(weights=weights, split=split, step=profile['steps'],
                              data_seed=profile['data_seed'], data_manifest_sha256=sha(folder / 'manifest.json'))
                write_json(target / 'summary.json', result)
                write_json(target / 'H_trajectories.json', records)
                np.save(target / 'wrong_rows.npy', np.flatnonzero((prediction != data['y']).any(1)))
                summary[f'{weights}/{split}'] = result
                run.log({f'{weights}/{split}/{k}': result[k] for k in ('wrong_rows', 'false_positive_rows', 'missed_event_rows')})
                run.log({f'{weights}/{split}/H{horizon}': result[f'H{horizon}']['rate']})
                print(weights, split, result['wrong_rows'], result[f'H{horizon}'], flush=True)
            d.barrier()
    if d.rank == 0:
        write_json(out / 'summary.json', dict(metrics=summary, created_utc=utc(), seconds=time.monotonic() - began,
                                              checkpoint=f"Fixed final step {profile['steps']}"))
        run.finish()
