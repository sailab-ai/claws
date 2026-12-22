"""Scratch training: one optimizer update per global batch, fixed final checkpoint, auto-evaluation.

Run under torchrun (one process per GPU), e.g.
  torchrun --standalone --nproc-per-node=4 -m claws.pipeline.train --study S --profile screen --arm selected --data-seed 0
The model interface (target bytes, condition width) comes from the D0 dataset manifest; supplements must match it.
Without torchrun it runs as a single process (CPU smoke tests).
"""
import argparse
from datetime import timedelta
import hashlib
import json
import os
import signal
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from ..model.optimizers import build_muon_optimizers
from ..model.world_model import GlobalShuffle, WeightEMA, autocast, build, lr_ratio
from .common import Study, arrays, code_hashes, read, sha, utc, write_json


def weight_hash(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def schedule(profile, smoke=False):
    tc = dict(profile)
    if smoke:
        tc.update(steps=10)
    tc['warmup_steps'] = max(1, round(tc['steps'] * tc['warmup_fraction']))
    tc['cooldown_steps'] = round(tc['steps'] * tc['cooldown_fraction'])
    return tc


def run_name(profile, arm, data_seed, smoke=False):
    name = 'teacher' if profile == 'teacher' else f'{profile}-{arm}-order{data_seed}'
    return name + ('-smoke' if smoke else '')


class Dist:
    def __init__(self):
        self.enabled = 'WORLD_SIZE' in os.environ
        self.rank, self.world, self.local = (int(os.getenv(k, '0')) for k in ('RANK', 'WORLD_SIZE', 'LOCAL_RANK'))
        self.world = max(1, self.world)
        cuda = torch.cuda.is_available()
        self.device = torch.device('cuda', self.local) if cuda else torch.device('cpu')
        if cuda:
            torch.cuda.set_device(self.local)
        if self.enabled:
            dist.init_process_group('nccl' if cuda else 'gloo', timeout=timedelta(minutes=30))

    def barrier(self):
        if self.enabled:
            dist.barrier()

    def all_reduce(self, tensor, op=None):
        if self.enabled:
            dist.all_reduce(tensor, op=op or dist.ReduceOp.SUM)

    def close(self):
        if self.enabled:
            dist.destroy_process_group()


def placement(tc, rows_bytes, device):
    """Where the training rows live: 'device' (every rank holds a copy on its GPU), 'host' (CPU memory; each step's
    batch is gathered on the CPU and copied over, in the same order), or 'auto' (host when the rows would take more
    than 10% of the GPU: the attention-residual model at 1024 rows per GPU needs about 25 GB besides the data). The batches are the same either way."""
    choice = tc.get('training_data', 'device')
    if choice == 'auto':
        total = torch.cuda.get_device_properties(device).total_memory if device.type == 'cuda' else float('inf')
        choice = 'host' if rows_bytes > .1 * total else 'device'
    if choice not in ('device', 'host'):
        raise ValueError(f'Unknown training_data placement {choice!r}')
    return choice


def training_data(study, arm, device):
    keys = ['x', 'y', 'a', 'k']
    d0 = arrays(study.path('data', 'd0'), keys)
    parts = [d0]
    if arm != 'd0':
        folder = study.path('supplements', arm)
        manifest = read(folder / 'manifest.json')
        if manifest['target_indices'] != read(study.path('data', 'd0', 'manifest.json'))['interface']['target_indices']:
            raise ValueError(f'Supplement {arm} uses other target bytes than D0')
        for key in keys:
            if sha(folder / f'{key}.npy') != manifest['hashes'][f'{key}.npy']:
                raise ValueError(f'Supplement {arm} changed')
        parts.append(arrays(folder, keys))
    return {key: torch.from_numpy(np.concatenate([np.asarray(p[key]) for p in parts])).to(device) for key in keys}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--study', required=True)
    parser.add_argument('--profile', required=True, choices=['teacher', 'screen', 'final'])
    parser.add_argument('--arm', default='d0')
    parser.add_argument('--data-seed', type=int, default=0)
    parser.add_argument('--smoke', action='store_true', help='10 steps, no evaluation (GPU/launcher check)')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    study = Study(args.study)
    if args.profile == 'teacher' and args.arm != 'd0':
        raise ValueError('The teacher only sees D0')
    if args.arm != 'd0' and args.arm not in study['selection']['arms']:
        raise ValueError(f'Unknown arm {args.arm}')
    d = Dist()
    torch.set_num_threads(1 if d.device.type == 'cuda' else max(1, int(os.environ.get('OMP_NUM_THREADS', torch.get_num_threads()))))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tc = schedule(study['training'][args.profile], args.smoke)
    tc['data_seed'] = args.data_seed
    if tc['world_size'] != d.world or tc['global_batch'] != tc['per_gpu_batch'] * d.world:
        raise ValueError(f"Protocol expects world {tc['world_size']} x {tc['per_gpu_batch']}, got world {d.world}")
    if tc['gradient_accumulation_steps'] != 1 or tc['weight_decay'] != 0:
        raise ValueError('No gradient accumulation and no weight decay')
    name = run_name(args.profile, args.arm, args.data_seed, args.smoke)
    out = study.path('runs', name)
    out.mkdir(parents=True, exist_ok=True)
    manifest = read(study.path('data', 'd0', 'manifest.json'))
    model_config = dict(study['model'], ram_size=len(manifest['interface']['target_indices']))
    condition_width = int(np.load(study.path('data', 'd0', 'k.npy'), mmap_mode='r').shape[1])
    cfg = dict(protocol=study.protocol, training=tc, arm=args.arm, profile=args.profile,
               protocol_sha256=study.protocol_sha, model=model_config, condition_width=condition_width,
               interface=manifest['interface'])
    model = build(model_config, condition_width, tc, d.device)
    initial = weight_hash(model)
    receipt = study.path('runs', f'initialization_{tc["residual"]}.json')
    if d.rank == 0:
        if receipt.exists():
            if read(receipt)['state_dict_sha256'] != initial:
                raise ValueError('Initialization differs from the matched-initialization receipt')
        else:
            write_json(receipt, dict(seed=tc['seed'], residual=tc['residual'], state_dict_sha256=initial,
                                     parameters=sum(v.numel() for v in model.parameters()), created_utc=utc()))
    shapes = {key: np.load(study.path('data', 'd0', f'{key}.npy'), mmap_mode='r') for key in ('x', 'y', 'a', 'k')}
    rows_bytes = sum(v.dtype.itemsize * int(np.prod(v.shape[1:], dtype=np.int64)) for v in shapes.values())
    rows = len(shapes['a']) + (read(study.path('supplements', args.arm, 'manifest.json'))['rows'] if args.arm != 'd0' else 0)
    where = placement(tc, rows * rows_bytes, d.device)
    train = training_data(study, args.arm, d.device if where == 'device' else torch.device('cpu'))
    optimizers, _, routing = build_muon_optimizers(model, muon_lr=tc['muon_lr'], auxiliary_lr=tc['adamw_lr'])
    for optimizer in optimizers.values():
        for group in optimizer.param_groups:
            assert group['weight_decay'] == 0
            group['peak_lr'] = group['lr']
    ema = WeightEMA(model, tc['ema_decay'])
    sampler = GlobalShuffle(len(train['a']), args.data_seed, d.device)
    code = code_hashes()
    start = 0
    if args.resume:
        checkpoint = torch.load(out / 'last.pt', map_location=d.device, weights_only=False)
        if checkpoint['config'] != cfg or checkpoint['code'] != code:
            raise ValueError('Resume requires identical config and code')
        model.load_state_dict(checkpoint['model'])
        ema.load_state_dict(checkpoint['ema'])
        for key, optimizer in optimizers.items():
            optimizer.load_state_dict(checkpoint['optimizers'][key])
        sampler.load_state_dict(checkpoint['sampler'])
        start = checkpoint['step']
    elif (out / 'last.pt').exists():
        raise FileExistsError('Existing run requires explicit --resume')
    compiled = torch.compile(model) if tc['compile'] else model
    forward = DDP(compiled, device_ids=[d.local] if d.device.type == 'cuda' else None,
                  broadcast_buffers=False, static_graph=True) if d.enabled else compiled
    run = None
    if d.rank == 0:
        write_json(out / 'config.json', cfg)
        write_json(out / 'optimizer.json', routing)
        write_json(out / 'provenance.json', dict(
            initial_sha256=initial, code=code, device=str(d.device), torch_version=torch.__version__,
            gpu=torch.cuda.get_device_name() if d.device.type == 'cuda' else None, world_size=d.world,
            training_data=where,
            training_rows=len(train['a']), data_seed=args.data_seed, arm=args.arm,
            data_manifest_sha256=sha(study.path('data', 'd0', 'manifest.json')),
            supplement_manifest_sha256=sha(study.path('supplements', args.arm, 'manifest.json')) if args.arm != 'd0' else None,
            created_utc=utc()))
        run = study.tracker(f'{name}', out, dict(training=tc, arm=args.arm, profile=args.profile,
                                                  model=study['model'], rows=len(train['a'])))
    d.barrier()
    stop_requested = False

    def stop(signum, frame):
        nonlocal stop_requested
        stop_requested = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    began = interval = time.monotonic()
    losses = torch.zeros((), device=d.device)
    count = 0
    model.train()
    step = start
    batch = tc['per_gpu_batch']
    for step in range(start + 1, tc['steps'] + 1):
        ids = sampler.next(tc['global_batch'])[d.rank * batch:(d.rank + 1) * batch]
        if where == 'host':
            ids = ids.cpu()
            x, a, k, y = (train[key][ids].to(d.device, non_blocking=True) for key in ('x', 'a', 'k', 'y'))
        else:
            x, a, k, y = (train[key][ids] for key in ('x', 'a', 'k', 'y'))
        for optimizer in optimizers.values():
            optimizer.zero_grad(set_to_none=True)
            for group in optimizer.param_groups:
                group['lr'] = group['peak_lr'] * lr_ratio(step, tc)
        with autocast(d.device, tc):
            logits = forward(x, a, k)
            loss = F.cross_entropy(logits.flatten(0, 1), y.long().flatten())
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), tc['grad_clip'])
        if not bool(torch.isfinite(grad)):
            raise FloatingPointError('Nonfinite gradient; no update was applied')
        for optimizer in optimizers.values():
            optimizer.step()
        ema.update(model)
        losses += loss.detach()
        count += 1
        if step % 100 == 0 or step in (1, 10) or step == tc['steps']:
            d.all_reduce(losses)
            now = time.monotonic()
            if d.rank == 0:
                row = dict(step=step, loss=float(losses / (count * d.world)), seconds_per_step=(now - interval) / count,
                           elapsed_seconds=now - began, ema_updates=ema.updates, lr_ratio=lr_ratio(step, tc),
                           gradient_norm=float(grad))
                if d.device.type == 'cuda':
                    row['peak_memory_gib'] = torch.cuda.max_memory_allocated() / 2 ** 30
                write_json(out / 'progress.json', row)
                with (out / 'metrics.jsonl').open('a') as f:
                    f.write(json.dumps(row) + '\n')
                run.log(row, step=step)
                print(row, flush=True)
            losses.zero_()
            count = 0
            interval = now
        flag = torch.tensor(int(stop_requested), device=d.device)
        d.all_reduce(flag, dist.ReduceOp.MAX if d.enabled else None)
        if step % 1000 == 0 or step == tc['steps'] or int(flag):
            d.barrier()
            if d.rank == 0:
                payload = dict(step=step, config=cfg, code=code, model=model.state_dict(), ema=ema.state_dict(),
                               optimizers={k: o.state_dict() for k, o in optimizers.items()},
                               sampler=sampler.state_dict(), initial_sha256=initial)
                torch.save(payload, out / 'last.tmp')
                (out / 'last.tmp').replace(out / 'last.pt')
            d.barrier()
        if int(flag):
            break
    if d.rank == 0:
        write_json(out / 'complete.json', dict(step=step, completed=step == tc['steps'], ema_updates=ema.updates,
                                               checkpoint_sha256=sha(out / 'last.pt'), created_utc=utc()))
        run.finish()
    d.barrier()
    del forward, train, optimizers, sampler
    if not args.smoke and step == tc['steps']:
        from .evaluate import evaluate
        evaluate(study, model, compiled, ema, cfg, out, d)
    d.close()


if __name__ == '__main__':
    main()
