"""Train one game's renderer on the data written by claws.render.data.

The renderer classifies every pixel among the 128 palette colors; the loss is the per-pixel cross-entropy.
--stream N: every batch is fresh counterfactual pairs drawn by N CPU workers during training (claws.render.stream;
--p 1 = every pixel byte resampled uniformly); natural pairs are then used only for evaluation. --hard-frac f: the
trainer keeps the states of samples it still draws wrong (any pixel), and a fraction f of new samples start near them
(stream.py); every sample is still new. Otherwise each batch is half natural pairs and half stored counterfactual
pairs (--cf-frac). Evaluation on held-out natural pairs (the test trace) and held-out counterfactual pairs, on a fixed
set of images. Foreground pixels are those whose color differs from that pixel's most common color over the natural
train frames (sprites, digits, eaten pellets).

  python -m claws.render.train --data DIR/qbert --out DIR/ckpt/qbert --arch xconv --stream 16 --hard-frac .3
  torchrun --standalone --nproc_per_node 4 -m claws.render.train ...   (data parallel; --batch is per GPU)

Training needs a CUDA GPU. Set WANDB_MODE=online to log to Weights & Biases; metrics.jsonl is written either way.
"""
import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..utils import sha256
from .data import SPECS

from .dit import CLASSES, DiTRenderer
from .fast_ce import fixed_ce_rows
from .xconv import XConvRenderer
from .stream import Stream

torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

PALETTE = Path(__file__).resolve().parent / 'palette.json'  # ALE palette index -> RGB (all 128 NTSC colors)


def load(data, split):
    out = {}
    for kind in ('natural', 'cf'):
        s = Path(data) / f'{split}_{kind}_states.npy'
        if s.exists():
            out[kind] = (np.load(s, mmap_mode='r'), np.load(Path(data) / f'{split}_{kind}_screens.npy', mmap_mode='r'))
    return out


def fixed_cross_entropy(logits, target, dim=1):
    """Cross-entropy written as softplus(logsumexp_{j != t}(z_j - z_t)): the same value as F.cross_entropy, but the
    target gradient is -sigmoid(-margin) instead of p_t - 1, which rounds to zero once p_t is 1 in floating point.
    """
    z = logits.float()
    t = target.long().unsqueeze(dim)
    other = (z - z.gather(dim, t)).scatter(dim, t, -torch.inf)
    return F.softplus(torch.logsumexp(other, dim=dim)).mean()


class CellLogits(torch.nn.Module):
    """The xconv model with cell_logits() as its forward, so DDP and torch.compile wrap the training call."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, state):
        return self.model.cell_logits(state)


def modal_screen(screens, device, n=20000):
    """Each pixel's most common palette index over (up to n) screens."""
    idx = np.random.default_rng(0).choice(len(screens), min(n, len(screens)), replace=False)
    counts = torch.zeros(screens.shape[1] * screens.shape[2], 256, device=device)
    for i in range(0, len(idx), 1000):
        x = torch.from_numpy(screens[np.sort(idx[i:i + 1000])]).to(device).long().flatten(1)
        counts.scatter_add_(1, x.T, torch.ones_like(x.T, dtype=torch.float))
    return counts.argmax(1).view(screens.shape[1], screens.shape[2]).to(torch.uint8)


@torch.no_grad()
def evaluate(model, sets, lut, modal, device, cols, batch=256):
    model.eval()
    res = {}
    for name, (states, screens) in sets.items():
        l1, psnr, bad, fg_err, fg_bad, wrong = [], [], [], [], [], []
        for i in range(0, len(states), batch):
            s = torch.from_numpy(states[i:i + batch]).to(device)[:, cols]
            idx = torch.from_numpy(screens[i:i + batch]).to(device)
            y, fg = lut[idx.long()].permute(0, 3, 1, 2), idx != modal
            with torch.autocast('cuda', torch.bfloat16):
                cls = model(s).argmax(1)
            wrong.append((cls != idx // 2).sum((1, 2)).float())
            pred = lut[cls * 2].permute(0, 3, 1, 2)
            err = (pred - y).abs()
            l1.append(err.mean((1, 2, 3)))
            psnr.append(-10 * torch.log10((err ** 2).mean((1, 2, 3)).clamp_min(1e-10)))
            bad.append((err.amax(1) > .1).float().mean((1, 2)))
            fg_err.append(err.mean(1)[fg]), fg_bad.append((err.amax(1) > .1)[fg].float())
        res[f'{name}/l1'] = torch.cat(l1).mean().item()
        res[f'{name}/psnr'] = torch.cat(psnr).mean().item()
        res[f'{name}/bad_pixel_frac'] = torch.cat(bad).mean().item()
        res[f'{name}/fg_l1'] = torch.cat(fg_err).mean().item()
        res[f'{name}/fg_bad_pixel_frac'] = torch.cat(fg_bad).mean().item()
        w = torch.cat(wrong)
        res[f'{name}/exact_frame_frac'] = (w == 0).float().mean().item()
        res[f'{name}/le5_frame_frac'] = (w <= 5).float().mean().item()
        res[f'{name}/wrong_pixels_mean'] = w.mean().item()
    model.train()
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--data', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--run-name', help='W&B run name (default: render-GAME)')
    p.add_argument('--steps', type=int, default=200000)
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--warmup', type=int, default=2000)
    p.add_argument('--schedule', choices=('cosine', 'constant'), default='cosine',
                   help='constant: the learning rate stays at --lr after warmup (train on fresh samples for as long as wanted)')
    p.add_argument('--cf-frac', type=float, default=.5)
    p.add_argument('--stream', type=int, default=0, help='CPU workers drawing fresh pairs (0: stored data)')
    p.add_argument('--p', type=float, default=1.0, help='with --stream: resampling probability of each pixel byte; '
                   'negative: p ~ U(0, 1) drawn per sample (mixed p: samples from near-natural to uniform)')
    p.add_argument('--hard-frac', type=float, default=0., help='with --stream: share of samples started near hard ones')
    p.add_argument('--prev', action='store_true', help='the model also reads the state the frame is drawn from (before the '
                   'step): input = [previous input columns, input columns]; stored counterfactual sets are not evaluated')
    p.add_argument('--natural-mix', type=float, default=0., help='with --stream: share of every batch taken from the stored '
                   'natural train pairs (real play; the rest is streamed)')
    p.add_argument('--p-natural', type=float, default=0., help='with --stream: share of the other samples that are near-natural '
                   '(a natural base only stepped, nothing resampled)')
    p.add_argument('--hard-p', type=float, default=.3, help='resampling probability around a hard state')
    p.add_argument('--hard-cap', type=int, default=8192, help='hard states kept per GPU')
    p.add_argument('--arch', choices=('xconv', 'dit'), default='xconv')
    p.add_argument('--layers', type=int, default=12, help='--arch dit: joint attention blocks')
    p.add_argument('--heads', type=int, default=4)
    p.add_argument('--xattn-layers', type=int, default=3, help='--arch xconv: cell -> byte cross-attention blocks')
    p.add_argument('--conv-layers', type=int, default=2, help='--arch xconv: residual 3x3 conv blocks on the cell grid')
    p.add_argument('--patch', type=int, default=8, help='--arch xconv: cell size in pixels (one query per cell)')
    p.add_argument('--slots', type=int, default=0, help='--arch xconv: object slots read from the bytes (0: none)')
    p.add_argument('--slot-layers', type=int, default=2, help='--arch xconv: slot read + slot mix rounds')
    p.add_argument('--slot-pos', action='store_true', help='--arch xconv: slots state positions; their keys are rotated to them')
    p.add_argument('--compile', action='store_true')
    p.add_argument('--ema', type=float, default=0.,
                   help='decay of an exponential moving average of the weights (rank 0), evaluated and saved alongside')
    p.add_argument('--dim', type=int, default=256)
    p.add_argument('--enc-layers', type=int, default=2, help='--arch xconv: byte self-attention blocks')
    p.add_argument('--eval-every', type=int, default=5000)
    p.add_argument('--eval-size', type=int, default=4096)
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()

    rank, world = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))
    if world > 1:
        torch.distributed.init_process_group('nccl')
        torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((Path(a.data) / 'meta.json').read_text())
    device = torch.device('cuda', torch.cuda.current_device())
    torch.manual_seed(a.seed)
    lut = torch.zeros(256, 3)
    for i, rgb in json.loads(PALETTE.read_text()).items():
        lut[int(i)] = torch.tensor(rgb) / 255.
    lut = lut.to(device)
    train, test = load(a.data, 'train'), load(a.data, 'test')
    W = meta['width']
    pidx = {}  # stored natural pairs: row of the previous state (same trace; a trace's first row stands for itself)
    for split, d in (('train', train), ('test', test)):
        frames = [int(t['frames']) for t in meta['traces'][split]]
        if 'natural' in d and sum(frames) == len(d['natural'][0]):
            q = np.arange(len(d['natural'][0])) - 1
            starts = np.cumsum([0] + frames[:-1])
            q[starts] = starts
            pidx[split] = q
        elif a.prev:
            raise RuntimeError(f'--prev: {split} natural rows do not match the trace lengths in meta.json')

    def rows(split, s, i):
        """Stored natural rows i as model states: [previous state, state] with --prev, else the state."""
        return np.concatenate([np.asarray(s[pidx[split][i]]), np.asarray(s[i])], 1) if a.prev else s[i]

    fixed = {}
    for kind, (s, o) in test.items():
        if a.prev and kind != 'natural':
            continue  # stored counterfactual pairs have no previous state
        idx = np.sort(np.random.default_rng(1).choice(len(s), min(a.eval_size, len(s)), replace=False))
        fixed[f'test_{kind}'] = (rows('test', s, idx) if kind == 'natural' else s[idx], o[idx])
    s, o = train['natural']
    idx = np.sort(np.random.default_rng(2).choice(len(s), min(a.eval_size, len(s)), replace=False))
    fixed['train_natural'] = (rows('train', s, idx), o[idx])

    modal = modal_screen(train['natural'][1], device)
    cols = torch.tensor(meta.get('input', range(meta['width'])), device=device)  # state columns the model reads
    if a.prev:  # model states are [previous state, state]: read the input columns of both
        cols = torch.cat([cols, cols + W])
    if a.arch == 'dit':
        model = DiTRenderer(len(cols), a.dim, heads=a.heads, layers=a.layers).to(device)
    else:
        model = XConvRenderer(len(cols), a.dim, a.heads, a.enc_layers, a.xattn_layers, a.conv_layers, a.patch,
                              a.slots, a.slot_layers, a.slot_pos).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(.9, .95), weight_decay=.01)
    decay = (lambda t: 1.) if a.schedule == 'constant' else (lambda t: .5 * (1 + math.cos(math.pi * min(t, a.steps) / a.steps)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1, (t + 1) / a.warmup) * decay(t))
    step, run_id, hours = 0, None, 0.
    ckpt = out / 'last.pt'
    c = torch.load(ckpt, map_location=device, weights_only=True) if ckpt.exists() else None
    if c is not None:
        model.load_state_dict(c['model']), opt.load_state_dict(c['opt']), sched.load_state_dict(c['sched'])
        step, run_id, hours = c['step'], c['wandb_id'], c.get('hours', 0.)
    ema = None
    if a.ema and rank == 0:  # starts from the current weights (also when added to a resumed run)
        ema = copy.deepcopy(model).eval().requires_grad_(False)
        if c is not None and c.get('ema') is not None:
            ema.load_state_dict(c['ema'])
    fused = a.arch == 'xconv'
    body = CellLogits(model) if fused else model  # fused: the training step reads cell-layout logits
    net = torch.nn.parallel.DistributedDataParallel(body) if world > 1 else body
    if a.compile:
        net = torch.compile(net)
    began = time.time()  # wall-clock hours (training + evaluation) accumulate across resumes
    rng = np.random.default_rng((a.seed + step, rank))
    params = sum(p.numel() for p in model.parameters())
    track = rank == 0 and os.environ.get('WANDB_MODE', 'disabled') != 'disabled'
    if track:
        import wandb
        run = wandb.init(project='claws', name=a.run_name or f'render-{meta["game"]}', id=run_id, resume='allow',
                         config=dict(vars(a), params=params, gpus=world, global_batch=a.batch * world, game=meta['game'],
                                     width=meta['width'], input_width=len(cols), pixel_bytes=len(meta['pixel_bytes']),
                                     train={k: len(v[0]) for k, v in train.items()},
                                     test={k: len(v[0]) for k, v in test.items()}))
        run_id = run.id

    def log(row, step):
        with (out / 'metrics.jsonl').open('a') as f:
            f.write(json.dumps(dict(step=step, **row)) + '\n')
        if track:
            run.log(row, step=step)

    if rank == 0:
        print(f'{meta["game"]}: {params / 1e6:.1f}M params, {world} GPUs', flush=True)
    n_cf = int(round(a.batch * a.cf_frac)) if 'cf' in train else 0
    n_nat = int(round(a.batch * a.natural_mix)) if a.stream else 0
    if a.stream:
        if sha256(SPECS / f'{meta["game"]}.json') != meta['spec_sha256']:
            raise RuntimeError('the render spec changed since the data (prep.npz) was written')
        hard = None
        if a.hard_frac:
            hard = (torch.zeros(a.hard_cap, meta['width'], dtype=torch.uint8).share_memory_(),
                    torch.zeros(1, dtype=torch.int64).share_memory_())
        batches = iter(torch.utils.data.DataLoader(
            Stream(meta['game'], Path(a.data) / 'prep.npz', a.batch - n_nat, None if a.p < 0 else a.p, seed=(a.seed, step, rank), hard=hard,
                   hard_frac=a.hard_frac, hard_p=a.hard_p, natural_frac=a.p_natural, prev=a.prev), batch_size=None,
            num_workers=a.stream, prefetch_factor=4, pin_memory=True))
    t0 = time.time()
    while step < a.steps:
        if a.stream:
            *st, idx = (x.to(device, non_blocking=True) for x in next(batches))
            st = torch.cat(st, 1)  # --prev: [state before the last frame, state]
            if n_nat:
                s, o = train['natural']
                i = np.sort(rng.integers(0, len(s), n_nat))
                st = torch.cat([torch.from_numpy(rows('train', s, i)).to(device), st])
                idx = torch.cat([torch.from_numpy(np.asarray(o[i])).to(device), idx])
        else:
            parts = []
            for kind, n in (('natural', a.batch - n_cf), ('cf', n_cf)):
                if n:
                    s, o = train[kind]
                    i = np.sort(rng.integers(0, len(s), n))
                    parts.append((s[i], o[i]))
            st = torch.from_numpy(np.concatenate([q[0] for q in parts])).to(device, non_blocking=True)
            idx = torch.from_numpy(np.concatenate([q[1] for q in parts])).to(device, non_blocking=True)
        with torch.autocast('cuda', torch.bfloat16):
            pred = net(st[:, cols])
            if fused:
                loss, ok = fixed_ce_rows(pred.reshape(-1, CLASSES), model.cell_targets(idx), n_valid=idx.numel())
            else:
                loss = fixed_cross_entropy(pred, idx // 2)
        with torch.no_grad():
            wrong = ~ok.view(len(idx), -1).all(1) if fused else (pred.argmax(1) != idx // 2).flatten(1).any(1)
        if a.stream and hard is not None and wrong.any():
            bad = st[wrong][:, -W:].cpu()  # the state itself (with --prev the second half)
            at = (int(hard[1]) + torch.arange(len(bad))) % a.hard_cap
            hard[0][at] = bad
            hard[1].add_(len(bad))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(), sched.step()
        if ema is not None:
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - a.ema)
        step += 1
        if step % 100 == 0 and rank == 0:
            rate = 100 / (time.time() - t0)
            extra = {'train/wrong_sample_frac': wrong.float().mean().item()}
            if a.stream and hard is not None:
                extra['train/hard_states'] = int(hard[1])
            log({'train/loss': loss.item(), 'train/grad_norm': gn.item(), 'lr': sched.get_last_lr()[0],
                       'steps_per_s': rate, 'samples_per_s': rate * a.batch * world,
                       'time/hours': hours + (time.time() - began) / 3600, **extra}, step)
            if step % 1000 == 0:
                print(f'step {step} loss {loss.item():.4f} {rate:.1f} steps/s {extra}', flush=True)
            t0 = time.time()
        if (step % a.eval_every == 0 or step == a.steps) and rank == 0:
            res = evaluate(model, fixed, lut, modal, device, cols)
            if ema is not None:
                res.update({f'ema/{k}': v for k, v in evaluate(ema, fixed, lut, modal, device, cols).items()})
            torch.cuda.empty_cache()  # evaluation's large logits would otherwise fragment memory for training
            log({**res, 'time/hours': hours + (time.time() - began) / 3600}, step)
            print(step, {k: round(v, 4) for k, v in res.items()}, flush=True)
            # written to a temporary file and renamed: a job killed mid-save leaves the previous last.pt intact
            tmp = ckpt.with_suffix('.tmp')
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step,
                            wandb_id=run_id, args=vars(a), meta=meta, hours=hours + (time.time() - began) / 3600,
                            ema=ema.state_dict() if ema is not None else None), tmp)
            os.replace(tmp, ckpt)
    if track:
        run.finish()
    if world > 1:
        torch.distributed.barrier()  # rank 0 may still be evaluating the last step
        torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
