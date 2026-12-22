"""Frame-exactness of a trained renderer on every held-out pair of its data directory.

For the natural test traces (one row per held-out game) and the uniform test set: the share of frames drawn with
every pixel right, with at most 5 wrong, and the mean wrong pixels per frame (palette classes, ALE index // 2, as the
model draws them). The worst frames are listed with their row in the test arrays.

  python -m claws.render.evaluate --ckpt CKPT/last.pt [--data DIR] --out eval.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .dit import DiTRenderer
from .xconv import XConvRenderer

torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False


def build(args, width):
    if args['arch'] == 'dit':
        return DiTRenderer(width, args['dim'], heads=args.get('heads', 8), layers=args['layers'])
    if args['arch'] == 'xconv':
        return XConvRenderer(width, args['dim'], args['heads'], args['enc_layers'], args['xattn_layers'],
                             args['conv_layers'], args.get('patch', 8), args.get('slots', 0), args.get('slot_layers', 2),
                             args.get('slot_pos', False))
    raise ValueError(f"no palette-class model for --arch {args['arch']}")


@torch.no_grad()
def wrong_pixels(model, states, screens, cols, device, batch=256, prev=None):
    """prev: for each row, the row of its previous state (a --prev model reads [previous state, state])."""
    out = np.empty(len(states), np.int64)
    for i in range(0, len(states), batch):
        x = np.array(states[i:i + batch])
        if prev is not None:
            x = np.concatenate([np.array(states[prev[i:i + batch]]), x], 1)
        s = torch.from_numpy(x).to(device)[:, cols]
        idx = torch.from_numpy(np.array(screens[i:i + batch])).to(device)
        with torch.autocast('cuda', torch.bfloat16):
            out[i:i + batch] = (model(s).argmax(1) != idx // 2).sum((1, 2)).cpu().numpy()
    return out


def summary(w):
    return dict(frames=int(len(w)), exact=float((w == 0).mean()), le5=float((w <= 5).mean()),
                mean_wrong=float(w.mean()), max_wrong=int(w.max()) if len(w) else 0)


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--ckpt', required=True)
    p.add_argument('--data', help='default: the data directory the checkpoint was trained on')
    p.add_argument('--out', required=True)
    p.add_argument('--worst', type=int, default=20)
    p.add_argument('--ema', action='store_true', help="evaluate the checkpoint's EMA weights")
    a = p.parse_args()
    device = torch.device('cuda')
    c = torch.load(a.ckpt, map_location=device, weights_only=True)
    data = Path(a.data or c['args']['data'])
    meta = json.loads((data / 'meta.json').read_text())
    cols = torch.tensor(meta.get('input', range(meta['width'])), device=device)
    prev = bool(c['args'].get('prev'))
    if prev:  # [previous state, state]; previous rows within each held-out game (its first row stands for itself)
        cols = torch.cat([cols, cols + meta['width']])
        frames = [int(t['frames']) for t in meta['traces']['test']]
        pidx = np.arange(sum(frames)) - 1
        starts = np.cumsum([0] + frames[:-1])
        pidx[starts] = starts
    model = build(c['args'], len(cols)).to(device)
    model.load_state_dict(c['ema'] if a.ema else c['model'])
    model.eval()
    res = dict(ckpt=a.ckpt, ema=a.ema, step=c['step'], hours=c.get('hours'), data=str(data), sets={})
    for name in ('test_natural', 'test_cf'):
        f = data / f'{name}_states.npy'
        if not f.exists() or (prev and name != 'test_natural'):
            continue  # stored counterfactual pairs have no previous state
        states = np.load(f, mmap_mode='r')
        w = wrong_pixels(model, states, np.load(data / f'{name}_screens.npy', mmap_mode='r'), cols, device,
                         prev=pidx if prev else None)
        r = summary(w)
        worst = np.argsort(-w)[:a.worst]
        r['worst'] = [dict(row=int(i), wrong=int(w[i])) for i in worst if w[i]]
        if name == 'test_natural':  # per held-out game, in the order of meta['traces']['test']
            ends = np.cumsum([t['frames'] for t in meta['traces']['test']])
            r['games'] = [dict(path=t['path'], **summary(w[e - t['frames']:e]))
                          for t, e in zip(meta['traces']['test'], ends)]
        res['sets'][name] = r
        print(name, {k: v for k, v in r.items() if k not in ('worst', 'games')}, flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
