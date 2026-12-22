"""Pixel observations for PPO: the WM's state drawn by the game's renderer, and the same preprocessing on ALE's screen.

Observation (the usual Atari PPO one): per agent step (4 frames) the max of the last two frames' grayscale screens,
resized to 84 x 84, the last 4 of those stacked. Both arms use the same functions from the 210 x 160 palette screen
on: gray() (ALE's luminance of the NTSC palette) and to84() (area resize on the GPU), so the only difference between
the arms is where the palette screen comes from: ALE's getScreen() or the renderer's argmax.

The renderer draws the screen of the frame that produced state t+1 from the renderer columns of state t+1 (and of
state t with --prev). Every column must be a byte the WM predicts (RAM index, or ale-py payload offset for columns
>= 128) or have an exact rule over WM-predicted bytes (a lookup table fitted on natural traces).
Renderer rejects any input byte that cannot be supplied.
"""
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from claws.rl.models import layout
from claws.rl.wm_env import FRAMES, NOOP_MAX, ALEEnv, WMEnv
from claws.render.xconv import XConvRenderer

ROOT = Path(__file__).resolve().parents[2]
_RENDER_DIR = Path(os.getenv('CLAWS_RENDERERS', ROOT / 'assets' / 'renderers'))
RENDERERS = {p.stem: p for p in _RENDER_DIR.glob('*.pt')}
RULES = _RENDER_DIR / 'rules'

H, W_, SIZE, STACK = 210, 160, 84, 4
_RGB = json.loads((ROOT / 'claws/render/palette.json').read_text())
# ALE's grayscale: round(0.2989 R + 0.5870 G + 0.1140 B) of the NTSC palette, indexed by palette index (even)
GRAY_NP = np.zeros(256, np.uint8)
for k, (r, g, b) in _RGB.items():
    GRAY_NP[int(k)] = GRAY_NP[int(k) + 1] = round(.2989 * r + .5870 * g + .1140 * b)


def to84(gray):
    """(B, 210, 160) uint8 grayscale -> (B, 84, 84) uint8 (area resize)."""
    return F.interpolate(gray[:, None].float(), (SIZE, SIZE), mode='area').round().to(torch.uint8)[:, 0]


def _columns(game, target, live):
    """(checkpoint, renderer input columns, their keys ('ram', i) / ('payload', offset), key -> position in S)."""
    if game not in RENDERERS:
        raise FileNotFoundError(f'Missing {_RENDER_DIR / (game + ".pt")}. For UpNDown run python scripts/fetch.py --pixels')
    ck = torch.load(RENDERERS[game], map_location='cpu', weights_only=True)
    meta = ck['meta']
    cols = [int(c) for c in meta['input']]
    fields = [int(f) for f in meta['fields']]
    pos = {}
    for j, t in enumerate(target):
        if t < 128:
            pos[('ram', t)] = j
        elif t - 128 < len(live):
            pos[('payload', int(live[t - 128]))] = j
    keys = [('ram', c) if c < 128 else ('payload', fields[c - 128]) for c in cols]
    return ck, cols, keys, pos


class Renderer:
    """The game's renderer reading the WM's target vector."""

    def __init__(self, game, target, live, device, compile=True):
        ck, cols, keys, pos = _columns(game, target, live)
        args = ck['args']
        self.prev = bool(args.get('prev'))
        self.rules = []  # (position in the input columns, key positions in S, key lags, table keys, values, default)
        if (RULES / f'{game}.npz').exists():
            z = np.load(RULES / f'{game}.npz')
            for c in z['columns'].tolist():
                if c not in cols or keys[cols.index(c)] in pos:
                    continue
                key = z[f'{c}.key']
                self.rules.append((cols.index(c), [pos[('ram' if r else 'payload', int(v))] for r, v, _ in key],
                                   [int(lag) for *_, lag in key], torch.tensor(z[f'{c}.keys'], device=device),
                                   torch.tensor(z[f'{c}.vals'], device=device), int(z[f'{c}.default'])))
        ruled = {r[0] for r in self.rules}
        missing = [k for i, k in enumerate(keys) if k not in pos and i not in ruled]
        if missing:
            raise SystemExit(f'{game}: the renderer reads bytes the WM does not predict: {missing}')
        self.index = torch.tensor([pos.get(k, 0) for k in keys], device=device)
        n = len(cols) * (2 if self.prev else 1)
        self.model = XConvRenderer(n, args['dim'], args['heads'], args['enc_layers'], args['xattn_layers'],
                                   args['conv_layers'], args.get('patch', 8), args.get('slots', 0),
                                   args.get('slot_layers', 2), args.get('slot_pos', False))
        sd = ck.get('state_dict') or ck.get('ema') or ck['model']
        self.model.load_state_dict(sd)
        self.model = self.model.to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.fwd = torch.compile(self.model, dynamic=False) if compile and device.type == "cuda" else self.model
        self.gray = torch.tensor(GRAY_NP, device=device)
        self.device = device

    def columns(self, s, s_prev):
        """The renderer's input columns of state s (rules read s and the state before it)."""
        x = s[:, self.index]
        for i, idx, lags, keys, vals, default in self.rules:
            k = torch.zeros(len(s), dtype=torch.long, device=s.device)
            for j, lag in zip(idx, lags):
                k = k * 256 + (s_prev if lag else s)[:, j].long()
            p = torch.searchsorted(keys, k).clamp(max=len(keys) - 1)
            x[:, i] = torch.where(keys[p] == k, vals[p], default)
        return x

    @torch.no_grad()
    def classes(self, s, s_prev, s_prev2=None, chunk=128):
        """WM states t+1, t (and t-1 for rules of --prev renderers) -> (B, 210, 160) palette index (even) of the
        frame drawn while stepping t -> t+1."""
        x = self.columns(s, s_prev)
        if self.prev:
            x = torch.cat([self.columns(s_prev, s_prev if s_prev2 is None else s_prev2), x], 1)
        out = []
        for i in range(0, len(x), chunk):
            with torch.autocast(self.device.type, torch.bfloat16):
                out.append(self.fwd(x[i:i + chunk]).argmax(1).to(torch.uint8) * 2)
        return torch.cat(out)

    def gray_screen(self, s, s_prev, s_prev2=None):
        return self.gray[self.classes(s, s_prev, s_prev2).long()]


class PixelWMEnv(WMEnv):
    """WMEnv whose observation is the stacked 84 x 84 frames the renderer draws from the WM's own states."""

    def __init__(self, game, n, device, seed=0, **kw):
        super().__init__(game, n, device, seed, **kw)
        target, live, _ = layout(game)
        self.renderer = Renderer(game, target, live, self.device, kw.get('compile', True) and self.device.type == 'cuda')
        self.obs_shape = (STACK, SIZE, SIZE)
        # frames along the NOOP start: seq[j] = S after j frames; start[k] = seq[1 + FRAMES + k] (WMEnv._start_table)
        s, frame = self.traj[:1], torch.zeros(1, dtype=torch.long, device=self.device)
        noop = torch.zeros(1, dtype=torch.uint8, device=self.device)
        seq = [s]
        for _ in range(1 + NOOP_MAX + FRAMES):
            s, frame = self.advance(s, frame, noop, self.model), frame + 1
            seq.append(s)
        seq = torch.cat(seq)
        j = torch.arange(NOOP_MAX, device=self.device) + 1 + FRAMES
        if (seq[j] != self.start).any():
            raise RuntimeError(f'{game}: start sequence differs from the start table')
        self.start_obs = self._obs(seq[j - 3], seq[j - 2], seq[j - 1], seq[j])
        self.stack = self.start_obs[:1, None].expand(n, STACK, -1, -1).clone()

    def _obs(self, s1, s2, s3, s4):
        """84 x 84 max of the frames that produced s3 and s4."""
        g = torch.maximum(self.renderer.gray_screen(s3, s2, s1), self.renderer.gray_screen(s4, s3, s2))
        self.screen = g  # full-resolution max-pooled frame, for pixel_lockstep.py
        return to84(g)

    @torch.no_grad()
    def frames(self, idx, a, count):
        s, started, frame = self.state[idx], self.started[idx], self.frame[idx]
        rew = torch.zeros(len(idx), device=self.device)
        over = torch.zeros(len(idx), dtype=torch.bool, device=self.device)
        hist = [s]
        for j in range(int(count.max())):
            live = (count > j) & ~over
            nxt = self.advance(s, frame, a)
            rew += torch.where(live, self.readout.reward(s, nxt).float(), 0.)
            s = torch.where(live[:, None], nxt, s)
            frame = frame + live.long()
            started |= live & self.readout.started(s)
            over |= live & started & self.readout.terminal(s)
            hist.append(s)
        self.state[idx], self.started[idx], self.frame[idx] = s, started, frame
        new = self._obs(*hist[-4:])
        self.stack[idx] = torch.cat([self.stack[idx, 1:], new[:, None]], 1)
        return rew, over

    def reset(self, idx=None, noops=None):
        idx = torch.arange(self.n, device=self.device) if idx is None else idx
        if noops is None:
            noops = torch.randint(0, NOOP_MAX, (len(idx),), generator=self.gen, device=self.device)
        super().reset(idx, noops)
        self.stack[idx] = self.start_obs[noops][:, None].expand(-1, STACK, -1, -1)
        return self.stack

    def step(self, actions):
        _, rew, done, end, finished = super().step(actions)
        return self.stack, rew, done, end, finished


class PixelALEEnv(ALEEnv):
    """ALEEnv whose observation is the same stacked 84 x 84 frames made from ALE's own screen."""

    def __init__(self, game, n, device, seed=0, workers=16, **kw):
        super().__init__(game, n, device, seed, workers, pixels=True, **kw)
        self.obs_shape = (STACK, SIZE, SIZE)
        self.stack = torch.zeros(n, STACK, SIZE, SIZE, dtype=torch.uint8, device=self.device)

    def reset(self):
        super().reset()
        self.stack[:] = to84(torch.tensor(self.screens, device=self.device))[:, None]
        return self.stack

    def step(self, actions):
        _, rew, done, end, finished = super().step(actions)
        new = to84(torch.tensor(self.screens, device=self.device))
        self.stack = torch.cat([self.stack[:, 1:], new[:, None]], 1)
        if end.any():  # these games were reset in the worker: their screen is the new game's first frame
            self.stack[end] = new[end][:, None].expand(-1, STACK, -1, -1)
        return self.stack, rew, done, end, finished
