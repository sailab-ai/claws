"""State bytes -> screen with per-cell cross-attention and a small convolution stack: a compact, faster renderer than dit.py.

Byte tokens (embedded as in dit.py) go through a few self-attention blocks. Each patch x patch cell of the screen
(default 8 x 8: 27 x 20 cells, rows padded to 216; patch 4: 53 x 40, rows padded to 212) is a query that cross-attends to the byte tokens. Queries are rotated with the 2D RoPE of dit.py
and byte keys are not, so a byte that carries sin/cos of its value is compared with the cell's pixel row and column
directly, the same way at every position. Cells do not attend to each other; 3 x 3 convolutions on the cell grid
pass information between neighbouring cells (a sprite crossing a cell border). Each cell emits logits over the 128
palette classes for its patch x patch pixels, as in dit.py, so the loss and the output are the same.

Object slots (slots > 0): K learned slot queries read the byte tokens (cross-attention) and each other
(self-attention) for slot_layers rounds, so one slot can bind the bytes of one object (position, frame, color);
the cells then read bytes and slots together. slot_pos: each slot also states a screen position (y, x) as numbers,
and its keys are rotated with the RoPE of that position, so a cell compares its own position with a computed one
(e.g. Hero x plus a facing-dependent offset), not only with a byte value.

Cost per frame (width ~100 bytes, dim 256, 3 cross-attention blocks, 2 conv blocks): ~7 GFLOP, about 1/9 of the
42.5M DiT; the attention part needs no cell-to-cell attention.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .dit import CLASSES, PATCH, W, H, Block, frequencies, rotate


class CrossBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.nq, self.nk = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.q, self.kv, self.proj = nn.Linear(dim, dim), nn.Linear(dim, 2 * dim), nn.Linear(dim, dim)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x, mem, cos, sin, kcos=None, ksin=None):
        B, N, D = x.shape
        q = rotate(self.q(self.nq(x)).view(B, N, self.heads, D // self.heads).transpose(1, 2), cos, sin)
        k, v = self.kv(self.nk(mem)).view(B, mem.shape[1], 2, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        if kcos is not None:  # keys rotated per sample (B, 1, Nk, hd / 2): slots at their predicted positions
            k = rotate(k, kcos, ksin)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D)
        x = x + self.proj(a)
        return x + self.mlp(self.n2(x))


class ConvBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.body = nn.Sequential(nn.GroupNorm(1, dim), nn.Conv2d(dim, dim, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(dim, dim, 3, padding=1))

    def forward(self, x):
        return x + self.body(x)


class XConvRenderer(nn.Module):
    def __init__(self, width, dim=256, heads=4, enc_layers=2, xattn_layers=3, conv_layers=2, patch=PATCH, slots=0,
                 slot_layers=2, slot_pos=False):
        super().__init__()
        hd = dim // heads
        if hd % 4:
            raise ValueError('head dim must split into row and column rotation pairs')
        if W % patch:
            raise ValueError(f'screen width {W} must be a multiple of the cell size')
        self.patch = patch
        self.width, self.grid = width, ((H + patch - 1) // patch, W // patch)
        omega = frequencies(hd // 4)
        self.register_buffer('omega', omega, persistent=False)
        self.register_buffer('shifts', torch.arange(8), persistent=False)
        self.pos = nn.Parameter(torch.randn(width, dim) * .02)
        self.value = nn.Embedding(256, dim)
        self.bits = nn.Linear(8, dim)
        self.code = nn.Linear(2 * len(omega), dim)
        self.cells = nn.Parameter(torch.randn(self.grid[0] * self.grid[1], dim) * .02)
        gh, gw = self.grid
        rows = (torch.arange(gh * gw) // gw * patch + patch / 2)[:, None] * omega
        cols = (torch.arange(gh * gw) % gw * patch + patch / 2)[:, None] * omega
        angle = torch.cat([rows, cols], 1)
        self.register_buffer('cos', angle.cos(), persistent=False)
        self.register_buffer('sin', angle.sin(), persistent=False)
        self.register_buffer('cos0', torch.ones(width, hd // 2), persistent=False)  # bytes: no rotation
        self.register_buffer('sin0', torch.zeros(width, hd // 2), persistent=False)
        self.enc = nn.ModuleList(Block(dim, heads) for _ in range(enc_layers))
        self.slots = slots
        if slots:
            self.slot_q = nn.Parameter(torch.randn(slots, dim) * .02)
            self.slot_read = nn.ModuleList(CrossBlock(dim, heads) for _ in range(slot_layers))
            self.slot_mix = nn.ModuleList(Block(dim, heads) for _ in range(slot_layers))
            self.register_buffer('cos_s', torch.ones(slots, hd // 2), persistent=False)  # slots: no rotation
            self.register_buffer('sin_s', torch.zeros(slots, hd // 2), persistent=False)
        self.slot_pos = None
        if slots and slot_pos:  # each slot states a screen position (y, x); its keys are rotated to it
            self.slot_pos = nn.Linear(dim, 2)
            nn.init.zeros_(self.slot_pos.weight)
            with torch.no_grad():
                self.slot_pos.bias.copy_(torch.tensor([H / 2, W / 2]))
        self.cross = nn.ModuleList(CrossBlock(dim, heads) for _ in range(xattn_layers))
        self.conv = nn.Sequential(*(ConvBlock(dim) for _ in range(conv_layers)))
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, patch * patch * CLASSES)

    def forward(self, state):
        """state: (B, width) uint8 -> (B, 128, 210, 160) palette logits (class c = ALE palette index 2c)."""
        gh, gw = self.grid
        P = self.patch
        logits = self.cell_logits(state).view(-1, gh, gw, P, P, CLASSES).permute(0, 5, 1, 3, 2, 4).reshape(-1, CLASSES, gh * P, W)
        return logits[:, :, :H]

    def cell_targets(self, idx):
        """(B, 210, 160) ALE palette indices -> (B * cells * patch * patch,) classes in the order of cell_logits() rows
        (cell, row in cell, column in cell); the padded screen rows below 210 are -1 (ignored by fast_ce)."""
        gh, gw = self.grid
        P = self.patch
        t = torch.full((len(idx), gh * P, W), -1, dtype=torch.int16, device=idx.device)
        t[:, :H] = (idx // 2).to(torch.int16)
        return t.view(len(idx), gh, P, gw, P).permute(0, 1, 3, 2, 4).reshape(-1)

    def cell_logits(self, state):
        """The logits as the output layer emits them: (B, cells, patch * patch * 128), per cell (row in cell, column
        in cell, class). Training reads them in this layout (fast_ce: no permuted copy); forward() permutes."""
        v = state.long()
        bits = ((v[..., None] >> self.shifts) & 1).float()
        f = state.float()[..., None] * self.omega
        b = self.pos + self.value(v) + self.bits(bits) + self.code(torch.cat([f.sin(), f.cos()], -1))
        for blk in self.enc:
            b = blk(b, self.cos0, self.sin0)
        if self.slots:
            s = self.slot_q.expand(len(state), -1, -1)
            for read, mix in zip(self.slot_read, self.slot_mix):
                s = mix(read(s, b, self.cos_s, self.sin_s), self.cos_s, self.sin_s)
            b = torch.cat([b, s], 1)
        kcos = ksin = None
        if self.slot_pos is not None:
            with torch.autocast(state.device.type, enabled=False):  # angles reach hundreds of radians: fp32
                yx = self.slot_pos(s.float())
                omega = self.omega
                angle = torch.cat([yx[..., :1] * omega, yx[..., 1:] * omega], -1)  # rows half, columns half
                B = len(state)
                kcos = torch.cat([self.cos0.expand(B, -1, -1), angle.cos()], 1)[:, None]
                ksin = torch.cat([self.sin0.expand(B, -1, -1), angle.sin()], 1)[:, None]
        x = self.cells.expand(len(state), -1, -1)
        for blk in self.cross:
            x = blk(x, b, self.cos, self.sin, kcos, ksin)
        gh, gw = self.grid
        x = self.conv(x.transpose(1, 2).reshape(-1, x.shape[-1], gh, gw)).flatten(2).transpose(1, 2)
        return self.out(self.norm(x))
