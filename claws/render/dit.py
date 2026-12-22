"""State bytes -> screen, DiT-style: byte tokens and image tokens in one sequence with joint self-attention.

Byte tokens: position embedding + value embedding (256-entry table + linear map of its 8 bits + linear map of
sin/cos of the value at the RoPE frequencies). Image tokens: one per 8 x 8 patch of the screen padded from 210 to
216 rows (27 x 20 = 540), a learned embedding each. Attention uses 2D RoPE on image tokens: half of each head's
rotation pairs turn with the patch's pixel row, half with its pixel column; byte tokens are not rotated. A byte
whose value is a pixel coordinate v can project sin/cos(w v) onto those pairs, so the attention score of an image
token at x becomes a sum of cos(w (x - v) + phase): byte value and screen position are compared directly, the same
way for every position.

Output: each image token emits logits over the 128 palette colors for its 64 pixels (classes = ALE index // 2).
The screen is a function of the state, so per-pixel classification is exact in principle and its argmax is sharp.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

H, W, PATCH, CLASSES = 210, 160, 8, 128
HP = (H + PATCH - 1) // PATCH * PATCH  # 216


def frequencies(n=16, shortest=2., longest=512.):
    """n angular frequencies (radians per pixel or per value unit), periods from shortest to longest."""
    return 2 * math.pi / (shortest * (longest / shortest) ** (torch.arange(n) / (n - 1)))


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.n1, self.qkv, self.proj = nn.LayerNorm(dim), nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x, cos, sin):
        B, N, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, N, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D)
        x = x + self.proj(a)
        return x + self.mlp(self.n2(x))


def rotate(x, cos, sin):
    """RoPE on (B, heads, N, head_dim) with cos/sin of shape (N, head_dim / 2); pairs are (even, odd) dims."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)


class DiTRenderer(nn.Module):
    def __init__(self, width, dim=512, heads=8, layers=12):
        super().__init__()
        hd = dim // heads
        if hd % 4:
            raise ValueError('head dim must split into row and column rotation pairs')
        self.width, self.grid = width, (HP // PATCH, W // PATCH)
        omega = frequencies(hd // 4)
        self.register_buffer('omega', omega, persistent=False)
        self.register_buffer('shifts', torch.arange(8), persistent=False)
        self.pos = nn.Parameter(torch.randn(width, dim) * .02)
        self.value = nn.Embedding(256, dim)
        self.bits = nn.Linear(8, dim)
        self.code = nn.Linear(2 * len(omega), dim)
        self.image = nn.Parameter(torch.randn(self.grid[0] * self.grid[1], dim) * .02)
        gh, gw = self.grid
        rows = (torch.arange(gh * gw) // gw * PATCH + PATCH / 2)[:, None] * omega
        cols = (torch.arange(gh * gw) % gw * PATCH + PATCH / 2)[:, None] * omega
        angle = torch.cat([torch.zeros(width, hd // 2), torch.cat([rows, cols], 1)])  # bytes: no rotation
        self.register_buffer('cos', angle.cos(), persistent=False)
        self.register_buffer('sin', angle.sin(), persistent=False)
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, PATCH * PATCH * CLASSES)

    def forward(self, state):
        """state: (B, width) uint8 -> (B, 128, 210, 160) palette logits (class c = ALE palette index 2c)."""
        v = state.long()
        bits = ((v[..., None] >> self.shifts) & 1).float()
        f = state.float()[..., None] * self.omega
        b = self.pos + self.value(v) + self.bits(bits) + self.code(torch.cat([f.sin(), f.cos()], -1))
        x = torch.cat([b, self.image.expand(len(state), -1, -1)], 1)
        for blk in self.blocks:
            x = blk(x, self.cos, self.sin)
        p = self.out(self.norm(x[:, self.width:]))  # (B, gh*gw, P*P*C)
        gh, gw = self.grid
        logits = p.view(-1, gh, gw, PATCH, PATCH, CLASSES).permute(0, 5, 1, 3, 2, 4).reshape(-1, CLASSES, HP, W)
        return logits[:, :, :H]
