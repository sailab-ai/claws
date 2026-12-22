"""Fused fixed cross-entropy over rows of palette logits: one pass reads each row once and writes the loss, the
gradient and whether the row's argmax is the target.

Same value and gradient as train.fixed_cross_entropy (softplus(logsumexp_{j != t}(z_j - z_t)), mean over valid rows):
with m = logsumexp_{j != t} z_j - z_t, the gradient is -sigmoid(m) at the target and sigmoid(m) * softmax_{j != t}(z)_j
elsewhere, so the target gradient never rounds to zero. The eager version materializes several fp32 copies of the
logits (cast, subtract, scatter, logsumexp and their backward); this one keeps bf16 in and bf16 out.

Rows are (N, C) contiguous, C = 128 classes. Targets < 0 are ignored (the padded screen rows). The gradient is
computed in the forward (it only depends on the logits) and scaled by the upstream gradient in the backward.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _fixed_ce_rows(z_ptr, t_ptr, g_ptr, part_ptr, ok_ptr, N, scale, C: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    cols = tl.arange(0, C)
    inside = rows < N
    offs = rows[:, None] * C + cols[None, :]
    z = tl.load(z_ptr + offs, mask=inside[:, None], other=0.).to(tl.float32)
    t = tl.load(t_ptr + rows, mask=inside, other=-1).to(tl.int32)
    valid = inside & (t >= 0)
    is_t = cols[None, :] == t[:, None]
    zt = tl.sum(tl.where(is_t, z, 0.), 1)
    zo = tl.where(is_t, -float('inf'), z)
    mo = tl.max(zo, 1)
    e = tl.exp(zo - mo[:, None])
    s = tl.sum(e, 1)
    m = mo + tl.log(s) - zt
    loss = tl.maximum(m, 0.) + tl.log(1. + tl.exp(-tl.abs(m)))  # softplus(m)
    sig = 1. / (1. + tl.exp(-m))
    g = tl.where(is_t, -sig[:, None], (sig / s)[:, None] * e) * scale
    g = tl.where(valid[:, None], g, 0.)
    tl.store(g_ptr + offs, g.to(g_ptr.dtype.element_ty), mask=inside[:, None])
    tl.store(part_ptr + pid, tl.sum(tl.where(valid, loss, 0.), 0))
    tl.store(ok_ptr + rows, (zt > mo) | (t < 0), mask=inside)


class _FixedCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, t, n_valid):
        N, C = z.shape
        g = torch.empty_like(z)
        block = 32
        grid = triton.cdiv(N, block)
        part = torch.empty(grid, device=z.device, dtype=torch.float32)
        ok = torch.empty(N, device=z.device, dtype=torch.bool)
        _fixed_ce_rows[(grid,)](z, t, g, part, ok, N, 1. / n_valid, C=C, BLOCK=block)
        ctx.save_for_backward(g)
        ctx.mark_non_differentiable(ok)
        return part.sum() / n_valid, ok

    @staticmethod
    def backward(ctx, grad_loss, grad_ok):
        g, = ctx.saved_tensors
        return g * grad_loss.to(g.dtype), None, None


def fixed_ce_rows(z, t, n_valid=None):
    """z: (N, C) logits (contiguous), t: (N,) int targets (< 0: ignored), n_valid: the number of t >= 0 if known
    (saves a device sync). Returns (mean loss over valid rows, ok) with ok[i] = row i's argmax is its target
    (strictly larger than every other logit) or the row is ignored."""
    z, t = z.contiguous(), t.contiguous()
    if n_valid is None:
        n_valid = int((t >= 0).sum())
    return _FixedCE.apply(z, t, max(n_valid, 1))
