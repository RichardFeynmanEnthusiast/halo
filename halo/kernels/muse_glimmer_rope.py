"""Out-of-place split-half RoPE with the model's per-product rounding."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["seq", "tokens", "batch_stride", "seq_stride", "head_stride", "cos_batch_stride"])
def _rotate(
    src,
    cos,
    sin,
    dst,
    seq,
    tokens,
    batch_stride,
    seq_stride,
    head_stride,
    cos_batch_stride,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    INVERSE: tl.constexpr,
    TILE: tl.constexpr,
):
    elem = tl.program_id(0) * TILE + tl.arange(0, TILE)
    token = elem // (HEADS * WIDTH)
    head = elem // WIDTH % HEADS
    col = elem % WIDTH
    batch = token // seq
    pos = token % seq
    offset = batch * batch_stride + pos * seq_stride + head * head_stride
    trig_offset = batch * cos_batch_stride + pos * WIDTH + col
    half: tl.constexpr = WIDTH // 2
    mask = token < tokens
    direct = tl.load(src + offset + col, mask, other=0).to(tl.float32)
    rotated = tl.load(src + offset + (col + half) % WIDTH, mask, other=0).to(tl.float32)
    sign = tl.where((col < half) != INVERSE, -1.0, 1.0)
    c = tl.load(cos + trig_offset, mask, other=0).to(tl.float32)
    s = tl.load(sin + trig_offset, mask, other=0).to(tl.float32)
    dtype: tl.constexpr = dst.dtype.element_ty
    lhs = (direct * c).to(dtype).to(tl.float32)
    rhs = (rotated * sign * s).to(dtype).to(tl.float32)
    tl.store(dst + elem, lhs + rhs, mask)


def _apply(x, cos, sin, *, inverse):
    batch, heads, seq, width = x.shape
    if x.stride(-1) != 1:
        x = x.contiguous()
    out = torch.empty((batch, seq, heads, width), device=x.device, dtype=x.dtype)
    tile = 256
    _rotate[(triton.cdiv(out.numel(), tile),)](
        x,
        cos,
        sin,
        out,
        seq,
        batch * seq,
        x.stride(0),
        x.stride(2),
        x.stride(1),
        0 if cos.shape[0] == 1 else cos.stride(0),
        heads,
        width,
        inverse,
        tile,
        enable_fp_fusion=False,
    )
    return out.transpose(1, 2)


class _OutOfPlaceRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin):
        ctx.save_for_backward(cos, sin)
        return _apply(x, cos, sin, inverse=False)

    @staticmethod
    def backward(ctx, grad):
        cos, sin = ctx.saved_tensors
        return _apply(grad, cos, sin, inverse=True), None, None


def muse_glimmer_rope(q, k, cos, sin):
    cos, sin = cos.contiguous(), sin.contiguous()
    return _OutOfPlaceRoPE.apply(q, cos, sin), _OutOfPlaceRoPE.apply(k, cos, sin)
