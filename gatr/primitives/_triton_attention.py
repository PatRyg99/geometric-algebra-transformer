"""Pack geometric attention features directly in xFormers' token-major layout."""
import torch
import triton
import triton.language as tl


@triton.jit
def _pack(
    mv,
    dist,
    scalar,
    dst,
    T: tl.constexpr,
    H: tl.constexpr,
    C: tl.constexpr,
    S: tl.constexpr,
    D: tl.constexpr,
    mh: tl.constexpr,
    mt: tl.constexpr,
    mc: tl.constexpr,
    mb: tl.constexpr,
    dh: tl.constexpr,
    dt: tl.constexpr,
    dc: tl.constexpr,
    db: tl.constexpr,
    sh: tl.constexpr,
    st: tl.constexpr,
    sf: tl.constexpr,
    SCALE: tl.constexpr,
    VALUE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    f = idx % D
    h = idx // D % H
    t = idx // (D * H)
    mask = t < T
    if VALUE:
        m = tl.load(mv + h * mh + t * mt + (f // 16) * mc + (f % 16) * mb, mask & (f < 16 * C), 0.0)
        s = tl.load(
            scalar + h * sh + t * st + (f - 16 * C) * sf,
            mask & (f >= 16 * C) & (f < 16 * C + S),
            0.0,
        )
        y = tl.where(f < 16 * C, m, s)
    else:
        k = f % 7
        blade = tl.where(k == 0, 0, tl.where(k < 4, k + 1, k + 4))
        z = f - 7 * C
        m = tl.load(mv + h * mh + t * mt + (f // 7) * mc + blade * mb, mask & (f < 7 * C), 0.0)
        d = tl.load(
            dist + h * dh + t * dt + (z // 5) * dc + (z % 5) * db,
            mask & (z >= 0) & (z < 5 * C),
            0.0,
        )
        s = tl.load(
            scalar + h * sh + t * st + (f - 12 * C) * sf,
            mask & (f >= 12 * C) & (f < 12 * C + S),
            0.0,
        )
        y = tl.where(f < 7 * C, m, tl.where(f < 12 * C, d, s))
    if SCALE != 1.0:
        y = y * SCALE
    tl.store(dst + idx, y, mask)


class PackAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mv, dist, scalar, width, scale):
        _, h, t, c, _ = mv.shape
        s = scalar.shape[-1]
        ctx.c, ctx.s, ctx.scale, ctx.value = c, s, scale, dist is None
        out = torch.empty((1, t, h, width), device=mv.device, dtype=mv.dtype)
        _pack[(triton.cdiv(out.numel(), 256),)](
            mv,
            mv if dist is None else dist,
            scalar,
            out,
            t,
            h,
            c,
            s,
            width,
            *mv.stride()[1:],
            *((0, 0, 0, 0) if dist is None else dist.stride()[1:]),
            *scalar.stride()[1:],
            scale,
            dist is None,
            256,
            enable_fp_fusion=False
        )
        return out.transpose(1, 2)

    @staticmethod
    def backward(ctx, grad):
        if ctx.value or torch.is_grad_enabled():
            return _reference_backward(ctx, grad)
        _, h, t, _ = grad.shape
        c, s = ctx.c, ctx.s
        mv = grad.new_empty((1, h, t, c, 16))
        dist = grad.new_empty((1, h, t, c, 5))
        scalar = grad.new_empty((1, h, t, s))
        _unpack[(triton.cdiv(h * t * (21 * c + s), 256),)](
            grad,
            mv,
            dist,
            scalar,
            t,
            h,
            c,
            s,
            *grad.stride()[1:],
            ctx.scale,
            256,
            enable_fp_fusion=False
        )
        return mv, dist, scalar, None, None


def _reference_backward(ctx, grad):
    from gatr.primitives.attention import _INNER_PRODUCT_WO_TRI_IDX, _attention_indices

    c, s = ctx.c, ctx.s
    if ctx.scale != 1.0:
        grad = grad * ctx.scale
    if ctx.value:
        return (
            grad[..., : 16 * c].reshape(*grad.shape[:-1], c, 16),
            None,
            grad[..., 16 * c : 16 * c + s],
            None,
            None,
        )
    direct = grad[..., : 7 * c].reshape(*grad.shape[:-1], c, 7)
    mv = direct.new_zeros((*direct.shape[:-1], 16))
    selector = _attention_indices(grad.device, tuple(_INNER_PRODUCT_WO_TRI_IDX))
    indices = [None] * (mv.ndim - 1) + [selector]
    # Use the same zero-initialized accumulation as advanced-index backward.
    mv = torch.ops.aten.index_put.default(mv, indices, direct, True)
    return (
        mv,
        grad[..., 7 * c : 12 * c].reshape(*grad.shape[:-1], c, 5),
        grad[..., 12 * c : 12 * c + s],
        None,
        None,
    )


@triton.jit
def _unpack(
    grad,
    mv,
    dist,
    scalar,
    T: tl.constexpr,
    H: tl.constexpr,
    C: tl.constexpr,
    S: tl.constexpr,
    gh: tl.constexpr,
    gt: tl.constexpr,
    gf: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    rank = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    f = rank % (21 * C + S)
    t = rank // (21 * C + S) % T
    h = rank // ((21 * C + S) * T)
    blade = f % 16
    direct = (blade == 0) | ((blade >= 2) & (blade <= 4)) | ((blade >= 8) & (blade <= 10))
    dense_idx = tl.where(blade == 0, 0, tl.where(blade < 8, blade - 1, blade - 4)) + (f // 16) * 7
    gidx = tl.where(f < 16 * C, dense_idx, f - 9 * C)
    active = (h < H) & ((f >= 16 * C) | direct)
    values = tl.load(grad + h * gh + t * gt + gidx * gf, active, 0.0)
    if SCALE != 1.0:
        values = values * SCALE
    # The indexed scatter starts from zero in the original IndexBackward.
    mv_grad = values + 0.0
    token = h * T + t
    tl.store(mv + token * 16 * C + f, mv_grad, (h < H) & (f < 16 * C))
    tl.store(dist + token * 5 * C + (f - 16 * C), values, (h < H) & (f >= 16 * C) & (f < 21 * C))
    tl.store(scalar + token * S + (f - 21 * C), values, (h < H) & (f >= 21 * C))
