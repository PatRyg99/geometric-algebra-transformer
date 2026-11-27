"""Opt-in streaming FP32 attention, including an unmeasured Ampere TF32x3 path.

No quadratic probability tensor is stored. Softmax, reductions, outputs and
gradients are FP32. ``ieee`` retains FP32 products; ``tf32x3`` uses Triton's
compensated three-product Tensor Core implementation and needs SM80 or newer.
"""
import math

import torch
import triton
import triton.language as tl


@triton.jit
def _forward(
    Q,
    K,
    V,
    Y,
    L,
    NQ: tl.constexpr,
    NK: tl.constexpr,
    DQ: tl.constexpr,
    DV: tl.constexpr,
    qh: tl.constexpr,
    qn: tl.constexpr,
    qd: tl.constexpr,
    kh: tl.constexpr,
    kn: tl.constexpr,
    kd: tl.constexpr,
    vh: tl.constexpr,
    vn: tl.constexpr,
    vd: tl.constexpr,
    SCALE: tl.constexpr,
    PRECISION: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BQ: tl.constexpr,
    BV: tl.constexpr,
):
    h = tl.program_id(1)
    i = tl.program_id(0) * BM + tl.arange(0, BM)
    j = tl.arange(0, BN)
    d = tl.arange(0, BQ)
    f = tl.arange(0, BV)
    q = tl.load(
        Q + h * qh + i[:, None] * qn + d[None, :] * qd, (i[:, None] < NQ) & (d[None, :] < DQ), 0.0
    )
    maximum = tl.full((BM,), -float("inf"), tl.float32)
    denominator = tl.zeros((BM,), tl.float32)
    numerator = tl.zeros((BM, BV), tl.float32)
    for start in range(tl.cdiv(NK, BN)):
        col = start * BN + j
        k = tl.load(
            K + h * kh + col[None, :] * kn + d[:, None] * kd,
            (col[None, :] < NK) & (d[:, None] < DQ),
            0.0,
        )
        scores = tl.dot(q, k, input_precision=PRECISION) * SCALE
        scores = tl.where(col[None, :] < NK, scores, -float("inf"))
        new_max = tl.maximum(maximum, tl.max(scores, 1))
        correction = tl.exp2((maximum - new_max) * 1.4426950408889634)
        p = tl.exp2((scores - new_max[:, None]) * 1.4426950408889634)
        v = tl.load(
            V + h * vh + col[:, None] * vn + f[None, :] * vd,
            (col[:, None] < NK) & (f[None, :] < DV),
            0.0,
        )
        numerator = numerator * correction[:, None] + tl.dot(p, v, input_precision=PRECISION)
        denominator = denominator * correction + tl.sum(p, 1)
        maximum = new_max
    out = numerator / denominator[:, None]
    tl.store(
        Y + h * NQ * DV + i[:, None] * DV + f[None, :], out, (i[:, None] < NQ) & (f[None, :] < DV)
    )
    # Save max and inverse denominator separately: packing them into one LSE
    # loses significant bits when logits are large and close to one another.
    tl.store(L + h * NQ + i, maximum, i < NQ)
    tl.store(L + tl.num_programs(1) * NQ + h * NQ + i, 1.0 / denominator, i < NQ)


@triton.jit
def _delta(
    Y,
    G,
    D,
    NQ: tl.constexpr,
    DV: tl.constexpr,
    gh: tl.constexpr,
    gn: tl.constexpr,
    gd: tl.constexpr,
    BV: tl.constexpr,
):
    i = tl.program_id(0)
    h = tl.program_id(1)
    f = tl.arange(0, BV)
    y = tl.load(Y + h * NQ * DV + i * DV + f, f < DV, 0.0)
    g = tl.load(G + h * gh + i * gn + f * gd, f < DV, 0.0)
    tl.store(D + h * NQ + i, tl.sum(y * g, 0))


@triton.jit
def _dq(
    Q,
    K,
    V,
    G,
    L,
    D,
    OUT,
    NQ: tl.constexpr,
    NK: tl.constexpr,
    DQ: tl.constexpr,
    DV: tl.constexpr,
    qh: tl.constexpr,
    qn: tl.constexpr,
    qd: tl.constexpr,
    kh: tl.constexpr,
    kn: tl.constexpr,
    kd: tl.constexpr,
    vh: tl.constexpr,
    vn: tl.constexpr,
    vd: tl.constexpr,
    gh: tl.constexpr,
    gn: tl.constexpr,
    gd: tl.constexpr,
    SCALE: tl.constexpr,
    PRECISION: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BQ: tl.constexpr,
    BV: tl.constexpr,
):
    h = tl.program_id(1)
    i = tl.program_id(0) * BM + tl.arange(0, BM)
    j = tl.arange(0, BN)
    d = tl.arange(0, BQ)
    f = tl.arange(0, BV)
    q = tl.load(
        Q + h * qh + i[:, None] * qn + d[None, :] * qd, (i[:, None] < NQ) & (d[None, :] < DQ), 0.0
    )
    g = tl.load(
        G + h * gh + i[:, None] * gn + f[None, :] * gd, (i[:, None] < NQ) & (f[None, :] < DV), 0.0
    )
    l = tl.load(L + h * NQ + i, i < NQ, 0.0)
    delta = tl.load(D + h * NQ + i, i < NQ, 0.0)
    inverse = tl.load(L + tl.num_programs(1) * NQ + h * NQ + i, i < NQ, 0.0)
    total = tl.zeros((BM, BQ), tl.float32)
    for start in range(tl.cdiv(NK, BN)):
        col = start * BN + j
        k = tl.load(
            K + h * kh + col[None, :] * kn + d[:, None] * kd,
            (col[None, :] < NK) & (d[:, None] < DQ),
            0.0,
        )
        v = tl.load(
            V + h * vh + col[None, :] * vn + f[:, None] * vd,
            (col[None, :] < NK) & (f[:, None] < DV),
            0.0,
        )
        scores = tl.dot(q, k, input_precision=PRECISION) * SCALE
        p = tl.exp2((scores - l[:, None]) * 1.4426950408889634) * inverse[:, None]
        p = tl.where(col[None, :] < NK, p, 0.0)
        dp = tl.dot(g, v, input_precision=PRECISION)
        ds = p * (dp - delta[:, None])
        total += tl.dot(ds, tl.trans(k), input_precision=PRECISION)
    tl.store(
        OUT + h * NQ * DQ + i[:, None] * DQ + d[None, :],
        total * SCALE,
        (i[:, None] < NQ) & (d[None, :] < DQ),
    )


@triton.jit
def _dkv(
    Q,
    K,
    V,
    G,
    L,
    D,
    OK,
    OV,
    NQ: tl.constexpr,
    NK: tl.constexpr,
    DQ: tl.constexpr,
    DV: tl.constexpr,
    qh: tl.constexpr,
    qn: tl.constexpr,
    qd: tl.constexpr,
    kh: tl.constexpr,
    kn: tl.constexpr,
    kd: tl.constexpr,
    vh: tl.constexpr,
    vn: tl.constexpr,
    vd: tl.constexpr,
    gh: tl.constexpr,
    gn: tl.constexpr,
    gd: tl.constexpr,
    SCALE: tl.constexpr,
    PRECISION: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BQ: tl.constexpr,
    BV: tl.constexpr,
):
    h = tl.program_id(1)
    j = tl.program_id(0) * BN + tl.arange(0, BN)
    i = tl.arange(0, BM)
    d = tl.arange(0, BQ)
    f = tl.arange(0, BV)
    k = tl.load(
        K + h * kh + j[:, None] * kn + d[None, :] * kd, (j[:, None] < NK) & (d[None, :] < DQ), 0.0
    )
    v = tl.load(
        V + h * vh + j[:, None] * vn + f[None, :] * vd, (j[:, None] < NK) & (f[None, :] < DV), 0.0
    )
    key = tl.zeros((BN, BQ), tl.float32)
    value = tl.zeros((BN, BV), tl.float32)
    for start in range(tl.cdiv(NQ, BM)):
        row = start * BM + i
        q = tl.load(
            Q + h * qh + row[None, :] * qn + d[:, None] * qd,
            (row[None, :] < NQ) & (d[:, None] < DQ),
            0.0,
        )
        g = tl.load(
            G + h * gh + row[None, :] * gn + f[:, None] * gd,
            (row[None, :] < NQ) & (f[:, None] < DV),
            0.0,
        )
        l = tl.load(L + h * NQ + row, row < NQ, 0.0)
        delta = tl.load(D + h * NQ + row, row < NQ, 0.0)
        inverse = tl.load(L + tl.num_programs(1) * NQ + h * NQ + row, row < NQ, 0.0)
        scores = tl.dot(k, q, input_precision=PRECISION) * SCALE
        p = tl.exp2((scores - l[None, :]) * 1.4426950408889634) * inverse[None, :]
        p = tl.where(row[None, :] < NQ, p, 0.0)
        dp = tl.dot(v, g, input_precision=PRECISION)
        ds = p * (dp - delta[None, :])
        key += tl.dot(ds, tl.trans(q), input_precision=PRECISION)
        value += tl.dot(p, tl.trans(g), input_precision=PRECISION)
    tl.store(
        OK + h * NK * DQ + j[:, None] * DQ + d[None, :],
        key * SCALE,
        (j[:, None] < NK) & (d[None, :] < DQ),
    )
    tl.store(
        OV + h * NK * DV + j[:, None] * DV + f[None, :],
        value,
        (j[:, None] < NK) & (f[None, :] < DV),
    )


def tiles(dq, dv, precision="ieee", capability=(7, 5)):
    # SM80 has a larger per-block shared-memory allowance than SM86. The
    # compensated Tensor Core kernels need different tiles from SIMT FP32.
    if capability[0] < 8 or precision == "ieee":
        return (16, 16)
    padded = max(triton.next_power_of_2(dq), triton.next_power_of_2(dv))
    if padded <= 128:
        return (32, 64)
    if padded <= 256:
        return (32, 32)
    return (32, 32) if capability == (8, 0) else (16, 16)


def _reference(q, k, v, scale=None):
    return (
        torch.softmax(
            (q @ k.transpose(-1, -2)) * (q.shape[-1] ** -0.5 if scale is None else scale), -1
        )
        @ v
    )


class Streaming(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, precision, scale=None):
        h, nq, dq = q.shape
        nk = k.shape[-2]
        dv = v.shape[-1]
        out = torch.empty((h, nq, dv), device=q.device, dtype=q.dtype)
        lse = torch.empty((2, h, nq), device=q.device, dtype=torch.float32)
        bm, bn = tiles(dq, dv, precision, torch.cuda.get_device_capability(q.device))
        bq = max(32, triton.next_power_of_2(dq))
        bv = max(32, triton.next_power_of_2(dv))
        scale = dq**-0.5 if scale is None else scale
        _forward[(triton.cdiv(nq, bm), h)](
            q,
            k,
            v,
            out,
            lse,
            nq,
            nk,
            dq,
            dv,
            *q.stride(),
            *k.stride(),
            *v.stride(),
            scale,
            precision,
            bm,
            bn,
            bq,
            bv,
            num_warps=4,
            num_stages=1,
        )
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.precision = precision
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, g):
        q, k, v, out, lse = ctx.saved_tensors
        if torch.is_grad_enabled():
            # Retain differentiability for higher derivatives. This path may
            # materialize probabilities and is not the streaming fast path.
            with torch.enable_grad():
                views = [t.view_as(t) for t in (q, k, v)]
                result = _reference(*views, scale=ctx.scale)
                targets = [t for t, need in zip(views, ctx.needs_input_grad) if need]
                grads = iter(torch.autograd.grad(result, targets, g, create_graph=True))
            return *(next(grads) if need else None for need in ctx.needs_input_grad[:3]), *(
                [None] * (len(ctx.needs_input_grad) - 3)
            )
        h, nq, dq = q.shape
        nk = k.shape[-2]
        dv = v.shape[-1]
        bm, bn = tiles(dq, dv, ctx.precision, torch.cuda.get_device_capability(q.device))
        bq = max(32, triton.next_power_of_2(dq))
        bv = max(32, triton.next_power_of_2(dv))
        delta = torch.empty((h, nq), device=q.device, dtype=torch.float32)
        _delta[(nq, h)](out, g, delta, nq, dv, *g.stride(), bv, num_warps=4)
        common = (
            nq,
            nk,
            dq,
            dv,
            *q.stride(),
            *k.stride(),
            *v.stride(),
            *g.stride(),
            ctx.scale,
            ctx.precision,
            bm,
            bn,
            bq,
            bv,
        )
        # Output gradients must have the same explicit dense layout used by the
        # kernels, independently of the saved input's view/stride layout.
        gq = torch.empty((h, nq, dq), device=q.device, dtype=q.dtype)
        gk = torch.empty((h, nk, dq), device=q.device, dtype=k.dtype)
        gv = torch.empty((h, nk, dv), device=q.device, dtype=v.dtype)
        if ctx.needs_input_grad[0]:
            _dq[(triton.cdiv(nq, bm), h)](
                q, k, v, g, lse, delta, gq, *common, num_warps=4, num_stages=1
            )
        if ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
            _dkv[(triton.cdiv(nk, bn), h)](
                q, k, v, g, lse, delta, gk, gv, *common, num_warps=4, num_stages=1
            )
        return *(x if need else None for x, need in zip((gq, gk, gv), ctx.needs_input_grad)), *(
            [None] * (len(ctx.needs_input_grad) - 3)
        )


def supported(q, k, v, mask=None, precision="ieee"):
    """Check layout and hardware without launching or silently timing fallback."""
    from xformers.ops.fmha.attn_bias import BlockDiagonalMask

    if precision not in ("ieee", "tf32x3"):
        raise ValueError("GATR_TRITON_PRECISION must be ieee or tf32x3")
    if (
        not q.is_cuda
        or q.ndim != 4
        or k.ndim != 4
        or v.ndim != 4
        or q.device != k.device
        or q.device != v.device
        or q.dtype != k.dtype
        or q.dtype != v.dtype
        or q.dtype != torch.float32
        or torch.is_autocast_enabled("cuda")
        or torch._C._are_functorch_transforms_active()
        or q.shape[0] != 1
        or k.shape[0] != 1
        or v.shape[0] != 1
        or q.shape[1] != k.shape[1]
        or q.shape[1] != v.shape[1]
        or k.shape[-2] != v.shape[-2]
        or q.shape[-1] != k.shape[-1]
        or not q.numel()
        or not k.numel()
        or not v.numel()
        or not 0 < q.shape[-1] <= 512
        or not 0 < v.shape[-1] <= 512
        or (precision == "tf32x3" and torch.cuda.get_device_capability(q.device)[0] < 8)
    ):
        return False
    # Wide SIMT backward tiles exceed Turing's shared memory. Ampere SM86
    # also has a smaller per-block limit than SM80; keep wide calls native.
    capability = torch.cuda.get_device_capability(q.device)
    # This experimental backend targets Ampere. The Turing prototype failed
    # the strong-logit acceptance check and is deliberately not dispatched.
    if capability[0] < 8:
        return False
    padded = max(triton.next_power_of_2(q.shape[-1]), triton.next_power_of_2(v.shape[-1]))
    compact_wide = triton.next_power_of_2(q.shape[-1]) <= 256
    if capability != (8, 0) and precision == "ieee" and padded > 256 and not compact_wide:
        return False
    if mask is None:
        qs = [0, q.shape[-2]]
        ks = [0, k.shape[-2]]
    elif type(mask) is BlockDiagonalMask:
        qs = mask.q_seqinfo.seqstart_py
        ks = mask.k_seqinfo.seqstart_py
        if (
            len(qs) != len(ks)
            or qs[-1] != q.shape[-2]
            or ks[-1] != k.shape[-2]
            or any(b <= a for seq in (qs, ks) for a, b in zip(seq, seq[1:]))
        ):
            return False
    else:
        return False
    return True


def streaming_attention(q, k, v, mask=None, precision="ieee", scale=None):
    """Return None when the unchanged native dispatcher should handle the call."""
    if not supported(q, k, v, mask, precision):
        return None
    if mask is None:
        qs = [0, q.shape[-2]]
        ks = [0, k.shape[-2]]
    else:
        qs = mask.q_seqinfo.seqstart_py
        ks = mask.k_seqinfo.seqstart_py
    result = [
        Streaming.apply(q[0, :, a:b, :], k[0, :, c:d, :], v[0, :, c:d, :], precision, scale)
        for a, b, c, d in zip(qs, qs[1:], ks, ks[1:])
    ]
    return torch.cat(result, dim=-2).unsqueeze(0)
