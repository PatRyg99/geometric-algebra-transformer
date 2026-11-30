"""Guarded centering for opt-in FP32 attention; native fallback on any guard failure.

Three high/low products remain in forward. Centering bounds cancellation and
permits the separately guarded one-product VJP at feature width 128.
The conditioning guard always sees the original, uncentered score offset.
"""
import math
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from triton.runtime.errors import OutOfResources
from . import _compensated_attention as comp
from . import _compensated_attention_kernels as p
from . import _guarded_attention_forward as guard
from ._attention_distribution_guard import distribution_ok, check, BackwardRangeError


@triton.jit
def _prob(
    S, W, OFFSET, FLAGS, N: tl.constexpr, SCALE: tl.constexpr, PS: tl.constexpr, B: tl.constexpr
):
    row = tl.program_id(0)
    j = tl.arange(0, B)
    x = tl.load(S + row * N + j, j < N, -float("inf")) * SCALE
    e = tl.exp(x - tl.max(x, 0))
    prob = e / tl.sum(e, 0)
    original = x + tl.load(OFFSET + row)
    good = distribution_ok(original, prob, j < N, 0.0101)
    tl.store(FLAGS + row, good)
    tl.store(W + row * N + j, p._word(prob / PS), j < N)


def probability(qp, kp, offset, nk, scale):
    score = p.multiply(qp, kp.T)
    words = score.view(torch.int32)
    ps = 2.0 ** -math.ceil(math.log2(nk))
    flags = torch.empty(score.numel() // nk, device=score.device, dtype=torch.bool)
    _prob[(score.numel() // nk,)](
        score, words, offset, flags, nk, scale, ps, triton.next_power_of_2(nk), num_warps=8
    )
    check(flags)
    return p.Words(words, p.constant(score.device, score.shape[0], ps))


def centered(x):
    h = x.shape[0]
    single = x[:1] if x.stride(0) == 0 else x
    mean = single.mean(-2, keepdim=True)
    value = single - mean
    if single.shape[0] != h:
        value = value.expand(h, -1, -1)
        mean = mean.expand(h, -1, -1)
    return value, mean


def tensors(q, k, v, starts, scale):
    qr = q.square().mean(-1).amax(-1)
    kr = k.square().mean(-1).amax(-1)
    vr = v.square().mean(-1).amax()
    bound = (qr * kr).sqrt() * q.shape[-1] * abs(scale)
    ok = (
        torch.isfinite(q).all()
        & torch.isfinite(k).all()
        & torch.isfinite(v).all()
        & (qr <= 32 * (1 - 1e-6)).all()
        & (kr <= 32 * (1 - 1e-6)).all()
        & (vr <= 0.25 * (1 - 1e-6))
        & (bound <= 40 * (1 - 1e-6)).all()
    )
    if q.shape[1] == 4 and q.shape[-1] == 128:
        distinct = (q - q[:, :1]).square().mean()
        magnitude = q.square().mean().clamp_min(1e-8)
        ok = ok & (distinct > 1.0e-8 * magnitude)
    parts = []
    for a, b, c, d in zip(starts[0], starts[0][1:], starts[1], starts[1][1:]):
        kc, km = centered(k[0, :, c:d])
        vc, vm = centered(v[0, :, c:d])
        offset = (q[0, :, a:b] * km).sum(-1) * scale
        variance = vc.square().mean(-2).amax()
        span = (v[0, :, c:d].amax(-2) - v[0, :, c:d].amin(-2)).amax()
        ok = (
            ok
            & (variance <= 1 - 1e-5)
            & (span <= 5 * (1 - 1e-6))
            & (offset.abs().amax() <= 1 * (1 - 1e-6))
        )
        parts.append((a, b, c, d, kc, vc, vm, offset.contiguous()))
    return ok, parts


compiled = torch.compile(
    tensors, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
)


def prepare(q, k, v, starts, scale):
    if q.shape[-1] not in (64, 128) or not math.isfinite(scale):
        return None
    from gatr.utils._attention_graph_context import FLAGS, checked

    if FLAGS.get() is not None:
        # A later Dynamo specialization can read the CUDA RNG state even
        # after warmup. Record the ordinary tensor operations consistently
        # during both warmup and capture; replay still uses one CUDA graph.
        flag, parts = tensors(q, k, v, starts, scale)
    else:
        try:
            flag, parts = compiled(q, k, v, starts, scale)
        except (
            torch._dynamo.exc.CacheLimitExceeded,
            torch._dynamo.exc.BackendCompilerFailed,
            torch._dynamo.exc.Unsupported,
        ):
            comp._COUNTS["centered_prepare_eager_fallback"] += 1
            flag, parts = tensors(q, k, v, starts, scale)

    return parts if checked(flag) else None


@triton.jit
def _pack(
    X,
    H,
    L,
    N: tl.constexpr,
    F: tl.constexpr,
    SH: tl.constexpr,
    SN: tl.constexpr,
    SF: tl.constexpr,
    B: tl.constexpr,
):
    h = tl.program_id(0)
    i = tl.program_id(1) * B + tl.arange(0, B)
    x = tl.load(X + h * SH + (i // F) * SN + (i % F) * SF, i < N * F, 0.0)
    hi = x.to(tl.float16)
    lo = ((x - hi.to(tl.float32)) * 4096.0).to(tl.float16)
    tl.store(H + h * N * F + i, hi, i < N * F)
    tl.store(L + h * N * F + i, lo, i < N * F)


def pack(x):
    h, n, f = x.shape
    single = x[:1] if x.stride(0) == 0 else x
    count = single.shape[0]
    hi = torch.empty((count, n, f), device=x.device, dtype=torch.float16)
    lo = torch.empty_like(hi)
    _pack[(count, triton.cdiv(n * f, 4096))](
        single, hi, lo, n, f, *single.stride(), 4096, num_warps=4, enable_fp_fusion=False
    )
    if count != h:
        hi = hi.expand(h, n, f)
        lo = lo.expand(h, n, f)
    return p.Packed(hi, lo, p.constant(x.device, h, 1.0))


@triton.jit
def dot2(ah, al, bh, bl):
    return tl.dot(ah, bh) + (tl.dot(ah, bl) + tl.dot(al, bh)) * (1.0 / 4096.0)


@triton.jit
def _forward(
    QH,
    QL,
    QS,
    KH,
    KL,
    KS,
    VH,
    VL,
    VS,
    Y,
    L,
    FLAGS,
    OFFSET,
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
    BM: tl.constexpr,
    BN: tl.constexpr,
    HI: tl.constexpr,
    LO: tl.constexpr,
    RATIO: tl.constexpr,
):
    h = tl.program_id(1)
    i = tl.program_id(0) * BM + tl.arange(0, BM)
    j = tl.arange(0, BN)
    d = tl.arange(0, HI)
    f = HI + tl.arange(0, LO)
    qa = h * qh + i[:, None] * qn + d[None, :] * qd
    qmask = (i[:, None] < NQ) & (d[None, :] < DQ)
    qhi = tl.load(QH + qa, qmask, 0.0)
    qlo = tl.load(QL + qa, qmask, 0.0)
    offset = tl.load(OFFSET + h * NQ + i, i < NQ, 0.0)
    qkscale = tl.load(QS + h) * tl.load(KS + h) * SCALE
    vscale = tl.load(VS + h)
    maximum = tl.full((BM,), -float("inf"), tl.float32)
    denom = tl.zeros((BM,), tl.float32)
    mv = tl.zeros((BM, HI), tl.float32)
    scalar = tl.zeros((BM, LO), tl.float32)
    first = tl.zeros((BM,), tl.float32)
    second = tl.zeros((BM,), tl.float32)
    for step in range(tl.cdiv(NK, BN)):
        col = step * BN + j
        ka = h * kh + col[None, :] * kn + d[:, None] * kd
        kmask = (col[None, :] < NK) & (d[:, None] < DQ)
        khi = tl.load(KH + ka, kmask, 0.0)
        klo = tl.load(KL + ka, kmask, 0.0)
        score = dot2(qhi, qlo, khi, klo) * qkscale
        score = tl.where(col[None, :] < NK, score, -float("inf"))
        new_max = tl.maximum(maximum, tl.max(score, 1))
        shift = maximum - new_max
        correction = tl.exp2(shift * 1.4426950408889634)
        weight = tl.exp2((score - new_max[:, None]) * 1.4426950408889634)
        wh = weight.to(tl.float16)
        wl = ((weight - wh.to(tl.float32)) * 4096.0).to(tl.float16)
        va = h * vh + col[:, None] * vn + d[None, :] * vd
        vmask = (col[:, None] < NK) & (d[None, :] < DV)
        vhi = tl.load(VH + va, vmask, 0.0)
        vlo = tl.load(VL + va, vmask, 0.0)
        mv = mv * correction[:, None] + dot2(wh, wl, vhi, vlo)
        va = h * vh + col[:, None] * vn + f[None, :] * vd
        tmask = (col[:, None] < NK) & (f[None, :] < DV)
        vhi = tl.load(VH + va, tmask, 0.0)
        vlo = tl.load(VL + va, tmask, 0.0)
        scalar = scalar * correction[:, None] + dot2(wh, wl, vhi, vlo)
        centered = tl.where(
            col[None, :] < NK, (score + offset[:, None]) - (new_max + offset)[:, None], 0.0
        )
        old_shift = tl.where(denom > 0, (maximum + offset) - (new_max + offset), 0.0)
        second = correction * (
            second + 2.0 * old_shift * first + old_shift * old_shift * denom
        ) + tl.sum(weight * centered * centered, 1)
        first = correction * (first + old_shift * denom) + tl.sum(weight * centered, 1)
        denom = denom * correction + tl.sum(weight, 1)
        maximum = new_max
    mean = libdevice.div_rn(first, denom)
    variance = tl.maximum(0.0, libdevice.div_rn(second, denom) - mean * mean)
    threshold = RATIO * tl.maximum(1.0, tl.abs(maximum + offset))
    valid = (variance > threshold * threshold) & (tl.abs(denom) < float("inf")) & (denom > 0.0)
    tl.store(
        Y + h * NQ * DV + i[:, None] * DV + d[None, :],
        libdevice.div_rn(mv, denom[:, None]) * vscale,
        (i[:, None] < NQ) & (d[None, :] < DV),
    )
    tl.store(
        Y + h * NQ * DV + i[:, None] * DV + f[None, :],
        libdevice.div_rn(scalar, denom[:, None]) * vscale,
        (i[:, None] < NQ) & (f[None, :] < DV),
    )
    tl.store(L + h * NQ + i, maximum, i < NQ)
    tl.store(L + tl.num_programs(1) * NQ + h * NQ + i, libdevice.div_rn(1.0, denom), i < NQ)
    tl.store(FLAGS + h * NQ + i, valid, i < NQ)


def packed_forward(q, k, v, scale, offset, tiles=(32, 32, 4)):
    h, nq, dq = q.hi.shape
    nk = k.hi.shape[-2]
    dv = v.hi.shape[-1]
    y = torch.empty((h, nq, dv), device=q.hi.device, dtype=torch.float32)
    lse = torch.empty((2, h, nq), device=q.hi.device, dtype=torch.float32)
    flags = torch.empty((h, nq), device=q.hi.device, dtype=torch.bool)
    bm, bn, warps = tiles
    _forward[(triton.cdiv(nq, bm), h)](
        q.hi,
        q.lo,
        q.scale,
        k.hi,
        k.lo,
        k.scale,
        v.hi,
        v.lo,
        v.scale,
        y,
        lse,
        flags,
        offset,
        nq,
        nk,
        dq,
        dv,
        *q.hi.stride(),
        *k.hi.stride(),
        *v.hi.stride(),
        scale,
        bm,
        bn,
        dq,
        dv - dq,
        0.0101,
        num_warps=warps,
        num_stages=1,
        enable_fp_fusion=False
    )
    p.PACK_COUNTS["streaming_three_product_flops"] += 6 * h * nq * nk * (dq + dv)
    p.PACK_COUNTS["streaming_tiled_three_product_flops"] += (
        6 * h * triton.cdiv(nq, bm) * bm * triton.cdiv(nk, bn) * bn * (dq + dv)
    )
    p.PACK_COUNTS["avoided_forward_matrix_traffic_bytes"] += 16 * h * nq * nk
    return y, lse, flags


def forward(ctx, q, k, v, mask, scale, starts):
    ctx.centered_family = False
    parts = prepare(q, k, v, starts, scale)
    if parts is None:
        return None
    cache, _ = (
        guard._cache_fits(q, starts)
        if comp._FORWARD_POLICY == "cached" and comp._CACHE_ENABLED
        else (False, 0)
    )
    from . import _streaming_attention_adjoint as adjoint

    use_lse = not cache and adjoint.eligible(q, k, v, starts)
    outputs = []
    words = []
    flags = []
    tiles = (64, 32, 4)
    try:
        for a, b, c, d, kc, vc, vm, offset in parts:
            qp, kp, vp = map(pack, (q[0, :, a:b], kc, vc))
            if cache:
                pw = probability(qp, kp, offset, d - c, scale)
                outputs.append(p.multiply(pw, vp) + vm)
                words.append(pw.words)
            else:
                value, row_norm, valid = packed_forward(qp, kp, vp, scale, offset, tiles)
                if use_lse:
                    words.extend((qp.hi, qp.lo, kp.hi, kp.lo, row_norm))
                outputs.append(value + vm)
                flags.append(valid.reshape(-1))
        from gatr.utils._attention_graph_context import checked

        if flags and not checked(torch.cat(flags)):
            raise BackwardRangeError("Streaming original-score conditioning")
    except (BackwardRangeError, torch.cuda.OutOfMemoryError, OutOfResources) as error:
        error.__traceback__ = None
        outputs.clear()
        words.clear()
        comp._COUNTS["centered_stream_native_guard_or_resources"] += 1
        return None
    out = torch.cat(outputs, -2).unsqueeze(0).transpose(1, 2).contiguous()
    ctx.save_for_backward(q, k, v, out, torch.empty(0, device=q.device), *words)
    ctx.mask, ctx.scale, ctx.starts, ctx.strategy = (
        mask,
        scale,
        starts,
        "cached" if cache else ("centered_streaming_lse" if use_lse else "centered_streaming"),
    )
    ctx.centered_family = True
    comp._COUNTS["centered_forward"] += 1
    comp._COUNTS["cached_forward" if cache else "centered_streaming_forward"] += 1
    if use_lse:
        adjoint.COUNTS["forward_calls"] += 1
        adjoint.COUNTS["saved_linear_bytes"] += sum(t.untyped_storage().nbytes() for t in words)
    return out.transpose(1, 2)


def backward_values(v, out, starts):
    """Remove the value translation before score differentiation."""
    values, outputs = [], []
    for a, b, c, d in zip(starts[0], starts[0][1:], starts[1], starts[1][1:]):
        value = v[:, :, c:d]
        mean = value.mean(-2, keepdim=True)
        values.append(value - mean)
        outputs.append(out[:, a:b] - mean.transpose(1, 2))
    return torch.cat(values, -2), torch.cat(outputs, 1)
