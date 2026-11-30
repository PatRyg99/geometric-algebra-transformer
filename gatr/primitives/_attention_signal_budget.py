"""Optional empirical FP32 range screens; these are not universal error certificates."""
import math

import torch
import triton
import triton.language as tl


@triton.jit
def _stats(
    X,
    S,
    N: tl.constexpr,
    F: tl.constexpr,
    SH: tl.constexpr,
    SN: tl.constexpr,
    SF: tl.constexpr,
    BF: tl.constexpr,
    BR: tl.constexpr,
    COHERENCE=None,
    CHECK_HEADS: tl.constexpr = False,
):
    h = tl.program_id(0)
    r = tl.program_id(1) * BR + tl.arange(0, BR)
    f = tl.arange(0, BF)
    x = tl.load(
        X + h * SH + r[:, None] * SN + f[None, :] * SF, (r[:, None] < N) & (f[None, :] < F), 0.0
    )
    norm = tl.sum(x * x, 1) / F
    if CHECK_HEADS:
        reference = tl.load(
            X + r[:, None] * SN + f[None, :] * SF, (r[:, None] < N) & (f[None, :] < F), 0.0
        )
        difference = x - reference
        tl.store(COHERENCE + h * N + r, tl.sum(difference * difference, 1) / F, r < N)
    finite = tl.min((tl.abs(x) < float("inf")).to(tl.int32), 1)
    tl.store(S + h * N + r, tl.where(finite, norm, float("inf")), r < N)


@triton.jit
def _bounds(
    S,
    FLAGS,
    H: tl.constexpr,
    NQ: tl.constexpr,
    NK: tl.constexpr,
    NV: tl.constexpr,
    D: tl.constexpr,
    SCALE: tl.constexpr,
    B: tl.constexpr,
    COHERENCE=None,
    CHECK_HEADS: tl.constexpr = False,
):
    h = tl.program_id(0)
    i = tl.arange(0, B)
    q = tl.max(tl.load(S + h * NQ + i, i < NQ, 0.0))
    k = tl.max(tl.load(S + H * NQ + h * NK + i, i < NK, 0.0))
    v = tl.max(tl.load(S + H * (NQ + NK) + h * NV + i, i < NV, 0.0))
    g = tl.max(tl.load(S + H * (NQ + NK + NV) + h * NQ + i, i < NQ, 0.0))
    # NaN is explicitly rejected even if a backend's max behavior changes.
    finite = (q < float("inf")) & (k < float("inf")) & (v < float("inf")) & (g < float("inf"))
    bound = tl.sqrt(q * k) * D * SCALE
    original = (q <= 16.0) & (k <= 16.0) & (v <= 16.0) & (g <= 1e-10) & (bound <= 32.0)
    extended = (
        (q <= 32.0 * (1.0 - 1e-6))
        & (k <= 32.0 * (1.0 - 1e-6))
        & (v <= 16.0 * (1.0 - 1e-6))
        & (g <= 1e-10 * (1.0 - 1e-6))
        & (bound <= 128.0 * (1.0 - 1e-6))
        & (tl.sqrt(v * g) * (1.0 + bound) <= 1e-5 * (1.0 - 1e-6))
    )
    distinct = True
    if CHECK_HEADS:
        total = tl.full((), 0.0, tl.float32)
        for head in tl.static_range(H):
            total += tl.sum(tl.load(COHERENCE + head * NQ + i, i < NQ, 0.0), 0)
        distinct = (total / (H * NQ)) > 1.0e-8 * tl.maximum(q, 1.0e-8)
    tl.store(FLAGS + h, finite & (original | extended) & distinct)


def backward_range_ok(q, k, v, g, scale=None):
    """Empirical range screen; complete distribution screening is separate."""
    factor = q.shape[-1] ** -0.5 if scale is None else abs(scale)
    if not math.isfinite(factor):
        return False
    tensors = q, k, v, g
    stats = torch.empty(
        sum(t.shape[1] * t.shape[-2] for t in tensors), device=q.device, dtype=torch.float32
    )
    flags = torch.empty(q.shape[1], device=q.device, dtype=torch.bool)
    check_heads = q.shape[1] == 4 and q.shape[-1] == 128
    coherence = (
        torch.empty((q.shape[1], q.shape[-2]), device=q.device, dtype=torch.float32)
        if check_heads
        else None
    )
    offset = 0
    for index, t in enumerate(tensors):
        h, n, f = t[0].shape
        _stats[(h, triton.cdiv(n, 16))](
            t[0],
            stats[offset:],
            n,
            f,
            *t[0].stride(),
            triton.next_power_of_2(f),
            16,
            COHERENCE=coherence,
            CHECK_HEADS=check_heads and index == 0,
            num_warps=4,
            enable_fp_fusion=False
        )
        offset += h * n
    _bounds[(q.shape[1],)](
        stats,
        flags,
        q.shape[1],
        q.shape[-2],
        k.shape[-2],
        v.shape[-2],
        q.shape[-1],
        factor,
        triton.next_power_of_2(max(q.shape[-2], k.shape[-2], v.shape[-2])),
        COHERENCE=coherence,
        CHECK_HEADS=check_heads,
        num_warps=4,
        enable_fp_fusion=False,
    )
    from gatr.utils._attention_graph_context import checked

    return checked(flags)


@triton.jit
def _forward_bounds(
    S,
    FLAGS,
    H: tl.constexpr,
    NQ: tl.constexpr,
    NK: tl.constexpr,
    NV: tl.constexpr,
    D: tl.constexpr,
    SCALE: tl.constexpr,
    B: tl.constexpr,
):
    h = tl.program_id(0)
    i = tl.arange(0, B)
    q = tl.max(tl.load(S + h * NQ + i, i < NQ, 0.0))
    k = tl.max(tl.load(S + H * NQ + h * NK + i, i < NK, 0.0))
    v = tl.max(tl.load(S + H * (NQ + NK) + h * NV + i, i < NV, 0.0))
    bound = tl.sqrt(q * k) * D * SCALE
    ok = (
        (q <= 32.0 * (1.0 - 1e-6))
        & (k <= 32.0 * (1.0 - 1e-6))
        & (v <= 0.25 * (1.0 - 1e-6))
        & (bound <= 128.0 * (1.0 - 1e-6))
        & (bound * tl.sqrt(v) <= 32.0 * (1.0 - 1e-6))
    )
    tl.store(FLAGS + h, ok)


@triton.jit
def _value_stats(
    X,
    S,
    P,
    N: tl.constexpr,
    F: tl.constexpr,
    SH: tl.constexpr,
    SN: tl.constexpr,
    SF: tl.constexpr,
    BF: tl.constexpr,
    BR: tl.constexpr,
    NP: tl.constexpr,
):
    h = tl.program_id(0)
    part = tl.program_id(1)
    r = part * BR + tl.arange(0, BR)
    f = tl.arange(0, BF)
    x = tl.load(
        X + h * SH + r[:, None] * SN + f[None, :] * SF, (r[:, None] < N) & (f[None, :] < F), 0.0
    )
    norm = tl.sum(x * x, 1) / F
    finite = tl.min((tl.abs(x) < float("inf")).to(tl.int32), 1)
    tl.store(S + h * N + r, tl.where(finite, norm, float("inf")), r < N)
    # Center on a real token before accumulating moments, avoiding cancellation
    # from large constant feature offsets in E[x²] - E[x]².
    center = tl.load(X + h * SH + f * SF, f < F, 0.0)
    delta = tl.where(r[:, None] < N, x - center[None, :], 0.0)
    offset = h * 4 * NP * BF + part * BF + f
    tl.store(P + offset, tl.sum(delta, 0))
    tl.store(P + offset + NP * BF, tl.sum(delta * delta, 0))
    tl.store(P + offset + 2 * NP * BF, tl.min(tl.where(r[:, None] < N, x, float("inf")), 0))
    tl.store(P + offset + 3 * NP * BF, tl.max(tl.where(r[:, None] < N, x, -float("inf")), 0))


@triton.jit
def _value_bounds(
    P,
    FLAGS,
    N: tl.constexpr,
    F: tl.constexpr,
    BF: tl.constexpr,
    NP: tl.constexpr,
    BP: tl.constexpr,
    BT: tl.constexpr,
):
    h = tl.program_id(0)
    tile = tl.program_id(1)
    f = tile * BT + tl.arange(0, BT)
    part = tl.arange(0, BP)
    offset = h * 4 * NP * BF + part[:, None] * BF + f[None, :]
    mean = tl.sum(tl.load(P + offset, (part[:, None] < NP) & (f[None, :] < F), 0.0), 0) / N
    square = (
        tl.sum(tl.load(P + offset + NP * BF, (part[:, None] < NP) & (f[None, :] < F), 0.0), 0) / N
    )
    minimum = tl.min(
        tl.load(P + offset + 2 * NP * BF, (part[:, None] < NP) & (f[None, :] < F), float("inf")), 0
    )
    maximum = tl.max(
        tl.load(P + offset + 3 * NP * BF, (part[:, None] < NP) & (f[None, :] < F), -float("inf")), 0
    )
    variance = tl.maximum(0.0, square - mean * mean)
    # An inward absolute margin covers the centered FP32 reduction error.
    ok = (variance <= 0.0625 - 1e-5) & ((maximum - minimum) <= 1.5 * (1.0 - 1e-6))
    tl.store(FLAGS + h * tl.cdiv(F, BT) + tile, tl.min(tl.where(f < F, ok, True).to(tl.int32), 0))


def forward_range_ok(q, k, v, scale):
    if not math.isfinite(scale):
        return False
    tensors = q, k, v
    stats = torch.empty(
        sum(t.shape[1] * t.shape[-2] for t in tensors), device=q.device, dtype=torch.float32
    )
    flags = torch.empty(q.shape[1], device=q.device, dtype=torch.bool)
    offset = 0
    for t in (q, k):
        h, n, f = t[0].shape
        _stats[(h, triton.cdiv(n, 16))](
            t[0],
            stats[offset:],
            n,
            f,
            *t[0].stride(),
            triton.next_power_of_2(f),
            16,
            num_warps=4,
            enable_fp_fusion=False
        )
        offset += h * n
    h, n, f = v[0].shape
    bf = triton.next_power_of_2(f)
    np = triton.cdiv(n, 64)
    partial = torch.empty((h, 4, np, bf), device=q.device, dtype=torch.float32)
    value_flags = torch.empty((h, triton.cdiv(f, 16)), device=q.device, dtype=torch.bool)
    _value_stats[(h, np)](
        v[0],
        stats[offset:],
        partial,
        n,
        f,
        *v[0].stride(),
        bf,
        64,
        np,
        num_warps=8,
        enable_fp_fusion=False
    )
    _value_bounds[(h, triton.cdiv(f, 16))](
        partial,
        value_flags,
        n,
        f,
        bf,
        np,
        triton.next_power_of_2(np),
        16,
        num_warps=4,
        enable_fp_fusion=False,
    )
    _forward_bounds[(q.shape[1],)](
        stats,
        flags,
        q.shape[1],
        q.shape[-2],
        k.shape[-2],
        v.shape[-2],
        q.shape[-1],
        abs(scale),
        triton.next_power_of_2(max(q.shape[-2], k.shape[-2], v.shape[-2])),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return bool(flags.all() & value_flags.all())


def _heads_distinct_tensor(q):
    difference = (q - q[:, :1]).square().mean()
    scale = q.square().mean().clamp_min(1e-8)
    return difference > 1.0e-8 * scale


_heads_distinct_compiled = torch.compile(
    _heads_distinct_tensor, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
)
