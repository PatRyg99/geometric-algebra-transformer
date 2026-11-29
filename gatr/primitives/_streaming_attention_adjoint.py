"""Linear-tape score adjoint for bounded large-token FP32 SM75 training.

The original three-product streaming forward supplies immutable packed Q/K and
its row maximum/reciprocal denominator. Backward reconstructs all three score
products, fuses probability normalization with dP/score packing, and uses the
existing high-tape dQ/dK/dV products. Higher/partial/unsafe modes retain fallback.
"""
import math, os
from collections import Counter
import torch, triton
import triton.language as tl
from triton.runtime.errors import OutOfResources
from . import _compensated_attention as comp
from . import _compensated_attention_kernels as p
from . import _guarded_attention_forward as guard
from ._attention_distribution_guard import BackwardRangeError

COUNTS = Counter()
_ENABLED = os.environ.get("GATR_COMPENSATED_STREAMING_LSE_ADJOINT", "1") == "1"
TILES = (32, 64, 32, 4)


@triton.jit
def _adjoint(
    QH,
    QL,
    KH,
    KL,
    GH,
    VH,
    VS,
    LSE,
    DELTA,
    DS,
    PH,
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
    gh: tl.constexpr,
    gn: tl.constexpr,
    gd: tl.constexpr,
    vh: tl.constexpr,
    vn: tl.constexpr,
    vd: tl.constexpr,
    SCALE: tl.constexpr,
    PS: tl.constexpr,
    SS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    h = tl.program_id(1)
    pid = tl.program_id(0)
    i = (pid % tl.cdiv(NQ, BM)) * BM + tl.arange(0, BM)
    j = (pid // tl.cdiv(NQ, BM)) * BN + tl.arange(0, BN)
    fd = tl.arange(0, BK)
    high = tl.zeros((BM, BN), tl.float32)
    cross = tl.zeros((BM, BN), tl.float32)
    for step in range(tl.cdiv(DQ, BK)):
        d = step * BK + fd
        qa = h * qh + i[:, None] * qn + d[None, :] * qd
        ka = h * kh + d[:, None] * kd + j[None, :] * kn
        qm = (i[:, None] < NQ) & (d[None, :] < DQ)
        km = (j[None, :] < NK) & (d[:, None] < DQ)
        qhi = tl.load(QH + qa, qm, 0.0)
        qlo = tl.load(QL + qa, qm, 0.0)
        khi = tl.load(KH + ka, km, 0.0)
        klo = tl.load(KL + ka, km, 0.0)
        high = tl.dot(qhi, khi, high)
        cross = tl.dot(qhi, klo, cross)
        cross = tl.dot(qlo, khi, cross)
    logit = (high + cross * (1.0 / 4096.0)) * SCALE
    maximum = tl.load(LSE + h * NQ + i, i < NQ, 0.0)
    reciprocal = tl.load(LSE + 4 * NQ + h * NQ + i, i < NQ, 0.0)
    prob = tl.exp2((logit - maximum[:, None]) * 1.4426950408889634) * reciprocal[:, None]
    prob = tl.where(j[None, :] < NK, prob, 0.0)
    acc = tl.zeros((BM, BN), tl.float32)
    df = tl.arange(0, BK)
    for block in range(tl.cdiv(DV, BK)):
        f = block * BK + df
        g = tl.load(
            GH + h * gh + i[:, None] * gn + f[None, :] * gd,
            (i[:, None] < NQ) & (f[None, :] < DV),
            0.0,
        )
        v = tl.load(
            VH + h * vh + f[:, None] * vd + j[None, :] * vn,
            (j[None, :] < NK) & (f[:, None] < DV),
            0.0,
        )
        product = tl.dot(g, v)
        acc = tl.inline_asm_elementwise(
            "add.rn.f32 $0, $1, $2;",
            constraints="=f,f,f",
            args=[acc, product],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
    dp = acc * tl.load(VS + h)
    delta = tl.load(DELTA + h * NQ + i, i < NQ, 0.0)
    offsets = h * NQ * NK + i[:, None] * NK + j[None, :]
    mask = (i[:, None] < NQ) & (j[None, :] < NK)
    tl.store(DS + offsets, (prob * (dp - delta[:, None]) * SCALE / SS).to(tl.float16), mask)
    tl.store(PH + offsets, (prob / PS).to(tl.float16), mask)


def eligible(q, k, v, starts):
    return (
        _ENABLED
        and q.is_cuda
        and k.is_cuda
        and v.is_cuda
        and q.dtype == k.dtype == v.dtype == torch.float32
        and q.device == k.device == v.device
        and torch.get_float32_matmul_precision() == "highest"
        and not torch.backends.cuda.matmul.allow_tf32
        and q.ndim == k.ndim == v.ndim == 4
        and q.shape[1] == 4
        and q.shape[-1] == 128
        and v.shape[-1] == 160
        and all(t.requires_grad for t in (q, k, v))
        and comp._reduced_vjp(q)
        and comp._CENTERED_SCORE_VJP
        and guard._SCORE_TAPE == "compact"
        and p._supported_sm75(q.device)
        and not torch.compiler.is_compiling()
        and not torch._C._are_functorch_transforms_active()
        and not torch.is_autocast_enabled("cuda")
        and not torch.are_deterministic_algorithms_enabled()
        and all(
            8192 <= min(b - a, d - c) and max(b - a, d - c) <= 16384
            for a, b, c, d in zip(starts[0], starts[0][1:], starts[1], starts[1][1:])
        )
    )


def packed(qp, kp, vp, gp, g, out, scale, needs, tape):
    qh, ql, kh, kl, lse = tape
    h, n, f = out.shape
    nk = kp.hi.shape[-2]
    delta = torch.empty((h, n), device=out.device, dtype=torch.float32)
    p._delta[(h, n)](
        out,
        g,
        gp.scale,
        delta,
        n,
        f,
        *out.stride(),
        *g.stride(),
        triton.next_power_of_2(f),
        num_warps=4
    )
    ps = 2.0 ** -math.ceil(math.log2(nk))
    ss = 128.0 * ps
    ds = torch.empty((h, n, nk), device=out.device, dtype=torch.float16)
    ph = torch.empty_like(ds)
    bm, bn, bk, warps = TILES
    try:
        _adjoint[(triton.cdiv(n, bm) * triton.cdiv(nk, bn), h)](
            qh,
            ql,
            kh,
            kl,
            gp.hi,
            vp.hi,
            vp.scale,
            lse,
            delta,
            ds,
            ph,
            n,
            nk,
            128,
            f,
            *qh.stride(),
            *kh.stride(),
            *gp.hi.stride(),
            *vp.hi.stride(),
            scale,
            ps,
            ss,
            bm,
            bn,
            bk,
            num_warps=warps,
            num_stages=1,
            enable_fp_fusion=False
        )
    except OutOfResources as error:
        raise BackwardRangeError("Fused streaming adjoint resource limit") from error
    pw = p.Words(ph, p.constant(out.device, h, ps))
    sw = p.Words(ds, p.constant(out.device, h, ss))
    dv = p.multiply(pw.T, gp, products=1)
    dq = p.multiply(sw, p.Packed(kp.hi, kp.lo, kp.scale * gp.scale), products=1)
    dk = p.multiply(sw.T, p.Packed(qp.hi, qp.lo, qp.scale * gp.scale), products=1)
    p.PACK_COUNTS["matrix_three_product_flops_QK"] += 6 * h * n * nk * 128
    p.PACK_COUNTS["matrix_reduced_product_flops_DP"] += 2 * h * n * nk * f
    COUNTS["backward_regions"] += 1
    COUNTS["reused_forward_distribution_guards"] += 1
    COUNTS["avoided_probability_matrix_bytes"] += 4 * h * n * nk
    COUNTS["avoided_probability_matrix_traffic_bytes"] += 8 * h * n * nk
    return dq, dk, dv


def vjp(q, k, v, g, out, starts, scale, needs, block, *, products, score_products, tape):
    if not (all(needs) and products == score_products == 1 and block == 0):
        COUNTS["derivative_mode_fallback"] += 1
        return comp._vjp(
            q,
            k,
            v,
            g,
            out,
            starts,
            scale,
            needs,
            block,
            products=products,
            score_products=score_products,
        )
    parts = [[], [], []]
    for wi, (a, b, c, d) in enumerate(zip(starts[0], starts[0][1:], starts[1], starts[1][1:])):
        qp, kp, vp, gp = map(p.pack, (q[0, :, a:b], k[0, :, c:d], v[0, :, c:d], g[0, :, a:b]))
        values = packed(
            qp,
            kp,
            vp,
            gp,
            g[0, :, a:b],
            out[0, a:b].transpose(0, 1),
            scale,
            needs,
            tape[5 * wi : 5 * wi + 5],
        )
        for dst, value in zip(parts, values):
            dst.append(value)
    values = [
        (items[0] if len(items) == 1 else torch.cat(items, -2)).unsqueeze(0) for items in parts
    ]
    values = comp._conserve_keys(values, starts)
    return comp._conserve_values(values, g, starts)
