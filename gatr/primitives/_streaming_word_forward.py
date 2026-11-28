"""Guarded SM75 streaming forward: FP32 public tensors and high/low dot products."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from gatr.primitives._compensated_attention_kernels import pack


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
        centered = tl.where(col[None, :] < NK, score - new_max[:, None], 0.0)
        old_shift = tl.where(denom > 0, shift, 0.0)
        second = correction * (
            second + 2.0 * old_shift * first + old_shift * old_shift * denom
        ) + tl.sum(weight * centered * centered, 1)
        first = correction * (first + old_shift * denom) + tl.sum(weight * centered, 1)
        denom = denom * correction + tl.sum(weight, 1)
        maximum = new_max
    mean = libdevice.div_rn(first, denom)
    variance = tl.maximum(0.0, libdevice.div_rn(second, denom) - mean * mean)
    threshold = RATIO * tl.maximum(1.0, tl.abs(maximum))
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


def packed_forward(q, k, v, scale, tiles=(32, 32, 4)):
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
        0.01,
        num_warps=warps,
        num_stages=1,
        enable_fp_fusion=False
    )
    return y, lse, flags


def forward(q, k, v, scale, terms=3, tiles=(32, 32, 4)):
    assert terms == 3
    return packed_forward(pack(q), pack(k), pack(v), scale, tiles)
