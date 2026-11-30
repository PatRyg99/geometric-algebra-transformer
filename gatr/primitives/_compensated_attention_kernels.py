"""High/low attention: validated SM75 and experimental SM80/86/90 opt-ins.

External values and accumulation are FP32; products use three FP16 high/low
terms in forward; validated adjoints may select fewer products. This is not
strict FP32 multiplication, ordinary AMP or BF16 training.
Do not import this module for a native-only backend: Triton is optional there.
"""
import math
import os
from collections import Counter
from functools import lru_cache

import torch
import triton
import triton.language as tl

from gatr.utils.fused_cuda import _supported as _supported_sm75
from gatr.utils.fused_cuda import enabled

from ._attention_distribution_guard import distribution_ok
from ._compensated_attention_tuning import TABLE

PACK_COUNTS = Counter()
_PERSISTENT_ACCUMULATOR = os.environ.get("GATR_COMPENSATED_PERSISTENT_ACCUMULATOR", "1") == "1"
_EXPERIMENTAL_AMPERE = (
    os.environ.get("GATR_COMPENSATED_EXPERIMENTAL_AMPERE", "0") == "1"
    or os.environ.get("GATR_PORTABLE_RUNTIME_EXPERIMENT", "0") == "1"
)
_EXPERIMENTAL_HOPPER = (
    os.environ.get("GATR_COMPENSATED_EXPERIMENTAL_HOPPER", "0") == "1"
    or os.environ.get("GATR_PORTABLE_RUNTIME_EXPERIMENT", "0") == "1"
)


def multiply(a, b, query_tokens=None, *, products=3):
    if products not in (1, 2, 3):
        raise ValueError("Expected one, two or three high/low products")
    ah, al, asc, wa = operands(a)
    bh, bl, bsc, wb = operands(b)
    high_words = wa and ah.dtype == torch.float16
    if high_words and products != 1:
        raise ValueError("High-only score tapes require a one-product VJP")
    h, m, k = ah.shape
    n = bh.shape[-1]
    if k <= 512:
        tiles, warps = ((64, 64, 64), 4) if k <= 128 else ((64, 128, 32), 4)
    elif ah.stride(-2) == 1:
        tiles, warps = ((128, 64, 32), 4) if n % 80 == 0 else ((64, 128, 32), 4)
    else:
        tiles, warps = ((64, 64, 64), 4) if n <= 64 else ((64, 128, 64), 8)
    config = (*tiles, warps, 1, 0, 1)
    if wa:
        value = n % 80 == 0
        width = n // (10 if value else 8)
        role = ("DV" if value else "DK") if ah.stride(-2) == 1 else ("PV" if value else "DQ")
        tokens = m if ah.stride(-2) == 1 else k
    else:
        value = k % 80 == 0
        width = k // (10 if value else 8)
        role = "DP" if value else "QK"
        tokens = m
    if query_tokens is not None and role in ("QK", "DP"):
        tokens = query_tokens
    # The complete AB-GATr matrix rejected altered width-8 accumulation.
    # Keep the new rounding order within the validated width-16 family.
    # Feature-axis dP sums retain the arithmetic used by score packing.
    accumulate = (
        _PERSISTENT_ACCUMULATOR
        and width == 16
        and _supported_sm75(ah.device)
        and (k >= 4096 or (not wa and not wb and k % 80 != 0))
    )
    if h == 4:
        config = TABLE.get((tokens, width, role), config)
    bm, bn, bk, warps, stages, group, split = config
    if _EXPERIMENTAL_HOPPER and torch.cuda.get_device_capability(ah.device) == (9, 0):
        # Eight-warp MMAv3 conversions in Triton 3.1 abort for several
        # rectangular QK/dP layouts. This also covers uncatalogued token sizes.
        warps = min(warps, 4)
    # Triton 3.1's SM80/86 multistage conversion rejects packed-word MMA
    # operands. Single-stage word loads avoid that compiler path; the SM90
    # experiment starts with the same conservative packed-word pipeline.
    if (wa or wb) and (
        (_EXPERIMENTAL_AMPERE and torch.cuda.get_device_capability(ah.device)[0] == 8)
        or (_EXPERIMENTAL_HOPPER and torch.cuda.get_device_capability(ah.device) == (9, 0))
    ):
        stages = 1
    out = torch.empty((h, split, m, n), device=ah.device, dtype=torch.float32)
    _tuned_mm[(triton.cdiv(m, bm) * triton.cdiv(n, bn), h * split)](
        ah,
        al,
        asc,
        bh,
        bl,
        bsc,
        out,
        m,
        n,
        k,
        *ah.stride(),
        *bh.stride(),
        wa,
        wb,
        bm,
        bn,
        bk,
        group,
        split,
        products,
        accumulate,
        high_words,
        num_warps=warps,
        num_stages=stages
    )
    PACK_COUNTS[
        ("matrix_three_product_flops_" if products == 3 else "matrix_reduced_product_flops_") + role
    ] += (2 * products * h * m * n * k)
    return out[:, 0] if split == 1 else out.sum(1)


def probability(qp, kp, n, scale, query_tokens=None, backward_guard=False):
    p = multiply(qp, kp.T, query_tokens)
    words = torch.empty_like(p, dtype=torch.int32)
    ps = 2.0 ** -math.ceil(math.log2(n))
    from ._attention_distribution_guard import _MIN_PROB_STD_RATIO, check

    guarded = backward_guard and _MIN_PROB_STD_RATIO > 0
    flags = torch.empty(p.numel() // n, device=p.device, dtype=torch.bool) if guarded else None
    _prob_pack[(p.numel() // n,)](
        p,
        p,
        words,
        n,
        scale,
        ps,
        triton.next_power_of_2(n),
        FLAGS=flags,
        BACKWARD=guarded,
        RATIO=_MIN_PROB_STD_RATIO,
        num_warps=8,
    )
    if guarded:
        check(flags)
    return p, Words(words, constant(p.device, p.shape[0], ps)), ps


def _packed_backward(qp, kp, vp, gp, g, out, scale, needs, products=3, score_products=3):
    p, pw, ps = probability(qp, kp, kp.hi.shape[-2], scale, backward_guard=True)
    dv = multiply(pw.T, gp, products=products) if needs[2] else None
    del pw
    dq = dk = None
    if needs[0] or needs[1]:
        one = constant(qp.hi.device, qp.hi.shape[0], 1.0)
        dp = multiply(Packed(gp.hi, gp.lo, one), vp.T, products=score_products)
        h, n, f = out.shape
        delta = torch.empty((h, n), device=qp.hi.device)
        _delta[(h, n)](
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
        ss = 128.0 * ps
        nk = kp.hi.shape[-2]
        ds_words = p.view(torch.int32)
        _ds_pack[(p.numel() // nk,)](
            p, dp, delta, ds_words, nk, scale, ss, triton.next_power_of_2(nk), num_warps=8
        )
        del dp
        ds = Words(ds_words, constant(qp.hi.device, h, ss))
        if needs[0]:
            dq = multiply(ds, Packed(kp.hi, kp.lo, kp.scale * gp.scale), products=products)
        if needs[1]:
            dk = multiply(ds.T, Packed(qp.hi, qp.lo, qp.scale * gp.scale), products=products)
    return dq, dk, dv


def backward(q, k, v, g, out, scale, needs, block=0, *, products=3, score_products=3):
    qp, kp, vp, gp = map(pack, (q, k, v, g))
    if not block or block >= q.shape[-2]:
        return _packed_backward(qp, kp, vp, gp, g, out, scale, needs, products, score_products)

    def sliced(p, a, b):
        return Packed(p.hi[:, a:b], p.lo[:, a:b], p.scale)

    dqs = []
    dk = dv = None
    for a in range(0, q.shape[-2], block):
        b = min(a + block, q.shape[-2])
        qpart, kpart, vpart = _packed_backward(
            sliced(qp, a, b),
            kp,
            vp,
            sliced(gp, a, b),
            g[:, a:b],
            out[:, a:b],
            scale,
            needs,
            products,
            score_products,
        )
        if needs[0]:
            dqs.append(qpart)
        if needs[1]:
            if dk is None:
                dk = kpart
            else:
                dk.add_(kpart)
        if needs[2]:
            if dv is None:
                dv = vpart
            else:
                dv.add_(vpart)
    return torch.cat(dqs, -2) if needs[0] else None, dk, dv


@triton.jit
def _amax(X, TMP, N: tl.constexpr, NP: tl.constexpr, BLOCK: tl.constexpr):
    h, p = tl.program_id(0), tl.program_id(1)
    i = p * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + h * N + i, i < N, 0.0)
    tl.store(TMP + h * NP + p, tl.max(tl.abs(x), 0))


@triton.jit
def _scale(TMP, S, NP: tl.constexpr, PB: tl.constexpr):
    h = tl.program_id(0)
    j = tl.arange(0, PB)
    maximum = tl.max(tl.load(TMP + h * NP + j, j < NP, 0.0), 0)
    exponent = tl.floor(tl.log2(tl.maximum(maximum, 1.1754943508222875e-38))) + 1.0
    tl.store(S + h, tl.exp2(tl.minimum(tl.maximum(exponent, -120.0), 120.0)))


@triton.jit
def _pack(X, HI, LO, S, N: tl.constexpr, BLOCK: tl.constexpr):
    h, p = tl.program_id(0), tl.program_id(1)
    scale = tl.load(S + h)
    i = p * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + h * N + i, i < N, 0.0) / scale
    hi = x.to(tl.float16)
    lo = ((x - hi.to(tl.float32)) * 4096.0).to(tl.float16)
    tl.store(HI + h * N + i, hi, i < N)
    tl.store(LO + h * N + i, lo, i < N)


class Packed:
    def __init__(self, hi, lo, scale):
        self.hi, self.lo, self.scale = hi, lo, scale

    @property
    def T(self):
        return Packed(self.hi.transpose(-1, -2), self.lo.transpose(-1, -2), self.scale)


def pack(a):
    original_heads = a.shape[0]
    shared = original_heads > 1 and a.stride(0) == 0 and enabled("pack_shared_heads", a.device)
    if shared:
        old_copy = a.numel() * a.element_size()
        a = a[:1]
        PACK_COUNTS["shared_head_packs"] += 1
        PACK_COUNTS["input_copy_bytes_saved"] += old_copy - (
            0 if a.is_contiguous() else a.numel() * a.element_size()
        )
        PACK_COUNTS["packed_bytes_saved"] += (original_heads - 1) * a.shape[1] * a.shape[2] * 4
    a = a.contiguous()
    h, m, n = a.shape
    length = m * n
    np = triton.cdiv(length, 16384)
    tmp = torch.empty((h, np), device=a.device, dtype=torch.float32)
    hi = torch.empty_like(a, dtype=torch.float16)
    lo = torch.empty_like(hi)
    scale = torch.empty(h, device=a.device, dtype=torch.float32)
    _amax[(h, np)](a, tmp, length, np, 16384)
    _scale[(h,)](tmp, scale, np, triton.next_power_of_2(np))
    _pack[(h, triton.cdiv(length, 8192))](a, hi, lo, scale, length, 8192)
    if shared:
        return Packed(
            hi.expand(original_heads, m, n),
            lo.expand(original_heads, m, n),
            scale.expand(original_heads).contiguous(),
        )
    return Packed(hi, lo, scale)


@triton.jit
def _parts(word):
    word = word.to(tl.uint32, bitcast=True)
    hi = (word & 65535).to(tl.uint16).to(tl.float16, bitcast=True)
    lo = (word >> 16).to(tl.uint16).to(tl.float16, bitcast=True)
    return hi, lo


@triton.jit
def _word(x):
    hi = x.to(tl.float16)
    lo = ((x - hi.to(tl.float32)) * 4096.0).to(tl.float16)
    return hi.to(tl.uint16, bitcast=True).to(tl.uint32) | (
        lo.to(tl.uint16, bitcast=True).to(tl.uint32) << 16
    )


@triton.jit
def _prob_pack(
    S,
    P,
    W,
    N: tl.constexpr,
    SCALE: tl.constexpr,
    PS: tl.constexpr,
    BLOCK: tl.constexpr,
    FLAGS=None,
    BACKWARD: tl.constexpr = False,
    RATIO: tl.constexpr = 0.01,
):
    row = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    score = tl.load(S + row * N + j, j < N, -float("inf"))
    ok = True
    x = score * SCALE
    e = tl.exp(x - tl.max(x, 0))
    p = e / tl.sum(e, 0)
    if BACKWARD:
        ok = ok & distribution_ok(score * SCALE, p, j < N, RATIO)
    if BACKWARD:
        tl.store(FLAGS + row, ok)
    tl.store(P + row * N + j, p, j < N)
    tl.store(W + row * N + j, _word(p / PS), j < N)


@triton.jit
def _delta(
    O,
    G,
    GS,
    D,
    N: tl.constexpr,
    F: tl.constexpr,
    oh: tl.constexpr,
    on: tl.constexpr,
    of: tl.constexpr,
    gh: tl.constexpr,
    gn: tl.constexpr,
    gf: tl.constexpr,
    BLOCK: tl.constexpr,
):
    h = tl.program_id(0)
    i = tl.program_id(1)
    j = tl.arange(0, BLOCK)
    o = tl.load(O + h * oh + i * on + j * of, j < F, 0.0)
    g = tl.load(G + h * gh + i * gn + j * gf, j < F, 0.0) / tl.load(GS + h)
    tl.store(D + h * N + i, tl.sum(o * g, 0))


@triton.jit
def _ds_pack(
    P, DP, D, W, N: tl.constexpr, SCALE: tl.constexpr, SS: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    p = tl.load(P + row * N + j, j < N, 0.0)
    dp = tl.load(DP + row * N + j, j < N, 0.0)
    ds = p * (dp - tl.load(D + row)) * SCALE
    tl.store(W + row * N + j, _word(ds / SS), j < N)


@lru_cache(None)
def constant(device, heads, value):
    return torch.full((heads,), value, device=device, dtype=torch.float32)


class Words:
    """Packed hi/lo words, or an internal FP16 high tape for one-product VJPs."""

    def __init__(self, words, scale):
        self.words, self.scale = words, scale

    @property
    def T(self):
        return Words(self.words.transpose(-1, -2), self.scale)


def operands(x):
    if isinstance(x, Words):
        return x.words, x.words, x.scale, True
    return x.hi, x.lo, x.scale, False


@triton.jit
def _tuned_mm(
    AH,
    AL,
    AS,
    BH,
    BL,
    BS,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    ab: tl.constexpr,
    am: tl.constexpr,
    ak: tl.constexpr,
    bb: tl.constexpr,
    bk: tl.constexpr,
    bn: tl.constexpr,
    WA: tl.constexpr,
    WB: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GM: tl.constexpr,
    SPLIT: tl.constexpr,
    PRODUCTS: tl.constexpr = 3,
    ACCUMULATE: tl.constexpr = False,
    HIGH_WORDS: tl.constexpr = False,
):
    pid = tl.program_id(0)
    nm = tl.cdiv(M, BM)
    nn = tl.cdiv(N, BN)
    if GM == 0:
        mi = pid % nm
        ni = pid // nm
    else:
        group = pid // (GM * nn)
        first = group * GM
        active = tl.minimum(nm - first, GM)
        local = pid % (GM * nn)
        mi = first + local % active
        ni = local // active
    i = mi * BM + tl.arange(0, BM)
    j = ni * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    h = tl.program_id(1) // SPLIT
    part = tl.program_id(1) % SPLIT
    acc = tl.full((BM, BN), 0.0, tl.float32)
    cross = tl.full((BM, BN), 0.0, tl.float32)
    for block in range(tl.cdiv(K, BK * SPLIT)):
        ki = (part * tl.cdiv(K, BK * SPLIT) + block) * BK + kk
        ap = h * ab + i[:, None] * am + ki[None, :] * ak
        bp = h * bb + ki[:, None] * bk + j[None, :] * bn
        ma = (i[:, None] < M) & (ki[None, :] < K)
        mb = (ki[:, None] < K) & (j[None, :] < N)
        if WA:
            if HIGH_WORDS:
                ah = tl.load(AH + ap, ma, 0.0)
                al = tl.full((BM, BK), 0.0, tl.float16)
            else:
                ah, al = _parts(tl.load(AH + ap, ma, 0))
        else:
            ah = tl.load(AH + ap, ma, 0.0)
            al = tl.load(AL + ap, ma, 0.0)
        if WB:
            bh, bl = _parts(tl.load(BH + bp, mb, 0))
        else:
            bh = tl.load(BH + bp, mb, 0.0)
            bl = tl.load(BL + bp, mb, 0.0)
        if PRODUCTS == 3:
            if ACCUMULATE:
                cross = tl.dot(ah, bl, cross)
            else:
                cross += tl.dot(ah, bl)
        if PRODUCTS >= 2:
            if ACCUMULATE:
                cross = tl.dot(al, bh, cross)
            else:
                cross += tl.dot(al, bh)
        if ACCUMULATE:
            acc = tl.dot(ah, bh, acc)
        else:
            product = tl.dot(ah, bh)
            acc = tl.inline_asm_elementwise(
                "add.rn.f32 $0, $1, $2;",
                constraints="=f,f,f",
                args=[acc, product],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            )
    scale = tl.load(AS + h) * tl.load(BS + h)
    tl.store(
        C + (h * SPLIT + part) * M * N + i[:, None] * N + j[None, :],
        (acc + cross * (1.0 / 4096.0)) * scale,
        (i[:, None] < M) & (j[None, :] < N),
    )
