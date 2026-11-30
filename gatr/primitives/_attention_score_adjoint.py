"""Fuse the high/low dP product with score-adjoint packing.

This eliminates the FP32 dP matrix and its global-memory write/read. Cached
probabilities are immutable: separate=True writes a distinct score buffer.
"""
import torch
import triton
import triton.language as tl

from . import _compensated_attention_kernels as p


@triton.jit
def _multiply_pack(
    AH,
    AL,
    AS,
    BH,
    BL,
    BS,
    C,
    PW_SOURCE,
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
    DELTA,
    PS: tl.constexpr,
    SS: tl.constexpr,
    SCALE: tl.constexpr,
    PRODUCTS: tl.constexpr = 3,
    OUTPUT_HIGH: tl.constexpr = False,
    PROB_HIGH=None,
    SAVE_PROB_HIGH: tl.constexpr = False,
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
            cross += tl.dot(ah, bl)
        if PRODUCTS >= 2:
            cross += tl.dot(al, bh)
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
    offsets = h * M * N + i[:, None] * N + j[None, :]
    mask = (i[:, None] < M) & (j[None, :] < N)
    dp = (acc + cross * (1.0 / 4096.0)) * scale
    hi, lo = p._parts(tl.load(PW_SOURCE + offsets, mask, 0))
    if SAVE_PROB_HIGH:
        tl.store(PROB_HIGH + offsets, hi, mask)
    prob = (hi.to(tl.float32) + lo.to(tl.float32) * (1.0 / 4096.0)) * PS
    delta = tl.load(DELTA + h * M + i, i < M, 0.0)
    value = prob * (dp - delta[:, None]) * SCALE
    if OUTPUT_HIGH:
        tl.store(C + offsets, (value / SS).to(tl.float16), mask)
    else:
        tl.store(C + offsets, p._word(value / SS), mask)


def multiply_and_pack(
    gp,
    vp,
    words,
    delta,
    ps,
    ss,
    scale,
    tokens,
    separate=False,
    *,
    products=3,
    output_high=False,
    probability_high=False
):
    if output_high and not separate:
        raise ValueError("High score tapes must use a separate workspace")
    if probability_high and not output_high:
        raise ValueError("Probability compaction requires high score output")
    one = p.constant(gp.hi.device, gp.hi.shape[0], 1.0)
    ah, al, asc, wa = p.operands(p.Packed(gp.hi, gp.lo, one))
    bh, bl, bsc, wb = p.operands(vp.T)
    h, m, k = ah.shape
    n = bh.shape[-1]
    default = (64, 64, 64, 4, 1, 0, 1) if k <= 128 else (64, 128, 32, 4, 1, 0, 1)
    config = p.TABLE.get((tokens, k // 10, "DP"), default) if h == 4 else default
    bm, bn, bk, warps, stages, group, split = config
    if p._EXPERIMENTAL_HOPPER and torch.cuda.get_device_capability(ah.device) == (9, 0):
        warps = min(warps, 4)
    if split != 1:
        raise ValueError("Fused score packing requires a single dP reduction partition")
    result = (
        torch.empty_like(words, dtype=torch.float16 if output_high else words.dtype)
        if separate
        else words
    )
    prob_hi = torch.empty_like(result) if probability_high else None
    _multiply_pack[(triton.cdiv(m, bm) * triton.cdiv(n, bn), h)](
        ah,
        al,
        asc,
        bh,
        bl,
        bsc,
        result,
        words,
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
        1,
        delta,
        ps,
        ss,
        scale,
        products,
        output_high,
        prob_hi,
        probability_high,
        num_warps=warps,
        num_stages=stages,
    )
    p.PACK_COUNTS[
        "matrix_three_product_flops_DP" if products == 3 else "matrix_reduced_product_flops_DP"
    ] += (2 * products * h * m * n * k)
    p.PACK_COUNTS["avoided_dp_matrix_traffic_bytes"] += 8 * h * m * n
    if output_high:
        p.PACK_COUNTS["high_score_tape_calls"] += 1
        p.PACK_COUNTS["score_low_half_store_bytes_removed"] += 2 * h * m * n
        if probability_high:
            p.PACK_COUNTS["compacted_probability_calls"] += 1
            p.PACK_COUNTS["probability_high_copy_bytes"] += 2 * h * m * n
    return (result, prob_hi) if probability_high else result
