"""Optional FP16x3 attention without a duplicate FP32 probability matrix.

The packed probability keeps high and residual halves. Backward reconstructs
its FP32 value before forming the score adjoint. The validated caller selects
the high/low product count explicitly for each adjoint.
"""
import math
import os
from collections import Counter

import torch
import triton
import triton.language as tl

from . import _compensated_attention_kernels as p
from ._attention_distribution_guard import distribution_ok

COUNTS = Counter()
_FUSE_SCORE_ADJOINT = os.environ.get("GATR_COMPENSATED_FUSE_SCORE_ADJOINT", "0") == "1"


@triton.jit
def _prob(
    S,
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
    prob = e / tl.sum(e, 0)
    if BACKWARD:
        ok = ok & distribution_ok(score * SCALE, prob, j < N, RATIO)
    if BACKWARD:
        tl.store(FLAGS + row, ok)
    tl.store(W + row * N + j, p._word(prob / PS), j < N)


@triton.jit
def _ds(
    W,
    DP,
    D,
    N: tl.constexpr,
    SCALE: tl.constexpr,
    PS: tl.constexpr,
    SS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    hi, lo = p._parts(tl.load(W + row * N + j, j < N, 0))
    prob = (hi.to(tl.float32) + lo.to(tl.float32) * (1.0 / 4096.0)) * PS
    dp = tl.load(DP + row * N + j, j < N, 0.0)
    value = prob * (dp - tl.load(D + row)) * SCALE
    tl.store(W + row * N + j, p._word(value / SS), j < N)


def probability(qp, kp, nk, scale, query_tokens=None, backward_guard=False):
    score = p.multiply(qp, kp.T, query_tokens)
    words = score.view(torch.int32)
    ps = 2.0 ** -math.ceil(math.log2(nk))
    from ._attention_distribution_guard import _MIN_PROB_STD_RATIO, check

    guarded = backward_guard and _MIN_PROB_STD_RATIO > 0
    flags = (
        torch.empty(score.numel() // nk, device=score.device, dtype=torch.bool)
        if guarded
        else None
    )
    _prob[(score.numel() // nk,)](
        score,
        words,
        nk,
        scale,
        ps,
        triton.next_power_of_2(nk),
        FLAGS=flags,
        BACKWARD=guarded,
        RATIO=_MIN_PROB_STD_RATIO,
        num_warps=8,
    )
    if guarded:
        check(flags)
    COUNTS["avoided_probability_write_bytes"] += score.numel() * score.element_size()
    return p.Words(words, p.constant(score.device, score.shape[0], ps)), ps


def _packed(qp, kp, vp, gp, g, out, scale, needs, products=3, score_products=3):
    pw, ps = probability(qp, kp, kp.hi.shape[-2], scale, backward_guard=True)
    dv = p.multiply(pw.T, gp, products=products) if needs[2] else None
    dq = dk = None
    if needs[0] or needs[1]:
        h, n, f = out.shape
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
        ss = 128.0 * ps
        nk = kp.hi.shape[-2]
        if _FUSE_SCORE_ADJOINT:
            from ._attention_score_adjoint import multiply_and_pack

            multiply_and_pack(gp, vp, pw.words, delta, ps, ss, scale, n, products=score_products)
            COUNTS["fused_score_adjoint"] += 1
        else:
            one = p.constant(qp.hi.device, qp.hi.shape[0], 1.0)
            dp = p.multiply(p.Packed(gp.hi, gp.lo, one), vp.T, products=score_products)
            _ds[(pw.words.numel() // nk,)](
                pw.words, dp, delta, nk, scale, ps, ss, triton.next_power_of_2(nk), num_warps=8
            )
            del dp
        ds = p.Words(pw.words, p.constant(out.device, h, ss))
        if needs[0]:
            dq = p.multiply(ds, p.Packed(kp.hi, kp.lo, kp.scale * gp.scale), products=products)
        if needs[1]:
            dk = p.multiply(ds.T, p.Packed(qp.hi, qp.lo, qp.scale * gp.scale), products=products)
    return dq, dk, dv


def backward(q, k, v, g, out, scale, needs, block=0, *, products=3, score_products=3):
    qp, kp, vp, gp = map(p.pack, (q, k, v, g))
    if not block or block >= q.shape[-2]:
        return _packed(qp, kp, vp, gp, g, out, scale, needs, products, score_products)

    def sliced(x, a, b):
        return p.Packed(x.hi[:, a:b], x.lo[:, a:b], x.scale)

    dqs = []
    dk = dv = None
    for a in range(0, q.shape[-2], block):
        b = min(a + block, q.shape[-2])
        qpart, kpart, vpart = _packed(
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


def vjp(q, k, v, g, out, starts, scale, needs, block):
    qs, ks = starts
    parts = [[], [], []]
    for a, b, c, d in zip(qs, qs[1:], ks, ks[1:]):
        values = backward(
            q[0, :, a:b],
            k[0, :, c:d],
            v[0, :, c:d],
            g[0, :, a:b],
            out[0, a:b].transpose(0, 1),
            scale,
            needs,
            block,
        )
        for target, value, need in zip(parts, values, needs):
            if need:
                target.append(value)
    return [
        None
        if not need
        else (values[0] if len(values) == 1 else torch.cat(values, -2)).unsqueeze(0)
        for values, need in zip(parts, needs)
    ]


def runtime_statistics(reset=False):
    result = dict(COUNTS)
    if reset:
        COUNTS.clear()
    return result
