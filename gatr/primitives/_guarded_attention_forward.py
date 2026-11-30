"""Optional SM75 forward strategies under the FP32 tolerance protocol.

The cached strategy trades quadratic activation storage for fewer backward
products. It leaves a configurable reserve and falls back to streaming/native.
Saved probabilities are immutable, including repeated backward calls.
"""
import math
import os

import torch
import triton
from triton.runtime.errors import OutOfResources

from . import _compensated_attention as comp
from . import _compensated_attention_kernels as p
from . import _compensated_word_attention as word
from ._attention_common import _reference
from ._attention_distribution_guard import BackwardRangeError
from ._attention_layout import native_inputs
from ._attention_score_adjoint import multiply_and_pack
from ._attention_signal_budget import forward_range_ok
from ._streaming_word_forward import forward as streaming_forward

# On local 24-GiB cards, graph-private scratch cannot be reused by an
# eager probability/adjoint allocation. Keep a 10k x 10k four-head P plus
# its separate dS workspace from being admitted under the default reserve.
# Larger 40--48-GiB systems retain the proportional limit. Zero opts out.
_SMALL_DEVICE_CACHE_CALL_MB = max(
    0, int(os.environ.get("GATR_COMPENSATED_SMALL_DEVICE_CACHE_CALL_MB", "1500"))
)
_SMALL_DEVICE_BYTES = 26 * 1024**3


_SCORE_TAPE = os.environ.get("GATR_COMPENSATED_SCORE_TAPE", "compact")
if _SCORE_TAPE not in ("legacy", "high", "compact"):
    raise ValueError("GATR_COMPENSATED_SCORE_TAPE must be legacy, high or compact")


def _cache_call_limit(q):
    from gatr.utils import fused_cuda

    limit = comp._CACHE_CALL_MB * 1024**2
    if comp._CACHE_GRAPH_FRACTION and fused_cuda.enabled("mlp_graph", q.device):
        capacity = torch.cuda.get_device_properties(q.device).total_memory
        limit = min(limit, int(capacity * comp._CACHE_GRAPH_FRACTION))
        if _SMALL_DEVICE_CACHE_CALL_MB and capacity <= _SMALL_DEVICE_BYTES:
            limit = min(limit, _SMALL_DEVICE_CACHE_CALL_MB * 1024**2)
    return limit


def _cache_fits(q, starts):
    from gatr.utils._attention_graph_context import CACHE_PLAN

    plan = CACHE_PLAN.get()
    if plan is not None:
        return plan, 0
    qs, ks = starts
    regions = [4 * q.shape[1] * (b - a) * (d - c) for a, b, c, d in zip(qs, qs[1:], ks, ks[1:])]
    size = sum(regions)
    # Cached P stays immutable in backward. Reserve a separate dS matrix for
    # the largest region, in addition to retaining every saved region.
    backward_extra = max(regions, default=0)
    free, _ = torch.cuda.mem_get_info(q.device)
    if comp._REUSE_CACHE:
        free += max(0, torch.cuda.memory_reserved(q.device) - torch.cuda.memory_allocated(q.device))
    if comp._CACHE_MEMORY_MB:
        free = min(free, comp._CACHE_MEMORY_MB * 1024**2 - torch.cuda.memory_allocated(q.device))
    return (
        comp._QUERY_BLOCK == 0
        and size <= _cache_call_limit(q)
        and free - size - backward_extra > comp._CACHE_RESERVE_MB * 1024**2
    ), size


def _cached_packed_vjp(
    qp, kp, vp, gp, g, out, scale, needs, words, ps, products=3, score_products=3
):
    h, n, f = out.shape
    pw = p.Words(words, p.constant(out.device, h, ps))
    high = (
        _SCORE_TAPE != "legacy"
        and products == 1
        and h == 4
        and qp.hi.shape[-1] == 128
        and f == 160
        and p._supported_sm75(out.device)
    )
    compact = high and _SCORE_TAPE == "compact" and score_products == 1 and all(needs)
    dv = p.multiply(pw.T, gp, products=products) if needs[2] and not compact else None
    dq = dk = None
    if needs[0] or needs[1]:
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
            num_warps=4,
        )
        ss = 128.0 * ps
        packed = multiply_and_pack(
            gp,
            vp,
            words,
            delta,
            ps,
            ss,
            scale,
            n,
            separate=True,
            products=score_products,
            output_high=high,
            probability_high=compact,
        )
        if compact:
            ds_words, prob_hi = packed
            high_pw = p.Words(prob_hi, p.constant(out.device, h, ps))
            dv = p.multiply(high_pw.T, gp, products=products)
        else:
            ds_words = packed
        ds = p.Words(ds_words, p.constant(out.device, h, ss))
        if needs[0]:
            dq = p.multiply(ds, p.Packed(kp.hi, kp.lo, kp.scale * gp.scale), products=products)
        if needs[1]:
            dk = p.multiply(ds.T, p.Packed(qp.hi, qp.lo, qp.scale * gp.scale), products=products)
    return dq, dk, dv


def _cached_vjp(q, k, v, g, out, starts, scale, needs, words, *, products=3, score_products=3):
    qs, ks = starts
    parts = [[], [], []]
    for wi, (a, b, c, d) in enumerate(zip(qs, qs[1:], ks, ks[1:])):
        qp, kp, vp, gp = map(p.pack, (q[0, :, a:b], k[0, :, c:d], v[0, :, c:d], g[0, :, a:b]))
        ps = 2.0 ** -math.ceil(math.log2(d - c))
        values = _cached_packed_vjp(
            qp,
            kp,
            vp,
            gp,
            g[0, :, a:b],
            out[0, a:b].transpose(0, 1),
            scale,
            needs,
            words[wi],
            ps,
            products,
            score_products,
        )
        for dst, value, need in zip(parts, values, needs):
            if need:
                dst.append(value)
    values = [
        None if not need else (items[0] if len(items) == 1 else torch.cat(items, -2)).unsqueeze(0)
        for items, need in zip(parts, needs)
    ]
    values = comp._conserve_keys(values, starts)
    return comp._conserve_values(values, g, starts) if comp._reduced_vjp(q) else values


class GuardedForward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, mask, scale, starts):
        ctx.centered_family = False
        if comp._CENTERED_FORWARD and not forward_range_ok(q, k, v, scale):
            from ._centered_attention_forward import forward

            result = forward(ctx, q, k, v, mask, scale, starts)
            if result is not None:
                return result
        qs, ks = starts
        strategy, words = "native", []
        eligible = q.shape[-1] in (64, 128) and forward_range_ok(q, k, v, scale)
        if eligible:
            cache, size = (
                _cache_fits(q, starts)
                if comp._FORWARD_POLICY == "cached" and comp._CACHE_ENABLED
                else (False, 0)
            )
            outputs, flags = [], []
            try:
                for a, b, c, d in zip(qs, qs[1:], ks, ks[1:]):
                    if cache:
                        qp, kp, vp = map(p.pack, (q[0, :, a:b], k[0, :, c:d], v[0, :, c:d]))
                        pw, _ = word.probability(qp, kp, d - c, scale, backward_guard=True)
                        outputs.append(p.multiply(pw, vp))
                        words.append(pw.words)
                    else:
                        value, _, valid = streaming_forward(
                            q[0, :, a:b],
                            k[0, :, c:d],
                            v[0, :, c:d],
                            scale,
                            tiles=(64, 32, 4),
                        )
                        outputs.append(value)
                        flags.append(valid.reshape(-1))
                valid = cache or bool(torch.cat(flags).all())
            except (BackwardRangeError, torch.cuda.OutOfMemoryError, OutOfResources) as error:
                error.__traceback__ = None
                comp._COUNTS["native_forward_guard_or_resources"] += 1
                valid = False
            if valid:
                out = torch.cat(outputs, -2).unsqueeze(0).transpose(1, 2).contiguous()
                strategy = "cached" if cache else "streaming"
                comp._COUNTS["forward_distribution_checks"] += 1
                if cache:
                    comp._COUNTS["cached_probability_bytes"] += size
            else:
                words.clear()
        if strategy == "native":
            out, lse = comp._forward(*native_inputs(q, k, v), attn_bias=mask, scale=scale)
            comp._COUNTS["native_forward"] += 1
        else:
            lse = torch.empty(0, device=q.device)
            comp._COUNTS[strategy + "_forward"] += 1
        ctx.save_for_backward(q, k, v, out, lse, *words)
        ctx.mask, ctx.scale, ctx.starts, ctx.strategy = mask, scale, starts, strategy
        return out.transpose(1, 2)

    @staticmethod
    def backward(ctx, g):
        q, k, v, out, lse, *words = ctx.saved_tensors
        needs = ctx.needs_input_grad[:3]
        if torch.is_grad_enabled():
            comp._COUNTS["higher_derivative_math"] += 1
            with torch.enable_grad():
                views = [t.view_as(t) for t in (q, k, v)]
                y = _reference(*views, ctx.starts, ctx.scale)
                it = iter(
                    torch.autograd.grad(
                        y,
                        [t for t, needed in zip(views, needs) if needed],
                        g,
                        create_graph=True,
                    )
                )
            return *(next(it) if needed else None for needed in needs), None, None, None
        if comp._safe(q, k, v, g, scale=ctx.scale):
            try:
                products = (
                    (
                        1
                        if getattr(ctx, "centered_family", False) and q.shape[-1] in (64, 128)
                        else 2
                    )
                    if comp._reduced_vjp(q)
                    else 3
                )
                value_v, value_out, score_products = v, out, 3
                if (
                    getattr(ctx, "centered_family", False)
                    and comp._reduced_vjp(q)
                    and comp._CENTERED_SCORE_VJP
                ):
                    from ._centered_attention_forward import backward_values

                    value_v, value_out = backward_values(v, out, ctx.starts)
                    score_products = 1
                if ctx.strategy == "cached":
                    values = _cached_vjp(
                        q,
                        k,
                        value_v,
                        g,
                        value_out,
                        ctx.starts,
                        ctx.scale,
                        needs,
                        words,
                        products=products,
                        score_products=score_products,
                    )
                else:
                    comp._COUNTS["distribution_guard_checks"] += 1
                    dispatch = comp._vjp
                    extra = {}
                    if ctx.strategy == "centered_streaming_lse":
                        from ._streaming_attention_adjoint import vjp as dispatch

                        extra["tape"] = words
                    values = dispatch(
                        q,
                        k,
                        value_v,
                        g,
                        value_out,
                        ctx.starts,
                        ctx.scale,
                        needs,
                        comp._QUERY_BLOCK,
                        products=products,
                        score_products=score_products,
                        **extra,
                    )
            except BackwardRangeError as error:
                error.__traceback__ = None
                comp._COUNTS["native_distribution"] += 1
            except torch.cuda.OutOfMemoryError as error:
                error.__traceback__ = None
                comp._COUNTS["native_oom"] += 1
            else:
                comp._COUNTS["compensated_backward"] += 1
                if ctx.strategy == "cached":
                    comp._COUNTS["cached_compensated_backward"] += 1
                return *values, None, None, None
        else:
            comp._COUNTS["native_range"] += 1
        args = native_inputs(q, k, v)
        if not lse.numel():
            out, lse = comp._forward(*args, attn_bias=ctx.mask, scale=ctx.scale)
            comp._COUNTS["native_recompute_forward"] += 1
        values = comp._backward(
            g.transpose(1, 2).contiguous(),
            out,
            lse,
            *args,
            attn_bias=ctx.mask,
            scale=ctx.scale,
        )
        return (
            *(x.transpose(1, 2) if needed else None for x, needed in zip(values, needs)),
            None,
            None,
            None,
        )
