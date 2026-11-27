"""Optional high/low attention backend under the explicit numerical tolerance.

Public tensors, softmax, gradients and master weights stay FP32. Matrix
products use three normalized FP16 high/low terms with FP32 accumulation.
The forward always uses the native FP32 implementation.
Unsupported platforms, precision modes, shapes, ranges and workspace use the
native backend. This module adds no parameter or checkpoint entry.
"""
import os
from collections import Counter

import torch
from xformers.ops import memory_efficient_attention_backward as _backward
from xformers.ops import memory_efficient_attention_forward_requires_grad as _forward

from gatr.utils.fused_cuda import _supported

from ._attention_common import _layout, _reference

_MIN_TOKENS = int(os.environ.get("GATR_COMPENSATED_MIN_TOKENS", "4096"))
_WORKSPACE_MB = int(os.environ.get("GATR_COMPENSATED_WORKSPACE_MB", "4096"))
_QUERY_BLOCK = int(os.environ.get("GATR_COMPENSATED_QUERY_BLOCK", "0"))
_FORWARD = False  # Native forward is the only supported implementation.
_REUSE_CACHE = os.environ.get("GATR_COMPENSATED_REUSE_CACHE", "0") == "1"
_WORD_ONLY = os.environ.get("GATR_COMPENSATED_WORD_ONLY", "0") == "1"
# Unreduced and near-tied adjoints exposed pointwise failures with native
# forward. The stronger finite near-tie checks reject the earlier 1e-4 RMS²
# limit. Mean-sized adjoints retain the fast path; larger ones use native VJPs.
_ADJOINT_RMS_SQ_LIMIT = 1.0e-10
if _QUERY_BLOCK < 0:
    raise ValueError("GATR_COMPENSATED_QUERY_BLOCK must be nonnegative")
_COUNTS = Counter()


def runtime_statistics(reset=False):
    result = dict(_COUNTS)
    if reset:
        _COUNTS.clear()
    return result


def _safe(q, k, v, g=None, full=False, scale=None):
    import triton

    from ._attention_range import _guard

    tensors = (q, k, v) if g is None else (q, k, v, g)
    flags = torch.empty(
        sum(t.shape[1] * t.shape[-2] for t in tensors), device=q.device, dtype=torch.bool
    )
    stats = (
        torch.empty(
            sum(t.shape[1] * t.shape[-2] for t in (q, k)), device=q.device, dtype=torch.float32
        )
        if g is not None
        else None
    )
    offset = 0
    for index, t in enumerate(tensors):
        h, n, f = t[0].shape
        limit = 16.0 if index < 3 else _ADJOINT_RMS_SQ_LIMIT
        write = g is not None and index < 2
        _guard[(h, n)](
            t[0],
            flags[offset:],
            n,
            f,
            *t[0].stride(),
            limit,
            triton.next_power_of_2(f),
            STATS=stats[offset:] if write else None,
            WRITE_STATS=write,
            num_warps=4,
        )
        offset += h * n
    if g is None:
        return bool(flags.all())
    from ._attention_distribution_guard import coupled_range_ok

    _COUNTS["coupled_dot_checks"] += 1
    return bool(flags.all() & coupled_range_ok(stats, q, k, scale))


def _vjp(q, k, v, g, out, starts, scale, needs, block):
    if _WORD_ONLY:
        from ._compensated_word_attention import backward
    else:
        from ._compensated_attention_kernels import backward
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
        for dst, value, need in zip(parts, values, needs):
            if need:
                dst.append(value)
    return [
        None if not need else (items[0] if len(items) == 1 else torch.cat(items, -2)).unsqueeze(0)
        for items, need in zip(parts, needs)
    ]


class _Compensated(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, mask, scale, starts):
        from ._attention_layout import native_inputs

        qt, kt, vt = native_inputs(q, k, v)
        out, lse = _forward(qt, kt, vt, attn_bias=mask, scale=scale)
        _COUNTS["native_forward"] += 1
        ctx.save_for_backward(q, k, v, qt, kt, vt, out, lse)
        ctx.mask, ctx.scale, ctx.starts, ctx.block = mask, scale, starts, _QUERY_BLOCK
        return out.transpose(1, 2)

    @staticmethod
    def backward(ctx, g):
        q, k, v, qt, kt, vt, out, lse = ctx.saved_tensors
        needs = ctx.needs_input_grad[:3]
        if torch.is_grad_enabled():
            _COUNTS["higher_derivative_math"] += 1
            with torch.enable_grad():
                views = [t.view_as(t) for t in (q, k, v)]
                y = _reference(*views, ctx.starts, ctx.scale)
                it = iter(
                    torch.autograd.grad(
                        y, [t for t, n in zip(views, needs) if n], g, create_graph=True
                    )
                )
            return *(next(it) if n else None for n in needs), None, None, None
        safe = _safe(q, k, v, g, scale=ctx.scale)
        if safe:
            from ._attention_distribution_guard import BackwardRangeError

            _COUNTS["distribution_guard_checks"] += 1
            try:
                values = _vjp(q, k, v, g, out, ctx.starts, ctx.scale, needs, ctx.block)
            except BackwardRangeError as error:
                error.__traceback__ = None
                _COUNTS["native_distribution"] += 1
            except torch.cuda.OutOfMemoryError as error:
                error.__traceback__ = None
                _COUNTS["native_oom"] += 1
            else:
                _COUNTS["compensated_backward"] += 1
                return *values, None, None, None
        else:
            _COUNTS["native_range"] += 1
        values = _backward(
            g.transpose(1, 2).contiguous(),
            out,
            lse,
            qt,
            kt,
            vt,
            attn_bias=ctx.mask,
            scale=ctx.scale,
        )
        return (
            *(x.transpose(1, 2) if need else None for x, need in zip(values, needs)),
            None,
            None,
            None,
        )


def compensated_attention(q, k, v, mask=None, scale=None):
    """Return None when the public dispatcher should use native attention."""
    if torch.compiler.is_compiling():
        _COUNTS["native_compile"] += 1
        return None
    if not torch.is_grad_enabled() or not any(t.requires_grad for t in (q, k, v)):
        _COUNTS["native_no_grad"] += 1
        return None
    starts = _layout(q, k, v, mask)
    if starts is None:
        _COUNTS["native_layout"] += 1
        return None
    if not _supported(q.device):
        _COUNTS["native_platform"] += 1
        return None
    if q.shape[1] != 4 or (q.shape[-1], v.shape[-1]) not in ((64, 80), (128, 160), (256, 320)):
        _COUNTS["native_shape"] += 1
        return None
    if torch.cuda.is_current_stream_capturing():
        _COUNTS["native_capture"] += 1
        return None
    if torch.backends.cuda.matmul.allow_tf32 or torch.get_float32_matmul_precision() != "highest":
        _COUNTS["native_precision"] += 1
        return None
    qs, ks = starts
    regions = [(b - a, d - c) for a, b, c, d in zip(qs, qs[1:], ks, ks[1:])]
    if any(min(nq, nk) < _MIN_TOKENS for nq, nk in regions):
        _COUNTS["native_size"] += 1
        return None
    workspace = max(2 * q.shape[1] * min(nq, _QUERY_BLOCK or nq) * nk * 4 for nq, nk in regions)
    linear = 8 * sum(t.numel() for t in (q, k, v))
    free, _ = torch.cuda.mem_get_info(q.device)
    available = free
    if _REUSE_CACHE:
        available += max(
            0, torch.cuda.memory_reserved(q.device) - torch.cuda.memory_allocated(q.device)
        )
    if workspace > _WORKSPACE_MB * 1024**2 or workspace + linear > 0.75 * available:
        _COUNTS["native_workspace"] += 1
        return None
    return _Compensated.apply(
        q, k, v, mask, q.shape[-1] ** -0.5 if scale is None else scale, starts
    )
