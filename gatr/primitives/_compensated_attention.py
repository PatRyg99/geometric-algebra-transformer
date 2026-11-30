"""Optional high/low attention backend under the explicit numerical tolerance.

Public tensors, softmax, gradients and master weights stay FP32. Matrix
forward products use three normalized FP16 high/low terms with FP32 accumulation.
Validated adjoints select one or two products under stronger guards.
The default forward uses native FP32. Optional guarded forward strategies retain
native fallbacks and the same public FP32 precision contract.
Unsupported platforms, precision modes, shapes, ranges and workspace use the
native backend. This module adds no parameter or checkpoint entry.
"""
import os
from collections import Counter
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version

import torch
from xformers.ops import memory_efficient_attention_backward as _backward
from xformers.ops import memory_efficient_attention_forward_requires_grad as _forward

from gatr.utils.fused_cuda import _supported as _supported_turing

from ._attention_common import _layout, _reference

_MIN_TOKENS = int(os.environ.get("GATR_COMPENSATED_MIN_TOKENS", "4096"))
_WORKSPACE_MB = int(os.environ.get("GATR_COMPENSATED_WORKSPACE_MB", "4096"))
_QUERY_BLOCK = int(os.environ.get("GATR_COMPENSATED_QUERY_BLOCK", "0"))
_FORWARD_POLICY = os.environ.get("GATR_COMPENSATED_FORWARD", "native")
_RANGE_POLICY = os.environ.get("GATR_COMPENSATED_RANGE_POLICY", "conservative")
if _FORWARD_POLICY not in ("native", "streaming", "cached"):
    raise ValueError("GATR_COMPENSATED_FORWARD must be native, streaming or cached")
if _RANGE_POLICY not in ("conservative", "signal_budget"):
    raise ValueError("GATR_COMPENSATED_RANGE_POLICY must be conservative or signal_budget")
_FORWARD = _FORWARD_POLICY != "native"
_CACHE_ENABLED = os.environ.get("GATR_COMPENSATED_CACHE", "1") == "1"
_CACHE_RESERVE_MB = int(os.environ.get("GATR_COMPENSATED_CACHE_RESERVE_MB", "8192"))
_CACHE_CALL_MB = int(os.environ.get("GATR_COMPENSATED_CACHE_CALL_MB", "4096"))
_CACHE_GRAPH_FRACTION = float(
    os.environ.get("GATR_COMPENSATED_CACHE_GRAPH_FRACTION", "0.08333333333333333")
)
if not 0.0 <= _CACHE_GRAPH_FRACTION <= 1.0:
    raise ValueError("GATR_COMPENSATED_CACHE_GRAPH_FRACTION must be between zero and one")
_CACHE_MEMORY_MB = int(os.environ.get("GATR_COMPENSATED_MEMORY_BUDGET_MB", "0"))
if min(_CACHE_RESERVE_MB, _CACHE_CALL_MB, _CACHE_MEMORY_MB) < 0:
    raise ValueError("Compensated cache memory limits must be nonnegative")
_REUSE_CACHE = os.environ.get("GATR_COMPENSATED_REUSE_CACHE", "0") == "1"
_CENTERED_SCORE_VJP = os.environ.get("GATR_COMPENSATED_CENTERED_SCORE_VJP", "1") == "1"
_REDUCED_VJP = os.environ.get("GATR_COMPENSATED_REDUCED_VJP", "1") == "1"
_CENTERED_FORWARD = os.environ.get("GATR_COMPENSATED_CENTERED_FORWARD", "1") == "1"
_WORD_ONLY = os.environ.get("GATR_COMPENSATED_WORD_ONLY", "0") == "1"
# Unreduced and near-tied adjoints exposed pointwise failures with native
# forward. The stronger finite near-tie checks reject the earlier 1e-4 RMS²
# limit. Mean-sized adjoints retain the fast path; larger ones use native VJPs.
_ADJOINT_RMS_SQ_LIMIT = 1.0e-10
if _QUERY_BLOCK < 0:
    raise ValueError("GATR_COMPENSATED_QUERY_BLOCK must be nonnegative")
_COUNTS = Counter()


_EXPERIMENTAL_AMPERE = (
    os.environ.get("GATR_COMPENSATED_EXPERIMENTAL_AMPERE", "0") == "1"
    or os.environ.get("GATR_PORTABLE_RUNTIME_EXPERIMENT", "0") == "1"
)
_EXPERIMENTAL_HOPPER = (
    os.environ.get("GATR_COMPENSATED_EXPERIMENTAL_HOPPER", "0") == "1"
    or os.environ.get("GATR_PORTABLE_RUNTIME_EXPERIMENT", "0") == "1"
)


@lru_cache(None)
def _ampere_stack(device):
    try:
        return (
            device.type == "cuda"
            and version("triton") == "3.1.0"
            and torch.__version__.split("+", 1)[0] == "2.5.1"
            and torch.cuda.get_device_capability(device) in ((8, 0), (8, 6), (8, 9))
        )
    except PackageNotFoundError:
        return False


@lru_cache(None)
def _hopper_stack(device):
    try:
        return (
            device.type == "cuda"
            and version("triton") == "3.1.0"
            and torch.__version__.split("+", 1)[0] == "2.5.1"
            and torch.cuda.get_device_capability(device) == (9, 0)
        )
    except PackageNotFoundError:
        return False


def _supported(device):
    # Nonlocal architectures require separate profiling opt-ins, not a
    # hardware validation claim. SM75-only fused/graph gates remain unchanged.
    # BF16 still uses the native path through the public layout/dtype checks.
    return (
        _supported_turing(device)
        or (_EXPERIMENTAL_AMPERE and _ampere_stack(device))
        or (_EXPERIMENTAL_HOPPER and _hopper_stack(device))
    )


def runtime_statistics(reset=False):
    result = dict(_COUNTS)
    if reset:
        _COUNTS.clear()
    return result


def _safe(q, k, v, g=None, full=False, scale=None):
    if q.shape[1] > 1 and q.stride(1) == 0:
        _COUNTS["native_shared_queries"] += 1
        return False
    if g is not None and _RANGE_POLICY == "signal_budget":
        from ._attention_signal_budget import backward_range_ok

        _COUNTS["signal_budget_checks"] += 1
        return backward_range_ok(q, k, v, g, scale)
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
    valid = flags.all() & coupled_range_ok(stats, q, k, scale)
    if q.shape[1] == 4 and q.shape[-1] == 128:
        from ._attention_signal_budget import _heads_distinct_compiled

        try:
            valid = valid & _heads_distinct_compiled(q)
        except (
            torch._dynamo.exc.CacheLimitExceeded,
            torch._dynamo.exc.BackendCompilerFailed,
            torch._dynamo.exc.Unsupported,
        ):
            _COUNTS["native_query_diversity_compile_guard"] += 1
            return False
    return bool(valid)


def _unconserved_vjp(q, k, v, g, out, starts, scale, needs, block, products=3, score_products=3):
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
            products=products,
            score_products=score_products,
        )
        for dst, value, need in zip(parts, values, needs):
            if need:
                dst.append(value)
    return [
        None if not need else (items[0] if len(items) == 1 else torch.cat(items, -2)).unsqueeze(0)
        for items, need in zip(parts, needs)
    ]


def _conserve_keys(values, starts):
    """Remove the numerical residual of softmax's key-translation invariant."""
    if values[1] is not None:
        ks = starts[1]
        for start, end in zip(ks, ks[1:]):
            region = values[1][..., start:end, :]
            region.sub_(region.mean(-2, keepdim=True))
        _COUNTS["key_translation_conserved"] += 1
    return values


def _reduced_vjp(q):
    # Width-64 full-network Adam drift exceeded the FP32 tolerance. Keep the
    # reduced product family restricted to the validated 16-MV configuration.
    return _REDUCED_VJP and q.shape[-1] == 128


def _conserve_values(values, g, starts):
    """Enforce softmax value-translation conservation per independent region."""
    if values[2] is None:
        return values
    qs, ks = starts
    pieces = []
    for a, b, c, d in zip(qs, qs[1:], ks, ks[1:]):
        source = values[2][:, :, c:d]
        target = g[:, :, a:b].sum(-2, keepdim=True)
        correction = (target - source.sum(-2, keepdim=True)) / (d - c)
        pieces.append(source + correction)
    _COUNTS["value_translation_conserved"] += 1
    return values[0], values[1], torch.cat(pieces, -2)


def _vjp(q, k, v, g, out, starts, scale, needs, block, *, products=None, score_products=3):
    if products is None:
        products = 2 if _reduced_vjp(q) else 3
    values = _conserve_keys(
        _unconserved_vjp(q, k, v, g, out, starts, scale, needs, block, products, score_products),
        starts,
    )
    return _conserve_values(values, g, starts) if _reduced_vjp(q) else values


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


def _backward_workspace_matrices():
    # Fused word packing reuses the QK/probability storage for dS. The
    # unfused path still materializes a separate FP32 dP matrix.
    if _WORD_ONLY:
        from ._compensated_word_attention import _FUSE_SCORE_ADJOINT

        if _FUSE_SCORE_ADJOINT:
            return 1
    return 2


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
    workspace = max(
        _backward_workspace_matrices() * q.shape[1] * min(nq, _QUERY_BLOCK or nq) * nk * 4
        for nq, nk in regions
    )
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
    operation = _Compensated
    if _FORWARD and _FORWARD_POLICY != "native" and _WORD_ONLY:
        from ._guarded_attention_forward import GuardedForward

        operation = GuardedForward
    return operation.apply(q, k, v, mask, q.shape[-1] ** -0.5 if scale is None else scale, starts)
