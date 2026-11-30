"""Native PGA forward and guarded sparse VJPs in MLP graphs.

All guard decisions precede returning gradients to the outer autograd engine.
An unsafe captured VJP is discarded and the complete MLP VJP is recomputed
with the complete native PGA expression. Inference and higher derivatives retain native math.
"""
import copy
import weakref
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache

import torch
import triton

_OWNER = ContextVar("gatr_pga_graph_owner", default=None)
_FORCE_NATIVE = ContextVar("gatr_pga_graph_native", default=False)
_COUNTS = Counter()


@lru_cache(None)
def _pga_workspace_limit(device):
    # Captured native forward scratch persists per MLP. Reserve at most 1/64
    # of device capacity for one record's dense 16x16 PGA product.
    return torch.cuda.get_device_properties(device).total_memory // 64


def capture_fits(module, inputs):
    if getattr(module, "_projection_only", False):
        return True
    first = module.layers[0]
    if not hasattr(first, "linear_left"):
        return False
    x = inputs[0]
    positions = x.numel() // (x.shape[-2] * 16)
    rows = positions * first.linear_left.weight.shape[0]
    return rows * 16 * 16 * 4 <= _pga_workspace_limit(x.device)


def runtime_statistics(reset=False):
    result = dict(_COUNTS)
    if reset:
        _COUNTS.clear()
    return result


@contextmanager
def capture_owner(record):
    from . import fused_cuda

    owner = record if fused_cuda.enabled("mlp_graph_sparse", record.inputs[0].device) else None
    token = _OWNER.set(owner)
    try:
        yield
    finally:
        _OWNER.reset(token)


def _native(kind, x, y):
    if _OWNER.get() is not None and not _FORCE_NATIVE.get() and not torch.is_grad_enabled():
        from . import fused_cuda
        from ._attention_graph_context import FLAGS
        from gatr.primitives import _native_pga_order as order

        if (
            fused_cuda.enabled("pga_guarded_forward", x.device)
            and torch.cuda.get_device_capability(x.device) == (9, 0)
            and FLAGS.get() is not None
            and order.eligible(x, y, kind)
        ):
            from gatr.primitives._bounded_pga_forward import evaluate

            _OWNER.get()._bounded_pga_forward = True
            output, flags = evaluate(x, y, kind)
            FLAGS.get().append(flags.reshape(-1))
            _COUNTS["bounded_forward_calls"] += 1
            _COUNTS["native_outer_workspace_bytes_avoided"] += x.numel() * 16 * 4
            return output
        from gatr.primitives import _native_pga_forward as sparse_forward

        if sparse_forward.eligible(x, y, kind):
            _OWNER.get()._native_order_forward = True
            return sparse_forward.run(x, y, kind)
    from gatr.primitives import _native_flash_backward as gp
    from gatr.primitives import _native_join_backward as join

    return gp.native(x, y) if kind == 0 else join.bilinear(x, y)


def _eligible(x, y):
    return (
        x.is_cuda
        and x.device == y.device
        and x.dtype == y.dtype == torch.float32
        and x.shape == y.shape
        and x.ndim >= 2
        and x.shape[-1] == 16
        and x.numel()
        and not torch.is_autocast_enabled("cuda")
        and not torch._C._are_functorch_transforms_active()
    )


def _guard_flags(x, y, g):
    from gatr.primitives._native_flash_backward import _guard

    channels = x.shape[-2]
    rows = x.numel() // 16
    views = [t.reshape(-1, channels, 16) for t in (x, y, g)]
    flags = torch.empty(triton.cdiv(rows, 128), device=x.device, dtype=torch.int32)
    _guard[(flags.numel(),)](
        *views,
        flags,
        rows,
        channels,
        *views[0].stride(),
        *views[1].stride(),
        *views[2].stride(),
        128,
        num_warps=4,
    )
    return flags


class _Native(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, kind):
        ctx.save_for_backward(x, y)
        ctx.kind = kind
        # Preserve the complete native contraction shape: smaller row chunks
        # can select a different cuBLAS reduction and fail cancellation tests.
        return _native(kind, x, y)

    @staticmethod
    def backward(ctx, g):
        x, y = ctx.saved_tensors
        needs = ctx.needs_input_grad[:2]
        higher = torch.is_grad_enabled()
        with torch.enable_grad():
            views = x.view_as(x), y.view_as(y)
            out = _native(ctx.kind, *views)
            values = iter(
                torch.autograd.grad(
                    out,
                    [t for t, needed in zip(views, needs) if needed],
                    g,
                    create_graph=higher,
                )
            )
        return *(next(values) if needed else None for needed in needs), None


class _Captured(_Native):
    @staticmethod
    def forward(ctx, x, y, kind):
        owner = _OWNER.get()
        ctx.owner = weakref.ref(owner) if owner is not None else None
        result = _Native.forward(ctx, x, y, kind)
        from . import fused_cuda

        ctx.native_order_requested = fused_cuda.enabled("pga_native_order", x.device)
        ctx.native_order_eligible = False
        if ctx.native_order_requested:
            from gatr.primitives._native_pga_order import eligible

            ctx.native_order_eligible = eligible(x, y, kind)
        return result

    @staticmethod
    def backward(ctx, g):
        from gatr.primitives import _native_join_backward as join
        from gatr.primitives._native_flash_backward import adjoint as geometric_product_adjoint

        x, y = ctx.saved_tensors
        record = ctx.owner() if ctx.owner is not None else None
        if torch.is_grad_enabled() or record is None:
            return _Native.backward(ctx, g)
        needs = ctx.needs_input_grad[:2]
        if getattr(ctx, "native_order_requested", False):
            if not ctx.native_order_eligible:
                return _Native.backward(ctx, g)
            from gatr.primitives import _native_pga_order as native_order

            if torch.cuda.is_current_stream_capturing():
                record._native_order_pga = True
            native_order.COUNTS["captured_backward_calls"] += 1
            dx, dy = native_order.run(x, y, g, ctx.kind, needs)
            return dx, dy, None
        if torch.cuda.is_current_stream_capturing():
            record._pga_guard_flags.append(_guard_flags(x, y, g))
        if ctx.kind == 0:
            xx, yy, gg = [t.reshape(-1, t.shape[-2], 16).contiguous() for t in (x, y, g)]
            dx, dy = geometric_product_adjoint(xx, yy, gg)
            return (
                dx.reshape_as(x) if needs[0] else None,
                dy.reshape_as(y) if needs[1] else None,
                None,
            )
        xx, yy, gg = [t.contiguous() for t in (x, y, g)]
        dx = torch.empty_like(x, memory_format=torch.contiguous_format) if needs[0] else None
        dy = torch.empty_like(y, memory_format=torch.contiguous_format) if needs[1] else None
        join.adjoint(xx, yy, gg, dx, dy, needs)
        return dx, dy, None


def product(x, y):
    """Return None outside a graph record or its numerical fallback."""
    if torch.compiler.is_compiling():
        return None
    native = _FORCE_NATIVE.get()
    if not native and _OWNER.get() is None:
        return None
    if not _eligible(x, y):
        return None
    return (_Native if native else _Captured).apply(x, y, 0)


def join(x, y, reference):
    if torch.compiler.is_compiling():
        return None
    native = _FORCE_NATIVE.get()
    if (not native and _OWNER.get() is None) or reference.requires_grad or not _eligible(x, y):
        return None
    from . import fused_cuda

    scalar = (
        reference[..., 14:15]
        if fused_cuda.enabled("views", reference.device)
        else reference[..., [14]]
    )
    return scalar * (_Native if native else _Captured).apply(x, y, 1)


def capture_guard(record, stream):
    record._pga_guard_graph = None
    if getattr(record, "_native_order_forward", False):
        _COUNTS["native_order_forward_records"] += 1
    if getattr(record, "_native_order_pga", False):
        _COUNTS["native_order_graph_records"] += 1
    if not record._pga_guard_flags:
        return
    current = torch.cuda.current_stream(record.inputs[0].device)
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        torch.cat(record._pga_guard_flags).bool().all()
    current.wait_stream(stream)
    torch.cuda.synchronize(record.inputs[0].device)
    record._pga_guard_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(record._pga_guard_graph, stream=stream):
        record._pga_guards_valid = torch.cat(record._pga_guard_flags).bool().all()
    _COUNTS["guarded_graph_records"] += 1


def validated_gradients(record, inputs, upstream, values):
    if record._pga_guard_graph is None:
        if getattr(record, "_native_order_pga", False):
            _COUNTS["native_order_graph_backward"] += 1
        return values
    record._pga_guard_graph.replay()
    if bool(record._pga_guards_valid):
        _COUNTS["guarded_graph_backward"] += 1
        return values
    _COUNTS["native_eager_backward_fallback"] += 1
    token = _FORCE_NATIVE.set(True)
    try:
        with torch.enable_grad():
            views = tuple(
                t.view_as(t) if t.requires_grad else t for t in (*inputs, *record.parameters)
            )
            owner = record.function.__self__
            aliases = {id(p): v for p, v in zip(owner.parameters(), views[3:])}
            local = copy.deepcopy(owner, memo=aliases)
            out = local._forward_eager(*views[:3])
            targets = [t for t in views if t.requires_grad]
            return tuple(
                torch.autograd.grad(out, targets, upstream, allow_unused=True, create_graph=False)
            )
    finally:
        _FORCE_NATIVE.reset(token)
