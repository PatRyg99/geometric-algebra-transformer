"""Optional exact-forward join with a conservative sparse FP32 bilinear VJP.

The reference-scalar multiplication remains in native autograd. References
requiring gradients retain the original complete expression, preserving its
branch topology and all higher derivatives without an aliasing assumption.
"""
import importlib
from collections import Counter
from contextlib import contextmanager
from functools import lru_cache

import torch
import triton
import triton.language as tl

dual = importlib.import_module("gatr.primitives.dual")
from gatr.utils.einsum import gatr_einsum
from gatr.utils.fused_cuda import _supported, enabled

from ._native_flash_backward import safe

COUNTS = Counter()


def _NATIVE(x, y, reference):
    scalar = reference[..., 14:15] if enabled("views", reference.device) else reference[..., [14]]
    return scalar * gatr_einsum(
        "i j k , ... j, ... k -> ... i", dual._compute_efficient_join(x.device, x.dtype), x, y
    )


def runtime_statistics(reset=False):
    result = dict(COUNTS)
    if reset:
        COUNTS.clear()
    return result


def bilinear(x, y):
    return gatr_einsum(
        "i j k , ... j, ... k -> ... i", dual._compute_efficient_join(x.device, x.dtype), x, y
    )


@lru_cache(None)
def tables(device):
    basis = dual._compute_efficient_join(torch.device("cpu"), torch.float32)
    assert set(basis.unique().tolist()) == {-1.0, 0.0, 1.0}
    rows = []
    for side in (0, 1):
        out = torch.zeros((16, 16), dtype=torch.long)
        other = out.clone()
        sign = torch.zeros((16, 16))
        for blade in range(16):
            values = (
                [
                    (i, k, float(basis[i, blade, k]))
                    for i in range(16)
                    for k in range(16)
                    if basis[i, blade, k] != 0
                ]
                if side == 0
                else [
                    (i, j, float(basis[i, j, blade]))
                    for i in range(16)
                    for j in range(16)
                    if basis[i, j, blade] != 0
                ]
            )
            assert len(values) <= 16
            for term, (i, k, s) in enumerate(values):
                out[blade, term] = i
                other[blade, term] = k
                sign[blade, term] = s
        rows.extend(t.to(device) for t in (out, other, sign))
    return rows


@triton.jit
def _backward(
    X,
    Y,
    G,
    DX,
    DY,
    OX,
    KX,
    SX,
    OY,
    KY,
    SY,
    R: tl.constexpr,
    BLOCK: tl.constexpr,
    NX: tl.constexpr,
    NY: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    blade = tl.program_id(1)
    term = tl.arange(0, 16)
    if NX:
        oi = tl.load(OX + blade * 16 + term)
        ki = tl.load(KX + blade * 16 + term)
        sign = tl.load(SX + blade * 16 + term)
        a = tl.load(Y + row[:, None] * 16 + ki[None, :], row[:, None] < R, 0.0)
        g = tl.load(G + row[:, None] * 16 + oi[None, :], row[:, None] < R, 0.0)
        tl.store(DX + row * 16 + blade, tl.sum(a * g * sign[None, :], 1), row < R)
    if NY:
        oi = tl.load(OY + blade * 16 + term)
        ki = tl.load(KY + blade * 16 + term)
        sign = tl.load(SY + blade * 16 + term)
        a = tl.load(X + row[:, None] * 16 + ki[None, :], row[:, None] < R, 0.0)
        g = tl.load(G + row[:, None] * 16 + oi[None, :], row[:, None] < R, 0.0)
        tl.store(DY + row * 16 + blade, tl.sum(a * g * sign[None, :], 1), row < R)


class Bilinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y):
        ctx.save_for_backward(x, y)
        ctx.higher = False
        COUNTS["native_forward_rows"] += x.numel() // 16
        return bilinear(x, y)

    @staticmethod
    def backward(ctx, g):
        x, y = ctx.saved_tensors
        needs = ctx.needs_input_grad
        from gatr.utils import fused_cuda

        if (
            not torch.is_grad_enabled()
            and not ctx.higher
            and fused_cuda.enabled("pga_native_order_eager", x.device)
        ):
            from . import _native_pga_order as native_order

            if native_order.eligible(x, y, 1):
                native_order.COUNTS["eager_backward_calls"] += 1
                return native_order.run(x, y, g, 1, needs)
        if torch.is_grad_enabled():
            ctx.higher = True
        if ctx.higher or not safe(x, y, g):
            COUNTS["native_backward_rows"] += x.numel() // 16
            enabled_grad = torch.is_grad_enabled()
            with torch.enable_grad():
                xv, yv = x.view_as(x), y.view_as(y)
                out = bilinear(xv, yv)
                it = iter(
                    torch.autograd.grad(
                        out,
                        [t for t, n in zip((xv, yv), needs) if n],
                        g,
                        create_graph=enabled_grad,
                    )
                )
            return tuple(next(it) if n else None for n in needs)
        xx, yy, gg = (t.contiguous() for t in (x, y, g))
        rows = x.numel() // 16
        dx = torch.empty_like(x, memory_format=torch.contiguous_format) if needs[0] else None
        dy = torch.empty_like(y, memory_format=torch.contiguous_format) if needs[1] else None
        adjoint(xx, yy, gg, dx, dy, needs)
        COUNTS["sparse_backward_rows"] += rows
        return dx, dy


def join(x, y, reference):
    from gatr.utils._graph_algebra import join as graph_operation

    graph_value = graph_operation(x, y, reference)
    if graph_value is not None:
        return graph_value

    if (
        not x.is_cuda
        or x.device != y.device
        or x.dtype != y.dtype
        or x.dtype != torch.float32
        or x.shape != y.shape
        or x.ndim < 2
        or x.shape[-1] != 16
        or not x.numel()
        or reference.requires_grad
        or torch.is_autocast_enabled("cuda")
        or torch.compiler.is_compiling()
        or torch._C._are_functorch_transforms_active()
        or torch.cuda.is_current_stream_capturing()
        or not _supported(x.device)
        or not torch.is_grad_enabled()
        or not (x.requires_grad or y.requires_grad)
    ):
        COUNTS["native_expression"] += 1
        return _NATIVE(x, y, reference)
    scalar = reference[..., 14:15] if enabled("views", reference.device) else reference[..., [14]]
    return scalar * Bilinear.apply(x, y)


def adjoint(x, y, g, dx, dy, needs):
    """Compute a join adjoint under the caller's unchanged validation gate."""
    from . import _sparse_pga_adjoint as sparse

    if sparse.supported(x, y, g):
        return sparse.run(x, y, g, dx, dy, 1, needs)
    rows = x.numel() // 16
    _backward[(triton.cdiv(rows, 64), 16)](
        x, y, g, dx, dy, *tables(x.device), rows, 64, *needs, num_warps=4
    )
    return dx, dy
