"""Optional conservative sparse GP adjoint with native forward values.

The broad-range predecessor failed cancellation tests. Each independent
product row now bounds max(|x|,|y|)*max(|g|) by 1/8 before sparse arithmetic.
One fused CUDA reduction replaces three host-synchronized range checks.
"""
from collections import Counter

import torch
import triton
import triton.language as tl

from gatr.utils.einsum import gatr_einsum
from gatr.utils.fused_cuda import _supported

from .bilinear import _load_bilinear_basis

COUNTS = Counter()


def runtime_statistics(reset=False):
    result = dict(COUNTS)
    if reset:
        COUNTS.clear()
    return result


def native(x, y):
    return gatr_einsum(
        "i j k, ... j, ... k -> ... i", _load_bilinear_basis("gp", x.device, x.dtype), x, y
    )


@triton.jit
def _guard(
    X,
    Y,
    G,
    F,
    R: tl.constexpr,
    C: tl.constexpr,
    XM: tl.constexpr,
    XC: tl.constexpr,
    XB: tl.constexpr,
    YM: tl.constexpr,
    YC: tl.constexpr,
    YB: tl.constexpr,
    GM: tl.constexpr,
    GC: tl.constexpr,
    GB: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    b = tl.arange(0, 16)
    m = row // C
    c = row % C
    mask = row[:, None] < R
    x = tl.load(X + m[:, None] * XM + c[:, None] * XC + b[None, :] * XB, mask, 0.0)
    y = tl.load(Y + m[:, None] * YM + c[:, None] * YC + b[None, :] * YB, mask, 0.0)
    g = tl.load(G + m[:, None] * GM + c[:, None] * GC + b[None, :] * GB, mask, 0.0)
    finite = tl.min(
        ((tl.abs(x) <= 1.0e5) & (tl.abs(y) <= 1.0e5) & (tl.abs(g) <= 1.0e5)).to(tl.int32), 1
    )
    maximum = tl.maximum(tl.max(tl.abs(x), 1), tl.max(tl.abs(y), 1))
    product = maximum * tl.max(tl.abs(g), 1)
    good = (finite != 0) & (product <= 0.125)
    tl.store(F + tl.program_id(0), tl.min(good.to(tl.int32), 0))


def safe(x, y, g):
    c = x.shape[-2]
    r = x.numel() // 16
    block = 128
    views = [t.reshape(-1, c, 16) for t in (x, y, g)]
    flags = torch.empty(triton.cdiv(r, block), device=x.device, dtype=torch.int32)
    _guard[(flags.numel(),)](
        *views,
        flags,
        r,
        c,
        *views[0].stride(),
        *views[1].stride(),
        *views[2].stride(),
        block,
        num_warps=4
    )
    return bool(flags.all())


class Product(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y):
        COUNTS["native_forward_rows"] += x.numel() // 16
        ctx.save_for_backward(x, y)
        ctx.higher = False
        return native(x, y)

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

            if native_order.eligible(x, y, 0):
                native_order.COUNTS["eager_backward_calls"] += 1
                return native_order.run(x, y, g, 0, needs)
        if torch.is_grad_enabled():
            ctx.higher = True
        if ctx.higher or not safe(x, y, g):
            COUNTS["native_backward"] += 1
            COUNTS["native_backward_rows"] += x.numel() // 16
            enabled = torch.is_grad_enabled()
            with torch.enable_grad():
                xv, yv = x.view_as(x), y.view_as(y)
                out = native(xv, yv)
                it = iter(
                    torch.autograd.grad(
                        out, [t for t, n in zip((xv, yv), needs) if n], g, create_graph=enabled
                    )
                )
            return tuple(next(it) if n else None for n in needs)
        xv, yv, gv = (t.reshape(-1, t.shape[-2], 16).contiguous() for t in (x, y, g))
        dx, dy = adjoint(xv, yv, gv)
        COUNTS["flash_backward"] += 1
        COUNTS["flash_backward_rows"] += x.numel() // 16
        return tuple(
            t.reshape_as(original) if n else None for t, original, n in zip((dx, dy), (x, y), needs)
        )


def product(x, y):
    from gatr.utils._graph_algebra import product as graph_operation

    graph_value = graph_operation(x, y)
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
        or torch.is_autocast_enabled("cuda")
        or torch.compiler.is_compiling()
        or torch._C._are_functorch_transforms_active()
        or torch.cuda.is_current_stream_capturing()
    ):
        return native(x, y)
    if (
        not _supported(x.device)
        or not torch.is_grad_enabled()
        or not (x.requires_grad or y.requires_grad)
    ):
        return native(x, y)
    return Product.apply(x, y)


def adjoint(x, y, g):
    """Compute an adjoint after the existing local/record guard owns validation."""
    from . import _sparse_pga_adjoint as sparse

    if sparse.supported(x, y, g):
        return sparse.run(x, y, g, torch.empty_like(x), torch.empty_like(y), 0)
    from ._flash_clifford import geometric_product_backward

    return geometric_product_backward(x, y, g, blade_major=False)
