"""Copy the adjoint of a unique blade selection without atomic accumulation."""
import math
from functools import lru_cache

import torch
import triton
import triton.language as tl


@lru_cache(None)
def _mapping(device, features, indices):
    positions = {blade: index for index, blade in enumerate(indices)}
    with torch.inference_mode(False):
        return torch.tensor(
            [positions.get(i, -1) for i in range(features)], device=device, dtype=torch.int32
        )


def _copy_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def copy(
        G, MAP, OUT, SIZE: tl.constexpr, F: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr
    ):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        blade = i % F
        row = i // F
        index = tl.load(MAP + blade)
        value = tl.load(G + row * K + index, (i < SIZE) & (index >= 0), 0.0)
        tl.store(OUT + i, value, i < SIZE)

    return copy


_KERNEL = None


class Select(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, index_tensor, indices):
        ctx.shape = x.shape
        ctx.indices = indices
        ctx.save_for_backward(index_tensor)
        return torch.index_select(x, -1, index_tensor)

    @staticmethod
    def backward(ctx, g):
        (indices,) = ctx.saved_tensors
        if torch.is_grad_enabled():
            out = torch.zeros(ctx.shape, device=g.device, dtype=g.dtype)
            return out.index_copy_(-1, indices, g), None, None
        global _KERNEL
        if _KERNEL is None:
            _KERNEL = _copy_kernel()
        import triton

        f = ctx.shape[-1]
        k = len(ctx.indices)
        source = g.contiguous()
        out = torch.empty(ctx.shape, device=g.device, dtype=g.dtype)
        mapping = _mapping(g.device, f, ctx.indices)
        size = math.prod(ctx.shape)
        _KERNEL[(triton.cdiv(size, 256),)](source, mapping, out, size, f, k, 256, num_warps=4)
        return out, None, None


def select(x, index_tensor, indices):
    return Select.apply(x, index_tensor, tuple(indices))
