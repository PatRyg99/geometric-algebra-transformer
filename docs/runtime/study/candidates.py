"""Experimental FP32 kernels for the width study; production GATr never imports these."""

from functools import lru_cache

import torch
import triton
import triton.language as tl


@triton.jit
def _sparse_product(x, y, table, out, rows, BLOCK: tl.constexpr):
    blade = tl.program_id(1)
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    pos = row * 16
    entry = table + blade * 17
    count = tl.load(entry)
    acc = tl.full((BLOCK,), 0, tl.float32)
    for term in range(count):
        code = tl.load(entry + term + 1)
        indices = tl.abs(code) - 1
        a = tl.load(x + pos + indices // 16, mask=row < rows, other=0.)
        b = tl.load(y + pos + indices % 16, mask=row < rows, other=0.)
        signed = tl.where(code < 0, -(a * b), a * b)
        acc += signed
    tl.store(out + pos + blade, acc, mask=row < rows)


@lru_cache(None)
def term_table(kind, permutation, device):
    from gatr.primitives.bilinear import _load_bilinear_basis
    from gatr.primitives.dual import _compute_efficient_join

    basis = _compute_efficient_join() if kind == "join" else _load_bilinear_basis(kind)
    table = torch.zeros(16, 17, dtype=torch.int32)
    for i, component in enumerate(basis.permute(permutation)):
        row, col = component.nonzero(as_tuple=True)
        table[i, 0] = len(row)
        table[i, 1:1+len(row)] = (16*row + col + 1) * component[row, col].int()
    return table.to(device)


class SparseProduct(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, kind, permutation):
        ctx.save_for_backward(x, y)
        ctx.kind, ctx.permutation = kind, permutation
        output = torch.empty_like(x, memory_format=torch.contiguous_format)
        rows = x.numel() // 16
        if rows:
            _sparse_product[(triton.cdiv(rows, 128), 16)](
                x.contiguous(), y.contiguous(), term_table(kind, permutation, x.device),
                output, rows, BLOCK=128, enable_fp_fusion=False,
            )
        return output

    @staticmethod
    def backward(ctx, dy):
        x, y = ctx.saved_tensors
        a, b, c = ctx.permutation
        dx = SparseProduct.apply(dy, y, ctx.kind, (b, a, c))
        dz = SparseProduct.apply(x, dy, ctx.kind, (c, b, a))
        return dx, dz, None, None


def product(x, y, kind):
    x, y = torch.broadcast_tensors(x, y)
    return SparseProduct.apply(x, y, kind, (0, 1, 2))


@lru_cache(None)
def linear_groups(device, dtype):
    from gatr.primitives.linear import _compute_pin_equi_linear_basis

    groups = []
    for matrix in _compute_pin_equi_linear_basis(torch.device("cpu"), dtype):
        output, source = matrix.nonzero(as_tuple=True)
        groups.append((output.tolist(), source.to(device), matrix[output[0], source[0]].to(device)))
    return groups


def structured_linear(x, coeffs):
    components = [None] * 16
    for i, (output, source, factor) in enumerate(linear_groups(x.device, x.dtype)):
        inputs = x.index_select(-1, source).transpose(-1, -2)
        weights = coeffs[..., i] * factor
        result = torch.nn.functional.linear(inputs, weights)
        for component, term in zip(output, result.unbind(-2)):
            prev = components[component]
            components[component] = term if prev is None else prev + term
    return torch.stack(components, dim=-1)
