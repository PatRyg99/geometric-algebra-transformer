"""CUDA projection packing probe, preserving the stock activation and adjoint GEMMs."""
import math

import torch
import triton
import triton.language as tl

from projection_candidates import basis_tables, bmm_weight


@triton.jit
def _pack_coefficients(coeffs, selector, factors, output, n_in: tl.constexpr, n_out: tl.constexpr,
                       block: tl.constexpr):
    idx = tl.program_id(0) * block + tl.arange(0, block)
    valid = idx < n_in * n_out * 256
    input_blade = idx // (n_in * n_out * 16)
    input_channel = idx // (n_out * 16) % n_in
    output_channel = idx // 16 % n_out
    output_blade = idx % 16
    blade_pair = output_blade * 16 + input_blade
    basis_id = tl.load(selector + blade_pair, valid, 0).to(tl.int32)
    scale = tl.load(factors + blade_pair, valid, 0.)
    base = (output_channel * n_in + input_channel) * 9
    # The dense basis has at most one nonzero entry for each blade pair.
    # Retain every FMA so signed zeros and nonfinite coefficients are exercised.
    acc = tl.full((block,), 0., tl.float32)
    for k in tl.static_range(9):
        value = tl.load(coeffs + base + k, valid, 0.)
        acc = tl.fma(value, tl.where(basis_id == k, scale, 0.), acc)
    tl.store(output + idx, acc, valid)


def pack_weight(coeffs):
    o, i, _ = coeffs.shape
    selector, factors, *_ = basis_tables(coeffs.device, coeffs.dtype)
    result = torch.empty((1, 16 * i, 16 * o), device=coeffs.device, dtype=coeffs.dtype)
    _pack_coefficients[(triton.cdiv(result.numel(), 128),)](
        coeffs.contiguous(), selector, factors, result, i, o, 128, enable_fp_fusion=False
    )
    return result


class PackedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, coeffs, basis):
        i, o = x.shape[-2], coeffs.shape[0]
        inputs = x.transpose(-1, -2).reshape(1, math.prod(x.shape[:-2]), 16 * i)
        weights = pack_weight(coeffs)
        ctx.save_for_backward(x, coeffs, basis, inputs, weights)
        return torch.bmm(inputs, weights)

    @staticmethod
    def backward(ctx, grad):
        x, coeffs, basis, inputs, weights = ctx.saved_tensors
        o, i, a = coeffs.shape
        if torch.is_grad_enabled():
            inputs = x.transpose(-1, -2).reshape_as(inputs)
            weights = bmm_weight(coeffs, basis)
        dx = dw = None
        if ctx.needs_input_grad[0]:
            dx = torch.bmm(grad, weights.transpose(1, 2))
            dx = dx.reshape(*x.shape[:-2], 16, i).transpose(-1, -2)
        if ctx.needs_input_grad[1]:
            dpacked = torch.bmm(inputs.transpose(1, 2), grad)
            expanded = dpacked.reshape(16, i, o, 16).permute(2, 1, 3, 0).reshape(1, o*i, 256)
            dw = torch.bmm(expanded, basis.reshape(1, a, 256).transpose(1, 2)).reshape_as(coeffs)
        return dx, dw, None


def integrate(stack):
    from unittest.mock import patch
    from gatr.layers import linear as layers
    from gatr.primitives import linear

    original = linear._packed_projection

    def packed(x, coeffs):
        if not (x.is_cuda and x.dtype == coeffs.dtype == torch.float32 and coeffs.is_contiguous()):
            return original(x, coeffs)
        basis = linear._compute_pin_equi_linear_basis(x.device, x.dtype)
        return PackedLinear.apply(x, coeffs, basis)

    stack.enter_context(patch.object(linear, "_packed_projection", packed))
    stack.enter_context(patch.object(layers, "_packed_projection", packed))
