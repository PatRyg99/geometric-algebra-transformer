"""Projection experiments with the native GATr epsilons, coefficient bases and output layout."""
from contextlib import ExitStack
from functools import lru_cache
import importlib
import math
from unittest.mock import patch

import torch
import torch.nn.functional as F

def bmm_weight(coeffs, basis):
    out_c, in_c, n = coeffs.shape
    weight = torch.bmm(coeffs.reshape(1, out_c * in_c, n), basis.reshape(1, n, 256))
    # Reduction over input blade, then input channel. Preserve the native einsum ordering.
    return weight.reshape(out_c, in_c, 16, 16).permute(3, 1, 0, 2).reshape(1, 16 * in_c, 16 * out_c)


def dense_activation(x, weight):
    tokens = math.prod(x.shape[:-2])
    return torch.bmm(x.transpose(-1, -2).reshape(1, tokens, x.shape[-2] * 16), weight)


@lru_cache(None)
def basis_tables(device, dtype):
    from gatr.primitives.linear import _compute_pin_equi_linear_basis
    basis = _compute_pin_equi_linear_basis(torch.device("cpu"), dtype)
    index = basis.argmax(0)
    scale = basis.amax(0)
    dest = []
    for blade in range(16):
        incoming = torch.where((scale[blade] > 0) & (torch.arange(16) != blade))[0]
        dest.append(int(incoming.item()) if len(incoming) else blade)
    extra = torch.tensor(dest)
    diagonal = torch.arange(16)
    return (index.to(device), scale.to(device), extra.to(device), index[diagonal, diagonal].to(device),
            scale[diagonal, diagonal].to(device), index[diagonal, extra].to(device),
            (scale[diagonal, extra] * (diagonal != extra)).to(device))


class PackWeight(torch.autograd.Function):
    """Replace the weight-expansion bmm and reorder in the forward direction."""
    @staticmethod
    def forward(ctx, coeffs, basis, ordered):
        from projection_pack import pack_weight
        ctx.save_for_backward(basis)
        ctx.shape = coeffs.shape
        table, scale, *_ = basis_tables(coeffs.device, coeffs.dtype)
        return pack_weight(coeffs, table, scale, ordered)

    @staticmethod
    def backward(ctx, grad):
        basis, = ctx.saved_tensors
        o, i, n = ctx.shape
        dense = grad.reshape(16,i,o,16).permute(2,1,3,0).reshape(1,o*i,256)
        adjoint = torch.bmm(dense, basis.reshape(1,n,256).transpose(1,2))
        return adjoint.reshape(ctx.shape), None, None


def compact(x, coeffs):
    """Pack the diagonal and at most one off-diagonal term into a batched GEMM."""
    _, _, extra, diag_coeff, diag_scale, extra_coeff, extra_scale = basis_tables(x.device,x.dtype)
    out_c, in_c, _ = coeffs.shape
    tokens = math.prod(x.shape[:-2])
    blades = x.reshape(tokens, in_c, 16).permute(2,0,1)
    activations = torch.cat((blades, blades.index_select(0, extra)), dim=-1)
    by_basis = coeffs.permute(2,1,0)
    weights = torch.cat((by_basis.index_select(0,diag_coeff) * diag_scale[:,None,None],
                         by_basis.index_select(0,extra_coeff) * extra_scale[:,None,None]), dim=1)
    y = torch.bmm(activations, weights).permute(1,2,0).contiguous()
    return y.reshape(*x.shape[:-2],out_c,16)


def can_use(x, coeffs):
    return (x.ndim >= 2 and coeffs.ndim == 3 and x.shape[-1] == 16 and coeffs.shape[-1] == 9
            and x.shape[-2] == coeffs.shape[1] and x.is_cuda and x.dtype == coeffs.dtype
            and x.dtype == torch.float32 and not torch.is_autocast_enabled()
            and x.shape[-2] > 1 and coeffs.shape[0] > 0 and x.numel() != 0)


def make_primitive(mode):
    from gatr.primitives import linear
    original = linear.equi_linear

    def run(x, coeffs):
        if not can_use(x, coeffs):
            return original(x, coeffs)
        basis = linear._compute_pin_equi_linear_basis(x.device,x.dtype)
        if mode == "compact":
            return compact(x,coeffs)
        weight = (PackWeight.apply(coeffs,basis,mode=="ordered_pack") if mode in ("pack","ordered_pack")
                  else bmm_weight(coeffs,basis))
        return dense_activation(x,weight).reshape(*x.shape[:-2], coeffs.shape[0], 16)

    return torch.compile(run,fullgraph=True,dynamic=False) if mode=="compile" else run


class AddScalar(torch.autograd.Function):
    """Add to the fresh bmm output and pass its dense cotangent straight through."""
    @staticmethod
    def forward(ctx, fresh, shift):
        ctx.mark_dirty(fresh)
        fresh[...,::16].add_(shift)
        return fresh

    @staticmethod
    def backward(ctx, grad):
        return grad, grad[...,::16].contiguous()


def project(layer, x, s, weight, fallback, mode):
    from gatr.primitives import linear
    if s is None or layer.s2mvs is None or layer.bias is not None or not can_use(x,weight):
        return fallback()
    if mode in ("inject","adjoint"):
        basis=linear._compute_pin_equi_linear_basis(x.device,x.dtype)
        if mode=="adjoint":
            mv = DenseAdjoint.apply(x,weight,basis,layer.s2mvs(s))
        else:
            packed = dense_activation(x,bmm_weight(weight,basis))
            shift = layer.s2mvs(s).reshape(1,math.prod(x.shape[:-2]),weight.shape[0])
            mv = AddScalar.apply(packed,shift).reshape(*x.shape[:-2],weight.shape[0],16)
        ys = layer.mvs2s(x[...,0]) if layer.mvs2s is not None else None
        if layer.s2s is not None:
            ys=ys+layer.s2s(s)
        return mv,ys

    if layer.s2s is None or layer.mvs2s is None:
        return fallback()
    # Fuse the two projections of the auxiliary scalar stream. Add its existing bias separately.
    size = layer.s2mvs.out_features
    sy = F.linear(s, torch.cat((layer.s2mvs.weight,layer.s2s.weight),dim=0))
    shift, ss = sy.split((size,layer.s2s.out_features),dim=-1)
    if layer.s2mvs.bias is not None:
        shift = shift + layer.s2mvs.bias
    mv = linear.equi_linear(x,weight)
    mv[...,0] += shift
    return mv, layer.mvs2s(x[...,0]) + ss


def make_layer_call(layer, x, s, mode):
    if mode in ("inject","scalar","adjoint"):
        return lambda: project(layer,x,s,layer.weight,lambda: layer(x,s),mode)
    primitive = make_primitive(mode)

    def call():
        mv = primitive(x,layer.weight)
        mv[...,0] += layer.s2mvs(s)
        return mv, layer.mvs2s(x[...,0]) + layer.s2s(s)

    return call


def instrument(stack: ExitStack, mode):
    """Swap the experiment in at the same primitive or layer call sites as the local model."""
    if mode in ("baseline","upt"):
        return
    from gatr.primitives import linear
    from gatr.layers import linear as layers
    from src.vascul_aid.models.nn.geometric_algebra import equilinear as downstream
    original_upstream = layers.EquiLinear.forward
    original_downstream = downstream.EquiLinear._forward_with_weight

    if mode in ("explicit","pack","ordered_pack","compact","compile"):
        primitive = make_primitive(mode)
        for module in (linear, layers, downstream, importlib.import_module("gatr.primitives")):
            stack.enter_context(patch.object(module,"equi_linear",primitive))
        return
    if mode not in ("inject","scalar","adjoint"):
        raise ValueError(mode)

    def upstream(layer,x,scalars=None):
        return project(layer,x,scalars,layer.weight, lambda: original_upstream(layer,x,scalars),mode)

    def local(layer,multivectors,scalars=None,weight=None):
        w = layer.weight if weight is None else weight
        return project(layer,multivectors,scalars,w,lambda: original_downstream(layer,multivectors,scalars,weight),mode)

    stack.enter_context(patch.object(layers.EquiLinear,"forward",upstream))
    stack.enter_context(patch.object(downstream.EquiLinear,"_forward_with_weight",local))


class DenseAdjoint(torch.autograd.Function):
    """Keep the exact dense GEMMs while avoiding the eager view/clone backward graph."""

    @staticmethod
    def forward(ctx, x, coeffs, basis, correction):
        tokens = math.prod(x.shape[:-2])
        inputs = x.transpose(-1,-2).reshape(1,tokens,16*x.shape[-2])
        weights = bmm_weight(coeffs,basis)
        y = torch.bmm(inputs,weights)
        if correction is not None:
            y[...,::16].add_(correction.reshape(1,tokens,coeffs.shape[0]))
        ctx.save_for_backward(x,coeffs,basis,inputs,weights)
        ctx.has_correction = correction is not None
        return y.reshape(*x.shape[:-2],coeffs.shape[0],16)

    @staticmethod
    def backward(ctx, incoming):
        x, coeffs, basis, inputs, weights = ctx.saved_tensors
        o, i, a = coeffs.shape
        tokens = inputs.shape[1]
        g = incoming.reshape(1,tokens,o*16)
        # Packing in forward is opaque to autograd. Rebuild it for gradgrad only.
        if torch.is_grad_enabled():
            inputs = x.transpose(-1,-2).reshape(1,tokens,i*16)
            weights = bmm_weight(coeffs,basis)
        dx = dw = ds = None
        if ctx.needs_input_grad[0]:
            dx = torch.bmm(g,weights.transpose(1,2)).reshape(*x.shape[:-2],16,i).transpose(-1,-2)
        if ctx.needs_input_grad[1]:
            grad_w = torch.bmm(inputs.transpose(1,2),g)
            expanded = grad_w.reshape(16,i,o,16).permute(2,1,3,0).reshape(1,o*i,256)
            dw = torch.bmm(expanded,basis.reshape(1,a,256).transpose(1,2)).reshape(o,i,a)
        if ctx.has_correction and ctx.needs_input_grad[3]:
            ds = g[...,::16].contiguous().reshape(*x.shape[:-2],o)
        return dx,dw,None,ds
