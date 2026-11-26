"""Frozen-weight and grouped K/V experiments for the local AB-GATr model."""
from contextlib import ExitStack
from functools import wraps
import time
from unittest.mock import patch

import torch
import torch.nn.functional as F

from projection_candidates import bmm_weight, can_use, dense_activation


def freeze_weights(stack: ExitStack, model):
    """Prepare the reference dense layout once for each frozen projection weight."""
    from gatr.layers import linear as layers
    from gatr.primitives import linear
    from src.vascul_aid.models.nn.geometric_algebra import equilinear as downstream

    # Prepack directly from the running model without changing state_dict keys.
    matrices = {}
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    with torch.no_grad():
        for layer in model.modules():
            if not isinstance(layer, layers.EquiLinear) or layer.weight.shape[1] <= 1:
                continue
            weight = layer.weight
            basis = linear._compute_pin_equi_linear_basis(weight.device, weight.dtype)
            matrices[id(weight)] = (weight,bmm_weight(weight,basis),weight._version)
    torch.cuda.synchronize()
    preparation_ms = (time.perf_counter_ns()-start)/1e6
    original = linear.equi_linear

    def project(x, coeffs):
        entry = matrices.get(id(coeffs))
        if torch.is_grad_enabled() or entry is None or not can_use(x,coeffs):
            return original(x, coeffs)
        weight, matrix, version = entry
        if weight._version != version:
            raise RuntimeError("Prepared projection weights changed during the fixed-model experiment")
        return dense_activation(x,matrix).reshape(*x.shape[:-2], coeffs.shape[0], 16)

    for module in (linear, layers, downstream):
        stack.enter_context(patch.object(module, "equi_linear", project))
    return dict(preparation_ms=preparation_ms, resident_pack_bytes=sum(m.numel() * m.element_size() for _, m, _ in matrices.values()),
                prepared_layers=len(matrices))


def pad_inputs(weight, want):
    return torch.cat((weight, weight.new_zeros(weight.shape[0], want-weight.shape[1], *weight.shape[2:])),dim=1)


def together(left, right, inputs):
    bias = None if left.bias is None else torch.cat((left.bias,right.bias))
    weights = pad_inputs(right.weight, left.weight.shape[1])
    return F.linear(inputs,torch.cat((left.weight,weights)),bias)


def fused_key_value(k_layer, v_layer, mv, scalars):
    from gatr.primitives.linear import equi_linear

    key_n = k_layer.weight.shape[0]
    scalar_k_n = k_layer.mvs2s.out_features
    coeffs = torch.cat((k_layer.weight,pad_inputs(v_layer.weight,mv.shape[-2])))
    mvs = equi_linear(mv,coeffs)
    mvs[...,0] += together(k_layer.s2mvs,v_layer.s2mvs,scalars)
    ss = together(k_layer.mvs2s,v_layer.mvs2s,mv[...,0]) + together(k_layer.s2s,v_layer.s2s,scalars)
    k_mv,v_mv = mvs.split((key_n,v_layer.weight.shape[0]),dim=-2)
    k_s,v_s = ss.split((scalar_k_n,v_layer.mvs2s.out_features),dim=-1)
    return (k_mv,k_s),(v_mv,v_s)


def group_key_value(stack: ExitStack, model):
    """Fuse compatible key/value projections while keeping their original parameter objects."""
    from src.vascul_aid.models.nn.geometric_algebra.anchor_attention.anchor_attention import AnchorAttention
    from src.vascul_aid.models.nn.geometric_algebra.cross_attention.cross_attention import CrossAttention

    def decorate(module):
        original = module.forward
        key, value = module.k_linear, module.v_linear
        assert not key.has_lora() and not value.has_lora()
        assert key.s2mvs is not None and value.s2mvs is not None
        assert key.mvs2s is not None and value.mvs2s is not None

        @wraps(original)
        def grouped(*args, **kwargs):
            result = None

            def compute_key(mv, scalars):
                nonlocal result
                k,result = fused_key_value(key,value,mv,scalars)
                return k

            def compute_value(mv, scalars):
                assert result is not None
                return result

            with patch.object(key,"forward",compute_key), patch.object(value,"forward",compute_value):
                return original(*args,**kwargs)

        return grouped

    count=0
    for module in model.modules():
        if isinstance(module, (AnchorAttention,CrossAttention)):
            stack.enter_context(patch.object(module,"forward",decorate(module)))
            count+=1
    return dict(grouped_attention_layers=count)
