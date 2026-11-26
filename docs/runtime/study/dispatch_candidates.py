"""Candidate contractions and uniform-sequence attention layouts."""
import math

import torch


def contract(basis, x, y, output_first=True):
    """Keep the outer product and GEMM reduction order used by the cached einsum."""
    n = x.shape[-1]
    outer = x.unsqueeze(-1) * y.unsqueeze(-2)
    leading = outer.shape[:-2]
    if output_first:
        packed_basis = basis.reshape(1, basis.shape[0], n*n)
    else:
        packed_basis = basis.permute(2, 0, 1).reshape(1, basis.shape[-1], n*n)
    packed_outer = outer.reshape(-1, n*n).transpose(0, 1).unsqueeze(0)
    result = torch.bmm(packed_basis, packed_outer)
    return result.reshape(result.shape[1], *leading).movedim(0, -1)


def integrate(stack, which):
    from unittest.mock import patch
    from gatr.primitives import attention, bilinear
    import importlib
    dual = importlib.import_module("gatr.primitives.dual")
    from gatr.utils import einsum

    if which == "distance_path":
        original = attention.gatr_einsum

        def static_path(equation, *operands):
            if (
                equation == "xyz,...x,...y->...z"
                and operands[0].shape == (4, 4, 5)
                and not torch.compiler.is_compiling()
                and einsum._gatr_einsum is einsum._cached_einsum
            ):
                return einsum._einsum_with_path(equation, *operands, path=[1, 2, 0, 1])
            return original(equation, *operands)

        stack.enter_context(patch.object(attention, "gatr_einsum", static_path))
    if which in ("distance_bmm", "all_bmm"):
        original = attention._build_dist_vec

        def distance(tri, basis, normalizer):
            if torch.compiler.is_compiling() or torch.is_autocast_enabled():
                return original(tri, basis, normalizer)
            normalized = tri * normalizer(attention._select_components(tri, [3]))
            return contract(basis, normalized, normalized, False)

        stack.enter_context(patch.object(attention, "_build_dist_vec", distance))

    if which in ("products_bmm", "all_bmm"):
        original = einsum.gatr_einsum

        def product(equation, *operands):
            if equation.replace(" ", "") != "ijk,...j,...k->...i":
                return original(equation, *operands)
            basis, x, y = operands
            shapes = tuple(t.shape for t in operands)
            if (
                torch.compiler.is_compiling() or torch.is_autocast_enabled()
                or einsum._get_cached_path_for_equation_and_shapes(equation, shapes) != [1, 2, 0, 1]
            ):
                return original(equation, *operands)
            return contract(basis, x, y)
        for module in (bilinear, dual):
            stack.enter_context(patch.object(module, "gatr_einsum", product))

    if which in ("inner_bmm", "all_bmm"):
        from gatr.primitives import invariants
        original = invariants.torch.einsum

        def inner(eq, *tensors):
            if eq != "... i, ... i -> ...":
                return original(eq, *tensors)
            a, b = torch.broadcast_tensors(*tensors)
            n = a.shape[-1]
            return torch.bmm(a.reshape(-1,1,n), b.reshape(-1,n,1)).reshape(a.shape[:-1])

        # Study-only operator patch. The eventual implementation belongs in inner_product.
        stack.enter_context(patch.object(invariants.torch, "einsum", inner))


def uniform_attention(query, key, value, mask, mode):
    """Use explicit uniform blocks without connecting tokens from separate sequences."""
    from xformers.ops import memory_efficient_attention
    from xformers.ops.fmha import BlockDiagonalMask

    if type(mask) is not BlockDiagonalMask:
        raise ValueError("requires an unmodified block-diagonal mask")
    qlengths = [b-a for a,b in zip(mask.q_seqinfo.seqstart_py,mask.q_seqinfo.seqstart_py[1:])]
    klengths = [b-a for a,b in zip(mask.k_seqinfo.seqstart_py,mask.k_seqinfo.seqstart_py[1:])]
    if len(set(qlengths)) != 1 or len(set(klengths)) != 1 or len(qlengths) != len(klengths):
        raise ValueError("requires uniform lengths")
    batch = len(qlengths)
    q,k,v = [t.transpose(1,2).contiguous() for t in (query,key,value)]
    q=q.reshape(batch, qlengths[0], *q.shape[-2:])
    k=k.reshape(batch, klengths[0], *k.shape[-2:])
    v=v.reshape(batch, klengths[0], *v.shape[-2:])
    if mode == "xformers_uniform":
        result = memory_efficient_attention(q,k,v)
    else:
        from torch.nn.attention import sdpa_kernel,SDPBackend
        from contextlib import nullcontext
        context = sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION) if mode=="sdpa_efficient" else nullcontext()
        with context:
            result = torch.nn.functional.scaled_dot_product_attention(
                q.transpose(1,2), k.transpose(1,2), v.transpose(1,2)
            ).transpose(1,2)
    return result.reshape(1,-1,*result.shape[-2:]).transpose(1,2)


def integrate_dispatch(stack, mode):
    from unittest.mock import patch
    from gatr.primitives import attention
    from xformers.ops.fmha import BlockDiagonalMask
    native=attention.scaled_dot_product_attention

    def dispatch(q,k,v,attn_mask=None):
        if type(attn_mask) is BlockDiagonalMask and q.shape==k.shape==v.shape and q.shape[0]==1:
            try:
                return uniform_attention(q,k,v,attn_mask,mode)
            except ValueError:
                pass
        return native(q,k,v,attn_mask)
    stack.enter_context(patch.object(attention,"scaled_dot_product_attention",dispatch))
