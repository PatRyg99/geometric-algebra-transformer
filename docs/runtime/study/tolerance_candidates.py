"""Revisit the earlier candidates under the accepted FP32 tolerances."""
from contextlib import ExitStack
import importlib
import importlib.util
import math
from pathlib import Path
from unittest.mock import patch

import torch

_COMPILED = {}
_KINGDON_PRODUCT = None
_KINGDON_GENERATED = None

FLASH_SOURCE = Path("/tmp/gatr-width-study-WhgZ0Ekt/flash-source/gatr/primitives/ops.py")


def flash_module():
    spec = importlib.util.spec_from_file_location("gatr_flash_experiment", FLASH_SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def primitive_modules(name):
    return [
        importlib.import_module("gatr.primitives." + name),
        importlib.import_module("gatr.primitives"),
        importlib.import_module("gatr.layers.mlp.geometric_bilinears"),
    ]


def patch_layer(stack, primitive):
    from gatr.layers import linear as layer
    from src.vascul_aid.models.nn.geometric_algebra import equilinear as local
    from gatr.interface import embed_scalar

    def forward(self, x, scalars, weight):
        mv = primitive(x, weight)
        if self.bias is not None:
            mv = mv + embed_scalar(self.bias)
        if self.s2mvs is not None and scalars is not None:
            mv[..., 0] += self.s2mvs(scalars)
        scalar = None
        if self.mvs2s is not None:
            scalar = self.mvs2s(x[..., 0])
            if self.s2s is not None and scalars is not None:
                scalar = scalar + self.s2s(scalars)
        return mv, scalar

    stack.enter_context(patch.object(layer.EquiLinear, "_forward_with_weight", forward))
    stack.enter_context(patch.object(local, "_GATR_FORWARD_WITH_WEIGHT", forward))


def activate(stack: ExitStack, variant, model=None):
    if variant in ("flash_release", "flash_aos", "norm_release", "scalar_release", "sdpa_release", "views"):
        from gatr.utils import fused_cuda
        name={"flash_release":"flash","flash_aos":"flash_aos","norm_release":"norm_fused","scalar_release":"scalar_joint","sdpa_release":"sdpa","views":"views"}[variant]
        stack.enter_context(patch.object(fused_cuda,"_REQUESTED",fused_cuda._REQUESTED | {name}))
        return
    if variant == "native":
        from tolerance_native import integrate
        integrate(stack)
        return
    if variant in ("baseline", "release", "aa"):
        return
    if "+" in variant:
        for part in variant.split("+"):
            activate(stack, part, model)
        return

    if variant == "kingdon_generated":
        import sys
        global _KINGDON_GENERATED
        if _KINGDON_GENERATED is None:
            sys.path.append("/tmp/kingdon-review-pjGqevsT/env/lib/python3.11/site-packages")
            from kingdon import Algebra
            algebra=Algebra(3,0,1)
            example=algebra.multivector(values=[1.]*16)
            generated=algebra.gp[example,example].func
            def operation(x,y):
                return torch.stack(tuple(generated(tuple(x.movedim(-1,0)),tuple(y.movedim(-1,0)))),-1)
            _KINGDON_GENERATED=operation
        if variant not in _COMPILED:
            _COMPILED[variant]=torch.compile(_KINGDON_GENERATED,fullgraph=True,dynamic=False)
        function=_COMPILED[variant]
        for module in primitive_modules("bilinear"):
            stack.enter_context(patch.object(module,"geometric_product",function))
        return
    if variant == "sdpa_blocks":
        from gatr.primitives import attention
        from xformers.ops.fmha import BlockDiagonalMask
        original=attention.scaled_dot_product_attention
        def dispatch(q,k,v,attn_mask=None):
            if type(attn_mask) is not BlockDiagonalMask or q.shape[0]!=1:
                return original(q,k,v,attn_mask)
            qstarts=attn_mask.q_seqinfo.seqstart_py
            kstarts=attn_mask.k_seqinfo.seqstart_py
            outputs=[
                torch.nn.functional.scaled_dot_product_attention(
                    q[...,a:b,:],k[...,c:d,:],v[...,c:d,:])
                for a,b,c,d in zip(qstarts,qstarts[1:],kstarts,kstarts[1:])
            ]
            return torch.cat(outputs,dim=-2)
        stack.enter_context(patch.object(attention,"scaled_dot_product_attention",dispatch))
        return
    if variant in ("kingdon","kingdon_compile"):
        import sys
        global _KINGDON_PRODUCT
        if _KINGDON_PRODUCT is None:
            sys.path.append("/tmp/kingdon-review-pjGqevsT/env/lib/python3.11/site-packages")
            from kingdon import Algebra
            algebra=Algebra(3,0,1)
            def operation(x,y):
                a=algebra.multivector(values=x.movedim(-1,0))
                b=algebra.multivector(values=y.movedim(-1,0))
                return torch.stack(tuple((a*b).values()),-1)
            _KINGDON_PRODUCT=operation
        function=_KINGDON_PRODUCT
        if variant=="kingdon_compile":
            if variant not in _COMPILED:
                _COMPILED[variant]=torch.compile(function,fullgraph=False,dynamic=False)
            function=_COMPILED[variant]
        from gatr.primitives import bilinear
        original=bilinear.geometric_product
        def product(x,y):
            if x.is_cuda and x.dtype==y.dtype==torch.float32:
                return function(x,y)
            return original(x,y)
        for module in primitive_modules("bilinear"):
            stack.enter_context(patch.object(module,"geometric_product",product))
        return
    if variant == "flash":
        from gatr.primitives import bilinear
        original = bilinear.geometric_product
        ops = flash_module()

        def flash(x, y):
            if (
                x.is_cuda and x.dtype == y.dtype == torch.float32 and x.shape == y.shape
                and x.ndim >= 2 and x.shape[-1] == 16 and x.numel()
            ):
                a, b = (t.reshape(-1, t.shape[-2], 16).movedim(2, 0).contiguous() for t in (x, y))
                return ops.geometric_product(a, b).movedim(0, 2).reshape_as(x)
            return original(x, y)

        for module in primitive_modules("bilinear"):
            stack.enter_context(patch.object(module, "geometric_product", flash))
        return
    if variant in ("sparse_gp", "sparse_all"):
        from candidates import product
        from gatr.primitives import bilinear
        dual = importlib.import_module("gatr.primitives.dual")
        old_gp, old_outer, old_join = bilinear.geometric_product, bilinear.outer_product, dual.equivariant_join

        def eligible(x, y):
            return x.is_cuda and x.dtype == y.dtype == torch.float32 and x.shape[-1] == y.shape[-1] == 16

        def gp(x, y):
            return product(x, y, "gp") if eligible(x, y) else old_gp(x, y)

        for module in primitive_modules("bilinear"):
            stack.enter_context(patch.object(module, "geometric_product", gp))
        if variant == "sparse_all":
            def outer(x, y):
                return product(x, y, "outer") if eligible(x, y) else old_outer(x, y)
            def join(x, y, reference):
                return product(x, y, "join") * reference[..., [14]] if eligible(x, y) else old_join(x, y, reference)
            for module in (bilinear, importlib.import_module("gatr.primitives"), dual):
                stack.enter_context(patch.object(module, "outer_product", outer))
            for module in (dual, importlib.import_module("gatr.primitives"), importlib.import_module("gatr.layers.mlp.geometric_bilinears")):
                stack.enter_context(patch.object(module, "equivariant_join", join))
        return
    if variant in ("compact", "structured", "linear_compile"):
        from projection_candidates import compact, can_use
        from candidates import structured_linear
        from gatr.primitives.linear import equi_linear
        operation = compact if variant == "compact" else structured_linear

        def primitive(x, weight):
            return operation(x, weight) if can_use(x, weight) else equi_linear(x, weight)

        if variant == "linear_compile":
            from projection_candidates import make_primitive
            primitive = make_primitive("compile")
        patch_layer(stack, primitive)
        return
    if variant == "scalar_joint":
        from tolerance_scalar import integrate
        integrate(stack)
        return
    if variant in ("scalar", "adjoint"):
        from projection_candidates import instrument
        instrument(stack, variant)
        return
    if variant == "pack":
        from kernel_linear import integrate
        integrate(stack)
        return
    if variant == "grouped":
        from projection_fusion import group_key_value
        group_key_value(stack, model)
        return
    if variant in ("norm_divide", "norm_clamp", "norm_bmm"):
        from kernel_norm import integrate, integrate_clamp, integrate_explicit
        {"norm_divide": integrate, "norm_clamp": integrate_clamp, "norm_bmm": integrate_explicit}[variant](stack)
        return
    if variant == "norm_fused":
        from tolerance_norm import integrate
        integrate(stack)
        return
    if variant in ("einsum_bmm", "distance_path"):
        from dispatch_candidates import integrate
        integrate(stack, "all_bmm" if variant == "einsum_bmm" else variant)
        return
    if variant == "sdpa":
        from gatr.utils import fused_cuda
        stack.enter_context(patch.object(fused_cuda, "_REQUESTED", fused_cuda._REQUESTED | {"sdpa"}))
        return
    if variant == "prepared":
        from gatr.primitives.linear import prepared_equi_linear
        stack.enter_context(prepared_equi_linear(model.eval()))
        return
    if variant == "routing":
        from tolerance_routing import integrate
        integrate(stack)
        return
    if variant == "distance":
        from tolerance_distance import integrate
        integrate(stack)
        return
    if variant.endswith("_graphs"):
        previous=torch.are_deterministic_algorithms_enabled()
        stack.callback(torch.use_deterministic_algorithms,previous)
        torch.use_deterministic_algorithms(False)
    if variant == "graph_release":
        from gatr.utils import fused_cuda
        stack.enter_context(patch.object(fused_cuda,"_REQUESTED",fused_cuda._REQUESTED | {"mlp_graph"}))
        previous=torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(False)
        stack.callback(torch.use_deterministic_algorithms,previous)
        return
    if variant == "manual_graphs":
        from tolerance_graphs import integrate
        integrate(stack,model)
        return
    if variant == "compile_mlp_uncached":
        from gatr.utils import einsum
        stack.enter_context(patch.object(einsum,"_gatr_einsum",torch.einsum))
        stack.enter_context(patch.object(einsum,"_gatr_einsum_with_path",einsum._einsum_with_path_ignored))
        stack.enter_context(patch.object(torch._dynamo.config,"cache_size_limit",512))
        for module in model.modules():
            if type(module).__name__ in ("GeoMLP","GeometricMLP"):
                key=(module,variant)
                if key not in _COMPILED:
                    _COMPILED[key]=torch.compile(module.forward,fullgraph=True,dynamic=False)
                stack.enter_context(patch.object(module,"forward",_COMPILED[key]))
        return
    if variant in ("compile_norm","compile_norm_graphs"):
        from gatr.layers import layer_norm
        from gatr.primitives import normalization
        original=normalization.equi_layer_norm
        key=(original,variant)
        if key not in _COMPILED:
            _COMPILED[key]=torch.compile(
                original,fullgraph=True,dynamic=False,
                mode="reduce-overhead" if variant.endswith("graphs") else "default"
            )
        function=_COMPILED[key]
        for module in (normalization, layer_norm, importlib.import_module("gatr.primitives")):
            stack.enter_context(patch.object(module, "equi_layer_norm", function))
        return
    if variant in ("compile_mlp","compile_mlp_graphs"):
        for module in model.modules():
            if type(module).__name__ in ("GeoMLP", "GeometricMLP"):
                key=(module,variant)
                if key not in _COMPILED:
                    _COMPILED[key]=torch.compile(
                        module.forward,fullgraph=False,dynamic=False,
                        mode="reduce-overhead" if variant.endswith("graphs") else "default"
                    )
                stack.enter_context(patch.object(module,"forward",_COMPILED[key]))
        return
    raise ValueError(variant)
