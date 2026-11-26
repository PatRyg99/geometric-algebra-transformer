"""Fuse the pointwise parts of normalization backward while preserving the reduction."""
import torch
import triton
import triton.language as tl


@triton.jit
def _divide_backward(x, denom, grad, grad_x, grad_d, n:tl.constexpr,
                     row:tl.constexpr, block:tl.constexpr):
    ix=tl.program_id(0)*block+tl.arange(0,block)
    mask=ix<n
    d=tl.load(denom+ix//row,mask,1.)
    a=tl.load(x+ix,mask,0.)
    g=tl.load(grad+ix,mask,0.)
    dx=tl.div_rn(g,d)
    dd=(-g)*tl.div_rn(tl.div_rn(a,d),d)
    tl.store(grad_x+ix,dx,mask)
    tl.store(grad_d+ix,dd,mask)


class Divide(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, denominator):
        ctx.save_for_backward(x, denominator)
        return x / denominator

    @staticmethod
    def backward(ctx, grad):
        x,d=ctx.saved_tensors
        if torch.is_grad_enabled() or not (x.is_contiguous() and grad.is_contiguous()):
            return grad / d, (-grad*((x/d)/d)).sum_to_size(d.shape)
        dx=torch.empty_like(x)
        partial=torch.empty_like(x)
        row=x.shape[-2]*x.shape[-1]
        _divide_backward[(triton.cdiv(x.numel(),256),)](
            x,d,grad,dx,partial,x.numel(),row,256,enable_fp_fusion=False
        )
        return dx,partial.sum_to_size(d.shape)


def integrate(stack):
    from unittest.mock import patch
    from gatr.primitives import normalization as n
    from gatr.layers import layer_norm as lyr
    import gatr.primitives as primitives

    original=n.equi_layer_norm

    def norm(x,channel_dim=-2,gain=1.0,epsilon=.01):
        if (not x.is_cuda or x.dtype!=torch.float32 or x.ndim<2 or not x.numel()
            or channel_dim not in (-2,x.ndim-2) or not torch.is_grad_enabled() or not x.requires_grad
            or torch.is_autocast_enabled() or torch.compiler.is_compiling()
            or torch._C._are_functorch_transforms_active()):
            return original(x,channel_dim,gain,epsilon)
        squared=n.inner_product(x,x).mean(dim=channel_dim,keepdim=True)
        d=squared.clamp_min(epsilon).sqrt()
        return Divide.apply(gain*x,d)

    for module in (n,lyr,primitives):
        stack.enter_context(patch.object(module,"equi_layer_norm",norm))


def explicit_norm(x, channel_dim=-2, gain=1.0, epsilon=.01):
    from gatr.primitives.invariants import _inner_product_indices

    selector = _inner_product_indices(x.device)
    a = x[..., selector]
    b = a if not (torch.is_grad_enabled() and x.requires_grad) else x[..., selector]
    # Match einsum's matrix sizes and the independent two input gradients.
    dots = torch.bmm(a.reshape(-1, 1, 8), b.reshape(-1, 8, 1))
    norms = dots.reshape(*x.shape[:-1], 1)
    squared = torch.mean(norms, dim=channel_dim, keepdim=True)
    return gain * x / torch.sqrt(torch.clamp(squared, epsilon))


def integrate_explicit(stack, identity_gain=False):
    from unittest.mock import patch

    import gatr.primitives as primitives
    from gatr.layers import layer_norm as layer
    from gatr.primitives import normalization

    original = normalization.equi_layer_norm

    def norm(x, channel_dim=-2, gain=1.0, epsilon=.01):
        if (
            x.is_cuda and x.dtype == torch.float32 and x.ndim >= 2 and x.shape[-1] == 16
            and x.numel() and not torch.is_autocast_enabled() and not torch.compiler.is_compiling()
            and not torch._C._are_functorch_transforms_active()
        ):
            if identity_gain and type(gain) is float and gain == 1.0:
                squared = torch.mean(normalization.inner_product(x, x), dim=channel_dim, keepdim=True)
                return x / torch.sqrt(torch.clamp(squared, epsilon))
            return explicit_norm(x, channel_dim, gain, epsilon)
        return original(x, channel_dim, gain, epsilon)

    for module in (normalization, layer, primitives):
        stack.enter_context(patch.object(module, "equi_layer_norm", norm))


@triton.jit
def _clamp_sqrt(norms, result, count: tl.constexpr, epsilon: tl.constexpr, block: tl.constexpr):
    ix = tl.program_id(0) * block + tl.arange(0, block)
    value = tl.load(norms + ix, ix < count, 0.0)
    clipped = tl.where(value < epsilon, epsilon, value)
    tl.store(result + ix, tl.sqrt_rn(clipped), ix < count)


@triton.jit
def _clamp_sqrt_backward(norms, root, upstream, result, count: tl.constexpr,
                         epsilon: tl.constexpr, block: tl.constexpr):
    ix = tl.program_id(0) * block + tl.arange(0, block)
    active = ix < count
    value = tl.load(norms + ix, active, 0.0)
    d = tl.load(root + ix, active, 1.0)
    grad = tl.load(upstream + ix, active, 0.0)
    derivative = tl.div_rn(grad, 2.0 * d)
    tl.store(result + ix, tl.where(value >= epsilon, derivative, 0.0), active)


class ClampSqrt(torch.autograd.Function):
    @staticmethod
    def forward(ctx, norms, epsilon):
        y = torch.empty_like(norms)
        count = norms.numel()
        _clamp_sqrt[(triton.cdiv(count, 128),)](norms, y, count, epsilon, 128)
        ctx.save_for_backward(norms, y)
        ctx.epsilon = epsilon
        return y

    @staticmethod
    def backward(ctx, grad):
        norms, y = ctx.saved_tensors
        if torch.is_grad_enabled():
            y = torch.sqrt(torch.clamp(norms, ctx.epsilon))
            return torch.where(norms >= ctx.epsilon, grad / (2.0 * y), 0.0), None
        if not grad.is_contiguous():
            return torch.where(norms >= ctx.epsilon, grad / (2.0 * y), 0.0), None
        result = torch.empty_like(norms)
        count = norms.numel()
        _clamp_sqrt_backward[(triton.cdiv(count, 128),)](
            norms, y, grad, result, count, ctx.epsilon, 128, enable_fp_fusion=False
        )
        return result, None


def clamp_norm(x, channel_dim=-2, gain=1.0, epsilon=0.01):
    from gatr.primitives.normalization import inner_product

    squared = torch.mean(inner_product(x, x), dim=channel_dim, keepdim=True)
    return gain * x / ClampSqrt.apply(squared, epsilon)


def integrate_clamp(stack):
    from unittest.mock import patch

    import gatr.primitives as primitives
    from gatr.layers import layer_norm as layers
    from gatr.primitives import normalization

    original = normalization.equi_layer_norm

    def norm(x, channel_dim=-2, gain=1.0, epsilon=0.01):
        if (
            x.is_cuda and x.dtype == torch.float32 and x.ndim >= 2 and x.shape[-1] == 16
            and x.numel() and type(epsilon) is float and not torch.is_autocast_enabled()
            and not torch.compiler.is_compiling() and not torch._C._are_functorch_transforms_active()
        ):
            return clamp_norm(x, channel_dim, gain, epsilon)
        return original(x, channel_dim, gain, epsilon)

    for module in (normalization, layers, primitives):
        stack.enter_context(patch.object(module, "equi_layer_norm", norm))
