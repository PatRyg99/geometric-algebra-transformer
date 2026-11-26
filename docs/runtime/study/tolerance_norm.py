"""Fused FP32 geometric normalization with a differentiable higher-order fallback."""
import torch
import triton
import triton.language as tl


@triton.jit
def _forward(x, y, mean, denominator, C:tl.constexpr, GAIN:tl.constexpr,
             EPS:tl.constexpr, BLOCK:tl.constexpr):
    row=tl.program_id(0)
    idx=tl.arange(0,BLOCK)
    blade=idx%16
    selected=(blade==0)|(blade==2)|(blade==3)|(blade==4)|(blade==8)|(blade==9)|(blade==10)|(blade==14)
    values=tl.load(x+row*C*16+idx,idx<C*16,0.)
    square=tl.where(selected & (idx<C*16), values*values, 0.)
    average=tl.sum(square,0)/C
    clipped=tl.where(average<EPS,EPS,average)
    divisor=tl.sqrt_rn(clipped)
    result=tl.div_rn(GAIN*values,divisor)
    tl.store(y+row*C*16+idx,result,idx<C*16)
    tl.store(mean+row,average)
    tl.store(denominator+row,divisor)


@triton.jit
def _backward(x, grad, mean, denominator, result, C:tl.constexpr, GAIN:tl.constexpr,
              EPS:tl.constexpr, BLOCK:tl.constexpr):
    row=tl.program_id(0)
    idx=tl.arange(0,BLOCK)
    mask=idx<C*16
    blade=idx%16
    selected=(blade==0)|(blade==2)|(blade==3)|(blade==4)|(blade==8)|(blade==9)|(blade==10)|(blade==14)
    values=tl.load(x+row*C*16+idx,mask,0.)
    upstream=tl.load(grad+row*C*16+idx,mask,0.)
    average=tl.load(mean+row)
    d=tl.load(denominator+row)
    base=tl.div_rn(GAIN*upstream,d)
    adjoint=-tl.sum(tl.where(mask,upstream*(GAIN*values),0.),0)
    dnorm=tl.div_rn(tl.div_rn(adjoint,d*d),2.*d*C)
    dnorm=tl.where(average>=EPS,dnorm,0.)
    correction=(2.*values)*dnorm
    output=tl.where(selected,base+correction,base)
    tl.store(result+row*C*16+idx,output,mask)


def reference(x, gain, epsilon):
    from gatr.primitives.invariants import inner_product
    return gain*x/inner_product(x,x).mean(-2,keepdim=True).clamp_min(epsilon).sqrt()


class FusedNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,gain,epsilon):
        c=x.shape[-2]
        rows=x.numel()//(c*16)
        out=torch.empty_like(x)
        means=x.new_empty(rows)
        denominator=x.new_empty(rows)
        _forward[(rows,)](x,out,means,denominator,c,gain,epsilon,triton.next_power_of_2(c*16),
                         enable_fp_fusion=False)
        ctx.save_for_backward(x,means,denominator)
        ctx.gain,ctx.epsilon=gain,epsilon
        return out

    @staticmethod
    def backward(ctx,grad):
        x,means,denominator=ctx.saved_tensors
        if torch.is_grad_enabled():
            y=reference(x,ctx.gain,ctx.epsilon)
            dx=torch.autograd.grad(y,x,grad,create_graph=True)[0]
            return dx,None,None
        c=x.shape[-2]
        rows=x.numel()//(c*16)
        result=torch.empty_like(x)
        _backward[(rows,)](x,grad.contiguous(),means,denominator,result,c,ctx.gain,ctx.epsilon,
                          triton.next_power_of_2(c*16),enable_fp_fusion=False)
        return result,None,None


def integrate(stack):
    import importlib
    from unittest.mock import patch
    normalization=importlib.import_module("gatr.primitives.normalization")
    original=normalization.equi_layer_norm

    def fused(x,channel_dim=-2,gain=1.0,epsilon=.01):
        if (
            x.is_cuda and x.dtype==torch.float32 and x.ndim>=2 and x.shape[-1]==16
            and 0<x.shape[-2]<=128 and x.numel()
            and channel_dim in (-2,x.ndim-2) and type(gain) in (float,int)
            and type(epsilon) in (float,int) and not torch.is_autocast_enabled()
            and not torch.compiler.is_compiling() and not torch._C._are_functorch_transforms_active()
        ):
            return FusedNorm.apply(x.contiguous(),float(gain),float(epsilon))
        return original(x,channel_dim,gain,epsilon)
    for name in ("gatr.primitives.normalization","gatr.primitives","gatr.layers.layer_norm"):
        stack.enter_context(patch.object(importlib.import_module(name),"equi_layer_norm",fused))
