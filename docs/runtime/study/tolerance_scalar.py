"""Joint scalar projection that preserves absent gradients on unused outputs."""
import math

import torch
import torch.nn.functional as F


class JointScalar(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w1,b1,w2,b2):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x,w1,w2)
        ctx.has_b1,ctx.has_b2=b1 is not None,b2 is not None
        bias=None
        if b1 is not None or b2 is not None:
            bias=torch.cat((b1 if b1 is not None else w1.new_zeros(w1.shape[0]),
                            b2 if b2 is not None else w2.new_zeros(w2.shape[0])))
        result=F.linear(x,torch.cat((w1,w2)),bias)
        return result.split((w1.shape[0],w2.shape[0]),-1)

    @staticmethod
    def backward(ctx,g1,g2):
        x,w1,w2=ctx.saved_tensors
        if g1 is None and g2 is None:
            return None,None,None,None,None
        a=g1 if g1 is not None else g2.new_zeros((*g2.shape[:-1],w1.shape[0]))
        b=g2 if g2 is not None else g1.new_zeros((*g1.shape[:-1],w2.shape[0]))
        joined=torch.cat((a,b),-1)
        gx=F.linear(joined,torch.cat((w1,w2)).transpose(0,1)) if ctx.needs_input_grad[0] else None
        dw=joined.reshape(-1,joined.shape[-1]).transpose(0,1) @ x.reshape(-1,x.shape[-1])
        dw1=dw[:w1.shape[0]] if g1 is not None and ctx.needs_input_grad[1] else None
        dw2=dw[w1.shape[0]:] if g2 is not None and ctx.needs_input_grad[3] else None
        dims=tuple(range(x.ndim-1))
        db1=g1.sum(dims) if g1 is not None and ctx.has_b1 and ctx.needs_input_grad[2] else None
        db2=g2.sum(dims) if g2 is not None and ctx.has_b2 and ctx.needs_input_grad[4] else None
        return gx,dw1,db1,dw2,db2


def integrate(stack):
    from unittest.mock import patch
    from gatr.layers import linear as layer
    from src.vascul_aid.models.nn.geometric_algebra import equilinear as local

    native=layer.EquiLinear._forward_with_weight

    def forward(self,x,scalars,weight):
        if (
            self.bias is not None or self.s2mvs is None or self.s2s is None or scalars is None
            or x.dtype!=torch.float32 or not x.is_cuda
            or x.shape[:-2]!=scalars.shape[:-1]
            or not layer._use_packed_projection(x,weight)
        ):
            return native(self,x,scalars,weight)
        shift,ss=JointScalar.apply(scalars,self.s2mvs.weight,self.s2mvs.bias,self.s2s.weight,self.s2s.bias)
        packed=layer._packed_projection(x,weight)
        mv=layer._AddScalarCorrection.apply(packed,shift.reshape(1,packed.shape[1],weight.shape[0]))
        mv=mv.reshape(*x.shape[:-2],weight.shape[0],16)
        scalar=self.mvs2s(x[...,0])+ss if self.mvs2s is not None else None
        return mv,scalar

    stack.enter_context(patch.object(layer.EquiLinear,"_forward_with_weight",forward))
    stack.enter_context(patch.object(local,"_GATR_FORWARD_WITH_WEIGHT",forward))
