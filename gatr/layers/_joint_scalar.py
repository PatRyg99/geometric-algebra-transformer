"""Joint scalar projection that preserves absent gradients on unused outputs."""
import torch
import torch.nn.functional as F


class JointScalar(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w1, b1, w2, b2):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x, w1, w2)
        ctx.has_b1, ctx.has_b2 = b1 is not None, b2 is not None
        bias = None
        if b1 is not None or b2 is not None:
            bias = torch.cat(
                (
                    b1 if b1 is not None else w1.new_zeros(w1.shape[0]),
                    b2 if b2 is not None else w2.new_zeros(w2.shape[0]),
                )
            )
        result = F.linear(x, torch.cat((w1, w2)), bias)
        return result.split((w1.shape[0], w2.shape[0]), -1)

    @staticmethod
    def backward(ctx, g1, g2):
        x, w1, w2 = ctx.saved_tensors
        if g1 is None and g2 is None:
            return None, None, None, None, None
        gx = dw1 = dw2 = None
        if g1 is None:
            joined, weight = g2, w2
        elif g2 is None:
            joined, weight = g1, w1
        else:
            joined = torch.cat((g1, g2), -1)
            weight = torch.cat((w1, w2))
        if ctx.needs_input_grad[0]:
            gx = F.linear(joined, weight.transpose(0, 1))
        # Preserve each original GEMM's accumulation order for parameter adjoints.
        flattened_x = x.reshape(-1, x.shape[-1])
        if g1 is not None and ctx.needs_input_grad[1]:
            dw1 = g1.reshape(-1, g1.shape[-1]).transpose(0, 1) @ flattened_x
        if g2 is not None and ctx.needs_input_grad[3]:
            dw2 = g2.reshape(-1, g2.shape[-1]).transpose(0, 1) @ flattened_x
        dims = tuple(range(x.ndim - 1))
        db1 = (
            (g1 if not dims else g1.sum(dims))
            if g1 is not None and ctx.has_b1 and ctx.needs_input_grad[2]
            else None
        )
        db2 = (
            (g2 if not dims else g2.sum(dims))
            if g2 is not None and ctx.has_b2 and ctx.needs_input_grad[4]
            else None
        )
        return gx, dw1, db1, dw2, db2
