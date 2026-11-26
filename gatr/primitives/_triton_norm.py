"""Fused FP32 geometric normalization with a differentiable higher-order fallback."""
import torch
import triton
import triton.language as tl


@triton.jit
def _forward(
    x,
    y,
    mean,
    denominator,
    C: tl.constexpr,
    GAIN: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.arange(0, BLOCK)
    blade = idx % 16
    selected = (
        (blade == 0)
        | (blade == 2)
        | (blade == 3)
        | (blade == 4)
        | (blade == 8)
        | (blade == 9)
        | (blade == 10)
        | (blade == 14)
    )
    values = tl.load(x + row * C * 16 + idx, idx < C * 16, 0.0)
    square = tl.where(selected & (idx < C * 16), values * values, 0.0)
    average = tl.sum(square, 0) / C
    clipped = tl.where(average < EPS, EPS, average)
    divisor = tl.sqrt_rn(clipped)
    result = tl.div_rn(GAIN * values, divisor)
    tl.store(y + row * C * 16 + idx, result, idx < C * 16)
    tl.store(mean + row, average)
    tl.store(denominator + row, divisor)


@triton.jit
def _backward(
    x,
    grad,
    mean,
    denominator,
    result,
    C: tl.constexpr,
    GAIN: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.arange(0, BLOCK)
    mask = idx < C * 16
    blade = idx % 16
    selected = (
        (blade == 0)
        | (blade == 2)
        | (blade == 3)
        | (blade == 4)
        | (blade == 8)
        | (blade == 9)
        | (blade == 10)
        | (blade == 14)
    )
    values = tl.load(x + row * C * 16 + idx, mask, 0.0)
    upstream = tl.load(grad + row * C * 16 + idx, mask, 0.0)
    average = tl.load(mean + row)
    d = tl.load(denominator + row)
    base = tl.div_rn(GAIN * upstream, d)
    adjoint = -tl.sum(tl.where(mask, upstream * (GAIN * values), 0.0), 0)
    dnorm = tl.div_rn(tl.div_rn(adjoint, d * d), 2.0 * d * C)
    dnorm = tl.where(average >= EPS, dnorm, 0.0)
    correction = (2.0 * values) * dnorm
    output = tl.where(selected, base + correction, base)
    tl.store(result + row * C * 16 + idx, output, mask)


def _reference_norm(x, gain, epsilon):
    from gatr.primitives.invariants import inner_product

    return gain * x / inner_product(x, x).mean(-2, keepdim=True).clamp_min(epsilon).sqrt()


class FusedNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gain, epsilon):
        c = x.shape[-2]
        rows = x.numel() // (c * 16)
        out = torch.empty_like(x)
        means = x.new_empty(rows)
        denominator = x.new_empty(rows)
        _forward[(rows,)](
            x,
            out,
            means,
            denominator,
            c,
            gain,
            epsilon,
            triton.next_power_of_2(c * 16),
            enable_fp_fusion=False,
        )
        ctx.save_for_backward(x, means, denominator)
        ctx.gain, ctx.epsilon = gain, epsilon
        return out

    @staticmethod
    def backward(ctx, grad):
        x, means, denominator = ctx.saved_tensors
        if torch.is_grad_enabled():
            y = _reference_norm(x, ctx.gain, ctx.epsilon)
            dx = torch.autograd.grad(y, x, grad, create_graph=True)[0]
            return dx, None, None
        c = x.shape[-2]
        rows = x.numel() // (c * 16)
        result = torch.empty_like(x)
        _backward[(rows,)](
            x,
            grad.contiguous(),
            means,
            denominator,
            result,
            c,
            ctx.gain,
            ctx.epsilon,
            triton.next_power_of_2(c * 16),
            enable_fp_fusion=False,
        )
        return result, None, None
