"""Empirical backward safeguards using the complete softmax distribution.

Low-score outliers can conceal tied dominant keys from range-only checks.
The probability kernel checks every key, while a Cauchy bound also limits
coherent or cancelling Q/K products. These checks are not a universal error
certificate for arbitrary optimizer trajectories.
"""
import math

import torch
import triton
import triton.language as tl

_MAX_DOT_BOUND = 32.0
_MIN_PROB_STD_RATIO = 0.01


class BackwardRangeError(RuntimeError):
    """Retain native derivatives for an inconclusive probability distribution."""


def coupled_range_ok(stats, q, k, scale=None):
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    if not math.isfinite(scale):
        return torch.zeros((), device=q.device, dtype=torch.bool)
    split = q.shape[1] * q.shape[-2]
    qnorm = stats[:split].reshape(q.shape[1], q.shape[-2]).amax(1)
    knorm = stats[split:].reshape(k.shape[1], k.shape[-2]).amax(1)
    bound = (qnorm * knorm).sqrt() * q.shape[-1] * abs(scale)
    return (bound <= _MAX_DOT_BOUND).all() & torch.isfinite(bound).all()


@triton.jit
def distribution_ok(scores, prob, valid, ratio: tl.constexpr):
    maximum = tl.max(tl.where(valid, scores, -float("inf")), 0)
    centered = tl.where(valid, scores - maximum, 0.0)
    mean = tl.sum(prob * centered, 0)
    variance = tl.maximum(0.0, tl.sum(prob * centered * centered, 0) - mean * mean)
    threshold = ratio * tl.maximum(1.0, tl.abs(maximum))
    finite = tl.min(tl.where(valid, tl.abs(scores) < float("inf"), True).to(tl.int32), 0)
    return finite & (variance > threshold * threshold)


def check(flags):
    from gatr.utils._attention_graph_context import checked

    if not checked(flags):
        raise BackwardRangeError("Effective softmax logit variance is too small")
