"""Accept compact Q/K only when native forward and every gradient pass."""
from contextlib import contextmanager
from functools import partial

import pytest
import torch
from xformers.ops.fmha.attn_bias import BlockDiagonalMask

from gatr.primitives import attention
from gatr.utils import fused_cuda


@contextmanager
def backend(name):
    old = attention._ATTENTION_BACKEND
    attention._ATTENTION_BACKEND = name
    try:
        yield
    finally:
        attention._ATTENTION_BACKEND = old


@pytest.mark.parametrize("width", (8, 16, 32))
@pytest.mark.parametrize("scale", (0.0, 1e-3, 1.0, 5.0))
@pytest.mark.parametrize("fused", (False, True))
def test_compact_geometric_values_gradients_and_masks(width, scale, fused, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(320 + width)
    c = width // 2
    s = 2 * width
    sizes = [
        (1, 4, 25, c, 16),
        (1, 4, 31, c, 16),
        (1, 4, 31, c, 16),
        (1, 4, 25, s),
        (1, 4, 31, s),
        (1, 4, 31, s),
    ]
    xs = [(torch.randn(shape, device="cuda") * scale).requires_grad_() for shape in sizes]
    weights = torch.randn(4, 1, c, device="cuda").exp().requires_grad_()
    mask = BlockDiagonalMask.from_seqlens([11, 14], [18, 13], device=xs[0].device)
    monkeypatch.setattr(
        fused_cuda, "_REQUESTED", frozenset(("attention",)) if fused else frozenset()
    )

    def call():
        return attention.geometric_attention(
            *xs,
            normalizer=partial(attention._lin_square_normalizer, epsilon=1e-3),
            weights=weights,
            attn_mask=mask
        )

    with backend("xformers"):
        a = call()
    with backend("compact"):
        b = call()
    g = [torch.randn_like(t) for t in a]
    ga = torch.autograd.grad(a, (*xs, weights), g)
    gb = torch.autograd.grad(b, (*xs, weights), g)
    for x, y in zip((*a, *ga), (*b, *gb)):
        torch.testing.assert_close(y, x, atol=1e-5, rtol=1.3e-6, equal_nan=True)


@pytest.mark.parametrize("dtype", (torch.float64, torch.float16, torch.bfloat16))
def test_dtype_fallback(dtype):
    q = torch.randn(1, 2, 5, 2, 16, dtype=dtype)
    s = torch.randn(1, 2, 5, 8, dtype=dtype)
    normalizer = partial(attention._lin_square_normalizer, epsilon=1e-3)
    with backend("xformers"):
        a = attention.geometric_attention(q, q, q, s, s, s, normalizer)
    with backend("compact"):
        b = attention.geometric_attention(q, q, q, s, s, s, normalizer)
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y, atol=0, rtol=0)
