"""Unique blade selections copy their exact adjoint; they never need atomics."""
import pytest
import torch

from gatr.primitives import attention
from gatr.utils import fused_cuda


@pytest.mark.parametrize("indices", ((0, 2, 3, 4, 8, 9, 10), (3,), (0, 2, 2), (3, 2, 1, 0)))
@pytest.mark.parametrize("case", ("contiguous", "strided", "nonfinite", "higher"))
def test_selection_and_all_adjoints(indices, case, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(778)
    shape = (2, 4, 17, 8, 32 if case == "strided" else 16)
    x = torch.randn(shape, device="cuda")
    if case == "strided":
        x = x[..., ::2]
    if case == "nonfinite":
        x.flatten()[:3] = torch.tensor([float("nan"), float("inf"), -float("inf")], device=x.device)
    x.requires_grad_()
    monkeypatch.setattr(fused_cuda, "_REQUESTED", frozenset())
    reference = attention._select_components(x, list(indices))
    monkeypatch.setattr(fused_cuda, "_REQUESTED", frozenset(("select",)))
    observed = attention._select_components(x, list(indices))
    g = torch.randn_like(reference)
    if case == "nonfinite":
        g.flatten()[:3] = float("nan")
    higher = case == "higher"
    # Nonlinear composition verifies the input dependency of higher derivatives.
    if higher:
        reference = reference.sin()
        observed = observed.sin()
    ga = torch.autograd.grad(reference, x, g, create_graph=higher)[0]
    gb = torch.autograd.grad(observed, x, g, create_graph=higher)[0]
    for a, b in ((reference, observed), (ga, gb)):
        torch.testing.assert_close(a, b, atol=0.0, rtol=0.0, equal_nan=True)
    if higher:
        a = torch.autograd.grad(ga.square().mean(), x)[0]
        b = torch.autograd.grad(gb.square().mean(), x)[0]
        torch.testing.assert_close(a, b, atol=0.0, rtol=0.0, equal_nan=True)


@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16, torch.float64))
def test_dtype_fallback(dtype, monkeypatch):
    x = torch.randn(2, 7, 16, dtype=dtype, requires_grad=True)
    monkeypatch.setattr(fused_cuda, "_REQUESTED", frozenset(("select",)))
    out = attention._select_components(x, [0, 3, 8])
    torch.testing.assert_close(out, x[..., [0, 3, 8]], atol=0.0, rtol=0.0)
