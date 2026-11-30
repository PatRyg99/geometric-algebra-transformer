"""Native RNG, outputs and all derivative paths for fused active grade dropout."""
import pytest
import torch
from gatr.primitives.dropout import grade_dropout, _grade_dropout_native
from gatr.utils import fused_cuda


@pytest.mark.parametrize("p", [0.1, 0.5, 0.9])
@pytest.mark.parametrize("channels", [8, 16, 32])
@pytest.mark.parametrize("case", ["ordinary", "strided", "nonfinite_x", "nonfinite_grad", "higher"])
def test_active_grade(p, channels, case, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    monkeypatch.setattr(fused_cuda, "_REQUESTED", frozenset(("active_grade",)))
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(6918)
    x = torch.randn(2, 137, channels, 16, device="cuda")
    if case == "strided":
        x = x.transpose(0, 1)
    if case == "nonfinite_x":
        x[0, 0, 0, 1] = float("inf")
        x[0, 0, 1, 4] = float("nan")
    x.requires_grad_()
    torch.cuda.manual_seed(5013)
    expected = _grade_dropout_native(x, p, True)
    expected_rng = torch.cuda.get_rng_state()
    torch.cuda.manual_seed(5013)
    actual = grade_dropout(x, p, True)
    assert torch.equal(expected_rng, torch.cuda.get_rng_state())
    torch.testing.assert_close(actual, expected, equal_nan=True)
    g = torch.randn_like(actual, requires_grad=case == "higher")
    if case == "nonfinite_grad":
        g[0, 0, 0, 3] = float("inf")
        g[0, 0, 1, 8] = float("nan")
    a = torch.autograd.grad(actual, x, g, create_graph=case == "higher")[0]
    b = torch.autograd.grad(expected, x, g, create_graph=case == "higher")[0]
    torch.testing.assert_close(a, b, equal_nan=True)
    if case == "higher":
        aa = torch.autograd.grad(a.square().sum(), g)[0]
        bb = torch.autograd.grad(b.square().sum(), g)[0]
        torch.testing.assert_close(aa, bb)


def test_fullgraph_uses_native_dropout_with_identical_rng(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from gatr.utils import einsum

    original = einsum._gatr_einsum, einsum._gatr_einsum_with_path
    einsum.enable_cached_einsum(False)
    monkeypatch.setattr(fused_cuda, "_REQUESTED", frozenset(("active_grade",)))
    try:
        compiled = torch.compile(grade_dropout, backend="eager", fullgraph=True)
        x = torch.randn(2, 31, 8, 16, device="cuda", requires_grad=True)
        torch.cuda.manual_seed(8139)
        expected = _grade_dropout_native(x, 0.1, True)
        expected_rng = torch.cuda.get_rng_state()
        torch.cuda.manual_seed(8139)
        actual = compiled(x, 0.1, True)
        assert torch.equal(expected_rng, torch.cuda.get_rng_state())
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        g = torch.randn_like(x)
        torch.testing.assert_close(
            torch.autograd.grad(actual, x, g)[0],
            torch.autograd.grad(expected, x, g)[0],
            atol=0,
            rtol=0,
        )
    finally:
        einsum._gatr_einsum, einsum._gatr_einsum_with_path = original
