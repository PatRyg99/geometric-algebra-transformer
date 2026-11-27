"""Research native forward / sparse adjoint acceptance gates."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "benchmarks"))
import pytest
import torch

from gatr.primitives._native_flash_backward import COUNTS, native, product

TOL = dict(atol=1e-5, rtol=1.3e-6, equal_nan=True)


@pytest.fixture(autouse=True)
def strict():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5):
        pytest.skip("SM75 acceptance host")
    old = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    COUNTS.clear()
    yield
    torch.set_float32_matmul_precision(old)


@pytest.mark.parametrize("width", (8, 16, 32))
@pytest.mark.parametrize(
    "case",
    (
        "normal",
        "strided",
        "broadcast",
        "alias",
        "nan",
        "inf",
        "overflow",
        "nan_g",
        "inf_g",
        "mean_g",
        "tiny",
    ),
)
@pytest.mark.parametrize("nonlinear", (False, True))
def test_outputs_and_coupled_adjoints(width, case, nonlinear):
    torch.manual_seed(9131 + width)
    x = torch.randn(2, 31, width, 32 if case == "strided" else 16, device="cuda")
    y = torch.randn_like(x)
    if case == "strided":
        x = x[..., ::2]
        y = y[..., ::2]
    if case == "broadcast":
        y = y[:1, :1]
    if case == "nan":
        x[0, 0, 0, 0] = float("nan")
    if case == "inf":
        y[0, 0, 0, 0] = float("inf")
    if case == "overflow":
        x.mul_(1e20)
        y.mul_(1e20)
    if case == "tiny":
        x.mul_(1e-6)
        y.mul_(1e-6)
    x.requires_grad_()
    y.requires_grad_()
    if case == "alias":
        y = x
    targets = (x,) if y is x else (x, y)
    a = native(x, y)
    b = product(x, y)
    g = torch.randn_like(a)
    if case == "mean_g":
        g.mul_(1e-6)
    if case == "nan_g":
        g[0, 0, 0, 0] = float("nan")
    if case == "inf_g":
        g[0, 0, 0, 0] = float("inf")
    assert torch.equal(a, b) or torch.allclose(a, b, atol=0, rtol=0, equal_nan=True)
    if nonlinear:
        a = a.sin()
        b = b.sin()
    ga = torch.autograd.grad(a, targets, g)
    gb = torch.autograd.grad(b, targets, g)
    for left, right in zip(ga, gb):
        torch.testing.assert_close(right, left, **TOL)


@pytest.mark.parametrize("width", (8, 16, 32))
@pytest.mark.parametrize("left_needed,right_needed", ((True, False), (False, True), (True, True)))
def test_partial_gradients_and_true_second_derivatives(width, left_needed, right_needed):
    torch.manual_seed(9132 + width)
    xs = [
        torch.randn(1, 7, width, 16, device="cuda", requires_grad=needed)
        for needed in (left_needed, right_needed)
    ]
    targets = [x for x in xs if x.requires_grad]
    values = []
    for function in (native, product):
        y = function(*xs).sin()
        g = torch.autograd.grad(y.sum(), targets, create_graph=True)
        h = torch.autograd.grad(sum(t.square().mean() for t in g), targets)
        values.append((y, *g, *h))
    for a, b in zip(*values):
        torch.testing.assert_close(b, a, **TOL)


def test_cpu_and_float64_use_native():
    for device, dtype in (("cpu", torch.float32), ("cuda", torch.float64)):
        x = torch.randn(2, 3, 16, device=device, dtype=dtype, requires_grad=True)
        y = torch.randn_like(x, requires_grad=True)
        a = native(x, y)
        b = product(x, y)
        torch.testing.assert_close(b, a, atol=0, rtol=0)
        ga = torch.autograd.grad(a.sum(), (x, y))
        gb = torch.autograd.grad(b.sum(), (x, y))
        for u, v in zip(ga, gb):
            torch.testing.assert_close(v, u, atol=0, rtol=0)


@pytest.mark.parametrize("width", (8, 16, 32))
@pytest.mark.parametrize("operand_bound", (1.0, 16.0, 1024.0, 32768.0))
@pytest.mark.parametrize("adjoint_bound", (1e-6, 1.0, 16.0, 1024.0, 32768.0))
def test_finite_range_and_cancellation(width, operand_bound, adjoint_bound):
    torch.manual_seed(9141 + width)
    x = ((2 * torch.rand(1, 97, width, 16, device="cuda") - 1) * operand_bound).requires_grad_()
    y = ((2 * torch.rand_like(x) - 1) * operand_bound).requires_grad_()
    g = (2 * torch.rand_like(x) - 1) * adjoint_bound
    a = native(x, y)
    b = product(x, y)
    ga = torch.autograd.grad(a, (x, y), g)
    gb = torch.autograd.grad(b, (x, y), g)
    for left, right in zip((a, *ga), (b, *gb)):
        torch.testing.assert_close(right, left, **TOL)
    if adjoint_bound == 1e-6:
        assert COUNTS["flash_backward"] == 1
    elif operand_bound * adjoint_bound >= 1.0:
        assert COUNTS["native_backward"] == 1


@pytest.mark.parametrize("width", (8, 16, 32))
@pytest.mark.parametrize("needs", ((True, False), (False, True), (True, True)))
def test_fast_partial_and_retained_backward(width, needs):
    torch.manual_seed(9158 + width)
    xs = [torch.randn(1, 39, width, 16, device="cuda", requires_grad=n) for n in needs]
    targets = [x for x in xs if x.requires_grad]
    g = torch.randn_like(xs[0]) * 1e-6
    a = native(*xs)
    b = product(*xs)
    for _ in range(2):
        ga = torch.autograd.grad(a, targets, g, retain_graph=True)
        gb = torch.autograd.grad(b, targets, g, retain_graph=True)
        for x, y in zip(ga, gb):
            torch.testing.assert_close(y, x, **TOL)
    assert COUNTS["flash_backward"] == 2


@pytest.mark.parametrize("width", (8, 16, 32))
def test_optional_public_dispatch_and_inference_fallback(width, monkeypatch):
    from gatr.primitives import bilinear
    from gatr.utils import fused_cuda

    monkeypatch.setattr(fused_cuda, "_REQUESTED", frozenset(("gp_backward",)))
    torch.manual_seed(9161 + width)
    x = torch.randn(1, 39, width, 16, device="cuda", requires_grad=True)
    y = torch.randn_like(x, requires_grad=True)
    a = native(x, y)
    b = bilinear.geometric_product(x, y)
    g = torch.randn_like(a) * 1e-6
    torch.testing.assert_close(b, a, atol=0, rtol=0)
    ga = torch.autograd.grad(a, (x, y), g)
    gb = torch.autograd.grad(b, (x, y), g)
    for u, v in zip(ga, gb):
        torch.testing.assert_close(v, u, **TOL)
    assert COUNTS["flash_backward"] == 1
    COUNTS.clear()
    with torch.no_grad():
        torch.testing.assert_close(bilinear.geometric_product(x, y), native(x, y), atol=0, rtol=0)
    assert not COUNTS
