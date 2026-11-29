"""Native FP32 comparisons for generated sparse GP/join adjoints."""
import pytest, torch
from gatr.primitives import _sparse_pga_adjoint as research
from gatr.utils import _graph_algebra as algebra


@pytest.fixture(autouse=True)
def precision():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5):
        pytest.skip("SM75")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False


@pytest.mark.parametrize("kind", [0, 1])
@pytest.mark.parametrize("rows", [17, 129, 5000, 320000])
@pytest.mark.parametrize("scale", [1e-8, 0.01])
def test_generated_adjoint_matches_native(kind, rows, scale):
    torch.manual_seed(890 + rows)
    x = (torch.randn(rows, 1, 16, device="cuda") * 0.1).requires_grad_()
    y = (torch.randn_like(x) * 0.1).requires_grad_()
    g = torch.randn_like(x) * scale
    expected = torch.autograd.grad(algebra._native(kind, x, y), (x, y), g)
    dx, dy = torch.empty_like(x), torch.empty_like(y)
    actual = research.run(x, y, g, dx, dy, kind)
    for a, e in zip(actual, expected):
        torch.testing.assert_close(a, e)


@pytest.mark.parametrize("kind", [0, 1])
@pytest.mark.parametrize("needs", [(False, True), (True, False)])
def test_partial_generated_adjoints(kind, needs):
    x = (torch.randn(129, 1, 16, device="cuda") * 0.1).requires_grad_(needs[0])
    y = (torch.randn_like(x) * 0.1).requires_grad_(needs[1])
    g = torch.randn_like(x) * 0.001
    expected = iter(
        torch.autograd.grad(algebra._native(kind, x, y), [v for v, n in zip((x, y), needs) if n], g)
    )
    buffers = tuple(torch.empty_like(v) if n else None for v, n in zip((x, y), needs))
    actual = research.run(x, y, g, *buffers, kind, needs)
    for a, n in zip(actual, needs):
        if n:
            torch.testing.assert_close(a, next(expected))
        else:
            assert a is None


@pytest.mark.parametrize("kind", [0, 1])
def test_empty_disabled_and_unsupported_stay_outside_sparse_dispatch(kind, monkeypatch):
    x = torch.randn(17, 16)
    assert not research.supported(x, x, x)
    y = x.cuda()
    monkeypatch.setattr(research, "_ENABLED", False)
    assert not research.supported(y, y, y)


@pytest.mark.parametrize("kind", [0, 1])
def test_unsafe_guard_recomputes_native(kind):
    from gatr.primitives import _native_flash_backward as gp
    from gatr.primitives import _native_join_backward as join

    x = (torch.randn(129, 8, 16, device="cuda") * 10).requires_grad_()
    y = torch.randn_like(x).requires_grad_()
    operation = gp.Product.apply if kind == 0 else join.Bilinear.apply
    actual = operation(x, y)
    expected = algebra._native(kind, x, y)
    g = torch.randn_like(x)
    got = torch.autograd.grad(actual, (x, y), g)
    ref = torch.autograd.grad(expected, (x, y), g)
    for a, e in zip(got, ref):
        torch.testing.assert_close(a, e)
