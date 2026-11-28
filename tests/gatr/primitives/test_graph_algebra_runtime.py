"""Native FP32 contraction-shape parity, partial gradients and optimizer state."""
from contextlib import contextmanager
import pytest
import torch
from gatr.utils import _graph_algebra as trial


@pytest.fixture(autouse=True)
def supported():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5):
        pytest.skip("Validated SM75 stack required")


@pytest.mark.parametrize("kind", [0, 1])
@pytest.mark.parametrize("scale", [0.1, 1.0, 10.0, 100.0])
@pytest.mark.parametrize(
    "rows",
    [
        33,
        4000,
        5000,
        8000,
        8192,
        8193,
        10000,
        10016,
        16000,
        16384,
        20000,
        32000,
        40000,
        65536,
        80000,
        80016,
        160000,
        160032,
        320000,
        320032,
    ],
)
def test_native_forward_vjp(kind, scale, rows):
    torch.manual_seed(721 + rows)
    torch.backends.cuda.matmul.allow_tf32 = False
    x = (torch.randn(rows, 16, device="cuda") * scale).requires_grad_()
    y = (torch.randn_like(x) * scale).requires_grad_()
    expected = trial._native(kind, x, y)
    actual = trial._Native.apply(x, y, kind)
    torch.testing.assert_close(actual, expected)
    g = torch.randn_like(actual) * 1e-6
    a = torch.autograd.grad(expected, (x, y), g)
    b = torch.autograd.grad(actual, (x, y), g, retain_graph=True)
    c = torch.autograd.grad(actual, (x, y), g)
    for p, q, z in zip(a, b, c):
        torch.testing.assert_close(q, p)
        assert torch.equal(q, z)


@pytest.mark.parametrize("kind", [0, 1])
def test_31_adam_updates(kind):
    torch.manual_seed(862)
    a = [torch.nn.Parameter(torch.randn(8193, 16, device="cuda") * 0.2) for _ in range(2)]
    b = [torch.nn.Parameter(v.detach().clone()) for v in a]
    opts = [torch.optim.Adam(p, lr=1e-3) for p in (a, b)]
    for step in range(31):
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        ys = [trial._native(kind, *a), trial._Native.apply(*b, kind)]
        torch.testing.assert_close(ys[1], ys[0])
        for y in ys:
            (y.sin().sum() * 1e-7).backward()
        for p, q in zip(a, b):
            torch.testing.assert_close(q.grad, p.grad)
        for opt in opts:
            opt.step()
        for p, q in zip(a, b):
            torch.testing.assert_close(q, p)
            for name in opts[0].state[p]:
                torch.testing.assert_close(opts[1].state[q][name], opts[0].state[p][name])
