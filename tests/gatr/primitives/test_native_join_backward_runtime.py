"""Exact native join values, bounded sparse gradients and native fallbacks."""
import sys
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "benchmarks"))
import importlib
from contextlib import contextmanager

import pytest
import torch

from gatr.primitives._native_join_backward import COUNTS
from gatr.utils import fused_cuda

dual = importlib.import_module("gatr.primitives.dual")


@contextmanager
def backend():
    old = fused_cuda._REQUESTED
    fused_cuda._REQUESTED = old | frozenset(("join_backward",))
    try:
        yield
    finally:
        fused_cuda._REQUESTED = old


def join(x, y, reference):
    with backend():
        return dual.efficient_equivariant_join(x, y, reference)


def _NATIVE(x, y, reference):
    old = fused_cuda._REQUESTED
    fused_cuda._REQUESTED = old - frozenset(("join_backward",))
    try:
        return dual.efficient_equivariant_join(x, y, reference)
    finally:
        fused_cuda._REQUESTED = old


TOL = dict(atol=1e-5, rtol=1.3e-6, equal_nan=True)


@pytest.fixture(autouse=True)
def strict():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if torch.cuda.get_device_capability() != (7, 5):
        pytest.skip("Validated SM75 backend")
    old = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    COUNTS.clear()
    yield
    torch.set_float32_matmul_precision(old)


@pytest.mark.parametrize("width", (8, 16, 32))
@pytest.mark.parametrize("scale", (1.0, 1e-6))
@pytest.mark.parametrize(
    "case",
    (
        "random",
        "strided",
        "same",
        "cancellation",
        "constant",
        "x_nan",
        "y_inf",
        "g_inf",
        "reference_inf",
        "reference_grad",
    ),
)
def test_values_all_input_gradients_and_special_classes(width, scale, case):
    torch.manual_seed(964 + width)
    x = torch.randn(2, 17, width, 32 if case == "strided" else 16, device="cuda")
    if case == "strided":
        x = x[..., ::2]
    y = torch.randn_like(x)
    ref = torch.randn(1, 1, 1, 16, device="cuda")
    ref[..., 14] = 1.0
    if case == "cancellation":
        x.fill_(1000.0)
        y.fill_(-1000.0)
    if case == "constant":
        x.fill_(1.0)
        y.fill_(1.0)
    if case == "x_nan":
        x[0, 0, 0, 0] = float("nan")
    if case == "y_inf":
        y[0, 0, 0, 0] = float("inf")
    if case == "reference_inf":
        ref[..., 14] = float("inf")
    x.requires_grad_()
    y = x if case == "same" else y.requires_grad_()
    ref.requires_grad_(case == "reference_grad")
    targets = (x,) if x is y else (x, y)
    if ref.requires_grad:
        targets = (*targets, ref)
    a = _NATIVE(x, y, ref)
    b = join(x, y, ref)
    g = torch.randn_like(a) * scale
    if case == "g_inf":
        g[0, 0, 0, 0] = float("inf")
    ga = torch.autograd.grad(a, targets, g)
    gb = torch.autograd.grad(b, targets, g)
    for aa, bb in zip((a, *ga), (b, *gb)):
        torch.testing.assert_close(bb, aa, **TOL)
    if case == "reference_grad":
        assert COUNTS["native_expression"] == 1
    elif case in ("random", "strided", "same", "constant") and scale == 1e-6:
        assert COUNTS["sparse_backward_rows"] > 0


@pytest.mark.parametrize("needs", ((True, False), (False, True), (True, True)))
def test_partial_input_adjoints(needs):
    xs = [torch.randn(1, 19, 8, 16, device="cuda", requires_grad=n) for n in needs]
    ref = torch.ones(1, 1, 16, device="cuda")
    targets = [x for x in xs if x.requires_grad]
    a = _NATIVE(*xs, ref)
    b = join(*xs, ref)
    g = torch.randn_like(a) * 1e-6
    for aa, bb in zip(torch.autograd.grad(a, targets, g), torch.autograd.grad(b, targets, g)):
        torch.testing.assert_close(bb, aa, **TOL)
    assert COUNTS["sparse_backward_rows"] > 0


@pytest.mark.parametrize("alias", (False, True))
@pytest.mark.parametrize("reference_grad", (False, True))
def test_true_hessian_and_reference_aliases(alias, reference_grad):
    torch.manual_seed(965)
    x = torch.randn(1, 13, 8, 16, device="cuda", requires_grad=True)
    y = x if alias else torch.randn_like(x, requires_grad=True)
    ref = x.mean((1, 2), keepdim=True) if reference_grad else torch.ones(1, 1, 1, 16, device="cuda")
    targets = (x,) if alias else (x, y)
    values = []
    for f in (_NATIVE, join):
        out = f(x, y, ref).sin()
        g = torch.autograd.grad(out.sum(), targets, create_graph=True, retain_graph=True)
        h = torch.autograd.grad(sum(t.square().mean() for t in g), targets, retain_graph=True)
        values.append((out, *g, *h))
    for aa, bb in zip(*values):
        torch.testing.assert_close(bb, aa, **TOL)


@pytest.mark.parametrize("width", (8, 16, 32))
@pytest.mark.parametrize("checkpoint", (None, ["block"]))
def test_network_adam_accumulation_and_checkpoint(width, checkpoint):
    from gatr.layers.attention.config import SelfAttentionConfig
    from gatr.layers.mlp.config import MLPConfig
    from gatr.nets import GATr

    torch.manual_seed(966 + width)
    native = GATr(
        3,
        2,
        width,
        4,
        4,
        4 * width,
        attention=SelfAttentionConfig(num_heads=4, multi_query=True),
        mlp=MLPConfig(),
        num_blocks=2,
        checkpoint=checkpoint,
    ).cuda()
    fast = deepcopy(native)
    fast.load_state_dict(native.state_dict(), strict=True)
    opts = [torch.optim.Adam(m.parameters(), lr=1e-4) for m in (native, fast)]
    for _ in range(3):
        data = [
            (torch.randn(1, 29, 3, 16, device="cuda"), torch.randn(1, 29, 4, device="cuda"))
            for _ in range(2)
        ]
        for model, opt, enabled in zip((native, fast), opts, (False, True)):
            opt.zero_grad(set_to_none=True)
            with backend() if enabled else nullcontext():
                for x, s in data:
                    out = model(x, scalars=s, join_reference="canonical")
                    sum(t.square().mean() for t in out).div(2).backward()
            opt.step()
        for a, b in zip(native.parameters(), fast.parameters()):
            torch.testing.assert_close(b, a, **TOL)
            if a.grad is not None:
                torch.testing.assert_close(b.grad, a.grad, **TOL)
            for key, v in opts[0].state[a].items():
                torch.testing.assert_close(opts[1].state[b][key], v, **TOL)
    assert COUNTS["sparse_backward_rows"] > 0
