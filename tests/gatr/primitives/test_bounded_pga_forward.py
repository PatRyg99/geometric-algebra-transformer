"""Accepted coordinates satisfy the actual Native FP32 tolerance."""
import pytest
import torch
from gatr.primitives._bounded_pga_forward import evaluate
from gatr.primitives._native_flash_backward import native
from gatr.primitives._native_join_backward import bilinear


@pytest.mark.parametrize("kind", [0, 1])
@pytest.mark.parametrize("rows", [1096, 4096, 40000])
@pytest.mark.parametrize(
    "case",
    [
        "small",
        "unit",
        "large",
        "huge",
        "cancelled",
        "subnormal",
        "nan",
        "inf",
        "positive_large",
        "sum_overflow",
    ],
)
def test_bounded_forward(kind, rows, case):
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(3811 + rows)
    x = torch.randn(1, rows // 8, 8, 16, device="cuda") * 0.1
    y = torch.randn_like(x) * 0.1
    if case == "unit":
        x *= 10
        y *= 10
    elif case == "large":
        x *= 1e5
        y *= 1e5
    elif case == "huge":
        x *= 1e19
        y *= 1e19
    elif case == "cancelled":
        y.fill_(1e4)
        x[..., 1::2] *= -1e4
    elif case == "subnormal":
        x *= 1e-37
        y *= 1e-2
    elif case == "nan":
        x[0, 0, 0, 0] = float("nan")
    elif case == "inf":
        y[0, 0, 0, 0] = float("inf")
    elif case == "positive_large":
        x.fill_(1e10)
        y.fill_(1e10)
    elif case == "sum_overflow":
        x.fill_(1.5e19)
        y.fill_(1.5e19)
    reference = (native if kind == 0 else bilinear)(x, y)
    actual, flags = evaluate(x, y, kind)
    accepted = flags.repeat_interleave(64)[:rows].bool()
    a = actual.reshape(-1, 16)[accepted]
    b = reference.reshape(-1, 16)[accepted]
    if accepted.any():
        torch.testing.assert_close(a, b, equal_nan=True)
    if case == "small":
        assert bool(flags.all())
    if case in ("nan", "inf"):
        assert not bool(flags.all())
    selected = actual if bool(flags.all()) else reference
    torch.testing.assert_close(selected, reference, equal_nan=True)
