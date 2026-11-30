"""Do not bypass guards unless the proposed Native reduction order is verified."""
import gc
import pytest, torch
from gatr.primitives import _native_pga_order as trial
from gatr.primitives._native_flash_backward import native
from gatr.primitives._native_join_backward import bilinear


@pytest.mark.parametrize("kind", [0, 1])
@pytest.mark.parametrize("n,channels", [(17, 8), (513, 16), (5000, 16), (10000, 32)])
@pytest.mark.parametrize(
    "scenario",
    ["small", "unit", "large", "huge", "cancelled", "subnormal", "nan_x", "inf_y", "inf_g"],
)
def test_native_derivative_bitwise_finite_coordinates_and_nonfinite_classes(
    kind, n, channels, scenario
):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(17339 + n + channels)
    x = torch.randn(1, n, channels, 16, device="cuda") * 0.1
    y = torch.randn_like(x) * 0.1
    g = torch.randn_like(x) * 1e-7
    if scenario == "unit":
        x *= 10
        y *= 10
        g *= 1e7
    elif scenario == "large":
        x *= 1e5
        y *= 1e5
        g *= 1e11
    elif scenario == "huge":
        x *= 1e19
        y *= 1e19
        g *= 1e25
    elif scenario == "cancelled":
        y[:] = 1e4
        g[:] = 1e4
        g[..., 1::2] *= -1
    elif scenario == "subnormal":
        x *= 1e38
        y *= 1e38
        g *= 1e-31
    elif scenario == "nan_x":
        x[0, 0, 0, 0] = float("nan")
    elif scenario == "inf_y":
        y[0, 0, 0, 0] = float("inf")
    elif scenario == "inf_g":
        g[0, 0, 0, 0] = float("inf")
    x.requires_grad_()
    y.requires_grad_()
    out = (native if kind == 0 else bilinear)(x, y)
    expected = torch.autograd.grad(out, (x, y), g)
    actual = trial.run(x, y, g, kind)
    for a, b in zip(expected, actual):
        torch.testing.assert_close(b, a, equal_nan=True)
    del x, y, g, out, expected, actual
    gc.collect()
    torch.cuda.empty_cache()


@pytest.mark.parametrize("kind", [0, 1])
@pytest.mark.parametrize("needs", [(True, False), (False, True)])
def test_partial_derivative_none_outputs_keep_native_values(kind, needs):
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(35171)
    values = [torch.randn(1, 17, 8, 16, device="cuda") * 0.1 for _ in range(2)]
    x, y = [t.requires_grad_(need) for t, need in zip(values, needs)]
    g = torch.randn_like(x) * 1e-7
    expected = iter(
        torch.autograd.grad(
            (native if kind == 0 else bilinear)(x, y), [t for t in (x, y) if t.requires_grad], g
        )
    )
    actual = trial.run(x, y, g, kind, needs)
    for value, need in zip(actual, needs):
        if need:
            torch.testing.assert_close(
                value,
                next(expected),
            )
        else:
            assert value is None


@pytest.fixture(autouse=True)
def supported_native_order_stack():
    from gatr.utils import fused_cuda

    if not torch.cuda.is_available() or not (
        fused_cuda._supported(torch.device("cuda"))
        or fused_cuda._portable_cuda_supported(torch.device("cuda"))
    ):
        pytest.skip("Pinned CUDA stack with portable opt-in required")
