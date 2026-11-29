"""The observed Native SGEMM reduction order is a hypothesis until these tests pass."""
import gc
import pytest, torch
from gatr.primitives import _native_pga_forward as trial
from gatr.primitives._native_flash_backward import native
from gatr.primitives._native_join_backward import bilinear


@pytest.mark.parametrize("kind", [0, 1])
@pytest.mark.parametrize(
    "n,channels", [(5000, 8), (5000, 16), (5000, 32), (10000, 8), (10000, 16), (10000, 32)]
)
@pytest.mark.parametrize(
    "scenario",
    [
        "small",
        "unit",
        "large",
        "huge",
        "cancelled",
        "subnormal",
        "nan_x",
        "inf_y",
        "isolated_overflow",
    ],
)
def test_native_forward_exact(kind, n, channels, scenario):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(5339 + n + channels)
    x = torch.randn(1, n, channels, 16, device="cuda") * 0.1
    y = torch.randn_like(x) * 0.1
    if scenario == "unit":
        x *= 10
        y *= 10
    elif scenario == "large":
        x *= 1e5
        y *= 1e5
    elif scenario == "huge":
        x *= 1e18
        y *= 1e18
    elif scenario == "cancelled":
        y[:] = 1e4
        x[:] = 1e4
        x[..., 1::2] *= -1
    elif scenario == "subnormal":
        x *= 1e-19
        y *= 1e-19
    elif scenario == "nan_x":
        x[0, 0, 0, 0] = float("nan")
    elif scenario == "inf_y":
        y[0, 0, 0, 0] = float("inf")
    elif scenario == "isolated_overflow":
        x[0, 0, 0] = 0.0
        y[0, 0, 0] = 0.0
        x[0, 0, 0, 0] = 1e30
        y[0, 0, 0, 1] = 1e20
    expected = (native if kind == 0 else bilinear)(x, y)
    before = trial.COUNTS["forward_calls"]
    actual = trial.run(x, y, kind)
    assert trial.COUNTS["forward_calls"] - before == int(n * channels in trial.SUPPORTED_ROWS)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)
    assert actual.stride() == expected.stride(), (actual.stride(), expected.stride())
    del x, y, expected, actual
    gc.collect()
    torch.cuda.empty_cache()


@pytest.fixture(autouse=True)
def validated_stack():
    if not torch.cuda.is_available() or not trial.stack_supported(torch.device("cuda")):
        pytest.skip("Validated SM75/Torch2.5.1/CUDA12.4/cuBLAS12.4.5.8 stack required")
