"""Direct-kernel profiling differentiates real features, never constant padding."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "benchmarks"))
import profile_attention_5k as profile
import pytest
import torch

from gatr.primitives import _compensated_attention as comp


@pytest.mark.parametrize("width", (8, 16, 32))
@pytest.mark.parametrize("backend", ("compact-select", "compensated_backward-select"))
@pytest.mark.parametrize("case", ("finite", "query_nan", "value_inf", "adjoint_nan"))
def test_structural_padding_and_all_real_input_gradients(monkeypatch, width, backend, case):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5):
        pytest.skip("SM75 validation required")
    old = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    monkeypatch.setattr(comp, "_MIN_TOKENS", 1)
    monkeypatch.setattr(comp, "_FORWARD", False)
    values, mask, _ = profile.fixture(width, 17, 17, 2, "core", torch.device("cuda"))
    assert values[0].shape[-1] == values[1].shape[-1] == 8 * width
    assert values[2].shape[-1] == 10 * width
    g = torch.randn_like(values[2]) * 1e-6
    with torch.no_grad():
        if case == "query_nan":
            values[0][0, 0, 0, 0] = float("nan")
        elif case == "value_inf":
            values[2][0, 0, 0, 0] = float("inf")
        elif case == "adjoint_nan":
            g[0, 0, 0, 0] = float("nan")
    try:
        results = []
        for name in ("xformers", backend):
            with profile.backend(name):
                out = profile.operation(values, mask, "core")[0]
                gradients = torch.autograd.grad(out, values, g)
            results.append((out, *gradients))
        for a, b in zip(*results):
            assert profile.comparison(a, b)["passed"]
        if case != "finite":
            assert any(torch.isnan(t).any() for t in results[0][1:])
    finally:
        torch.set_float32_matmul_precision(old)
