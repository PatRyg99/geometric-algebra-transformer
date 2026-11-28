"""Finite near-tie VJPs and native controls at the runtime guard boundary."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "benchmarks"))
import pytest
import torch
from profile_attention_5k import backend
from xformers.ops import memory_efficient_attention

from gatr.primitives import _compensated_attention as comp

TOL = dict(atol=1e-5, rtol=1.3e-6, equal_nan=True)


@pytest.fixture(autouse=True)
def strict(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if torch.cuda.get_device_capability() != (7, 5):
        pytest.skip("Validated SM75 backend required")
    old = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    monkeypatch.setattr(comp, "_MIN_TOKENS", 1)
    monkeypatch.setattr(comp, "_FORWARD", False)
    comp.runtime_statistics(reset=True)
    yield
    torch.set_float32_matmul_precision(old)


def case(d, support, factor):
    n = 17
    q = torch.zeros(1, 4, n, d, device="cuda")
    k = torch.zeros_like(q)
    v = torch.zeros(1, 4, n, d * 5 // 4, device="cuda")
    q[..., :support] = 52.01585006713867 * factor / support**0.5
    k[:, :, :8, :support] = 33.671871185302734 * factor / support**0.5
    k[:, :, 8:, :support] = 33.671875 * factor / support**0.5
    v[:, :, :8, :] = 4.0
    v[:, :, 8:, :] = -3.0
    return [t.requires_grad_() for t in (q, k, v)]


@pytest.mark.parametrize("variant", ("compensated", "probability_words"))
@pytest.mark.parametrize("d", (128, 256))
@pytest.mark.parametrize("support", (1, 16))
@pytest.mark.parametrize("factor", (0.25, 1.0))
@pytest.mark.parametrize("adjoint_scale", (0.01, 0.001, 0.0001, 0.00001, 0.000001))
def test_forward_and_all_vjps_with_native_control(variant, d, support, factor, adjoint_scale):
    xs = case(d, support, factor)
    scale = (d * 5 // 4) ** -0.5

    def native():
        return memory_efficient_attention(
            *(t.transpose(1, 2).contiguous() for t in xs), scale=scale
        ).transpose(1, 2)

    a = native()
    g = torch.full_like(a, adjoint_scale)
    ga = torch.autograd.grad(a, xs, g)
    control = native()
    gc = torch.autograd.grad(control, xs, g)
    for expected, observed in zip((a, *ga), (control, *gc)):
        torch.testing.assert_close(observed, expected, **TOL)
    with backend(
        "compensated_backward",
        features=frozenset((variant,)) if variant == "probability_words" else frozenset(),
    ):
        b = comp.compensated_attention(*xs, scale=scale)
        gb = torch.autograd.grad(b, xs, g)
    assert torch.equal(a, b)
    for expected, observed in zip(ga, gb):
        torch.testing.assert_close(observed, expected, **TOL)
    if adjoint_scale == 1e-6 and all(float(t.square().mean(-1).max()) <= 16.0 for t in xs):
        counts = comp.runtime_statistics()
        assert counts.get("native_range", 0) + counts.get("native_distribution", 0) == 1


@pytest.mark.parametrize("variant", ("compensated",))
def test_broader_former_limit_has_a_reproducible_failure(variant, monkeypatch):
    from gatr.primitives import _attention_distribution_guard

    monkeypatch.setattr(_attention_distribution_guard, "_MAX_DOT_BOUND", float("inf"))
    monkeypatch.setattr(_attention_distribution_guard, "_MIN_PROB_STD_RATIO", 0.0)
    selected = comp
    # Exercise the original screen: the optional signal-budget screen retains
    # its strict constants when these legacy private limits are overridden.
    monkeypatch.setattr(selected, "_RANGE_POLICY", "conservative")
    monkeypatch.setattr(selected, "_ADJOINT_RMS_SQ_LIMIT", 1e-4)
    with pytest.raises(AssertionError, match="not close"):
        test_forward_and_all_vjps_with_native_control(variant, 256, 1, 1.0, 0.01)


def test_signal_budget_screen_retains_native_for_former_counterexample(monkeypatch):
    from gatr.primitives import _attention_distribution_guard

    monkeypatch.setattr(_attention_distribution_guard, "_MAX_DOT_BOUND", float("inf"))
    monkeypatch.setattr(_attention_distribution_guard, "_MIN_PROB_STD_RATIO", 0.0)
    monkeypatch.setattr(comp, "_ADJOINT_RMS_SQ_LIMIT", 1e-4)
    monkeypatch.setattr(comp, "_RANGE_POLICY", "signal_budget")
    test_forward_and_all_vjps_with_native_control("compensated", 256, 1, 1.0, 0.01)
    assert comp.runtime_statistics().get("native_range") == 1
    assert comp.runtime_statistics().get("compensated_backward", 0) == 0
