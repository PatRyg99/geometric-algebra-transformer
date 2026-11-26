"""Verify exact normalization and the differentiable fallback at each project width."""

import pytest
import torch

from gatr.primitives import normalization


@pytest.fixture(autouse=True)
def deterministic_backward():
    original = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        with torch.autograd.set_multithreading_enabled(False):
            yield
    finally:
        torch.use_deterministic_algorithms(original)


@pytest.mark.parametrize("width", (8, 16, 32))
@pytest.mark.parametrize("layout", ("regular", "strided", "special", "tensor_gain"))
def test_gain_one_normalization(monkeypatch, width, layout):
    if not torch.cuda.is_available():
        pytest.skip("the fast path is CUDA only")
    torch.manual_seed(width)
    x = torch.randn(9, width, 32 if layout == "strided" else 16, device="cuda")
    if layout == "strided":
        x = x[..., ::2]
    if layout == "special":
        values = torch.tensor(
            [0x7FC00001, 0x7F800001, 0x7FC00EEE, 0, -2147483648, 1, -2147483647, 0x7F800000],
            dtype=torch.int32,
            device=x.device,
        )
        x[0, 0, :8] = values.view(torch.float32)
    x.requires_grad_()
    gain = torch.tensor(1.0, device=x.device) if layout == "tensor_gain" else 1.0

    def run(enabled):
        monkeypatch.setattr(
            normalization, "fused_cuda_enabled", lambda name, device: enabled and name == "norm"
        )
        with torch.no_grad():
            inference = normalization.equi_layer_norm(x, gain=gain)
        y = normalization.equi_layer_norm(x, gain=gain)
        first = torch.autograd.grad(y.square().mean() + (x.sin() * x).mean(), x, create_graph=True)[
            0
        ]
        second = torch.autograd.grad(first.sum(), x)[0]
        return inference, y, first, second

    for phase, (native, optimized) in enumerate(zip(run(False), run(True))):
        assert torch.equal(
            native.detach().contiguous().view(torch.uint8),
            optimized.detach().contiguous().view(torch.uint8),
        ), phase
