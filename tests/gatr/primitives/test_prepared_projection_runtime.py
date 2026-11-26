"""Exercise the fixed-weight projection context through EquiLinear.forward."""

from contextlib import ExitStack

import pytest
import torch

from gatr.layers.linear import EquiLinear
from gatr.primitives.linear import _PREPARED_WEIGHTS, prepared_equi_linear


@pytest.mark.parametrize("width", (8, 16, 32))
@pytest.mark.parametrize("layout", ("strided", "plain", "inference", "special", "autocast_setup"))
def test_prepared_projection_exact_and_invalidates(width, layout):
    if not torch.cuda.is_available():
        pytest.skip("prepared projection uses CUDA")
    torch.manual_seed(width)
    layer = EquiLinear(width, width + 1, 4 * width, 4 * width).cuda().eval()
    stride = 2 if layout == "strided" else 1
    x = torch.randn(9, width, 16 * stride, device="cuda")[..., ::stride]
    s = torch.randn(9, 4 * width, device="cuda")
    if layout == "special":
        x[0, 0, :5] = torch.tensor([float("nan"), float("inf"), -float("inf"), -0.0, 1e-39])

    def bits(tensor):
        return tensor.detach().contiguous().reshape(-1).view(torch.uint8)

    with torch.inference_mode(mode=layout == "inference"), torch.no_grad():
        native = layer(x, s)
        with ExitStack() as prepared:
            with torch.autocast("cuda", enabled=layout == "autocast_setup"):
                prepared.enter_context(prepared_equi_linear(layer))
            assert id(layer.weight) in _PREPARED_WEIGHTS.get()
            actual = layer(x, s)
            with torch.inference_mode(False), torch.no_grad():
                layer.weight.add_(0.125)
            updated = layer(x, s)
        fresh = layer(x, s)
    assert _PREPARED_WEIGHTS.get() is None
    assert all(torch.equal(bits(a), bits(b)) for a, b in zip(native, actual))
    assert all(torch.equal(bits(a), bits(b)) for a, b in zip(updated, fresh))


def test_prepare_requires_eval():
    with pytest.raises(ValueError, match=r"model\.eval"):
        with prepared_equi_linear(EquiLinear(8, 8, 32, 32)):
            pytest.fail("the training module should be rejected")
