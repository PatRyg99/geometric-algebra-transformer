"""Coupled scalar/MV training near Adam epsilon, including reference channels."""
import copy

import pytest
import torch

from gatr.layers.linear import EquiLinear
from gatr.primitives import linear, _packed_projection_adjoint as adjoint
from gatr.utils.module_replay import replay_modules, runtime_statistics


class TwoProjections(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.first = EquiLinear(width + 1, 2 * width, 4 * width, 8 * width)
        self.second = EquiLinear(2 * width + 1, width, 8 * width, 4 * width)

    @staticmethod
    def reference(mv):
        point = torch.zeros_like(mv[..., :1, :])
        point[..., 14] = 1
        return torch.cat((mv, point), dim=-2)

    def forward(self, mv, scalar):
        mv, scalar = self.first(self.reference(mv), scalar)
        return self.second(self.reference(torch.tanh(mv)), torch.tanh(scalar))


@pytest.mark.parametrize("width", [16, 32])
def test_101_adam_updates_with_four_times_scalars(width, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    monkeypatch.setattr(linear, "_PACKED_ADJOINT_ENABLED", True)
    monkeypatch.setattr(adjoint, "ENABLED", True)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(66734 + width)
    native = TwoProjections(width).cuda().train()
    candidate = copy.deepcopy(native)
    variants = [
        (
            torch.randn(509, width, 16, device="cuda") * 0.1,
            torch.randn(509, 4 * width, device="cuda") * 0.1,
        )
        for _ in range(3)
    ]
    optimizers = [torch.optim.Adam(m.parameters(), lr=1e-4) for m in (native, candidate)]
    runtime_statistics(reset=True)
    with replay_modules([candidate], attention="native", verbose=False):
        for update in range(101):
            data = variants[update % 3]
            for model, optimizer in zip((native, candidate), optimizers):
                optimizer.zero_grad(set_to_none=True)
                outputs = model(*data)
                loss = sum(t.square().mean() for t in outputs) * 1e-6
                loss.backward()
                optimizer.step()
            for (name, a), (other, b) in zip(
                native.named_parameters(), candidate.named_parameters()
            ):
                assert name == other
                torch.testing.assert_close(a, b, atol=1e-5, rtol=1.3e-6)
                torch.testing.assert_close(a.grad, b.grad, atol=1e-5, rtol=1.3e-6)
                aa, bb = optimizers[0].state[a], optimizers[1].state[b]
                assert aa.keys() == bb.keys()
                for key in aa:
                    torch.testing.assert_close(aa[key], bb[key], atol=1e-5, rtol=1.3e-6)
        stats = runtime_statistics()
    assert stats.get("backward_replays", 0) == 101
    assert stats.get("native_backward_recomputes", 0) == 0
    assert adjoint.COUNTS["sparse_dx"] > 0
    assert adjoint.COUNTS["sparse_dw"] > 0
