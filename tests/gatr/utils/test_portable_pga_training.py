"""Portable owned PGA backward must match complete Native training updates."""
import copy

import pytest
import torch

from gatr.layers.mlp.config import MLPConfig
from gatr.layers.mlp.mlp import GeoMLP
from gatr.utils import fused_cuda, _graph_algebra as algebra
from gatr.primitives import _native_pga_order as order
from gatr.utils.module_replay import replay_modules, _REGISTRY


@pytest.mark.parametrize("dropout", [0.0, 0.1])
def test_31_adam_updates_with_owned_sparse_pga_backward(dropout, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(99171)
    model = GeoMLP(
        MLPConfig(mv_channels=[8, 16, 8], s_channels=[32, 64, 32], dropout_prob=dropout)
    ).cuda()
    native = copy.deepcopy(model)
    x = torch.randn(1, 137, 8, 16, device="cuda") * 0.3
    s = torch.randn(1, 137, 32, device="cuda") * 0.3
    reference = torch.randn(1, 1, 1, 16, device="cuda")
    reference[..., 14] = 1
    optimizers = [torch.optim.Adam(m.parameters(), lr=1e-3) for m in (native, model)]
    with replay_modules([model], stochastic_replay=dropout > 0, verbose=False):
        for step in range(31):
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
            monkeypatch.setattr(fused_cuda, "_REQUESTED", frozenset())
            torch.manual_seed(971 + step)
            expected = native(x, s, reference_mv=reference)
            sum(t.square().mean() for t in expected).backward()
            expected_rng = torch.cuda.get_rng_state()
            monkeypatch.setattr(
                fused_cuda,
                "_REQUESTED",
                frozenset(
                    (
                        "views",
                        "mlp_graph_sparse",
                        "pga_native_order",
                        "gp_backward",
                        "join_backward",
                        "active_grade",
                    )
                ),
            )
            torch.manual_seed(971 + step)
            actual = model(x, s, reference_mv=reference)
            sum(t.square().mean() for t in actual).backward()
            assert torch.equal(expected_rng, torch.cuda.get_rng_state())
            for a, b in zip(actual, expected):
                torch.testing.assert_close(a, b)
            for a, b in zip(model.parameters(), native.parameters()):
                torch.testing.assert_close(a.grad, b.grad)
            for optimizer in optimizers:
                optimizer.step()
            for p, q in zip(native.parameters(), model.parameters()):
                torch.testing.assert_close(q, p)
                for name in optimizers[0].state[p]:
                    torch.testing.assert_close(
                        optimizers[1].state[q][name], optimizers[0].state[p][name]
                    )
        assert _REGISTRY[model].records
    assert order.COUNTS.get("captured_backward_calls", 0) > 0
