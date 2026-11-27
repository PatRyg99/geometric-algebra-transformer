"""Shared graph scratch must preserve interleaved and recurrent training tapes."""
from contextlib import contextmanager
from copy import deepcopy

import pytest
import torch

from gatr.layers.mlp.config import MLPConfig
from gatr.layers.mlp.mlp import GeoMLP
from gatr.utils import fused_cuda

TOL = dict(atol=1e-5, rtol=1.3e-6, equal_nan=True)


@pytest.fixture(autouse=True)
def strict():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5):
        pytest.skip("SM75 required")
    old = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_float32_matmul_precision(old)


@contextmanager
def flags(graph):
    old = fused_cuda._REQUESTED
    fused_cuda._REQUESTED = frozenset(
        ("views", "norm", "norm_fused", *(("mlp_graph", "mlp_graph_shared") if graph else ()))
    )
    try:
        yield
    finally:
        fused_cuda._REQUESTED = old


@pytest.mark.parametrize("width", (8, 16, 32))
@pytest.mark.parametrize(
    "mode", ("interleaved", "recurrent", "checkpoint", "retained", "frozen", "shape_eviction")
)
def test_multiple_live_records_accumulation_adam_and_checkpoints(width, mode):
    from torch.utils.checkpoint import checkpoint

    torch.manual_seed(4911 + width)
    base = torch.nn.ModuleList(
        [
            GeoMLP(
                MLPConfig(
                    mv_channels=[width, width, width], s_channels=[4 * width] * 3, dropout_prob=0.0
                )
            ).cuda()
            for _ in range(3)
        ]
    )
    if mode == "frozen":
        for m in base:
            next(m.parameters()).requires_grad_(False)
    models = (base, deepcopy(base))
    opts = [torch.optim.Adam(m.parameters(), lr=1e-4) for m in models]
    for step in range(3):
        sizes = (13, 17, 21) if mode == "shape_eviction" else (13, 13, 13)
        data = [
            (
                torch.randn(n, width, 16, device="cuda"),
                torch.randn(n, 4 * width, device="cuda"),
                torch.randn(1, 16, device="cuda"),
            )
            for n in sizes
        ]
        snapshots = []
        for model, opt, graph in zip(models, opts, (False, True)):
            opt.zero_grad(set_to_none=True)
            inputs = [tuple(t.detach().clone().requires_grad_() for t in row) for row in data]
            with flags(graph):
                results = []
                for index, args in enumerate(inputs):
                    module = model[0] if mode in ("recurrent", "shape_eviction") else model[index]
                    if mode == "checkpoint":
                        out = checkpoint(module, *args, use_reentrant=False)
                    else:
                        out = module(*args)
                    results.append(out)
                if mode == "shape_eviction":
                    # The first record is evicted while its outer tape is live.
                    assert not graph or len(model[0]._cuda_graph_cache) == 2
                loss = sum(t.square().mean() for row in results for t in row)
                if mode == "retained":
                    loss.backward(retain_graph=True)
                loss.backward()
            snapshots.append(
                (
                    [t.detach().clone() for row in results for t in row],
                    [t.grad.detach().clone() for row in inputs for t in row],
                )
            )
            opt.step()
        for aa, bb in zip(*snapshots):
            for a, b in zip(aa, bb):
                torch.testing.assert_close(b, a, **TOL)
        for pa, pb in zip(models[0].parameters(), models[1].parameters()):
            torch.testing.assert_close(pb, pa, **TOL)
            if pa.grad is not None:
                torch.testing.assert_close(pb.grad, pa.grad, **TOL)
            for key, a in opts[0].state[pa].items():
                torch.testing.assert_close(opts[1].state[pb][key], a, **TOL)
    models[1].load_state_dict(models[0].state_dict(), strict=True)
