"""Small-adjoint optimizer stress for the extended guard and conserved VJP."""
import sys
from pathlib import Path

import pytest
import torch

LIB = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(LIB), str(LIB / "benchmarks")]
import profile_attention_5k as profile
from check_attention_optimizer_edges import initial
from xformers.ops.fmha.attn_bias import BlockDiagonalMask

from gatr.primitives import _compensated_attention as comp


@pytest.fixture(autouse=True)
def precision(monkeypatch):
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    monkeypatch.setattr(comp, "_MIN_TOKENS", 1)


def close(a, b):
    assert bool(torch.isfinite(a).all()) and bool(torch.isfinite(b).all())
    torch.testing.assert_close(b, a, atol=1e-5, rtol=1.3e-6)


@pytest.mark.parametrize("w", [8, 16, 32])
@pytest.mark.parametrize("family", ["random", "offset_random", "cancelled_random", "rare_top"])
@pytest.mark.parametrize("factor", [0.5, 1.0])
@pytest.mark.parametrize("adjoint", [1e-8, 1e-7])
@pytest.mark.parametrize("lr,eps", [(1e-4, 1e-8), (1e-3, 1e-7)])
def test_tiny_adjoint_adam(w, family, factor, adjoint, lr, eps):
    seed = initial(33, w, family, factor)
    params = [[torch.nn.Parameter(t.clone()) for t in seed] for _ in range(2)]
    opts = [torch.optim.Adam(p, lr=lr, eps=eps) for p in params]
    mask = BlockDiagonalMask.from_seqlens([33], device="cuda")
    for step in range(9):
        results = []
        for index, mode in enumerate(("xformers", "compensated_backward-select")):
            opts[index].zero_grad(set_to_none=True)
            with profile.backend(mode):
                y = profile.operation(params[index], mask, "core")[0]
                (y.sin().sum() * adjoint).backward()
            results.append(y.detach())
        close(*results)
        for a, b in zip(*params):
            close(a.grad, b.grad)
        for opt in opts:
            opt.step()
        for a, b in zip(*params):
            close(a, b)
            for key in opts[0].state[a]:
                close(opts[0].state[a][key], opts[1].state[b][key])


def test_extended_guard_executes_on_conditioned_small_adjoint():
    torch.manual_seed(723)
    q = torch.randn(1, 4, 33, 128, device="cuda") * 0.5 + 1.85
    k = torch.randn_like(q) * 0.5 + 1.85
    v = torch.randn(1, 4, 33, 160, device="cuda") * 0.1
    g = torch.randn_like(v) * 1e-8
    assert comp._safe(q, k, v, g, scale=160**-0.5)
    assert (
        q.square().mean(-1).amax(-1) * k.square().mean(-1).amax(-1)
    ).sqrt().amax() * 128 * 160**-0.5 > 32


pytestmark = pytest.mark.usefixtures("guarded_precision")
