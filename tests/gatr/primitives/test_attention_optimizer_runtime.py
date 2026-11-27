"""Native derivatives for nearly uniform keys, including Adam trajectories."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "benchmarks"))
import profile_attention_5k as profile
import pytest
import torch
from check_attention_optimizer_edges import initial
from xformers.ops.fmha.attn_bias import BlockDiagonalMask

from gatr.primitives import _compensated_attention as comp


@pytest.fixture(autouse=True)
def strict(monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5):
        pytest.skip("SM75 required")
    old = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    monkeypatch.setattr(comp, "_MIN_TOKENS", 1)
    monkeypatch.setattr(comp, "_FORWARD", False)
    yield
    torch.set_float32_matmul_precision(old)


@pytest.mark.parametrize("backend", ("compensated_backward-select",))
@pytest.mark.parametrize("w", (8, 16, 32))
@pytest.mark.parametrize("case", ("concentrated", "coherent", "cancellation"))
@pytest.mark.parametrize("lr", (1e-4, 1e-3))
@pytest.mark.parametrize("orthogonal", (False, True))
@pytest.mark.parametrize("outliers", (0, 2))
def test_near_tie_adam_outputs_gradients_parameters_and_states(
    backend, w, case, lr, orthogonal, outliers
):
    mask = BlockDiagonalMask.from_seqlens([17], device="cuda")
    seed = initial(17, w, case, 1.0, orthogonal, outliers)
    params = [[torch.nn.Parameter(x.clone()) for x in seed] for _ in range(2)]
    opts = [torch.optim.Adam(xs, lr=lr, eps=1e-7) for xs in params]

    def close(a, b):
        assert profile.comparison(a, b)["passed"]

    for step in range(9):
        outputs = []
        for side in (0, 1):
            opts[side].zero_grad(set_to_none=True)
            with profile.backend(backend if side else "xformers"):
                out = profile.operation(params[side], mask, "core")[0]
                (out.sin().sum() * 1e-6).backward()
            outputs.append(out.detach())
        close(*outputs)
        for a, b in zip(*params):
            close(a.grad, b.grad)
        if step == 8:
            break
        for opt in opts:
            opt.step()
        for a, b in zip(*params):
            close(a, b)
            for key in opts[0].state[a]:
                close(opts[0].state[a][key], opts[1].state[b][key])
