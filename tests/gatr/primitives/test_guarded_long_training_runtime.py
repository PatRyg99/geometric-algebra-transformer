"""Changing-data / accumulated-gradient validation of projected attention."""
from copy import deepcopy

import pytest
import torch
from xformers.ops import memory_efficient_attention
from xformers.ops.fmha.attn_bias import BlockDiagonalMask

from gatr.primitives import _compensated_attention as comp


class Projected(torch.nn.Module):
    def __init__(self, w):
        super().__init__()
        self.q = torch.nn.Linear(16, 4 * 8 * w)
        self.k = torch.nn.Linear(16, 8 * w)
        self.v = torch.nn.Linear(16, 10 * w)
        self.out = torch.nn.Linear(4 * 10 * w, 4)
        with torch.no_grad():
            self.q.bias.fill_(1.8)
            self.k.bias.zero_()
            self.k.weight.add_(0.075)

    def forward(self, x, mask, fast):
        n = x.shape[1]
        q = self.q(x).view(1, n, 4, -1).transpose(1, 2)
        k = self.k(x).unsqueeze(1).expand(-1, 4, -1, -1)
        v = self.v(x).unsqueeze(1).expand(-1, 4, -1, -1)
        if fast:
            y = comp.compensated_attention(q, k, v, mask, v.shape[-1] ** -0.5)
        else:
            y = None
        if y is None:
            y = memory_efficient_attention(
                q.transpose(1, 2).contiguous(),
                k.transpose(1, 2).contiguous(),
                v.transpose(1, 2).contiguous(),
                attn_bias=mask,
                scale=v.shape[-1] ** -0.5,
            ).transpose(1, 2)
        return self.out(y.transpose(1, 2).reshape(1, n, -1))


def close(a, b):
    assert bool(torch.isfinite(a).all()) and bool(torch.isfinite(b).all())
    torch.testing.assert_close(b, a)


@pytest.mark.parametrize("w", [8, 16, 32])
@pytest.mark.parametrize("accumulation", [1, 4])
@pytest.mark.parametrize("adjoint", [1e-7, 1e-5])
@pytest.mark.parametrize("low_values", [False, True])
def test_changing_data_101_updates(w, accumulation, adjoint, low_values, monkeypatch):
    monkeypatch.setattr(comp, "_MIN_TOKENS", 1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(9301 + w)
    model = Projected(w).cuda()
    if low_values:
        with torch.no_grad():
            model.v.weight.mul_(0.2)
            model.v.bias.mul_(0.2)
    models = [model, deepcopy(model)]
    opts = [torch.optim.Adam(m.parameters(), lr=1e-4) for m in models]
    mask = BlockDiagonalMask.from_seqlens([17, 33], device="cuda")
    counts = comp.runtime_statistics(reset=True)
    for step in range(101):
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        for micro in range(accumulation):
            x = torch.randn(1, 50, 16, device="cuda") * 0.2 + 1.5
            results = []
            for index, m in enumerate(models):
                y = m(x, mask, bool(index))
                (y.sin().sum() * adjoint / accumulation).backward()
                results.append(y.detach())
            close(*results)
        for a, b in zip(models[0].parameters(), models[1].parameters()):
            close(a.grad, b.grad)
        for opt in opts:
            opt.step()
        for a, b in zip(models[0].parameters(), models[1].parameters()):
            close(a, b)
            for key in opts[0].state[a]:
                close(opts[0].state[a][key], opts[1].state[b][key])
    counts = comp.runtime_statistics()
    assert (
        counts.get("compensated_backward", 0) + counts.get("cached_compensated_backward", 0) > 0
    ), counts
    if low_values and comp._FORWARD and w in (8, 16):
        assert counts.get("streaming_forward", 0) + counts.get("cached_forward", 0) > 0, counts


pytestmark = pytest.mark.usefixtures("guarded_precision")
