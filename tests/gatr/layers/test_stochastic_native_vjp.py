"""Whole stochastic attention tapes preserve RNG, gradients and optimizer state."""
import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from xformers.ops.fmha.attn_bias import BlockDiagonalMask

from gatr.layers.attention.attention import GeometricAttention
from gatr.layers.dropout import GradeDropout
from gatr.primitives import attention as primitive, _compensated_attention as comp
from gatr.utils import fused_cuda
from gatr.utils import _attention_graph_context as execution
from gatr.utils.module_replay import replay_modules, _REGISTRY


class StochasticAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.attention = GeometricAttention(
            SimpleNamespace(num_heads=4, hidden_mv_channels=width, normalizer_eps=0.001)
        )
        self.dropout = GradeDropout(0.1)

    def forward(self, *xs, attention_mask=None):
        mv, s = self.attention(*xs, attention_mask=attention_mask)
        return self.dropout(mv, s)


@pytest.mark.parametrize("width", [4, 16])
@pytest.mark.parametrize(
    "case", ["adam", "partial", "repeated", "higher", "unsafe", "out_of_order"]
)
def test_stochastic_native_vjp(width, case, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    monkeypatch.setattr(comp, "_MIN_TOKENS", 1)
    monkeypatch.setattr(comp, "_WORD_ONLY", True)
    monkeypatch.setattr(comp, "_RANGE_POLICY", "signal_budget")
    monkeypatch.setattr(fused_cuda, "_REQUESTED", frozenset(("views", "active_grade")))
    # Execute the portable planner on local hardware without lying to Triton
    # about the physical architecture it must compile for.
    monkeypatch.setattr(replay_modules, "native_stochastic_attention", lambda self, device: True)
    torch.manual_seed(8263 + width)
    model = StochasticAttention(width).cuda()
    native = copy.deepcopy(model)
    xs = [torch.randn(1, 4 if i == 0 else 1, 137, width, 16, device="cuda") * 0.3 for i in range(3)]
    for t in xs:
        t[..., 14] = 1
    xs += [
        torch.randn(1, 4 if i == 0 else 1, 137, 4 * width, device="cuda") * 0.3 for i in range(3)
    ]
    for t in xs:
        t.requires_grad_()
    mask = BlockDiagonalMask.from_seqlens([137])
    optimizers = [torch.optim.Adam(m.parameters(), lr=1e-4) for m in (native, model)]
    with replay_modules([model], stochastic_replay=True, verbose=False):
        for step in range(11 if case == "adam" else 1):
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
            torch.manual_seed(5917 + step)
            monkeypatch.setattr(
                primitive, "_ATTENTION_BACKEND", "compact" if case == "higher" else "xformers"
            )
            mode = execution.MODE.set("math") if case == "higher" else None
            try:
                expected = [native(*xs, attention_mask=mask)]
            finally:
                if mode is not None:
                    execution.MODE.reset(mode)
            if case == "out_of_order":
                expected.append(native(*xs, attention_mask=mask))
            rng = torch.cuda.get_rng_state()
            torch.manual_seed(5917 + step)
            monkeypatch.setattr(primitive, "_ATTENTION_BACKEND", "compensated_backward")
            actual = [model(*xs, attention_mask=mask)]
            if case == "out_of_order":
                actual.append(model(*xs, attention_mask=mask))
            assert torch.equal(rng, torch.cuda.get_rng_state())
            record = next(iter(_REGISTRY[model].records.values()))
            assert record.plan["attention"] == ("native" if width == 4 else "native_vjp")
            assert record.stochastic and not record.plan["cache"]
            for got, want in zip(actual, expected):
                for a, b in zip(got, want):
                    torch.testing.assert_close(a, b)
                seeds = [torch.randn_like(t) * (1 if case == "unsafe" else 1e-8) for t in got]
                backward_rng = torch.cuda.get_rng_state()
                if case == "partial":
                    got, want, seeds = got[:1], want[:1], seeds[:1]
                higher = case == "higher"
                targets = (*xs, *model.parameters())
                aa = torch.autograd.grad(
                    got, targets, seeds, create_graph=higher, retain_graph=case == "repeated"
                )
                bb = torch.autograd.grad(
                    want, (*xs, *native.parameters()), seeds, create_graph=higher
                )
                for a, b in zip(aa, bb):
                    torch.testing.assert_close(a, b)
                assert torch.equal(backward_rng, torch.cuda.get_rng_state())
                if higher:
                    second = torch.autograd.grad(sum(t.square().sum() for t in aa), targets)
                    reference = torch.autograd.grad(
                        sum(t.square().sum() for t in bb), (*xs, *native.parameters())
                    )
                    for a, b in zip(second, reference):
                        torch.testing.assert_close(a, b)
                if case == "repeated":
                    for a, b in zip(torch.autograd.grad(got, targets, seeds), bb):
                        torch.testing.assert_close(a, b)
                if case == "adam":
                    for params, grads, optimizer in (
                        (native.parameters(), bb[len(xs) :], optimizers[0]),
                        (model.parameters(), aa[len(xs) :], optimizers[1]),
                    ):
                        for p, g in zip(params, grads):
                            p.grad = g
                        optimizer.step()
                    for p, q in zip(native.parameters(), model.parameters()):
                        torch.testing.assert_close(q, p)
                        for name in optimizers[0].state[p]:
                            torch.testing.assert_close(
                                optimizers[1].state[q][name], optimizers[0].state[p][name]
                            )
