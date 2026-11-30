"""Stochastic tapes preserve masks even when gradients require recomputation."""
import copy

import pytest
import torch
from torch import nn

from gatr.layers.dropout import GradeDropout
from gatr.utils import fused_cuda
from gatr.utils.module_replay import _REGISTRY, replay_modules


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(16, 16)
        self.dropout = GradeDropout(0.1)

    def forward(self, x):
        x = self.linear(x)
        mv, scalars = self.dropout(x, x[..., 0])
        return mv.tanh(), scalars.sin()


@pytest.mark.parametrize("active_grade", [False, True])
@pytest.mark.parametrize(
    "case", ["ordinary", "partial", "repeated", "higher", "out_of_order", "after_close"]
)
def test_stochastic_tape_ownership(active_grade, case, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    monkeypatch.setattr(
        fused_cuda,
        "_REQUESTED",
        frozenset(("views", "active_grade") if active_grade else ("views",)),
    )
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(8139)
    model = Model().cuda()
    native = copy.deepcopy(model)
    x = torch.randn(2, 13, 8, 16, device="cuda", requires_grad=True)
    torch.cuda.manual_seed(9013)
    expected = [native(x)]
    if case == "out_of_order":
        expected.append(native(x + 0.01))
    expected_rng = torch.cuda.get_rng_state()
    torch.cuda.manual_seed(9013)
    with replay_modules(
        [model], attention="native", stochastic_replay=True, verbose=False
    ) as controller:
        actual = [model(x)]
        assert next(iter(_REGISTRY[model].records.values())).stochastic
        if case == "out_of_order":
            actual.append(model(x + 0.01))
        assert torch.equal(expected_rng, torch.cuda.get_rng_state())
        if case == "after_close":
            controller.close()
        for a, b in zip(actual, expected):
            for aa, bb in zip(a, b):
                torch.testing.assert_close(aa, bb)
            slots = [0] if case == "partial" else [0, 1]
            seeds = [torch.ones_like(a[i]) * 1e-5 for i in slots]
            higher = case == "higher"
            ref = torch.autograd.grad(
                [b[i] for i in slots], (x, *native.parameters()), seeds, create_graph=higher
            )
            got = torch.autograd.grad(
                [a[i] for i in slots],
                (x, *model.parameters()),
                seeds,
                create_graph=higher,
                retain_graph=case == "repeated",
            )
            for aa, bb in zip(got, ref):
                torch.testing.assert_close(aa, bb)
            if case == "repeated":
                again = torch.autograd.grad([a[i] for i in slots], (x, *model.parameters()), seeds)
                for aa, bb in zip(again, ref):
                    torch.testing.assert_close(aa, bb)
            if higher:
                ga = torch.autograd.grad(
                    sum(t.square().sum() for t in got), (x, *model.parameters())
                )
                gb = torch.autograd.grad(
                    sum(t.square().sum() for t in ref), (x, *native.parameters())
                )
                for aa, bb in zip(ga, gb):
                    torch.testing.assert_close(aa, bb)
            assert torch.equal(expected_rng, torch.cuda.get_rng_state())
