"""Partitioned and stochastic replay preserve masks, gradients and Adam updates."""
import copy
import inspect
import pytest
import torch
from torch import nn
from gatr.layers.dropout import GradeDropout
from gatr.layers.linear import EquiLinear
from gatr.utils.module_replay import replay_modules, _REGISTRY
from gatr.utils import fused_cuda


class Stochastic(nn.Module):
    def __init__(self, grade=False):
        super().__init__()
        self.grade = grade
        self.before = EquiLinear(8, 8, 32, 32) if grade else nn.Linear(8, 11)
        self.dropout = GradeDropout(0.1) if grade else nn.Dropout(0.1)
        self.after = EquiLinear(8, 8, 32, 32) if grade else nn.Linear(11, 8)

    def forward(self, x, s=None):
        if self.grade:
            x, s = self.before(x, s)
            x, s = self.dropout(x, s)
            return self.after(x, s)
        return self.after(self.dropout(self.before(x).tanh()))


@pytest.mark.parametrize("grade", [False, True])
@pytest.mark.parametrize("stochastic_replay", [False, True])
@pytest.mark.parametrize("case", ["two_masks", "adam", "out_of_order"])
def test_dropout_rng_and_training(grade, case, stochastic_replay, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    monkeypatch.setattr(fused_cuda, "_REQUESTED", frozenset(("views",)))
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(4481)
    model = Stochastic(grade).cuda()
    native = copy.deepcopy(model)
    x = torch.randn((1, 137, 8, 16) if grade else (137, 8), device="cuda", requires_grad=True)
    s = torch.randn(1, 137, 32, device="cuda", requires_grad=True) if grade else None

    def call(m):
        out = m(x, s) if grade else m(x)
        return out if grade else (out,)

    def scalar(out):
        return sum(t.square().mean() for t in out)

    opt = [torch.optim.Adam(m.parameters(), lr=0.001) for m in (native, model)]
    with replay_modules([model], verbose=False, stochastic_replay=stochastic_replay) as controller:
        assert (model in controller.modules) == stochastic_replay
        assert len(controller.modules) == (1 if stochastic_replay else 2)
        assert inspect.signature(model.forward) == inspect.signature(native.forward)
        for step in range(4 if case == "adam" else 1):
            expected = []
            actual = []
            torch.cuda.manual_seed(7123 + step)
            expected.append(call(native))
            if case in ("two_masks", "out_of_order"):
                expected.append(call(native))
            state = torch.cuda.get_rng_state()
            torch.cuda.manual_seed(7123 + step)
            actual.append(call(model))
            if case in ("two_masks", "out_of_order"):
                actual.append(call(model))
            assert torch.equal(state, torch.cuda.get_rng_state())
            for aa, bb in zip(actual, expected):
                for a, b in zip(aa, bb):
                    torch.testing.assert_close(a, b)
            if len(actual) == 2:
                assert not torch.equal(actual[0][0], actual[1][0])
            if case == "out_of_order":
                for aa, bb in zip(actual, expected):
                    got = torch.autograd.grad(
                        scalar(aa), (x, *model.parameters()), allow_unused=True
                    )
                    ref = torch.autograd.grad(
                        scalar(bb), (x, *native.parameters()), allow_unused=True
                    )
                    for a, b in zip(got, ref):
                        if a is None or b is None:
                            assert a is b
                        else:
                            torch.testing.assert_close(a, b)
            else:
                sum(scalar(out) for out in expected).backward()
                sum(scalar(out) for out in actual).backward()
                for a, b in zip(model.parameters(), native.parameters()):
                    torch.testing.assert_close(a.grad, b.grad)
                if case == "adam":
                    for optimizer in opt:
                        optimizer.step()
                    for a, b in zip(model.parameters(), native.parameters()):
                        torch.testing.assert_close(a, b)
                    for p, q in zip(native.parameters(), model.parameters()):
                        for name in ("exp_avg", "exp_avg_sq"):
                            torch.testing.assert_close(opt[0].state[p][name], opt[1].state[q][name])
                for optimizer in opt:
                    optimizer.zero_grad(set_to_none=True)
            assert torch.equal(state, torch.cuda.get_rng_state())
        assert all(_REGISTRY[m].records for m in controller.modules)


@pytest.mark.parametrize("width", [4, 8, 16])
@pytest.mark.parametrize("stochastic", [False, True])
@pytest.mark.parametrize("cache", [False, True])
def test_stochastic_attention_plan_respects_width_tape_and_memory(
    width, stochastic, cache, monkeypatch
):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from types import SimpleNamespace
    from xformers.ops.fmha.attn_bias import BlockDiagonalMask
    from gatr.layers.attention.attention import GeometricAttention
    from gatr.primitives import _compensated_attention as attention

    model = nn.Sequential(
        GeometricAttention(
            SimpleNamespace(num_heads=4, hidden_mv_channels=width, normalizer_eps=0.001)
        ),
        nn.Dropout(0.1),
    )
    x = torch.empty(1, device="cuda")
    mask = BlockDiagonalMask.from_seqlens([5000])
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    monkeypatch.setattr(attention, "_CACHE_ENABLED", True)
    monkeypatch.setattr(attention, "_QUERY_BLOCK", 0)
    monkeypatch.setattr(attention, "_MIN_TOKENS", 4096)
    controller = replay_modules([model], stochastic_replay=stochastic, verbose=False)
    monkeypatch.setattr(controller, "cache_budget", lambda leaves: 10**12 if cache else 0)
    plan = controller.plan([x, mask], model)
    expected_cache = stochastic and cache and width == 8
    assert plan["cache"] == expected_cache
    expected_mode = (
        "auto" if expected_cache else "native_vjp" if stochastic and width == 16 else "native"
    )
    assert plan["attention"] == expected_mode
    if expected_cache:
        assert "whole stochastic replay" in plan["reason"]


@pytest.mark.parametrize("case", ["short", "no_mask", "partitioned", "explicit_native"])
def test_stochastic_native_vjp_stays_scoped(case, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from types import SimpleNamespace
    from xformers.ops.fmha.attn_bias import BlockDiagonalMask
    from gatr.layers.attention.attention import GeometricAttention
    from gatr.primitives import _compensated_attention as attention

    model = nn.Sequential(
        GeometricAttention(
            SimpleNamespace(num_heads=4, hidden_mv_channels=4, normalizer_eps=0.001)
        ),
        nn.Dropout(0.1),
    )
    x = torch.empty(1, device="cuda")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    monkeypatch.setattr(attention, "_MIN_TOKENS", 4096)
    controller = replay_modules(
        [model],
        stochastic_replay=case != "partitioned",
        attention="native" if case == "explicit_native" else "auto",
    )
    leaves = [x]
    if case != "no_mask":
        leaves.append(BlockDiagonalMask.from_seqlens([1000 if case == "short" else 5000]))
    assert controller.plan(leaves, model)["attention"] == "native"
