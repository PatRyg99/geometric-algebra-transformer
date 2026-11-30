"""Checkpoint replay must retain the selected native-forward/VJP operation."""
import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from gatr.layers.attention.attention import GeometricAttention
from gatr.primitives import attention as primitive, _compensated_attention as comp
from gatr.utils import _attention_graph_context as execution, fused_cuda
from gatr.utils.module_replay import replay_modules


class CheckpointAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self._checkpoint_attn = True
        self.attention = GeometricAttention(
            SimpleNamespace(num_heads=4, hidden_mv_channels=16, normalizer_eps=0.001)
        )

    def forward(self, *xs):
        return checkpoint(self.attention, *xs, use_reentrant=False)


@pytest.mark.parametrize("case", ["ordinary", "higher", "unsafe_grad", "accumulation"])
@pytest.mark.parametrize("after_close", [False, True])
def test_checkpoint_native_forward_and_guarded_backward(case, after_close, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    monkeypatch.setattr(fused_cuda, "_REQUESTED", frozenset(("views", "attention_graph")))
    monkeypatch.setattr(comp, "_MIN_TOKENS", 1)
    monkeypatch.setattr(comp, "_WORD_ONLY", True)
    monkeypatch.setattr(comp, "_RANGE_POLICY", "signal_budget")
    torch.manual_seed(7861)
    model = CheckpointAttention().cuda()
    native = copy.deepcopy(model)
    xs = [torch.randn(1, 4, 137, 16, 16, device="cuda") * 0.3 for _ in range(3)]
    for x in xs:
        x[..., 14] = 1
    xs += [torch.randn(1, 4, 137, 64, device="cuda") * 0.3 for _ in range(3)]
    for x in xs:
        x.requires_grad_()
    monkeypatch.setattr(primitive, "_ATTENTION_BACKEND", "xformers")
    with replay_modules([native], verbose=False):
        if case == "higher":
            from gatr.utils._attention_graphs import native_outputs

            monkeypatch.setattr(primitive, "_ATTENTION_BACKEND", "compact")
            expected = native_outputs(native.attention, xs, None, higher=True)
        else:
            expected = native(*xs)
        seeds = [torch.randn_like(t) * (1 if case == "unsafe_grad" else 1e-8) for t in expected]
        gradients = torch.autograd.grad(
            expected, (*xs, *native.parameters()), seeds, create_graph=case == "higher"
        )
    comp.runtime_statistics(reset=True)
    monkeypatch.setattr(primitive, "_ATTENTION_BACKEND", "compensated_backward")
    with replay_modules([model], verbose=False) as controller:
        actual = model(*xs)
        if after_close:
            controller.close()
        got = torch.autograd.grad(
            actual,
            (*xs, *model.parameters()),
            seeds,
            create_graph=case == "higher",
            retain_graph=case in ("accumulation", "higher"),
        )
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b)
        for a, b in zip(got, gradients):
            torch.testing.assert_close(a, b)
        if case == "higher":
            aa = torch.autograd.grad(sum(t.square().sum() for t in got), (*xs, *model.parameters()))
            bb = torch.autograd.grad(
                sum(t.square().sum() for t in gradients), (*xs, *native.parameters())
            )
            for a, b in zip(aa, bb):
                torch.testing.assert_close(a, b)
        if case == "accumulation":
            torch.autograd.backward(actual, seeds)
            for x, g in zip((*xs, *model.parameters()), gradients):
                torch.testing.assert_close(x.grad, g)
    counts = comp.runtime_statistics()
    assert counts.get("checkpoint_native_vjp_forward", 0) > 0
    if case in ("ordinary", "accumulation"):
        assert counts.get("compensated_backward", 0) > 0
    if case == "unsafe_grad":
        assert counts.get("native_range", 0) > 0


@pytest.mark.parametrize("width", [4, 8, 16])
def test_checkpoint_family_selection_stays_scoped(width, monkeypatch):
    monkeypatch.setattr(primitive, "_ATTENTION_BACKEND", "compensated_backward")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    x = torch.empty(1, 4, 3, width, 16, device="cuda")
    assert execution.checkpoint_mode(x) == ("checkpoint_vjp" if width == 16 else "native")
    assert execution.checkpoint_mode(x.to(torch.bfloat16)) == "native"
    with torch.autocast("cuda"):
        assert execution.checkpoint_mode(x) == "native"
