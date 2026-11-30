import pytest
import torch
from types import SimpleNamespace
from gatr.layers.attention.attention import GeometricAttention
from gatr.utils.module_replay import replay_modules, _REGISTRY
from gatr.utils import _attention_graphs as reference, fused_cuda
from gatr.primitives import attention as primitive, _compensated_attention as comp


@pytest.mark.parametrize("width", [4, 8, 16])
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("case", ["ordinary", "repeated", "unsafe_grad", "higher"])
def test_native_vjp(width, shared, case, monkeypatch):
    monkeypatch.setattr(comp, "_MIN_TOKENS", 1)
    monkeypatch.setattr(comp, "_RANGE_POLICY", "signal_budget")
    monkeypatch.setattr(comp, "_WORD_ONLY", True)
    monkeypatch.setattr(comp, "_FORWARD_POLICY", "cached")
    monkeypatch.setattr(primitive, "_ATTENTION_BACKEND", "compact")
    monkeypatch.setattr(fused_cuda, "_REQUESTED", frozenset(("views",)))
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(2451 + width)
    module = GeometricAttention(
        SimpleNamespace(num_heads=4, hidden_mv_channels=width, normalizer_eps=0.001)
    ).cuda()
    xs = [torch.randn(1, 4, 137, width, 16, device="cuda") * 0.3 for _ in range(3)]
    for x in xs:
        x[..., 14] = 1
    xs.extend(torch.randn(1, 4, 137, width * 4, device="cuda") * 0.3 for _ in range(3))
    if shared:
        for i in (1, 2, 4, 5):
            xs[i] = xs[i][:, :1].contiguous()
    for x in xs:
        x.requires_grad_()
    targets = (*xs, *module.parameters())
    expected = reference.native_outputs(module, xs, None, higher=case == "higher")
    with replay_modules([module]):
        actual = module(*xs)
        assert _REGISTRY[module].records
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b)
        g = [
            torch.randn_like(a) * (1 if case in ("unsafe_grad", "higher") else 1e-8) for a in actual
        ]
        aa = torch.autograd.grad(
            actual, targets, g, create_graph=case == "higher", retain_graph=case == "repeated"
        )
        bb = torch.autograd.grad(expected, targets, g, create_graph=case == "higher")
        for a, b in zip(aa, bb):
            torch.testing.assert_close(a, b)
        if case == "repeated":
            for a, b in zip(torch.autograd.grad(actual, targets, g), bb):
                torch.testing.assert_close(a, b)
        if case == "higher":
            aaa = torch.autograd.grad(sum(a.square().sum() for a in aa), targets, allow_unused=True)
            bbb = torch.autograd.grad(sum(b.square().sum() for b in bb), targets, allow_unused=True)
            for a, b in zip(aaa, bbb):
                if a is not None:
                    torch.testing.assert_close(a, b)
