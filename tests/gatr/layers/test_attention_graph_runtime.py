from copy import deepcopy
from types import SimpleNamespace
import os
import pytest
import torch
from gatr.primitives import attention as primitive
from gatr.primitives import _compensated_attention as comp
from gatr.layers.attention.attention import GeometricAttention
from gatr.utils import _attention_graphs as trial, fused_cuda


@pytest.fixture(autouse=True)
def runtime_configuration(monkeypatch):
    if not torch.cuda.is_available() or not (
        fused_cuda._supported(torch.device("cuda"))
        or fused_cuda._portable_hopper_supported(torch.device("cuda"))
    ):
        pytest.skip("Qualified SM75 or opt-in SM90 CUDA stack required")
    previous = torch.get_float32_matmul_precision(), torch.backends.cuda.matmul.allow_tf32
    monkeypatch.setattr(primitive, "_ATTENTION_BACKEND", "compensated_backward")
    monkeypatch.setattr(fused_cuda, "_REQUESTED", fused_cuda._REQUESTED | {"attention_graph"})
    monkeypatch.setattr(comp, "_MIN_TOKENS", 1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    yield
    torch.set_float32_matmul_precision(previous[0])
    torch.backends.cuda.matmul.allow_tf32 = previous[1]


@pytest.mark.parametrize("width", [4, 8, 16])
@pytest.mark.parametrize("mode", ["native", "auto"])
@pytest.mark.parametrize("block", [0, 64])
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize(
    "case", ["ordinary", "repeated", "out_of_order", "higher", "unsafe", "unsafe_grad"]
)
def test_full(mode, block, case, shared, packed, width, monkeypatch):
    monkeypatch.setattr(trial, "_MODE", "centered" if mode == "auto" else "native")
    monkeypatch.setattr(comp, "_QUERY_BLOCK", block)
    torch.manual_seed(1221)
    comp.runtime_statistics(reset=True)
    layer = GeometricAttention(
        SimpleNamespace(num_heads=4, hidden_mv_channels=width, normalizer_eps=0.001)
    ).cuda()
    xs = [torch.randn(1, 4, 137, width, 16, device="cuda") * 0.3 for _ in range(3)]
    for x in xs:
        x[..., 14] = 1
    xs.extend(torch.randn(1, 4, 137, 4 * width, device="cuda") * 0.3 for _ in range(3))
    if shared:
        for index in (1, 2, 4, 5):
            xs[index] = xs[index][:, :1].contiguous()
    if case == "unsafe":
        xs[2].mul_(10)
    if packed:
        xs = [x.squeeze(0) for x in xs]
    for x in xs:
        x.requires_grad_()
    targets = (*xs, *layer.parameters())
    reference = trial.native_outputs(layer, xs, None, higher=case == "higher")
    out = layer(*xs)
    if case == "out_of_order":
        other = layer(*(v + 0.01 for v in xs))
    for a, b in zip(out, reference):
        torch.testing.assert_close(a, b)
    seeds = [
        torch.randn_like(a) * (1.0 if case in ("higher", "unsafe_grad") else 1e-8) for a in out
    ]
    native = torch.autograd.grad(reference, targets, seeds, create_graph=case == "higher")
    actual = torch.autograd.grad(
        out, targets, seeds, create_graph=case == "higher", retain_graph=case == "repeated"
    )
    for a, b in zip(actual, native):
        torch.testing.assert_close(a, b)
    if case == "repeated":
        again = torch.autograd.grad(out, targets, seeds)
        for a, b in zip(actual, again):
            torch.testing.assert_close(a, b)
    if case == "higher":
        aa = torch.autograd.grad(sum(v.square().sum() for v in actual), targets, allow_unused=True)
        bb = torch.autograd.grad(sum(v.square().sum() for v in native), targets, allow_unused=True)
        for a, b in zip(aa, bb):
            if a is not None:
                torch.testing.assert_close(a, b)
    deepcopy(layer)
    counts = comp.runtime_statistics()
    if case != "unsafe" or mode == "native":
        assert counts.get("full_attention_graph_forward", 0) > 0
