"""Replay ownership, live weights, checkpoint compatibility and fallback contracts."""
import copy
from functools import partial
from types import SimpleNamespace

import pytest
import torch
from xformers.ops.fmha.attn_bias import BlockDiagonalMask

from gatr.layers.attention.attention import GeometricAttention
from gatr.primitives import _compensated_attention as attention
from gatr.primitives import attention as primitive
from gatr.utils import _attention_graphs as replay, fused_cuda
from gatr.utils.cuda_graphs import clear_cuda_graph_cache


@pytest.fixture
def setup(monkeypatch):
    if not torch.cuda.is_available() or not (
        fused_cuda._supported(torch.device("cuda"))
        or fused_cuda._portable_hopper_supported(torch.device("cuda"))
    ):
        pytest.skip("Qualified SM75 or opt-in SM90 CUDA stack required")
    old = torch.get_float32_matmul_precision(), torch.backends.cuda.matmul.allow_tf32
    monkeypatch.setattr(fused_cuda, "_REQUESTED", fused_cuda._REQUESTED | {"attention_graph"})
    monkeypatch.setattr(primitive, "_ATTENTION_BACKEND", "compensated_backward")
    monkeypatch.setattr(replay, "_MODE", "native")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(26691)
    layer = GeometricAttention(
        SimpleNamespace(num_heads=4, hidden_mv_channels=4, normalizer_eps=0.001)
    ).cuda()
    xs = [torch.randn(4, 41, 4, 16, device="cuda") * 0.1 for _ in range(3)]
    for value in xs:
        value[..., 14] = 1
    xs += [torch.randn(4, 41, 16, device="cuda") * 0.1 for _ in range(3)]
    xs = [value.requires_grad_() for value in xs]
    yield layer, xs
    torch.set_float32_matmul_precision(old[0])
    torch.backends.cuda.matmul.allow_tf32 = old[1]


def test_live_parameters_changing_inputs_and_adam(setup):
    layer, xs = setup
    native = copy.deepcopy(layer)
    optimizers = [torch.optim.Adam(module.parameters(), lr=0.001) for module in (native, layer)]
    original_keys = tuple(layer.state_dict())
    for step in range(5):
        values = [(t + step * 0.003).detach().requires_grad_() for t in xs]
        reference_values = [t.detach().clone().requires_grad_() for t in values]
        expected = replay.native_outputs(native, reference_values, None)
        actual = layer(*values)
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b)
        for out in (expected, actual):
            sum(t.square().mean() for t in out).backward()
        for a, b in zip(layer.parameters(), native.parameters()):
            torch.testing.assert_close(a.grad, b.grad)
        for optimizer in optimizers:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        for a, b in zip(layer.parameters(), native.parameters()):
            torch.testing.assert_close(a, b)
    assert tuple(layer.state_dict()) == original_keys
    assert layer.__dict__.get("_geometric_graph_cache")
    layer.load_state_dict(native.state_dict(), strict=True)
    for a, b in zip(layer(*xs), replay.native_outputs(native, xs, None)):
        torch.testing.assert_close(a, b)
    assert "_geometric_graph_cache" not in copy.deepcopy(layer).__dict__
    clear_cuda_graph_cache(layer)
    assert "_geometric_graph_cache" not in layer.__dict__


@pytest.mark.parametrize("scalar_only", [True, False])
def test_unused_output_gradient(setup, scalar_only):
    layer, xs = setup
    expected = replay.native_outputs(layer, xs, None)
    actual = layer(*xs)
    index = int(scalar_only)
    targets = (*xs, *layer.parameters())
    reference = torch.autograd.grad(expected[index].sum(), targets, allow_unused=True)
    grads = torch.autograd.grad(actual[index].sum(), targets, allow_unused=True)
    for a, b in zip(grads, reference):
        if b is None:
            assert a is None
        else:
            torch.testing.assert_close(a, b)


def test_mask_and_normalizer_changes_invalidate_record(setup):
    layer, xs = setup
    for mask in (
        None,
        BlockDiagonalMask.from_seqlens([41]),
        BlockDiagonalMask.from_seqlens([17, 24]),
    ):
        for a, b in zip(layer(*xs, attention_mask=mask), replay.native_outputs(layer, xs, mask)):
            torch.testing.assert_close(a, b)
    assert len(layer._geometric_graph_cache) <= 2
    layer.normalizer = partial(primitive._lin_square_normalizer, epsilon=0.01)
    for a, b in zip(layer(*xs), replay.native_outputs(layer, xs, None)):
        torch.testing.assert_close(a, b)
    layer.to("cuda")
    assert "_geometric_graph_cache" not in layer.__dict__


@pytest.mark.parametrize(
    "case", ["hooks", "custom_normalizer", "memory", "no_grad", "deterministic", "off"]
)
def test_fallbacks_do_not_create_graph(setup, case, monkeypatch):
    layer, xs = setup
    seen = []
    if case == "hooks":
        layer.register_forward_hook(lambda *args: seen.append(1))
    elif case == "custom_normalizer":
        layer.normalizer = lambda value: primitive._lin_square_normalizer(value, epsilon=0.001)
    elif case == "memory":
        monkeypatch.setattr(attention, "_CACHE_MEMORY_MB", 1)
    elif case == "off":
        monkeypatch.setattr(replay, "_MODE", "off")
    old = torch.are_deterministic_algorithms_enabled()
    try:
        if case == "deterministic":
            torch.use_deterministic_algorithms(True)
        with torch.set_grad_enabled(case != "no_grad"):
            layer(*xs)
        assert not layer.__dict__.get("_geometric_graph_cache")
        if case == "hooks":
            assert seen == [1]
    finally:
        torch.use_deterministic_algorithms(old)
