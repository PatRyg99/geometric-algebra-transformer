import pytest
import torch
from xformers.ops import memory_efficient_attention
from xformers.ops.fmha.attn_bias import BlockDiagonalMask

from gatr.primitives._guarded_attention_forward import GuardedForward as Cached


@pytest.mark.parametrize(
    "needs", [(True, True, True), (True, False, False), (False, True, False), (False, False, True)]
)
@pytest.mark.parametrize("adjoint", [1.0, 1e-8])
def test_repeated_vjp_rectangular(needs, adjoint):
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(955)
    xs = [
        torch.randn(1, 4, n, f, device="cuda") * 0.3 + (1.5 if f == 128 else 0)
        for n, f in ((48, 128), (60, 128), (60, 160))
    ]
    xs[-1].mul_(0.2)
    for x, n in zip(xs, needs):
        x.requires_grad_(n)
    q, k, v = xs
    mask = BlockDiagonalMask.from_seqlens([17, 31], [23, 37], device="cuda")
    a = memory_efficient_attention(
        torch.nn.functional.pad(q, (0, 32)).transpose(1, 2).contiguous(),
        torch.nn.functional.pad(k, (0, 32)).transpose(1, 2).contiguous(),
        v.transpose(1, 2).contiguous(),
        attn_bias=mask,
        scale=160**-0.5,
    ).transpose(1, 2)
    b = Cached.apply(q, k, v, mask, 160**-0.5, ([0, 17, 48], [0, 23, 60]))
    torch.testing.assert_close(b, a)
    g = torch.randn_like(b) * adjoint
    targets = [x for x in xs if x.requires_grad]
    old = torch.autograd.grad(a, targets, g)
    first = torch.autograd.grad(b, targets, g, retain_graph=True)
    second = torch.autograd.grad(b, targets, g)
    for expected, one, two in zip(old, first, second):
        torch.testing.assert_close(one, expected)
        assert torch.equal(one, two)


pytestmark = pytest.mark.usefixtures("guarded_precision")


def test_cache_budget_and_reserve_fallback(guarded_precision, monkeypatch):
    from gatr.primitives import _compensated_attention as comp

    if guarded_precision != "cached":
        return
    monkeypatch.setattr(comp, "_CACHE_MEMORY_MB", 1)
    q = torch.randn(1, 4, 33, 128, device="cuda", requires_grad=True) * 0.3 + 1.0
    k = torch.randn_like(q) * 0.3 + 1.0
    v = torch.randn(1, 4, 33, 160, device="cuda") * 0.05
    comp.runtime_statistics(reset=True)
    mask = BlockDiagonalMask.from_seqlens([33], device="cuda")
    y = Cached.apply(q, k, v, mask, 160**-0.5, ([0, 33], [0, 33]))
    assert bool(torch.isfinite(y).all())
    assert comp.runtime_statistics().get("cached_forward", 0) == 0
    assert comp.runtime_statistics().get("streaming_forward", 0) == 1


def test_experimental_ampere_gate_is_opt_in(monkeypatch):
    from gatr.primitives import _compensated_attention as comp

    monkeypatch.setattr(comp, "_supported_turing", lambda device: False)
    monkeypatch.setattr(comp, "_ampere_stack", lambda device: True)
    monkeypatch.setattr(comp, "_EXPERIMENTAL_AMPERE", False)
    assert not comp._supported(torch.device("cuda"))
    monkeypatch.setattr(comp, "_EXPERIMENTAL_AMPERE", True)
    assert comp._supported(torch.device("cuda"))


@pytest.mark.parametrize("offload", [False, True])
def test_checkpoint_and_saved_hooks_with_shared_heads(offload):
    from contextlib import nullcontext

    from torch.utils.checkpoint import checkpoint

    from gatr.primitives import _compensated_attention as comp

    torch.manual_seed(3081)
    q = (torch.randn(1, 4, 33, 128, device="cuda") * 0.3 + 1).requires_grad_()
    key = (torch.randn(1, 1, 33, 128, device="cuda") * 0.3 + 1).requires_grad_()
    value = (torch.randn(1, 1, 33, 160, device="cuda") * 0.05).requires_grad_()
    k, v = key.expand(-1, 4, -1, -1), value.expand(-1, 4, -1, -1)
    mask = BlockDiagonalMask.from_seqlens([17, 16], device="cuda")
    scale = 160**-0.5
    expected = memory_efficient_attention(
        torch.nn.functional.pad(q, (0, 32)).transpose(1, 2).contiguous(),
        torch.nn.functional.pad(k, (0, 32)).transpose(1, 2).contiguous(),
        v.transpose(1, 2).contiguous(),
        attn_bias=mask,
        scale=scale,
    ).transpose(1, 2)

    def operation(q, k, v):
        return comp.compensated_attention(q, k, v, mask, scale)

    hooks = (
        torch.autograd.graph.saved_tensors_hooks(
            lambda t: (t.device, t.cpu()), lambda item: item[1].to(item[0])
        )
        if offload
        else nullcontext()
    )
    with hooks:
        actual = checkpoint(operation, q, k, v, use_reentrant=False)
        seed = torch.randn_like(actual) * 1e-8
        gradients = torch.autograd.grad(actual, (q, key, value), seed)
    native_gradients = torch.autograd.grad(expected, (q, key, value), seed)
    torch.testing.assert_close(actual, expected)
    for native, new in zip(native_gradients, gradients):
        torch.testing.assert_close(new, native)


@pytest.mark.parametrize("guarded_precision", ["cached"], indirect=True)
def test_probability_cache_can_be_disabled(guarded_precision, monkeypatch):
    from gatr.primitives import _compensated_attention as comp

    monkeypatch.setattr(comp, "_CACHE_ENABLED", False)
    torch.manual_seed(7501)
    q = (torch.randn(1, 4, 33, 128, device="cuda") * 0.3 + 1).requires_grad_()
    k = (torch.randn_like(q) * 0.3 + 1).requires_grad_()
    v = (torch.randn(1, 4, 33, 160, device="cuda") * 0.05).requires_grad_()
    mask = BlockDiagonalMask.from_seqlens([33], device="cuda")
    scale = 160**-0.5
    native = memory_efficient_attention(
        torch.nn.functional.pad(q, (0, 32)).transpose(1, 2).contiguous(),
        torch.nn.functional.pad(k, (0, 32)).transpose(1, 2).contiguous(),
        v.transpose(1, 2).contiguous(),
        attn_bias=mask,
        scale=scale,
    ).transpose(1, 2)
    comp.runtime_statistics(reset=True)
    actual = comp.compensated_attention(q, k, v, mask, scale)
    torch.testing.assert_close(actual, native)
    seed = torch.randn_like(actual) * 1e-8
    expected = torch.autograd.grad(native, (q, k, v), seed)
    new = torch.autograd.grad(actual, (q, k, v), seed)
    for a, b in zip(expected, new):
        torch.testing.assert_close(b, a)
    counts = comp.runtime_statistics()
    assert counts.get("cached_forward", 0) == 0
    assert counts.get("cached_probability_bytes", 0) == 0
    assert counts.get("streaming_forward", 0) == 1


@pytest.mark.parametrize("guarded_precision", ["cached"], indirect=True)
@pytest.mark.parametrize("fused", [False, True])
def test_rectangular_attention_respects_packed_workspace_budget(
    guarded_precision, fused, monkeypatch
):
    from gatr.primitives import _compensated_attention as comp
    from gatr.primitives import _compensated_word_attention as word
    from gatr.primitives._guarded_attention_forward import GuardedForward

    monkeypatch.setattr(comp, "_WORKSPACE_MB", 4096)
    monkeypatch.setattr(comp, "_REUSE_CACHE", False)
    monkeypatch.setattr(word, "_FUSE_SCORE_ADJOINT", fused)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *args: (16 * 1024**3, 24 * 1024**3))
    # A real rectangular shape, represented by views so the dispatch-only test
    # cannot allocate its large tensors or launch the attention arithmetic.
    seed = torch.zeros(1, 1, 1, 1, device="cuda")
    q = seed.expand(1, 4, 20000, 128).requires_grad_()
    k = seed.expand(1, 4, 10000, 128)
    v = seed.expand(1, 4, 10000, 160)
    sentinel = object()
    monkeypatch.setattr(GuardedForward, "apply", lambda *args: sentinel)
    result = comp.compensated_attention(q, k, v, scale=160**-0.5)
    if fused:
        assert result is sentinel
    else:
        assert result is None


@pytest.mark.parametrize("guarded_precision", ["cached"], indirect=True)
def test_cached_backward_reserves_a_separate_score_adjoint(guarded_precision, monkeypatch):
    from gatr.primitives import _compensated_attention as comp

    monkeypatch.setattr(comp, "_REUSE_CACHE", False)
    monkeypatch.setattr(comp, "_CACHE_MEMORY_MB", 0)
    monkeypatch.setattr(comp, "_CACHE_RESERVE_MB", 0)
    monkeypatch.setattr(comp, "_CACHE_ENABLED", True)
    n = 33
    matrix = 4 * 4 * n * n
    # The saved probabilities fit, but not their immutable-cache backward.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *args: (2 * matrix - 1, 24 * 1024**3))
    torch.manual_seed(6501)
    q = (torch.randn(1, 4, n, 128, device="cuda") * 0.3 + 1).requires_grad_()
    k = torch.randn_like(q) * 0.3 + 1
    v = torch.randn(1, 4, n, 160, device="cuda") * 0.05
    mask = BlockDiagonalMask.from_seqlens([n], device="cuda")
    comp.runtime_statistics(reset=True)
    y = Cached.apply(q, k, v, mask, 160**-0.5, ([0, n], [0, n]))
    assert bool(torch.isfinite(y).all())
    counts = comp.runtime_statistics()
    assert counts.get("cached_forward", 0) == 0
    assert counts.get("streaming_forward", 0) == 1


@pytest.mark.parametrize(
    "tokens,qfactor,capacity_gb,expected",
    [
        (5000, 2, 23, True),
        (10000, 1, 23, False),
        (10000, 1, 24, False),
        (10000, 1, 40, True),
        (10000, 2, 23, False),
        (10000, 2, 40, True),
        (10000, 2, 48, True),
    ],
)
def test_graph_probability_cache_respects_device_capacity(
    tokens, qfactor, capacity_gb, expected, monkeypatch
):
    from gatr.primitives import _compensated_attention as comp
    from gatr.primitives._guarded_attention_forward import _cache_fits
    from gatr.utils import fused_cuda

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5):
        pytest.skip("Validated SM75 stack required")
    monkeypatch.setattr(fused_cuda, "_REQUESTED", frozenset(("mlp_graph",)))
    monkeypatch.setattr(comp, "_CACHE_CALL_MB", 4096)
    monkeypatch.setattr(comp, "_CACHE_GRAPH_FRACTION", 1 / 12)
    monkeypatch.setattr(comp, "_CACHE_MEMORY_MB", 0)
    monkeypatch.setattr(comp, "_CACHE_RESERVE_MB", 0)
    monkeypatch.setattr(comp, "_QUERY_BLOCK", 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (40 * 1024**3, 48 * 1024**3))
    from types import SimpleNamespace

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(total_memory=capacity_gb * 1024**3, major=7, minor=5),
    )
    # Only metadata is needed; exercise the real cache estimator without a
    # quadratic allocation or a large test fixture.
    q = torch.empty(1, device="cuda").as_strided((1, 4, qfactor * tokens, 128), (0, 0, 0, 0))
    fits, _ = _cache_fits(q, ([0, qfactor * tokens], [0, tokens]))
    assert fits is expected
    # Disabling the small-device safeguard restores the proportional policy.
    from gatr.primitives import _guarded_attention_forward as forward

    monkeypatch.setattr(forward, "_SMALL_DEVICE_CACHE_CALL_MB", 0)
    if tokens == 10000 and qfactor == 1:
        assert _cache_fits(q, ([0, qfactor * tokens], [0, tokens]))[0]
    # The existing complete graph-limit opt-out also disables the safeguard.
    monkeypatch.setattr(comp, "_CACHE_GRAPH_FRACTION", 0)
    assert _cache_fits(q, ([0, qfactor * tokens], [0, tokens]))[0]
