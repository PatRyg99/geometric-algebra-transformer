"""Optional library high/low backend: precision, fallbacks and training state."""
import weakref
from contextlib import contextmanager
from copy import deepcopy
from functools import partial

import pytest
import torch
from xformers.ops import memory_efficient_attention
from xformers.ops.fmha.attn_bias import BlockDiagonalMask

from gatr.primitives import _compensated_attention as comp
from gatr.primitives import attention as p

TOL = dict(atol=1e-5, rtol=1.3e-6, equal_nan=True)


@pytest.fixture(autouse=True)
def strict(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if torch.cuda.get_device_capability() != (7, 5) and not comp._supported(torch.device("cuda")):
        pytest.skip("Non-SM75 qualification requires its explicit experimental platform opt-in")
    old = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    monkeypatch.setattr(comp, "_MIN_TOKENS", 1)
    monkeypatch.setattr(comp, "_FORWARD", False)
    monkeypatch.setattr(comp, "_QUERY_BLOCK", 0)
    comp.runtime_statistics(reset=True)
    yield
    torch.set_float32_matmul_precision(old)


@contextmanager
def backend(name):
    old = p._ATTENTION_BACKEND
    p._ATTENTION_BACKEND = name
    try:
        yield
    finally:
        p._ATTENTION_BACKEND = old


def close(a, b):
    for x, y in zip(a, b):
        if x is None or y is None:
            assert x is y
        else:
            torch.testing.assert_close(y, x, **TOL)


@pytest.mark.parametrize("width", (8, 16, 32))
@pytest.mark.parametrize("multiquery", (False, True))
@pytest.mark.parametrize("grad_scale", (1.0, 1e-9))
@pytest.mark.parametrize("block", (0, 5, 32))
def test_ragged_rectangular_geometric_weight_and_shared_head_gradients(
    width, multiquery, grad_scale, block, monkeypatch
):
    monkeypatch.setattr(comp, "_QUERY_BLOCK", block)
    torch.manual_seed(9381 + width)
    c = width // 2
    s = 2 * width
    kh = 1 if multiquery else 4
    shapes = [
        (1, 4, 39, c, 16),
        (1, kh, 47, c, 16),
        (1, kh, 47, c, 16),
        (1, 4, 39, s),
        (1, kh, 47, s),
        (1, kh, 47, s),
    ]
    xs = [torch.randn(shape, device="cuda", requires_grad=True) for shape in shapes]
    with torch.no_grad():
        for x in xs[:3]:
            x[..., 14].abs_().add_(1)
    weights = torch.ones(4, 1, c, device="cuda", requires_grad=True)
    mask = BlockDiagonalMask.from_seqlens([17, 22], [24, 23], device="cuda")

    def call(name):
        with backend(name):
            return p.geometric_attention(
                *xs,
                normalizer=partial(p._lin_square_normalizer, epsilon=0.001),
                weights=weights,
                attn_mask=mask
            )

    a = call("xformers")
    b = call("compensated_backward")
    g = [torch.randn_like(x) * grad_scale for x in a]
    ga = torch.autograd.grad(a, (*xs, weights), g)
    gb = torch.autograd.grad(b, (*xs, weights), g)
    close((*a, *ga), (*b, *gb))
    counts = comp.runtime_statistics()
    if grad_scale == 1.0:
        assert counts.get("native_range") == 1
    else:
        # Geometric distance features can exceed the coupled dot bound even
        # with small adjoints. Precision and shared-head gradients must hold
        # for native fallback too. Separate direct random/partial-input tests
        # and optimizer probes require actual fast backward execution.
        assert (
            sum(
                counts.get(key, 0)
                for key in ("compensated_backward", "native_range", "native_distribution")
            )
            == 1
        )


@pytest.mark.parametrize(
    "needs", ((True, False, False), (False, True, False), (False, False, True), (True, True, True))
)
@pytest.mark.parametrize("full", (False,))
@pytest.mark.parametrize("block", (0, 5, 32))
def test_partial_input_gradients_and_forward_guard(needs, full, block, monkeypatch):
    monkeypatch.setattr(comp, "_FORWARD", full)
    torch.manual_seed(9382)
    monkeypatch.setattr(comp, "_QUERY_BLOCK", block)
    xs = [
        torch.randn(1, 4, 31, d, device="cuda", requires_grad=n)
        for d, n in zip((128, 128, 160), needs)
    ]
    a = memory_efficient_attention(*(x.transpose(1, 2).contiguous() for x in xs)).transpose(1, 2)
    b = comp.compensated_attention(*xs)
    g = torch.randn_like(a) * 1e-6
    targets = [x for x, n in zip(xs, needs) if n]
    close((a, *torch.autograd.grad(a, targets, g)), (b, *torch.autograd.grad(b, targets, g)))
    assert comp.runtime_statistics().get("compensated_backward") == 1


@pytest.mark.parametrize(
    "case", ("q_nan", "v_inf", "large_values", "g_nan", "g_inf", "large_adjoint")
)
@pytest.mark.parametrize("full", (False,))
def test_native_range_and_nonfinite_fallback(case, full, monkeypatch):
    monkeypatch.setattr(comp, "_FORWARD", full)
    torch.manual_seed(9383)
    xs = [torch.randn(1, 4, 19, d, device="cuda", requires_grad=True) for d in (128, 128, 160)]
    g = torch.randn_like(xs[-1])
    with torch.no_grad():
        if case == "q_nan":
            xs[0][0, 0, 0, 0] = float("nan")
        elif case == "v_inf":
            xs[-1][0, 0, 0, 0] = float("inf")
        elif case == "large_values":
            for x in xs:
                x.mul_(100)
        elif case == "g_nan":
            g[0, 0, 0, 0] = float("nan")
        elif case == "g_inf":
            g[0, 0, 0, 0] = float("inf")
        else:
            g.mul_(100)
    a = memory_efficient_attention(*(x.transpose(1, 2).contiguous() for x in xs)).transpose(1, 2)
    b = comp.compensated_attention(*xs)
    close((a, *torch.autograd.grad(a, xs, g)), (b, *torch.autograd.grad(b, xs, g)))
    assert comp.runtime_statistics().get("native_range") == 1


@pytest.mark.parametrize(
    "reason",
    (
        "size",
        "workspace",
        "precision",
        "capture",
        "compile",
        "no_grad",
        "mask",
        "shape",
        "platform",
    ),
)
def test_guards_decline_to_native(reason, monkeypatch):
    q = torch.randn(1, 4, 17, 64, device="cuda", requires_grad=True)
    v = torch.randn(1, 4, 17, 80, device="cuda", requires_grad=True)
    mask = BlockDiagonalMask.from_seqlens([17], device="cuda")
    if reason == "size":
        monkeypatch.setattr(comp, "_MIN_TOKENS", 18)
    elif reason == "workspace":
        monkeypatch.setattr(comp, "_WORKSPACE_MB", 0)
    elif reason == "precision":
        torch.set_float32_matmul_precision("high")
    elif reason == "capture":
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    elif reason == "compile":
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    elif reason == "no_grad":
        q = q.detach()
        v = v.detach()
    elif reason == "mask":
        mask = mask.make_causal()
    elif reason == "shape":
        v = v[..., :32]
    elif reason == "platform":
        monkeypatch.setattr(comp, "_supported", lambda _: False)
    assert comp.compensated_attention(q, q, v, mask) is None
    expected = "native_layout" if reason == "mask" else "native_" + reason
    assert comp.runtime_statistics().get(expected) == 1


@pytest.mark.parametrize("full", (False,))
def test_true_higher_derivatives(full, monkeypatch):
    monkeypatch.setattr(comp, "_FORWARD", full)
    torch.manual_seed(9384)
    xs = [torch.randn(1, 4, 7, d, device="cuda", requires_grad=True) for d in (128, 128, 160)]
    values = []
    for function in (
        lambda *t: comp._reference(*t, ([0, 7], [0, 7]), 128**-0.5),
        comp.compensated_attention,
    ):
        y = function(*xs).sin()
        g = torch.autograd.grad(y.sum(), xs, create_graph=True)
        h = torch.autograd.grad(sum(x.square().mean() for x in g), xs)
        values.append((y, *g, *h))
    close(*values)


@pytest.mark.parametrize("full", (False,))
def test_late_backward_oom_releases_partial_allocations_before_native(monkeypatch, full):
    monkeypatch.setattr(comp, "_FORWARD", full)
    torch.manual_seed(9385)
    xs = [torch.randn(1, 4, 19, d, device="cuda", requires_grad=True) for d in (128, 128, 160)]
    g = torch.randn_like(xs[-1]) * 1e-6
    refs = []
    original = comp._backward

    def fail(*args):
        tensor = torch.ones(1234, device="cuda")
        refs.append(weakref.ref(tensor))
        raise torch.cuda.OutOfMemoryError("test late workspace allocation failure")

    def fallback(*args, **kwargs):
        assert all(r() is None for r in refs)
        return original(*args, **kwargs)

    monkeypatch.setattr(comp, "_vjp", fail)
    monkeypatch.setattr(comp, "_backward", fallback)
    a = memory_efficient_attention(*(x.transpose(1, 2).contiguous() for x in xs)).transpose(1, 2)
    b = comp.compensated_attention(*xs)
    close((a, *torch.autograd.grad(a, xs, g)), (b, *torch.autograd.grad(b, xs, g)))
    assert comp.runtime_statistics().get("native_oom") == 1


@pytest.mark.parametrize("width", (8, 16, 32))
@pytest.mark.parametrize("full", (False,))
@pytest.mark.parametrize("checkpoint", (None, ["block"]))
def test_accumulated_training_adam_and_checkpoint_compatibility(
    width, full, checkpoint, monkeypatch
):
    monkeypatch.setattr(comp, "_FORWARD", full)
    from gatr.layers.attention.config import SelfAttentionConfig
    from gatr.layers.mlp.config import MLPConfig
    from gatr.nets import GATr

    torch.manual_seed(9386 + width)
    native = GATr(
        3,
        2,
        width,
        4,
        4,
        4 * width,
        attention=SelfAttentionConfig(num_heads=4, multi_query=True, normalizer_eps=0.001),
        mlp=MLPConfig(),
        num_blocks=2,
        checkpoint=checkpoint,
    ).cuda()
    fast = deepcopy(native)
    fast.load_state_dict(native.state_dict(), strict=True)
    opts = [torch.optim.Adam(m.parameters(), lr=1e-4) for m in (native, fast)]
    mask = BlockDiagonalMask.from_seqlens([13, 16], device="cuda")
    for _ in range(3):
        data = [
            (torch.randn(1, 29, 3, 16, device="cuda"), torch.randn(1, 29, 4, device="cuda"))
            for _ in range(2)
        ]
        for model, opt, name in zip((native, fast), opts, ("xformers", "compensated_backward")):
            opt.zero_grad(set_to_none=True)
            with backend(name):
                for x, s in data:
                    y = model(x, scalars=s, attention_mask=mask, join_reference="canonical")
                    sum(t.square().mean() for t in y).div(2).backward()
            opt.step()
        for pa, pb in zip(native.parameters(), fast.parameters()):
            close((pa, pa.grad), (pb, pb.grad))
            close(opts[0].state[pa].values(), opts[1].state[pb].values())
    fast.load_state_dict(native.state_dict(), strict=True)
