"""Optional zero-copy native attention and shared-head packing acceptance."""
from contextlib import contextmanager
from copy import deepcopy

import pytest
import torch
from xformers.ops import memory_efficient_attention
from xformers.ops.fmha.attn_bias import BlockDiagonalMask

from gatr.primitives import _attention_layout as layout
from gatr.primitives import _compensated_attention as comp
from gatr.primitives import attention as p
from gatr.utils import fused_cuda

TOL = dict(atol=1e-5, rtol=1.3e-6, equal_nan=True)
FEATURES = (
    "attention_strides",
    "attention_strides_all",
    "pack_shared_heads",
    "attention_strides,pack_shared_heads",
    "attention_strides_all,pack_shared_heads",
)


@pytest.fixture(autouse=True)
def strict(monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5):
        pytest.skip("SM75 required")
    old = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    monkeypatch.setattr(comp, "_MIN_TOKENS", 1)
    monkeypatch.setattr(comp, "_FORWARD", False)
    monkeypatch.setattr(fused_cuda, "_REQUESTED", frozenset())
    layout.runtime_statistics(reset=True)
    yield
    torch.set_float32_matmul_precision(old)


@contextmanager
def selected(name, features):
    old = p._ATTENTION_BACKEND, fused_cuda._REQUESTED
    p._ATTENTION_BACKEND = name
    fused_cuda._REQUESTED = frozenset(filter(None, features.split(",")))
    try:
        yield
    finally:
        p._ATTENTION_BACKEND, fused_cuda._REQUESTED = old


@pytest.mark.parametrize("features", FEATURES)
@pytest.mark.parametrize("mode", ("compact", "compensated_backward"))
@pytest.mark.parametrize("width", (8, 16, 32))
@pytest.mark.parametrize("multiquery", (False, True))
@pytest.mark.parametrize("grad_scale", (1.0, 1e-6))
def test_ragged_rectangular_native_outputs_and_all_input_gradients(
    features, mode, width, multiquery, grad_scale
):
    torch.manual_seed(3921 + width)
    kh = 1 if multiquery else 4
    q = torch.randn(1, 4, 39, 8 * width, device="cuda", requires_grad=True)
    k = torch.randn(1, kh, 47, 8 * width, device="cuda", requires_grad=True)
    v = torch.randn(1, kh, 47, 10 * width, device="cuda", requires_grad=True)
    mask = BlockDiagonalMask.from_seqlens([17, 22], [24, 23], device="cuda")
    scale = (8 * width) ** -0.5
    expanded = p.expand_pairwise(q, k, v, exclude_dims=(-2, -1))
    a = memory_efficient_attention(
        *(t.transpose(1, 2).contiguous() for t in expanded), attn_bias=mask, scale=scale
    ).transpose(1, 2)
    with selected(mode, features):
        b = p._compact_sdpa(q, k, v, mask, scale)
        g = torch.randn_like(a) * grad_scale
        gb = torch.autograd.grad(b, (q, k, v), g)
    ga = torch.autograd.grad(a, (q, k, v), g)
    for x, y in zip((a, *ga), (b, *gb)):
        torch.testing.assert_close(y, x, **TOL)
    if "attention_strides_all" in features or ("attention_strides" in features and multiquery):
        assert layout.runtime_statistics().get("avoided_copy_bytes", 0) > 0


@pytest.mark.parametrize("features", FEATURES)
@pytest.mark.parametrize("case", ("q_nan", "v_inf", "g_nan"))
def test_nonfinite_outputs_and_gradients(features, case):
    torch.manual_seed(3922)
    q = torch.randn(1, 4, 17, 64, device="cuda", requires_grad=True)
    k = torch.randn(1, 1, 17, 64, device="cuda", requires_grad=True)
    v = torch.randn(1, 1, 17, 80, device="cuda", requires_grad=True)
    with torch.no_grad():
        if case == "q_nan":
            q[0, 0, 0, 0] = float("nan")
        if case == "v_inf":
            v[0, 0, 0, 0] = float("inf")
    mask = BlockDiagonalMask.from_seqlens([17], device="cuda")
    expanded = p.expand_pairwise(q, k, v, exclude_dims=(-2, -1))
    a = memory_efficient_attention(
        *(t.transpose(1, 2).contiguous() for t in expanded), attn_bias=mask
    ).transpose(1, 2)
    with selected("compensated_backward", features):
        b = p._compact_sdpa(q, k, v, mask, 64**-0.5)
        g = torch.randn_like(a)
        if case == "g_nan":
            g[0, 0, 0, 0] = float("nan")
        gb = torch.autograd.grad(b, (q, k, v), g)
    ga = torch.autograd.grad(a, (q, k, v), g)
    for x, y in zip((a, *ga), (b, *gb)):
        torch.testing.assert_close(y, x, **TOL)


def test_misaligned_layout_keeps_original_contiguous_conversion():
    q = torch.randn(1, 4, 17, 65, device="cuda")[..., 1:]
    with selected("compact", "attention_strides_all"):
        values = layout.native_inputs(q, q, q)
    assert all(x.is_contiguous() and x.data_ptr() != q.data_ptr() for x in values)
    assert not layout.runtime_statistics()


def test_shared_head_packing_is_identical_and_stores_one_head():
    from gatr.primitives._compensated_attention_kernels import pack

    torch.manual_seed(3923)
    x = torch.randn(1, 47, 80, device="cuda").expand(4, 47, 80)
    with selected("compensated_backward", ""):
        a = pack(x)
    with selected("compensated_backward", "pack_shared_heads"):
        b = pack(x)
    for first, second in ((a.hi, b.hi), (a.lo, b.lo), (a.scale, b.scale)):
        assert torch.equal(first, second)
    assert b.hi.stride(0) == b.lo.stride(0) == 0
    assert b.hi.untyped_storage().nbytes() * 4 == a.hi.untyped_storage().nbytes()


@pytest.mark.parametrize("width", (8, 16, 32))
@pytest.mark.parametrize("mode", ("compact", "compensated_backward"))
@pytest.mark.parametrize(
    "features", ("attention_strides,pack_shared_heads", "attention_strides_all,pack_shared_heads")
)
@pytest.mark.parametrize("checkpoint", (None, ["block"]))
def test_training_accumulation_adam_and_checkpoint_loading(width, mode, features, checkpoint):
    from gatr.layers.attention.config import SelfAttentionConfig
    from gatr.layers.mlp.config import MLPConfig
    from gatr.nets import GATr

    torch.manual_seed(3924 + width)
    native = GATr(
        3,
        2,
        width,
        4,
        4,
        4 * width,
        attention=SelfAttentionConfig(num_heads=4, multi_query=True),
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
        for model, opt, flag in zip((native, fast), opts, ("", features)):
            opt.zero_grad(set_to_none=True)
            with selected(mode, flag):
                for x, s in data:
                    y = model(x, scalars=s, attention_mask=mask, join_reference="canonical")
                    sum(t.square().mean() for t in y).div(2).backward()
            opt.step()
        for pa, pb in zip(native.parameters(), fast.parameters()):
            torch.testing.assert_close(pb, pa, **TOL)
            if pa.grad is not None:
                torch.testing.assert_close(pb.grad, pa.grad, **TOL)
            for key, x in opts[0].state[pa].items():
                torch.testing.assert_close(opts[1].state[pb][key], x, **TOL)
