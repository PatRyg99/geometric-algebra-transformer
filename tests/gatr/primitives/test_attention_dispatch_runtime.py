"""Check optional native attention without weakening packed mask semantics."""
import importlib.util

import pytest
import torch
from xformers.ops.fmha import BlockDiagonalMask

from gatr.primitives import attention
from gatr.primitives import _attention_dispatch as dispatch


def bits(tensor):
    return tensor.detach().contiguous().reshape(-1).view(torch.uint8)


@pytest.mark.parametrize("width", (8, 16, 32))
@pytest.mark.parametrize("blocks", (1, 2, 3))
@pytest.mark.parametrize("mode", ("eval", "grad"))
def test_uniform_sdpa_matches_packed_reference(monkeypatch, width, blocks, mode):
    if not torch.cuda.is_available():
        pytest.skip("CUDA attention required")
    torch.manual_seed(width)
    xs = [
        torch.randn(1, 4, blocks * 64, width * 10, device="cuda", requires_grad=True)
        for _ in range(3)
    ]
    mask = BlockDiagonalMask.from_seqlens([64] * blocks, device=xs[0].device)
    monkeypatch.setattr(attention, "fused_cuda_enabled", lambda *args: False)
    with torch.set_grad_enabled(mode == "grad"):
        native = attention.scaled_dot_product_attention(*xs, mask)
        monkeypatch.setattr(attention, "fused_cuda_enabled", lambda name, device: name == "sdpa")
        result = attention.scaled_dot_product_attention(*xs, mask)
        assert torch.equal(bits(native), bits(result))
        if mode == "grad":
            upstream = torch.randn_like(native)
            a = torch.autograd.grad(native, xs, upstream)
            b = torch.autograd.grad(result, xs, upstream)
            assert all(torch.equal(bits(x), bits(y)) for x, y in zip(a, b))


@pytest.mark.parametrize(
    "kind", ("ragged", "causal", "rectangular", "different_heads", "invalid_mask")
)
def test_equal_shapes_keep_sequence_semantics(kind):
    q = torch.randn(1, 4, 8, 32)
    k = v = q
    mask = BlockDiagonalMask.from_seqlens([4, 4])
    if kind == "ragged":
        mask = BlockDiagonalMask.from_seqlens([3, 5])
    elif kind == "causal":
        mask = mask.make_causal()
    elif kind == "rectangular":
        k = v = torch.randn(1, 4, 12, 32)
        mask = BlockDiagonalMask.from_seqlens([4, 4], [6, 6])
    elif kind == "different_heads":
        k = v = q[:, :1]
    else:
        mask = BlockDiagonalMask.from_seqlens([3, 3])
    assert dispatch.uniform_lengths(q, k, v, mask) is None


@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16, torch.float32))
def test_varlen_adapter_layout_offsets_and_autograd(monkeypatch, dtype):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    q = torch.randn(1, 4, 8, 32, device=device, dtype=dtype, requires_grad=True)
    k, v = [
        torch.randn(1, 4, 12, 32, device=device, dtype=dtype, requires_grad=True) for _ in range(2)
    ]
    mask = BlockDiagonalMask.from_seqlens([3, 5], [4, 8], device=device)
    monkeypatch.setattr(dispatch, "_supports_varlen", lambda *args: True)
    observed = []

    def operator(qp, kp, vp, cq, ck, mq, mk):
        assert qp.shape == (8, 4, 32) and kp.shape == vp.shape == (12, 4, 32)
        assert qp.dtype == kp.dtype == vp.dtype == dtype
        assert cq.dtype == ck.dtype == torch.int32
        assert cq.device == ck.device == device
        assert cq.tolist() == [0, 3, 8] and ck.tolist() == [0, 4, 12]
        assert (mq, mk) == (5, 8)
        observed.append(True)
        return torch.cat(
            [
                torch.nn.functional.scaled_dot_product_attention(
                    qp[a:b].transpose(0, 1), kp[c:d].transpose(0, 1), vp[c:d].transpose(0, 1)
                ).transpose(0, 1)
                for a, b, c, d in ((0, 3, 0, 4), (3, 8, 4, 12))
            ]
        )

    monkeypatch.setattr(dispatch, "_varlen_operator", lambda: operator)
    out = dispatch.varlen_attention(q, k, v, mask)
    assert out.shape == q.shape and out.dtype == dtype
    assert observed == [True]
    grads = torch.autograd.grad(out.float().square().sum(), (q, k, v))
    assert all(torch.isfinite(t).all() for t in grads)


@pytest.mark.parametrize("preference", ("auto", "varlen", "xformers"))
def test_unavailable_varlen_preserves_existing_dispatch(monkeypatch, preference):
    q = torch.randn(1, 1, 8, 32)
    mask = BlockDiagonalMask.from_seqlens([8])
    expected = q.transpose(1, 2)
    monkeypatch.setattr(attention, "_ATTENTION_BACKEND", preference)
    monkeypatch.setattr(attention, "fused_cuda_enabled", lambda *args: False)
    monkeypatch.setattr(dispatch, "varlen_attention", lambda *args: None)
    monkeypatch.setattr(attention, "memory_efficient_attention", lambda *args, **kwargs: expected)
    assert torch.equal(attention.scaled_dot_product_attention(q, q, q, mask), q)


def test_auto_varlen_after_unsupported_xformers(monkeypatch):
    q = torch.randn(1, 1, 8, 32)
    mask = BlockDiagonalMask.from_seqlens([8])
    monkeypatch.setattr(attention, "_ATTENTION_BACKEND", "auto")
    monkeypatch.setattr(attention, "fused_cuda_enabled", lambda *args: False)

    def unsupported(*args, **kwargs):
        raise NotImplementedError("no xFormers kernel")

    monkeypatch.setattr(attention, "memory_efficient_attention", unsupported)
    monkeypatch.setattr(dispatch, "varlen_attention", lambda *args: q + 1)
    assert torch.equal(attention.scaled_dot_product_attention(q, q, q, mask), q + 1)
    monkeypatch.setattr(dispatch, "varlen_attention", lambda *args: None)
    with pytest.raises(NotImplementedError, match="no xFormers"):
        attention.scaled_dot_product_attention(q, q, q, mask)


def test_backend_error_is_preserved(monkeypatch):
    q = torch.randn(1, 1, 8, 32)
    mask = BlockDiagonalMask.from_seqlens([8])
    monkeypatch.setattr(attention, "_ATTENTION_BACKEND", "auto")
    monkeypatch.setattr(attention, "fused_cuda_enabled", lambda *args: False)

    def broken(*args, **kwargs):
        raise RuntimeError("genuine backend error")

    monkeypatch.setattr(attention, "memory_efficient_attention", broken)
    monkeypatch.setattr(
        dispatch, "varlen_attention", lambda *args: pytest.fail("unexpected fallback")
    )
    with pytest.raises(RuntimeError, match="genuine backend error"):
        attention.scaled_dot_product_attention(q, q, q, mask)


def test_varlen_module_and_device_probe():
    q = torch.randn(1, 1, 8, 32)
    mask = BlockDiagonalMask.from_seqlens([8])
    assert dispatch.varlen_attention(q, q, q, mask) is None
    if importlib.util.find_spec("torch.nn.attention.varlen") is None:
        assert dispatch._varlen_operator() is None


def test_varlen_adapter_compiles(monkeypatch):
    q = torch.randn(1, 2, 8, 32, requires_grad=True)
    mask = BlockDiagonalMask.from_seqlens([8])
    monkeypatch.setattr(dispatch, "_supports_varlen", lambda *args: True)
    monkeypatch.setattr(
        dispatch, "_varlen_operator", lambda: (lambda qp, kp, vp, *args: qp + kp * vp)
    )
    operation = lambda x: dispatch.varlen_attention(x, x, x, mask)
    compiled = torch.compile(operation, fullgraph=True, backend="eager")
    a, b = operation(q), compiled(q)
    assert torch.equal(bits(a), bits(b))
    assert torch.equal(
        bits(torch.autograd.grad(a.sum(), q)[0]),
        bits(torch.autograd.grad(b.sum(), q)[0]),
    )


@pytest.mark.parametrize("case", ("valid", "fp32", "sm75", "causal", "ragged_heads", "large_width", "empty", "offsets"))
def test_varlen_capability_guards(monkeypatch, case):
    if not torch.cuda.is_available():
        pytest.skip("CUDA tensor guards required")
    width = 320 if case == "large_width" else 64
    q = torch.randn(1, 4, 8, width, device="cuda", dtype=torch.float16)
    k = v = q
    mask = BlockDiagonalMask.from_seqlens([3, 5], device=q.device)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (7, 5) if case == "sm75" else (8, 0))
    if case == "fp32":
        q = k = v = q.float()
    elif case == "causal":
        mask = mask.make_causal()
    elif case == "ragged_heads":
        k = v = q[:, :1]
    elif case == "empty":
        mask = BlockDiagonalMask.from_seqlens([0, 8], device=q.device)
    elif case == "offsets":
        mask = BlockDiagonalMask.from_seqlens([3, 4], device=q.device)
    assert dispatch._supports_varlen(q, k, v, mask) == (case == "valid")


def test_native_varlen_when_runtime_supports_it():
    operator = dispatch._varlen_operator()
    if (
        operator is None or not torch.cuda.is_available()
        or torch.cuda.get_device_capability()[0] < 8
    ):
        pytest.skip("native varlen requires its API and Ampere or newer")
    q = torch.randn(1, 4, 8, 64, device="cuda", dtype=torch.float16, requires_grad=True)
    mask = BlockDiagonalMask.from_seqlens([3, 5], device=q.device)
    result = dispatch.varlen_attention(q, q, q, mask)
    assert result.shape == q.shape and result.dtype == q.dtype
    assert torch.isfinite(torch.autograd.grad(result.float().square().mean(), q)[0]).all()
