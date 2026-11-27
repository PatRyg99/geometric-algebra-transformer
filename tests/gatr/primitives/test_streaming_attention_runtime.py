"""Precision and dispatch coverage for the opt-in large-attention backend."""
import pytest
import torch
from xformers.ops.fmha.attn_bias import BlockDiagonalMask

from gatr.primitives import attention
from gatr.primitives._streaming_attention import streaming_attention, supported

ATOL, RTOL = 1e-5, 1.3e-6


def reference(q, k, v, mask, scale=None):
    qs = mask.q_seqinfo.seqstart_py
    ks = mask.k_seqinfo.seqstart_py
    return torch.cat(
        [
            torch.softmax(
                (q[..., a:b, :] @ k[..., c:d, :].transpose(-1, -2))
                * (q.shape[-1] ** -0.5 if scale is None else scale),
                -1,
            )
            @ v[..., c:d, :]
            for a, b, c, d in zip(qs, qs[1:], ks, ks[1:])
        ],
        -2,
    )


def close(a, b):
    torch.testing.assert_close(a, b, atol=ATOL, rtol=RTOL, equal_nan=True)


@pytest.mark.parametrize("width", (8, 16, 32))
@pytest.mark.parametrize("precision", ("ieee", "tf32x3"))
@pytest.mark.parametrize("layout", ("square", "rectangular", "ragged", "strided", "token_major"))
@pytest.mark.parametrize("compact", (False, True))
def test_streaming_outputs_and_random_adjoints(width, precision, layout, compact):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    d = 10 * width
    torch.manual_seed(6017 + width)
    nq, nk = (
        ([17, 31], [29, 13])
        if layout == "ragged"
        else ([65], [49] if layout == "rectangular" else [65])
    )
    mask = BlockDiagonalMask.from_seqlens(nq, nk, device=torch.device("cuda"))
    factor = 2 if layout == "strided" else 1
    dq = 8 * width if compact else d
    values = []
    for n, feature in ((sum(nq), dq), (sum(nk), dq), (sum(nk), d)):
        if layout == "token_major":
            x = torch.randn(1, n, 4, feature, device="cuda").transpose(1, 2)
        else:
            x = torch.randn(1, 4, n, factor * feature, device="cuda")[..., ::factor]
        values.append(x.requires_grad_())
    if not supported(*values, mask, precision):
        pytest.skip("This GPU cannot run this kernel configuration")
    scale = d**-0.5
    y = streaming_attention(*values, mask, precision, scale)
    r = reference(*values, mask, scale)
    close(y, r)
    g = torch.randn_like(y)
    for a, b in zip(torch.autograd.grad(y, values, g), torch.autograd.grad(r, values, g)):
        close(a, b)


@pytest.mark.parametrize("scale", (0.0, 1e-3, 1.0, 5.0))
@pytest.mark.parametrize("needed", ((True, True, True), (True, False, False), (False, True, True)))
def test_partial_repeated_backward_and_scale(scale, needed):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Ampere runtime validation pending")
    torch.manual_seed(1507)
    xs = [(torch.randn(1, 2, 33, 80, device="cuda") * scale).requires_grad_(n) for n in needed]
    mask = BlockDiagonalMask.from_seqlens([33], device=xs[0].device)
    y = streaming_attention(*xs, mask)
    r = reference(*xs, mask)
    close(y, r)
    g = torch.randn_like(y)
    targets = [t for t in xs if t.requires_grad]
    first = torch.autograd.grad(y, targets, g, retain_graph=True)
    repeated = torch.autograd.grad(y, targets, g)
    expected = torch.autograd.grad(r, targets, g)
    for a, b, c in zip(first, repeated, expected):
        close(a, b)
        close(a, c)


def test_higher_derivatives_and_sequence_isolation():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Ampere runtime validation pending")
    torch.manual_seed(12)
    xs = [torch.randn(1, 2, 25, 32, device="cuda", requires_grad=True) for _ in range(3)]
    mask = BlockDiagonalMask.from_seqlens([11, 14], device=xs[0].device)
    y = streaming_attention(*xs, mask)
    r = reference(*xs, mask)
    g = torch.randn_like(y)
    first = torch.autograd.grad(y, xs, g, create_graph=True)
    expected = torch.autograd.grad(r, xs, g, create_graph=True)
    second = torch.autograd.grad(sum(t.square().sum() for t in first), xs)
    other = torch.autograd.grad(sum(t.square().sum() for t in expected), xs)
    for a, b in zip((*first, *second), (*expected, *other)):
        close(a, b)
    altered = [t.detach().clone() for t in xs]
    altered[1][..., 11:, :].mul_(10.0)
    close(y[..., :11, :], streaming_attention(*altered, mask)[..., :11, :])


@pytest.mark.parametrize(
    "case", ("dtype", "cpu", "causal", "mask_size", "empty", "heads", "batched")
)
def test_unsupported_calls_keep_native(case):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    q = k = v = torch.randn(1, 2, 8, 32, device=device)
    mask = BlockDiagonalMask.from_seqlens([8], device=torch.device(device))
    if case == "dtype":
        q = k = v = q.double()
    elif case == "cpu":
        q = k = v = q.cpu()
    elif case == "causal":
        mask = mask.make_causal()
    elif case == "mask_size":
        mask = BlockDiagonalMask.from_seqlens([7], device=torch.device(device))
    elif case == "empty":
        q = k = v = q[..., :0, :]
    elif case == "heads":
        k = v = k[:, :1]
    else:
        q = k = v = q.expand(2, -1, -1, -1)
    assert streaming_attention(q, k, v, mask) is None


def test_public_dispatch_cpu_fallback_and_explicit_opt_in(monkeypatch):
    q = torch.randn(1, 2, 8, 32)
    expected = attention.scaled_dot_product_attention(q, q, q)
    monkeypatch.setattr(attention, "_ATTENTION_BACKEND", "triton")
    actual = attention.scaled_dot_product_attention(q, q, q)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_unsupported_precision_is_not_silently_enabled():
    q = torch.randn(1, 2, 8, 32)
    with pytest.raises(ValueError, match="ieee or tf32x3"):
        streaming_attention(q, q, q, precision="tf32")


@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
def test_low_precision_inputs_are_not_timed_as_fp32(dtype):
    q = torch.randn(1, 2, 8, 32, dtype=dtype)
    assert streaming_attention(q, q, q) is None
