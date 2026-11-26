"""Compare the fused CUDA assembler through geometric_attention's existing entry point."""

import pytest
import torch
from xformers.ops.fmha import BlockDiagonalMask

import gatr.primitives.attention as attention


@pytest.mark.parametrize("width", (8, 16, 32))
@pytest.mark.parametrize(
    "variant", ("ragged", "different_value_width", "zero_scale_gradient", "gradgrad")
)
def test_fused_attention_exact(monkeypatch, width, variant):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5):
        pytest.skip("the candidate is validated on SM75 CUDA")

    torch.manual_seed(width)
    device = torch.device("cuda")
    channels = width // 2
    value_channels = channels // 2 if variant == "different_value_width" else channels

    def mv(heads, tokens, channels):
        return torch.randn(1, heads, tokens, channels, 32, device=device)[..., ::2].requires_grad_()

    def scalar(heads, tokens, channels):
        return torch.randn(1, heads, tokens, channels, device=device, requires_grad=True)

    q, k, v = mv(4, 8, channels), mv(1, 12, channels), mv(1, 12, value_channels)
    qs, ks, vs = (
        scalar(4, 8, 4 * channels),
        scalar(1, 12, 4 * channels),
        scalar(1, 12, 4 * value_channels),
    )
    weights = scalar(4, 1, channels)[0]
    inputs = (q, k, v, qs, ks, vs, weights)
    mask = BlockDiagonalMask.from_seqlens([3, 5], [4, 8], device=device)

    def normalize(trivector):
        return trivector.square().clamp_min(0.25).reciprocal()

    def bits(value):
        return value.detach().contiguous().reshape(-1).view(torch.uint8)

    original_dispatch = attention._sdpa_graph_breaking
    use_fake = variant in ("zero_scale_gradient", "gradgrad")
    seen = []

    def capture(qp, kp, vp, attn_mask):
        assert attn_mask is mask
        seen.append(tuple(bits(t).clone() for t in (qp, kp, vp)))
        if use_fake:
            # Higher derivatives of the assembler are tested independently of the
            # xFormers kernel, which has no higher-order backward.
            for tensor in (qp, kp, vp):
                tensor.register_hook(
                    lambda g: g if variant == "gradgrad" else torch.full_like(g, -0.0)
                )
            out = (qp + kp[..., :8, :].expand_as(qp) + vp[..., :8, :].expand_as(qp)).square()
            return qp, kp, out
        return original_dispatch(qp, kp, vp, attn_mask)

    choose = attention._use_fused_attention_pack
    monkeypatch.setattr(attention, "_sdpa_graph_breaking", capture)

    def run(fuse):
        monkeypatch.setattr(attention, "fused_cuda_enabled", lambda name, device: fuse)
        assert attention._use_fused_attention_pack is choose
        results = attention.geometric_attention(*inputs[:6], normalize, weights, mask)
        loss = sum(value.square().mean() for value in results)
        loss = loss + (q.sin() * q).mean() + (k.cos() * k).mean()
        grads = torch.autograd.grad(loss, inputs, create_graph=variant == "gradgrad")
        second = ()
        if variant == "gradgrad":
            second = torch.autograd.grad(sum(t.sum() for t in grads), inputs, allow_unused=True)
        return (*results, *grads, *second)

    with torch.backends.cuda.sdp_kernel(
        enable_flash=False, enable_math=True, enable_mem_efficient=True
    ):
        native = run(False)
        fused = run(True)
    assert all(torch.equal(x, y) for x, y in zip(*seen))
    for a, b in zip(native, fused):
        assert (a is None) == (b is None)
        if a is not None:
            assert torch.equal(bits(a), bits(b))


@pytest.mark.parametrize("width", (8, 16, 32))
def test_unit_scale_key_nan_payload_and_signed_zero_adjoint(monkeypatch, width):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5):
        pytest.skip("the candidate is validated on SM75 CUDA")

    torch.manual_seed(width)
    c = width // 2
    q, k = [torch.randn(1, 1, 8, c, 16, device="cuda", requires_grad=True) for _ in range(2)]
    v = torch.randn(1, 1, 8, c // 2, 16, device="cuda")
    qs, ks = [torch.randn(1, 1, 8, 4 * c, device="cuda") for _ in range(2)]
    vs = torch.randn(1, 1, 8, 2 * c, device="cuda")
    payloads = torch.tensor(
        [0x7F800001, 0x7FC0FF33, -2147483648, 0x7F800000],
        dtype=torch.int32,
        device="cuda",
    ).view(torch.float32)
    with torch.no_grad():
        k[0, 0, :4, 0, 0] = payloads
        ks[0, 0, :4, 0] = payloads

    def bits(t):
        return t.detach().contiguous().view(torch.int32)

    def capture(qp, kp, vp, attn_mask):
        assert kp.shape[-1] == 16 * c
        frames.append(kp)
        return qp, kp, vp

    frames = []
    monkeypatch.setattr(attention, "_sdpa_graph_breaking", capture)
    monkeypatch.setattr(attention, "FORCE_XFORMERS", True)
    gradients = []
    for enabled in (False, True):
        monkeypatch.setattr(attention, "fused_cuda_enabled", lambda *args: enabled)
        attention.geometric_attention(q, k, v, qs, ks, vs, lambda t: torch.ones_like(t))
        upstream = torch.full_like(frames[-1], -0.0, requires_grad=True)
        grad = torch.autograd.grad(frames[-1], k, upstream, create_graph=True)[0]
        gradients.append(grad)
    assert torch.equal(bits(frames[0]), bits(frames[1]))
    assert torch.equal(bits(gradients[0]), bits(gradients[1]))
