"""Equal Q/K/V token counts permit native batching without merging sequences."""
import pytest
import torch
from xformers.ops import memory_efficient_attention
from xformers.ops.fmha.attn_bias import BlockDiagonalMask

from gatr.primitives._attention_dispatch import matching_lengths, matching_sdpa


@pytest.mark.parametrize("width", (8, 16, 32))
@pytest.mark.parametrize("compact", (False, True))
@pytest.mark.parametrize("scale", (1.0, 5.0))
def test_native_batched_outputs_gradients_and_isolation(width, compact, scale):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(399 + width)
    d = 10 * width
    dq = 8 * width if compact else d
    q, k = [(torch.randn(1, 4, 66, dq, device="cuda") * scale).requires_grad_() for _ in range(2)]
    v = (torch.randn(1, 4, 66, d, device="cuda") * scale).requires_grad_()
    mask = BlockDiagonalMask.from_seqlens([33, 33], device=q.device)
    factor = d**-0.5
    expected = memory_efficient_attention(
        *(t.transpose(1, 2).contiguous() for t in (q, k, v)), attn_bias=mask, scale=factor
    ).transpose(1, 2)
    result = matching_sdpa(q, k, v, mask, factor)
    assert result is not None
    g = torch.randn_like(result)
    a = torch.autograd.grad(expected, (q, k, v), g)
    b = torch.autograd.grad(result, (q, k, v), g)
    for x, y in zip((expected, *a), (result, *b)):
        torch.testing.assert_close(y, x, atol=1e-5, rtol=1.3e-6)
    changed = k.detach().clone()
    changed[..., 33:, :].mul_(10.0)
    other = matching_sdpa(q, changed, v, mask, factor)
    torch.testing.assert_close(other[..., :33, :], result[..., :33, :], atol=0, rtol=0)


@pytest.mark.parametrize(
    "kind", ("ragged", "causal", "rectangular", "wrong_boundaries", "different_heads")
)
def test_masks_and_layouts_needing_packed_attention(kind):
    q = torch.randn(1, 4, 8, 32)
    k = v = q
    mask = BlockDiagonalMask.from_seqlens([4, 4])
    if kind == "ragged":
        mask = BlockDiagonalMask.from_seqlens([3, 5])
    elif kind == "causal":
        mask = mask.make_causal()
    elif kind == "rectangular":
        k = v = torch.randn(1, 4, 10, 32)
        mask = BlockDiagonalMask.from_seqlens([4, 4], [5, 5])
    elif kind == "wrong_boundaries":
        mask = BlockDiagonalMask.from_seqlens([4, 4], [3, 5])
    else:
        k = v = k[:, :1]
    assert matching_lengths(q, k, v, mask) is None
