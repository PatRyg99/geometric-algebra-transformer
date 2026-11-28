import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "benchmarks"))
import pytest
import torch
from check_attention_optimizer_edges import initial
from xformers.ops import memory_efficient_attention
from xformers.ops.fmha.attn_bias import BlockDiagonalMask

from gatr.primitives._guarded_attention_forward import GuardedForward as Streaming


@pytest.mark.parametrize("w", [8, 16])
@pytest.mark.parametrize("family", ["offset_random", "cancelled_random", "rare_top", "coherent"])
@pytest.mark.parametrize("repeats", [1, 152])
@pytest.mark.parametrize("concentrated", [False, True])
def test_componentwise_value_stress(w, family, repeats, concentrated):
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    q, k, v = initial(33, w, family, 0.5)
    q, k = q[..., : 8 * w], k[..., : 8 * w]
    if concentrated:
        source = v[..., min(72, 10 * w - 1)].clone()
        v.zero_()
        v[..., 0] = source * 3.0
    else:
        v.mul_(0.2)
    q, k, v = [t.repeat_interleave(repeats, dim=-2) for t in (q, k, v)]
    n = q.shape[-2]
    mask = BlockDiagonalMask.from_seqlens([n], device="cuda")
    scale = (10 * w) ** -0.5
    expected = memory_efficient_attention(
        torch.nn.functional.pad(q, (0, 2 * w)).transpose(1, 2).contiguous(),
        torch.nn.functional.pad(k, (0, 2 * w)).transpose(1, 2).contiguous(),
        v.transpose(1, 2).contiguous(),
        attn_bias=mask,
        scale=scale,
    ).transpose(1, 2)
    actual = Streaming.apply(q, k, v, mask, scale, ([0, n], [0, n]))
    torch.testing.assert_close(actual, expected)


pytestmark = pytest.mark.usefixtures("guarded_precision")
