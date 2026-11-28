"""Unreduced/near-tie/rectangular tests for approximate streaming forward."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "benchmarks"))
import pytest
import torch
from check_attention_optimizer_edges import initial
from xformers.ops import memory_efficient_attention
from xformers.ops.fmha.attn_bias import BlockDiagonalMask

from gatr.primitives import _compensated_attention as comp
from gatr.primitives._guarded_attention_forward import GuardedForward as Streaming


@pytest.mark.parametrize("w", [8, 16, 32])
@pytest.mark.parametrize(
    "family",
    [
        "random",
        "offset_random",
        "cancelled_random",
        "rare_top",
        "concentrated",
        "coherent",
        "cancellation",
    ],
)
@pytest.mark.parametrize("adjoint", [1.0, 1e-6, 1e-8])
def test_values_vjps(w, family, adjoint):
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    xs = initial(33, w, family, 0.5)
    q, k, v = [t.detach().requires_grad_() for t in xs]
    q, k = q[..., : 8 * w], k[..., : 8 * w]
    starts = ([0, 17, 33], [0, 13, 33])
    mask = BlockDiagonalMask.from_seqlens([17, 16], [13, 20], device="cuda")
    scale = (10 * w) ** -0.5
    native = memory_efficient_attention(
        torch.nn.functional.pad(q, (0, 2 * w)).transpose(1, 2).contiguous(),
        torch.nn.functional.pad(k, (0, 2 * w)).transpose(1, 2).contiguous(),
        v.transpose(1, 2).contiguous(),
        attn_bias=mask,
        scale=scale,
    ).transpose(1, 2)
    candidate = Streaming.apply(q, k, v, mask, scale, starts)
    torch.testing.assert_close(candidate, native)
    gy = torch.randn_like(native) * adjoint
    old = torch.autograd.grad(native, (q, k, v), gy)
    new = torch.autograd.grad(candidate, (q, k, v), gy)
    for a, b in zip(old, new):
        assert bool(torch.isfinite(b).all())
        torch.testing.assert_close(b, a)


def test_higher_derivative():
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    q, k, v = [torch.randn(1, 4, 17, f, device="cuda", requires_grad=True) for f in (128, 128, 160)]
    mask = BlockDiagonalMask.from_seqlens([17], device="cuda")
    from gatr.primitives._attention_common import _reference

    ys = [
        _reference(q, k, v, ([0, 17], [0, 17]), 160**-0.5),
        Streaming.apply(q, k, v, mask, 160**-0.5, ([0, 17], [0, 17])),
    ]
    results = []
    for y in ys:
        g = torch.autograd.grad(y.sin().sum() * 1e-8, (q, k, v), create_graph=True)
        gg = torch.autograd.grad(sum(t.square().sum() for t in g), (q, k, v))
        results.append(gg)
    for a, b in zip(*results):
        torch.testing.assert_close(b, a)


pytestmark = pytest.mark.usefixtures("guarded_precision")
