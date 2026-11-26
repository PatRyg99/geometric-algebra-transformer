import math

import pytest
import torch

import gatr.primitives.attention as attn


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("width", [8, 16, 32])
@pytest.mark.parametrize("kv_heads,wide_q", [(1, False), (4, True)])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("track_grad", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.float16, torch.bfloat16])
def test_packed_backend_inputs_and_gradients(
    monkeypatch, device, width, kv_heads, wide_q, weighted, track_grad, dtype
):
    torch.manual_seed(width)
    c = width // 2
    cv = c // 2 if wide_q else c
    def mv(heads, length, channels):
        # Exercise a strided component axis.
        return torch.randn(1, heads, length, channels, 32, device=device, dtype=dtype)[..., ::2].requires_grad_()
    def scalar(heads, length, channels):
        return torch.randn(1, heads, length, channels, device=device, dtype=dtype, requires_grad=True)
    q, k, v = mv(4, 7, c), mv(kv_heads, 11, c), mv(kv_heads, 11, cv)
    qs, ks, vs = scalar(4, 7, 4*c), scalar(kv_heads, 11, 4*c), scalar(kv_heads, 11, 4*cv)
    weights = scalar(4, 1, c)[0] if weighted else None
    mask = torch.ones(7, 11, device=device, dtype=torch.bool)
    mask[:, -1] = False
    captured = []
    dispatch = attn._sdpa_graph_breaking
    def capture(qp, kp, vp, attn_mask):
        assert attn_mask is mask
        captured.extend((qp, kp, vp))
        return dispatch(qp, kp, vp, attn_mask)
    monkeypatch.setattr(attn, "_sdpa_graph_breaking", capture)
    normalizer = lambda x: x / (0.01 + x.square())
    with torch.set_grad_enabled(track_grad):
        out = attn.geometric_attention(q, k, v, qs, ks, vs, normalizer, weights, mask)
    basis = attn._build_dist_basis(q.device, q.dtype)
    d = 8 * math.ceil(max(16*c, 20*cv)/8)
    def padded(parts):
        n = d - sum(p.shape[-1] for p in parts)
        return torch.cat([*parts, parts[0].new_zeros((*parts[0].shape[:-1], n))], -1)
    ref = []
    for i, (a, s) in enumerate(((q, qs), (k, ks))):
        dist = attn._build_dist_vec(a[..., [11, 12, 13, 14]], basis[i], normalizer)
        if i == 0 and weighted:
            dist = dist * weights[..., None]
        pack = padded([a[..., [0,2,3,4,8,9,10]].flatten(-2), dist.flatten(-2), s])
        ref.append(pack if i == 0 else pack * math.sqrt(d / (16*c)))
    ref.append(padded([v.flatten(-2), vs]))
    def bits(a, b):
        assert a.dtype == b.dtype
        assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    for actual, expected in zip(captured, ref):
        bits(actual, expected)
        assert actual.stride() == expected.stride()
    result = dispatch(*ref, mask)[2]
    expected = (result[..., :16*cv].reshape_as(out[0]), result[..., 16*cv:20*cv])
    for a, b in zip(out, expected):
        bits(a, b)
    if not track_grad:
        return
    args = (q,k,v,qs,ks,vs) + ((weights,) if weighted else ())
    grads = tuple(torch.randn_like(a) for a in out)
    for a, b in zip(torch.autograd.grad(out, args, grads), torch.autograd.grad(expected, args, grads)):
        bits(a, b)
