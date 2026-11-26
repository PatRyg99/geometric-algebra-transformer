import pytest
import torch

from gatr.primitives.invariants import INNER_PRODUCT_INDICES, _inner_product_indices, inner_product
from gatr.primitives.normalization import equi_layer_norm


def reference(x, y):
    idx = INNER_PRODUCT_INDICES.to(x.device)
    return torch.einsum("...i,...i->...", x[..., idx], y[..., idx]).unsqueeze(-1)


def bits(actual, expected):
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("width", [8, 16, 32])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.float16, torch.bfloat16])
def test_gather_cache_and_aliases(device, width, dtype):
    torch.manual_seed(17)
    x = torch.randn(2, width, 16, device=device, dtype=dtype, requires_grad=True)
    _inner_product_indices.clear()
    with torch.inference_mode():
        bits(inner_product(x, x), reference(x, x))
    assert not torch.is_inference(_inner_product_indices(x.device))
    for y in (x, x.detach().clone().requires_grad_(), x[:, :1], x[:, :1].expand_as(x)):
        got = inner_product(x, y)
        expected = reference(x, y)
        bits(got, expected)
        cotangent = torch.randn_like(got)
        variables = (x,) if y is x else (x, y)
        grads = torch.autograd.grad(got, variables, cotangent, create_graph=True)
        refs = torch.autograd.grad(expected, variables, cotangent, create_graph=True)
        for grad, ref in zip(grads, refs):
            bits(grad, ref)
        bits(torch.autograd.grad(sum(g.sum() for g in grads), x)[0],
             torch.autograd.grad(sum(g.sum() for g in refs), x)[0])


@pytest.mark.parametrize("width", [8, 16, 32])
def test_norm_clamp_and_nonstandard_channel_axis(width):
    x = torch.zeros(width, 3, 16, dtype=torch.float64)
    x[:, :, 1] = 12  # Ideal component is absent from the norm.
    x[:, :, 0] = torch.tensor([0., 1., 2.])
    expected = 2 * x / reference(x, x).mean(0, keepdim=True).clamp_min(1.).sqrt()
    bits(equi_layer_norm(x, channel_dim=0, gain=2., epsilon=1.), expected)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("width", [8, 16, 32])
def test_shared_gather_special_cotangents(device, width):
    patterns = [0, -2147483648, 1, 0x600000, 0x800000, 0x3f800000,
                0x7f800000, -0x00800000, 0x7f800001, 0x7fc00012, -0x003ffff2]
    values = torch.tensor(patterns, device=device, dtype=torch.int32).view(torch.float32)
    x = values[:, None, None, None].expand(-1, len(values), width, 16).clone().requires_grad_()
    cotangent = values[None, :, None, None].expand(len(values), -1, width, 1)
    result, expected = inner_product(x, x), reference(x, x)
    bits(result, expected)
    a, = torch.autograd.grad(result, x, cotangent, create_graph=True)
    b, = torch.autograd.grad(expected, x, cotangent, create_graph=True)
    bits(a, b)
    seed = torch.ones_like(x)
    bits(torch.autograd.grad(a, x, seed)[0], torch.autograd.grad(b, x, seed)[0])
