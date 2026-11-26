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
def test_composed_normalization_gradient(device, width, monkeypatch):
    # x feeds both the numerator and the norm. Autograd accumulates three
    # contributions here, which exercises rounding absent in an isolated VJP.
    import gatr.primitives.normalization as normalization

    torch.manual_seed(6017 + width)
    x = torch.randn(1, 128, width, 16, device=device, requires_grad=True)
    actual = normalization.equi_layer_norm(x)
    grad = torch.autograd.grad(actual.sum(), x)[0]
    monkeypatch.setattr(normalization, "inner_product", reference)
    expected = normalization.equi_layer_norm(x)
    bits(actual, expected)
    bits(grad, torch.autograd.grad(expected.sum(), x)[0])
