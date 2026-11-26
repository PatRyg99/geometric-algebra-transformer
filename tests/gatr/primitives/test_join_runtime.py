from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from gatr.primitives.dual import _build_join_basis, _compute_efficient_join, efficient_equivariant_join


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_join_table_bits(device, dtype):
    target = torch.device(device)
    original = _build_join_basis(target, dtype)
    _compute_efficient_join.clear()
    with torch.inference_mode():
        actual = _compute_efficient_join(target, dtype)
    assert not torch.is_inference(actual)
    assert torch.equal(actual.view(torch.uint8), original.view(torch.uint8))
    assert actual is _compute_efficient_join(target, dtype)


@pytest.mark.parametrize("width", [8, 16, 32])
def test_join_broadcast_and_derivatives(width):
    from gatr.utils.einsum import gatr_einsum

    torch.manual_seed(31)
    args = [torch.randn(*shape, dtype=torch.float64, requires_grad=True) for shape in
            ((2, width, 16), (1, width, 16), (2, 1, 16))]
    x, y, ref = args
    original = _build_join_basis(x.device, x.dtype)
    expected = ref[..., [14]] * gatr_einsum("i j k , ... j, ... k -> ... i", original, x, y)
    actual = efficient_equivariant_join(*args)
    def check(a, b):
        assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    check(actual, expected)
    cotangent = torch.randn_like(actual)
    grads = torch.autograd.grad(actual, args, cotangent, create_graph=True)
    refs = torch.autograd.grad(expected, args, cotangent, create_graph=True)
    for a, b in zip(grads, refs):
        check(a, b)
    for a, b in zip(torch.autograd.grad(sum(g.sum() for g in grads), args),
                    torch.autograd.grad(sum(g.sum() for g in refs), args)):
        check(a, b)


def test_concurrent_join_load():
    _compute_efficient_join.clear()
    with ThreadPoolExecutor(2) as pool:
        tables = list(pool.map(lambda _: _compute_efficient_join(), range(2)))
    assert torch.equal(tables[0].view(torch.uint8), tables[1].view(torch.uint8))
