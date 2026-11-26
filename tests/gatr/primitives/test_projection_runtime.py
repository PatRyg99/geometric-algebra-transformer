"""Compare the eager projection path with the original einsum and scalar correction."""
import pytest
import torch

from gatr.interface import embed_scalar
from gatr.layers.linear import EquiLinear
from gatr.primitives.linear import _compute_pin_equi_linear_basis, equi_linear
from gatr.utils.einsum import gatr_einsum_with_path


def original(x, weight):
    basis = _compute_pin_equi_linear_basis(x.device, x.dtype)
    return gatr_einsum_with_path("y x a, a i j, ... x j -> ... y i", weight, basis, x, path=[0, 1, 0, 1])


def original_layer(layer, x, s):
    y = original(x, layer.weight)
    if layer.bias is not None:
        y = y + embed_scalar(layer.bias)
    if layer.s2mvs is not None and s is not None:
        y[..., 0] += layer.s2mvs(s)
    scalars = layer.mvs2s(x[..., 0]) if layer.mvs2s is not None else None
    if layer.s2s is not None and s is not None:
        scalars = scalars + layer.s2s(s)
    return y, scalars


def same_bits(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    assert torch.equal(a.reshape(-1).contiguous().view(torch.uint8), b.reshape(-1).contiguous().view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="eager CUDA projection")
@pytest.mark.parametrize("width", [8, 16, 32])
@pytest.mark.parametrize("leading", [(13,), (2, 3), (1,), (), (0,)])
@pytest.mark.parametrize("layout", ["contiguous", "strided"])
@pytest.mark.parametrize("out_factor", [0, 1, 2])
def test_primitive_and_vjp(width, leading, layout, out_factor):
    torch.manual_seed(width)
    x = torch.randn(*leading, width, 16 if layout == "contiguous" else 32,
                    device="cuda", requires_grad=True)
    weight = torch.randn(max(1, width*out_factor), width, 9, device="cuda", requires_grad=True)
    v = x if layout == "contiguous" else x[..., ::2]
    ref, got = original(v, weight), equi_linear(v, weight)
    same_bits(got, ref)
    assert got.stride() == ref.stride()
    cotangent = torch.randn(*ref.shape, 2, device="cuda")[..., 0]
    grads_ref = torch.autograd.grad(ref, (x,weight), cotangent, create_graph=True)
    grads_got = torch.autograd.grad(got, (x,weight), cotangent, create_graph=True)
    for u, v in zip(grads_ref, grads_got):
        same_bits(u, v)
    second_ref = torch.autograd.grad(sum(t.square().sum() for t in grads_ref), (x,weight))
    second_got = torch.autograd.grad(sum(t.square().sum() for t in grads_got), (x,weight))
    for u, v in zip(second_ref,second_got):
        same_bits(u,v)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="eager CUDA projection")
@pytest.mark.parametrize("width", [8, 16, 32])
@pytest.mark.parametrize("case", ["regular", "scalar_broadcast", "without_scalars", "biasless", "no_outer_scalar"])
def test_full_layer_and_composed_input_gradient(width, case):
    torch.manual_seed(width)
    scalar_in = None if case == "without_scalars" else 4*width
    scalar_out = None if case == "no_outer_scalar" else 4*width
    layer = EquiLinear(width, width, scalar_in, scalar_out, bias=case!="biasless").cuda()
    x = torch.randn(6, width, 16, device="cuda", requires_grad=True)
    s = torch.randn(1 if case=="scalar_broadcast" else 6, scalar_in, device="cuda", requires_grad=True) if scalar_in else None
    main_output = None
    variables = (x,) if s is None else (x,s)
    variables += tuple(layer.parameters())
    def run(op):
        nonlocal main_output
        result = tuple(t for t in op() if t is not None)
        if main_output is None:
            main_output = result
        else:
            for got,ref in zip(result,main_output):
                same_bits(got,ref)
        # Include a second route to the input to exercise composed accumulation.
        loss = (x.sin()*x).sum() + sum(t.square().mean() for t in result)
        return torch.autograd.grad(loss, variables, allow_unused=True, create_graph=True)
    a = run(lambda: original_layer(layer,x,s))
    b = run(lambda: layer(x,s))
    for u,v in zip(a,b):
        assert (u is None)==(v is None)
        if u is not None:
            same_bits(u,v)
    for u,v in zip(torch.autograd.grad(sum(t.sum() for t in a if t is not None),variables,allow_unused=True),
                   torch.autograd.grad(sum(t.sum() for t in b if t is not None),variables,allow_unused=True)):
        assert (u is None)==(v is None)
        if u is not None:
            same_bits(u,v)


@pytest.mark.parametrize("device", ["cpu","cuda"])
@pytest.mark.parametrize("dtype", [torch.float64,torch.float16,torch.bfloat16,torch.float32])
def test_floating_special_values(device,dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA")
    x = torch.randn(5,8,16,device=device,dtype=dtype)
    coeffs = torch.randn(7,8,9,device=device,dtype=dtype)
    x[0].fill_(-0.)
    x[1,0,:3] = torch.tensor([float("nan"),float("inf"),-float("inf")])
    coeffs[0,0,:4] = torch.tensor([-0.,torch.finfo(dtype).tiny,float("inf"),float("nan")])
    same_bits(original(x,coeffs),equi_linear(x,coeffs))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA autocast and functorch")
@pytest.mark.parametrize("amp", [torch.float16, torch.bfloat16])
def test_autocast_and_jvp(amp):
    if amp == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("no native BF16")
    x = torch.randn(3,8,16,device="cuda")
    w = torch.randn(4,8,9,device="cuda")
    with torch.autocast("cuda",dtype=amp):
        same_bits(original(x,w),equi_linear(x,w))
    a = torch.func.jvp(original,(x,w),(torch.ones_like(x),torch.ones_like(w)))
    b = torch.func.jvp(equi_linear,(x,w),(torch.ones_like(x),torch.ones_like(w)))
    for u,v in zip(a,b):
        same_bits(u,v)
