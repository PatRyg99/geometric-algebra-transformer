import pytest, torch
from gatr.utils import cuda_graphs as t

pytest.importorskip("triton")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph-copy validation")


@pytest.mark.parametrize("count", [2, 3])
@pytest.mark.parametrize("layout", ["contiguous", "strided", "double", "broadcast"])
def test_copy_values_and_fallback(count, layout):
    shapes = [(8193, 16), (8193, 4), (1, 16)][:count]
    dtype = torch.float64 if layout == "double" else torch.float32
    src = [torch.randn(shape, device="cuda", dtype=dtype) for shape in shapes]
    dst = [torch.empty_like(x) for x in src]
    if layout == "strided":
        src = [x.transpose(0, 1) for x in src]
        dst = [torch.empty(x.shape, device=x.device, dtype=x.dtype) for x in src]
    if layout == "broadcast":
        src = [x[:1] for x in src]
    src[0].reshape(-1)[0] = float("nan")
    before = t._COUNTS["batched_input_copies"]
    with torch.no_grad():
        t._copy_inputs(dst, src)
    for a, b in zip(dst, src):
        torch.testing.assert_close(a, b.expand_as(a), atol=0, rtol=0, equal_nan=True)
    assert (t._COUNTS["batched_input_copies"] > before) == (
        layout == "contiguous" and t._BATCHED_INPUT_COPIES
    )


@pytest.mark.parametrize("count", [2, 3])
def test_fp32_payload_bits_are_preserved(count):
    # Include signed zero, subnormal values, infinities and a NaN payload.
    words = torch.tensor(
        [0, -2147483648, 1, -2147483647, 2139095039, 2139095040, -8388608, 2143289345],
        device="cuda",
        dtype=torch.int32,
    )
    source = [words.repeat(129).view(torch.float32) for _ in range(count)]
    target = [torch.empty_like(x) for x in source]
    with torch.no_grad():
        t._copy_inputs(target, source)
    for a, b in zip(target, source):
        assert torch.equal(a.view(torch.int32), b.view(torch.int32))
