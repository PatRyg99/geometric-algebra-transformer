"""Exact storage compaction of the validated one-product FP32 score VJP."""
import math

import pytest
import torch
import triton

from gatr.primitives import _attention_score_adjoint as score
from gatr.primitives import _compensated_attention_kernels as p
from gatr.primitives import _guarded_attention_forward as guard


@pytest.fixture(autouse=True)
def precision():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5):
        pytest.skip("Validated SM75 FP32 backend")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False


def words(nq, nk):
    raw = torch.randn(4, nq, nk, device="cuda") * 0.1
    packed = torch.empty_like(raw, dtype=torch.int32)
    ps = 2.0 ** -math.ceil(math.log2(nk))
    p._prob_pack[(4 * nq,)](raw, raw, packed, nk, 1.0, ps, triton.next_power_of_2(nk), num_warps=8)
    return packed, ps


def high_half(value):
    return value.view(torch.float16).reshape(*value.shape, 2)[..., 0]


@pytest.mark.parametrize("products", [1, 3])
@pytest.mark.parametrize("nq,nk", [(17, 113), (129, 64), (5000, 5000)])
def test_score_and_probability_compaction_preserves_exact_high_bits(products, nq, nk):
    torch.manual_seed(881 + nq)
    packed, ps = words(nq, nk)
    before = packed.clone()
    gp = p.pack(torch.randn(4, nq, 160, device="cuda") * 0.03)
    vp = p.pack(torch.randn(4, nk, 160, device="cuda") * 0.04)
    delta = torch.randn(4, nq, device="cuda") * 0.01
    args = (gp, vp, packed, delta, ps, 128 * ps, 160**-0.5, nq)
    reference = score.multiply_and_pack(*args, separate=True, products=products)
    high = score.multiply_and_pack(*args, separate=True, products=products, output_high=True)
    compact, probability = score.multiply_and_pack(
        *args, separate=True, products=products, output_high=True, probability_high=True
    )
    assert high.dtype == compact.dtype == probability.dtype == torch.float16
    assert high.numel() * high.element_size() == reference.numel() * 2
    assert torch.equal(high, high_half(reference))
    assert torch.equal(compact, high)
    assert torch.equal(probability, high_half(before))
    assert torch.equal(packed, before)


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("features", [128, 160])
def test_high_word_gemm_is_bitwise_equal_to_retained_word_product(transpose, features):
    packed, ps = words(129, 113)
    dense = high_half(packed).contiguous()
    if transpose:
        packed, dense = packed.transpose(-1, -2), dense.transpose(-1, -2)
    rhs = p.pack(torch.randn(4, packed.shape[-1], features, device="cuda") * 0.05)
    scale = p.constant(packed.device, 4, ps)
    reference = p.multiply(p.Words(packed, scale), rhs, products=1)
    actual = p.multiply(p.Words(dense, scale), rhs, products=1)
    assert torch.equal(actual, reference)
    for products in (2, 3):
        with pytest.raises(ValueError, match="one-product"):
            p.multiply(p.Words(dense, scale), rhs, products=products)


@pytest.mark.parametrize("mode", ["high", "compact"])
@pytest.mark.parametrize(
    "needs", [(True, True, True), (True, False, True), (False, True, False), (False, False, True)]
)
@pytest.mark.parametrize("score_products", [1, 3])
def test_all_and_partial_vjps_preserve_legacy_values(mode, needs, score_products, monkeypatch):
    torch.manual_seed(901)
    nq, nk = 37, 113
    packed, ps = words(nq, nk)
    saved = packed.clone()
    qp, kp, vp = (
        p.pack(torch.randn(4, n, f, device="cuda") * 0.05)
        for n, f in ((nq, 128), (nk, 128), (nk, 160))
    )
    g = torch.randn(4, nq, 160, device="cuda") * 1e-8
    gp = p.pack(g)
    out = torch.randn_like(g) * 0.05
    args = (qp, kp, vp, gp, g, out, 160**-0.5, needs, packed, ps)
    monkeypatch.setattr(guard, "_SCORE_TAPE", "legacy")
    reference = guard._cached_packed_vjp(*args, products=1, score_products=score_products)
    monkeypatch.setattr(guard, "_SCORE_TAPE", mode)
    actual = guard._cached_packed_vjp(*args, products=1, score_products=score_products)
    for expected, value in zip(reference, actual):
        if expected is None:
            assert value is None
        else:
            assert torch.equal(value, expected)
    assert torch.equal(packed, saved)


def test_compaction_requires_separate_score_workspace():
    packed, ps = words(17, 113)
    gp = p.pack(torch.randn(4, 17, 160, device="cuda"))
    vp = p.pack(torch.randn(4, 113, 160, device="cuda"))
    delta = torch.zeros(4, 17, device="cuda")
    with pytest.raises(ValueError, match="separate"):
        score.multiply_and_pack(gp, vp, packed, delta, ps, 128 * ps, 1.0, 17, output_high=True)
