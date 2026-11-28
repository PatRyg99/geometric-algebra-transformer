"""Independent Torch range reference, nonfinite and boundary checks."""
import pytest
import torch

from gatr.primitives._attention_signal_budget import backward_range_ok as fused


def reference(q, k, v, g, scale):
    qn, kn, vn, gn = [t.square().mean(-1).amax(-1) for t in (q, k, v, g)]
    bound = (qn * kn).sqrt() * q.shape[-1] * abs(scale)
    original = (qn <= 16) & (kn <= 16) & (vn <= 16) & (gn <= 1e-10) & (bound <= 32)
    extended = (
        (qn <= 32)
        & (kn <= 32)
        & (vn <= 16)
        & (gn <= 1e-10)
        & (bound <= 128)
        & ((vn * gn).sqrt() * (1 + bound) <= 1e-5)
    )
    return bool((original | extended).all())


@pytest.fixture(autouse=True)
def platform():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5):
        pytest.skip("Validated SM75 range-screen platform")


@pytest.mark.parametrize("w", [8, 16, 32])
@pytest.mark.parametrize("n", [17, 127, 5000])
def test_conservative_acceptance(w, n, monkeypatch):
    torch.manual_seed(w + n)
    q = torch.randn(1, 4, n, 8 * w, device="cuda") * 0.5 + 1.8
    k = torch.randn_like(q) * 0.5 + 1.8
    v = torch.randn(1, 4, n, 10 * w, device="cuda") * 0.3
    g = torch.randn_like(v) * 1e-8
    for factor in (0.25, 0.5, 1.0, 1.5, 2.0, 5.0):
        args = (q, k, v, g * factor)
        expected = reference(*args, scale=(10 * w) ** -0.5)
        actual = fused(*args, scale=(10 * w) ** -0.5)
        assert not actual or expected
    assert fused(q, k, v, g, scale=(10 * w) ** -0.5) == reference(
        q, k, v, g, scale=(10 * w) ** -0.5
    )


@pytest.mark.parametrize("index", [0, 1, 2, 3])
@pytest.mark.parametrize("special", [float("inf"), float("-inf"), float("nan"), 1e30])
def test_nonfinite_reject(index, special, monkeypatch):
    tensors = [torch.randn(1, 4, 17, f, device="cuda") for f in (128, 128, 160, 160)]
    tensors[-1].mul_(1e-8)
    tensors[index][0, 0, 0, 0] = special
    assert not fused(*tensors)


@pytest.mark.parametrize("scale", [float("inf"), float("-inf"), float("nan")])
def test_nonfinite_scale(scale, monkeypatch):
    tensors = [torch.randn(1, 4, 17, f, device="cuda") for f in (128, 128, 160, 160)]
    tensors[-1].mul_(1e-8)
    assert not fused(*tensors, scale=scale)


@pytest.mark.parametrize("n", [33, 513, 5000])
@pytest.mark.parametrize("center", [0.0, 2.0, 4.0])
@pytest.mark.parametrize("sigma", [0.24, 0.24999, 0.25, 0.25001, 0.26])
def test_fused_feature_screen_is_conservative(n, center, sigma):
    from gatr.primitives._attention_signal_budget import forward_range_ok

    torch.manual_seed(911 + n)
    q = torch.randn(1, 4, n, 128, device="cuda") * 0.5 + 1.0
    k = torch.randn_like(q) * 0.5 + 1.0
    v = torch.zeros(1, 4, n, 160, device="cuda")
    wave = torch.sin(torch.arange(n, device="cuda") * 2 * torch.pi / n)
    v[..., 0] = center + sigma * 2**0.5 * wave
    actual = forward_range_ok(q, k, v, 160**-0.5)
    variance = v.var(-2, correction=0).amax(-1)
    span = (v.amax(-2) - v.amin(-2)).amax(-1)
    qn, kn, vn = [t.square().mean(-1).amax(-1) for t in (q, k, v)]
    bound = (qn * kn).sqrt() * 128 * 160**-0.5
    expected = bool(
        (
            (qn <= 32)
            & (kn <= 32)
            & (vn <= 0.25)
            & (bound <= 128)
            & (bound * vn.sqrt() <= 32)
            & (variance <= 0.0625)
            & (span <= 1.5)
        ).all()
    )
    assert not actual or expected
