import pytest
import torch

from gatr.primitives import _compensated_attention_kernels as p
from gatr.primitives import _compensated_word_attention as word


@pytest.mark.parametrize("w", [8, 16, 32])
@pytest.mark.parametrize("n", [17, 129, 500])
@pytest.mark.parametrize(
    "needs", [(True, True, True), (True, False, False), (False, True, False), (False, False, True)]
)
def test_packed_native_order(w, n, needs, monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5):
        pytest.skip("SM75 score-adjoint fusion")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(211 + w + n)
    q, k, v = [torch.randn(4, n, f, device="cuda") * 0.5 for f in (8 * w, 8 * w, 10 * w)]
    g = torch.randn_like(v) * 1e-8
    scale = (10 * w) ** -0.5
    out = torch.softmax(q @ k.transpose(-1, -2) * scale, -1) @ v
    qp, kp, vp, gp = map(p.pack, (q, k, v, g))
    monkeypatch.setattr(word, "_FUSE_SCORE_ADJOINT", False)
    a = word._packed(qp, kp, vp, gp, g, out, scale, needs)
    monkeypatch.setattr(word, "_FUSE_SCORE_ADJOINT", True)
    b = word._packed(qp, kp, vp, gp, g, out, scale, needs)
    for x, y in zip(a, b):
        if x is None:
            assert y is None
        else:
            assert bool(torch.isfinite(y).all())
            torch.testing.assert_close(y, x)
            assert torch.equal(y, x)
