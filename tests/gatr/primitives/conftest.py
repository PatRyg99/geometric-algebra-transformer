"""Explicit opt-in fixtures for the extended FP32 attention strategies."""
import pytest
import torch


@pytest.fixture(params=("streaming", "cached"))
def guarded_precision(request, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from gatr.primitives import _compensated_attention as comp
    from gatr.primitives import _compensated_word_attention as word
    from gatr.utils import fused_cuda

    if torch.cuda.get_device_capability() != (7, 5) and not comp._supported(torch.device("cuda")):
        pytest.skip("Non-SM75 qualification requires its explicit experimental platform opt-in")

    precision = torch.get_float32_matmul_precision()
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    monkeypatch.setattr(comp, "_MIN_TOKENS", 1)
    monkeypatch.setattr(comp, "_RANGE_POLICY", "signal_budget")
    monkeypatch.setattr(comp, "_FORWARD_POLICY", request.param)
    monkeypatch.setattr(comp, "_FORWARD", True)
    monkeypatch.setattr(comp, "_WORD_ONLY", True)
    monkeypatch.setattr(word, "_FUSE_SCORE_ADJOINT", True)
    monkeypatch.setattr(
        fused_cuda, "_REQUESTED", fused_cuda._REQUESTED | {"pack_shared_heads", "attention_strides"}
    )
    yield request.param
    torch.set_float32_matmul_precision(precision)
    torch.backends.cuda.matmul.allow_tf32 = tf32
