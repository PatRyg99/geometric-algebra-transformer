"""Rejected legacy flags retain native behavior; guarded replacements remain opt-in."""
import pytest

from gatr.utils import fused_cuda


@pytest.mark.parametrize("name", ("flash", "flash_aos", "scalar_joint"))
def test_retired_forward_flags_cannot_activate(name, monkeypatch):
    monkeypatch.setattr(fused_cuda, "_REQUESTED", frozenset((name,)))
    monkeypatch.setattr(fused_cuda, "_supported", lambda device: True)
    assert not fused_cuda.enabled(name, None)


@pytest.mark.parametrize("name", ("gp_backward", "join_backward"))
def test_guarded_backward_flags_are_independent(name, monkeypatch):
    monkeypatch.setattr(fused_cuda, "_REQUESTED", frozenset((name,)))
    monkeypatch.setattr(fused_cuda, "_supported", lambda device: True)
    assert fused_cuda.enabled(name, None)
