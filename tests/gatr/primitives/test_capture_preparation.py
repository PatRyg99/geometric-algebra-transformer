"""Owned graphs must not ask Dynamo to specialize during capture."""
import torch

from gatr.primitives import _centered_attention_forward as centered
from gatr.utils._attention_graph_context import FLAGS


def test_deferred_preparation_does_not_enter_dynamo(monkeypatch):
    def unexpected_compile(*args, **kwargs):
        raise AssertionError("Dynamo entry inside an owned capture")

    monkeypatch.setattr(centered, "compiled", unexpected_compile)
    torch.manual_seed(813)
    q = torch.randn(1, 4, 7, 128) * 0.1
    k = torch.randn(1, 1, 7, 128) * 0.1
    v = torch.randn(1, 1, 7, 160) * 0.1
    starts = ((0, 7), (0, 7))
    expected_flag, expected = centered.tensors(q, k, v, starts, 0.1)
    deferred = []
    token = FLAGS.set(deferred)
    try:
        actual = centered.prepare(q, k, v, starts, 0.1)
    finally:
        FLAGS.reset(token)
    assert len(deferred) == 1
    torch.testing.assert_close(deferred[0].all(), expected_flag)
    for a, b in zip(actual[0], expected[0]):
        if isinstance(a, torch.Tensor):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        else:
            assert a == b
