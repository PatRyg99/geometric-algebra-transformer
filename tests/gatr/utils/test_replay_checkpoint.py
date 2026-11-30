"""Checkpoint recomputation must use the same tensor-saving implementation."""
import copy

import pytest
import torch
from torch import nn

from gatr.utils import _attention_graph_context as execution, fused_cuda
from gatr.utils.module_replay import replay_modules, _REGISTRY


def test_checkpoint_parent_links_survive_close_and_honour_configuration():
    parent = nn.Sequential(nn.Linear(8, 8), nn.Dropout(0.1))
    parent._checkpoint_mlp = True
    keys = tuple(parent.state_dict())
    with replay_modules([parent]) as controller:
        assert controller.modules == (parent,)
        assert execution.checkpointed(parent[0])
    assert execution.checkpointed(parent[0])
    assert tuple(parent.state_dict()) == keys
    parent._checkpoint_mlp = False
    assert not execution.checkpointed(parent[0])


@pytest.mark.parametrize("dropout", [0.0, 0.1])
@pytest.mark.parametrize("stochastic", [False, True])
@pytest.mark.parametrize("after_close", [False, True])
def test_checkpointed_gatr_rng_and_gradients(dropout, stochastic, after_close, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from gatr.layers.gatr_block import GATrBlock
    from gatr.layers.attention.config import SelfAttentionConfig
    from gatr.layers.mlp.config import MLPConfig
    from gatr.primitives import attention as primitive

    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(7190)
    model = GATrBlock(
        8,
        32,
        SelfAttentionConfig(num_heads=4),
        MLPConfig(),
        dropout_prob=dropout,
        checkpoint=["mlp", "attention"],
    ).cuda()
    native = copy.deepcopy(model)
    x = (torch.randn(1, 137, 8, 16, device="cuda") * 0.1).requires_grad_()
    s = (torch.randn(1, 137, 32, device="cuda") * 0.1).requires_grad_()
    reference = torch.randn(1, 1, 1, 16, device="cuda")
    monkeypatch.setattr(fused_cuda, "_REQUESTED", frozenset())
    monkeypatch.setattr(primitive, "_ATTENTION_BACKEND", "xformers")
    torch.manual_seed(9051)
    expected = native(x, s, reference_mv=reference)
    ref = torch.autograd.grad(
        sum(t.square().mean() for t in expected), (x, s, *native.parameters())
    )
    state = torch.cuda.get_rng_state()
    monkeypatch.setattr(
        fused_cuda,
        "_REQUESTED",
        frozenset(
            (
                "views",
                "select",
                "attention",
                "norm_fused",
                "mlp_graph",
                "attention_graph",
                "active_grade",
            )
        ),
    )
    monkeypatch.setattr(primitive, "_ATTENTION_BACKEND", "compensated_backward")
    torch.manual_seed(9051)
    with replay_modules([model], stochastic_replay=stochastic, verbose=False) as controller:
        actual = model(x, s, reference_mv=reference)
        assert not _REGISTRY[model].records
        if after_close:
            controller.close()
        got = torch.autograd.grad(
            sum(t.square().mean() for t in actual), (x, s, *model.parameters())
        )
    assert torch.equal(state, torch.cuda.get_rng_state())
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b)
    for a, b in zip(got, ref):
        torch.testing.assert_close(a, b)
