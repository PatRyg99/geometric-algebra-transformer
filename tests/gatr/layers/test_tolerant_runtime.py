"""Numerical and stateful regressions for opt-in tolerance-based backends."""
import copy
from contextlib import contextmanager

import pytest
import torch
import torch.nn.functional as F

from gatr.layers._joint_scalar import JointScalar
from gatr.layers.mlp.config import MLPConfig
from gatr.layers.mlp.mlp import GeoMLP
from gatr.utils import fused_cuda


@contextmanager
def flags(value):
    previous = fused_cuda._REQUESTED
    fused_cuda._REQUESTED = frozenset(value.split(","))
    try:
        yield
    finally:
        fused_cuda._REQUESTED = previous


def close(a, b):
    if a is None or b is None:
        assert a is b
    else:
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1.3e-6, equal_nan=True)


@pytest.mark.parametrize("width", [8, 16, 32])
@pytest.mark.parametrize("shape", [(), (7,), (2, 3)])
@pytest.mark.parametrize("active", [0, 1, 2])
def test_joint_scalar(width, shape, active):
    torch.manual_seed(771)
    values = [
        torch.randn(*shape, 4 * width, device="cuda", requires_grad=True),
        torch.randn(width, 4 * width, device="cuda", requires_grad=True),
        torch.randn(width, device="cuda", requires_grad=True),
        torch.randn(4 * width, 4 * width, device="cuda", requires_grad=True),
        torch.randn(4 * width, device="cuda", requires_grad=True),
    ]

    def evaluate(joint):
        x, w1, b1, w2, b2 = values
        out = JointScalar.apply(*values) if joint else (F.linear(x, w1, b1), F.linear(x, w2, b2))
        chosen = out if active == 2 else (out[active],)
        grad = torch.autograd.grad(
            sum(t.square().mean() for t in chosen), values, create_graph=True, allow_unused=True
        )
        second = torch.autograd.grad(
            sum(t.sum() for t in grad if t is not None), values, allow_unused=True
        )
        return out, grad, second

    reference, result = evaluate(False), evaluate(True)
    for aa, bb in zip(reference, result):
        for a, b in zip(aa, bb):
            close(a, b)


@pytest.mark.parametrize("width", [8, 16, 32])
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize(
    "mode", ["ordinary", "repeated", "accumulate", "unused", "higher", "optimizer"]
)
def test_mlp_graph(width, mode, shared):
    torch.manual_seed(771)
    torch.use_deterministic_algorithms(False)
    model = GeoMLP(
        MLPConfig(mv_channels=[width, width, width], s_channels=[4 * width] * 3, dropout_prob=0.0)
    ).cuda()
    inputs = [
        torch.randn(13, width, 16, device="cuda", requires_grad=True),
        torch.randn(13, 4 * width, device="cuda", requires_grad=True),
        torch.randn(1, 16, device="cuda", requires_grad=True),
    ]
    reference = copy.deepcopy(model)
    optimized = copy.deepcopy(model)

    def evaluate(module, enabled):
        opt = torch.optim.SGD(module.parameters(), lr=1e-3)
        result = []
        with flags(
            "attention,routing,norm,norm_fused,scalar_joint,flash_aos,views"
            + (",mlp_graph" if enabled else "")
            + (",mlp_graph_shared" if enabled and shared else "")
        ):
            for step in range(3 if mode == "optimizer" else 1):
                args = [t.detach().clone().requires_grad_() for t in inputs]
                targets = [*args, *module.parameters()]
                out = module(*args)
                if mode == "repeated":
                    extra = module(*(t * 1.01 for t in args))
                    loss = sum(t.square().mean() for t in (*out, *extra))
                elif mode == "unused":
                    loss = out[0].square().mean()
                else:
                    loss = sum(t.square().mean() for t in out)
                if mode == "accumulate":
                    loss.backward()
                    extra = module(*(t * 1.01 for t in args))
                    sum(t.square().mean() for t in extra).backward()
                    gradients = tuple(t.grad for t in targets)
                else:
                    gradients = torch.autograd.grad(
                        loss, targets, create_graph=mode == "higher", allow_unused=True
                    )
                second = ()
                if mode == "higher":
                    second = torch.autograd.grad(
                        sum(t.sum() for t in gradients if t is not None), targets, allow_unused=True
                    )
                result.append(
                    tuple(
                        t.detach().clone() if t is not None else None
                        for t in (*out, *gradients, *second)
                    )
                )
                if mode == "optimizer":
                    for p, g in zip(module.parameters(), gradients[3:]):
                        p.grad = g
                    opt.step()
                    opt.zero_grad(set_to_none=True)
            if enabled:
                assert optimized._cuda_graph_cache
        return result

    a, b = evaluate(reference, False), evaluate(optimized, True)
    for aa, bb in zip(a, b):
        for x, y in zip(aa, bb):
            close(x, y)
    assert reference.state_dict().keys() == optimized.state_dict().keys()
    clone = copy.deepcopy(optimized)
    assert "_cuda_graph_cache" not in clone.__dict__
    optimized.cpu()
    assert "_cuda_graph_cache" not in optimized.__dict__


def test_graph_fallbacks():
    model = GeoMLP(MLPConfig(mv_channels=[8, 8, 8], s_channels=[32] * 3))
    args = (torch.randn(4, 8, 16), torch.randn(4, 32), torch.randn(1, 16))
    with flags("views,mlp_graph"):
        a = model(*args)
        assert "_cuda_graph_cache" not in model.__dict__
    with flags(""):
        b = model(*args)
    for x, y in zip(a, b):
        close(x, y)
    model.cuda()
    with flags("views,mlp_graph"):
        torch.use_deterministic_algorithms(True)
        try:
            model(*(t.cuda() for t in args))
        finally:
            torch.use_deterministic_algorithms(False)
        assert "_cuda_graph_cache" not in model.__dict__


def test_graph_cache_bound_and_clear():
    from gatr.utils.cuda_graphs import clear_cuda_graph_cache

    model = GeoMLP(MLPConfig(mv_channels=[8, 8, 8], s_channels=[32] * 3, dropout_prob=0.0)).cuda()
    torch.use_deterministic_algorithms(False)
    with flags("views,mlp_graph"), torch.no_grad():
        for size in (3, 5, 7):
            model(
                torch.randn(size, 8, 16, device="cuda"),
                torch.randn(size, 32, device="cuda"),
                torch.randn(1, 16, device="cuda"),
            )
        assert len(model._cuda_graph_cache) == 2
        clear_cuda_graph_cache(model)
        assert "_cuda_graph_cache" not in model.__dict__


def test_graph_dropout_and_hooks_fallback():
    model = GeoMLP(MLPConfig(mv_channels=[8, 8, 8], s_channels=[32] * 3, dropout_prob=0.1)).cuda()
    args = (
        torch.randn(4, 8, 16, device="cuda"),
        torch.randn(4, 32, device="cuda"),
        torch.randn(1, 16, device="cuda"),
    )
    with flags("views,mlp_graph"):
        model(*args)
        assert "_cuda_graph_cache" not in model.__dict__
    model.eval()
    calls = []
    handle = model.layers[0].register_forward_hook(lambda *args: calls.append(1))
    with flags("views,mlp_graph"):
        model(*args)
    handle.remove()
    assert calls == [1]
    assert "_cuda_graph_cache" not in model.__dict__


def test_capture_with_live_eager_tape():
    torch.manual_seed(901)
    torch.use_deterministic_algorithms(False)
    model = GeoMLP(MLPConfig(mv_channels=[8] * 3, s_channels=[32] * 3)).cuda()
    args = (
        torch.randn(1024, 8, 16, device="cuda", requires_grad=True),
        torch.randn(1024, 32, device="cuda", requires_grad=True),
        torch.randn(1, 16, device="cuda", requires_grad=True),
    )
    with flags("attention,routing,norm,norm_fused,scalar_joint,flash_aos,views"):
        reference = model(*args)
    with flags("attention,routing,norm,norm_fused,scalar_joint,flash_aos,views,mlp_graph"):
        result = model(*args)
        seeds = tuple(torch.ones_like(t) for t in result)
        target = (*args, *model.parameters())
        a = torch.autograd.grad(reference, target, seeds, allow_unused=True)
        b = torch.autograd.grad(result, target, seeds, allow_unused=True)
    for x, y in zip(reference, result):
        close(x, y)
    for x, y in zip(a, b):
        close(x, y)


@pytest.mark.parametrize("width", [8, 16, 32])
def test_graph_nonreentrant_checkpoint(width):
    from torch.utils.checkpoint import checkpoint

    torch.manual_seed(778)
    torch.use_deterministic_algorithms(False)
    model = GeoMLP(MLPConfig(mv_channels=[width] * 3, s_channels=[4 * width] * 3)).cuda()
    args = (
        torch.randn(13, width, 16, device="cuda", requires_grad=True),
        torch.randn(13, 4 * width, device="cuda", requires_grad=True),
        torch.randn(1, 16, device="cuda", requires_grad=True),
    )
    targets = (*args, *model.parameters())
    with flags("attention,routing,norm"):
        out = model(*args)
        a = torch.autograd.grad(sum(t.square().mean() for t in out), targets, allow_unused=True)
    with flags("attention,routing,norm,norm_fused,views,mlp_graph"):
        out = checkpoint(model, *args, use_reentrant=False)
        b = torch.autograd.grad(sum(t.square().mean() for t in out), targets, allow_unused=True)
    for x, y in zip(a, b):
        close(x, y)


def test_prepared_projection_scope_uses_eager_version_checks():
    from gatr.primitives.linear import prepared_equi_linear

    model = GeoMLP(MLPConfig(mv_channels=[8] * 3, s_channels=[32] * 3)).cuda().eval()
    args = (
        torch.randn(4, 8, 16, device="cuda"),
        torch.randn(4, 32, device="cuda"),
        torch.randn(1, 16, device="cuda"),
    )
    with flags("views,mlp_graph"), torch.no_grad(), prepared_equi_linear(model):
        model(*args)
        assert "_cuda_graph_cache" not in model.__dict__
        next(model.parameters()).add_(0.01)
        observed = model(*args)
    with flags(""), torch.no_grad():
        expected = model(*args)
    for a, b in zip(expected, observed):
        close(a, b)


@pytest.mark.parametrize("width", [8, 16, 32])
def test_accepted_profile_normalized_mlp_random_adjoint(width):
    from gatr.primitives.normalization import equi_layer_norm

    torch.manual_seed(6017)
    torch.use_deterministic_algorithms(False)
    model = GeoMLP(MLPConfig(mv_channels=[width] * 3, s_channels=[4 * width] * 3)).cuda()
    args = (
        torch.randn(1024, width, 16, device="cuda", requires_grad=True),
        torch.randn(1024, 4 * width, device="cuda", requires_grad=True),
        torch.randn(1, 16, device="cuda", requires_grad=True),
    )
    targets = (*args, *model.parameters())

    def run():
        return model(equi_layer_norm(args[0]), args[1], args[2])

    with flags("attention,routing,norm"):
        a = run()
        upstream = tuple(torch.randn_like(t) for t in a)
        ga = torch.autograd.grad(a, targets, upstream, allow_unused=True)
    with flags("attention,routing,norm,norm_fused,views,mlp_graph"):
        b = run()
        gb = torch.autograd.grad(b, targets, upstream, allow_unused=True)
    for x, y in zip((*a, *ga), (*b, *gb)):
        close(x, y)


def test_backward_pre_hook_falls_back():
    model = GeoMLP(MLPConfig(mv_channels=[8] * 3, s_channels=[32] * 3)).cuda()
    args = (
        torch.randn(3, 8, 16, device="cuda", requires_grad=True),
        torch.randn(3, 32, device="cuda", requires_grad=True),
        torch.randn(1, 16, device="cuda"),
    )
    calls = []
    handle = model.layers[-1].register_full_backward_pre_hook(lambda *args: calls.append(1))
    with flags("views,mlp_graph"):
        sum(t.square().mean() for t in model(*args)).backward()
        assert "_cuda_graph_cache" not in model.__dict__
    handle.remove()
    assert calls == [1]


@pytest.mark.parametrize("higher", [False, True])
def test_graph_recurrent_local_adjoint(higher):
    torch.manual_seed(904)
    torch.use_deterministic_algorithms(False)
    model = GeoMLP(MLPConfig(mv_channels=[8] * 3, s_channels=[32] * 3)).cuda()
    args = (
        torch.randn(7, 8, 16, device="cuda", requires_grad=True),
        torch.randn(7, 32, device="cuda", requires_grad=True),
        torch.randn(1, 16, device="cuda", requires_grad=True),
    )
    targets = (*args, *model.parameters())
    results = []
    for enabled in (False, True):
        with flags("views" + (",mlp_graph" if enabled else "")):
            first = model(*args)
            last = model(*first, args[2])
            loss = last[0].square().mean()
            grad = torch.autograd.grad(loss, targets, create_graph=higher, allow_unused=True)
            second = ()
            if higher:
                second = torch.autograd.grad(
                    sum(t.sum() for t in grad if t is not None), targets, allow_unused=True
                )
            results.append((*grad, *second))
    for a, b in zip(*results):
        close(a, b)


def test_compile_uses_reference_path_with_all_flags(monkeypatch):
    from gatr.utils import einsum

    monkeypatch.setattr(einsum, "_gatr_einsum", torch.einsum)
    monkeypatch.setattr(einsum, "_gatr_einsum_with_path", einsum._einsum_with_path_ignored)
    model = GeoMLP(MLPConfig(mv_channels=[8] * 3, s_channels=[32] * 3)).cuda()
    args = (
        torch.randn(7, 8, 16, device="cuda", requires_grad=True),
        torch.randn(7, 32, device="cuda", requires_grad=True),
        torch.randn(1, 16, device="cuda", requires_grad=True),
    )
    targets = (*args, *model.parameters())
    with flags(""):
        expected = model(*args)
        ga = torch.autograd.grad(
            sum(t.square().mean() for t in expected), targets, allow_unused=True
        )
    with flags("attention,routing,norm,norm_fused,scalar_joint,flash_aos,views,mlp_graph"):
        compiled = torch.compile(model, backend="eager", fullgraph=True)
        observed = compiled(*args)
        gb = torch.autograd.grad(
            sum(t.square().mean() for t in observed), targets, allow_unused=True
        )
        assert "_cuda_graph_cache" not in model.__dict__
    for a, b in zip((*expected, *ga), (*observed, *gb)):
        close(a, b)
