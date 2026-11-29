"""Actual guarded graph execution, unsafe gradients, optimizer and recurrent tapes."""
from contextlib import contextmanager
from copy import deepcopy
import pytest
import torch
from gatr.utils import _graph_algebra as trial
from gatr.primitives import _native_pga_order as exact
from gatr.primitives import _native_pga_forward as sliced
from gatr.layers.mlp.config import MLPConfig
from gatr.layers.mlp.mlp import GeoMLP
from gatr.utils import fused_cuda


@pytest.fixture(autouse=True)
def supported():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5):
        pytest.skip("Validated SM75 stack required")


@contextmanager
def mode(graph):
    old = fused_cuda._REQUESTED
    fused_cuda._REQUESTED = frozenset(
        (
            "views",
            "norm",
            "norm_fused",
            *(
                (
                    "gp_backward",
                    "join_backward",
                    "mlp_graph",
                    "mlp_graph_sparse",
                    "pga_native_order",
                    "pga_sliced_forward",
                )
                if graph
                else ()
            ),
        )
    )
    try:
        yield
    finally:
        fused_cuda._REQUESTED = old


@pytest.mark.parametrize("width", [8, 16, 32])
@pytest.mark.parametrize(
    "scenario",
    [
        "safe",
        "unsafe",
        "retained",
        "recurrent",
        "interleaved",
        "frozen",
        "reference_grad",
        "checkpoint",
    ],
)
def test_full_training(width, scenario):
    torch.manual_seed(623 + width)
    torch.set_float32_matmul_precision("highest")
    a = torch.nn.ModuleList(
        [
            GeoMLP(
                MLPConfig(mv_channels=[width] * 3, s_channels=[width * 4] * 3, dropout_prob=0.0)
            ).cuda()
            for _ in range(2)
        ]
    )
    if scenario == "frozen":
        next(a[0].parameters()).requires_grad_(False)
    b = deepcopy(a)
    opts = [torch.optim.Adam(m.parameters(), lr=1e-4) for m in (a, b)]
    before_exact = exact.COUNTS["captured_backward_calls"]
    before_sliced = sliced.COUNTS["forward_calls"]
    fallback = trial._COUNTS["native_eager_backward_fallback"]
    guarded = trial._COUNTS["guarded_graph_backward"]
    for step in range(3):
        data = [
            torch.randn(80000 // width, width, 16, device="cuda") * 0.15,
            torch.randn(80000 // width, width * 4, device="cuda") * 0.15,
            torch.randn(1, 16, device="cuda"),
        ]
        snapshots = []
        for model, opt, graph in zip((a, b), opts, (False, True)):
            opt.zero_grad(set_to_none=True)
            x, s, r = [
                v.detach().clone().requires_grad_(scenario == "reference_grad" or i < 2)
                for i, v in enumerate(data)
            ]
            with mode(graph):
                if scenario == "checkpoint":
                    from torch.utils.checkpoint import checkpoint

                    out = checkpoint(model[0], x, s, r, use_reentrant=False)
                else:
                    out = model[0](x, s, r)
                outputs = list(out)
                if scenario == "recurrent":
                    out = model[0](*out, r)
                    outputs += list(out)
                elif scenario == "interleaved":
                    out = model[1](x * 0.7, s * 0.9, r)
                    outputs += list(out)
                loss = sum(v.sin().sum() for v in outputs) * (1.0 if scenario == "unsafe" else 1e-7)
                if scenario == "retained":
                    loss.backward(retain_graph=True)
                loss.backward()
            snapshots.append(
                (
                    [t.detach().clone() for t in outputs],
                    [None if t.grad is None else t.grad.clone() for t in (x, s, r)],
                )
            )
            opt.step()
        for aa, bb in zip(*snapshots):
            for av, bv in zip(aa, bb):
                if av is None:
                    assert bv is None
                else:
                    torch.testing.assert_close(bv, av)
        for pa, pb in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(pb, pa)
            if pa.grad is None:
                assert pb.grad is None
            else:
                torch.testing.assert_close(pb.grad, pa.grad)
            for key, av in opts[0].state[pa].items():
                torch.testing.assert_close(opts[1].state[pb][key], av)
    b.load_state_dict(a.state_dict(), strict=True)
    assert exact.COUNTS["captured_backward_calls"] > before_exact
    assert sliced.COUNTS["forward_calls"] > before_sliced


def test_higher_derivative_after_graph():
    torch.manual_seed(629)
    width = 8
    a = GeoMLP(
        MLPConfig(mv_channels=[width] * 3, s_channels=[width * 4] * 3, dropout_prob=0.0)
    ).cuda()
    b = deepcopy(a)
    data = [
        torch.randn(17, width, 16, device="cuda") * 0.1,
        torch.randn(17, width * 4, device="cuda") * 0.1,
        torch.randn(1, 16, device="cuda"),
    ]
    vals = []
    for model, graph in ((a, False), (b, True)):
        args = [t.detach().clone().requires_grad_() for t in data]
        with mode(graph):
            out = model(*args)
            loss = sum(t.square().sum() for t in out) * 1e-7
            targets = (*args, *model.parameters())
            g = torch.autograd.grad(loss, targets, create_graph=True, allow_unused=True)
            gg = torch.autograd.grad(
                sum(t.square().sum() for t in g if t is not None), targets, allow_unused=True
            )
        vals.append((g, gg))
    for aa, bb in zip(*vals):
        for x, y in zip(aa, bb):
            if x is None:
                assert y is None
            else:
                torch.testing.assert_close(y, x)


@pytest.fixture(autouse=True)
def validated_stack():
    if not torch.cuda.is_available() or not sliced.stack_supported(torch.device("cuda")):
        pytest.skip("Validated sliced Native forward stack required")
