"""Owned tapes, live parameters and unchanged module/checkpoint interfaces."""
import copy
import io
import inspect
import importlib.util
from pathlib import Path

import pytest
import torch
from torch import nn

from gatr.utils.module_replay import replay_modules, _REGISTRY


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(8, 11)

    def forward(self, x, *, option=False):
        out = self.linear(x).tanh()
        return {"out": out, "other": out.square(), "constant": out.new_zeros(()), "none": None}


@pytest.fixture
def fixture():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    previous = torch.get_float32_matmul_precision(), torch.backends.cuda.matmul.allow_tf32
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(4562)
    module = Toy().cuda()
    x = torch.randn(13, 8, device="cuda", requires_grad=True)
    yield module, x
    torch.set_float32_matmul_precision(previous[0])
    torch.backends.cuda.matmul.allow_tf32 = previous[1]


@pytest.mark.parametrize(
    "case", ["ordinary", "repeated", "out_of_order", "partial", "higher", "after_close"]
)
def test_owned_tapes(fixture, case):
    module, x = fixture
    keys = tuple(module.state_dict())
    expected = module(x)
    targets = (x, *module.parameters())
    with replay_modules([module], attention="native"):
        actual = module(x)
        assert _REGISTRY[module].records
        if case == "out_of_order":
            other = module(x + 0.1)
        for name in ("out", "other", "constant"):
            torch.testing.assert_close(actual[name], expected[name])
        assert actual["none"] is None
        assert tuple(module.state_dict()) == keys
        higher = case == "higher"
        names = ("out",) if case == "partial" else ("out", "other")
        reference = torch.autograd.grad(
            sum(expected[n].sum() for n in names), targets, create_graph=higher
        )
        if case != "after_close":
            grads = torch.autograd.grad(
                sum(actual[n].sum() for n in names),
                targets,
                create_graph=higher,
                retain_graph=case == "repeated",
            )
    if case == "after_close":
        grads = torch.autograd.grad(sum(actual[n].sum() for n in names), targets)
    for a, b in zip(grads, reference):
        torch.testing.assert_close(a, b)
    if case == "repeated":
        again = torch.autograd.grad(sum(actual[n].sum() for n in names), targets)
        for a, b in zip(again, reference):
            torch.testing.assert_close(a, b)
    if higher:
        aa = torch.autograd.grad(sum(t.square().sum() for t in grads), targets)
        bb = torch.autograd.grad(sum(t.square().sum() for t in reference), targets)
        for a, b in zip(aa, bb):
            torch.testing.assert_close(a, b)
    assert module not in _REGISTRY


def test_adam_changing_inputs_and_serialization(fixture):
    module, x = fixture
    native = copy.deepcopy(module)
    optimizers = [torch.optim.Adam(m.parameters(), lr=0.001) for m in (native, module)]
    with replay_modules([module], attention="native"):
        for i in range(4):
            for m, optimizer in zip((native, module), optimizers):
                optimizer.zero_grad(set_to_none=True)
                out = m(x + i * 0.03)
                (out["out"].square().mean() + out["other"].mean()).backward()
                optimizer.step()
            for a, b in zip(module.parameters(), native.parameters()):
                torch.testing.assert_close(a, b)
        module.load_state_dict(native.state_dict(), strict=True)
        cloned = copy.deepcopy(module)
        torch.testing.assert_close(cloned(x)["out"], native(x)["out"])
        stream = io.BytesIO()
        torch.save(module, stream)
        stream.seek(0)
        loaded = torch.load(stream, weights_only=False)
        torch.testing.assert_close(loaded(x)["out"], native(x)["out"])


def test_cpu_eager_context_and_restore():
    module = Toy()
    x = torch.randn(3, 8)
    expected = module(x)
    with replay_modules([module]):
        torch.testing.assert_close(module(x)["out"], expected["out"])
        assert not _REGISTRY[module].records
    assert "forward" not in module.__dict__


@pytest.mark.parametrize("case", ["hook", "memory", "no_grad"])
def test_eager_fallback(fixture, case):
    module, x = fixture
    seen = []
    if case == "hook":
        module.register_forward_hook(lambda *args: seen.append(1))
    with replay_modules([module], memory_budget_mb=1 if case == "memory" else 49152):
        with torch.set_grad_enabled(case != "no_grad"):
            module(x)
        assert not _REGISTRY[module].records
    if case == "hook":
        assert seen == [1]


def test_disjoint_selection():
    parent = Toy()
    for modules in ([parent, parent], [parent, parent.linear]):
        with pytest.raises(ValueError):
            with replay_modules(modules):
                pass
    assert parent not in _REGISTRY


def test_forward_signature_is_preserved():
    module = Toy()
    expected = inspect.signature(module.forward)
    with replay_modules([module]):
        assert inspect.signature(module.forward) == expected
    assert inspect.signature(module.forward) == expected


class Stateful(nn.Module):
    def __init__(self, mutation=None):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(8))
        self.register_buffer("scale", torch.ones(8))
        self.mutation = mutation

    def forward(self, x):
        if self.mutation == "buffer":
            self.scale.add_(1)
        elif self.mutation == "input":
            x.add_(1)
        return x * self.scale * self.weight


class FunctionalDropout(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(8))

    def forward(self, x):
        return torch.nn.functional.dropout(x * self.weight, p=0.1, training=True)


def test_functional_randomness_declines_capture_and_preserves_rng(fixture):
    _, x = fixture
    module = FunctionalDropout().cuda()
    torch.cuda.manual_seed(2013)
    expected = module(x)
    expected_rng = torch.cuda.get_rng_state()
    torch.cuda.manual_seed(2013)
    with replay_modules([module], attention="native"):
        actual = module(x)
        assert not _REGISTRY[module].records
        assert torch.equal(expected_rng, torch.cuda.get_rng_state())
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("mutation", ["buffer", "input"])
def test_mutation_declines_capture_without_extra_user_side_effects(fixture, mutation):
    _, x = fixture
    module = Stateful(mutation).cuda()
    native = copy.deepcopy(module)
    actual_input, reference_input = x.detach().clone(), x.detach().clone()
    expected = native(reference_input)
    with replay_modules([module], attention="native"):
        actual = module(actual_input)
        assert not _REGISTRY[module].records
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_input, reference_input)
    torch.testing.assert_close(module.scale, native.scale)
    actual.sum().backward()
    expected.sum().backward()
    torch.testing.assert_close(module.weight.grad, native.weight.grad)


def test_original_buffer_version_check_is_preserved(fixture):
    _, x = fixture
    module = Stateful().cuda()
    with replay_modules([module], attention="native"):
        output = module(x)
        assert _REGISTRY[module].records
        module.scale.add_(1)
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            output.sum().backward()


def test_profiler_preserves_module_replay(fixture, tmp_path):
    module, x = fixture
    path = Path(__file__).resolve().parents[3] / "benchmarks/network_trace.py"
    spec = importlib.util.spec_from_file_location("gatr_trace_test", path)
    trace = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trace)
    optimizer = torch.optim.Adam(module.parameters(), lr=0.001)

    def step():
        optimizer.zero_grad(set_to_none=True)
        module(x)["out"].square().mean().backward()
        optimizer.step()

    with replay_modules([module], attention="native"):
        step()
        result = trace.trace_step(module, step, tmp_path)
    assert result["module_graphs_before"]["records"] == 1
    assert result["module_graphs_after"]["records"] == 1
    assert (
        result["module_graphs_after"]["forward_replays"]
        > result["module_graphs_before"]["forward_replays"]
    )
    assert (tmp_path / "kernels.csv").is_file()


@pytest.mark.parametrize("width", [8, 16, 32])
@pytest.mark.parametrize("case", ["ordinary", "out_of_order", "partial", "higher", "after_close"])
def test_real_gatr_blocks(width, case, monkeypatch):
    from gatr.layers.gatr_block import GATrBlock
    from gatr.layers.attention.config import SelfAttentionConfig
    from gatr.layers.mlp.config import MLPConfig
    from gatr.primitives import attention as primitive
    from gatr.utils import fused_cuda

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    monkeypatch.setattr(primitive, "_ATTENTION_BACKEND", "compact")
    monkeypatch.setattr(fused_cuda, "_REQUESTED", frozenset(("views",)))
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(12039 + width)
    module = GATrBlock(width, width * 4, SelfAttentionConfig(num_heads=4), MLPConfig()).cuda()
    mv = (torch.randn(1, 23, width, 16, device="cuda") * 0.1).requires_grad_()
    scalars = (torch.randn(1, 23, width * 4, device="cuda") * 0.1).requires_grad_()
    reference_mv = torch.randn(1, 1, 1, 16, device="cuda")
    inputs = (mv, scalars)
    targets = (*inputs, *module.parameters())
    # Math SDPA also supplies the reference second derivatives.
    from gatr.utils._attention_graph_context import MODE

    token = MODE.set("math")
    try:
        reference = module(*inputs, reference_mv=reference_mv)
    finally:
        MODE.reset(token)
    higher = case == "higher"
    with replay_modules([module], attention="native"):
        actual = module(*inputs, reference_mv=reference_mv)
        assert _REGISTRY[module].records
        if case == "out_of_order":
            other = module(mv + 0.03, scalars + 0.02, reference_mv=reference_mv)
        for a, b in zip(actual, reference):
            torch.testing.assert_close(a, b)
        seeds = tuple(torch.randn_like(a) * 1e-5 for a in actual)
        slots = [0] if case == "partial" else [0, 1]
        expected = torch.autograd.grad(
            [reference[i] for i in slots],
            targets,
            [seeds[i] for i in slots],
            create_graph=higher,
            allow_unused=True,
        )
        if case == "after_close":
            controller = _REGISTRY[module].controller
            controller.close()
        got = torch.autograd.grad(
            [actual[i] for i in slots],
            targets,
            [seeds[i] for i in slots],
            create_graph=higher,
            allow_unused=True,
        )
        for a, b in zip(got, expected):
            if a is None or b is None:
                assert a is b
            else:
                torch.testing.assert_close(a, b)
        if higher:
            aa = torch.autograd.grad(
                sum(t.square().sum() for t in got if t is not None), targets, allow_unused=True
            )
            bb = torch.autograd.grad(
                sum(t.square().sum() for t in expected if t is not None), targets, allow_unused=True
            )
            for a, b in zip(aa, bb):
                if a is None or b is None:
                    assert a is b
                else:
                    torch.testing.assert_close(a, b)
