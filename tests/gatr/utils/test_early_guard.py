"""Early decisions never expose unfinished outputs or stale guard decisions."""
import copy
import ctypes

import pytest
import torch

from gatr.utils import _early_guard as early
from gatr.utils import _attention_graph_context as execution
from gatr.utils import module_replay as replay


def test_explicit_disable_does_not_allocate(monkeypatch):
    def forbidden(*args):
        raise AssertionError("Disabled guards must not map host memory")

    monkeypatch.setattr(early, "_mapped_slot", forbidden)
    flags = early.GuardFlags("forward")
    flags.append(torch.tensor([True]))
    flags.prepare(torch.device("cpu"), False)
    flags.finalize()
    assert not flags.usable
    assert flags.reason == "disabled"
    assert flags.valid(torch.tensor(True))
    assert not flags.valid(torch.tensor(False))


@pytest.mark.parametrize("separate", [False, True])
def test_unqualified_guard_counts_and_separate_guards_use_late_result(separate):
    flags = early.GuardFlags("backward")
    flags.append(torch.tensor([True]))
    flags.expected, flags.published = (1 if separate else 2), True
    flags.finalize(separate_guard=separate)
    assert not flags.usable
    assert not flags.valid(torch.tensor(False))


def test_unqualified_host_architecture_does_not_use_driver(monkeypatch):
    monkeypatch.setattr(early.platform, "machine", lambda: "aarch64")
    assert early._mapped_slot(torch.device("cuda")) is None


def test_timeout_uses_complete_gpu_guard(monkeypatch):
    flags = early.GuardFlags("backward")
    flags.usable, flags.status = True, ctypes.c_int32(-1)
    ticks = iter((0.0, 6.0))
    monkeypatch.setattr(early.time, "perf_counter", lambda: next(ticks))
    assert not flags.valid(torch.tensor(False))
    assert not flags.usable
    assert flags.reason == "publication timeout"


class Checked(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        ctx.flags = execution.BACKWARD_FLAGS.get()
        execution.checked(x[0, 0] > 0)
        torch.cuda._sleep(300_000)
        return x.square()

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        if ctx.flags is not None:
            ctx.flags.append((g.abs().amax() < 0.5).reshape(-1))
        torch.cuda._sleep(300_000)
        return 2 * x * g


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(()))

    def forward(self, x):
        return Checked.apply(x * self.weight)


@pytest.mark.parametrize("enabled", [False, True])
def test_alternating_replays_preserve_every_guard_and_stream_dependency(enabled):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    model = Model().cuda()
    native = copy.deepcopy(model)
    before = dict(early.COUNTS)
    with replay.replay_modules([model], attention="native", early_guards=enabled, verbose=False):
        for index in range(101):
            # A false forward guard and a false backward guard are independent.
            x = torch.full((31, 13), -0.3 if index % 4 == 1 else 0.3, device="cuda")
            x.requires_grad_()
            expected = native(x)
            actual = model(x)
            record = next(iter(replay._REGISTRY[model].records.values()))
            assert getattr(record.forward_flags, "usable", False) == enabled
            assert getattr(record.backward_flags, "usable", False) == enabled
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            upstream = torch.full_like(actual, 0.6 if index % 4 == 2 else 0.1)
            got = torch.autograd.grad(actual, (x, model.weight), upstream)
            ref = torch.autograd.grad(expected, (x, native.weight), upstream)
            for a, b in zip(got, ref):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
    for kind in ("forward", "backward"):
        reads = early.COUNTS[kind + "_reads"] - before.get(kind + "_reads", 0)
        rejected = early.COUNTS[kind + "_false_reads"] - before.get(kind + "_false_reads", 0)
        assert reads > 0 if enabled else reads == 0
        assert rejected > 0 if enabled else rejected == 0


def test_mapping_failure_retains_original_replay(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    monkeypatch.setattr(early, "_mapped_slot", lambda device: None)
    model = Model().cuda()
    native = copy.deepcopy(model)
    x = torch.ones(31, 13, device="cuda", requires_grad=True)
    with replay.replay_modules([model], attention="native", early_guards=True, verbose=False):
        actual = model(x)
        record = next(iter(replay._REGISTRY[model].records.values()))
        assert not record.forward_flags.usable
        assert not record.backward_flags.usable
        expected = native(x)
        got = torch.autograd.grad(actual.sum(), (x, model.weight))
        ref = torch.autograd.grad(expected.sum(), (x, native.weight))
        for a, b in zip(got, ref):
            torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_default_uses_original_flag_lists_without_mapping(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    def forbidden(*args):
        pytest.fail("Default replay must not allocate mapped guard state")

    monkeypatch.setattr(early, "_mapped_slot", forbidden)
    model = Model().cuda()
    x = torch.ones(31, 13, device="cuda", requires_grad=True)
    with replay.replay_modules([model], attention="native", verbose=False):
        model(x).sum().backward()
        record = next(iter(replay._REGISTRY[model].records.values()))
        assert type(record.forward_flags) is list
        assert type(record.backward_flags) is list
        assert not record.early_guards


@pytest.mark.parametrize("probability", [0.0, 0.1])
def test_early_guards_preserve_seeded_masks_and_adam_updates(probability):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(77448)

    class Stochastic(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(13, 13)
            self.dropout = torch.nn.Dropout(probability)

        def forward(self, x):
            return self.dropout(Checked.apply(0.3 + 0.01 * self.linear(x)))

    model = Stochastic().cuda()
    native = copy.deepcopy(model)
    optimizers = [torch.optim.Adam(m.parameters(), lr=1e-3) for m in (native, model)]
    x = torch.full((31, 13), 0.2, device="cuda")
    with replay.replay_modules(
        [model], attention="native", stochastic_replay=True, early_guards=True, verbose=False
    ):
        for update in range(20):
            outputs, states = [], []
            for module, optimizer in zip((native, model), optimizers):
                optimizer.zero_grad(set_to_none=True)
                torch.manual_seed(99531 + update)
                result = module(x)
                result.square().mean().backward()
                optimizer.step()
                outputs.append(result.detach())
                states.append(torch.cuda.get_rng_state())
            torch.testing.assert_close(outputs[1], outputs[0])
            assert torch.equal(outputs[1] == 0, outputs[0] == 0)
            assert torch.equal(states[1], states[0])
            for reference, actual in zip(native.parameters(), model.parameters()):
                torch.testing.assert_close(actual.grad, reference.grad)
                torch.testing.assert_close(actual, reference)
                for name, value in optimizers[0].state[reference].items():
                    torch.testing.assert_close(optimizers[1].state[actual][name], value)
        record = next(iter(replay._REGISTRY[model].records.values()))
        assert record.forward_flags.usable
        assert record.backward_flags.usable
