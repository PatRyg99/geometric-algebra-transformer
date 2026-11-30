"""Checkpoint reloads reuse captures only for byte-identical static buffers."""
import copy

import pytest
import torch

from gatr.utils import module_replay as replay


class Buffered(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(8, 11)
        self.register_buffer("offset", torch.zeros(2, 2))

    def forward(self, x):
        return (self.linear(x) + self.offset.reshape(-1)[0]).tanh()


@pytest.mark.parametrize(
    "case",
    [
        "same_checkpoint",
        "different_weights",
        "same_value_write",
        "changed_value",
        "changed_stride",
        "changed_shape",
        "different_object",
        "negative_zero",
        "higher",
        "partial",
        "after_close",
        "old_tape",
    ],
)
def test_buffer_reload(case):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(44551)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    model = Buffered().cuda()
    x = torch.randn(31, 8, device="cuda", requires_grad=True)
    with replay.replay_modules([model], attention="native", verbose=False) as controller:
        first = model(x)
        state = replay._REGISTRY[model]
        original_record = next(iter(state.records.values()))
        old_count = replay._COUNTS["unchanged_buffer_capture_reuses"]
        if case != "old_tape":
            first.sum().backward()
        if case == "different_weights":
            checkpoint = {k: v.detach().clone() for k, v in model.state_dict().items()}
            checkpoint["linear.weight"].add_(0.1)
            model.load_state_dict(checkpoint)
        elif case == "changed_value":
            model.offset.add_(0.2)
        elif case == "changed_stride":
            model.offset.t_()
        elif case == "changed_shape":
            model.offset.resize_(4)
        elif case == "different_object":
            model.offset = model.offset.detach()
            model.offset.add_(0)
        elif case == "negative_zero":
            model.offset.fill_(-0.0)
        elif case == "same_value_write":
            model.offset.add_(0)
        else:
            model.load_state_dict({k: v.detach().clone() for k, v in model.state_dict().items()})
        native = copy.deepcopy(model)
        # Deepcopy preserves the instance dispatcher; restore its class method.
        native.__dict__.pop("forward", None)
        actual = model(x)
        new_record = next(iter(state.records.values()))
        reusable = case not in (
            "changed_value",
            "changed_stride",
            "changed_shape",
            "different_object",
            "negative_zero",
        )
        assert (new_record is original_record) == reusable
        assert replay._COUNTS["unchanged_buffer_capture_reuses"] - old_count == int(reusable)
        expected = native(x)
        torch.testing.assert_close(actual, expected)
        if case == "after_close":
            controller.close()
        higher = case == "higher"
        slots = (x,) if case == "partial" else (x, *model.parameters())
        refs = (x,) if case == "partial" else (x, *native.parameters())
        grad = torch.autograd.grad(actual.sum(), slots, create_graph=higher)
        reference = torch.autograd.grad(expected.sum(), refs, create_graph=higher)
        for a, b in zip(grad, reference):
            torch.testing.assert_close(a, b)
        if higher:
            for a, b in zip(
                torch.autograd.grad(sum(t.square().sum() for t in grad), slots),
                torch.autograd.grad(sum(t.square().sum() for t in reference), refs),
            ):
                torch.testing.assert_close(a, b)
        if case == "old_tape":
            with pytest.raises(RuntimeError, match="modified by an inplace operation"):
                first.sum().backward()


def test_ordinary_replays_do_not_compare_buffers(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    model = Buffered().cuda()
    x = torch.randn(31, 8, device="cuda", requires_grad=True)
    with replay.replay_modules([model], attention="native", verbose=False):
        model(x).sum().backward()

        def unexpected(*args):
            pytest.fail("The cache-hit training path must not read buffer values")

        monkeypatch.setattr(replay._Record, "unchanged_buffers", unexpected)
        model(x).sum().backward()


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.float32, torch.float64, torch.int32, torch.int64, torch.bool]
)
def test_scalar_buffers_are_compared_as_exact_bytes(dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    model = Buffered().cuda()
    model.offset = torch.ones((), dtype=dtype, device="cuda")
    x = torch.randn(31, 8, device="cuda", requires_grad=True)
    with replay.replay_modules([model], attention="native", verbose=False):
        model(x).sum().backward()
        state = replay._REGISTRY[model]
        record = next(iter(state.records.values()))
        model.load_state_dict({k: v.detach().clone() for k, v in model.state_dict().items()})
        actual = model(x)
        assert next(iter(state.records.values())) is record
        expected = type(model).forward(model, x)
        torch.testing.assert_close(actual, expected)
        got = torch.autograd.grad(actual.sum(), (x, *model.parameters()))
        ref = torch.autograd.grad(expected.sum(), (x, *model.parameters()))
        for a, b in zip(got, ref):
            torch.testing.assert_close(a, b)


class BufferedDropout(Buffered):
    def __init__(self, probability):
        super().__init__()
        self.dropout = torch.nn.Dropout(probability)

    def forward(self, x):
        return self.dropout(super().forward(x))


@pytest.mark.parametrize("probability", [0.0, 0.1])
def test_reload_during_training_preserves_masks_rng_and_adam(probability):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(88910)
    model = BufferedDropout(probability).cuda()
    native = copy.deepcopy(model)
    optimizers = [torch.optim.Adam(m.parameters(), lr=1e-3) for m in (native, model)]
    with replay.replay_modules(
        [model], attention="native", stochastic_replay=probability > 0, verbose=False
    ):
        record = None
        for step in range(20):
            if step == 10:
                for module in (native, model):
                    module.load_state_dict(
                        {k: v.detach().clone() for k, v in module.state_dict().items()}
                    )
            data = torch.randn(31, 8, device="cuda") * 0.3
            outputs, gradients = [], []
            for module, optimizer in zip((native, model), optimizers):
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.manual_seed(66119 + step)
                out = module(data)
                out.square().mean().backward()
                outputs.append(out.detach())
                gradients.append(torch.cuda.get_rng_state())
                optimizer.step()
            assert torch.equal(outputs[0] == 0, outputs[1] == 0)
            assert torch.equal(*gradients)
            torch.testing.assert_close(outputs[1], outputs[0])
            for p, q in zip(native.parameters(), model.parameters()):
                torch.testing.assert_close(q, p)
                torch.testing.assert_close(q.grad, p.grad)
                for name, value in optimizers[0].state[p].items():
                    torch.testing.assert_close(optimizers[1].state[q][name], value)
            current = next(iter(replay._REGISTRY[model].records.values()))
            if record is None:
                record = current
            assert current is record
