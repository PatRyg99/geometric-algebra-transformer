import copy
from types import SimpleNamespace
import pytest
import torch
from torch import nn
from gatr.utils import module_replay as replay


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(13, 17)
        self.register_buffer("offset", torch.zeros(()))

    def forward(self, x):
        return self.fc(x).tanh().square() + self.offset


@pytest.mark.parametrize(
    "case",
    [
        "normal",
        "reversed_capture",
        "reversed_backward",
        "repeated",
        "partial",
        "changed_key",
        "after_close",
    ],
)
def test_pool_order(case):
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(6122)
    first, second = Block().cuda(), Block().cuda()
    x = torch.randn(31, 13, device="cuda", requires_grad=True)
    targets = (x, *first.parameters(), *second.parameters())
    with replay.replay_modules([first, second], attention="native") as controller:
        if case == "reversed_capture":
            second(x).sum().backward()
            x.grad = None
        aa = first(x)
        bb = second(x + 0.03)
        ra = type(first).forward(first, x)
        rb = type(second).forward(second, x + 0.03)
        if case == "changed_key":
            first.offset.add_(0.001)
            aa = first(x)
            bb = second(x + 0.03)
            ra = type(first).forward(first, x)
            rb = type(second).forward(second, x + 0.03)
        if case == "after_close":
            controller.close()
        losses = [aa.sum(), bb.sum()]
        refs = [ra.sum(), rb.sum()]
        if case == "partial":
            losses = losses[:1]
            refs = refs[:1]
        order = [0, 1] if case == "reversed_backward" else list(reversed(range(len(losses))))
        for i in order:
            got = torch.autograd.grad(
                losses[i], targets, allow_unused=True, retain_graph=case == "repeated"
            )
            expected = torch.autograd.grad(
                refs[i], targets, allow_unused=True, retain_graph=case == "repeated"
            )
            for a, b in zip(got, expected):
                if a is None or b is None:
                    assert a is b
                else:
                    torch.testing.assert_close(a, b)
        if case == "repeated":
            for i in reversed(range(len(losses))):
                got = torch.autograd.grad(losses[i], targets, allow_unused=True)
                expected = torch.autograd.grad(refs[i], targets, allow_unused=True)
                for a, b in zip(got, expected):
                    if a is None or b is None:
                        assert a is b
                    else:
                        torch.testing.assert_close(a, b)


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(13, 13)

    def forward(self, x):
        return x + 0.3 * self.fc(x).tanh()


@pytest.mark.parametrize(
    "case", ["chain", "two_tapes", "joint_tapes", "partial", "buffer_change", "foreign_stream"]
)
def test_shared_chain(case):
    torch.manual_seed(5612)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    modules = [Residual().cuda() for _ in range(3)]
    native = copy.deepcopy(nn.Sequential(*modules))
    model = nn.Sequential(*modules)
    x = torch.randn(31, 13, device="cuda", requires_grad=True)
    with replay.replay_modules(modules, attention="native"):
        outputs = [model(x)]
        references = [native(x)]
        if case in ("two_tapes", "joint_tapes"):
            outputs.append(model(x + 0.03))
            references.append(native(x + 0.03))
        targets = (x, *model.parameters())
        reference_targets = (x, *native.parameters())
        if case == "joint_tapes":
            outputs = [sum(outputs)]
            references = [sum(references)]
        for out, ref in zip(outputs, references):
            torch.testing.assert_close(out, ref)
            if case == "foreign_stream":
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    actual = torch.autograd.grad(out.sum(), targets, retain_graph=True)
                torch.cuda.current_stream().wait_stream(stream)
            else:
                actual = torch.autograd.grad(out.sum(), targets, retain_graph=True)
            expected = torch.autograd.grad(ref.sum(), reference_targets, retain_graph=True)
            for a, b in zip(actual, expected):
                torch.testing.assert_close(a, b)
