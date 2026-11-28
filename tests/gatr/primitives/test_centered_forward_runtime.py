"""Tolerance tests for centered forward admission and optimizer state."""
from copy import deepcopy
from contextlib import nullcontext
import pytest
import torch
from xformers.ops import memory_efficient_attention
from xformers.ops.fmha.attn_bias import BlockDiagonalMask
from torch.utils.checkpoint import checkpoint
from gatr.primitives import _guarded_attention_forward as trial
from gatr.primitives import _compensated_attention as comp


@pytest.fixture(autouse=True)
def mode(monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5):
        pytest.skip("Validated SM75 stack required")
    monkeypatch.setattr(torch._dynamo.config, "cache_size_limit", 64)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    monkeypatch.setattr(comp, "_MIN_TOKENS", 1)
    monkeypatch.setattr(comp, "_RANGE_POLICY", "signal_budget")
    monkeypatch.setattr(comp, "_FORWARD", True)
    monkeypatch.setattr(comp, "_FORWARD_POLICY", "cached")
    monkeypatch.setattr(comp, "_WORD_ONLY", True)
    yield


def inputs(w, nq, nk, kind, shared=False, seed=1):
    torch.manual_seed(seed)
    h = 1 if shared else 4
    q = torch.randn(1, 4, nq, 8 * w, device="cuda") * 0.2 + 1
    k = torch.randn(1, h, nk, 8 * w, device="cuda") * 0.25
    k -= k.mean(-2, keepdim=True)
    if kind == "cancelled":
        bias = torch.ones(1, h, 1, 8 * w, device="cuda") * 1.6
        bias[..., 1::2].neg_()
        noise = q - 1
        reference = bias.expand(-1, 4, -1, -1)
        noise -= (
            (noise * reference).sum(-1, keepdim=True) / reference.square().sum(-1, keepdim=True)
        ) * reference
        q = noise + 1.6
        k = k + bias
    elif kind == "near_offset":
        peak = q.sum(-1).abs().amax()
        k = k + 0.8 / ((10 * w) ** -0.5 * peak)
    v = torch.zeros(1, h, nk, 10 * w, device="cuda")
    field = torch.randn(1, h, nk, device="cuda")
    field -= field.mean(-1, keepdim=True)
    field = field * 0.8 / field.square().mean(-1, keepdim=True).sqrt()
    v[..., 0] = field.clamp(-2.3, 2.3)
    if kind == "correlated":
        v[..., 0] = torch.tanh(k[..., 0] * 4) * 0.95
    q = q.requires_grad_()
    kb = k.requires_grad_()
    vb = v.requires_grad_()
    return q, kb, vb, kb.expand(-1, 4, -1, -1), vb.expand(-1, 4, -1, -1)


def native(q, k, v, mask, scale):
    padding = v.shape[-1] - q.shape[-1]
    return memory_efficient_attention(
        torch.nn.functional.pad(q, (0, padding)).transpose(1, 2).contiguous(),
        torch.nn.functional.pad(k, (0, padding)).transpose(1, 2).contiguous(),
        v.transpose(1, 2).contiguous(),
        attn_bias=mask,
        scale=scale,
    ).transpose(1, 2)


@pytest.mark.parametrize("w", [8, 16])
@pytest.mark.parametrize("cache", [False, True])
@pytest.mark.parametrize("kind", ["random", "cancelled", "near_offset", "correlated"])
@pytest.mark.parametrize("nk", [17, 129, 5016])
def test_heldout(w, cache, kind, nk, monkeypatch):
    monkeypatch.setattr(comp, "_CACHE_ENABLED", cache)
    q, kb, vb, k, v = inputs(w, 33, nk, kind, True, seed=915 + nk + w)
    mask = BlockDiagonalMask.from_seqlens([33], [nk], device="cuda")
    scale = (10 * w) ** -0.5
    expected = native(q, k, v, mask, scale)
    comp.runtime_statistics(reset=True)
    actual = trial.GuardedForward.apply(q, k, v, mask, scale, ([0, 33], [0, nk]))
    torch.testing.assert_close(actual, expected)
    g = torch.randn_like(actual) * 1e-8
    a = torch.autograd.grad(expected, (q, kb, vb), g)
    b = torch.autograd.grad(actual, (q, kb, vb), g)
    for x, y in zip(a, b):
        torch.testing.assert_close(y, x)
    assert comp.runtime_statistics().get("centered_forward", 0) > 0, comp.runtime_statistics()


@pytest.mark.parametrize("cache", [False, True])
@pytest.mark.parametrize("offload", [False, True])
@pytest.mark.parametrize("checkpointed", [False, True])
def test_saved_hooks_checkpoint_and_partial_gradients(cache, offload, checkpointed, monkeypatch):
    monkeypatch.setattr(comp, "_CACHE_ENABLED", cache)
    q, kb, vb, k, v = inputs(16, 33, 17, "random", True, seed=9350)
    mask = BlockDiagonalMask.from_seqlens([16, 17], [8, 9], device="cuda")
    scale = 160**-0.5
    expected = native(q, k, v, mask, scale)
    hooks = (
        torch.autograd.graph.saved_tensors_hooks(
            lambda t: (t.device, t.cpu()), lambda x: x[1].to(x[0])
        )
        if offload
        else nullcontext()
    )

    def operation(q, k, v):
        return comp.compensated_attention(q, k, v, mask, scale)

    with hooks:
        actual = (
            checkpoint(operation, q, k, v, use_reentrant=False)
            if checkpointed
            else operation(q, k, v)
        )
        torch.testing.assert_close(actual, expected)
        g = torch.randn_like(actual) * 1e-8
        got = torch.autograd.grad(actual, (q, kb, vb), g, retain_graph=True)
        repeat = torch.autograd.grad(actual, (q, kb, vb), g)
    old = torch.autograd.grad(expected, (q, kb, vb), g)
    for x, y, z in zip(old, got, repeat):
        torch.testing.assert_close(y, x)
        assert torch.equal(y, z)


@pytest.mark.parametrize("w", [8, 16])
@pytest.mark.parametrize("cache", [False, True])
@pytest.mark.parametrize("seed", [1, 7, 31])
def test_original_common_offset_limit(w, cache, seed, monkeypatch):
    monkeypatch.setattr(comp, "_CACHE_ENABLED", cache)
    q, kb, vb, k, v = inputs(w, 33, 65, "near_offset", True, seed=seed)
    k = k + 2 / ((10 * w) ** -0.5 * q.sum(-1).abs().amax())
    mask = BlockDiagonalMask.from_seqlens([33], [65], device="cuda")
    scale = (10 * w) ** -0.5
    comp.runtime_statistics(reset=True)
    y = trial.GuardedForward.apply(q, k, v, mask, scale, ([0, 33], [0, 65]))
    torch.testing.assert_close(y, native(q, k, v, mask, scale))
    assert comp.runtime_statistics().get("centered_forward", 0) == 0


class Projected(torch.nn.Module):
    def __init__(self, w):
        super().__init__()
        self.w = w
        self.q = torch.nn.Linear(16, 4 * 8 * w)
        self.k = torch.nn.Linear(16, 8 * w)
        self.v = torch.nn.Linear(16, 10 * w)
        self.out = torch.nn.Linear(4 * 10 * w, 4)
        with torch.no_grad():
            self.q.bias.fill_(1)
            self.k.weight.mul_(0.3)
            self.k.bias.zero_()
            self.v.weight.zero_()
            self.v.bias.zero_()
            self.v.weight[0].normal_(0, 1)

    def forward(self, x, mask, fast):
        b, n, _ = x.shape
        q = self.q(x).view(b, n, 4, -1).transpose(1, 2)
        k = self.k(x).unsqueeze(1).expand(-1, 4, -1, -1)
        v = self.v(x).unsqueeze(1).expand(-1, 4, -1, -1)
        scale = (10 * self.w) ** -0.5
        y = comp.compensated_attention(q, k, v, mask, scale) if fast else None
        if y is None:
            y = native(q, k, v, mask, scale)
        return self.out(y.transpose(1, 2).reshape(b, n, -1))


@pytest.mark.parametrize("w", [8, 16])
@pytest.mark.parametrize("cache", [False, True])
@pytest.mark.parametrize("accumulation", [1, 4])
def test_101_optimizer_updates(w, cache, accumulation, monkeypatch):
    monkeypatch.setattr(comp, "_CACHE_ENABLED", cache)
    torch.manual_seed(671 + w)
    a = Projected(w).cuda()
    b = deepcopy(a)
    opts = [torch.optim.Adam(m.parameters(), lr=1e-4) for m in (a, b)]
    mask = BlockDiagonalMask.from_seqlens([17, 33], device="cuda")
    comp.runtime_statistics(reset=True)
    for step in range(101):
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        for micro in range(accumulation):
            x = torch.randn(1, 50, 16, device="cuda") * 0.2
            ys = [m(x, mask, bool(i)) for i, m in enumerate((a, b))]
            torch.testing.assert_close(ys[1], ys[0])
            for y in ys:
                (y.sin().sum() * 1e-7 / accumulation).backward()
        for p1, p2 in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(p2.grad, p1.grad)
        for opt in opts:
            opt.step()
        for p1, p2 in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(p2, p1)
            for key in opts[0].state[p1]:
                torch.testing.assert_close(opts[1].state[p2][key], opts[0].state[p1][key])
    assert comp.runtime_statistics().get("centered_forward", 0) > 0, comp.runtime_statistics()
