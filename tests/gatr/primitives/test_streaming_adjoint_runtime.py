"""Native pointwise and training checks for the guarded streaming adjoint."""
import gc, math
import pytest, torch
from xformers.ops import memory_efficient_attention
from xformers.ops.fmha.attn_bias import BlockDiagonalMask
from gatr.primitives import _compensated_attention as comp
from gatr.primitives import _guarded_attention_forward as guard
from gatr.primitives._attention_layout import native_inputs


def native(q, k, v, mask, scale):
    padding = v.shape[-1] - q.shape[-1]
    q = torch.nn.functional.pad(q, (0, padding))
    k = torch.nn.functional.pad(k, (0, padding))
    return memory_efficient_attention(
        *native_inputs(q, k, v), attn_bias=mask, scale=scale
    ).transpose(1, 2)


from gatr.primitives import _streaming_attention_adjoint as trial


@pytest.fixture(autouse=True)
def precision(monkeypatch):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    monkeypatch.setattr(torch._dynamo.config, "cache_size_limit", 64)
    for name, value in dict(
        _MIN_TOKENS=1,
        _RANGE_POLICY="signal_budget",
        _FORWARD=True,
        _FORWARD_POLICY="cached",
        _WORD_ONLY=True,
        _CACHE_ENABLED=False,
        _CENTERED_FORWARD=True,
        _REDUCED_VJP=True,
        _CENTERED_SCORE_VJP=True,
        _CACHE_RESERVE_MB=8192,
    ).items():
        monkeypatch.setattr(comp, name, value)
    yield
    gc.collect()
    torch.cuda.empty_cache()


def tensors(nq, nk, shared, gradient):
    torch.manual_seed(917001 + nq + nk)
    q = (torch.randn(1, 4, nq, 128, device="cuda") * 0.2 + 1).requires_grad_()
    k = (torch.randn(1, 1 if shared else 4, nk, 128, device="cuda") * 0.2).requires_grad_()
    v = torch.randn(1, 1 if shared else 4, nk, 160, device="cuda") * 0.04
    # A genuinely centered-family input: feature variance exceeds the ordinary
    # route's .0625 cap while remaining within the unchanged centered bounds.
    field = torch.randn(1, 1 if shared else 4, nk, device="cuda")
    field -= field.mean(-1, keepdim=True)
    field *= 0.8 / field.square().mean(-1, keepdim=True).sqrt()
    v[..., 0] = field.clamp(-2.3, 2.3)
    v.requires_grad_()
    kk = k.expand(-1, 4, -1, -1)
    vv = v.expand(-1, 4, -1, -1)
    g = torch.randn(1, 4, nq, 160, device="cuda") * gradient
    mask = BlockDiagonalMask.from_seqlens([nq], [nk], device="cuda")
    return q, k, v, kk, vv, g, mask


@pytest.mark.parametrize(
    "nq,nk,shared",
    [
        (4096, 4096, False),
        (5000, 5000, True),
        (5001, 5000, False),
        (10000, 10000, True),
        (10001, 10000, False),
    ],
)
def test_native_outputs_input_vjps_and_immutable_repeated_backward(nq, nk, shared):
    q, k, v, kk, vv, g, mask = tensors(nq, nk, shared, 1e-8)
    scale = 160**-0.5
    expected = native(q, kk, vv, mask, scale)
    reference = torch.autograd.grad(expected, (q, k, v), g, retain_graph=True)
    before = trial.COUNTS["backward_regions"]
    actual = guard.GuardedForward.apply(q, kk, vv, mask, scale, ([0, nq], [0, nk]))
    torch.testing.assert_close(actual, expected)
    saved = [t.clone() for t in actual.grad_fn.saved_tensors[5:]]
    for repeat in range(2):
        got = torch.autograd.grad(actual, (q, k, v), g, retain_graph=repeat == 0)
        for a, b in zip(got, reference):
            torch.testing.assert_close(a, b)
        if repeat == 0:
            for a, b in zip(saved, actual.grad_fn.saved_tensors[5:]):
                assert torch.equal(a, b)
    if min(nq, nk) >= 8192:
        assert trial.COUNTS["backward_regions"] > before, (
            actual.grad_fn.strategy,
            comp.runtime_statistics(),
        )
    else:
        assert trial.COUNTS["backward_regions"] == before


@pytest.mark.parametrize("derivative_mode", ["large_gradient", "partial", "higher", "save_cpu"])
def test_fallbacks_and_saved_tensor_hooks(derivative_mode):
    n = 8192
    q, k, v, kk, vv, g, mask = tensors(
        n, n, True, 1e-2 if derivative_mode == "large_gradient" else 1e-8
    )
    scale = 160**-0.5
    if derivative_mode == "partial":
        k.requires_grad_(False)
        v.requires_grad_(False)
        kk = k.expand(-1, 4, -1, -1)
        vv = v.expand(-1, 4, -1, -1)
    targets = tuple(t for t in (q, k, v) if t.requires_grad)
    expected = native(q, kk, vv, mask, scale)
    before = trial.COUNTS["backward_regions"]
    if derivative_mode == "save_cpu":
        with torch.autograd.graph.save_on_cpu():
            actual = guard.GuardedForward.apply(q, kk, vv, mask, scale, ([0, n], [0, n]))
    else:
        actual = guard.GuardedForward.apply(q, kk, vv, mask, scale, ([0, n], [0, n]))
    torch.testing.assert_close(actual, expected)
    if derivative_mode == "higher":
        # Native xFormers has no higher derivative; compare the FP32 math path.
        from gatr.primitives._attention_common import _reference

        expected = _reference(q, kk, vv, ([0, n], [0, n]), scale)
    reference = torch.autograd.grad(expected, targets, g, create_graph=derivative_mode == "higher")
    got = torch.autograd.grad(actual, targets, g, create_graph=derivative_mode == "higher")
    for a, b in zip(got, reference):
        torch.testing.assert_close(a, b)
    if derivative_mode in ("large_gradient", "partial", "higher"):
        assert trial.COUNTS["backward_regions"] == before


def test_enabled_selector_and_saved_tape_ownership(monkeypatch):
    q, k, v, kk, vv, g, mask = tensors(8192, 8192, True, 1e-8)
    scale = 160**-0.5
    starts = ([0, 8192], [0, 8192])
    expected = native(q, kk, vv, mask, scale)
    reference = torch.autograd.grad(expected, (q, k, v), g)
    actual = guard.GuardedForward.apply(q, kk, vv, mask, scale, starts)
    assert actual.grad_fn.strategy == "centered_streaming_lse"
    assert len(actual.grad_fn.saved_tensors[5:]) == 5
    monkeypatch.setattr(trial, "_ENABLED", False)
    torch.testing.assert_close(actual, expected)
    got = torch.autograd.grad(actual, (q, k, v), g)
    for a, b in zip(got, reference):
        torch.testing.assert_close(a, b)
    before = trial.COUNTS["forward_calls"]
    inactive = guard.GuardedForward.apply(q, kk, vv, mask, scale, starts)
    assert inactive.grad_fn.strategy == "centered_streaming"
    assert trial.COUNTS["forward_calls"] == before
    torch.testing.assert_close(inactive, expected)


@pytest.mark.parametrize("query_layout", ["shared", "materialized", "distinct"])
def test_changing_projected_inputs_accumulated_adam_trajectory(query_layout):
    """Check coupled weight/bias updates, beyond small standalone input VJPs."""
    import copy
    import torch.nn.functional as F

    n = 8192
    torch.manual_seed(188191)
    seeds = [
        torch.randn(128, 16, device="cuda") * 0.05,
        torch.ones(128, device="cuda"),
        torch.randn(128, 16, device="cuda") * 0.05,
        torch.zeros(128, device="cuda"),
        torch.randn(160, 16, device="cuda") * 0.015,
        torch.zeros(160, device="cuda"),
    ]
    seeds[4][0] *= 13.0
    models = [
        torch.nn.ParameterList([torch.nn.Parameter(t.clone()) for t in seeds]) for _ in range(2)
    ]
    models[1].load_state_dict(copy.deepcopy(models[0].state_dict()), strict=True)
    opts = [torch.optim.Adam(model.parameters(), lr=1e-4) for model in models]
    mask = BlockDiagonalMask.from_seqlens([n], [n], device="cuda")
    scale = 160**-0.5
    starts = ([0, n], [0, n])
    before = trial.COUNTS["backward_regions"]
    for step in range(9):
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        for micro in range(2):
            x = torch.randn(n, 16, device="cuda")
            outputs = []
            for side, model in enumerate(models):
                wq, bq, wk, bk, wv, bv = model
                q = F.linear(x, wq, bq).view(1, 1, n, 128).expand(1, 4, -1, -1)
                if query_layout == "materialized":
                    q = q.contiguous()
                elif query_layout == "distinct":
                    offset = (
                        torch.sin(torch.arange(4 * 128, device=x.device, dtype=x.dtype)).view(
                            1, 4, 1, 128
                        )
                        * 0.2
                    )
                    q = q + offset
                k = F.linear(x, wk, bk).view(1, 1, n, 128).expand(1, 4, -1, -1)
                v = F.linear(x, wv, bv)
                v = (
                    torch.cat((v[:, :1].clamp(-2.3, 2.3), v[:, 1:]), -1)
                    .view(1, 1, n, 160)
                    .expand(1, 4, -1, -1)
                )
                out = (
                    native(q, k, v, mask, scale)
                    if side == 0
                    else guard.GuardedForward.apply(q, k, v, mask, scale, starts)
                )
                ((out.sin().mean() + out.square().mean() * 0.1) / 2).backward()
                outputs.append(out.detach())
            torch.testing.assert_close(outputs[1], outputs[0])
            for a, b in zip(models[1], models[0]):
                torch.testing.assert_close(a.grad, b.grad)
        for opt in opts:
            opt.step()
        for a, b in zip(models[1], models[0]):
            torch.testing.assert_close(a, b)
            for name in opts[0].state[b]:
                torch.testing.assert_close(opts[1].state[a][name], opts[0].state[b][name])
    if query_layout == "distinct":
        assert trial.COUNTS["backward_regions"] > before
    else:
        assert trial.COUNTS["backward_regions"] == before
        assert comp.runtime_statistics().get("native_range", 0) > 0
    assert set(models[1].state_dict()) == set(models[0].state_dict())


@pytest.mark.parametrize("failure", ["cache_limit", "compiler", "unsupported"])
def test_conservative_query_guard_compile_failures_use_native(monkeypatch, failure):
    from gatr.primitives import _attention_signal_budget as budget

    q, k, v, kk, vv, g, mask = tensors(256, 256, True, 1e-8)
    monkeypatch.setattr(comp, "_RANGE_POLICY", "conservative")
    errors = {
        "cache_limit": torch._dynamo.exc.CacheLimitExceeded("forced guard cache limit"),
        "compiler": torch._dynamo.exc.BackendCompilerFailed(
            lambda gm, inputs: None, RuntimeError("forced guard compilation failure")
        ),
        "unsupported": torch._dynamo.exc.Unsupported("forced unsupported guard"),
    }

    def fail(_q):
        raise errors[failure]

    monkeypatch.setattr(budget, "_heads_distinct_compiled", fail)
    expected = native(q, kk, vv, mask, 160**-0.5)
    reference = torch.autograd.grad(expected, (q, k, v), g)
    before = comp.runtime_statistics().get("native_query_diversity_compile_guard", 0)
    actual = guard.GuardedForward.apply(q, kk, vv, mask, 160**-0.5, ([0, 256], [0, 256]))
    torch.testing.assert_close(actual, expected)
    got = torch.autograd.grad(actual, (q, k, v), g)
    for a, b in zip(got, reference):
        torch.testing.assert_close(a, b)
    assert comp.runtime_statistics().get("native_query_diversity_compile_guard", 0) == before + 1


@pytest.mark.parametrize(
    "nq,nk,active",
    [(8191, 8192, False), (8192, 8192, True), (16384, 16384, True), (16385, 16384, False)],
)
def test_token_gate_boundaries_native_values_and_vjps(nq, nk, active):
    q, k, v, kk, vv, g, mask = tensors(nq, nk, True, 1e-8)
    scale = 160**-0.5
    expected = native(q, kk, vv, mask, scale)
    reference = torch.autograd.grad(expected, (q, k, v), g)
    before = trial.COUNTS["backward_regions"]
    actual = guard.GuardedForward.apply(q, kk, vv, mask, scale, ([0, nq], [0, nk]))
    torch.testing.assert_close(actual, expected)
    got = torch.autograd.grad(actual, (q, k, v), g)
    for a, b in zip(got, reference):
        torch.testing.assert_close(a, b)
    assert (trial.COUNTS["backward_regions"] > before) == active
