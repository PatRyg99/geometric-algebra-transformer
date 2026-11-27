"""Complete softmax support, coupled Q/K bounds and late-region fallbacks."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "benchmarks"))
import pytest
import torch

from gatr.primitives import _attention_distribution_guard as guard
from gatr.primitives import _compensated_attention_kernels as packed
from gatr.primitives import _compensated_word_attention as words


@pytest.fixture(autouse=True)
def device():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")


@pytest.mark.parametrize("implementation", ("packed", "words"))
@pytest.mark.parametrize(
    "kind", ("uniform", "low_outlier", "rare_top", "peaked", "nan", "inf", "varied")
)
@pytest.mark.parametrize("n", (17, 33, 129))
def test_full_distribution(implementation, kind, n):
    scores = torch.linspace(-2, 2, n, device="cuda").repeat(4, 3, 1)
    if kind == "uniform":
        scores.fill_(4.0)
    elif kind == "low_outlier":
        scores.fill_(14.0)
        scores[..., :2] = -14.0
    elif kind == "rare_top":
        scores.fill_(-14.0)
        scores[..., 1] = 14.0
        scores[..., 3] = 14.0
    elif kind == "peaked":
        scores.fill_(-14.0)
        scores[..., 3] = 14.0
    elif kind == "nan":
        scores[2, :, -1] = float("nan")
    elif kind == "inf":
        scores[2, :, -1] = float("inf")

    def run():
        q = torch.zeros(4, 3, 64, device="cuda")
        q[..., 0] = 1.0
        k = torch.zeros(4, n, 64, device="cuda")
        k[:, :, 0] = scores[:, 0]
        # Put the nonfinite witness in every query for the affected head.
        return (packed if implementation == "packed" else words).probability(
            packed.pack(q), packed.pack(k), n, 1.0, backward_guard=True
        )

    if kind == "varied":
        run()
    else:
        with pytest.raises(guard.BackwardRangeError):
            run()


@pytest.mark.parametrize("heads", (1, 4))
@pytest.mark.parametrize(
    "q_amplitude,k_amplitude,accepted",
    ((2.0, 0.2, True), (0.2, 2.0, True), (3.0, 2.0, False), (0.0, 1.0, True)),
)
def test_coupled_bound_preserves_asymmetric_inputs(heads, q_amplitude, k_amplitude, accepted):
    q = torch.full((1, 4, 17, 64), q_amplitude, device="cuda")
    k = torch.full((1, heads, 33, 64), k_amplitude, device="cuda")
    stats = torch.cat((q.square().mean(-1).flatten(), k.square().mean(-1).flatten()))
    assert bool(guard.coupled_range_ok(stats, q, k, 0.125)) == accepted


def test_nonfinite_scale_declines():
    q = torch.ones(1, 4, 17, 64, device="cuda")
    k = q
    stats = torch.ones(136, device="cuda")
    assert not guard.coupled_range_ok(stats, q, k, float("nan"))


@pytest.mark.parametrize("backend", ("compensated_backward-select",))
@pytest.mark.parametrize("word_only", (False, True))
@pytest.mark.parametrize("block", (0, 5))
@pytest.mark.parametrize("shared", (False, True))
def test_late_region_discards_partial_fast_gradients(
    monkeypatch, backend, word_only, block, shared
):
    import profile_attention_5k as profile
    from check_attention_optimizer_edges import initial
    from xformers.ops.fmha.attn_bias import BlockDiagonalMask

    from gatr.primitives import _compensated_attention as comp

    if torch.cuda.get_device_capability() != (7, 5):
        pytest.skip("SM75 dispatch required")
    old = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    monkeypatch.setattr(comp, "_MIN_TOKENS", 1)
    monkeypatch.setattr(comp, "_WORD_ONLY", word_only)
    monkeypatch.setattr(comp, "_FORWARD", False)
    monkeypatch.setattr(comp, "_QUERY_BLOCK", block)
    seed = list(initial(34, 8, "random", 0.3))
    seed[1][:, :, 17:, :] = 0.2
    if shared:
        seed[1] = seed[1][:, :1].expand(-1, 4, -1, -1)
        seed[2] = seed[2][:, :1].expand(-1, 4, -1, -1)
    mask = BlockDiagonalMask.from_seqlens([17, 17], device="cuda")
    results = []
    before = profile.dispatch_counts()
    try:
        for mode in ("xformers", backend):
            values = [x.detach().clone().requires_grad_() for x in seed]
            with profile.backend(mode):
                out = profile.operation(values, mask, "core")[0]
                (out.sin().sum() * 1e-6).backward()
            results.append([out.detach(), *[x.grad for x in values]])
        for a, b in zip(*results):
            assert profile.comparison(a, b)["passed"]
        paths = profile.dispatch_difference(before, profile.dispatch_counts())
        prefix = "dense" if backend.startswith("dense") else "compensated"
        assert paths.get(prefix + ".native_distribution") == 1
        assert paths.get(prefix + ".distribution_guard_checks") == 1
    finally:
        torch.set_float32_matmul_precision(old)
