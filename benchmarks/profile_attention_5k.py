#!/usr/bin/env python3
"""Profile large GATr attention forward/backward on the GPU being tested.

From the library checkout:
  python benchmarks/profile_attention_5k.py --out results/attention-5k --trace
  python benchmarks/profile_attention_5k.py --query-tokens 5001 --blocks 2 \
      --scope geometric --out results/aaa-attention --trace

The baseline and candidates run on the same GPU with TF32 disabled.
Only the validated native-forward implementations are retained. Precision failures are retained
in JSON/CSV and do not count as accepted speedups. Compensated backward uses bounded quadratic workspace. Higher derivatives use a fallback.
"""
import argparse
import csv
import gc
import importlib.metadata
import json
import math
import platform
import statistics
import sys
import time
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from xformers.ops.fmha.attn_bias import BlockDiagonalMask

from gatr.primitives import attention as primitives

ATOL, RTOL = 1e-5, 1.3e-6
_COMPILE_EAGER_KERNELS = False
_CANDIDATE_FEATURES = frozenset()
_DISABLED_COMPACT = {}
_COMPILE_UNCACHED = False
_LAYER_COMPILED_FUNCTION = None


def configure_compile_policy(policy):
    """Process-local profiling policy; never edits installed Torch/Triton files."""
    if policy != "no-fma-rn-eager-kernels-uncached":
        raise ValueError("Only the validated no-fma-rn-eager-kernels-uncached policy is retained")
    global _COMPILE_EAGER_KERNELS, _COMPILE_UNCACHED
    if policy == "no-fma" or policy.startswith("no-fma-rn"):
        import triton

        original_compile = triton.compile

        def precise_compile(*args, **kwargs):
            kwargs = dict(kwargs)
            kwargs["options"] = {**kwargs.get("options", {}), "enable_fp_fusion": False}
            return original_compile(*args, **kwargs)

        triton.compile = precise_compile
        if policy.startswith("no-fma-rn"):
            from torch._inductor.codegen.triton import TritonOverrides

            TritonOverrides.truediv = staticmethod(lambda x, y: f"libdevice.div_rn({x}, {y})")
    _COMPILE_EAGER_KERNELS = "eager-kernels" in policy
    _COMPILE_UNCACHED = "uncached" in policy
    torch._dynamo.config.cache_size_limit = 64


@contextmanager
def backend(name, features=None):
    features = _CANDIDATE_FEATURES if features is None else features
    from gatr.layers.attention import attention as layer_attention
    from gatr.primitives import _compensated_attention as comp
    from gatr.utils import einsum as einsum_utils
    from gatr.utils import fused_cuda

    old_backend = primitives._ATTENTION_BACKEND
    old_precision = primitives._TRITON_PRECISION
    old_features = fused_cuda._REQUESTED
    old_words = comp._WORD_ONLY
    old_layer = layer_attention.geometric_attention
    old_compact = primitives._compact_sdpa
    old_einsum = (einsum_utils._gatr_einsum, einsum_utils._gatr_einsum_with_path)
    if name.endswith("-select"):
        features = features | frozenset(("select",))
        name = name.removesuffix("-select")
    precision = "ieee"
    if name.startswith("triton-compact-"):
        precision = name.removeprefix("triton-compact-")
        name = "triton_compact"
    elif name.startswith("triton-"):
        precision = name.removeprefix("triton-")
        name = "triton"
    if name not in (
        "triton",
        "triton_compact",
        "xformers",
        "auto",
        "compact",
        "compact_sdpa",
        "sdpa",
        "compensated_backward",
    ):
        raise ValueError("Only validated native/compact/compensated backends are retained")
    try:
        if name != "xformers":
            fused_cuda._REQUESTED = old_features | features
            if "probability_words" in features:
                comp._WORD_ONLY = True
            if _COMPILE_UNCACHED and _LAYER_COMPILED_FUNCTION is None:
                einsum_utils.enable_cached_einsum(False)
            if _LAYER_COMPILED_FUNCTION is not None and "eager_attention" not in features:
                layer_attention.geometric_attention = _LAYER_COMPILED_FUNCTION
            if (
                _COMPILE_EAGER_KERNELS
                and "eager_attention" not in features
                and name == "compensated_backward"
            ):
                key = (name, old_compact)
                if key not in _DISABLED_COMPACT:
                    _DISABLED_COMPACT[key] = torch.compiler.disable(old_compact)
                primitives._compact_sdpa = _DISABLED_COMPACT[key]
        primitives._ATTENTION_BACKEND = name
        primitives._TRITON_PRECISION = precision
        yield
    finally:
        primitives._ATTENTION_BACKEND = old_backend
        primitives._TRITON_PRECISION = old_precision
        primitives._compact_sdpa = old_compact
        fused_cuda._REQUESTED = old_features
        comp._WORD_ONLY = old_words
        layer_attention.geometric_attention = old_layer
        einsum_utils._gatr_einsum, einsum_utils._gatr_einsum_with_path = old_einsum


def comparison(reference, actual):
    if reference is None or actual is None:
        return dict(passed=reference is actual)
    if reference.shape != actual.shape or reference.dtype != actual.dtype:
        return dict(passed=False, reason="Shape or dtype mismatch")
    a = reference.detach().double()
    b = actual.detach().double()
    delta = (a - b).abs()
    finite = torch.isfinite(a) & torch.isfinite(b)
    special = (torch.isnan(a) & torch.isnan(b)) | ((a == b) & ~finite)
    passed = ((delta <= ATOL + RTOL * a.abs()) & finite) | special
    return dict(
        passed=bool(passed.all()),
        mismatched=int((~passed).sum()),
        max_absolute=float(delta[finite].max()) if bool(finite.any()) else None,
        relative_l2=float(
            delta[finite].square().sum().sqrt() / a[finite].square().sum().sqrt().clamp_min(1e-300)
        ),
    )


def fixture(width, nq, nk, blocks, scope, device, multiquery=False):
    torch.manual_seed(6017 + width)
    h = 4
    kh = 1 if multiquery else h
    cmv = width // 2
    cs = 2 * width
    d = 16 * cmv + cs
    if scope == "core":
        # Structural zero columns are constants, not trainable leaf entries.
        # Native attention receives zero padding in operation(); differentiating
        # nonexistent padding entries otherwise changes NaN propagation.
        useful = 8 * width
        sizes = [(1, h, blocks * nq, useful), (1, kh, blocks * nk, useful), (1, kh, blocks * nk, d)]
        values = [torch.randn(s, device=device, requires_grad=True) for s in sizes]
    else:
        sizes = [
            (1, h, blocks * nq, cmv, 16),
            *([(1, kh, blocks * nk, cmv, 16)] * 2),
            (1, h, blocks * nq, cs),
            *([(1, kh, blocks * nk, cs)] * 2),
        ]
        values = [torch.randn(s, device=device, requires_grad=True) for s in sizes]
        # Positive, non-degenerate homogeneous coordinates; still randomized.
        with torch.no_grad():
            for t in values[:3]:
                t[..., 14].abs_().add_(1.0)
    mask = BlockDiagonalMask.from_seqlens([nq] * blocks, [nk] * blocks, device=device)
    return (
        values,
        mask,
        dict(
            multivector_channels=width,
            scalar_channels=4 * width,
            heads=h,
            key_value_heads=kh,
            packed_head_width=d,
            queries_per_block=nq,
            keys_per_block=nk,
            blocks=blocks,
        ),
    )


def operation(values, mask, scope):
    if scope == "core":
        q, k, v = values
        d = v.shape[-1]
        useful = 4 * d // 5
        if primitives._ATTENTION_BACKEND in (
            "compact",
            "compact_sdpa",
            "triton_compact",
            "compensated_backward",
        ):
            return (primitives._compact_sdpa(q[..., :useful], k[..., :useful], v, mask, d**-0.5),)
        if q.shape[-1] == k.shape[-1] == useful:
            return (
                primitives.scaled_dot_product_attention(
                    torch.nn.functional.pad(q, (0, d - useful)),
                    torch.nn.functional.pad(k, (0, d - useful)),
                    v,
                    mask,
                ),
            )
        return (primitives.scaled_dot_product_attention(*values, mask),)
    from functools import partial

    return primitives.geometric_attention(
        *values, normalizer=partial(primitives._lin_square_normalizer, epsilon=1e-3), attn_mask=mask
    )


def snapshot(values, mask, scope, name, seeds, features=None):
    with backend(name, features):
        out = operation(values, mask, scope)
        grad = torch.autograd.grad(out, values, seeds, allow_unused=True)
    return tuple(t.detach().cpu() for t in out), tuple(
        t.detach().cpu() if t is not None else None for t in grad
    )


def dispatch_counts():
    counts = {}
    for module_name, prefix in (
        ("gatr.primitives._compensated_attention", "compensated"),
        ("gatr.primitives._attention_layout", "layout"),
        ("gatr.utils.cuda_graphs", "mlp"),
        ("gatr.primitives._native_flash_backward", "gp_public"),
        ("gatr.primitives._native_join_backward", "join_public"),
        ("gatr.primitives._compensated_word_attention", "word_public"),
    ):
        module = sys.modules.get(module_name)
        if module is not None:
            counts.update({prefix + "." + k: v for k, v in module.runtime_statistics().items()})
    module = sys.modules.get("gatr.primitives._compensated_attention_kernels")
    if module is not None:
        counts.update({"pack." + k: v for k, v in module.PACK_COUNTS.items()})
    return counts


def dispatch_difference(before, after):
    return {
        k: after.get(k, 0) - before.get(k, 0)
        for k in set(before) | set(after)
        if after.get(k, 0) != before.get(k, 0)
    }


def timed(values, mask, scope, name, seeds, features=None):
    for t in values:
        t.grad = None
    before_dispatch = dispatch_counts()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    with backend(name, features):
        start = time.perf_counter_ns()
        events[0].record()
        out = operation(values, mask, scope)
        events[1].record()
        torch.autograd.backward(out, seeds)
        events[2].record()
        torch.cuda.synchronize()
        elapsed = (time.perf_counter_ns() - start) / 1e6
    return dict(
        wall_ms=elapsed,
        forward_ms=events[0].elapsed_time(events[1]),
        backward_ms=events[1].elapsed_time(events[2]),
        total_gpu_ms=events[0].elapsed_time(events[2]),
        base_bytes=base,
        peak_bytes=torch.cuda.max_memory_allocated(),
        extra_peak_bytes=torch.cuda.max_memory_allocated() - base,
        reserved_bytes=torch.cuda.memory_reserved(),
        dispatch=dispatch_difference(before_dispatch, dispatch_counts()),
    )


def interval(samples):
    import random

    ratios = [a["wall_ms"] / b["wall_ms"] for a, b in samples]
    rng = random.Random(6017)
    boots = sorted(statistics.median(rng.choices(ratios, k=len(ratios))) for _ in range(5000))
    return dict(
        median=statistics.median(ratios),
        ci95=[boots[125], boots[4874]],
        note="Within-run paired bootstrap, 5000 resamples; not cross-device uncertainty.",
    )


def compiler_statistics():
    from torch._dynamo.utils import counters

    return {
        str(group): {
            str(key): int(value) for key, value in counts.items() if isinstance(value, int)
        }
        for group, counts in counters.items()
        if group in ("frames", "stats", "graph_break", "aot_autograd", "inductor")
    }


def stress_precision(width, scope, name, device, multiquery=False):
    rows = []
    for scale, nk in ((s, n) for n in (49, 65) for s in (0.0, 1e-3, 1.0, 5.0)):
        values, mask, _ = fixture(width, 65, nk, 2, scope, device, multiquery)
        with torch.no_grad():
            for t in values:
                t.mul_(scale)
        with backend("xformers"), torch.no_grad():
            out = operation(values, mask, scope)
        seeds = tuple(torch.randn_like(t) for t in out)
        del out
        expected = snapshot(values, mask, scope, "xformers", seeds)
        observed = snapshot(values, mask, scope, name, seeds)
        results = [comparison(a, b) for aa, bb in zip(expected, observed) for a, b in zip(aa, bb)]
        rows.append(
            dict(
                scale=scale,
                queries=65,
                keys=nk,
                passed=all(r["passed"] for r in results),
                results=results,
            )
        )
    for case in ("query_nan", "value_inf", "adjoint_nan"):
        values, mask, _ = fixture(width, 33, 33, 2, scope, device, multiquery)
        with backend("xformers"), torch.no_grad():
            out = operation(values, mask, scope)
        seeds = tuple(torch.randn_like(t) for t in out)
        with torch.no_grad():
            if case == "adjoint_nan":
                seeds[0].reshape(-1)[0] = float("nan")
            else:
                target = values[0 if case == "query_nan" else 2]
                target.reshape(-1)[0] = float("nan") if case == "query_nan" else float("inf")
        expected = snapshot(values, mask, scope, "xformers", seeds)
        observed = snapshot(values, mask, scope, name, seeds)
        results = [comparison(a, b) for aa, bb in zip(expected, observed) for a, b in zip(aa, bb)]
        rows.append(dict(case=case, passed=all(r["passed"] for r in results), results=results))
    return rows


def main():
    global operation
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--out", type=Path, default=Path("results/attention-5k"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--tokens", type=int, default=5000)
    p.add_argument("--query-tokens", type=int)
    p.add_argument("--blocks", type=int, default=1)
    p.add_argument("--widths", type=int, nargs="+", default=[8, 16, 32])
    p.add_argument("--scope", choices=["core", "geometric"], default="core")
    p.add_argument("--backends", nargs="+", default=["compact", "compensated_backward-select"])
    p.add_argument(
        "--baseline",
        default="xformers",
        help="Timing baseline; numerical reference always remains native xFormers.",
    )
    p.add_argument(
        "--baseline-features",
        default="",
        help="Optional features for a non-native timing baseline, independent of candidate features.",
    )
    p.add_argument("--repeats", type=int, default=31)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument(
        "--adjoint-scale",
        type=float,
        default=1.0,
        help="Scale main timing/precision VJP seeds; stress tests always retain large adjoints. 1e-6 approximates a mean-reduced training loss.",
    )
    p.add_argument("--trace", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument(
        "--multiquery",
        action="store_true",
        help="One shared K/V head, four query heads; models AB-GATr's multi-query calls.",
    )
    p.add_argument(
        "--candidate-features",
        default="",
        help="Comma-separated optional GATR_FUSED_CUDA features enabled only for candidate timing/validation.",
    )
    p.add_argument(
        "--compile-policy",
        choices=("no-fma-rn-eager-kernels-uncached",),
        default="no-fma-rn-eager-kernels-uncached",
    )
    args = p.parse_args()
    global _CANDIDATE_FEATURES
    _CANDIDATE_FEATURES = frozenset(filter(None, args.candidate_features.split(",")))
    if not torch.cuda.is_available():
        p.error("A CUDA GPU is required; no GPU result will be fabricated.")
    if (
        min(args.tokens, args.query_tokens or args.tokens, args.blocks, args.repeats, *args.widths)
        <= 0
    ):
        p.error("Sizes and repeats must be positive.")
    if any(w % 2 for w in args.widths):
        p.error("Widths must be even for four-head 2x expanded projections.")
    if set(args.backends) - {
        "compact",
        "sdpa",
        "compact_sdpa",
        "compact-select",
        "compensated_backward",
        "compensated_backward-select",
        "triton-ieee",
        "triton-tf32x3",
        "triton-compact-ieee",
        "triton-compact-tf32x3",
    }:
        p.error("Unknown or unvalidated candidate backend")
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cap = torch.cuda.get_device_capability(device)
    versions = {}
    if args.compile:
        configure_compile_policy(args.compile_policy)
        original_dist = primitives._build_dist_vec
        if args.compile_policy == "eager-distance":
            primitives._build_dist_vec = torch.compiler.disable(original_dist)
        eager_operation = operation
        compiled_operation = torch.compile(eager_operation, fullgraph=False, dynamic=False)

        def operation(*args, **kwargs):
            if primitives._ATTENTION_BACKEND == "xformers":
                current = primitives._build_dist_vec
                primitives._build_dist_vec = original_dist
                try:
                    return eager_operation(*args, **kwargs)
                finally:
                    primitives._build_dist_vec = current
            return compiled_operation(*args, **kwargs)

    for name in ("torch", "triton", "xformers"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    environment = dict(
        gpu=torch.cuda.get_device_name(device),
        gpu_uuid=str(getattr(torch.cuda.get_device_properties(device), "uuid", "unknown")),
        cuda_visible_devices=__import__("os").environ.get("CUDA_VISIBLE_DEVICES"),
        capability=cap,
        memory_bytes=torch.cuda.get_device_properties(device).total_memory,
        versions=versions,
        cuda=torch.version.cuda,
        python=sys.version,
        platform=platform.platform(),
        argv=sys.argv,
        atol=ATOL,
        rtol=RTOL,
        dtype="float32",
        adjoint_scale=args.adjoint_scale,
        candidate_features=sorted(_CANDIDATE_FEATURES),
        baseline_tf32=False,
        baseline_execution="eager"
        if args.baseline == "xformers"
        else "Candidate context; see baseline_backend",
        baseline_backend=args.baseline,
        baseline_features=args.baseline_features,
        candidate_execution="torch.compile" if args.compile else "eager",
        compile_policy=args.compile_policy,
        ampere_runtime_validation="Measured by this run only; no Ampere runtime results were available during implementation.",
    )
    from gatr.utils import fused_cuda

    environment["requested_fused_features"] = sorted(fused_cuda._REQUESTED)
    from source_manifest import snapshot_sources

    environment["source_snapshot"] = snapshot_sources(ROOT, args.out.parent / "source-snapshots")
    import hashlib
    import os

    environment["compensated_settings"] = {
        k: v for k, v in os.environ.items() if k.startswith("GATR_COMPENSATED_")
    }
    from gatr.primitives import _compensated_attention as comp_policy

    environment["compensated_forward_active"] = comp_policy._FORWARD
    environment["compensated_adjoint_rms_sq_limit"] = comp_policy._ADJOINT_RMS_SQ_LIMIT
    from gatr.primitives import _attention_distribution_guard as distribution_policy

    environment["max_dot_bound"] = distribution_policy._MAX_DOT_BOUND
    environment["minimum_probability_std_ratio"] = distribution_policy._MIN_PROB_STD_RATIO
    environment[
        "compensated_forward_acceptance"
    ] = "Rejected: coupled nonlinear adjoints fail; validated configuration retains native forward"
    (args.out / "environment.json").write_text(json.dumps(environment, indent=2) + "\n")
    rows = []
    summary = []
    for width in args.widths:
        values, mask, config = fixture(
            width,
            args.query_tokens or args.tokens,
            args.tokens,
            args.blocks,
            args.scope,
            device,
            args.multiquery,
        )
        with backend("xformers"), torch.no_grad():
            template = operation(values, mask, args.scope)
        seeds = tuple(torch.randn_like(t) * args.adjoint_scale for t in template)
        del template
        validation_start = time.perf_counter()
        reference = snapshot(values, mask, args.scope, "xformers", seeds)
        reference_validation_ms = 1000 * (time.perf_counter() - validation_start)
        baseline_features = frozenset(filter(None, args.baseline_features.split(",")))
        baseline_checks = []
        if args.baseline != "xformers":
            base_observed = snapshot(
                values, mask, args.scope, args.baseline, seeds, baseline_features
            )
            baseline_checks = [
                comparison(a, b) for aa, bb in zip(reference, base_observed) for a, b in zip(aa, bb)
            ]
            del base_observed
        for name in args.backends:
            row = dict(
                width=width,
                backend=name,
                scope=args.scope,
                config=config,
                timing_baseline=args.baseline,
                numerical_reference="xformers",
                baseline_precision=baseline_checks,
                baseline_features=sorted(baseline_features),
            )
            if name.startswith("triton-") and cap not in ((8, 0), (8, 6)):
                row.update(
                    status="unsupported",
                    reason="Ampere additions need SM80/SM86 hardware validation; native fallback is not timed as an Ampere gain",
                )
                rows.append(row)
                continue
            if name.startswith("triton-"):
                from gatr.primitives._streaming_attention import supported

                width_qk = config["packed_head_width"]
                if name.startswith("triton-compact-"):
                    width_qk = 4 * width_qk // 5
                probe = [
                    torch.empty((1, 4, 1, width_qk), device=device),
                    torch.empty((1, 4, 1, width_qk), device=device),
                    torch.empty((1, 4, 1, config["packed_head_width"]), device=device),
                ]
                if not supported(*probe, precision=name.rsplit("-", 1)[1]):
                    row.update(
                        status="unsupported",
                        reason="Ampere shape/resource guard declines this call; native fallback is not timed as an Ampere gain",
                    )
                    rows.append(row)
                    continue
            try:
                if not all(c["passed"] for c in baseline_checks):
                    raise ValueError(
                        "Timing baseline fails native precision; no incremental speedup is valid"
                    )
                validation_start = time.perf_counter()
                observed = snapshot(values, mask, args.scope, name, seeds)
                row["candidate_validation_wall_ms"] = 1000 * (
                    time.perf_counter() - validation_start
                )
                row["baseline_validation_wall_ms"] = reference_validation_ms
                if args.compile:
                    row["compile_statistics"] = compiler_statistics()
                precision = [
                    comparison(a, b) for aa, bb in zip(reference, observed) for a, b in zip(aa, bb)
                ]
                row["precision"] = precision
                row["stress_precision"] = stress_precision(
                    width, args.scope, name, device, args.multiquery
                )
                row["precision_passed"] = all(v["passed"] for v in precision) and all(
                    v["passed"] for v in row["stress_precision"]
                )
                if not row["precision_passed"]:
                    row.update(
                        status="rejected",
                        reason="Output or gradient tolerance failed; this is not a validated optimization.",
                    )
                    rows.append(row)
                    (args.out / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
                    print(
                        json.dumps(
                            dict(
                                width=width, backend=name, status="rejected", precision_passed=False
                            )
                        ),
                        flush=True,
                    )
                    continue
                for _ in range(args.warmup):
                    timed(values, mask, args.scope, args.baseline, seeds, baseline_features)
                    timed(values, mask, args.scope, name, seeds)
                samples = []
                for i in range(args.repeats):
                    pair = [None, None]
                    for side in (0, 1) if i % 2 else (1, 0):
                        pair[side] = timed(
                            values,
                            mask,
                            args.scope,
                            name if side else args.baseline,
                            seeds,
                            None if side else baseline_features,
                        )
                    samples.append(pair)
                row.update(status="measured", samples=samples, speedup=interval(samples))
                row["timed_dispatch_by_side"] = {}
                for side, label in ((0, "baseline"), (1, "candidate")):
                    counts = {}
                    for pair in samples:
                        for key, value in pair[side].get("dispatch", {}).items():
                            counts[key] = counts.get(key, 0) + value
                    row["timed_dispatch_by_side"][label] = counts
                if name.removesuffix("-select") == "compensated_backward":
                    from gatr.primitives import _compensated_attention as public_compensated

                    row["timed_paths"] = public_compensated.runtime_statistics()
                    row[
                        "arithmetic_mode"
                    ] = "FP32 external tensors and accumulation; three normalized FP16 high/low products internally. Validated path retains native FP32 forward; approximate forward requires explicit experimental opt-in and fails required coupled-adjoint checks."
                pairs = 4 * args.blocks * (args.query_tokens or args.tokens) * args.tokens
                d = config["packed_head_width"]
                base_name = name.removesuffix("-select")
                compact = base_name in (
                    "compact",
                    "compact_sdpa",
                    "dense_backward",
                    "compensated_backward",
                    "cuda-native",
                    "cuda-forward",
                ) or base_name.startswith(("triton-compact-", "dense-"))
                dq = 4 * d // 5 if compact else d
                streaming = base_name.startswith(("triton-", "dense-streaming"))
                forward_logical = 2 * pairs * (dq + d)
                backward_logical = pairs * ((8 * dq + 6 * d) if streaming else (6 * dq + 4 * d))
                compensated = (
                    "compensated" in base_name
                    or base_name.startswith("dense-fused")
                    or base_name.endswith("tf32x3")
                )
                full_forward = base_name.startswith(
                    ("triton-", "dense-fused-full", "dense-fused-refine", "dense-fused-train")
                ) or (base_name == "compensated_backward" and comp_policy._FORWARD)
                row["arithmetic"] = dict(
                    baseline_forward_matmul_flops=(
                        4 * pairs * d if args.baseline == "xformers" else None
                    ),
                    baseline_backward_matmul_flops=(
                        10 * pairs * d if args.baseline == "xformers" else None
                    ),
                    native_reference_forward_matmul_flops=4 * pairs * d,
                    native_reference_backward_matmul_flops=10 * pairs * d,
                    candidate_forward_matmul_flops=forward_logical,
                    candidate_backward_matmul_flops=backward_logical,
                    forward_product_multiplier=3 if compensated and full_forward else 1,
                    backward_product_multiplier=3 if compensated else 1,
                    nominal_forward_physical_matmul_flops=forward_logical
                    * (3 if compensated and full_forward else 1),
                    nominal_backward_physical_matmul_flops=backward_logical
                    * (3 if compensated else 1),
                    note="Analytic matrix-operation subtotal for the requested fast path; inspect actual dispatch counters. Excludes softmax, layout, compensation residual operations and refinement. A 3-product implementation performs more products while using Tensor Cores; this is not a FLOP reduction. Streaming backward recomputes probabilities twice.",
                )
                flat = dict(
                    width=width,
                    backend=name,
                    precision_passed=row["precision_passed"],
                    speedup=row["speedup"]["median"],
                    ci_low=row["speedup"]["ci95"][0],
                    ci_high=row["speedup"]["ci95"][1],
                )
                for side, label in ((0, "baseline"), (1, "candidate")):
                    for key in (
                        "forward_ms",
                        "backward_ms",
                        "total_gpu_ms",
                        "wall_ms",
                        "peak_bytes",
                        "extra_peak_bytes",
                    ):
                        flat[label + "_" + key] = statistics.median(
                            pair[side][key] for pair in samples
                        )
                summary.append(flat)
                if args.trace:
                    for trace_name in (args.baseline, name):
                        with backend(trace_name), torch.profiler.profile(
                            activities=[
                                torch.profiler.ProfilerActivity.CPU,
                                torch.profiler.ProfilerActivity.CUDA,
                            ],
                            record_shapes=True,
                            profile_memory=True,
                            with_flops=True,
                        ) as trace:
                            with torch.profiler.record_function("attention_forward"):
                                out = operation(values, mask, args.scope)
                            with torch.profiler.record_function("attention_backward"):
                                torch.autograd.backward(out, seeds)
                            torch.cuda.synchronize()
                        tag = f"{width}-{name}-{trace_name}"
                        trace.export_chrome_trace(str(args.out / (tag + ".trace.json")))
                        (args.out / (tag + ".kernels.txt")).write_text(
                            trace.key_averages().table(sort_by="self_cuda_time_total", row_limit=80)
                        )
            except Exception as error:
                row.update(status="failed", error=repr(error))
                import traceback

                (args.out / f"{width}-{name}.error.txt").write_text(traceback.format_exc())
            if args.compile:
                row["compile_statistics"] = compiler_statistics()
            rows.append(row)
            (args.out / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
            print(
                json.dumps(
                    {
                        k: v
                        for k, v in row.items()
                        if k
                        in (
                            "width",
                            "backend",
                            "scope",
                            "status",
                            "precision_passed",
                            "speedup",
                            "reason",
                            "error",
                        )
                    }
                ),
                flush=True,
            )
            for t in values:
                t.grad = None
            gc.collect()
            torch.cuda.empty_cache()
        del values, reference, seeds
        gc.collect()
        torch.cuda.empty_cache()
    (args.out / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
    mma = sys.modules.get("accumulator_mma_candidate")
    if mma is not None:
        (args.out / "mma-kernels.json").write_text(json.dumps(mma.METADATA, indent=2) + "\n")
        native_metadata = {}
        from gatr.primitives import _compensated_attention_kernels as native_mm

        for key, (signature, options, grid) in getattr(mma, "SIGNATURES", {}).items():
            # Dtype-only warmup loads the matching reference binary after all
            # timings; no large tensor is retained and no kernel is launched.
            kernel = native_mm._tuned_mm.warmup(*signature, grid=grid, **options)
            kernel._init_handles()
            native_metadata[key] = dict(
                registers=kernel.n_regs, spills=kernel.n_spills, shared_bytes=kernel.metadata.shared
            )
        for cache in native_mm._tuned_mm.cache.values():
            for kernel in cache.values():
                constants = {
                    kernel.src.fn.arg_names[k] if isinstance(k, int) else k: v
                    for k, v in kernel.src.constants.items()
                }
                names = ("M", "N", "K", "BM", "BN", "BK", "GM", "SPLIT")
                if not all(k in constants for k in names):
                    continue
                key = str(
                    (
                        constants["M"],
                        constants["N"],
                        constants["K"],
                        tuple(constants[k] for k in names[3:]),
                    )
                )
                native_metadata[key] = dict(
                    registers=getattr(kernel, "n_regs", None),
                    spills=getattr(kernel, "n_spills", None),
                    shared_bytes=kernel.metadata.shared,
                )
        (args.out / "native-mm-kernels.json").write_text(
            json.dumps(native_metadata, indent=2) + "\n"
        )
    if summary:
        with (args.out / "summary.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
    print(f"Results: {args.out.resolve()}", flush=True)
    if any(r["status"] == "failed" or r.get("precision_passed") is False for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
