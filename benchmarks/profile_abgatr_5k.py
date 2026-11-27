#!/usr/bin/env python3
"""Validate then benchmark a library backend in the application's AB-GATr.

python benchmarks/profile_abgatr_5k.py --application-root /path/to/VASCUL-AID \
    --backend compact --anchors 5000 --out results/abgatr-compact

Uses the original ABGATr class, 9 trunk blocks and 2+2 decoder blocks, not a
surrogate attention network. Adam, zero_grad, forward, anchor loss and backward
are timed together. MLP CUDA graphs are disabled on BOTH sides to avoid a
two-model private-pool memory limit. No dataset/epoch speedup is inferred.
"""
import argparse
import gc
import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path

LIBRARY = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(LIBRARY)]
import torch
from profile_attention_5k import backend, comparison, dispatch_counts, dispatch_difference, interval

from gatr.utils import fused_cuda

_LOSS_SCALE = 1.0


def fixture(n, device, extra_queries=1, seed=6017):
    generator = torch.Generator(device=device).manual_seed(seed)

    def branch(s):
        physical = n + max(1, extra_queries)
        i = torch.arange(physical, device=device)
        target = i.clamp_max(n - 1)
        center = torch.stack((target % 16, target // 16 % 16, target // 256), -1).float()
        return dict(
            pos=1
            + 0.02 * center
            + 0.001 * torch.rand(physical, 3, device=device, generator=generator),
            x_vecs=torch.rand(physical, 1, 3, device=device, generator=generator),
            x=torch.rand(physical, s, device=device, generator=generator),
            batch=torch.zeros_like(i),
            anchors_index=i[:n],
            query_index=i[n : n + extra_queries],
            scale0_sampling_index=i[:n],
            scale0_pool_source=i,
            scale0_pool_target=target,
        )

    return dict(geometry=branch(2), domain=branch(3), flow={})


def tensors(value):
    if isinstance(value, torch.Tensor):
        return [value] if value.ndim >= 2 and value.is_floating_point() else []
    if isinstance(value, dict):
        return sum((tensors(v) for v in value.values()), [])
    if isinstance(value, (list, tuple)):
        return sum((tensors(v) for v in value), [])
    return []


def snapshot(model, data, name, features=None):
    model.zero_grad(set_to_none=True)
    with backend(name, features):
        out = tensors(model(data))
        (_LOSS_SCALE * sum(t.square().mean() for t in out if t.numel())).backward()
    result = (
        [t.detach().cpu() for t in out],
        [p.grad.detach().cpu() if p.grad is not None else None for p in model.parameters()],
    )
    model.zero_grad(set_to_none=True)
    return result


def step(model, data, optimizer, name, features=None):
    with backend(name, features):
        optimizer.zero_grad(set_to_none=True)
        events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        events[0].record()
        out = tensors(model(data))
        events[1].record()
        # Existing training uses anchor velocity and wall shear stress only.
        loss = _LOSS_SCALE * (out[0].square().mean() + out[4].square().mean())
        loss.backward()
        events[2].record()
        optimizer.step()
        events[3].record()
    return events


def main():
    global _LOSS_SCALE
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--application-root", type=Path, default=LIBRARY.parent)
    p.add_argument(
        "--backend",
        choices=[
            "xformers",
            "compact-select",
            "compensated_backward-select",
            "compact",
            "compensated_backward",
            "sdpa",
            "compact_sdpa",
            "triton-ieee",
            "triton-tf32x3",
            "triton-compact-ieee",
            "triton-compact-tf32x3",
        ],
        default="compact",
    )
    p.add_argument("--extra-queries", type=int, default=1)
    p.add_argument(
        "--compile-attention",
        action="store_true",
        help="Compile the library geometric attention callable only; application source remains unchanged.",
    )
    p.add_argument("--compile-policy", default="no-fma-rn-eager-kernels-uncached")
    p.add_argument("--candidate-features", default="")
    p.add_argument(
        "--checkpoint-blocks",
        action="store_true",
        help="Use the application's existing attention/MLP checkpoint options equally on both sides.",
    )
    p.add_argument(
        "--baseline",
        choices=("xformers", "compact", "sdpa", "compact_sdpa", "compensated_backward-select"),
        default="xformers",
    )
    p.add_argument("--optimized-instance", action="store_true")
    p.add_argument("--anchors", type=int, default=5000)
    p.add_argument("--widths", type=int, nargs="+", default=[8, 16, 32])
    p.add_argument("--repeats", type=int, default=31)
    p.add_argument(
        "--baseline-features",
        default="",
        help="Independent optional features for a non-native timing baseline",
    )
    p.add_argument(
        "--loss-scale",
        type=float,
        default=1.0,
        help="Additional finite-gradient stress; applied identically to both implementations.",
    )
    p.add_argument("--data-seed", type=int, default=6017)
    p.add_argument(
        "--vary-data",
        action="store_true",
        help="Generate identical fresh physical input fields for each paired optimizer step.",
    )
    p.add_argument(
        "--trace",
        action="store_true",
        help="After validation, export a diagnostic CUDA/module trace; exclude it from paired timings.",
    )
    p.add_argument("--out", type=Path, default=Path("results/abgatr-5k"))
    args = p.parse_args()
    baseline_features = frozenset(filter(None, args.baseline_features.split(",")))
    if not __import__("math").isfinite(args.loss_scale) or args.loss_scale <= 0:
        p.error("--loss-scale must be positive and finite")
    _LOSS_SCALE = args.loss_scale
    args.out.mkdir(exist_ok=True, parents=True)
    app = args.application_root.resolve()
    if not (app / "src/vascul_aid/models/architectures/abgatr.py").exists():
        p.error("--application-root must contain the VASCUL-AID application source")
    if not torch.cuda.is_available():
        p.error("CUDA is required")
    if args.backend.startswith("triton-") and torch.cuda.get_device_capability()[0] < 8:
        p.error("The experimental streaming backend requires Ampere or newer")
    sys.path[:0] = [str(LIBRARY), str(app), str(app / "src")]
    from src.vascul_aid.models.architectures.abgatr import ABGATr
    from src.vascul_aid.models.architectures.abgatr_optimized import ABGATrOptimized

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(False)
    fused_cuda._REQUESTED = frozenset(("attention", "routing", "norm", "norm_fused", "views"))
    import profile_attention_5k as attention_profile

    attention_profile._CANDIDATE_FEATURES = frozenset(
        filter(None, args.candidate_features.split(","))
    )
    if args.compile_attention:
        attention_profile.configure_compile_policy(args.compile_policy)
        compiled_attention = torch.compile(
            attention_profile.primitives.geometric_attention, fullgraph=False, dynamic=False
        )

        def compiled_library_attention(*args, **kwargs):
            # Scope einsum policy to this library call; other model components
            # retain their original contraction paths.
            from gatr.utils import einsum as einsum_utils

            old = (einsum_utils._gatr_einsum, einsum_utils._gatr_einsum_with_path)
            if attention_profile._COMPILE_UNCACHED:
                einsum_utils.enable_cached_einsum(False)
            try:
                return compiled_attention(*args, **kwargs)
            finally:
                einsum_utils._gatr_einsum, einsum_utils._gatr_einsum_with_path = old

        attention_profile._LAYER_COMPILED_FUNCTION = compiled_library_attention
    from source_manifest import snapshot_sources

    environment = dict(
        argv=sys.argv,
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(),
        capability=torch.cuda.get_device_capability(),
        tf32=False,
        atol=1e-5,
        rtol=1.3e-6,
        compile_attention=args.compile_attention,
        compile_policy=args.compile_policy,
        candidate_features=args.candidate_features,
        source_snapshot=snapshot_sources(LIBRARY, args.out.parent / "source-snapshots"),
    )
    from gatr.primitives import _compensated_attention as comp_policy

    environment["compensated_forward_active"] = comp_policy._FORWARD
    environment["compensated_word_only"] = comp_policy._WORD_ONLY
    environment["cuda_visible_devices"] = __import__("os").environ.get("CUDA_VISIBLE_DEVICES")
    environment["gpu_uuid"] = str(
        getattr(torch.cuda.get_device_properties(0), "uuid", "unavailable")
    )
    environment["compensated_adjoint_rms_sq_limit"] = comp_policy._ADJOINT_RMS_SQ_LIMIT
    from gatr.primitives import _attention_distribution_guard as distribution_policy

    environment["max_dot_bound"] = distribution_policy._MAX_DOT_BOUND
    environment["minimum_probability_std_ratio"] = distribution_policy._MIN_PROB_STD_RATIO
    (args.out / "environment.json").write_text(json.dumps(environment, indent=2) + "\n")
    rows = []
    for w in args.widths:
        torch.manual_seed(6017 + w)
        data = fixture(args.anchors, torch.device("cuda"), args.extra_queries, args.data_seed)
        cls = ABGATrOptimized if args.optimized_instance else ABGATr
        models = [
            cls(
                2,
                2,
                2,
                3,
                d_model=w,
                num_attn_heads=4,
                blocks="scscscscs",
                num_boundary_blocks=2,
                num_domain_blocks=2,
                dropout_probability=0.0,
                pooling_mode="message_passing",
                runtime_optimizations=True,
                runtime_cuda_graphs=False,
                checkpoint=["mlp", "attention"] if args.checkpoint_blocks else None,
            ).cuda()
            for _ in range(2)
        ]
        models[1].load_state_dict(models[0].state_dict(), strict=True)
        row = dict(
            width=w,
            scalars=4 * w,
            anchors_per_branch=args.anchors,
            backend=args.backend,
            architecture=cls.__name__,
            mlp_graphs=False,
            extra_queries=args.extra_queries,
            compile_attention=args.compile_attention,
            checkpoint_blocks=args.checkpoint_blocks,
            loss_scale=args.loss_scale,
            data_seed=args.data_seed,
            vary_data=args.vary_data,
            parameter_names=[name for name, _ in models[0].named_parameters()],
            parameters=sum(t.numel() for t in models[0].parameters()),
            baseline=args.baseline,
            baseline_features=args.baseline_features,
            precision=[],
        )
        try:
            for training in (False, True):
                for model in models:
                    model.train(training)
                # Use grad-enabled evaluation as well to check both output and VJP contracts.
                expected = snapshot(models[0], data, "xformers", frozenset())
                if args.baseline != "xformers":
                    baseline_values = snapshot(models[0], data, args.baseline, baseline_features)
                    baseline_checks = [
                        comparison(a, b)
                        for aa, bb in zip(expected, baseline_values)
                        for a, b in zip(aa, bb)
                    ]
                    row.setdefault("baseline_precision", []).append(
                        dict(
                            training=training,
                            passed=all(c["passed"] for c in baseline_checks),
                            checks=baseline_checks,
                        )
                    )
                    if not all(c["passed"] for c in baseline_checks):
                        raise ValueError("Timing baseline fails native output/gradient tolerance")
                observed = snapshot(models[1], data, args.backend)
                checks = [
                    comparison(a, b) for aa, bb in zip(expected, observed) for a, b in zip(aa, bb)
                ]
                row["precision"].append(
                    dict(
                        training=training,
                        passed=all(x["passed"] for x in checks),
                        outputs=checks[: len(expected[0])],
                        gradients=checks[len(expected[0]) :],
                    )
                )
                del expected, observed
            row["precision_passed"] = all(c["passed"] for c in row["precision"])
            if not row["precision_passed"]:
                row.update(
                    status="rejected",
                    reason="Full-network tolerance failed; no speedup is accepted.",
                )
            else:
                opts = [torch.optim.Adam(m.parameters(), lr=1e-5, eps=1e-7) for m in models]
                for m in models:
                    m.train()
                samples = []
                for i in range(args.repeats + 3):
                    if args.vary_data:
                        data = fixture(
                            args.anchors,
                            data["geometry"]["pos"].device,
                            args.extra_queries,
                            args.data_seed + i + 1,
                        )
                    pair = [None, None]
                    for side in (0, 1) if i % 2 else (1, 0):
                        before_dispatch = dispatch_counts()
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        start = time.perf_counter_ns()
                        events = step(
                            models[side],
                            data,
                            opts[side],
                            args.backend if side else args.baseline,
                            None if side else baseline_features,
                        )
                        torch.cuda.synchronize()
                        pair[side] = dict(
                            wall_ms=(time.perf_counter_ns() - start) / 1e6,
                            peak_bytes=torch.cuda.max_memory_allocated(),
                            forward_ms=events[0].elapsed_time(events[1]),
                            backward_ms=events[1].elapsed_time(events[2]),
                            optimizer_ms=events[2].elapsed_time(events[3]),
                            gpu_ms=events[0].elapsed_time(events[3]),
                            dispatch=dispatch_difference(before_dispatch, dispatch_counts()),
                        )
                    if i >= 3:
                        samples.append(pair)
                row.update(status="measured", samples=samples, speedup=interval(samples))
                expected = snapshot(models[0], data, args.baseline, baseline_features)
                observed = snapshot(models[1], data, args.backend)
                final = [
                    comparison(a, b) for aa, bb in zip(expected, observed) for a, b in zip(aa, bb)
                ]
                states = [m.state_dict() for m in models]
                state_checks = {
                    key: comparison(states[0][key], states[1][key]) for key in states[0]
                }
                optimizer_checks = {}
                for (name, pa), (_, pb) in zip(
                    models[0].named_parameters(), models[1].named_parameters()
                ):
                    sa, sb = opts[0].state[pa], opts[1].state[pb]
                    for key in set(sa) | set(sb):
                        optimizer_checks[name + ":" + key] = comparison(sa.get(key), sb.get(key))
                row["updated_precision"] = dict(
                    optimizer_state_checks=optimizer_checks,
                    output_and_gradient_checks=final,
                    state_checks=state_checks,
                    passed=all(c["passed"] for c in final)
                    and all(c["passed"] for c in state_checks.values())
                    and all(c["passed"] for c in optimizer_checks.values()),
                )
                if not row["updated_precision"]["passed"]:
                    row.update(
                        status="rejected",
                        reason="Output/gradient/checkpoint tolerance failed after Adam updates.",
                    )
                elif args.trace:
                    from network_trace import trace_step

                    row["traces"] = []
                    for side in (0, 1):
                        name = args.backend if side else args.baseline
                        features = None if side else baseline_features
                        row["traces"].append(
                            trace_step(
                                models[side],
                                lambda: step(models[side], data, opts[side], name, features),
                                args.out / f"{w}-trace" / ("candidate" if side else "baseline"),
                            )
                        )
        except Exception as error:
            row.update(status="failed", error=repr(error))
            import traceback

            (args.out / f"{w}.error.txt").write_text(traceback.format_exc())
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
                        "scalars",
                        "anchors_per_branch",
                        "backend",
                        "architecture",
                        "extra_queries",
                        "precision_passed",
                        "status",
                        "speedup",
                        "reason",
                        "error",
                    )
                }
            ),
            flush=True,
        )
        del models, data
        if "opts" in locals():
            del opts
        gc.collect()
        torch.cuda.empty_cache()
    if any(r["status"] in ("failed", "rejected") for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    with torch.autograd.set_multithreading_enabled(False):
        main()
