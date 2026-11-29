#!/usr/bin/env python3
"""Run the native/optimized training grid and strict 101-update validation.

Example (select a GPU with CUDA_VISIBLE_DEVICES):
  python benchmarks/profile_library_training.py --native-root /path/to/qualcomm-gatr \
      --out results/training --memory-budget-gb 48

No application files or experiments are edited. BF16 uses autocast with FP32
master parameters/Adam states. Unsupported local BF16 is explicitly deferred.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FEATURES = "attention,routing,norm,norm_fused,views,select,attention_strides,pack_shared_heads,gp_backward,join_backward,inactive_grade"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--profiles", nargs="+", choices=("streaming", "cached"), default=["streaming", "cached"]
    )
    p.add_argument(
        "--dtypes", nargs="+", choices=("float32", "bfloat16"), default=["float32", "bfloat16"]
    )
    p.add_argument("--tokens", nargs="+", type=int, default=[500, 1000, 5000, 10000])
    p.add_argument("--widths", nargs="+", type=int, default=[8, 16, 32])
    p.add_argument("--architecture", choices=("gatr", "abgatr"), default="gatr")
    p.add_argument(
        "--library-mlp-graphs",
        action="store_true",
        help="Opt in to guarded sparse-PGA MLP graphs; adds persistent memory on SM75",
    )
    p.add_argument(
        "--native-order-pga-adjoint",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use validated Native-order PGA adjoints with --library-mlp-graphs; disable for the preceding guard path",
    )
    p.add_argument(
        "--sliced-pga-forward",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable validated sparse Native-order PGA forward with --library-mlp-graphs; unsupported shapes use Native",
    )
    p.add_argument(
        "--native-order-eager-pga",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable validated Native-order eager PGA backward with --library-mlp-graphs",
    )
    p.add_argument("--stress-tokens", nargs="+", type=int, default=[5000])
    p.add_argument("--repeats", type=int, default=31)
    p.add_argument("--stress-updates", type=int, default=101)
    p.add_argument("--memory-budget-gb", type=float, default=48)
    p.add_argument("--cache-reserve-mb", type=int, default=8192)
    p.add_argument(
        "--cache-graph-fraction",
        type=float,
        default=float(os.environ.get("GATR_COMPENSATED_CACHE_GRAPH_FRACTION", 1 / 12)),
        help="Maximum probability cache per call as a device-memory fraction with MLP graphs; 0 disables this cap",
    )
    p.add_argument(
        "--application-root", type=Path, help="Also benchmark the existing AB-GATr at 5k/16/64"
    )
    p.add_argument("--application-runtime-optimizations", action="store_true")
    p.add_argument("--application-cuda-graphs", action="store_true")
    p.add_argument(
        "--cache-probabilities",
        action=argparse.BooleanOptionalAction,
        default=os.environ.get("GATR_COMPENSATED_CACHE", "1") == "1",
        help="Enable probability caching by default; use --no-cache-probabilities for recomputation",
    )
    p.add_argument(
        "--experimental-ampere",
        action="store_true",
        help="Opt in to compile-tested compensated FP32 kernels on SM80/86; all precision gates still apply",
    )
    p.add_argument(
        "--trace", action="store_true", help="Collect diagnostic traces after timed samples"
    )
    a = p.parse_args()
    if a.architecture == "abgatr" and a.application_root is None:
        p.error("--architecture abgatr requires --application-root")
    if a.stress_updates < 4 or a.repeats < 1 or a.memory_budget_gb <= 0:
        p.error("Require stress-updates >= 4, repeats >= 1 and a positive memory budget")
    if not 0 <= a.cache_graph_fraction <= 1:
        p.error("Require cache-graph-fraction between 0 and 1")
    a.out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    for key in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "TORCHINDUCTOR_COMPILE_THREADS",
    ):
        env[key] = "1"
    env.update(
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        PYTHONDONTWRITEBYTECODE="1",
        GATR_COMPENSATED_CACHE="1" if a.cache_probabilities else "0",
        GATR_COMPENSATED_WORD_ONLY="1",
        GATR_COMPENSATED_REUSE_CACHE="1",
        GATR_COMPENSATED_RANGE_POLICY="signal_budget",
        GATR_COMPENSATED_FUSE_SCORE_ADJOINT="1",
        GATR_COMPENSATED_CACHE_RESERVE_MB=str(a.cache_reserve_mb),
        GATR_COMPENSATED_CACHE_GRAPH_FRACTION=str(a.cache_graph_fraction),
        GATR_COMPENSATED_MEMORY_BUDGET_MB=str(int(a.memory_budget_gb * 1024)),
    )
    if a.experimental_ampere:
        env["GATR_COMPENSATED_EXPERIMENTAL_AMPERE"] = "1"
    # Query CUDA in an ephemeral child, so the orchestrator holds no GPU context
    # or device memory during the benchmark workers.
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json,torch; print(json.dumps(dict(gpu=torch.cuda.get_device_name(),capability=torch.cuda.get_device_capability(),bytes=torch.cuda.get_device_properties(0).total_memory,bf16_hardware=torch.cuda.is_bf16_supported(including_emulation=False),torch=torch.__version__)))",
        ],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    hardware = json.loads(probe.stdout.strip().splitlines()[-1])
    (a.out / "hardware.json").write_text(json.dumps(hardware, indent=2) + "\n")
    records = []

    def run(profile, dtype, scope, tokens, widths, repeats, checkpoint=False, variants=1):
        destination = a.out / profile / dtype / scope
        destination.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable,
            str(ROOT / "benchmarks/benchmark_library_network.py"),
            "--native-root",
            str(a.native_root.resolve()),
            "--out",
            str(destination),
            "--tokens",
            *map(str, tokens),
            "--widths",
            *map(str, widths),
            "--backends",
            "compensated_backward",
            "--features",
            FEATURES
            + (
                (
                    ",mlp_graph,mlp_graph_sparse"
                    + (",pga_native_order" if a.native_order_pga_adjoint else "")
                    + (",pga_sliced_forward" if a.sliced_pga_forward else "")
                    + (",pga_native_order_eager" if a.native_order_eager_pga else "")
                )
                if a.library_mlp_graphs
                else ""
            ),
            "--dtype",
            dtype,
            "--repeats",
            str(repeats),
            "--warmup",
            "3",
            "--no-input-gradients",
            "--data-variants",
            str(variants),
            "--tensor-archive-root",
            str(a.out.resolve() / "validation-arrays"),
        ]
        command.append("--adaptive-cache-reserve")
        if checkpoint:
            command.append("--checkpoint-blocks")
        if a.trace:
            command.append("--trace")
        if scope == "abgatr" or a.architecture == "abgatr":
            command += [
                "--architecture",
                "abgatr",
                "--application-root",
                str(a.application_root.resolve()),
            ]
            if a.application_runtime_optimizations:
                command.append("--application-runtime-optimizations")
            if a.application_cuda_graphs:
                command.append("--application-cuda-graphs")
        configuration = {**env, "GATR_COMPENSATED_FORWARD": profile}
        (destination / "command.json").write_text(json.dumps(command, indent=2) + "\n")
        with (destination / "orchestrator.log").open("w") as log:
            done = subprocess.run(command, env=configuration, stdout=log, stderr=subprocess.STDOUT)
        path = destination / "results.json"
        rows = (
            json.loads(path.read_text())
            if path.exists()
            else [dict(status="failed", returncode=done.returncode)]
        )
        for row in rows:
            records.append(
                dict(
                    profile=profile,
                    dtype=dtype,
                    scope=scope,
                    checkpoint=checkpoint,
                    result_directory=str(destination.resolve()),
                    **row,
                )
            )
        (a.out / "all-results.json").write_text(json.dumps(records, indent=2) + "\n")
        return rows

    failed = False
    for dtype in a.dtypes:
        if dtype == "bfloat16" and not hardware["bf16_hardware"]:
            for profile in a.profiles:
                records.extend(
                    dict(
                        profile=profile,
                        dtype=dtype,
                        scope="grid",
                        n=n,
                        width=w,
                        status="deferred_ampere",
                        reason="Native BF16 attention needs an Ampere-or-newer GPU; no accepted gain",
                    )
                    for n in a.tokens
                    for w in a.widths
                )
            continue
        for profile in a.profiles:
            print(f"{profile}/{dtype}: grid", flush=True)
            rows = run(profile, dtype, "grid", a.tokens, a.widths, a.repeats)
            # Retry capacity failures with identical checkpointing on both sides.
            oom = set()
            for row in rows:
                if row.get("status") == "failed" and row.get("log"):
                    message = Path(row["log"]).read_text()
                    if "out of memory" in message.lower() or "OutOfMemoryError" in message:
                        oom.add((row["n"], row["width"]))
            for n, w in sorted(oom):
                run(profile, dtype, f"checkpoint-{n}-{w}", [n], [w], a.repeats, checkpoint=True)
            for n in a.tokens:
                for w in a.widths:
                    fitting = [
                        r
                        for r in records
                        if r.get("profile") == profile
                        and r.get("dtype") == dtype
                        and r.get("n") == n
                        and r.get("width") == w
                        and r.get("scope") != "abgatr"
                    ]
                    if not any(
                        r.get("status") == "measured" and r.get("precision_passed") for r in fitting
                    ):
                        failed = True
            print(f"{profile}/{dtype}: {a.stress_updates} changing-input updates", flush=True)
            stress = run(
                profile,
                dtype,
                "changing-input-stress",
                a.stress_tokens,
                [16],
                a.stress_updates - 3,
                variants=3,
            )
            failed |= any(
                r.get("status") != "measured" or not r.get("precision_passed") for r in stress
            )
            if a.application_root and a.architecture != "abgatr":
                application = run(profile, dtype, "abgatr", [5000], [16], a.repeats)
                failed |= any(
                    r.get("status") != "measured" or not r.get("precision_passed")
                    for r in application
                )
    (a.out / "all-results.json").write_text(json.dumps(records, indent=2) + "\n")
    print(
        f"Results: {a.out.resolve()}; precision {'FAILED' if failed else 'passed for measured cases'}",
        flush=True,
    )
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
