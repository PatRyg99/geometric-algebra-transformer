#!/usr/bin/env python3
"""Reproduce regular AB-GATr training speedups and peak VRAM in isolated workers.

Example, from the optimized GATr checkout:
  CUDA_VISIBLE_DEVICES=0 python benchmarks/benchmark_abgatr_reproducibility.py \
    --native-root /path/to/pristine-gatr --application-root /path/to/VASCUL-AID \
    --out /path/to/results

Defaults: FP32, 1k/5k/10k/15k anchors PER POOL, 8/32, 16/64, 32/128 MV/scalar,
three warmups and 15 measured Adam updates. Both implementations use the same
regular AB-GATr, runtime optimizations, CUDA graphs, checkpoint and prepared
synthetic inputs. Loading, anchor selection and radius-graph construction are
outside the timer. Probability caching defaults on and can be disabled.
"""

import argparse
import csv
import hashlib
import html
import json
import math
import os
import random
import shlex
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NATIVE_COMMIT = "6afc26f26b8fcf51136ae8c1d264a36e14b6e497"
APPLICATION_DIRS = ("src/vascul_aid/models", "src/vascul_aid/utils", "src/vascul_aid/data")
FEATURES = (
    "attention,routing,norm,norm_fused,views,select,attention_strides,pack_shared_heads,"
    "gp_backward,join_backward,inactive_grade,mlp_graph,mlp_graph_sparse,pga_native_order,"
    "pga_sliced_forward,pga_native_order_eager,attention_graph,pga_guarded_forward"
)


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def revision(root):
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True
    )
    return result.stdout.strip() if result.returncode == 0 else None


def source_hash(root, directories):
    files = {}
    for directory in directories:
        for path in sorted((root / directory).rglob("*")):
            if path.is_file() and path.suffix in (".py", ".pt", ".cu", ".cuh"):
                files[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(
        sha256=hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(), files=files
    )


def environment(args):
    # Explicit presets prevent an inherited experimental GATR_* setting from
    # silently changing the comparison. CUDA_VISIBLE_DEVICES is preserved.
    env = {key: value for key, value in os.environ.items() if not key.startswith("GATR_")}
    env.pop("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", None)
    for name in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "TORCHINDUCTOR_COMPILE_THREADS",
    ):
        env[name] = "1"
    env.update(
        PYTHONDONTWRITEBYTECODE="1",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        GATR_COMPENSATED_CACHE="1" if args.cache_probabilities else "0",
        GATR_COMPENSATED_WORD_ONLY="1",
        GATR_COMPENSATED_REUSE_CACHE="1",
        GATR_COMPENSATED_RANGE_POLICY="signal_budget",
        GATR_COMPENSATED_FORWARD="cached",
        GATR_COMPENSATED_FUSE_SCORE_ADJOINT="1",
        GATR_COMPENSATED_MEMORY_BUDGET_MB=str(round(args.memory_budget_gb * 1024)),
        GATR_COMPENSATED_CACHE_GRAPH_FRACTION=str(args.cache_graph_fraction),
        GATR_ATTENTION_GRAPH_MODE=getattr(args, "attention_graph_mode", "auto"),
    )
    if args.experimental_ampere:
        env["GATR_COMPENSATED_EXPERIMENTAL_AMPERE"] = "1"
    if getattr(args, "experimental_hopper", False):
        env["GATR_COMPENSATED_EXPERIMENTAL_HOPPER"] = "1"
    if getattr(args, "experimental_portable", False):
        env["GATR_PORTABLE_RUNTIME_EXPERIMENT"] = "1"
        env["GATR_COMPENSATED_EXPERIMENTAL_AMPERE"] = "1"
        env["GATR_COMPENSATED_EXPERIMENTAL_HOPPER"] = "1"
    return env


def gpu_info(env):
    code = """
import importlib.metadata as m, json, torch, sys, subprocess
if not torch.cuda.is_available(): raise SystemExit('A CUDA GPU is required')
sys.path.insert(0, sys.argv[1])
from gatr.primitives import _compensated_attention as comp
from gatr.utils import fused_cuda
p=torch.cuda.get_device_properties(0)
versions={}
for name in ('triton','xformers','nvidia-cublas-cu12','lab-gatr','pytorch-lightning','torch-geometric',
             'torch-scatter','torch-cluster','dgl','einops','opt-einsum','numpy','matplotlib'):
    try: versions[name]=m.version(name)
    except m.PackageNotFoundError: versions[name]=None
try: driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).splitlines()[0]
except (OSError,subprocess.SubprocessError): driver=None
print(json.dumps(dict(name=p.name,capability=[p.major,p.minor],total_bytes=p.total_memory,
    uuid=str(getattr(p,'uuid','unknown')),torch=torch.__version__,cuda=torch.version.cuda,
    python=sys.version,driver=driver,cudnn=torch.backends.cudnn.version(),
    compensated_attention_eligible=comp._supported(torch.device('cuda')),
    fused_cuda_eligible=(fused_cuda._supported(torch.device('cuda')) or fused_cuda._portable_cuda_supported(torch.device('cuda'))),
    bf16_hardware=torch.cuda.is_bf16_supported(including_emulation=False),versions=versions)))
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(ROOT)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(result.stdout.strip().splitlines()[-1])


def dispatch_messages(gpu, dtype, experimental_ampere, experimental_hopper=False):
    """Describe actual gates, without treating eligibility as numerical validation."""
    messages = []
    if dtype != "float32":
        messages.append("BF16 uses native attention; compensated FP32 kernels are inactive.")
    elif gpu.get("compensated_attention_eligible"):
        messages.append(
            "Compensated FP32 attention is eligible; shape/range/memory guards still apply."
        )
        if tuple(gpu["capability"]) == (9, 0):
            messages.append(
                "Experimental SM90 path: scoped H100 validation exists; this configuration must pass every precision check."
            )
    else:
        capability = tuple(gpu["capability"])
        if capability == (9, 0):
            reason = (
                "SM90 (Hopper) is excluded, including with --experimental-ampere; "
                "use --experimental-hopper for unvalidated hardware testing"
                if not experimental_hopper
                else "experimental SM90 requires the pinned Torch 2.5.1/Triton 3.1.0 stack"
            )
        elif capability in ((8, 0), (8, 6), (8, 9)) and not experimental_ampere:
            reason = "SM80/86/89 requires --experimental-ampere or --experimental-portable and the pinned software stack"
        else:
            reason = "device or software version is outside the supported kernel gates"
        messages.append(f"Native attention fallback: {reason}.")
    if not gpu.get("fused_cuda_eligible"):
        messages.append("SM75 fused kernels and library MLP CUDA graphs are inactive.")
    return messages


def matched_attempts(run_pair, policy):
    """An OOM in either arm invalidates the whole attempt, including its timings."""
    options = [False, True] if policy == "auto" else [policy == "always"]
    for checkpointed in options:
        result = run_pair(checkpointed)
        if result["status"] != "oom" or checkpointed == options[-1]:
            return result
    raise AssertionError("No checkpoint policy attempted")


def summarize(pairs, tokens, width, args):
    if any(not result.get("timing_valid", True) for pair in pairs for result in pair):
        raise ValueError("Mask-audited runs are validation only; their timings cannot be speedups")
    native = [sample for a, _ in pairs for sample in a["samples"]]
    optimized = [sample for _, b in pairs for sample in b["samples"]]
    a = [sample["wall_ms"] for sample in native]
    b = [sample["wall_ms"] for sample in optimized]
    rng = random.Random(6017)
    boot = sorted(
        statistics.median(rng.choices(a, k=len(a))) / statistics.median(rng.choices(b, k=len(b)))
        for _ in range(2000)
    )
    row = dict(
        tokens=tokens,
        mv_channels=width,
        scalar_channels=4 * width,
        dtype=args.dtype,
        dropout=getattr(args, "dropout", 0.0),
        status="measured",
        precision_passed=True,
        cache_probabilities=args.cache_probabilities,
        checkpointed=pairs[0][0]["checkpoint_blocks"],
        trials=len(pairs),
        measured_steps=len(a),
        native_median_ms=statistics.median(a),
        optimized_median_ms=statistics.median(b),
        median_speedup=statistics.median(a) / statistics.median(b),
        mean_speedup=statistics.mean(a) / statistics.mean(b),
        native_mean_ms=statistics.mean(a),
        optimized_mean_ms=statistics.mean(b),
        median_ci95=[boot[50], boot[1949]],
    )
    for label, index in (("native", 0), ("optimized", 1)):
        row[label + "_peak_allocated_gib"] = max(p[index]["peak_bytes"] for p in pairs) / 1024**3
        row[label + "_peak_reserved_gib"] = (
            max(p[index]["peak_reserved_bytes"] for p in pairs) / 1024**3
        )
        for phase in ("forward_ms", "backward_ms", "optimizer_ms"):
            row[label + "_" + phase] = statistics.median(
                sample[phase] for pair in pairs for sample in pair[index]["samples"]
            )
    row["optimized_stack_supported"] = all(
        p[1].get("runtime_stack_supported", False) for p in pairs
    )
    row["optimized_probability_cache_active"] = any(
        p[1].get("compensated_cache_active", False) for p in pairs
    )
    # Observed calls include validation, warmup and checkpoint recomputation.
    # They are not timed-step counts or time fractions.
    for label, keys in (
        (
            "optimized_attention_forward_calls",
            ("cached_forward", "streaming_forward", "centered_streaming_forward"),
        ),
        ("optimized_attention_backward_calls", ("compensated_backward",)),
        ("optimized_native_platform_calls", ("native_platform",)),
        ("optimized_native_workspace_calls", ("native_workspace",)),
    ):
        row[label] = sum(
            p[1].get("runtime_statistics", {}).get("compensated", {}).get(key, 0)
            for p in pairs
            for key in keys
        )
    row["optimized_library_graph_records"] = sum(
        p[1].get("library_graph_statistics", {}).get("captured_records", 0) for p in pairs
    )
    row["optimized_library_block_graph_records"] = sum(
        p[1].get("library_block_graph_statistics", {}).get("captured_records", 0) for p in pairs
    )
    row["optimized_total_library_graph_records"] = (
        row["optimized_library_graph_records"] + row["optimized_library_block_graph_records"]
    )
    return row


def candidate_reserve_mb(args, native_peak):
    """Keep the explicit reserve reproducible when Native peak growth is disabled."""
    return (
        max(args.cache_reserve_mb, math.ceil(native_peak * 1.1 / 1024**2))
        if getattr(args, "adaptive_cache_reserve", True)
        else args.cache_reserve_mb
    )


def run_case(args, env, tokens, width):
    import torch
    from benchmark_library_network import compare

    torch.set_num_threads(1)

    def attempt(checkpointed):
        pairs = []
        features = FEATURES.split(",")
        if not getattr(args, "geometric_attention_graphs", True):
            features.remove("attention_graph")
        if getattr(args, "active_grade_dropout", False):
            features.append("active_grade")
        for trial in range(args.trials):
            data = []
            native_peak = 0
            for side in ("native", "candidate"):
                out = (
                    args.out
                    / "cells"
                    / f"{tokens}-{width}"
                    / ("checkpointed" if checkpointed else "direct")
                    / f"trial-{trial}"
                    / side
                )
                out.mkdir(parents=True, exist_ok=True)
                command = [
                    sys.executable,
                    str(ROOT / "benchmarks/benchmark_library_network.py"),
                    "--worker",
                    side,
                    "--native-root",
                    str(args.native_root),
                    "--out",
                    str(out),
                    "--checkpoint",
                    str(args.out / "checkpoints" / f"{width}.pt"),
                    "--backend",
                    "compensated_backward",
                    "--features",
                    ",".join(features),
                    "--architecture",
                    "abgatr",
                    "--application-root",
                    str(args.application_root),
                    "--n",
                    str(tokens),
                    "--width",
                    str(width),
                    "--dtype",
                    args.dtype,
                    "--seed",
                    str(getattr(args, "seed", 6119)),
                    "--repeats",
                    str(args.repeats),
                    "--warmup",
                    str(args.warmup),
                    "--data-variants",
                    str(args.data_variants),
                    "--no-input-gradients",
                    "--tensor-archive-root",
                    str(args.out / "validation-arrays" / f"{tokens}-{width}"),
                    "--cache-probabilities"
                    if args.cache_probabilities
                    else "--no-cache-probabilities",
                ]
                if args.application_runtime_optimizations:
                    command.append("--application-runtime-optimizations")
                if args.application_cuda_graphs:
                    command.append("--application-cuda-graphs")
                command += ["--dropout", str(getattr(args, "dropout", 0.0))]
                if getattr(args, "deterministic", None) is not None:
                    command.append(
                        "--deterministic" if args.deterministic else "--no-deterministic"
                    )
                if getattr(args, "library_block_graphs", False):
                    command.append("--library-block-graphs")
                if getattr(args, "stochastic_block_graphs", False):
                    command.append("--stochastic-block-graphs")
                if getattr(args, "early_guards", False):
                    command.append("--early-guards")
                if checkpointed:
                    command.append("--checkpoint-blocks")
                if getattr(args, "trace", False):
                    command.append("--trace")
                child_env = dict(
                    env,
                    GATR_COMPENSATED_CACHE_RESERVE_MB=str(candidate_reserve_mb(args, native_peak)),
                )
                save_json(out / "command.json", command)
                print(
                    f"  {side}: {tokens:,} anchors, {width}/{4*width}, checkpoint={checkpointed}, trial={trial+1}",
                    flush=True,
                )
                with (out / "run.log").open("w") as log:
                    done = subprocess.run(
                        command, env=child_env, stdout=log, stderr=subprocess.STDOUT
                    )
                if done.returncode:
                    message = (out / "run.log").read_text(errors="replace")
                    oom = "out of memory" in message.lower() or "OutOfMemoryError" in message
                    return dict(
                        status="oom" if oom else "error",
                        reason=message[-3000:],
                        log=str(out / "run.log"),
                        checkpointed=checkpointed,
                    )
                result = json.loads((out / "result.json").read_text())
                expected_root = args.native_root if side == "native" else ROOT
                assert (
                    Path(result["actual_import"]).resolve().is_relative_to(expected_root.resolve())
                )
                assert result["tokens"] == tokens and result["width"] == width
                assert result["scalars"] == width * 4 and result["dtype"] == args.dtype
                assert (
                    result["application_runtime_optimizations"]
                    == args.application_runtime_optimizations
                )
                assert result["application_cuda_graphs"] == args.application_cuda_graphs
                assert result["checkpoint_blocks"] == checkpointed
                assert result["highest"] and not result["tf32"]
                assert len(result["samples"]) == args.repeats
                data.append(result)
                if side == "native":
                    native_peak = result["peak_bytes"]
            assert data[0]["parameters"] == data[1]["parameters"]
            assert data[0]["application_fixture"] == data[1]["application_fixture"]
            checks = compare(
                torch.load(data[0]["validation_archive"], weights_only=True, map_location="cpu"),
                torch.load(data[1]["validation_archive"], weights_only=True, map_location="cpu"),
            )
            save_json(out / "precision.json", checks)
            if not all(check["passed"] for check in checks):
                return dict(
                    status="precision_failed",
                    checkpointed=checkpointed,
                    log=str(out / "precision.json"),
                    reason="Native pointwise output/gradient/checkpoint/Adam tolerance failed",
                )
            pairs.append(data)
        return summarize(pairs, tokens, width, args)

    row = matched_attempts(attempt, args.checkpoint)
    return dict(
        tokens=tokens,
        mv_channels=width,
        scalar_channels=4 * width,
        **{
            key: value
            for key, value in row.items()
            if key not in ("tokens", "mv_channels", "scalar_channels")
        },
    )


def render(out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    records = json.loads((out / "results.json").read_text())
    manifest = json.loads((out / "experiment.json").read_text())
    settings, gpu = manifest["settings"], manifest["gpu"]
    fields = sorted({key for row in records for key in row if key not in ("reason", "median_ci95")})
    with (out / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    figure, axis = plt.subplots(figsize=(9, 5))
    tokens = settings["tokens"]
    for index, width in enumerate(settings["widths"]):
        rows = {r["tokens"]: r for r in records if r["mv_channels"] == width}
        good = lambda n: rows.get(n, {}).get("status") == "measured"
        values = [rows[n]["median_speedup"] if good(n) else float("nan") for n in tokens]
        (line,) = axis.plot(tokens, values, marker="o", label=f"{width} MV / {4*width} scalar")
        for n in tokens:
            if good(n) and rows[n]["checkpointed"]:
                axis.plot(n, rows[n]["median_speedup"], marker="*", ms=13, color=line.get_color())
            elif not good(n):
                axis.text(
                    n,
                    0.98 - index * 0.06,
                    f"{width}/{4*width}: {rows.get(n,{}).get('status','pending')}",
                    transform=axis.get_xaxis_transform(),
                    ha="right",
                    fontsize=8,
                )
    axis.axhline(1, color="gray", lw=0.8)
    axis.axhline(4, color="gray", ls="--", lw=0.8)
    axis.set(
        xticks=tokens,
        xticklabels=[f"{n/1000:g}k" for n in tokens],
        xlabel="Anchors per geometry/domain pool",
        ylabel="Native median / optimized median training step",
        title=f"AB-GATr {settings['dtype']}, dropout={settings.get('dropout', 0.0):g} — {gpu['name']}",
    )
    axis.legend(loc="best")
    axis.grid(alpha=0.15)
    figure.text(
        0.5,
        0.015,
        "★ checkpointing on BOTH sides; gaps are failed/OOM cases. Cache admission is bounded.",
        ha="center",
        fontsize=9,
    )
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    figure.savefig(out / "median-speedup.png", dpi=180)
    figure.savefig(out / "median-speedup.svg")
    plt.close(figure)
    figure, axes = plt.subplots(
        1,
        len(settings["widths"]),
        figsize=(5 * len(settings["widths"]), 4.5),
        squeeze=False,
        sharey=True,
    )
    for axis, width in zip(axes[0], settings["widths"]):
        rows = {r["tokens"]: r for r in records if r["mv_channels"] == width}
        for side, color in (("native", "#777777"), ("optimized", "#2364aa")):
            for memory, style in (("allocated", "-"), ("reserved", "--")):
                values = [
                    rows[n][side + "_peak_" + memory + "_gib"]
                    if rows.get(n, {}).get("status") == "measured"
                    else float("nan")
                    for n in tokens
                ]
                axis.plot(tokens, values, style, marker="o", color=color, label=f"{side} {memory}")
                for n, value in zip(tokens, values):
                    if rows.get(n, {}).get("status") == "measured" and rows[n]["checkpointed"]:
                        axis.plot(n, value, marker="*", ms=11, color=color)
        axis.axhline(gpu["total_bytes"] / 1024**3, color="#b24a24", ls=":", label="GPU capacity")
        axis.set(
            xticks=tokens,
            xticklabels=[f"{n/1000:g}k" for n in tokens],
            xlabel="Anchors per pool",
            title=f"{width} MV / {4*width} scalar",
            ylim=(0, None),
        )
        axis.legend(fontsize=8)
        axis.grid(alpha=0.15)
    axes[0][0].set_ylabel("Peak PyTorch VRAM (GiB)")
    figure.text(
        0.5,
        0.01,
        "★ checkpointed on BOTH sides. Timed PyTorch peaks after warmup; CUDA context and external allocations excluded.",
        ha="center",
        fontsize=9,
    )
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    figure.savefig(out / "peak-vram.png", dpi=180)
    figure.savefig(out / "peak-vram.svg")
    plt.close(figure)
    for path in out.glob("*.svg"):
        path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    columns = (
        "tokens",
        "mv_channels",
        "scalar_channels",
        "dropout",
        "status",
        "checkpointed",
        "native_median_ms",
        "optimized_median_ms",
        "median_speedup",
        "mean_speedup",
        "native_peak_allocated_gib",
        "optimized_peak_allocated_gib",
        "native_peak_reserved_gib",
        "optimized_peak_reserved_gib",
        "optimized_stack_supported",
        "optimized_attention_forward_calls",
        "optimized_attention_backward_calls",
        "optimized_library_graph_records",
    )

    def cell(value):
        return f"{value:.3f}" if isinstance(value, float) else str(value)

    table = (
        "<table><tr>"
        + "".join(f"<th>{name}</th>" for name in columns)
        + "</tr>"
        + "".join(
            "<tr>"
            + "".join("<td>" + html.escape(cell(row.get(name, "—"))) + "</td>" for name in columns)
            + "</tr>"
            for row in records
        )
        + "</table>"
    )
    measured = [row for row in records if row.get("status") == "measured"]
    unsupported = sum(row.get("optimized_stack_supported") is False for row in measured)
    backend_note = (
        f"<p><strong>Custom attention unavailable in {unsupported}/{len(measured)} measured cases. "
        "These cases measure the native hardware/software fallback, not the custom attention kernels. "
        "The --experimental-portable flag admits SM80/86/89/90 on the pinned software stack; admission is not a numerical qualification.</strong></p>"
        if unsupported
        else ""
    )
    (out / "report.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>AB-GATr reproducibility</title><style>body{font:16px system-ui;margin:30px}img{max-width:100%}table{border-collapse:collapse;font-size:12px;display:block;overflow:auto}th,td{padding:7px;border:1px solid #ddd}</style>'
        + backend_note
        + f"<h1>AB-GATr reproducibility — {html.escape(gpu['name'])}</h1><p>Regular AB-GATr; prepared synthetic inputs; zero extra queries; scalar channels = 4× MV. Timings include zero_grad, forward, losses, backward and Adam. Data loading, anchor selection, radius-graph construction and compilation/capture warmup are excluded. Both arms use identical runtime/graph settings. Only precision-passing cases are plotted. Pointwise output, gradient and final checkpoint/Adam checks use PyTorch dtype defaults. This sweep checks initial/final states; it does not compare every optimizer update.</p><p>Cache requested: {settings['cache_probabilities']}. Intervals in JSON are within-run unpaired bootstraps, not cross-machine uncertainty. Checkpointing is matched on both sides and marked with a star.</p><img src='median-speedup.svg'><img src='peak-vram.svg'>"
        + table
        + "<p>Observed custom-kernel calls include warmup, validation and checkpoint recomputation; they are not fractions of measured time. A precision-passing native fallback does not validate the custom kernels on that GPU.</p>"
        + "<p><a href='summary.csv'>CSV</a> · <a href='results.json'>JSON</a> · <a href='experiment.json'>Hardware, versions, source fingerprints and settings</a></p>"
    )


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--native-root", type=Path)
    p.add_argument("--application-root", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tokens", type=int, nargs="+", default=[1000, 5000, 10000, 15000])
    p.add_argument("--widths", type=int, nargs="+", default=[8, 16, 32])
    p.add_argument("--repeats", type=int, default=15)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--trials", type=int, default=1)
    p.add_argument("--data-variants", type=int, default=1)
    p.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    p.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use the same explicit deterministic-algorithm setting in Native and optimized workers",
    )
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=6119)
    p.add_argument(
        "--active-grade-dropout",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Apply native random grade masks with the optional fused deterministic kernel",
    )
    p.add_argument("--cache-probabilities", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--geometric-attention-graphs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Bounded library capture of attention assembly; hardware policy selects the path",
    )
    p.add_argument(
        "--attention-graph-mode",
        choices=("auto", "native", "centered", "off"),
        default="auto",
        help="Automatic attention assembly strategy; record actual dispatch in worker logs",
    )
    p.add_argument(
        "--application-runtime-optimizations", action=argparse.BooleanOptionalAction, default=True
    )
    p.add_argument("--application-cuda-graphs", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--library-block-graphs",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Optional library replay with bounded shared storage and dropout-aware partitioning",
    )
    p.add_argument(
        "--early-guards", action="store_true", help="Opt into mapped-host module replay guards"
    )
    p.add_argument(
        "--stochastic-block-graphs",
        action="store_true",
        help="Capture whole stochastic blocks with saved native RNG states",
    )
    p.add_argument("--checkpoint", choices=("auto", "always", "never"), default="auto")
    p.add_argument("--experimental-ampere", action="store_true")
    p.add_argument(
        "--experimental-portable",
        action="store_true",
        help="Opt in to portable SM80/86/89/90 paths; A40/L40 require runtime qualification",
    )
    p.add_argument(
        "--experimental-hopper",
        action="store_true",
        help="Opt in to unvalidated SM90 compensated FP32 attention; independent of the SM80/86 flag",
    )
    p.add_argument(
        "--trace",
        action="store_true",
        help="Record diagnostic CPU/CUDA traces after timed samples in both arms",
    )
    p.add_argument(
        "--require-custom-attention",
        action="store_true",
        help="Refuse platform/dtype fallback comparisons; per-call shape/range/memory guards still apply",
    )
    p.add_argument("--memory-budget-gb", type=float, default=48)
    p.add_argument("--cache-reserve-mb", type=int, default=8192)
    p.add_argument(
        "--adaptive-cache-reserve",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Raise the reserve to 110 percent of Native peak allocation; off honors --cache-reserve-mb exactly",
    )
    p.add_argument("--cache-graph-fraction", type=float, default=1 / 12)
    p.add_argument(
        "--cpu-cores", help="Optional comma-separated CPU affinity; default inherits the launcher"
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args()
    args.out = args.out.resolve()
    if args.plot_only:
        render(args.out)
        return 0
    if not args.native_root or not args.application_root:
        p.error("--native-root and --application-root are required")
    if (
        min(args.tokens + args.widths + [args.repeats, args.trials, args.data_variants]) < 1
        or args.warmup < 0
        or args.memory_budget_gb <= 0
        or not 0 <= args.cache_graph_fraction <= 1
        or not 0 <= args.dropout < 1
    ):
        p.error(
            "Require positive sizes/counts/budget, nonnegative warmup and cache-graph-fraction in [0,1]"
        )
    args.native_root = args.native_root.resolve()
    args.application_root = args.application_root.resolve()
    if args.native_root == ROOT or not (args.native_root / "gatr").is_dir():
        p.error("--native-root must name a separate pristine GATr checkout")
    if revision(args.native_root) != NATIVE_COMMIT:
        p.error(f"Native checkout must be pinned to {NATIVE_COMMIT}")
    dirty = subprocess.check_output(
        ["git", "-C", str(args.native_root), "status", "--porcelain"], text=True
    )
    if dirty:
        p.error("Native checkout must be clean")
    if not (args.application_root / "src/vascul_aid/models/architectures/abgatr.py").exists():
        p.error("--application-root must contain the existing VASCUL-AID AB-GATr implementation")
    if any(
        args.out.is_relative_to(root / directory)
        for root in (ROOT, args.native_root)
        for directory in ("gatr", "benchmarks", "tests")
    ) or args.out.is_relative_to(args.application_root / "src"):
        p.error("Choose an output directory outside implementation/benchmark source directories")
    if args.cpu_cores:
        os.sched_setaffinity(0, {int(v) for v in args.cpu_cores.split(",")})
    env = environment(args)
    gpu = gpu_info(env)
    print(
        f"GPU: {gpu['name']} | SM{''.join(map(str,gpu['capability']))} | {gpu['total_bytes']/1024**3:.2f} GiB | PyTorch {gpu['torch']} | CUDA {gpu['cuda']}",
        flush=True,
    )
    if args.dtype == "bfloat16" and not gpu["bf16_hardware"]:
        p.error("Native BF16 attention needs Ampere-or-newer hardware")
    for message in dispatch_messages(
        gpu, args.dtype, args.experimental_ampere, args.experimental_hopper
    ):
        print(message, flush=True)
    if args.require_custom_attention and (
        args.dtype != "float32" or not gpu["compensated_attention_eligible"]
    ):
        p.error(
            "--require-custom-attention: custom FP32 attention is unavailable on this device/stack"
        )
    settings = {
        key: value for key, value in vars(args).items() if key not in ("out", "resume", "plot_only")
    }
    settings = {
        key: str(value) if isinstance(value, Path) else value for key, value in settings.items()
    }
    manifest = dict(
        gpu=gpu,
        settings=settings,
        optimized_revision=revision(ROOT),
        native_revision=revision(args.native_root),
        application_revision=revision(args.application_root),
        cpu_affinity=sorted(os.sched_getaffinity(0)),
        cuda_visible_devices=env.get("CUDA_VISIBLE_DEVICES"),
        optimized_source=source_hash(ROOT, ("gatr", "benchmarks")),
        native_source=source_hash(args.native_root, ("gatr",)),
        application_source=source_hash(args.application_root, APPLICATION_DIRS),
    )
    manifest_path = args.out / "experiment.json"
    if manifest_path.exists():
        if not args.resume:
            p.error("Output already contains an experiment; choose a new --out or use --resume")
        if json.loads(manifest_path.read_text()) != manifest:
            p.error("Resume refused: source, hardware, affinity or settings changed")
    else:
        save_json(manifest_path, manifest)
    save_json(args.out / "launch.json", sys.argv)
    (args.out / "launch.txt").write_text(shlex.join([sys.executable, *sys.argv]) + "\n")
    rows = (
        json.loads((args.out / "results.json").read_text())
        if args.resume and (args.out / "results.json").exists()
        else []
    )
    for tokens in args.tokens:
        for width in args.widths:
            if any(
                r["tokens"] == tokens and r["mv_channels"] == width and r["status"] == "measured"
                for r in rows
            ):
                continue
            try:
                row = run_case(args, env, tokens, width)
            except Exception as error:
                row = dict(
                    tokens=tokens,
                    mv_channels=width,
                    scalar_channels=4 * width,
                    status="error",
                    reason=repr(error),
                )
            rows = [r for r in rows if (r["tokens"], r["mv_channels"]) != (tokens, width)]
            rows.append(row)
            save_json(args.out / "results.json", rows)
            print(json.dumps(row), flush=True)
    if (
        source_hash(ROOT, ("gatr", "benchmarks")) != manifest["optimized_source"]
        or source_hash(args.application_root, APPLICATION_DIRS) != manifest["application_source"]
    ):
        raise RuntimeError(
            "Source changed during benchmark; results are not a single-version comparison"
        )
    render(args.out)
    print(f"Results and plots: {args.out}", flush=True)
    return 0 if all(row["status"] == "measured" for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
