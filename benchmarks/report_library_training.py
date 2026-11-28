#!/usr/bin/env python3
"""Render a training-study manifest as standalone figures, CSV tables and HTML.

The manifest stores measured rows and validation evidence; this renderer never
infers a speedup for failed, unavailable or deferred configurations.
"""
import argparse
import csv
import html
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LABELS = {
    "base": "Prior runtime + key correction",
    "signal": "Signal-budget screen",
    "inactive": "Inactive grade projection",
    "score": "Fused score adjoint",
    "streaming": "Streaming forward",
    "cached": "Cached probabilities",
}


def table(rows, columns):
    head = "".join(f"<th>{html.escape(label)}</th>" for key, label in columns)
    body = []
    for row in rows:
        cells = []
        for key, _ in columns:
            value = row.get(key, "—")
            if isinstance(value, float):
                value = f"{value:.3g}"
            if isinstance(value, list) and all(isinstance(v, (int, float)) for v in value):
                value = "[" + ", ".join(f"{v:.3f}" for v in value) + "]"
            cells.append(f"<td>{html.escape(str(value))}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def csv_rows(path, rows):
    if not rows:
        return
    keys = list(
        dict.fromkeys(key for row in rows for key in row if not isinstance(row[key], (dict, list)))
    )
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, keys, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    d = json.loads(a.manifest.read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 150,
            "savefig.bbox": "tight",
        }
    )
    stages = [row for row in d["ablation"] if row.get("status") == "measured"]
    native = d["native_target"]
    names = ["Native Qualcomm"] + [LABELS.get(row["profile"], row["profile"]) for row in stages]
    values = [native["wall_ms"]] + [row["candidate_ms"] for row in stages]
    memory = [native["peak_bytes"] / 2**30] + [
        row["candidate_peak_bytes"] / 2**30 for row in stages
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.7), gridspec_kw={"width_ratios": [1.4, 1]})
    y = np.arange(len(names))
    colors = ["#687887"] + ["#4084a9"] * max(0, len(stages) - 1) + (["#8b5fac"] if stages else [])
    axes[0].barh(y, values, color=colors)
    axes[0].set_yticks(y, names)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Full Adam step (ms)")
    for i, value in enumerate(values):
        axes[0].text(value + 15, i, f"{value:.0f}", va="center")
    axes[0].set_xlim(0, max(values) * 1.15)
    axes[1].barh(y, memory, color=colors)
    axes[1].set_yticks(y, [])
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Peak allocated GPU memory (GiB)")
    for i, value in enumerate(memory):
        axes[1].text(value + 0.12, i, f"{value:.2f}", va="center")
    axes[1].set_xlim(0, max(memory) * 1.16)
    fig.suptitle("FP32 training at 5k tokens per sequence, 16 MV / 64 scalar channels")
    fig.tight_layout()
    fig.savefig(a.out / "steps-runtime-memory.png")
    fig.savefig(a.out / "steps-runtime-memory.pdf")
    plt.close(fig)

    grid = d["grid"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    palette = {8: "#16826b", 16: "#356bb3", 32: "#aa633a"}
    for ax, profile in zip(axes, ("streaming", "cached")):
        for width in (8, 16, 32):
            rows = sorted(
                [
                    r
                    for r in grid
                    if r.get("profile") == profile
                    and r.get("width") == width
                    and r.get("status") == "measured"
                    and not r.get("checkpoint")
                ],
                key=lambda r: r["tokens"],
            )
            if not rows:
                continue
            x = [r["tokens"] for r in rows]
            yy = [r["speedup"] for r in rows]
            low = [r["speedup"] - r["ci95"][0] for r in rows]
            high = [r["ci95"][1] - r["speedup"] for r in rows]
            ax.errorbar(
                x,
                yy,
                yerr=[low, high],
                marker="o",
                capsize=3,
                color=palette[width],
                label=f"{width}/{4*width}",
            )
        ax.axhspan(3, 4, color="#839979", alpha=0.12)
        ax.axhline(1, color="#777", linestyle=":", linewidth=0.8)
        ax.set_xscale("log")
        ax.set_xticks([500, 1000, 5000, 10000], ["500", "1k", "5k", "10k"])
        ax.set_xlabel("Tokens per masked sequence")
        ax.set_title(LABELS[profile])
        ax.legend(title="MV / scalar")
    axes[0].set_ylabel("Native / optimized full-step time")
    axes[0].set_ylim(
        0.8,
        max(4.1, max([r.get("speedup", 1) for r in grid if r.get("status") == "measured"]) + 0.15),
    )
    fig.suptitle("Measured FP32 grid; error bars are within-run unpaired bootstrap intervals")
    fig.tight_layout()
    fig.savefig(a.out / "grid-speedup.png")
    fig.savefig(a.out / "grid-speedup.pdf")
    plt.close(fig)

    if d.get("application_options"):
        app = d["application_options"]
        y = np.arange(len(app))
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.7))
        for ax, oldkey, newkey, label in [
            (axes[0], "native_ms", "candidate_ms", "Full training step (ms)"),
            (axes[1], "native_peak_gib", "candidate_peak_gib", "Peak allocated GPU memory (GiB)"),
        ]:
            ax.barh(
                y - 0.18,
                [r[oldkey] for r in app],
                height=0.33,
                color="#687887",
                label="Native GATr",
            )
            ax.barh(
                y + 0.18, [r[newkey] for r in app], height=0.33, color="#4084a9", label="New GATr"
            )
            ax.set_yticks(y, [r["name"] for r in app])
            ax.invert_yaxis()
            ax.set_xlabel(label)
        axes[1].set_yticks(y, [])
        axes[0].legend(loc="lower right")
        fig.suptitle("Regular AB-GATr, 5k tokens, 16 MV / 64 scalar channels")
        fig.tight_layout()
        fig.savefig(a.out / "abgatr-options.png")
        fig.savefig(a.out / "abgatr-options.pdf")
        plt.close(fig)

    phase = d["phases"]
    fig, ax = plt.subplots(figsize=(10.5, 4))
    names = [r["name"] for r in phase]
    bottom = np.zeros(len(phase))
    for key, label, color in [
        ("forward_ms", "Forward interval", "#4b86b4"),
        ("backward_ms", "Backward interval", "#d78b45"),
        ("optimizer_ms", "Adam interval", "#73956a"),
    ]:
        value = np.array([r[key] for r in phase])
        ax.barh(names, value, left=bottom, label=label, color=color)
        bottom += value
    ax.invert_yaxis()
    ax.set_xlabel("CUDA-event interval (ms; dispatch gaps are included)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(a.out / "forward-backward.png")
    fig.savefig(a.out / "forward-backward.pdf")
    plt.close(fig)
    for name in (
        "ablation",
        "grid",
        "application",
        "precision",
        "flops",
        "rejected",
        "stress",
        "bf16",
        "phases",
        "application_options",
        "cache_toggle_controls",
    ):
        csv_rows(a.out / (name + ".csv"), d.get(name, []))
    (a.out / "data.json").write_text(json.dumps(d, indent=2) + "\n")
    paragraphs = "".join(f"<p>{html.escape(text)}</p>" for text in d["narrative"][:3])
    method_paragraphs = "".join(f"<p>{html.escape(text)}</p>" for text in d["narrative"][3:])
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>GATr FP32 training optimization study</title>
<style>body{{max-width:1180px;margin:2rem auto;padding:0 1rem;font:16px/1.55 system-ui;color:#202d38}}table{{border-collapse:collapse;width:100%;font-size:14px;margin:1rem 0 2rem}}th,td{{text-align:left;border-bottom:1px solid #d9e0e5;padding:.4rem .6rem}}th{{background:#eef3f6}}img{{width:100%;height:auto;margin:1rem 0}}code{{background:#eef3f6;padding:.15rem .3rem}}.caption{{font-size:14px;color:#4e5b67}}</style>
<h1>GATr FP32 training optimization study</h1>{paragraphs}
<img src="steps-runtime-memory.png" alt="Training runtime and memory by optimization stage">
{table(d['ablation'], [('profile','Stage'),('candidate_ms','Step ms'),('speedup','Native speedup'),('incremental_speedup','Step speedup'),('incremental_ci95','Step 95% interval'),('candidate_peak_gib','Peak GiB'),('captured_records','Captures'),('training_forward_replays','Forward replays'),('precision_passed','Precision')])}
<p><strong>Independent target controls.</strong> Longer checks use changing inputs and include all parameter/optimizer comparisons.</p>
{table(d.get('stress', []), [('scope','Trial'),('native_ms','Native ms'),('candidate_ms','New ms'),('speedup','Speedup'),('ci95','Within-run 95% interval'),('samples','Measured steps'),('checks','Precision checks')])}
<img src="forward-backward.png" alt="Forward and backward training intervals">
<p class="caption">Intervals include host dispatch gaps. Their medians need not sum to the median wall time. Diagnostic kernel traces are separate from these timings.</p>
<img src="grid-speedup.png" alt="FP32 speedup across token counts and channel widths">
{table(d['grid'], [('profile','Profile'),('tokens','Tokens'),('width','MV'),('scalars','Scalar'),('native_ms','Native ms'),('candidate_ms','New ms'),('speedup','Speedup'),('candidate_peak_gib','Peak GiB'),('checkpoint','Checkpoint'),('status','Status')])}
<p><strong>Probability caching: on by default in the optimized cached preset.</strong> Disable with <code>GATR_COMPENSATED_CACHE=0</code> or <code>--no-cache-probabilities</code>. The off mode recomputes probabilities rather than retaining the quadratic cache. Free-memory and planning-budget guards still apply when on.</p>
{table(d.get('cache_toggle_controls', []), [('label','Control'),('cache_enabled','Enabled'),('cache_active','Used'),('candidate_ms','Step ms'),('speedup','Native speedup'),('peak_gib','Peak GiB'),('checks','Checks'),('passed','Precision')])}
<p><strong>Application control.</strong> The application and experiments were read unchanged. These rows use the same application configuration and native-reference precision gate.</p>
<img src="abgatr-options.png" alt="AB-GATr training runtime and memory with application runtime flags">
{table(d['application'], [('profile','Stage'),('native_ms','Reference ms'),('candidate_ms','Configuration ms'),('speedup','Reference speedup'),('baseline_speedup','Original AB-GATr speedup'),('candidate_peak_gib','Peak GiB'),('captured_records','Captures'),('training_forward_replays','Forward replays'),('precision_passed','Precision')])}
<p class="caption">For new-library application rows, Reference ms uses Native GATr with the same application flags. For Native-library rows, the reference is the original regular AB-GATr. The separate original AB-GATr speedup column always uses the original regular Native-library baseline.</p>
<p><strong>BF16.</strong> All twelve requested size/width combinations are deferred because Native xFormers BF16 cannot execute on the local SM75 GPU. No BF16 gain is inferred; the profiler retains these controls for Ampere.</p>
<p><strong>Regression suite.</strong> {d.get("tests", {}).get("passed", "See manifest")} tests passed; {d.get("tests", {}).get("skipped", "See manifest")} skipped. After adding the cache switch, {d.get("tests", {}).get("cache_switch_followup_passed", "see manifest")} focused tests passed, including its new cache-off case. Primitive coverage includes inactive dropout nonfinites/RNG/ownership, fused adjoints, boundary range screens, repeated/higher-order backward, shared heads, checkpointing and saved-tensor hooks, accumulated gradients, and 101 changing-input optimizer updates.</p>
<p><strong>Numerical evidence.</strong> Every compared element uses its dtype-specific tolerance. FP32 master parameters, gradients and Adam states retain atol=1e-5 and rtol=1.3e-6. The maximum-error table is descriptive; acceptance uses each reference element, not one global threshold.</p>
{table(d['precision'], [('scope','Validation'),('group','Tensor group'),('tensors','Tensors'),('max_absolute','Maximum absolute error'),('passed','Passed')])}
<p><strong>Arithmetic and memory traffic.</strong> Matrix-operation estimates use multiply-add=2 FLOPs and exclude pointwise operations, padding at hardware tile edges and backend-specific recomputation. More arithmetic can still run faster on Tensor Cores. Traffic savings describe eliminated explicit tensor reads/writes, not a measured DRAM counter.</p>
{table(d['flops'], [('step','Change'),('arithmetic','Arithmetic effect'),('traffic','Tensor traffic effect'),('memory','Memory effect')])}
<p><strong>Rejected or deferred directions.</strong> None of these observations is counted as an accepted speedup.</p>
{table(d['rejected'], [('strategy','Strategy'),('result','Result'),('reason','Reason')])}
<h2>Protocol and limits</h2>{method_paragraphs}
<p><strong>Reproduce.</strong> Run <code>benchmarks/profile_library_training.py</code> against a pristine Qualcomm checkout. On the target Ampere machine, use <code>--experimental-ampere --memory-budget-gb 48</code>. The profiler includes FP32/BF16, checkpoint retries, 101 changing-input updates and optional read-only AB-GATr controls. CSV tables, vector PDF figures, source hashes and all measured rows are alongside this page.</p>
<p class="caption">{html.escape(d['method_note'])}</p></html>"""
    (a.out / "report.html").write_text(page)
    print(a.out / "report.html")


if __name__ == "__main__":
    main()
