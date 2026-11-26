"""Regenerate paired confidence intervals, tables, and figures for the fused-kernel study."""
import csv
import json
from math import comb
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from summarize import MIB, summarize, table

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "results"
W = (8, 16, 32)
LABELS = {
    "kernel-native-final": "Upstream Qualcomm vs optimized",
    "kernel-final-fp32": "Prior local GATr vs optimized (strict FP32)",
    "kernel-abupt": "Optimized AB-GATr vs configured AB-UPT",
    "kernel-attention-refined": "Attention selector and CUDA packing prototypes",
    "kernel-routes-integrated": "Integrated gradient routing",
    "kernel-pack-strict": "Exact CUDA weight pack (strict FP32)",
    "kernel-gradients": "Division fusion and routing prototypes",
    "kernel-linear": "Full adjoint prototype and prepared inference",
    "kernel-norm-explicit": "Explicit normalization BMM",
    "kernel-norm-graph": "Isolated exact normalization graph replay",
    "kernel-norm-identity": "Isolated and model gain-one normalization",
    "kernel-attention-integrated": "Integrated CUDA attention assembly",
    "kernel-final-aa": "Prior local A/A control",
    "kernel-final-larger": "2,048-domain-point confirmation",
    "kernel-decoder-routes": "Extra decoder route experiment",
}


def row_for(name, x):
    if "config" in x and len(x["config"]) == 2:
        a, b = x["config"]
        valid = all(a.get(k) == b.get(k) for k in ("output", "gradients"))
    else:
        valid = x.get("exact")
    if name == "kernel-abupt":
        valid = None
    result = summarize(name, x, x["case"].split("-", 1)[0], x["samples"], valid)
    signs = [int(a["ms"] > b["ms"]) for a, b in x["samples"] if a["ms"] != b["ms"]]
    wins = sum(signs)
    n = len(signs)
    p = min(1., 2 * sum(comb(n, k) for k in range(min(wins, n-wins) + 1)) / 2**n)
    return dict(**result, faster_pairs=wins, non_tie_pairs=n, sign_test_p=p)


def data():
    rows = []
    for series, label in LABELS.items():
        p = RAW / f"{series}.json"
        if p.exists():
            for x in json.loads(p.read_text()):
                rows.append(row_for(series, x))
    return rows


def charts(rows):
    plt.style.use("seaborn-v0_8-whitegrid")
    phases = ("inference", "forward", "backward", "train")
    short = ("Inference", "Training forward", "Backward", "Forward + backward")
    subset = [r for r in rows if r["series"] == "kernel-final-fp32" and r["case"].endswith("-release")]
    series = ("kernel-final-fp32", "kernel-native-final")
    fig, axes = plt.subplots(1, 4, figsize=(12.4, 3.5), layout="constrained", sharey=True)
    for ax, phase, label in zip(axes, phases, short):
        ax.axhline(1.0, linewidth=1, color="#747474")
        for i, (name, color) in enumerate(zip(series, ("#116c58", "#5d568d"))):
            selected = sorted(
                [r for r in rows if r["series"] == name and r["case"] == f"{phase}-release"],
                key=lambda r: r["mv"],
            )
            if selected:
                center = np.array([r["median_paired_speedup"] for r in selected])
                low = np.array([r["ci_low"] for r in selected])
                high = np.array([r["ci_high"] for r in selected])
                x = np.array([W.index(r["mv"]) for r in selected]) + (i-.5)*.15
                ax.errorbar(x, center, yerr=[center-low, high-center], fmt="o", capsize=4,
                            color=color, label=LABELS[name].replace(" vs optimized", ""))
        ax.set(title=label, xticks=(0,1,2), xticklabels=("8/32","16/64","32/128"), xlabel="MV/scalars")
    axes[0].set_ylabel("Median paired speedup (×)")
    if axes[0].get_legend_handles_labels()[0]:
        axes[0].legend(loc="best", frameon=False, fontsize=7)
    fig.savefig(ROOT / "figures" / "kernel-final.png", dpi=180)
    plt.close(fig)

    if subset:
        fig, axes = plt.subplots(2, 2, figsize=(8.2, 5.6), layout="constrained")
        for ax, phase, label in zip(axes.flat, phases, short):
            s = sorted([r for r in subset if r["mode"] == phase], key=lambda r:r["mv"])
            x = np.array([W.index(r["mv"]) for r in s])
            ax.bar(x-.18, [r["native_peak_bytes"]/MIB for r in s], .35, label="Prior")
            ax.bar(x+.18, [r["optimized_peak_bytes"]/MIB for r in s], .35, label="Optimized", color="#116c58")
            ax.set(title=label,xticks=(0,1,2),xticklabels=("8/32","16/64","32/128"),ylabel="Additional peak (MiB)")
        axes[0,0].legend(frameon=False)
        fig.savefig(ROOT / "figures" / "kernel-memory.png", dpi=180)
        plt.close(fig)

    specs = (
        ("kernel-final-fp32", "inference-prepared_source", "Prepared inference"),
        ("kernel-attention-refined", "train-attention_cache", "Attention index cache"),
        ("kernel-attention-refined", "train-attention_both", "Fused attention + cache"),
        ("kernel-routes-integrated", "train-routes", "Gradient routing"),
        ("kernel-norm-graph", "train", "Norm replay (isolated)"),
    )
    fig, axes = plt.subplots(1, len(specs), figsize=(13.5,3.25), layout="constrained")
    for ax, (name, case, label) in zip(axes, specs):
        ax.axhline(1.0, linewidth=1, color="#747474")
        s = [r for r in rows if r["series"] == name and r["case"] == case]
        if s:
            center = np.array([r["median_paired_speedup"] for r in s])
            low, high = ([r[k] for r in s] for k in ("ci_low", "ci_high"))
            ax.errorbar([W.index(r["mv"]) for r in s], center, yerr=[center-low,high-center],
                        fmt="o", capsize=4,color="#116c58")
        ax.set(title=label,xticks=(0,1,2),xticklabels=("8/32","16/64","32/128"),xlabel="MV/scalars")
    axes[0].set_ylabel("Median paired speedup (×)")
    fig.savefig(ROOT / "figures" / "kernel-stages.png", dpi=180)
    plt.close(fig)


def main():
    rows = data()
    with (ROOT / "kernel-timings.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    chunks = ["# Fused CUDA and routing measurements"]
    for name, label in LABELS.items():
        subset = [r for r in rows if r["series"] == name]
        if not subset:
            continue
        chunks.extend((f"## {label}", table(
            ("MV/scalars", "Phase", "Pairs", "Prior ms", "Candidate ms", "Speedup × [95% CI]",
             "Peak MiB", "Bitwise check"),
            [(f"{r['mv']}/{r['scalar']}", r["case"], r["pairs"], f"{r['native_ms']:.3f}",
              f"{r['optimized_ms']:.3f}",
              f"{r['median_paired_speedup']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}]",
              f"{r['native_peak_bytes']/MIB:.3f} → {r['optimized_peak_bytes']/MIB:.3f}",
              {True:"Matched",False:"Mismatch",None:"Distinct models"}[r["equal_observed_bits"]])
             for r in subset],
        )))
    (ROOT / "kernel-tables.md").write_text("\n\n".join(chunks) + "\n")
    charts(rows)


if __name__ == "__main__":
    main()
