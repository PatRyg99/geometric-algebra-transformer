"""Regenerate the compact committed runtime tables and figures from results.json."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def table(rows, keys):
    def cell(x):
        if x is None:
            return "—"
        return f"{x:.3f}" if isinstance(x, float) else str(x)

    return "\n".join(
        ["| " + " | ".join(keys) + " |", "| " + " | ".join(["---"] * len(keys)) + " |"]
        + ["| " + " | ".join(cell(r.get(k)) for k in keys) + " |" for r in rows]
    )


def build(folder):
    data = json.loads((folder / "results.json").read_text())
    rows = data["measurements"]
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (folder / "timings.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    labels = {
        "model": "Full AB-GATr vs prior stack/native attention",
        "pristine": "Full AB-GATr vs pristine Qualcomm",
        "gp": "Add guarded GP backward",
        "word": "Add probability words",
        "join": "Add guarded join backward",
    }
    for filename, groups, metric, ylabel in (
        (
            "training-speedup",
            ("model", "pristine"),
            "speedup",
            "Reference / optimized Adam-step time",
        ),
        (
            "incremental-speedup",
            ("gp", "word", "join"),
            "speedup",
            "Previous stack / added option Adam-step time",
        ),
        (
            "peak-memory",
            ("model", "pristine"),
            "memory_saved_MiB",
            "Peak allocated MiB saved (negative = more memory)",
        ),
    ):
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), sharey=True)
        for ax, w in zip(axes, (8, 16, 32)):
            for group in groups:
                values = sorted(
                    (
                        r
                        for r in rows
                        if r["group"] == group
                        and r["width"] == w
                        and r.get("accepted")
                        and r.get(metric) is not None
                    ),
                    key=lambda r: r["tokens"],
                )
                if not values:
                    continue
                if metric == "speedup":
                    ax.errorbar(
                        [r["tokens"] for r in values],
                        [r[metric] for r in values],
                        yerr=[
                            [r["speedup"] - r["ci_low"] for r in values],
                            [r["ci_high"] - r["speedup"] for r in values],
                        ],
                        marker="o",
                        capsize=3,
                        label=labels[group],
                    )
                else:
                    ax.plot(
                        [r["tokens"] for r in values],
                        [r[metric] for r in values],
                        marker="o",
                        label=labels[group],
                    )
            ax.axhline(0 if metric != "speedup" else 1, color="black", lw=0.8)
            ax.grid(alpha=0.2)
            ax.set_xscale("log")
            ax.set_xticks([500, 1000, 2000, 5000, 10000], ["500", "1k", "2k", "5k", "10k"])
            ax.set_xlabel("Anchors per branch")
            ax.set_title(f"{w} MV / {4*w} scalar")
        axes[0].set_ylabel(ylabel)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", fontsize=8, ncol=2)
        fig.tight_layout(rect=[0, 0.2, 1, 1])
        for extension in ("png", "pdf"):
            fig.savefig(folder / f"{filename}.{extension}", dpi=160)
        plt.close(fig)
    five = [
        r for r in rows if r["tokens"] == 5000 and r["group"] in ("model", "pristine", "compiled")
    ]
    increments = [r for r in rows if r["tokens"] == 5000 and r["group"] in ("gp", "word", "join")]
    upt = [r for r in rows if r["tokens"] == 5000 and r["group"].startswith("upt")]
    lines = [
        "# GATr runtime optimization report",
        "**The 3–4× FP32 training target at 5k was not reached.** Only tolerance-validated local runtime changes are enabled. Ampere additions are retained explicitly for later hardware validation.",
        "Branch: `runtime-tolerant-optimisations`. All changes are confined to the GATr fork. Application and experiment files are excluded from the commit.",
        "## Applied changes",
        "- Compact geometric Q/K with the original softmax scale; matching-length native SDPA and capability-checked native fallback.",
        "- Shared-head layout/packing and component selection that avoid repeated KV copies.",
        "- Native FP32 attention forward with guarded three-product high/residual backward. Larger adjoints, poor softmax conditioning, unsupported calls and insufficient workspace retain native derivatives.",
        "- Probability-word storage that avoids writing a duplicate FP32 probability matrix.",
        "- Native GP/join forward with bounded sparse FP32 backward; higher-order derivatives and unsupported cases retain native behavior.",
        "- Optional shared MLP graph pools, preserving interfaces and state-dict keys. Replay and sparse-backward gains are not multiplicative.",
        "- Optional geometric-attention assembly compilation under the tested no-FMA/rounded-division/eager-kernel policy. Legacy rejected forward flags fall back natively.",
        "## Final 5k training gains",
        table(
            five,
            [
                "group",
                "width",
                "scalars",
                "accepted",
                "speedup",
                "ci_low",
                "ci_high",
                "forward_speedup",
                "backward_speedup",
                "memory_saved_MiB",
            ],
        ),
        "Ratios use their own matching references. `model` uses the prior optimized application stack calling native attention; `pristine` uses unmodified Qualcomm commit `6afc26f26b8fcf51136ae8c1d264a36e14b6e497` in isolated processes. The latter performs ordinary parameter training without differentiating mesh inputs. `compiled` adds the validated assembly policy and was measured before removal of dead research code. Within-run intervals do not measure cross-device or training-epoch uncertainty.",
        "![Training gains](training-speedup.png)",
        "## Requested token/channel grid",
        table(
            [r for r in rows if r["group"] == "model"],
            [
                "tokens",
                "width",
                "scalars",
                "status",
                "accepted",
                "speedup",
                "precision_passed",
                "max_absolute_error",
            ],
        ),
        "The noncheckpointed 10k/32 native reference exceeds this GPU’s memory; it has no valid speedup ratio. Checkpointed controls are a separate fixture. All widths use four heads and scalar width 4× MV width. Standard 2× QKV expansion gives packed head width 10w and compact Q/K width 8w.",
        "## Direct per-step effects",
        table(
            increments,
            [
                "group",
                "width",
                "accepted",
                "speedup",
                "ci_low",
                "ci_high",
                "forward_speedup",
                "backward_speedup",
                "memory_saved_MiB",
            ],
        ),
        "Each ablation directly compares the preceding stack with the added option. A confidence interval crossing one is a tie. Earlier GP/join ablations retain unchanged kernel arithmetic; the final full stack is rechecked after source cleanup. These ratios must not be multiplied to predict the final gain.",
        "![Individual changes](incremental-speedup.png)",
        "## FLOPs and memory",
        "| Change | Algorithmic work | Memory implication |\n| --- | --- | --- |\n| Compact Q/K | 11.43% fewer logical attention matrix FLOPs | Fewer packed columns; original scale retained |\n| Compensated backward | Three products per logical matrix product | Quadratic temporary workspace; more FLOPs, faster hardware |\n| Probability words | Matrix FLOPs unchanged | Avoids 800,000,000 logical probability-write bytes per 5k/four-head/two-sequence call; global peak is measured separately |\n| Shared KV views | Matrix FLOPs unchanged | Avoids copies and repeated packing |\n| Guarded GP | 17,632 → 9,184 scalar operations per eligible product | 47.9% ideal training operation reduction; native forward |\n| Guarded join | 17,632 → 9,952 scalar operations per eligible product | 43.6% ideal reduction, including implemented padded backward |",
        "These are implementation subtotals before GEMM tile padding, not hardware counters. Softmax, guard moments, scaling, layout and reference multiplication are excluded. A 5k/width-32 attention call has a native matrix subtotal of 896 GFLOPs; compact Q/K reduces it to 793.6 GFLOPs. Fully active three-product backward raises physical product work to 1,920 GFLOPs. Fallbacks change actual work and are counted in the raw profiler output. Isolated GP/join scratch reductions do not necessarily reduce full-model peak allocation.",
        "![Peak memory](peak-memory.png)",
        "## AB-UPT reference",
        table(
            upt,
            [
                "group",
                "width",
                "scalars",
                "accepted",
                "ga_to_upt_ratio",
                "ga_parameters",
                "upt_parameters",
            ],
        ),
        "Ratios above one mean AB-UPT trains faster. The existing 192-feature/3-head configuration and the comparator matching flattened feature width 20w are different capacities and functions, not matched-accuracy models.",
        "## Numerical validation",
        "`abs(candidate-reference) <= 1e-5 + 1.3e-6*abs(reference)` applies pointwise to outputs, required gradients, loaded/updated checkpoints and Adam states. TF32 is disabled and matmul precision is highest. External values and master states remain FP32; compensated backward internally uses normalized FP16 high/residual operands with FP32 accumulation. This is distinct from ordinary AMP and strict IEEE FP32 multiplication.",
        "The attention guard checks per-row finite/range values, adjoint RMS² ≤1e-10, a coupled per-head Q/K dot bound ≤32, and complete probability-weighted logit standard deviation for every query/head/mask region. Inconclusive cases use native backward. These are empirical safeguards rather than a universal error certificate for arbitrary trajectories.",
        "Regression and required final stress results:\n\n"
        + table(data["validation"], ["check", "status", "details"]),
        "The tests cover ragged/rectangular masks, shared heads, strides, aliases, partial gradients, higher derivatives, nonfinite propagation, gradient accumulation, checkpoint loading, Adam updates and late-allocation fallback. Initial/final retained pristine tensors were explicitly audited for finiteness. Mathematical equivariance rounding is distinguished from candidate-versus-native error; the stock cross-attention shape test uses a reproducible transform seed with unchanged assertions/tolerances.",
        "## Excluded and retained experimental work",
        "Approximate forward, unrestricted Flash-Clifford forward, Kingdon, reduced-product attention, direct MMA accumulation and fused assembly were excluded because required numerical or derivative checks failed. Sparse projection variants regressed runtime. Superseded range-only attention guards failed adversarial Adam trajectories. Their implementations and bulk dumps are omitted from this bundle.",
        "Ampere SM80/SM86 IEEE/tf32x3 streaming kernels and compile/profiling support are retained at the user’s request. They have **compile-only validation** here; no Ampere tolerance or speed claim is accepted. The local environment has no `torch.nn.attention.varlen`; native varlen fallback remains available where supported. BF16 deep-training stability is unvalidated.",
        "## Remaining limit",
        "Native forward attention, attention backward and the remaining projection/MLP work still dominate at 5k. The guarded fast-path fraction also depends on model values: in the earlier 5k/32 paired fixture it was 14/15 calls, versus 10/15 for the pristine comparison’s different weight seed. Faster isolated products therefore do not imply proportional end-to-end gains. A validated faster forward or a fused tiled backward with less quadratic traffic is needed for the remaining target.",
        "[Profiling and reproduction](../../../benchmarks/README.md) · [All compact measurements](timings.csv) · [Machine-readable evidence](results.json)",
    ]
    (folder / "REPORT.md").write_text("\n\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("docs/runtime/attention-runtime"))
    args = parser.parse_args()
    build(args.out)
