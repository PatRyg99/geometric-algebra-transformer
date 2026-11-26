"""Render the flash-clifford follow-up using the same paired statistics as the main report."""
from statistics import median

import matplotlib.pyplot as plt
import numpy as np

from summarize import FIG, HERE, MIB, WIDTHS, aggregate, read, table


MODES = {"abgatr": "Inference", "abgatr-forward": "Training forward",
         "abgatr-backward": "Standalone backward", "abgatr-train": "Forward + backward"}


def main():
    rows = aggregate()
    comparisons = (
        ("Stock Qualcomm", "flash-clifford", "flash-tip-stock", "flash-tip-phases-stock"),
        ("Optimized Qualcomm", "flash-clifford", "flash-tip-optimized", "flash-tip-phases-optimized"),
        ("Installed fork", "Stock Qualcomm", "deployed-stock", "deployed-phases-stock"),
        ("Installed fork", "Optimized Qualcomm", "deployed-final", "deployed-phases-final"),
    )
    report = ["# Was flash-clifford faster on AB-GATr?",
              "The original installed-fork run used commit `1d6ce6e`. All 70 files under its "
              "`gatr/` directory match Qualcomm `6afc26f` byte for byte. The "
              "[actual branch at 0f34202](https://github.com/sukjulian/geometric-algebra-transformer/tree/0f34202f67f9e20a5f7053a277aea04960dc7fce) "
              "adds a Triton geometric product for rank-three inputs. This follow-up ran the branch "
              "through the same public AB-GATr model and timed all four phases at 8/32, 16/64 and 32/128. "
              "[Package fingerprints](study/flash-provenance.json)",
              "A ratio above 1× favors the second build named in each table. Timings are synchronized "
              "FP32 medians on Quadro RTX 6000. The first two comparisons use 11 alternating matched "
              "pairs per cell. Brackets show the within-run 95% paired-bootstrap interval. Memory is "
              "the median additional allocated peak. Isolated backward starts with the graph live. "
              "Synthetic geometry, weights and settings are defined in the [main study](report.md)."]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), layout="constrained")
    for i, (base, candidate, paired, phases) in enumerate(comparisons):
        group = {(r["mv"],r["case"]):r for r in rows if r["series"] in (paired,phases)}
        assert len(group) == 12
        timing = []
        for case, label in MODES.items():
            for width in WIDTHS:
                r = group[width,case]
                timing.append([label,f"{width}/{4*width}",f"{r['native_ms']:.2f}",f"{r['optimized_ms']:.2f}",
                               f"{r['median_paired_speedup']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}]",
                               f"{r['native_peak_bytes']/MIB:.2f} → {r['optimized_peak_bytes']/MIB:.2f}"])
        report += [f"## {base} and {candidate}",
                   table(["Phase","MV/scalars",f"{base} ms",f"{candidate} ms","Paired ratio × [95% CI]","Peak MiB"],timing)]
        if i < 2:
            ax = axes[i]
            for j, width in enumerate(WIDTHS):
                values = [group[width,c] for c in MODES]
                y = np.array([v["median_paired_speedup"] for v in values])
                lo = [v["ci_low"] for v in values]
                hi = [v["ci_high"] for v in values]
                ax.errorbar(np.arange(4)+(j-1)*.12, y, yerr=[y-lo,hi-y],fmt="o",capsize=3,label=f"{width}/{4*width}")
            ax.axhline(1,ls="--",color="#535353")
            ax.set(xticks=range(4),xticklabels=["Inference","Train fwd","Backward","Fwd + bwd"],
                   title=f"{base} / flash-clifford runtime")
            ax.grid(axis="y",alpha=.18)
            if i == 0:
                ax.set_ylabel("Paired speedup (×)")
    axes[1].legend(loc="best",title="MV/scalars",frameon=False)
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG/"flash-clifford.png",dpi=180)
    plt.close(fig)
    full_train = sorted([r for r in rows if r["series"] == "flash-tip-stock" and
                         r["case"] == "abgatr-train"], key=lambda r:r["mv"])
    full_speedups = ", ".join(f"{r['median_paired_speedup']:.3f}×" for r in full_train)
    report.insert(1, "The actual Triton branch sped up an isolated geometric product at all widths. "
                  "For the complete AB-GATr forward plus backward, its paired speedups over stock were "
                  f"**{full_speedups}** at 8/32, 16/64 and 32/128. Only the 8/32 "
                  "interval excluded parity. Standalone AB-GATr backward intervals included parity "
                  "at every width. The branch changed deterministic FP32 outputs and gradients.")
    report.insert(4,"![Actual branch speedups in AB-GATr](study/figures/flash-clifford.png)")
    evidence = read("flash-dispatch")
    assert len(evidence) == 3
    report += ["## Dispatch and precision",
               table(["MV/scalars","Triton forward calls","Triton backward calls","FP32 product output elements differing",
                      "Input-gradient elements differing","Max absolute product error","Max absolute gradient error"],
                     [[f"{r['width']}/{r['scalars']}",r["triton_forward_calls"],r["triton_backward_calls"],
                       f"{r['output']['unequal_bits']:,} / {r['output']['elements']:,}",
                       f"{sum(g['unequal_bits'] for g in r['gradients']):,} / {sum(g['elements'] for g in r['gradients']):,}",
                       f"{r['output']['max_absolute']:.3g}",f"{max(g['max_absolute'] for g in r['gradients']):.3g}"]
                      for r in evidence]),
               "Calls were counted inside an actual model forward and backward. Error magnitudes "
               "come from the separate 1,024-token dense geometric-product fixture at each width, "
               "using identical inputs and upstream cotangents. [Dispatch and error evidence](study/results/flash-dispatch.json)"]
    branches = read("flash-tip-stock")
    for r in branches:
        a,b = r["config"]
        assert a["weights"]==b["weights"]
        assert a["output"] == a["repeat_output"] and b["output"] == b["repeat_output"]
    mismatches = [r["width"] for r in branches if r["case"]=="abgatr-train" and
                  r["config"][0]["gradients"] != r["config"][1]["gradients"]]
    report.append(f"Deterministic AB-GATr parameter gradients differed from stock at MV widths {mismatches}. "
                  "[Model hashes and timed pairs](study/results/flash-tip-stock.json)")
    model_errors = read("flash-model-diff")
    report += [table(["MV/scalars","Different AB-GATr outputs","Maximum absolute output difference",
                      "Different parameter gradients","Maximum absolute gradient difference"],
                     [[f"{r['width']}/{r['scalars']}",f"{r['outputs']['unequal_elements']:,} / {r['outputs']['elements']:,}",
                       f"{r['outputs']['max_absolute']:.3g}",
                       f"{r['gradients']['unequal_elements']:,} / {r['gradients']['elements']:,}",
                       f"{r['gradients']['max_absolute']:.3g}"] for r in model_errors])]
    primitive = [r for r in rows if r["series"]=="flash-product"]
    assert len(primitive) == 6
    report += ["## Isolated rank-three geometric product",
               table(["Width","Phase","Stock ms","Flash ms","Paired speedup × [95% CI]","Peak MiB"],
                     [[r["mv"],r["mode"],f"{r['native_ms']:.3f}",f"{r['optimized_ms']:.3f}",
                       f"{r['median_paired_speedup']:.2f} [{r['ci_low']:.2f}, {r['ci_high']:.2f}]",
                       f"{r['native_peak_bytes']/MIB:.2f} → {r['optimized_peak_bytes']/MIB:.2f}"] for r in primitive]),
               "This benchmark calls each package's own public geometric product with a "
               "`(1024, MV channels, 16)` input. Each pair averages five calls. "
               "[Timed samples](study/results/flash-product.json) · [Reproduction commands](study/reproduce.md)"]
    stock_profiles = read("gp-attribution-native")
    flash_profiles = read("gp-attribution-flash-source")
    attribution = []
    for base, branch in zip(stock_profiles, flash_profiles):
        assert base["width"] == branch["width"]
        for phase in ("forward","backward"):
            a = [x for x in base["profiles"] if x["phase"]==phase]
            b = [x for x in branch["profiles"] if x["phase"]==phase]
            attribution.append([f"{base['width']}/{base['scalars']}",phase,
                                f"{median(x['total_activity_ms'] for x in a):.2f}",
                                f"{median(x['gp_activity_ms'] for x in a):.2f}",
                                f"{median(x['gp_fraction'] for x in a)*100:.2f}%",
                                f"{median(x['gp_activity_ms'] for x in b):.2f}"])
    report += ["## Where the training time goes",
               "AB-GATr executes 20 geometric products in each direction. For each width, only two "
               "forward calls have the exact 1,024-token, full-width shape used in the isolated benchmark. "
               "Ten process 1,536 tokens, and five use half the model width. The table sums all real calls. "
               "Values describe GPU kernels and transfers, with CPU dispatch and idle intervals excluded. The profiles use three warmed traces per phase on two cards of the same model. All head-to-head wall timings use paired workers on the same card.",
               table(["MV/scalars","Phase","Stock total GPU activity ms","Stock product ms",
                      "Stock share","Flash product ms"],attribution),
               "At 32/128, other backward batched matrix multiplies accounted for 42.0 ms of stock GPU work, "
               "efficient attention backward for 31.4 ms, indexed writes for 28.0 ms, and reductions "
               "(`aten::sum`) for 20.6 ms. Those costs remain when the geometric product gets faster. "
               "[Stock profile](study/results/gp-attribution-native.json) · "
               "[Branch profile](study/results/gp-attribution-flash-source.json)"]
    # The five named other operators appear individually in every stock backward profile.
    ops = [("aten::bmm", "Other batched matmuls"), ("aten::_efficient_attention_backward", "Attention backward"),
           ("aten::_index_put_impl_", "Indexed writes"), ("aten::sum", "Sum reductions"), ("aten::copy_", "Tensor copies")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), layout="constrained",sharey=True)
    for ax, raw in zip(axes, stock_profiles):
        samples = [x for x in raw["profiles"] if x["phase"]=="backward"]
        buckets = []
        for src in samples:
            durations = [src["largest_other_ops_ms"][k] for k,_ in ops]
            durations.append(src["gp_activity_ms"])
            durations.append(src["total_activity_ms"] - sum(durations))
            buckets.append(durations)
        values = np.median(buckets,axis=0)
        labels = [label for _,label in ops] + ["Geometric products","Remaining GPU activity"]
        bars = ax.barh(range(len(labels)), values, color=["#52657e"]*5+["#008675","#b9c1c9"])
        ax.set(yticks=range(len(labels)),yticklabels=labels,xlabel="GPU activity (ms)",
               title=f"{raw['width']} MV / {raw['scalars']} scalars")
        ax.bar_label(bars,fmt="%.1f",padding=3,fontsize=8)
        ax.set_xlim(0,max(values)*1.22)
    axes[0].invert_yaxis()
    fig.savefig(FIG/"abgatr-backward-breakdown.png",dpi=185)
    plt.close(fig)
    report += ["![Breakdown of stock AB-GATr backward GPU activity at each width](study/figures/abgatr-backward-breakdown.png)"]
    fixed = sorted([r for r in rows if r["series"]=="gp-fixed-step"],key=lambda r:r["mv"])
    assert len(fixed)==3 and all(r["equal_observed_bits"] for r in fixed)
    report += ["### Fixed-step wall-time check",
               "For the same frozen model, input and loss, replace all 20 forward products and their "
               "local backward computations with recorded tensors. Both workers use deterministic algorithms, "
               "store the same records and take 19 alternating samples. Outputs and parameter gradients "
               "must match each other bitwise, including repeats. This diagnostic still pays for the "
               "replacement calls. It estimates what bypassing these computations can save on this fixed step.",
               table(["MV/scalars","Ordinary stock ms","Replay ms","Paired speedup × [95% CI]"],
                     [[f"{r['mv']}/{r['scalar']}",f"{r['native_ms']:.2f}",f"{r['optimized_ms']:.2f}",
                       f"{r['median_paired_speedup']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}]"]
                      for r in fixed]),
               "[Fixed-step samples](study/results/gp-fixed-step.json) · [Reproduction instructions](study/reproduce.md)"]
    (HERE.parent/"flash-clifford.md").write_text("\n\n".join(report)+"\n")


if __name__ == "__main__":
    main()
