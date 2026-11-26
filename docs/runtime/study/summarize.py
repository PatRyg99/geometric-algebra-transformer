"""Regenerate all tables and graphs from the raw samples adjacent to this file."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RAW = HERE / "results"
FIG = HERE / "figures"
WIDTHS = (8, 16, 32)
FINAL = "release-final"
PHASES = "release-phases-final"
MIB = 2**20


def read(name):
    return json.loads((RAW / f"{name}.json").read_text())


def csv_file(name, rows):
    with (HERE / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def table(headers, rows):
    def line(row):
        return "| " + " | ".join(map(str, row)) + " |"
    return "\n".join([line(headers), line(["---"] * len(headers)), *map(line, rows)])


def summarize(file, r, mode, samples, valid):
    times = np.array([[a["ms"], b["ms"]] for a, b in samples])
    peaks = np.array([[a["peak_bytes"], b["peak_bytes"]] for a, b in samples])
    ratios = times[:, 0] / times[:, 1]
    rng = np.random.default_rng(1892)
    bootstrap = np.median(rng.choice(ratios, (10000, len(ratios)), replace=True), axis=1)
    low, high = np.quantile(bootstrap, (.025, .975))
    t, p = np.median(times, axis=0), np.median(peaks, axis=0)
    def optional_metric(i, key):
        vals = [pair[i][key] for pair in samples if key in pair[i]]
        return int(np.median(vals)) if vals else ""
    return dict(series=file, case=r["case"], mode=mode, mv=r["width"], scalar=r["scalars"],
                tokens=r.get("tokens", 1024), pairs=len(times), native_ms=t[0], optimized_ms=t[1],
                native_p95_ms=np.percentile(times[:, 0], 95), optimized_p95_ms=np.percentile(times[:, 1], 95),
                median_paired_speedup=np.median(ratios), ci_low=low, ci_high=high,
                native_peak_bytes=int(p[0]), optimized_peak_bytes=int(p[1]), saved_bytes=int(p[0]-p[1]),
                saved_peak_pct=100*(p[0]-p[1])/p[0] if p[0] else "",
                native_graph_bytes=optional_metric(0, "retained_graph_bytes"),
                optimized_graph_bytes=optional_metric(1, "retained_graph_bytes"),
                native_reserved_bytes=optional_metric(0, "reserved_bytes"),
                optimized_reserved_bytes=optional_metric(1, "reserved_bytes"), equal_observed_bits=valid)


def aggregate():
    result = []
    for f in sorted(RAW.glob("*.json")):
        if f.stem.startswith("kernel-"):
            continue
        for r in read(f.stem):
            if "samples" not in r:
                continue
            if "config" in r:
                a, b = r["config"]
                valid = all(a.get(k) == b.get(k) for k in ("weights", "output", "gradients"))
                for side in (a, b):
                    for key in ("output", "gradients"):
                        if "repeat_" + key in side:
                            valid &= side[key] == side["repeat_" + key]
                mode = ("backward" if r["case"].endswith("-backward") else "grad_forward" if
                        r["case"].endswith("-forward") else "forward_backward" if r["case"].endswith("-train")
                        else "no_grad")
                result.append(summarize(f.stem, r, mode, r["samples"], valid))
            else:
                valid = not any(t["unequal_bits"] for t in [r["output"], *r["gradients"]])
                for mode, data in r["samples"].items():
                    result.append(summarize(f.stem, r, "no_grad" if mode == "forward" else
                                            "forward_backward", data, valid))
    return result


def main():
    FIG.mkdir(exist_ok=True)
    rows = aggregate()
    csv_file("timings.csv", rows)
    lookup = {(r["series"], r["case"], r["mv"], r["mode"]): r for r in rows}
    def get(series, case, width, mode=None):
        matches = [v for k, v in lookup.items() if k[:3] == (series, case, width) and (mode is None or mode == k[3])]
        assert len(matches) == 1, (series, case, width, mode)
        return matches[0]

    phases = [(FINAL, "abgatr-cold", "Cold join cache"), (FINAL, "abgatr", "Warm inference"),
              (PHASES, "abgatr-forward", "Training forward"), (PHASES, "abgatr-backward", "Backward"),
              (FINAL, "abgatr-train", "Forward + backward")]
    def timing_row(label, r):
        return [label, f"{r['mv']}/{r['scalar']}", f"{r['native_ms']:.3f}", f"{r['optimized_ms']:.3f}",
                f"{r['median_paired_speedup']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}]",
                f"{r['native_peak_bytes']/MIB:.3f} → {r['optimized_peak_bytes']/MIB:.3f}"]
    headers = ["Operation", "MV/scalars", "Native ms", "Candidate ms", "Paired speedup × [95% CI]", "Peak MiB"]
    tables = ["# Measurement tables", "## Native Qualcomm GATr and the accepted changes in AB-GATr",
              table(headers, [timing_row(label, get(s, case, w)) for s, case, label in phases for w in WIDTHS])]
    prof = []
    for file in sorted(RAW.glob("profile*.json")):
        for r in read(file.stem):
            prof.append(dict(series=file.stem, case=r["case"], mv=r["width"], scalar=r["scalars"],
                             phase=r.get("phase") or ("forward_backward" if r["training"] else "no_grad"),
                             counted_flops=r["counted_flops"], index_calls=r.get("indices",r.get("index_calls")),
                             copy_calls=r.get("copies",r.get("copy_calls")), peak_bytes=r.get("peak_bytes","")))
    csv_file("flops.csv", prof)
    def signature(name):
        return {(r["case"], r["mv"], r["phase"]): r["counted_flops"] for r in prof if r["series"]==name}
    for prefix, title in [("profile-", "Inference and combined training"), ("profile-phases-", "Grad-enabled forward and isolated backward")]:
        a, b = signature(prefix+"native"), signature(prefix+"accepted")
        assert a.keys() == b.keys() and len(a) >= 21
        tables += [f"## {title} FLOPs", table(["Workload","MV/scalars","Phase","Counted native FLOPs",
                                               "Counted optimized FLOPs","Counted saving"],
                   [[c,f"{w}/{4*w}",m,a[c,w,m],b[c,w,m],a[c,w,m]-b[c,w,m]] for c,w,m in sorted(a)])]
    steps = [("phases-step1", "1 · Norm indexing"), ("phases-step2", "2 · Join basis"),
             ("phases-step3", "3 · Attention packing")]
    tables += ["## Incremental AB-GATr grad-enabled forward and backward",
               table(headers, [timing_row(label+" "+p, get(s, "abgatr-"+p, w))
                               for s,label in steps for w in WIDTHS for p in ("forward","backward")])]
    tables += ["## Incremental AB-GATr inference and combined training",
               table(headers, [timing_row(label+" "+case,get(s,case,w))
                               for s,label in [("step1-ab","1 · Norm"),("step2","2 · Basis"),("step3-clean","3 · Packing")]
                               for w in WIDTHS for case in ("abgatr","abgatr-train")])]
    tables += ["## Isolated accepted primitives",
               table(headers, [timing_row(label,get(s,case,w)) for s,case,label in
                               [("step1","norm","1 · Norm inference"), ("phases-step1","norm-forward","1 · Norm forward"),
                                ("phases-step1","norm-backward","1 · Norm backward"), ("step2","join-cold","2 · Table miss"),
                                ("step3-clean","attention","3 · Attention inference"),
                                ("phases-step3","attention-forward","3 · Attention forward"),
                                ("phases-step3","attention-backward","3 · Attention backward")] for w in WIDTHS])]
    # The early cold-basis series resets after recording the allocation baseline.
    # State the corrected high-water mark measured with the cache absent at entry.
    tables += ["The step 2 cold-table row above uses the early timing protocol. Its allocation "
               "baseline contained the old table. The corrected peak, from the independent cold "
               "profiler at every width, is **19,968 → 16,384 bytes**."]
    fork = [get("deployed-final", case, w) for w in WIDTHS for case in ("abgatr","abgatr-train")]
    tables += ["## Installed GATr revision 1d6ce6e and accepted Qualcomm checkout",
               table(headers, [timing_row(r["case"],r) for r in fork])]
    evidence = []
    rejected = ("gp", "outer", "join", "linear", "kingdon", "compile_sdpa", "compile_xformers")
    for name in ("products","linear","kingdon","compile"):
        for r in read(name):
            if "output" in r:
                evidence.append(dict(case=r["case"],mv=r["width"],scalars=r["scalars"],
                                     outputs_different=r["output"]["unequal_bits"],outputs_total=r["output"]["elements"],
                                     max_output_abs=r["output"]["max_absolute"],
                                     gradients_different=sum(g["unequal_bits"] for g in r["gradients"]),
                                     gradients_total=sum(g["elements"] for g in r["gradients"]),
                                     max_grad_abs=max(g["max_absolute"] for g in r["gradients"]),
                                     first_compiled_ms=r.get("first_compiled_forward_ms","")))
    csv_file("precision.csv", evidence)
    tables += ["## Experimental backends", table(headers, [timing_row(op+" "+p,get("phases-candidates",op+"-"+p,w))
               for op in rejected for p in ("forward","backward") for w in WIDTHS])]
    sizes = [(n, PHASES if n==1024 else f"size-{n}") for n in (32,128,1024,4096)]
    tables += ["## One-block GATr across sequence lengths",table(headers, [timing_row(f"{n} tokens · {p}",get(s,"gatr-"+p,w))
               for n,s in sizes for p in ("forward","backward") for w in WIDTHS])]
    controls = [("control", "Native A/A"), ("reverse", "Optimized baseline / native candidate")]
    tables += ["## Timing controls", table(["Control","MV/scalars","First build ms","Second build ms","First / second × [95% CI]","Peak MiB"], [timing_row(label+" "+p,get(series,"abgatr-"+p,w))
               for series,label in controls for p in ("forward","backward") for w in WIDTHS])]
    device = []
    for name in ("native", "accepted"):
        for r in read("device-"+name):
            device.append(dict(runtime=name, mv=r["width"], scalar=r["scalars"], phase=r["phase"],
                               median_stream_ms=np.median([v["stream_ms"] for v in r["samples_ms"]]),
                               median_wall_ms=np.median([v["wall_ms"] for v in r["samples_ms"]]),
                               kernels=r["kernel_records"], transfers_or_memsets=r["transfer_or_memset_records"]))
    csv_file("cuda-trace.csv", device)
    tables += ["## Independent CUDA stream trace",
               table(["Build","MV/scalars","Phase","Median stream ms","Kernel records","Transfers or memsets"],
                     [[r["runtime"],f"{r['mv']}/{r['scalar']}",r["phase"],f"{r['median_stream_ms']:.2f}",
                       r["kernels"],r["transfers_or_memsets"]] for r in device])]
    (HERE/"tables.md").write_text("\n\n".join(tables)+"\n")

    plt.rcParams.update({"font.size":9, "axes.spines.top":False,"axes.spines.right":False,
                         "axes.grid":True, "axes.axisbelow":True, "grid.alpha":.18})
    fig, axes = plt.subplots(1, 5, figsize=(13,3.5), layout="constrained")
    for ax,(s,c,label) in zip(axes,phases):
        group = [get(s,c,w) for w in WIDTHS]
        x = np.arange(3)
        for offset,key,color,t in [(-.18,"native_ms","#52657e","Native"),(.18,"optimized_ms","#008675","Optimized")]:
            ax.bar(x+offset,[r[key] for r in group],.36,color=color,label=t)
        ax.set(title=label,xticks=x,xticklabels=["8/32","16/64","32/128"],xlabel="MV/scalars")
    axes[0].set_ylabel("Median wall time (ms)")
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, 1.27), ncols=2, frameon=False)
    fig.savefig(FIG/"abgatr-runtime.png",dpi=190)
    plt.close(fig)

    fig, axes = plt.subplots(1,3,figsize=(11,3.3),layout="constrained",sharey=True)
    for ax,(s,label) in zip(axes,steps):
        for offset,p,color in [(-.08,"forward","#008675"),(.08,"backward","#965274")]:
            group=[get(s,"abgatr-"+p,w) for w in WIDTHS]
            mid=np.array([r["median_paired_speedup"] for r in group])
            lo=np.array([r["ci_low"] for r in group])
            hi=np.array([r["ci_high"] for r in group])
            ax.errorbar(np.arange(3)+offset,mid,yerr=[mid-lo,hi-mid],fmt="o",capsize=3,color=color,label=p)
        ax.axhline(1,color="#505050",lw=1,ls="--")
        ax.set(title=label, xticks=range(3),xticklabels=["8/32","16/64","32/128"],xlabel="MV/scalars")
    axes[0].set_ylabel("Previous / next runtime (×)")
    axes[0].legend(frameon=False)
    fig.savefig(FIG/"incremental-training.png",dpi=190)
    plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(11,4.4),layout="constrained")
    for ax,p in zip(axes,("forward","backward")):
        for j,w in enumerate(WIDTHS):
            vals=[get("phases-candidates",op+"-"+p,w)["median_paired_speedup"] for op in rejected]
            ax.scatter(vals,np.arange(len(rejected))+.18*(j-1),label=f"{w}/{4*w}",s=25)
        ax.axvline(1,color="#505050",ls="--")
        ax.set(xscale="log",yticks=np.arange(len(rejected)),yticklabels=rejected,xlabel="Native / candidate runtime (×)",
               title="Training forward" if p=="forward" else "Standalone backward")
    axes[0].legend(frameon=False,title="MV/scalars")
    fig.savefig(FIG/"candidate-training.png",dpi=190)
    plt.close(fig)

    fig, axes = plt.subplots(1,3,figsize=(12,3.3),layout="constrained")
    for ax,(case,mode,title) in zip(axes,[("attention","no_grad","Attention inference"),
                                       ("abgatr-train","forward_backward","AB-GATr full training"),
                                       ("gp-forward","grad_forward","Sparse GP training forward (rejected)")]):
        name = "phases-candidates" if case=="gp-forward" else FINAL
        group = [get(name,case,w,mode) for w in WIDTHS]
        for offset,key,color,t in [(-.18,"native_peak_bytes","#52657e","Native"),(.18,"optimized_peak_bytes","#008675","Candidate")]:
            ax.bar(np.arange(3)+offset,[r[key]/MIB for r in group],.36,color=color,label=t)
        ax.set(title=title,xticks=range(3),xticklabels=["8/32","16/64","32/128"],xlabel="MV/scalars")
    axes[0].set_ylabel("Additional peak allocated MiB")
    axes[0].legend(frameon=False)
    fig.savefig(FIG/"peak-memory.png",dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    main()
