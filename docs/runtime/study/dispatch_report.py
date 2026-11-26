"""Regenerate attention dispatch and einsum assessment tables and figures."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from summarize import summarize,table

HERE=Path(__file__).resolve().parent
RAW=HERE/"results"
SERIES={
    "dispatch-final":"Two-worker SDPA measurements with a failed A/A control",
    "dispatch-single":"Same-process SDPA with the same model",
    "dispatch-aa":"Identical-build A/A control",
    "dispatch-reverse":"SDPA first versus original dispatch second",
    "dispatch-distance-path":"Fixed native einsum plan in the two-worker diagnostic",
    "dispatch-einsum-network":"Explicit BMM training prototypes",
    "dispatch-sdpa-network":"Prototype SDPA in the full model",
}


def collect():
    rows=[]
    for series in SERIES:
        p=RAW/(series+".json")
        if not p.exists():continue
        for r in json.loads(p.read_text()):
            a,b=r["config"]
            valid=all(a[k]==b[k] for k in ("output","gradients"))
            rows.append(summarize(series,r,r["case"].split("-")[0],r["samples"],valid))
    for group in ("attention","einsum","matmul"):
        series=f"dispatch-micro-{group}"
        p=RAW/(series+".json")
        for r in json.loads(p.read_text()):
            measures=r["precision"]
            valid=not any(x["unequal_bits"] for x in measures["outputs"]+measures["gradients"])
            for phase in ("inference","forward","backward"):
                rows.append(summarize(series,r,phase,r[phase],valid))
    return rows


def main():
    rows=collect()
    with (HERE/"dispatch-timings.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    labels=dict(SERIES,**{
        "dispatch-micro-attention":"Isolated matching-QKV attention",
        "dispatch-micro-einsum":"Isolated BMM contraction replacements",
        "dispatch-micro-matmul":"Isolated matmul contraction replacements",
    })
    chunks=["# Attention dispatch and einsum measurements"]
    for series,label in labels.items():
        group=[r for r in rows if r["series"]==series]
        if not group:continue
        chunks.extend((f"## {label}",table(
            ["MV/scalars","Case","Phase","Native ms","Candidate ms","Speedup × [95% CI]","Peak MiB","Bitwise output/first VJP"],
            [[f"{r['mv']}/{r['scalar']}",r["case"],r["mode"],f"{r['native_ms']:.4f}",
              f"{r['optimized_ms']:.4f}",
              f"{r['median_paired_speedup']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}]",
              f"{r['native_peak_bytes']/2**20:.3f} → {r['optimized_peak_bytes']/2**20:.3f}",
              r["equal_observed_bits"]] for r in group]
        )))
    (HERE/"dispatch-tables.md").write_text("\n\n".join(chunks)+"\n")
    plt.style.use("seaborn-v0_8-whitegrid")
    fig,axes=plt.subplots(1,3,figsize=(10,3.3),layout="constrained")
    for ax,phase in zip(axes,("inference","forward","backward")):
        ax.axhline(1,color="#666",linewidth=1)
        for count,color,offset in ((1,"#00785f",-.05),(2,"#7766a4",.05)):
            rs=sorted([r for r in rows if r["series"]=="dispatch-micro-attention"
                       and r["case"]==f"sdpa-{count}" and r["mode"]==phase],key=lambda x:x["mv"])
            y=np.array([r["median_paired_speedup"] for r in rs])
            low,high=(np.array([r[k] for r in rs]) for k in ("ci_low","ci_high"))
            ax.errorbar(np.arange(len(rs))+offset,y,yerr=[y-low,high-y],fmt="o",
                        capsize=3,color=color,label=f"{count} sequence(s)")
        ax.set(title={"inference":"Inference","forward":"Training forward","backward":"Backward","train":"Forward + backward"}[phase],xticks=(0,1,2),xticklabels=("8/32","16/64","32/128"),xlabel="MV/scalars")
    axes[0].set_ylabel("Native / candidate wall time")
    axes[0].legend(frameon=False,fontsize=8)
    fig.savefig(HERE/"figures"/"dispatch-attention-micro.png",dpi=180)
    plt.close(fig)

    fig,axes=plt.subplots(1,4,figsize=(12,3.4),layout="constrained")
    for ax,phase in zip(axes,("inference","forward","backward","train")):
        ax.axhline(1,color="#666",linewidth=1)
        for series,color,offset,label in (
            ("dispatch-single","#00785f",.07,"Same process"),
        ):
            rs=sorted([r for r in rows if r["series"]==series and r["mode"]==phase],key=lambda x:x["mv"])
            if not rs:continue
            y=np.array([r["median_paired_speedup"] for r in rs])
            low,high=(np.array([r[k] for r in rs]) for k in ("ci_low","ci_high"))
            ax.errorbar([((8,16,32).index(r["mv"])+offset) for r in rs],y,
                        yerr=[y-low,high-y],fmt="o",capsize=3,color=color,label=label)
        ax.set(title={"inference":"Inference","forward":"Training forward","backward":"Backward","train":"Forward + backward"}[phase],xticks=(0,1,2),xticklabels=("8/32","16/64","32/128"),xlabel="MV/scalars")
    axes[0].set_ylabel("Native / candidate wall time")
    fig.suptitle("AB-GATr with alternating dispatch in one process", fontsize=11)
    fig.savefig(HERE/"figures"/"dispatch-network.png",dpi=180)
    plt.close(fig)

    profile=json.loads((RAW/"dispatch-profile.json").read_text())
    chunks=["# Warm AB-GATr einsum accounting","The CUDA column includes nested operators. The CPU self column excludes them."]
    chunks.append(table(
        ["MV/scalars","Operator","Calls","Self CPU ms","Inclusive CPU ms","Inclusive CUDA ms"],
        [[f"{r['width']}/{r['scalars']}",x["operator"],x["calls"],
          f"{x['self_cpu_us']/1000:.2f}",f"{x['total_cpu_us']/1000:.2f}",f"{x['total_cuda_us']/1000:.2f}"]
         for r in profile for x in r["operators"]]
    ))
    (HERE/"dispatch-profile.md").write_text("\n\n".join(chunks)+"\n")


if __name__=="__main__":
    main()
