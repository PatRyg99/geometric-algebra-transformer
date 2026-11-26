"""Render the projection optimization experiments and end-to-end precision checks."""
import argparse
import csv
import json
from statistics import median

import matplotlib.pyplot as plt
import numpy as np

from summarize import FIG, HERE, MIB, RAW, WIDTHS, summarize, table

NETWORK_FILES = (
    "projection-network-exact", "projection-network-experiments", "projection-adjoint", "projection-adjoint-direct",
    "projection-fusion", "projection-release-final", "projection-scale", "projection-second-step", "projection-aa", "projection-release-fp32-inference",
)
MICRO_FILES = ("projection-micro", "projection-adjoint-micro", "projection-ordered-micro", "projection-compile-final")
PHASES = ("inference","forward","backward","train")
NAMES = dict(explicit="Explicit BMM layout",inject="Owning-buffer correction",pack="Triton dense packing",
             ordered_pack="Ordered-FMA packing",compact="Compact blade BMM",scalar="Joint scalar projections",adjoint="Dense custom adjoint",
             grouped="Joint key/value projections",prepared="Prepared static weights",compile="Compiled BMM projection",
             upt="AB-UPT dense linear",upt_config="AB-UPT 192",upt_features="AB-UPT feature control",
             release="Integrated exact changes")
TITLES = {"inference":"Warm inference","forward":"Training forward","backward":"Standalone backward","train":"Forward + backward"}


def read(name):
    return json.loads((RAW/f"{name}.json").read_text())


def write_csv(name, rows):
    with (HERE/name).open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def full_model():
    rows=[]
    for name in NETWORK_FILES:
        data=read(name)
        assert {r["width"] for r in data}==set(WIDTHS),name
        assert all({r["width"] for r in data if r["case"]==case}==set(WIDTHS) for case in {r["case"] for r in data})
        for r in data:
            phase,mode=r["case"].split("-",1)
            baseline,candidate=r["config"]
            p=candidate["precision"]
            equal=None if p is None else (baseline["output"],baseline["gradients"])==(candidate["output"],candidate["gradients"])
            row=summarize(name,r,phase,r["samples"],equal)
            row.update(variant=mode,params_baseline=baseline["params"],params_candidate=candidate["params"],
                       candidate_real_features=candidate["real_features"])
            for key in ("outputs","gradients"):
                for field in ("unequal_bits","elements","max_absolute","rmse","gradient_presence_differences"):
                    row[f"{key}_{field}"]=(p[key] or {}).get(field,"") if p is not None else ""
            for field in ("resident_pack_bytes","preparation_ms","prepared_layers","grouped_attention_layers"):
                row[field]=candidate.get(field,"")
            rows.append(row)
    return rows


def micro():
    rows=[]
    for name in MICRO_FILES:
        dataset=read(name)
        assert {r["width"] for r in dataset}==set(WIDTHS),name
        for r in dataset:
            a=r["precision"]
            valid="" if a is None else not any(v["unequal_bits"] for key in ("outputs","gradients") for v in a[key])
            for phase in ("inference","forward","backward"):
                raw=dict(r,case=r["shape"])
                row=summarize(name,raw,phase,r[phase],valid)
                row.update(variant=r["variant"],input_channels=r["input_channels"],output_channels=r["output_channels"],
                           native_tape_bytes=int(median(v[0]["tape_bytes"] for v in r[phase])),
                           candidate_tape_bytes=int(median(v[1]["tape_bytes"] for v in r[phase])))
                for key in ("outputs","gradients"):
                    row[f"{key}_unequal_bits"]=sum(q["unequal_bits"] for q in a[key]) if a else ""
                    row[f"{key}_max_abs"]=max((q["max_absolute"] or 0) for q in a[key]) if a else ""
                rows.append(row)
    return rows


def timing_line(r):
    k=lambda c:f"{r[c]:.3f}"
    return [NAMES[r["variant"]],f"{r['mv']}/{r['scalar']}",TITLES[r["mode"]],
            k("native_ms"),k("optimized_ms"),f"{k('median_paired_speedup')} [{k('ci_low')}, {k('ci_high')}]",
            f"{r['native_peak_bytes']/MIB:.3f} → {r['optimized_peak_bytes']/MIB:.3f}",
            r["equal_observed_bits"]]


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.parse_args()
    network=full_model()
    layer=micro()
    write_csv("projection-network.csv",network)
    write_csv("projection-layer.csv",layer)

    intro=["# Projection measurement tables",
           "Times are synchronized CUDA wall medians. Widths are multivector/scalars. Paired "
           "ratios and 95% intervals use alternating samples. Peak memory means additional "
           "allocated memory above the phase entry state. Backward also reports live tape "
           "bytes in the CSV. Precision fields compare deterministic AB-GATr runs. AB-UPT "
           "implements a different function with a separate parameterization."]
    header=["Strategy","MV/scalars","Phase","Prior AB-GATr ms","Candidate ms","Paired ratio × [95% CI]","Peak MiB","Bitwise equal"]
    for title, series in [
        ("Integrated changes at 1,024 volume nodes","projection-release-final"),
        ("Integrated changes at 2,048 volume nodes","projection-scale"),
        ("Identical-build timing control","projection-aa"),
        ("Earlier revision with explicit BMM inference","projection-release-fp32-inference"),
        ("Individual exact prototypes","projection-network-exact"),
        ("Owning-buffer commit against explicit-BMM commit","projection-second-step"),
        ("Dense custom adjoint","projection-adjoint"),
        ("Dense adjoint against integrated exact changes","projection-adjoint-direct"),
        ("Grouped K/V and prepared weights","projection-fusion"),
        ("Alternative kernels and AB-UPT reference","projection-network-experiments")]:
        intro += [f"## {title}",table(header,[timing_line(r) for r in network if r["series"]==series])]
    intro += ["## Full-model output and gradient errors",
              table(["Mode","MV/scalars","Phase","Output bits different","Output max abs","Gradient bits different",
                     "Gradient max abs","Gradients present in only one side"],
                    [[NAMES[r["variant"]],f"{r['mv']}/{r['scalar']}",r["mode"],r["outputs_unequal_bits"],
                      r["outputs_max_absolute"],r["gradients_unequal_bits"],r["gradients_max_absolute"],
                      r["gradients_gradient_presence_differences"]] for r in network if r["outputs_elements"]!=""])]
    intro += ["## Shared projection layer at 1,536 tokens",
              table(header,[timing_line(r) for r in layer if r["case"]=="shared"])]
    profiles=[]
    for model in ("previous","explicit","release","upt"):
        for r in read("projection-profile-"+model):
            for phase in ("forward","backward"):
                traces=[v[phase] for v in r["records"]]
                op_names=traces[0]["operators"]
                profiles.append(dict(build=model,mv=r["width"],scalars=r["scalars"],phase=phase,
                                     gpu_records=median(t["activity_records"] for t in traces),
                                     gpu_activity_ms=median(t["activity_ms"] for t in traces),
                                     counted_flops=median(t["counted_flops"] for t in traces),
                                     **{k:median(t["operators"][k] for t in traces) for k in op_names}))
    write_csv("projection-profile.csv",profiles)
    intro += ["## Operator counts",
              table(["Build","MV/scalars","Phase","Counted GFLOPs","CUDA records","einsum","bmm","clone","copy_","CopySlices"],
                    [[r["build"],f"{r['mv']}/{r['scalars']}",r["phase"],f"{r['counted_flops']/1e9:.4f}",
                      r["gpu_records"],r["aten::einsum"],r["aten::bmm"],r["aten::clone"],r["aten::copy_"],
                      r["torch::autograd::CopySlices"]] for r in profiles])]
    intro += ["## Prepared weight storage",
              table(["MV/scalars","Layers","Preparation ms","Resident MiB"],
                    [[f"{r['mv']}/{r['scalar']}",r["prepared_layers"],f"{r['preparation_ms']:.2f}",
                      f"{r['resident_pack_bytes']/MIB:.2f}"] for r in network if r["variant"]=="prepared"])]
    release = {(r["mv"],r["mode"]):r for r in network if r["series"]=="projection-release-final"}
    assert len(release) == 12
    assert all(v["equal_observed_bits"] for v in release.values())
    assert all(v["equal_observed_bits"] for v in network if v["series"]=="projection-scale")
    assert read("projection-training-previous") == read("projection-training-final")
    for w in WIDTHS:
        for phase in ("forward","backward"):
            before=next(r for r in profiles if r["build"]=="previous" and r["mv"]==w and r["phase"]==phase)
            after=next(r for r in profiles if r["build"]=="release" and r["mv"]==w and r["phase"]==phase)
            assert before["counted_flops"] == after["counted_flops"]
    summary = ["## Measured runtime",
               "The table uses the final grad-enabled-only revision. AB-UPT timings come from "
               "a separate paired comparison using the same inputs and architecture fixture.",
               table(["MV/scalars","Warm inference ms","Training forward ms","Backward only ms",
                      "Forward + backward ms","Combined paired speedup","AB-UPT 192 combined ms"],
                     [[f"{w}/{4*w}",
                       *[f"{release[w,p]['native_ms']:.1f} → {release[w,p]['optimized_ms']:.1f}" for p in PHASES],
                       f"{release[w,'train']['median_paired_speedup']:.3f}× "
                       f"[{release[w,'train']['ci_low']:.3f}, {release[w,'train']['ci_high']:.3f}]",
                       f"{next(v['optimized_ms'] for v in network if v['variant']=='upt_config' and v['mv']==w and v['mode']=='train'):.1f}"]
                      for w in WIDTHS]),
               "![Projection runtime by width for prior and optimized AB-GATr and AB-UPT](study/figures/projection-network.png)",
               "All deterministic model output and parameter-gradient hashes matched, including "
               "the 2,048-node checks. The optimizer trajectory file is identical across revisions "
               "for all three widths and both model configurations. The first commit eliminates 184 "
               "einsum calls in the traced training forward. The full patch eliminates 368 CopySlices "
               "backward nodes and reduces backward clones from 902 to 765. Counted arithmetic "
               "matches at every width and phase.",
               "[Full tables with p95 and uncertainty](study/projection-tables.md) · "
               "[Operator counts](study/projection-profile.csv) · [Strategy comparison graph](study/figures/projection-strategies.png)"]
    report=HERE.parent/"projections.md"
    content=report.read_text()
    start,end="<!-- projection-summary -->","<!-- projection-summary-end -->"
    block=start+"\n\n"+"\n\n".join(summary)+"\n\n"+end
    if start in content:
        content=content[:content.index(start)]+block+content[content.index(end)+len(end):]
    else:
        content=content.replace("## Implementation",block+"\n\n## Implementation",1)
    report.write_text(content)
    (HERE/"projection-tables.md").write_text("\n\n".join(intro)+"\n")

    fig,axes=plt.subplots(1,4,figsize=(12,3.5),layout="constrained")
    for ax,phase in zip(axes,PHASES):
        a=sorted([r for r in network if r["series"]=="projection-release-final" and r["mode"]==phase],key=lambda r:r["mv"])
        b=sorted([r for r in network if r["variant"]=="upt_config" and r["mode"]==phase],key=lambda r:r["mv"])
        x=np.arange(3)
        for i,(label,key,values) in enumerate([("Prior AB-GATr","native_ms",a),
                ("Optimized AB-GATr","optimized_ms",a),("AB-UPT 192","optimized_ms",b)]):
            ax.bar(x+(i-1)*.24,[v[key] for v in values],width=.23,label=label,
                   color=("#4f607a","#008675","#d7873a")[i])
        ax.set(title=TITLES[phase],xticks=x,xticklabels=["8/32","16/64","32/128"],xlabel="MV/scalars")
        ax.grid(axis="y",alpha=.2)
    axes[0].set_ylabel("Median wall time (ms)")
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside upper center",ncols=3,frameon=False)
    fig.savefig(FIG/"projection-network.png",dpi=185)
    plt.close(fig)

    fig,axes=plt.subplots(1,3,figsize=(12,4.1),layout="constrained",sharey=True)
    picked=[m for m in NAMES if m not in ("release","upt","upt_config","upt_features","compile","ordered_pack")]
    for ax,w in zip(axes,WIDTHS):
        for j,p in enumerate(PHASES):
            pool={r["variant"]:r for r in network if r["mv"]==w and r["mode"]==p and r["variant"] in picked}
            idx=[i for i,m in enumerate(picked) if m in pool]
            fit=[pool[picked[i]] for i in idx]
            xs=[r["median_paired_speedup"] for r in fit]
            ax.scatter(xs,np.array(idx)+(j-1.5)*.15,label=TITLES[p],s=25)
        ax.axvline(1,ls="--",color="#666666",lw=1)
        ax.set(yticks=range(len(picked)),yticklabels=[NAMES[m] for m in picked],
               title=f"{w}/{4*w}",xlabel="Prior / candidate runtime (×)")
    axes[0].invert_yaxis()
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside upper center",ncols=3,frameon=False)
    fig.savefig(FIG/"projection-strategies.png",dpi=185)
    plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(8.8,3.45),layout="constrained")
    for ax,title,rows in [
        (axes[0],"Shared projection backward", [r for r in layer if r["variant"]=="inject"
                                                and r["case"]=="shared" and r["mode"]=="backward"]),
        (axes[1],"AB-GATr full forward + backward", [release[w,"train"] for w in WIDTHS])]:
        x=np.arange(3)
        for i,(label,key,color) in enumerate([("Prior","native_peak_bytes","#4f607a"),
                                              ("Optimized","optimized_peak_bytes","#008675")]):
            ax.bar(x+(i-.5)*.32,[r[key]/MIB for r in rows],width=.3,label=label,color=color)
        ax.set(title=title,xticks=x,xticklabels=["8/32","16/64","32/128"],xlabel="MV/scalars")
        ax.grid(axis="y",alpha=.2)
    axes[0].set_ylabel("Additional allocated peak (MiB)")
    axes[0].legend(frameon=False)
    fig.savefig(FIG/"projection-memory.png",dpi=185)
    plt.close(fig)


if __name__=="__main__":
    main()
