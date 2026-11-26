"""Tables and figures for the AB-GATr / AB-UPT component comparison."""
from collections import defaultdict
import csv
import json
from statistics import median

import matplotlib.pyplot as plt
import numpy as np

from summarize import FIG, HERE, MIB, RAW, WIDTHS, summarize, table

PHASES = ("inference", "forward", "backward", "train")
PHASE_LABELS = ("Warm inference", "Training forward", "Backward only", "Forward + backward")
COMPONENTS = {
    "MLP / stem / head linear":"Feedforward/stem/head projections",
    "Attention projections":"Attention projections",
    "Normalization":"Normalization",
    "Geometric attention feature assembly":"Geometric attention features",
    "Attention kernel and dispatch":"Attention kernel and dispatch",
    "Attention layout and indexing":"Attention layout and indexing",
    "Position/rotary embedding":"Position/rotary embedding",
    "MLP gates and layout":"MLP gates and layout",
    "Equivariant join":"Equivariant join",
    "Geometric product":"Geometric product",
    "Block mask construction":"Block mask construction",
    "Pooling and graph assembly":"Pooling and graph assembly",
    "Token/feature routing":"Token routing, residuals and gradient accumulation",
    "Token/feature routing and residuals":"Token routing, residuals and gradient accumulation",
}


def read(name):
    return json.loads((RAW/f"{name}.json").read_text())


def summarize_timings():
    result = {}
    for series, n in (("config",1024),("controls",1024),("mask-control",1024),("size-2048",2048)):
        rows = read("network-"+series)
        assert len(rows) == (24 if series=="controls" else 12)
        for raw in rows:
            p, variant = raw["case"].split("-")
            if series=="mask-control":
                variant = "mask-control"
            a,b = raw["config"]
            assert a["output_shapes"] == b["output_shapes"]
            row = summarize(series,raw,p,raw["samples"],a["output"]==b["output"])
            row.update(gatr_params=a["params"], candidate_params=b["params"], candidate_features=b["real_features"],
                       variant=variant, domain_nodes=n)
            result[n,variant,p,raw["width"]] = row
    assert len(result) == 60
    return result


def summarize_traces():
    result = {}
    for name in ("gatr","upt-config","upt-features","upt-parameters"):
        for raw in read("network-profile-"+name):
            assert len(raw["traces"]) == 3
            assert all(.99 < t["cuda_activity_linked_fraction"] < 1.01 for t in raw["traces"])
            for phase in ("forward","backward"):
                traces = [r["phases"][phase] for r in raw["traces"]]
                result[name,raw["width"],phase] = traces
    assert len(result) == 24
    return result


def grouping(traces, key, rename=None):
    result = defaultdict(list)
    for trace in traces:
        d = defaultdict(float)
        for r in trace["rows"]:
            value = r[key]
            if rename:
                value = rename.get(value,value)
            d[value] += r["gpu_ms"]
        for value in d.keys() | result.keys():
            result[value].append(d[value])
    return {k:median([0.]*(len(traces)-len(v))+v) for k,v in result.items()}


def csv_file(fname, rows):
    with (HERE/fname).open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def timings_table(t, tokens, variant):
    rows = []
    for w in WIDTHS:
        for p,label in zip(PHASES,PHASE_LABELS):
            r = t[tokens,variant,p,w]
            rows.append([f"{w}/{4*w}", label, f"{r['native_ms']:.1f}", f"{r['optimized_ms']:.1f}",
                         f"{r['median_paired_speedup']:.2f} [{r['ci_low']:.2f}, {r['ci_high']:.2f}]",
                         f"{r['native_peak_bytes']/MIB:.1f} → {r['optimized_peak_bytes']/MIB:.1f}"])
    return table(["MV/scalars","Phase","AB-GATr ms","Comparison ms","Paired speedup × [95% CI]","Peak MiB"],rows)


def main():
    timings = summarize_timings()
    traces = summarize_traces()
    shapes = read("network-attention-shapes")
    assert len(shapes) == 12
    assert {sum(v["token_pairs"] for v in r["shapes"]) for r in shapes} == {3555328}
    csv_file("network-timings.csv",list(timings.values()))
    profile_rows = []
    attribution = []
    shape_rows = []
    configs = []
    for (name,w,p),samples in traces.items():
        for count,sample in enumerate(samples):
            for r in sample["rows"]:
                profile_rows.append(dict(model=name,mv=w,scalars=4*w,phase=p,trace=count+1,**r))
        def tot(trace,key):
            return sum(r.get(key,0) for r in trace["rows"])
        attribution.append([name,f"{w}/{4*w}",p,f"{median(tot(s,'gpu_ms') for s in samples):.2f}",
                            f"{median(tot(s,'gpu_records') for s in samples):.0f}",
                            f"{median(sum(s['sync_calls'].values()) for s in samples):.0f}",
                            f"{median(tot(s,'aten::nonzero') for s in samples):.0f}",
                            f"{median(tot(s,'counted_flops') for s in samples)/1e9:.3f}"])
    fields = sorted({k for r in profile_rows for k in r})
    csv_file("network-profile.csv",[{k:r.get(k,0) for k in fields} for r in profile_rows])
    for r in shapes:
        ss=r["shapes"]
        shape_rows.append([r["architecture"]+"/"+r["variant"],f"{r['width']}/{r['scalars']}",r["config"]["heads"],
                           ", ".join(map(str,sorted({e["qk_head_dim"] for e in ss}))),
                           sum(e["calls"] for e in ss),sum(e["token_pairs"] for e in ss),
                           f"{sum(e['dot_product_flops'] for e in ss)/1e9:.3f}"])
        configs.append([r["architecture"]+"/"+r["variant"],f"{r['width']}/{r['scalars']}",
                        r["config"]["real_features"],r["config"]["heads"],f"{r['config']['params']:,}"])

    doc = ["# AB-GATr and AB-UPT measurement tables", "## Model configurations",
           table(["Model","AB-GATr MV/scalars","Real hidden features","Heads","Trainable parameters"], configs)]
    for tokens, variant in ((1024,"config"),(1024,"parameters"),(1024,"features"),(2048,"config"),(1024,"mask-control")):
        doc += [f"## {variant} · {tokens:,} domain nodes",timings_table(timings,tokens,variant)]
    doc += ["## Physical CUDA activity and PyTorch-counted FLOPs",
            table(["Model","MV/scalars","Phase","GPU ms","CUDA activities","Stream syncs","nonzero calls",
                   "Counted GFLOPs"],attribution),
            "## Actual attention dispatch shapes",
            table(["Model","MV/scalars","Heads","Q/K head dimensions","Calls","Valid token pairs before head expansion",
                   "Nominal forward attention GFLOPs"],shape_rows)]
    models = ("gatr","upt-config","upt-parameters","upt-features")
    for dimension, rename, title in (("component",COMPONENTS,"Components"),("stage",None,"Architecture stages")):
        doc += [f"## {title}"]
        for width in WIDTHS:
            keys = [(m,width,p) for m in models for p in ("forward","backward")]
            g = [grouping(traces[k],dimension,rename) for k in keys]
            names = sorted(set().union(*g),key=lambda k:-(g[0].get(k,0)+g[1].get(k,0)))
            columns = [f"{m} {'fwd' if p=='forward' else 'bwd'} ms" for m,_,p in keys]
            doc += [f"### {width}/{4*width}",
                    table([dimension.capitalize(),*columns],[[k,*[f"{v.get(k,0):.2f}" for v in g]] for k in names])]
    (HERE/"network-tables.md").write_text("\n\n".join(doc)+"\n")
    FIG.mkdir(exist_ok=True)
    colors = ("#375477","#1b8377","#806da5","#d88631")
    fig,axes=plt.subplots(1,4,figsize=(12,3.6),layout="constrained")
    for ax, p, label in zip(axes,PHASES,PHASE_LABELS):
        x=np.arange(3)
        for j,(name,variant,key) in enumerate((("AB-GATr","config","native_ms"),
                    ("AB-UPT 192","config","optimized_ms"),("AB-UPT similar parameters","parameters","optimized_ms"),
                    ("AB-UPT same features","features","optimized_ms"))):
            values = [timings[1024,variant,p,w][key] for w in WIDTHS]
            ax.bar(x+(j-1.5)*.20, values,width=.19,label=name,color=colors[j])
        ax.set(title=label,xticks=x,xticklabels=["8/32","16/64","32/128"],xlabel="MV/scalars")
        ax.grid(axis="y",alpha=.2)
    axes[0].set_ylabel("Median wall time (ms)")
    handles,labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside upper center",ncols=4,frameon=False)
    fig.savefig(FIG/"abgatr-abupt-wall-time.png",dpi=185)
    plt.close(fig)

    fig,axes=plt.subplots(2,3,figsize=(12.4,6.6),layout="constrained")
    component_colors = plt.get_cmap("tab20").colors
    for i,p in enumerate(("forward","backward")):
        for j,w in enumerate(WIDTHS):
            ax = axes[i,j]
            group=[grouping(traces[m,w,p],"component",COMPONENTS) for m in models]
            offsets=np.zeros(len(group))
            for k,c in enumerate(dict.fromkeys(COMPONENTS.values())):
                values=[v.get(c,0) for v in group]
                ax.barh(np.arange(len(group)), values,left=offsets,color=component_colors[k],label=c)
                offsets += values
            ax.set(yticks=range(4),yticklabels=["AB-GATr","UPT 192","UPT params","UPT features"] if j==0 else [],
                   title=f"{p.capitalize()} · {w}/{4*w}",xlabel="CUDA activity (ms)")
            ax.invert_yaxis()
    handles,labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncols=3,fontsize=8,frameon=False)
    fig.savefig(FIG/"abgatr-abupt-components.png",dpi=185)
    plt.close(fig)


if __name__ == "__main__":
    main()
