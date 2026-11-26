"""Count dense projection arithmetic and autograd copies in the real AB-GATr step."""
import argparse
from collections import Counter
from pathlib import Path
import json

import torch

from network_compare import make_model, setup_device, task_outputs
from paired import WIDTHS


def collect_trace(trace):
    counts={p:Counter() for p in ("forward","backward")}
    kernels={p:Counter() for p in counts}
    flop_counts={p:0 for p in counts}
    cpu = torch.autograd.DeviceType.CPU
    spans = {
        e.name.removeprefix("projection-"):e.time_range for e in trace.events()
        if e.device_type==cpu and e.name in ("projection-forward","projection-backward")
    }
    assert len(spans)==2
    for event in trace.events():
        if event.device_type != cpu:
            continue
        phase=next((name for name,span in spans.items() if span.start<=event.time_range.start<span.end),None)
        if phase is None:
            continue
        counts[phase][event.name]+=1
        kernels[phase]["activity_records"]+=len(event.kernels)
        kernels[phase]["activity_ms"]+=sum(k.duration for k in event.kernels)/1000
        if event.name in ("aten::clone","aten::copy_","aten::bmm","aten::einsum"):
            kernels[phase][event.name+"_activity_ms"]+=sum(k.duration for k in event.kernels)/1000
        flop_counts[phase]+=event.flops or 0
    tracked=("aten::einsum","aten::bmm","aten::clone","aten::copy_","aten::select",
             "aten::empty_like","aten::mm","aten::addmm","aten::add","torch::autograd::CopySlices",
             "autograd::engine::evaluate_function: torch::autograd::CopySlices","_AddScalarCorrection",
             "_AddScalarCorrectionBackward")
    return {p:dict(operators={k:counts[p][k] for k in tracked},counted_flops=flop_counts[p],**kernels[p])
            for p in counts}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkout",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--device",default="cuda:1")
    cli.add_argument("--model",choices=["gatr","upt"],default="gatr")
    args=cli.parse_args()
    device=torch.device(args.device)
    setup_device(args.checkout.resolve(),device)
    rows=[]
    for w in WIDTHS:
        m,data,config=make_model(args.model,"config",w,1024,device)
        m.train()
        def loss():
            return sum(t.square().mean() for t in task_outputs(m(data)))
        for _ in range(2):
            loss().backward()
            m.zero_grad(set_to_none=True)
        torch.cuda.synchronize(device)
        records=[]
        for _ in range(3):
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                   torch.profiler.ProfilerActivity.CUDA],
                                        with_flops=True) as trace:
                with torch.profiler.record_function("projection-forward"):
                    objective=loss()
                with torch.profiler.record_function("projection-backward"):
                    objective.backward()
                    torch.cuda.synchronize(device)
            records.append(collect_trace(trace))
            m.zero_grad(set_to_none=True)
        rows.append(dict(width=w,scalars=4*w,model=args.model,config=config,records=records))
        args.out.write_text(json.dumps(rows,indent=2)+"\n")
        print(args.model,w,flush=True)


if __name__=="__main__":
    main()
