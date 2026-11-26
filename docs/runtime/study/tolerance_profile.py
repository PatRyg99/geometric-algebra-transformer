"""Dispatcher FLOPs plus GPU kernel counts for native and accepted AB-GATr paths."""
import argparse
from contextlib import ExitStack
import gc
import json
from pathlib import Path

import torch
from network_compare import make_model,prepare,setup_device
from tolerance_candidates import activate

PROFILES={'native':'native','prior':'baseline',
          'norm':'norm_release','scalar':'norm_release+scalar_release',
          'flash':'norm_release+scalar_release+flash_aos+views',
          'graph':'norm_release+scalar_release+flash_aos+views+graph_release',
          'accepted_graph':'norm_release+views+graph_release'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkout',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--variants',default=','.join(PROFILES))
    args=p.parse_args()
    device=torch.device('cuda:0');setup_device(args.checkout,device)
    rows=[]
    for width in (8,16,32):
        model,data,config=make_model('gatr','config',width,1024,device)
        for label in args.variants.split(","):
            variant=PROFILES[label]
            for phase in ('inference','forward','backward','train'):
                model.train(phase!='inference')
                with ExitStack() as stack:
                    activate(stack,variant,model)
                    run=prepare(model,data,phase);run();model.zero_grad(set_to_none=True)
                    del run
                    run=prepare(model,data,phase)
                    torch.cuda.synchronize(device)
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                            torch.profiler.ProfilerActivity.CUDA],
                                                with_flops=True) as trace:
                        result=run()
                        torch.cuda.synchronize(device)
                    stats=trace.key_averages()
                    kernels=[e for e in trace.events() if str(e.device_type).endswith('CUDA')]
                    rows.append(dict(width=width,scalars=4*width,variant=label,case=phase,
                                     counted_dispatcher_flops=sum(e.flops or 0 for e in stats),
                                     cuda_events=len(kernels),
                                     cuda_kernel_us=sum(e.device_time_total for e in kernels),
                                     copy_calls=sum(e.count for e in stats if e.key=='aten::copy_'),
                                     top_operators=[dict(name=e.key,calls=e.count,cpu_us=e.cpu_time_total,
                                                         cuda_us=e.device_time_total,flops=e.flops)
                                                    for e in sorted(stats,key=lambda e:e.cpu_time_total,reverse=True)[:15]]))
                    del run,result,trace,stats,kernels
                    model.zero_grad(set_to_none=True)
                args.out.write_text(json.dumps(rows,indent=2)+'\n')
                print(width,label,phase,flush=True)
        del model,data
        gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':main()
