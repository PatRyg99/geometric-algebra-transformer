"""Same-process alternating complete AB-GATr and AB-UPT reference timings."""
import argparse
from contextlib import ExitStack
import gc
import json
from pathlib import Path
import time

import torch
from network_compare import make_model,prepare,setup_device,task_outputs
from tolerance_candidates import activate

PROFILE='norm_release+views+graph_release'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkout',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--repeats',type=int,default=21)
    args=p.parse_args()
    device=torch.device('cuda:0')
    setup_device(args.checkout,device)
    rows=[]
    for width in (8,16,32):
        for variant in ('config','features'):
            a,da,ca=make_model('gatr','config',width,1024,device)
            b,db,cb=make_model('upt',variant,width,1024,device)
            for phase in ('inference','forward','backward','train'):
                a.train(phase!='inference');b.train(phase!='inference')
                samples=[]
                for n in range(args.repeats+2):
                    pair=[None,None]
                    for side in ((0,1) if n%2 else (1,0)):
                        model,data=(a,da) if side==0 else (b,db)
                        with ExitStack() as stack:
                            if side==0:activate(stack,PROFILE,model)
                            model.zero_grad(set_to_none=True)
                            run=prepare(model,data,phase)
                            torch.cuda.synchronize(device)
                            base=torch.cuda.memory_allocated(device)
                            torch.cuda.reset_peak_memory_stats(device)
                            start=time.perf_counter_ns()
                            out=run()
                            if phase=='train':model.zero_grad(set_to_none=True)
                            torch.cuda.synchronize(device)
                            pair[side]=dict(ms=(time.perf_counter_ns()-start)/1e6,
                                            peak_bytes=torch.cuda.max_memory_allocated(device)-base)
                            del out,run
                            model.zero_grad(set_to_none=True)
                    if n>=2:samples.append(pair)
                rows.append(dict(width=width,scalars=4*width,case=phase,variant=variant,
                                 tokens=1024,gatr_config=ca,upt_config=cb,samples=samples))
                args.out.write_text(json.dumps(rows,indent=2)+'\n')
                print(width,variant,phase,flush=True)
            del a,b,da,db
            gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':main()
