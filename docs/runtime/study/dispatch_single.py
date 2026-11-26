"""Alternate native attention and uniform SDPA in the same AB-GATr process."""
import argparse
import gc
import json
from pathlib import Path
import time

import torch

from network_compare import make_model, prepare, setup_device
from projection_network import snapshot, precision
from paired import digest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--repeats",type=int,default=25)
    parser.add_argument("--aa",action="store_true")
    args=parser.parse_args()
    device=torch.device(args.device)
    setup_device(args.checkout.resolve(),device)
    from gatr.utils import fused_cuda
    flags=frozenset(("attention","routing","norm"))
    variants=(flags, flags if args.aa else flags|{"sdpa"})
    rows=[]
    for width in (8,16,32):
        for phase in ("inference","forward","backward","train"):
            model,data,config=make_model("gatr","config",width,1024,device)
            torch.use_deterministic_algorithms(True)
            snapshots=[]
            for feature_set in variants:
                fused_cuda._REQUESTED=feature_set
                snapshots.append(snapshot(model,data,phase))
            check=precision(*snapshots)
            configs=[dict(config,output=digest(x[0]),gradients=digest(x[1]),
                          precision=check,tf32_matmul=torch.backends.cuda.matmul.allow_tf32)
                     for x in snapshots]
            del snapshots
            torch.use_deterministic_algorithms(False)
            samples=[]
            for index in range(args.repeats+3):
                pair=[None,None]
                for side in ((0,1) if index%2 else (1,0)):
                    fused_cuda._REQUESTED=variants[side]
                    model.zero_grad(set_to_none=True)
                    live=torch.cuda.memory_allocated(device)
                    run=prepare(model,data,phase)
                    torch.cuda.synchronize(device)
                    base=torch.cuda.memory_allocated(device)
                    torch.cuda.reset_peak_memory_stats(device)
                    start=time.perf_counter_ns()
                    value=run()
                    if phase=="train":
                        model.zero_grad(set_to_none=True)
                    torch.cuda.synchronize(device)
                    pair[side]=dict(ms=(time.perf_counter_ns()-start)/1e6,
                                    peak_bytes=torch.cuda.max_memory_allocated(device)-base,
                                    retained_graph_bytes=base-live)
                    del run,value
                    model.zero_grad(set_to_none=True)
                if index>=3:
                    samples.append(pair)
            rows.append(dict(width=width,scalars=4*width,case=f"{phase}-sdpa",
                             config=configs,samples=samples))
            args.out.write_text(json.dumps(rows,indent=2)+"\n")
            print(width,phase,"same process",flush=True)
            del model,data
            gc.collect()
            torch.cuda.empty_cache()


if __name__=="__main__":
    main()
