"""Attribute einsum CPU setup separately from its nested CUDA GEMM work."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from unittest.mock import patch

import torch

from network_compare import make_model, setup_device, task_outputs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--device",default="cuda:0")
    args=parser.parse_args()
    device=torch.device(args.device)
    setup_device(args.checkout.resolve(),device)
    from gatr.primitives import attention
    rows=[]
    for width in (8,16,32):
        model,data,_=make_model("gatr","config",width,1024,device)
        model.train()
        for _ in range(2):
            initial = task_outputs(model(data))
            sum(t.square().mean() for t in initial).backward()
            model.zero_grad(set_to_none=True)
            del initial
        torch.cuda.synchronize(device)
        shapes=[]
        native=attention.scaled_dot_product_attention

        def capture(q,k,v,attn_mask=None):
            from xformers.ops.fmha import BlockDiagonalMask
            shapes.append(dict(q=list(q.shape),k=list(k.shape),v=list(v.shape),
                               equal=q.shape==k.shape==v.shape,
                               q_lengths=[b-a for a,b in attn_mask.q_seqinfo.intervals()]
                               if type(attn_mask) is BlockDiagonalMask else None))
            return native(q,k,v,attn_mask)
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],
            with_flops=True,
        ) as trace:
            with patch.object(attention,"scaled_dot_product_attention",capture):
                outputs=task_outputs(model(data))
                sum(t.square().mean() for t in outputs).backward()
            torch.cuda.synchronize(device)
        stats=trace.key_averages()
        tracked=("aten::einsum","aten::bmm","aten::mm","aten::addmm","aten::clone","aten::copy_")
        records=[dict(operator=e.key,calls=e.count,self_cpu_us=e.self_cpu_time_total,
                      total_cpu_us=e.cpu_time_total,self_cuda_us=e.self_device_time_total,
                      total_cuda_us=e.device_time_total,flops=e.flops)
                 for e in stats if e.key in tracked]
        rows.append(dict(width=width,scalars=4*width,operators=records,attention_shapes=shapes,
                         total_self_cpu_us=sum(e.self_cpu_time_total for e in stats)))
        args.out.write_text(json.dumps(rows,indent=2)+"\n")


if __name__=="__main__":
    main()
