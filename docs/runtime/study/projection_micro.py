"""Paired primitive, full equivariant layer and AB-UPT dense projection microbenchmarks."""
import argparse
import json
from pathlib import Path
import time

import torch

from network_compare import setup_device
from paired import WIDTHS
from projection_candidates import make_layer_call


def differences(ref, observed):
    typ = {2: torch.int16, 4: torch.int32, 8: torch.int64}[ref.element_size()]
    a,b = ref.detach().contiguous(),observed.detach().contiguous()
    diff = (a.double()-b.double()).abs()
    finite = a.isfinite() & b.isfinite()
    return dict(elements=a.numel(), unequal_bits=(a.view(typ)!=b.view(typ)).count_nonzero().item(),
                max_absolute=diff[finite].max().item() if finite.any() else None,
                rmse=diff[finite].square().mean().sqrt().item() if finite.any() else None,
                special_value_differences=((a.isnan()!=b.isnan()) | (a.isinf()!=b.isinf())).count_nonzero().item())


def run_pair(operators, parameters, device, repeats):
    def flat(y):
        return y if isinstance(y,tuple) else (y,)

    outputs = [flat(op()) for op in operators]
    grads = []
    seeds = [tuple(torch.randn_like(t) for t in outputs[0])]
    seeds.append(seeds[0] if all(a.shape==b.shape for a,b in zip(*outputs)) and len(outputs[0])==len(outputs[1])
                 else tuple(torch.ones_like(t) for t in outputs[1]))
    for j,result in enumerate(outputs):
        grads.append(torch.autograd.grad(result,parameters[j],seeds[j],allow_unused=True))
    sizes = [[list(t.shape) for t in result] for result in outputs]
    precision = None if sizes[0]!=sizes[1] else dict(
        outputs=[differences(a,b) for a,b in zip(*outputs)],
        gradients=[differences(a,b) for a,b in zip(*grads) if a is not None and b is not None],
        strides_same=[a.stride()==b.stride() for a,b in zip(*outputs)])
    del outputs,grads
    result = dict(sizes=sizes,precision=precision)
    for phase in ("inference","forward","backward"):
        pairs = []
        for n in range(repeats+2):
            sample=[None,None]
            for j in (range(2) if n%2==0 else reversed(range(2))):
                if phase=="backward":
                    before = torch.cuda.memory_allocated(device)
                    y = flat(operators[j]())
                    tape = torch.cuda.memory_allocated(device)-before
                else:
                    tape = 0
                torch.cuda.synchronize(device)
                base = torch.cuda.memory_allocated(device)
                torch.cuda.reset_peak_memory_stats(device)
                start = time.perf_counter_ns()
                if phase=="backward":
                    value = torch.autograd.grad(y,parameters[j],seeds[j],allow_unused=True)
                elif phase=="inference":
                    with torch.no_grad():
                        value = operators[j]()
                else:
                    value = operators[j]()
                torch.cuda.synchronize(device)
                sample[j]=dict(ms=(time.perf_counter_ns()-start)/1e6,
                               peak_bytes=torch.cuda.max_memory_allocated(device)-base, tape_bytes=tape)
                del value
                if phase=="backward":
                    del y
            if n>=2:
                pairs.append(sample)
        result[phase]=pairs
    return result


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkout",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--device",default="cuda:1")
    cli.add_argument("--strategies",default="explicit,inject,pack,compact,scalar,upt")
    cli.add_argument("--repeats",type=int,default=15)
    args=cli.parse_args()
    device=torch.device(args.device)
    setup_device(args.checkout.resolve(),device)
    torch._dynamo.config.cache_size_limit = 128
    from gatr.layers.linear import EquiLinear
    from src.vascul_aid.models.nn.abupt.modules.attention.dot_product_attention import DotProductAttention

    rows=[]
    for width in WIDTHS:
        for label,tokens,ic,oc in (("shared",1536,width,width),("query",1536,width+1,2*width),
                                  ("kv",384,width+1,width//2),("head",512,width,1)):
            torch.manual_seed(width+6017)
            layer=EquiLinear(ic,oc,4*ic,4*oc).to(device)
            x=torch.randn(tokens,ic,16,device=device,requires_grad=True)
            s=torch.randn(tokens,4*ic,device=device,requires_grad=True)
            ref=lambda: layer(x,s)
            inputs=(x,s,*layer.parameters())
            for mode in args.strategies.split(","):
                if mode=="upt":
                    # Same token and stored input/output feature dimensions, ordinary UPT nn.Linear.
                    dense=DotProductAttention(dim=20*ic,num_heads=1).qkv
                    if dense.out_features != 20*oc:
                        dense=torch.nn.Linear(20*ic,20*oc)
                    dense=dense.to(device)
                    u=torch.cat((x.detach().flatten(-2),s.detach()),dim=-1).requires_grad_()
                    compare=lambda: dense(u)
                    params=(u,*dense.parameters())
                else:
                    compare=make_layer_call(layer,x,s,mode)
                    params=inputs
                data=run_pair((ref,compare),(inputs,params),device,args.repeats)
                row=dict(width=width,scalars=4*width,shape=label,tokens=tokens,input_channels=ic,output_channels=oc,
                         variant=mode,**data)
                rows.append(row)
                args.out.write_text(json.dumps(rows,indent=2)+"\n")
                print(width,label,mode,[p["unequal_bits"] for p in (data["precision"] or {}).get("outputs",[])],flush=True)


if __name__=="__main__":
    main()
