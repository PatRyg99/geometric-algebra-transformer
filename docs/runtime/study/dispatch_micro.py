"""Paired attention-layout and contraction measurements."""
import argparse
import json
from pathlib import Path

import torch

from network_compare import setup_device
from dispatch_candidates import contract, uniform_attention
from projection_micro import run_pair


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--group",choices=("einsum","attention"),required=True)
    parser.add_argument("--matmul",action="store_true")
    args=parser.parse_args()
    device=torch.device(args.device)
    setup_device(args.checkout.resolve(),device)
    from gatr.primitives import attention
    from gatr.primitives.bilinear import _load_bilinear_basis
    from gatr.utils.einsum import gatr_einsum
    from xformers.ops.fmha import BlockDiagonalMask
    from xformers.ops import memory_efficient_attention

    rows=[]
    for width in (8,16,32):
        torch.manual_seed(width)
        torch.use_deterministic_algorithms(True)
        if args.group=="einsum":
            ops=[]
            for kind in ("distance","gp","outer"):
                n=4 if kind=="distance" else 16
                x=torch.randn(1,512,width,n,device=device,requires_grad=True)
                y=x if kind=="distance" else torch.randn_like(x,requires_grad=True)
                basis=attention._build_dist_basis(device,x.dtype)[0] if kind=="distance" else _load_bilinear_basis(kind,device)
                eq="xyz,...x,...y->...z" if kind=="distance" else "i j k, ... j, ... k -> ... i"
                params=(x,) if x is y else (x,y)
                native=lambda eq=eq,basis=basis,x=x,y=y:gatr_einsum(eq,basis,x,y)
                candidate=lambda basis=basis,x=x,y=y,first=kind!="distance":contract(basis,x,y,first)
                if args.matmul:
                    from dispatch_precision import matmul_contract
                    candidate=lambda basis=basis,x=x,y=y,first=kind!="distance":matmul_contract(basis,x,y,first)
                ops.append((kind,native,candidate,params))
        else:
            ops=[]
            for batches in (1,2):
                n=batches*256
                inputs=tuple(torch.randn(1,4,n,width*10,device=device,requires_grad=True) for _ in range(3))
                q,k,v=inputs
                mask=BlockDiagonalMask.from_seqlens([256]*batches,device=device)
                native=lambda inputs=inputs,mask=mask:memory_efficient_attention(
                    *(t.transpose(1,2).contiguous() for t in inputs),attn_bias=mask
                ).transpose(1,2)
                for mode in ("xformers_uniform","sdpa","sdpa_efficient"):
                    candidate=lambda q=q,k=k,v=v,mask=mask,mode=mode:uniform_attention(q,k,v,mask,mode)
                    ops.append((f"{mode}-{batches}",native,candidate,inputs))
        for name,native,candidate,params in ops:
            measurements=run_pair((native,candidate),(params,params),device,31)
            rows.append(dict(width=width,scalars=4*width,case=name,**measurements))
            args.out.write_text(json.dumps(rows,indent=2)+"\n")
            print(width,name,flush=True)


if __name__=="__main__":
    main()
