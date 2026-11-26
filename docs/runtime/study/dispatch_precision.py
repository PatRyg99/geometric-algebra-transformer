"""Record first and second derivatives of alternatives to cached einsum."""
import argparse
import json
from pathlib import Path

import torch

from dispatch_candidates import contract
from network_compare import setup_device
from projection_micro import differences


def matmul_contract(basis, x, y, output_first):
    n=x.shape[-1]
    pairs=x.unsqueeze(-1)*y.unsqueeze(-2)
    leading=pairs.shape[:-2]
    matrix=basis.reshape(basis.shape[0],n*n) if output_first else basis.permute(2,0,1).reshape(basis.shape[-1],n*n)
    return (pairs.reshape(-1,n*n) @ matrix.transpose(0,1)).reshape(*leading,matrix.shape[0])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkout",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",default="cuda:0")
    args=p.parse_args()
    device=torch.device(args.device)
    setup_device(args.checkout.resolve(),device)
    from gatr.primitives.attention import _build_dist_basis
    from gatr.primitives.bilinear import _load_bilinear_basis
    from gatr.utils.einsum import gatr_einsum,_einsum_with_path
    torch.use_deterministic_algorithms(True)
    torch.autograd.set_multithreading_enabled(False)
    rows=[]
    for width in (8,16,32):
        for kind in ("distance","gp","outer"):
            n=4 if kind=="distance" else 16
            for strided in (False,True):
                torch.manual_seed(width)
                x=torch.randn(1,17,width,n*(2 if strided else 1),device=device)
                x=x[...,::2] if strided else x
                x.requires_grad_()
                y=x if kind=="distance" else torch.randn_like(x,requires_grad=True)
                basis=_build_dist_basis(device,x.dtype)[0] if kind=="distance" else _load_bilinear_basis(kind,device)
                eq="xyz,...x,...y->...z" if kind=="distance" else "i j k, ... j, ... k -> ... i"
                inputs=(x,) if kind=="distance" else (x,y)

                def evaluate(op):
                    out=op()
                    first=torch.autograd.grad(out.square().sum()+(x.sin()*x).sum(),inputs,create_graph=True)
                    second=torch.autograd.grad(sum(t.sum() for t in first),inputs)
                    return out,first,second

                native=evaluate(lambda:gatr_einsum(eq,basis,x,y))
                candidates={
                    "native_repeat":lambda:gatr_einsum(eq,basis,x,y),
                    "explicit_bmm": lambda:contract(basis,x,y,kind!="distance"),
                    "matmul": lambda:matmul_contract(basis,x,y,kind!="distance"),
                    "fixed_path": lambda:_einsum_with_path(eq,basis,x,y,path=[1,2,0,1]),
                }
                for name,op in candidates.items():
                    output,first,second=evaluate(op)
                    rows.append(dict(width=width,scalars=4*width,kind=kind,strided=strided,
                                     candidate=name,output=differences(native[0],output),
                                     gradients=[differences(a,b) for a,b in zip(native[1],first)],
                                     second_gradients=[differences(a,b) for a,b in zip(native[2],second)]))
    args.out.write_text(json.dumps(rows,indent=2)+"\n")


if __name__=="__main__":
    main()
