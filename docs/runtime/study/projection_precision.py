"""Check candidate semantics on adversarial weights, noncontiguous inputs and second gradients."""
import argparse
import json
from pathlib import Path

import torch

from network_compare import setup_device
from paired import WIDTHS
from projection_candidates import make_layer_call
from projection_micro import differences


def check(layer,x,s,mode):
    a=layer(x,s)
    b=make_layer_call(layer,x,s,mode)()
    seed=tuple(torch.randn(*v.shape,2,device=v.device)[...,0] for v in a)
    variables=(x,s,*layer.parameters())
    da,db=(torch.autograd.grad(y,variables,seed,create_graph=True,allow_unused=True) for y in (a,b))
    d2a,d2b=(torch.autograd.grad(sum(t.square().sum() for t in first if t is not None),
                                variables,allow_unused=True) for first in (da,db))
    def record(r,q):
        return [differences(i,j) for i,j in zip(r,q) if i is not None and j is not None]
    return dict(outputs=record(a,b),gradients=record(da,db),second_gradients=record(d2a,d2b),
                first_gradient_presence=sum((i is None)!=(j is None) for i,j in zip(da,db)),
                second_gradient_presence=sum((i is None)!=(j is None) for i,j in zip(d2a,d2b)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkout",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",default="cuda:0")
    args=p.parse_args()
    device=torch.device(args.device)
    setup_device(args.checkout.resolve(),device)
    from gatr.layers.linear import EquiLinear

    rows=[]
    for width in WIDTHS:
        for mode in ("explicit","inject","pack","ordered_pack","compact","scalar","adjoint"):
            for special in (False,True):
                torch.manual_seed(width+6017)
                layer=EquiLinear(width,width,4*width,4*width).to(device)
                x=torch.randn(2,17,width,32,device=device,requires_grad=True)[...,::2]
                s=torch.randn(2,17,4*width,device=device,requires_grad=True)
                if special:
                    with torch.no_grad():
                        x[0,0,0,:4]=torch.tensor([-0.,float("nan"),float("inf"),1e-40],device=device)
                        layer.weight[0,0,:4]=torch.tensor([-0.,float("inf"),0.,1e-40],device=device)
                        layer.weight[1,0,:4]=torch.tensor([-0.,1.,0.,1e-40],device=device)
                        layer.weight[2,0,:4]=torch.tensor([-0.,float("nan"),0.,1e-40],device=device)
                stats=check(layer,x,s,mode)
                rows.append(dict(width=width,scalars=4*width,mode=mode,special=special,**stats))
                print(width,mode,special,*[sum(t["unequal_bits"] for t in stats[k]) for k in
                      ("outputs","gradients","second_gradients")],flush=True)
    args.out.write_text(json.dumps(rows,indent=2)+"\n")


if __name__=="__main__":
    main()
