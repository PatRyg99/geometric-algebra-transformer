"""Paired isolated components at the accepted FP32 tolerance."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import torch
from network_compare import setup_device
from projection_micro import run_pair
from tolerance_candidates import activate
from tolerance_study import difference


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkout',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--repeats',type=int,default=31)
    args=p.parse_args()
    device=torch.device('cuda:0')
    setup_device(args.checkout,device)
    from gatr.layers.linear import EquiLinear
    from gatr.layers.mlp.mlp import GeoMLP
    from gatr.layers.mlp.config import MLPConfig
    from gatr.primitives import bilinear,normalization
    rows=[]
    for width in (8,16,32):
        torch.manual_seed(6017+width)
        x=torch.randn(1024,width,16,device=device,requires_grad=True)
        y=torch.randn_like(x,requires_grad=True)
        s=torch.randn(1024,4*width,device=device,requires_grad=True)
        ref=torch.randn(1,16,device=device,requires_grad=True)
        for label,variant in [('gp','flash_aos'),('norm','norm_release'),('linear','scalar_release'),
                              ('mlp','norm_release+views+graph_release'),
                              ('mlp_experimental','norm_release+scalar_release+flash_aos+views+graph_release')]:
            if label=='gp':
                function=lambda:bilinear.geometric_product(x,y)
                params=(x,y)
            elif label=='norm':
                function=lambda:normalization.equi_layer_norm(x)
                params=(x,)
            else:
                layer=(EquiLinear(width,width,4*width,4*width) if label=='linear' else
                       GeoMLP(MLPConfig(mv_channels=[width]*3,s_channels=[4*width]*3))).to(device)
                function=(lambda:layer(x,s)) if label=='linear' else (lambda:layer(x,s,ref))
                params=(x,s,*layer.parameters()) if label=='linear' else (x,s,ref,*layer.parameters())
            def candidate():
                with ExitStack() as stack:
                    activate(stack,variant)
                    return function()
            if label.startswith('mlp'):
                warm = candidate()
                gradients=torch.autograd.grad(warm,params,tuple(torch.ones_like(t) for t in warm),allow_unused=True)
                del warm,gradients
                torch.cuda.synchronize(device)
            data=run_pair((function,candidate),(params,params),device,args.repeats)
            # Random upstream validation includes each input and parameter gradient.
            aa=function();aa=aa if isinstance(aa,tuple) else (aa,)
            bb=candidate();bb=bb if isinstance(bb,tuple) else (bb,)
            seeds=tuple(torch.randn_like(t) for t in aa)
            ga=torch.autograd.grad(aa,params,seeds,allow_unused=True)
            gb=torch.autograd.grad(bb,params,seeds,allow_unused=True)
            numerical=[difference(a,b) for a,b in zip((*aa,*ga),(*bb,*gb))]
            flops=[]
            for operation in (function,candidate):
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],with_flops=True) as trace:
                    out=operation()
                flops.append(sum(e.flops or 0 for e in trace.key_averages()))
            row=dict(width=width,scalars=4*width,tokens=1024,case=label,variant=variant,
                     accepted=all(t['passed'] for t in numerical),numerical=numerical,
                     dispatcher_forward_flops=flops,**data)
            rows.append(row)
            args.out.write_text(json.dumps(rows,indent=2)+'\n')
            print(width,label,row['accepted'],flops,flush=True)

if __name__=='__main__':main()
