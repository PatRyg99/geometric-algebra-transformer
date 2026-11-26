"""Stress arbitrary unnormalized adjoints before selecting a deployment profile."""
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import torch
from network_compare import setup_device
from tolerance_candidates import activate
from tolerance_study import difference

setup_device(Path('geometric-algebra-transformer').resolve(),torch.device('cuda:0'))
from gatr.layers.mlp import GeoMLP,MLPConfig
from gatr.layers.linear import EquiLinear
rows=[]
for width in (8,16,32):
    torch.manual_seed(6017+width)
    x=torch.randn(1024,width,16,device='cuda',requires_grad=True)
    s=torch.randn(1024,4*width,device='cuda',requires_grad=True)
    ref=torch.randn(1,16,device='cuda',requires_grad=True)
    for component in ('linear','mlp'):
        module=(EquiLinear(width,width,4*width,4*width) if component=='linear' else
                GeoMLP(MLPConfig(mv_channels=[width]*3,s_channels=[4*width]*3))).cuda()
        args=(x,s) if component=='linear' else (x,s,ref)
        targets=(*args,*module.parameters())
        original=module(*args)
        upstream=tuple(torch.randn_like(t) for t in original)
        ga=torch.autograd.grad(original,targets,upstream,allow_unused=True)
        original=tuple(t.detach() for t in original)
        variants=['scalar_release'] if component=='linear' else ['views+graph_release','norm_release+views+graph_release','norm_release+scalar_release+views+graph_release','norm_release+scalar_release+flash_aos+views+graph_release']
        for variant in variants:
            with ExitStack() as stack:
                activate(stack,variant,module)
                out=module(*args)
                gb=torch.autograd.grad(out,targets,upstream,allow_unused=True)
            error=[difference(a,b) for a,b in zip((*original,*ga),(*out,*gb))]
            row=dict(width=width,component=component,variant=variant,passed=all(t['passed'] for t in error),errors=error)
            rows.append(row)
            Path('docs/gatr_runtime/study/results/tolerance-adjoint-probe.json').write_text(json.dumps(rows,indent=2)+'\n')
            print(width,component,variant,row['passed'],[(i,t.get('mismatched')) for i,t in enumerate(error) if not t['passed']],flush=True)
