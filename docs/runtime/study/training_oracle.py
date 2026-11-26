"""Check exact optimiser trajectories at each requested width using public network calls."""

import argparse
import json
from pathlib import Path
import sys
import torch

from paired import WIDTHS, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    sys.path.insert(0,str(args.checkout.resolve()))
    from gatr import GATr, MLPConfig, SelfAttentionConfig
    from gatr.nets import AxialGATr
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    results=[]
    for width in WIDTHS:
        for architecture in ("GATr","AxialGATr"):
            torch.manual_seed(width+314)
            common=dict(in_mv_channels=1,out_mv_channels=1,hidden_mv_channels=width,in_s_channels=4,
                        out_s_channels=4,hidden_s_channels=4*width,attention=SelfAttentionConfig(num_heads=4),
                        mlp=MLPConfig(),num_blocks=2)
            if architecture=="GATr":
                net=GATr(**common,checkpoint=["block"],dropout_prob=0.1)
                shape=(2,6)
            else:
                net=AxialGATr(**common,checkpoint_blocks=True)
                shape=(2,3,6)
            state=net.state_dict()
            net.load_state_dict(state,strict=True)
            opt=torch.optim.AdamW(net.parameters(),lr=1e-3)
            x=torch.randn(*shape,1,16,requires_grad=True)
            s=torch.randn(*shape,4,requires_grad=True)
            steps=[]
            for _ in range(3):
                x.grad=s.grad=None
                opt.zero_grad(set_to_none=True)
                mv,scalar=net(x,s)
                loss=mv.square().mean()+scalar.square().mean()
                loss.backward()
                steps.append(dict(loss=loss.item(),outputs=digest((mv,scalar)),dx=digest((x.grad,s.grad)),
                                  gradients=digest([p.grad for p in net.parameters()])))
                opt.step()
                steps[-1]["updated_weights"]=digest(net.state_dict())
            results.append(dict(width=width,scalars=4*width,architecture=architecture,steps=steps))
    args.out.write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":
    main()
