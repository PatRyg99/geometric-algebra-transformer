"""Full AB-GATr checkpoint/LoRA, accumulation, and optimizer trajectory checks."""
import argparse
from contextlib import ExitStack
import copy
import gc
import json
from pathlib import Path

import torch
from network_compare import make_model,setup_device,task_outputs
from projection_training import enable_checkpointed_adapters
from tolerance_candidates import activate
from tolerance_study import compare,difference

PROFILE='norm_release+views+graph_release'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkout',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--synchronise',action='store_true')
    args=p.parse_args()
    device=torch.device('cuda:0')
    setup_device(args.checkout,device)
    rows=[]
    for width in (8,16,32):
        for variant in ('base','checkpointed_lora'):
            base,data,_=make_model('gatr','config',width,128,device)
            if variant=='checkpointed_lora':
                enable_checkpointed_adapters(base)
                base.to(device)
            base.train()
            other=copy.deepcopy(base)
            optimizers=[torch.optim.AdamW(m.parameters(),lr=1e-3) for m in (base,other)]
            records=[]
            for step in range(3):
                if args.synchronise:other.load_state_dict(base.state_dict())
                snapshots=[]
                for side,model in enumerate((base,other)):
                    with ExitStack() as stack:
                        if side:activate(stack,PROFILE,model)
                        model.zero_grad(set_to_none=True)
                        for _ in range(2):
                            output=task_outputs(model(data))
                            loss=sum(t.square().mean() for t in output)/2
                            assert torch.isfinite(loss)
                            loss.backward()
                        snapshots.append((tuple(t.detach().clone() for t in output),
                                          tuple(p.grad.detach().clone() if p.grad is not None else None
                                                for p in model.parameters())))
                        optimizers[side].step()
                numerical=compare(*snapshots)
                state=[difference(a,b) for a,b in zip(base.state_dict().values(),other.state_dict().values())]
                records.append(dict(step=step,precision=numerical,
                                    max_weight_absolute=max(t.get('max_absolute',0) for t in state),
                                    weights_within_tolerance=all(t['passed'] for t in state),
                                    finite=all(torch.isfinite(t).all().item() for t in other.state_dict().values())))
            rows.append(dict(width=width,scalars=4*width,variant=variant,identical_input_weights=args.synchronise,steps=records))
            args.out.write_text(json.dumps(rows,indent=2)+'\n')
            print(width,variant,records,flush=True)
            del base,other,optimizers,snapshots,records,output
            gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':main()
