"""Check exact public AB-GATr optimizer trajectories with and without checkpointed LoRA."""
import argparse
import json
from pathlib import Path

import torch

from network_compare import make_model, setup_device, task_outputs
from paired import WIDTHS, digest


def trajectory(model, data, steps):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    results = []
    for _ in range(steps):
        out = task_outputs(model(data))
        loss = sum(t.square().mean() for t in out)
        assert torch.isfinite(loss)
        loss.backward()
        results.append(dict(loss=loss.item(), output=digest(out),
                            grads={k:digest(p.grad) for k,p in model.named_parameters() if p.grad is not None}))
        opt.step()
        opt.zero_grad(set_to_none=True)
        results[-1]["state"] = digest(model.state_dict())
    return results


def enable_checkpointed_adapters(model):
    from src.vascul_aid.models.nn.geometric_algebra.equilinear import EquiLinear

    for name, module in model.named_modules():
        if hasattr(module,"_checkpoint_attn"):
            module._checkpoint_attn = True
        if hasattr(module,"_checkpoint_mlp"):
            module._checkpoint_mlp = True
        if isinstance(module,EquiLinear) and name.endswith(("q_linear","out_linear")):
            module.enable_lora(rank=2,alpha=2.0,freeze_base=True)
            with torch.no_grad():
                module.lora_B.normal_(std=0.03)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkout",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--device",default="cuda:2")
    p.add_argument("--steps",type=int,default=3)
    args=p.parse_args()
    device=torch.device(args.device)
    setup_device(args.checkout.resolve(),device)
    torch.use_deterministic_algorithms(True)
    result=[]
    for width in WIDTHS:
        for variant in ("base","checkpointed_lora"):
            model,data,config = make_model("gatr","config",width,128,device)
            model.train()
            if variant=="checkpointed_lora":
                enable_checkpointed_adapters(model)
                model.to(device)
            state=model.state_dict()
            model.load_state_dict(state,strict=True)
            result.append(dict(width=width,scalars=4*width,variant=variant,
                               initial_state=digest(state),steps=trajectory(model,data,args.steps)))
            args.out.write_text(json.dumps(result,indent=2)+"\n")
            print(width,variant,len(result[-1]["steps"]),flush=True)


if __name__=="__main__":
    main()
