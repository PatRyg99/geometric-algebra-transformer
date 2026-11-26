"""Capture the actual attention head width and logical query/key pairs in each model."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

from network_compare import make_model, setup_device
from paired import WIDTHS


def record(model, data, architecture):
    from gatr.primitives import attention

    counts = defaultdict(lambda: dict(calls=0, token_pairs=0, dot_product_flops=0))
    orig = attention._sdpa_graph_breaking if architecture == "gatr" else F.scaled_dot_product_attention

    def wrapped(q, k, v, *args, **kwargs):
        mask = kwargs.get("attn_mask")
        if mask is None:
            pairs = q.shape[0] * q.shape[-2] * k.shape[-2]
        else:
            cq, ck = mask.q_seqinfo.seqstart_py, mask.k_seqinfo.seqstart_py
            pairs = sum((q1-q0)*(k1-k0) for q0,q1,k0,k1 in zip(cq,cq[1:],ck,ck[1:]))
        key = (q.shape[-3], k.shape[-3], q.shape[-2], k.shape[-2], q.shape[-1], v.shape[-1],
               type(mask).__name__)
        item = counts[key]
        item["calls"] += 1
        item["token_pairs"] += pairs
        item["dot_product_flops"] += 2 * pairs * q.shape[-3] * (q.shape[-1]+v.shape[-1])
        return orig(q, k, v, *args, **kwargs)

    with ExitStack() as stack:
        if architecture == "gatr":
            stack.enter_context(patch.object(attention,"_sdpa_graph_breaking",wrapped))
        else:
            stack.enter_context(patch.object(F,"scaled_dot_product_attention",wrapped))
        with torch.no_grad():
            model(data)
        torch.cuda.synchronize()
    return [dict(q_heads=h,k_heads=kh,q_tokens=q,k_tokens=k,qk_head_dim=d,v_head_dim=v,mask=m,**entry)
            for (h,kh,q,k,d,v,m),entry in sorted(counts.items())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    device = torch.device(args.device)
    setup_device(args.checkout.resolve(),device)
    results = []
    for width in WIDTHS:
        for architecture,variant in [("gatr","config"),("upt","config"),("upt","parameters"),("upt","features")]:
            model,data,config = make_model(architecture,variant,width,1024,device)
            shapes = record(model.eval(),data,architecture)
            results.append(dict(architecture=architecture,variant=variant,width=width,scalars=4*width,
                                config=config,shapes=shapes))
            del model,data
    args.out.write_text(json.dumps(results,indent=2)+"\n")


if __name__ == "__main__":
    main()
