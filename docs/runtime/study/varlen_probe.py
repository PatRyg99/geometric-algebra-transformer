"""Portable varlen dispatch experiment for a CUDA host with a compatible PyTorch build."""

import argparse
import importlib.util
import json
from pathlib import Path

import torch


def packed_call(op, q, k, v, offsets_q, offsets_k, max_q, max_k):
    """Single packed batch in GATr layout. Use equal head counts for the PyTorch 2.10 API."""
    if q.size(0) != 1 or k.size(0) != 1 or v.size(0) != 1:
        raise ValueError("Expected a single packed batch")
    heads = q.size(1)
    def pack(x):
        return x.expand(1, heads, -1, -1)[0].transpose(0, 1).contiguous()
    out = op(pack(q), pack(k), pack(v), offsets_q, offsets_k, max_q, max_k)
    return out.transpose(0, 1).unsqueeze(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    from xformers.ops import memory_efficient_attention
    from xformers.ops.fmha import BlockDiagonalMask
    from feasibility import check_and_measure

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    hardware = torch.cuda.get_device_capability(device)
    available = importlib.util.find_spec("torch.nn.attention.varlen") is not None
    results = []
    for width in (8,16,32):
        row = dict(width=width,scalars=4*width,torch=torch.__version__,gpu=torch.cuda.get_device_name(device),
                   capability=hardware,api_available=available)
        if not available or hardware[0] < 8:
            row["status"] = "unavailable"
        else:
            from torch.nn.attention.varlen import varlen_attn
            for dtype in (torch.float16,torch.bfloat16):
                d = 20 * (width//2)
                q,k,v = (torch.randn(1,h,1024,d,device=device,dtype=dtype,requires_grad=True) for h in (4,1,1))
                mask = BlockDiagonalMask.from_seqlens([256,768],device=device)
                def xformers(q,k,v):
                    def pack(x):
                        return x.expand(1,4,-1,-1).transpose(1,2).contiguous()
                    return memory_efficient_attention(pack(q),pack(k),pack(v),attn_bias=mask).transpose(1,2)
                def native(q,k,v):
                    return packed_call(varlen_attn,q,k,v,mask.q_seqinfo.seqstart,mask.k_seqinfo.seqstart,768,768)
                try:
                    for label, op in (("eager",native),("compiled",torch.compile(native,fullgraph=True))):
                        results.append(check_and_measure(f"varlen_{label}_{dtype}", xformers, op, (q,k,v),width))
                except (RuntimeError, NotImplementedError) as exc:
                    row[str(dtype)] = str(exc)
        results.append(row)
    args.out.write_text(json.dumps(results,indent=2)+"\n")


if __name__ == "__main__":
    main()
