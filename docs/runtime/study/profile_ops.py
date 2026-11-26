"""Operator-count evidence for each width; CUDA peaks are measured separately from tracing."""

import argparse
import json
from pathlib import Path
import sys

import torch

from paired import ROOT, WIDTHS, make_case, tensors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    sys.path[:0] = [str(args.checkout.resolve()), str(ROOT), str(ROOT / "src")]
    import gatr
    from gatr.primitives.dual import _compute_efficient_join

    assert Path(gatr.__file__).resolve().parent.parent == args.checkout.resolve()
    torch.set_num_threads(1)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("highest")
    result = []
    for width in WIDTHS:
        for case in ("norm","join-cold","attention","gatr","abgatr"):
            operation, model = make_case(case, width, 1024, device)
            for train in (False,True):
                if train and model is None:
                    continue
                if model is not None:
                    model.train(train)
                def run():
                    if train:
                        out = operation()
                        sum(t.square().mean() for t in tensors(out) if t.numel()).backward()
                        model.zero_grad(set_to_none=True)
                    else:
                        with torch.no_grad():
                            operation()
                run()
                torch.cuda.synchronize()
                if case == "join-cold":
                    _compute_efficient_join.clear()
                base = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                run()
                torch.cuda.synchronize()
                peak = torch.cuda.max_memory_allocated()-base
                if case == "join-cold":
                    _compute_efficient_join.clear()
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                            with_flops=True, profile_memory=True) as profile:
                    run()
                    torch.cuda.synchronize()
                stats = profile.key_averages()
                result.append(dict(case=case,width=width,scalars=4*width,training=train,
                                   counted_flops=sum(op.flops or 0 for op in stats),
                                   index_calls=sum(op.count for op in stats if op.key=="aten::index"),
                                   copy_calls=sum(op.count for op in stats if op.key=="aten::copy_"),
                                   peak_bytes=peak))
                args.out.write_text(json.dumps(result, indent=2)+"\n")
            del operation, model


if __name__ == "__main__":
    main()
