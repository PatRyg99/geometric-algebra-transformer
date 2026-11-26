"""Count supported dispatcher FLOPs in separate grad-enabled forward and backward passes."""
import argparse
import json
import os
from pathlib import Path
import sys

import torch

from paired import ROOT, WIDTHS, tensors
from phases import setup


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkout", type=Path, required=True)
    cli.add_argument("--device", default="cuda:2")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    sys.path[:0] = [str(args.checkout.resolve()), str(ROOT), str(ROOT / "src")]
    import gatr

    assert Path(gatr.__file__).resolve().parent.parent == args.checkout.resolve()
    os.environ["GATR_STUDY_SIDE"] = "0"
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    rows = []
    for width in WIDTHS:
        for case in ("norm", "attention", "gatr", "abgatr"):
            operation, variables, model = setup(case, width, 1024, device)
            for phase in ("forward", "backward"):
                outputs = tuple(t for t in tensors(operation()) if t.requires_grad)
                seeds = tuple(torch.ones_like(t) for t in outputs)
                torch.cuda.synchronize()
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                            with_flops=True) as trace:
                    if phase == "forward":
                        result = operation()
                    else:
                        result = torch.autograd.grad(outputs, variables, seeds, allow_unused=True)
                    torch.cuda.synchronize()
                stats = trace.key_averages()
                rows.append(dict(case=case, phase=phase, width=width, scalars=4 * width,
                                 counted_flops=sum(e.flops or 0 for e in stats),
                                 copies=sum(e.count for e in stats if e.key == "aten::copy_"),
                                 indices=sum(e.count for e in stats if e.key == "aten::index")))
                del outputs, seeds, result, trace, stats
            del model, variables, operation
            args.out.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
