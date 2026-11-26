"""CUDA stream time and kernel activity for actual AB-GATr forward and backward."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import torch

from paired import ROOT, WIDTHS, tensors
from phases import setup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.path[:0] = [str(args.checkout.resolve()), str(ROOT), str(ROOT / "src")]
    import gatr

    assert Path(gatr.__file__).resolve().parent.parent == args.checkout.resolve()
    os.environ["GATR_STUDY_SIDE"] = "0"
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    rows = []
    for width in WIDTHS:
        op, parameters, model = setup("abgatr", width, 1024, device)
        for phase in ("forward", "backward"):
            times = []
            for iteration in range(9):
                if phase == "backward":
                    outputs = tuple(t for t in tensors(op()) if t.requires_grad)
                    seeds = tuple(torch.ones_like(t) for t in outputs)
                def run():
                    if phase == "forward":
                        return op()
                    return torch.autograd.grad(outputs, parameters, seeds, allow_unused=True)
                torch.cuda.synchronize()
                event1, event2 = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                start = time.perf_counter()
                event1.record()
                value = run()
                event2.record()
                event2.synchronize()
                if 0 < iteration < 8:
                    times.append(dict(stream_ms=event1.elapsed_time(event2),
                                      wall_ms=(time.perf_counter()-start)*1000))
                del value
                if phase == "backward":
                    del outputs, seeds
            if phase == "backward":
                outputs = tuple(t for t in tensors(op()) if t.requires_grad)
                seeds = tuple(torch.ones_like(t) for t in outputs)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                    torch.profiler.ProfilerActivity.CUDA]) as trace:
                value = run()
                torch.cuda.synchronize()
            events = [e for e in trace.events() if e.device_type == torch.autograd.DeviceType.CUDA]
            transfers = sum(e.name.startswith(("Memcpy", "Memset")) for e in events)
            rows.append(dict(width=width, scalars=4*width, phase=phase, samples_ms=times,
                             gpu_activity_records=len(events), transfer_or_memset_records=transfers,
                             kernel_records=len(events)-transfers))
            args.out.write_text(json.dumps(rows, indent=2)+"\n")
            del trace, events, value
            if phase == "backward":
                del outputs, seeds
        del model, op, parameters


if __name__ == "__main__":
    main()
