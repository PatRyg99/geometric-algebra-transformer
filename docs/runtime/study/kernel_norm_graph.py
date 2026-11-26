"""Benchmark CUDA Graph replay of exact FP32 normalization and its first adjoint."""
import argparse
import json
from pathlib import Path
import time

import torch

from network_compare import setup_device
from paired import WIDTHS


def bits(tensor):
    return tensor.detach().contiguous().reshape(-1).view(torch.uint8)


def steps(device, operation, shape, phase):
    def feed():
        return (
            torch.randn(shape, device=device, requires_grad=phase == "train"),
            torch.randn(shape, device=device),
        )

    x, upstream = feed()
    static_x, static_upstream = feed()

    def eager(x, upstream):
        if phase == "inference":
            with torch.no_grad():
                return (operation(x),)
        out = operation(x)
        return (out, torch.autograd.grad(out, x, upstream)[0])

    warmup = torch.cuda.Stream(device=device)
    current = torch.cuda.current_stream(device)
    warmup.wait_stream(current)
    with torch.cuda.stream(warmup):
        for _ in range(4):
            eager(static_x, static_upstream)
    current.wait_stream(warmup)
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_result = eager(static_x, static_upstream)

    def replay(x, upstream):
        with torch.no_grad():
            static_x.copy_(x)
            if phase == "train":
                static_upstream.copy_(upstream)
        graph.replay()
        return static_result

    for _ in range(4):
        latest = feed()
        reference, candidate = eager(*latest), replay(*latest)
        assert all(torch.equal(bits(a), bits(b)) for a, b in zip(reference, candidate))
    return lambda: eager(x, upstream), lambda: replay(x, upstream)


def measure(op, device, calls):
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    base = torch.cuda.memory_allocated(device)
    start = time.perf_counter_ns()
    for _ in range(calls):
        op()
    torch.cuda.synchronize(device)
    return dict(
        ms=(time.perf_counter_ns()-start)/1e6/calls,
        peak_bytes=torch.cuda.max_memory_allocated(device)-base,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    setup_device(args.checkout.resolve(), device)
    from gatr.primitives.normalization import equi_layer_norm

    rows = []
    for width in WIDTHS:
        for phase in ("inference", "train"):
            torch.cuda.empty_cache()
            base = torch.cuda.memory_allocated(device)
            reserved = torch.cuda.memory_reserved(device)
            eager, replay = steps(device, equi_layer_norm, (1536, width, 16), phase)
            retained = torch.cuda.memory_allocated(device) - base
            reserved_delta = torch.cuda.memory_reserved(device) - reserved
            pairs = []
            for iteration in range(31):
                row = [None, None]
                for side in ((0, 1) if iteration % 2 else (1, 0)):
                    row[side] = measure((eager, replay)[side], device, 16)
                if iteration >= 4:
                    pairs.append(row)
            rows.append(dict(width=width, scalars=4*width, case=phase, samples=pairs,
                             exact=True, retained_bytes=retained, reserved_delta=reserved_delta))
            args.out.write_text(json.dumps(rows, indent=2)+"\n")
            print(width, phase, flush=True)
            del eager, replay


if __name__ == "__main__":
    main()
