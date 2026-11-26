"""Attribute in-model CUDA activity to the public geometric product and its local VJP."""
import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch

from paired import ROOT, WIDTHS, make_case, tensors


def local_nodes(output, inputs):
    boundaries = {torch.autograd.graph.get_gradient_edge(x).node for x in inputs if x.requires_grad}
    seen = set()
    todo = [output.grad_fn]
    while todo:
        node = todo.pop()
        if node is not None and node not in boundaries and node not in seen:
            seen.add(node)
            todo.extend(n for n, _ in node.next_functions)
    return seen


def analyze(trace, sequences, backward):
    events = trace.events()
    cuda = torch.autograd.DeviceType.CUDA
    gpu_events = [e for e in events if e.device_type == cuda and not e.is_user_annotation]
    total_us = sum(e.time_range.elapsed_us() for e in gpu_events)
    gpu_by_name = Counter()
    linked_by_name = Counter()
    for e in gpu_events:
        gpu_by_name[e.name] += e.time_range.elapsed_us()
    gp_us, related_us = 0., 0.
    operations = Counter()
    product_ops = Counter()
    gp_kernels = 0
    matches = {e.sequence_nr for e in events if e.scope == 1 and e.sequence_nr in sequences}
    for event in events:
        if event.device_type == cuda or not event.kernels:
            continue
        ancestor = event
        while ancestor is not None:
            if backward:
                if ancestor.scope == 1 and ancestor.sequence_nr in sequences:
                    break
            elif ancestor.name == "ABGATr.geometric_product":
                break
            ancestor = ancestor.cpu_parent
        for k in event.kernels:
            linked_by_name[k.name] += k.duration
        duration = sum(k.duration for k in event.kernels)
        related_us += duration
        if ancestor is not None:
            gp_us += duration
            gp_kernels += len(event.kernels)
            product_ops[event.name] += duration
        else:
            operations[event.name] += duration
    assert gp_kernels and gp_us and total_us
    unassigned = (gpu_by_name-linked_by_name).most_common(8)
    print("unassigned activity (us)", unassigned, "nodes", len(matches),len(sequences), flush=True)
    assert related_us <= total_us * 1.03, (related_us,total_us)
    if backward:
        assert matches == sequences, (len(matches),len(sequences),sorted(sequences-matches)[:10])
    return dict(gp_activity_ms=gp_us/1000, total_activity_ms=total_us/1000,
                gp_fraction=gp_us/total_us, gp_activity_records=gp_kernels,
                linked_activity_fraction=related_us/total_us, unassigned_ms={k:v/1000 for k,v in unassigned}, autograd_nodes=len(matches),
                largest_other_ops_ms={k:v/1000 for k,v in operations.most_common(10)},
                product_ops_ms={k:v/1000 for k,v in product_ops.most_common()})


def measure(device, width, repeats):
    from gatr.layers.mlp import geometric_bilinears

    gp = geometric_bilinears.geometric_product
    op, model = make_case("abgatr", width, 1024, device)
    model.train()
    def backward(outputs):
        sum(t.square().mean() for t in tensors(outputs) if t.is_floating_point() and t.numel()).backward()

    for _ in range(2):
        backward(op())
        model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    rows = []
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    for phase in ("forward","backward"):
        for _ in range(repeats):
            sequences = set()
            shapes = Counter()
            def tagged(x, y):
                with torch.profiler.record_function("ABGATr.geometric_product"):
                    value = gp(x, y)
                if phase == "backward":
                    sequences.update(node._sequence_nr() for node in local_nodes(value,(x,y)))
                shapes[str(tuple(x.shape))] += 1
                return value

            with patch.object(geometric_bilinears, "geometric_product", tagged):
                if phase == "backward":
                    outputs = op()
                torch.cuda.synchronize()
                with torch.profiler.profile(activities=activities) as trace:
                    if phase == "forward":
                        outputs = op()
                    else:
                        backward(outputs)
                    torch.cuda.synchronize()
            assert sum(shapes.values()) == 20, shapes
            summary = analyze(trace, sequences, phase=="backward")
            rows.append(dict(phase=phase, shapes=dict(shapes), **summary))
            print(width, phase, summary["gp_activity_ms"], summary["total_activity_ms"], flush=True)
            del outputs, trace
            model.zero_grad(set_to_none=True)
            gc.collect()
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    sys.path[:0] = [str(args.checkout.resolve()),str(ROOT),str(ROOT/"src")]
    import gatr
    assert Path(gatr.__file__).resolve().parent.parent == args.checkout.resolve()
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    result = []
    for width in WIDTHS:
        result.append(dict(width=width,scalars=4*width,profiles=measure(device,width,args.repeats)))
        args.out.write_text(json.dumps(result,indent=2)+"\n")
