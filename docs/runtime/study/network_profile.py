"""Exclusive AB-GATr/AB-UPT stage and component costs from a CPU/CUDA training trace."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, nullcontext
from functools import wraps
import importlib
import json
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from network_compare import VARIANTS, make_model, setup_device, task_outputs
from paired import WIDTHS

STAGE = "network_stage/"
COMPONENT = "network_component/"


def wrap(stack, obj, name, stage=None, component=None, stage_fn=None):
    original = getattr(obj, name)

    @wraps(original)
    def tagged(*args, **kwargs):
        current_stage = stage_fn(*args, **kwargs) if stage_fn else stage
        outer = torch.profiler.record_function(STAGE + current_stage) if current_stage else nullcontext()
        inner = torch.profiler.record_function(COMPONENT + component) if component else nullcontext()
        with outer, inner:
            return original(*args, **kwargs)

    stack.enter_context(patch.object(obj, name, tagged))


def labels(name, module):
    path = name.split(".")
    root = path[0]
    cls = type(module).__name__
    stage = component = None
    if len(path) == 1:
        stages = {
            "boundary_encoder":"Geometry pooling and encoding", "boundary_linear":"Geometry pooling and encoding",
            "boundary_cs":"Geometry cross-attention", "domain_encoder":"Input embedding",
            "surface_encoder":"Input embedding", "domain_decoder":"Volume output head",
            "surface_decoder":"Surface output head", "encoder":"Geometry pooling and encoding",
            "surface_bias":"Input embedding", "volume_bias":"Input embedding",
            "surface_pos_embed":"Input embedding", "volume_pos_embed":"Input embedding",
            "volume_rope":"Input embedding", "surface_rope":"Input embedding",
            "volume_decoder":"Volume output head",
        }
        stage = stages.get(root)
    if len(path) == 2:
        if root in ("shared_blocks", "blocks"):
            stage = ("Geometry cross-attention" if cls == "PerceiverBlock" else
                     "Shared cross-attention blocks" if cls == "CrossAttentionBlock" or
                     type(getattr(module, "attn", None)).__name__ == "SharedweightsCrossattnAttention"
                     else "Shared self-attention blocks")
        elif root in ("domain_blocks", "volume_blocks"):
            stage = "Volume decoder blocks"
        elif root == "surface_blocks":
            stage = "Surface decoder blocks"
        elif root == "geometry_blocks":
            stage = "Geometry pooling and encoding"
    if cls in ("EquiLinear", "Linear", "LoRALinear"):
        attention_path = any(p in ("attn", "attention", "q_linear", "k_linear",
                                   "v_linear", "out_linear", "qkv") for p in path)
        component = "Attention projections" if attention_path else "MLP / stem / head linear"
    elif cls in ("GeometricAttention",):
        component = "Geometric attention feature assembly"
    elif cls in ("AnchorAttention","CrossAttention","SelfAttention","DotProductAttention",
                  "SharedweightsCrossattnAttention","SharedweightsSplitattnAttention","PerceiverAttention"):
        component = "Attention layout and indexing"
    elif isinstance(module, nn.LayerNorm) or cls == "EquiLayerNorm":
        component = "Normalization"
    elif cls in ("GeometricBilinear", "Mlp","GeoMLP","ScalarGatedNonlinearity","GELU"):
        component = "MLP gates and layout"
    elif cls in ("ContinuousSincosEmbed", "RopeFrequency", "ApplyRotaryPositionalEncoding"):
        component = "Position/rotary embedding"
    elif cls in ("PointCloudPooling","MessagePassingTokeniser","SupernodePoolingPosonly"):
        component = "Pooling and graph assembly"
    return stage, component


def instrumentation(model, architecture):
    stack = ExitStack()
    for name, module in model.named_modules():
        if not name:
            continue
        stage, component = labels(name, module)
        if stage or component:
            wrap(stack, module, "forward", stage, component)
    import torch.nn.functional as F
    wrap(stack, F, "scaled_dot_product_attention", component="Attention kernel and dispatch")
    if architecture == "gatr":
        ab = importlib.import_module(type(model).__module__)
        from gatr.layers.mlp import geometric_bilinears
        from gatr.primitives import attention
        wrap(stack, ab, "get_attn_mask", component="Block mask construction")
        wrap(stack, attention, "_sdpa_graph_breaking", component="Attention kernel and dispatch")
        wrap(stack, geometric_bilinears, "geometric_product", component="Geometric product")
        wrap(stack, geometric_bilinears, "equivariant_join", component="Equivariant join")
        wrap(stack, model, "_encode", stage="Input embedding", component="Token/feature routing")
        wrap(stack, model, "_shared_attention", stage="Shared token routing", component="Token/feature routing")
        wrap(stack, model, "_boundary_stem", stage="Input embedding", component="Token/feature routing")
        wrap(stack, model, "_anchor_attention", component="Token/feature routing",
             stage_fn=lambda blocks, **kw: "Volume decoder blocks" if blocks is model.domain_blocks
             else "Surface decoder blocks")
        for interface in (model.domain_ga_interface, model.surface_ga_interface):
            wrap(stack, interface, "embed", component="Position/rotary embedding")
            wrap(stack, interface, "dislodge", stage="Output assembly", component="Token/feature routing")
    else:
        # The local AB-UPT modules import rope into their own namespace.
        for name in ("anchor_attention","dot_product_attention","perceiver_attention",
                     "sharedweights_crossattn_attention","sharedweights_splitattn_attention"):
            module = importlib.import_module("src.vascul_aid.models.nn.abupt.modules.attention."+name)
            wrap(stack, module, "rope", component="Position/rotary embedding")
    return stack


def analyze(trace):
    events = trace.events()
    cuda = torch.autograd.DeviceType.CUDA
    front = {}
    cache = {}
    spans = {e.name.split(".")[1]:e.time_range for e in events
             if e.device_type == torch.autograd.DeviceType.CPU and e.name in ("training.forward", "training.backward")}
    unscoped_kernels = Counter()

    def ancestry(event):
        if event is None:
            return None,None,None,None
        marker = id(event)
        if marker in cache:
            return cache[marker]
        stage, component, phase, sequence = ancestry(event.cpu_parent)
        name = event.name
        if name.startswith(STAGE):
            stage = name.removeprefix(STAGE)
        elif name.startswith(COMPONENT):
            component = name.removeprefix(COMPONENT)
        elif name in ("training.forward","training.backward"):
            phase = name.split(".")[1]
        if event.scope == 1:
            sequence = event.sequence_nr
            phase = "backward"
        cache[marker] = (stage,component,phase,sequence)
        return cache[marker]

    for event in events:
        if event.device_type != cuda:
            stage, component, phase, _ = ancestry(event)
            if phase == "forward" and event.sequence_nr >= 0:
                front[event.sequence_nr] = stage,component

    grouped = {p:defaultdict(Counter) for p in ("forward","backward")}
    counts = {p:Counter() for p in grouped}
    kernel_types = {p:Counter() for p in grouped}
    physical_us = sum(e.time_range.elapsed_us() for e in events if e.device_type == cuda and not e.is_user_annotation)
    for event in events:
        if event.device_type == cuda:
            continue
        stage, component, phase, sequence = ancestry(event)
        if phase not in grouped:
            phase = next((name for name, span in spans.items()
                          if span.start <= event.time_range.start < span.end), None)
        if phase is None:
            for kernel in event.kernels:
                unscoped_kernels[(event.name, round(event.time_range.start/1000,1), kernel.name.split("<",1)[0])] += kernel.duration
            continue
        if phase == "backward" and sequence is not None:
            stage, component = front.get(sequence,(stage,component))
        stage = stage or ("Output/loss and outer routing" if phase == "forward" or sequence is not None else "Gradient accumulation and engine")
        component = component or "Token/feature routing and residuals"
        row = grouped[phase][stage,component]
        row["cpu_ms"] += event.self_cpu_time_total/1000
        row["gpu_ms"] += sum(k.duration for k in event.kernels)/1000
        row["gpu_records"] += len(event.kernels)
        if "Synchronize" in event.name:
            counts[phase][event.name] += 1
            row["sync_calls"] += 1
            row["sync_cpu_ms"] += event.self_cpu_time_total / 1000
        if event.name in ("aten::nonzero", "aten::bincount", "aten::item", "aten::_local_scalar_dense"):
            row[event.name] += 1
        if event.flops:
            row["counted_flops"] += event.flops
        for k in event.kernels:
            if component == "Attention kernel and dispatch":
                if "attention" in k.name.lower() or "fmha" in k.name.lower():
                    kernel_types[phase][k.name.split("<",1)[0]] += 1

    phases = {}
    for phase, groups in grouped.items():
        phases[phase] = dict(rows=[dict(stage=s,component=c,**v) for (s,c),v in sorted(groups.items())],
                             sync_calls=counts[phase], attention_kernels=kernel_types[phase])
    accounted = sum(r["gpu_ms"]*1000 for p in phases.values() for r in p["rows"])
    assert .95 < accounted/physical_us < 1.02, (accounted, physical_us, {k:(v.start/1000,v.end/1000) for k,v in spans.items()}, unscoped_kernels.most_common(7))
    return dict(phases=phases,cuda_activity_linked_fraction=accounted/physical_us)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", required=True, type=Path)
    parser.add_argument("--device", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--architecture", choices=("gatr","upt"), required=True)
    parser.add_argument("--variant", choices=VARIANTS, default="config")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--tokens", type=int, default=1024)
    args = parser.parse_args()
    device = torch.device(args.device)
    setup_device(args.checkout.resolve(),device)
    out = []
    for width in WIDTHS:
        model, data, config = make_model(args.architecture,args.variant,width,args.tokens,device)
        model.train()
        for _ in range(2):
            sum(t.square().mean() for t in task_outputs(model(data))).backward()
            model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        traces = []
        with instrumentation(model,args.architecture):
            for _ in range(args.repeats):
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                       torch.profiler.ProfilerActivity.CUDA], with_flops=True) as trace:
                    with torch.profiler.record_function("training.forward"):
                        prediction = task_outputs(model(data))
                        loss = sum(t.square().mean() for t in prediction)
                    with torch.profiler.record_function("training.backward"):
                        loss.backward()
                entry = analyze(trace)
                traces.append(entry)
                del trace, prediction, loss
                model.zero_grad(set_to_none=True)
        out.append(dict(width=width, scalars=4*width, config=config, tokens=args.tokens, traces=traces))
        args.out.write_text(json.dumps(out,indent=2)+"\n")
        print(args.architecture,args.variant,width,flush=True)


if __name__ == "__main__":
    main()
