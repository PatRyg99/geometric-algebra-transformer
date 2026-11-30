"""Optional full-model CUDA trace; profiling overhead is excluded from timings."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch


def trace_step(model, operation, destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    active = {}
    handles = []
    state = getattr(model, "_exact_runtime_state", None)
    protected = set()
    if state is not None:
        for module, cache in state.graphs.items():
            if cache:
                protected.update(id(child) for child in module.modules())

    library_graph_modules = set()
    for module in model.modules():
        if getattr(module, "_cuda_graph_cache", None):
            library_graph_modules.update(id(child) for child in module.modules())
    protected.update(library_graph_modules)
    block_runtime = sys.modules.get("gatr.utils.module_replay")

    def block_graph_state():
        if block_runtime is None:
            return dict(records=0, forward_replays=0)
        selected = set(model.modules())
        records = sum(
            len(state.records)
            for module, state in list(block_runtime._REGISTRY.items())
            if module in selected
        )
        return dict(
            records=records,
            forward_replays=block_runtime.runtime_statistics().get("forward_replays", 0),
        )

    if block_runtime is not None:
        selected = set(model.modules())
        for module, state in list(block_runtime._REGISTRY.items()):
            if module in selected and state.records:
                protected.update(id(child) for child in module.modules())
    blocks_before = block_graph_state()

    def library_graph_state():
        records = [
            record
            for module in model.modules()
            for record in getattr(module, "_cuda_graph_cache", {}).values()
        ]
        return dict(records=len(records), forward_replays=sum(record.counter for record in records))

    library_before = library_graph_state()

    def graph_state():
        current = getattr(model, "_exact_runtime_state", None)
        if current is None:
            return dict(records=0, forward_replays=0, failed_layouts=0)
        return dict(
            records=sum(len(cache) for cache in current.graphs.values()),
            forward_replays=sum(
                getattr(record, "generation", 0)
                for cache in current.graphs.values()
                for record in cache.values()
            ),
            failed_layouts=len(current.failed_layouts),
        )

    graphs_before = graph_state()

    def before(name):
        def enter(module, inputs):
            scope = torch.profiler.record_function("module::" + name + "::" + type(module).__name__)
            scope.__enter__()
            active.setdefault(id(module), []).append(scope)

        return enter

    def after(module, inputs, output):
        scopes = active.get(id(module), [])
        if scopes:
            scopes.pop().__exit__(None, None, None)

    try:
        for name, module in model.named_modules():
            if id(module) in protected:
                continue  # Hooks would disable this existing application graph.
            handles.append(module.register_forward_pre_hook(before(name or "model")))
            handles.append(module.register_forward_hook(after, always_call=True))
        torch.cuda.synchronize()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=True,
            with_stack=False,
        ) as profile:
            with torch.profiler.record_function("complete_adam_step"):
                operation()
                torch.cuda.synchronize()
        profile.export_chrome_trace(str(destination / "trace.json"))
        rows = []
        # Chrome categories distinguish kernels/copies from GPU annotation
        # ranges (including optimizer and autograd ranges with arbitrary names).
        trace = json.loads((destination / "trace.json").read_text())
        aggregate = defaultdict(lambda: [0, 0.0])
        for event in trace["traceEvents"]:
            if event.get("ph") == "X" and event.get("cat") in (
                "kernel",
                "gpu_memcpy",
                "gpu_memset",
            ):
                entry = aggregate[event["name"]]
                entry[0] += 1
                entry[1] += event.get("dur", 0.0) / 1000
        kernels = [
            dict(
                operator=name,
                calls=count,
                self_cuda_ms=duration,
                total_cuda_ms=duration,
                self_cpu_ms=0.0,
            )
            for name, (count, duration) in aggregate.items()
        ]
        ranges = []
        for event in profile.key_averages():
            row = dict(
                operator=event.key,
                calls=event.count,
                self_cuda_ms=event.self_device_time_total / 1000,
                total_cuda_ms=event.device_time_total / 1000,
                self_cpu_ms=event.self_cpu_time_total / 1000,
            )
            if event.device_type == torch.autograd.DeviceType.CUDA:
                # CUDA user-annotation ranges include child kernels. Counting
                # them as kernels double-counts the same device execution.
                if event.key not in aggregate:
                    ranges.append(row)
            else:
                rows.append(row)
        rows.sort(key=lambda r: r["self_cuda_ms"], reverse=True)
        with (destination / "operators.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        if kernels:
            kernels.sort(key=lambda r: r["self_cuda_ms"], reverse=True)
            with (destination / "kernels.csv").open("w") as stream:
                writer = csv.DictWriter(stream, fieldnames=kernels[0].keys())
                writer.writeheader()
                writer.writerows(kernels)
        if ranges:
            with (destination / "ranges.csv").open("w") as stream:
                writer = csv.DictWriter(stream, fieldnames=ranges[0].keys())
                writer.writeheader()
                writer.writerows(ranges)
        library_after = library_graph_state()
        blocks_after = block_graph_state()
        if blocks_before["records"] and (
            blocks_after["records"] != blocks_before["records"]
            or blocks_after["forward_replays"] <= blocks_before["forward_replays"]
        ):
            raise RuntimeError("Profiling altered or disabled library module replay")
        if library_before["records"] and (
            library_after["records"] != library_before["records"]
            or library_after["forward_replays"] <= library_before["forward_replays"]
        ):
            raise RuntimeError("Profiling altered or disabled library MLP graph replay")
        graphs_after = graph_state()
        if graphs_before["records"] and (
            graphs_after["records"] != graphs_before["records"]
            or graphs_after["forward_replays"] <= graphs_before["forward_replays"]
            or graphs_after["failed_layouts"] != graphs_before["failed_layouts"]
        ):
            raise RuntimeError("Profiling altered or disabled application graph replay")
        return dict(
            application_graphs_before=graphs_before,
            application_graphs_after=graphs_after,
            protected_modules=len(protected),
            protected_library_graph_modules=len(library_graph_modules),
            library_graphs_before=library_before,
            library_graphs_after=library_after,
            module_graphs_before=blocks_before,
            module_graphs_after=blocks_after,
            trace=str(destination / "trace.json"),
            operators=str(destination / "operators.csv"),
            self_cuda_total_ms=sum(r["self_cuda_ms"] for r in kernels or rows),
            note="Diagnostic trace only. CUDA kernel rows and their CPU launch operators are separate to avoid double counting. Inclusive module times overlap; profiling samples are excluded from performance samples. Kernel sums are device work, not wall time.",
        )
    finally:
        for handle in handles:
            handle.remove()
        for scopes in active.values():
            while scopes:
                scopes.pop().__exit__(None, None, None)
