"""Optional full-model CUDA trace; profiling overhead is excluded from timings."""
import csv
from pathlib import Path

import torch


def trace_step(model, operation, destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    active = {}
    handles = []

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
        kernels = []
        for event in profile.key_averages():
            row = dict(
                operator=event.key,
                calls=event.count,
                self_cuda_ms=event.self_device_time_total / 1000,
                total_cuda_ms=event.device_time_total / 1000,
                self_cpu_ms=event.self_cpu_time_total / 1000,
            )
            (kernels if event.device_type == torch.autograd.DeviceType.CUDA else rows).append(row)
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
        return dict(
            trace=str(destination / "trace.json"),
            operators=str(destination / "operators.csv"),
            self_cuda_total_ms=sum(r["self_cuda_ms"] for r in kernels or rows),
            note="Diagnostic trace only. CUDA kernel rows and their CPU launch operators are separate to avoid double counting. Inclusive module times overlap; profiling samples are excluded from the paired speedup.",
        )
    finally:
        for handle in handles:
            handle.remove()
        for scopes in active.values():
            while scopes:
                scopes.pop().__exit__(None, None, None)
