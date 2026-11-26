"""Paired public AB-GATr projection variants, with AB-UPT reference measurements."""
from contextlib import ExitStack, redirect_stdout
import gc
import json
import os
from pathlib import Path
import sys
import time

import torch

from network_compare import make_model, prepare, setup_device, task_outputs
from paired import cli, digest
from projection_candidates import instrument
from projection_micro import differences


def snapshot(model, data, phase):
    model.train(phase != "inference")
    model.zero_grad(set_to_none=True)
    if phase == "inference":
        with torch.no_grad():
            out = task_outputs(model(data))
    else:
        out = task_outputs(model(data))
        sum(t.square().mean() for t in out).backward()
    grads = tuple(p.grad.detach() if p.grad is not None else None for p in model.parameters())
    out = tuple(t.detach() for t in out)
    model.zero_grad(set_to_none=True)
    return (out,grads)


def precision(reference, observed):
    def compare(a,b):
        assert len(a)==len(b)
        presence_mismatch = sum((x is None) != (y is None) for x, y in zip(a, b))
        measurements = [
            differences(x if x is not None else torch.zeros_like(y),
                        y if y is not None else torch.zeros_like(x))
            for x, y in zip(a, b) if x is not None or y is not None
        ]
        if not measurements:
            return None
        return dict(gradient_presence_differences=presence_mismatch,
                    elements=sum(m["elements"] for m in measurements),
                    unequal_bits=sum(m["unequal_bits"] for m in measurements),
                    tensors_with_differences=sum(m["unequal_bits"]>0 for m in measurements),
                    max_absolute=max((m["max_absolute"] or 0.) for m in measurements),
                    special_value_differences=sum(m["special_value_differences"] for m in measurements),
                    rmse=(sum((m["rmse"] or 0.)**2*m["elements"] for m in measurements)/
                          sum(m["elements"] for m in measurements))**.5)
    return dict(outputs=compare(reference[0],observed[0]),gradients=compare(reference[1],observed[1]))


def worker(checkout, device_name):
    device=torch.device(device_name)
    setup_device(checkout,device)
    baseline=os.environ["GATR_STUDY_SIDE"]=="0"
    stream=sys.stdout
    model=data=None
    with ExitStack() as lifetime, redirect_stdout(sys.stderr):
        for line in sys.stdin:
            request=json.loads(line)
            if request["cmd"]=="setup":
                lifetime.close()
                model=data=None
                gc.collect()
                torch.cuda.empty_cache()
                phase,mode=request["case"].split("-",1)
                if baseline:
                    mode="baseline"
                architecture="upt" if mode.startswith("upt_") else "gatr"
                variant=mode.removeprefix("upt_") if architecture=="upt" else "config"
                model,data,config=make_model(architecture,variant,request["width"],request["tokens"],device)
                config["tf32_matmul"] = torch.backends.cuda.matmul.allow_tf32
                config["matmul_precision"] = torch.get_float32_matmul_precision()
                start=time.perf_counter_ns()
                torch.use_deterministic_algorithms(True)
                base=snapshot(model,data,phase)
                if architecture=="gatr":
                    if mode=="compile":
                        torch._dynamo.config.cache_size_limit=128
                    if mode == "prepared":
                        if phase != "inference":
                            raise ValueError("Prepared weight timing requires inference")
                        from projection_fusion import freeze_weights
                        config.update(freeze_weights(lifetime,model))
                    elif mode == "prepared_source":
                        if phase != "inference":
                            raise ValueError("Prepared weight timing requires inference")
                        from gatr.primitives.linear import _PREPARED_WEIGHTS, prepared_equi_linear

                        model.eval()
                        torch.cuda.synchronize(device)
                        prep_start = time.perf_counter_ns()
                        lifetime.enter_context(prepared_equi_linear(model))
                        torch.cuda.synchronize(device)
                        entries = _PREPARED_WEIGHTS.get().values()
                        if not entries:
                            raise RuntimeError("The prepared AB-GATr fixture activated no weight entries")
                        config.update(
                            preparation_ms=(time.perf_counter_ns()-prep_start)/1e6,
                            resident_pack_bytes=sum(t.numel() * t.element_size() for _, t, _ in entries),
                            prepared_layers=len(entries),
                        )
                    elif mode == "grouped":
                        from projection_fusion import group_key_value
                        config.update(group_key_value(lifetime,model))
                    elif mode != "release":
                        instrument(lifetime,mode)
                seen=snapshot(model,data,phase) if not baseline and architecture=="gatr" else base
                torch.cuda.synchronize(device)
                config["validation_setup_ms"]=(time.perf_counter_ns()-start)/1e6
                config["precision"]=precision(base,seen) if architecture=="gatr" else None
                config["output"]=digest(seen[0])
                config["gradients"]=digest([p for p in seen[1] if p is not None])
                del seen,base
                torch.use_deterministic_algorithms(False)
                for _ in range(2):
                    run=prepare(model,data,phase)
                    value=run()
                    model.zero_grad(set_to_none=True)
                    del value,run
                torch.cuda.synchronize(device)
                reply=config
            else:
                samples=[]
                for _ in range(request["calls"]):
                    live=torch.cuda.memory_allocated(device)
                    run=prepare(model,data,phase)
                    torch.cuda.synchronize(device)
                    base=torch.cuda.memory_allocated(device)
                    torch.cuda.reset_peak_memory_stats(device)
                    begin=time.perf_counter_ns()
                    value=run()
                    if phase=="train":
                        model.zero_grad(set_to_none=True)
                    torch.cuda.synchronize(device)
                    samples.append(dict(ms=(time.perf_counter_ns()-begin)/1e6,
                                        peak_bytes=torch.cuda.max_memory_allocated(device)-base,
                                        retained_graph_bytes=base-live))
                    del run,value
                    model.zero_grad(set_to_none=True)
                reply=dict(ms=sum(s["ms"] for s in samples)/len(samples),
                           peak_bytes=max(s["peak_bytes"] for s in samples),
                           retained_graph_bytes=max(s["retained_graph_bytes"] for s in samples))
            print(json.dumps(reply),file=stream,flush=True)


if __name__=="__main__":
    cli(worker)
