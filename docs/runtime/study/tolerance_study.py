"""Same-process acceptance and paired timings for tolerance-based GATr candidates."""
import argparse
from contextlib import ExitStack
import gc
import json
from pathlib import Path
import time

import torch

from network_compare import make_model, prepare, setup_device
from projection_network import snapshot
from tolerance_candidates import activate

ATOL, RTOL = 1e-5, 1.3e-6


def difference(reference, result):
    if reference is None or result is None:
        return dict(passed=reference is result, presence_mismatch=reference is not result)
    if reference.shape != result.shape or reference.dtype != result.dtype:
        return dict(passed=False, shape_or_dtype_mismatch=True)
    a, b = reference.detach(), result.detach()
    match = torch.isclose(b, a, atol=ATOL, rtol=RTOL, equal_nan=True)
    finite = a.isfinite() & b.isfinite()
    delta = (b[finite].double() - a[finite].double())
    reference_norm = torch.linalg.vector_norm(a[finite].double()).item()
    error_norm = torch.linalg.vector_norm(delta).item()
    return dict(passed=bool(match.all()), elements=a.numel(),
                mismatched=int((~match).sum()), max_absolute=float(delta.abs().max()) if delta.numel() else 0.,
                relative_l2=error_norm/max(reference_norm, 1e-30),error_squared=error_norm**2,reference_squared=reference_norm**2,
                nonfinite_mismatches=int((a.isfinite()!=b.isfinite()).sum()))


def compare(a, b):
    records = {}
    for key, aa, bb in (("outputs", a[0], b[0]), ("gradients", a[1], b[1])):
        assert len(aa) == len(bb)
        parts = [difference(x, y) for x, y in zip(aa, bb)]
        records[key] = dict(global_relative_l2=(sum(x.get("error_squared",0) for x in parts)/max(sum(x.get("reference_squared",0) for x in parts),1e-60))**.5,passed=all(x["passed"] for x in parts),
                            mismatched=sum(x.get("mismatched", 0) for x in parts),
                            max_absolute=max((x.get("max_absolute", 0.) for x in parts), default=0.),
                            max_relative_l2=max((x.get("relative_l2", 0.) for x in parts), default=0.),
                            presence_mismatches=sum(x.get("presence_mismatch", 0) for x in parts),
                            tensors_failed=sum(not x["passed"] for x in parts))
    return dict(passed=all(x["passed"] for x in records.values()), **records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--variants", required=True)
    parser.add_argument("--baseline-variant",default="baseline")
    parser.add_argument("--widths", default="8,16,32")
    parser.add_argument("--phases", default="inference,forward,backward,train")
    parser.add_argument("--tokens", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=9)
    args = parser.parse_args()
    device = torch.device(args.device)
    setup_device(args.checkout.resolve(), device)
    torch._dynamo.config.cache_size_limit = 128
    rows = []
    args.out.parent.mkdir(exist_ok=True, parents=True)
    for width in map(int, args.widths.split(",")):
        for variant in args.variants.split(","):
            try:
                model, data, config = make_model("gatr", "config", width, args.tokens, device)
                torch.use_deterministic_algorithms(True)
                phase = "inference" if variant == "prepared" else "train"
                model_fixture_bytes=torch.cuda.memory_allocated(device)
                model_fixture_reserved=torch.cuda.memory_reserved(device)
                start = time.perf_counter()
                with ExitStack() as stack:
                    activate(stack,args.baseline_variant,model)
                    warm = snapshot(model,data,phase)
                    del warm
                    model_fixture_bytes=torch.cuda.memory_allocated(device)
                    model_fixture_reserved=torch.cuda.memory_reserved(device)
                    reference = snapshot(model, data, phase)
                with ExitStack() as stack:
                    activate(stack, variant, model)
                    observed = snapshot(model, data, phase)
                precision = compare(reference, observed)
                del reference, observed
                torch.cuda.synchronize(device)
                resident_added_bytes=torch.cuda.memory_allocated(device)-model_fixture_bytes
                reserved_added_bytes=torch.cuda.memory_reserved(device)-model_fixture_reserved
                cold_ms = (time.perf_counter() - start) * 1000
                torch.use_deterministic_algorithms(False)
                for phase in args.phases.split(","):
                    if variant == "prepared" and phase != "inference":
                        continue
                    model.train(phase != "inference")
                    samples = []
                    for index in range(args.repeats + 2):
                        pair = [None, None]
                        for side in ((0, 1) if index % 2 else (1, 0)):
                            with ExitStack() as stack:
                                activate(stack, variant if side else args.baseline_variant, model)
                                model.zero_grad(set_to_none=True)
                                live = torch.cuda.memory_allocated(device)
                                run = prepare(model, data, phase)
                                torch.cuda.synchronize(device)
                                base = torch.cuda.memory_allocated(device)
                                torch.cuda.reset_peak_memory_stats(device)
                                begin = time.perf_counter_ns()
                                result = run()
                                if phase == "train":
                                    model.zero_grad(set_to_none=True)
                                torch.cuda.synchronize(device)
                                pair[side] = dict(ms=(time.perf_counter_ns()-begin)/1e6,
                                                  peak_bytes=torch.cuda.max_memory_allocated(device)-base,
                                                  retained_graph_bytes=base-live,
                                                  resident_bytes=base-model_fixture_bytes,
                                                  allocated_peak_bytes=torch.cuda.max_memory_allocated(device),
                                                  reserved_bytes=torch.cuda.max_memory_reserved(device))
                                del result, run
                                model.zero_grad(set_to_none=True)
                        if index >= 2:
                            samples.append(pair)
                    row = dict(width=width, scalars=4*width, variant=variant, case=phase,
                               baseline_variant=args.baseline_variant,tokens=args.tokens, atol=ATOL, rtol=RTOL, config=config,
                               precision=precision, validation_and_warmup_ms=cold_ms,
                               resident_added_bytes=resident_added_bytes,
                               reserved_added_bytes=reserved_added_bytes,samples=samples)
                    rows.append(row)
                    args.out.write_text(json.dumps(rows, indent=2)+"\n")
                    print(width, variant, phase, "accepted", precision["passed"], flush=True)
                del model, data
            except Exception as error:
                rows.append(dict(width=width, scalars=4*width, variant=variant, error=repr(error)))
                args.out.write_text(json.dumps(rows, indent=2)+"\n")
                print(width, variant, "ERROR", repr(error), flush=True)
            torch.use_deterministic_algorithms(False)
            from tolerance_candidates import _COMPILED
            _COMPILED.clear()
            from tolerance_graphs import _RECORDS
            _RECORDS.clear()
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
