"""Validation only: compare every completed Adam update to the archived Native state.

CPU copies/checks invalidate timings; no candidate per-update tensors are kept.
"""
from pathlib import Path
import os, sys, inspect, runpy, json, torch

reference = Path(os.environ["GATR_STEP_REFERENCE"])
output = Path(os.environ["GATR_STEP_COMPARISONS"])
output.parent.mkdir(parents=True, exist_ok=True)
benchmark = Path(sys.argv[1])
sys.argv = sys.argv[1:]
sys.path.insert(0, str(benchmark.parent))
from benchmark_library_network import compare

original = torch.optim.Adam.step
counter = 0
rows = []


def cpu(v):
    if isinstance(v, torch.Tensor):
        return v.detach().cpu().clone()
    if isinstance(v, dict):
        return {k: cpu(t) for k, t in v.items()}
    if isinstance(v, (tuple, list)):
        return [cpu(t) for t in v]
    return v


def step(self, *args, **kwargs):
    global counter
    result = original(self, *args, **kwargs)
    frame = inspect.currentframe().f_back
    try:
        while frame is not None and not (
            frame.f_code.co_name == "step" and "out" in frame.f_locals and "model" in frame.f_locals
        ):
            frame = frame.f_back
        if frame is None:
            raise RuntimeError("Refuse incomplete per-update Native comparison")
        model = frame.f_locals["model"]
        value = dict(
            outputs=cpu(frame.f_locals["out"]),
            parameter_gradients={name: cpu(p.grad) for name, p in model.named_parameters()},
            parameters=cpu(model.state_dict()),
            optimizer={name: cpu(self.state[p]) for name, p in model.named_parameters()},
            cuda_rng_state=torch.cuda.get_rng_state(),
        )
    finally:
        del frame
    expected = torch.load(reference / f"{counter:04d}.pt", weights_only=True)
    checks = compare(expected, value)
    del expected, value
    bad = [v for v in checks if not v["passed"]]
    row = dict(
        update=counter + 1,
        checks=len(checks),
        passed=not bad,
        failures=bad[:5],
        maximum_absolute_by_category={
            key: max(
                (
                    x.get("max_absolute", 0.0)
                    for x in checks
                    if x["path"].startswith("/" + key + "/")
                ),
                default=0.0,
            )
            for key in ("outputs", "parameter_gradients", "parameters", "optimizer")
        },
    )
    rows.append(row)
    output.write_text(json.dumps(rows, indent=2))
    counter += 1
    if bad:
        raise RuntimeError(("Native per-update pointwise failure", counter, bad[:3]))
    print("VALIDATION_ONLY_NATIVE_UPDATE", counter, "PASS", flush=True)
    return result


torch.optim.Adam.step = step
runpy.run_path(str(benchmark), run_name="__main__")
assert counter == int(sys.argv[sys.argv.index("--repeats") + 1]) + int(
    sys.argv[sys.argv.index("--warmup") + 1]
), counter
output.with_name("complete.json").write_text(
    json.dumps(
        dict(
            updates=counter,
            passed=True,
            timing_valid=False,
            checks=sum(v["checks"] for v in rows),
            reference=str(reference),
        )
    )
)

# Tensor copies and serialization make these validation-only samples.
result_path = Path(sys.argv[sys.argv.index("--out") + 1]) / "result.json"
result = json.loads(result_path.read_text())
result.update(timing_valid=False, trajectory_validation=True)
result_path.write_text(json.dumps(result, indent=2))
