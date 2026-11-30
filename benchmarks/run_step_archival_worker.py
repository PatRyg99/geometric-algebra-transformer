"""Validation-only worker: archive every Adam update, outside performance claims.

The application source and benchmark worker are unchanged. Install a wrapper
before running the worker; capture its top-level training outputs and full state
at each completed update. CPU copies deliberately invalidate timing results.
"""
from pathlib import Path
import os, sys, inspect, runpy, json
import torch

archive = Path(os.environ["GATR_STEP_ARCHIVE"])
archive.mkdir(exist_ok=True, parents=True)
original = torch.optim.Adam.step
counter = 0


def cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [cpu(v) for v in value]
    return value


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
            raise RuntimeError("Cannot find benchmark step state; refuse partial archival")
        model = frame.f_locals["model"]
        state = dict(
            outputs=cpu(frame.f_locals["out"]),
            parameter_gradients={name: cpu(p.grad) for name, p in model.named_parameters()},
            parameters=cpu(model.state_dict()),
            optimizer={name: cpu(self.state[p]) for name, p in model.named_parameters()},
            cuda_rng_state=torch.cuda.get_rng_state(),
        )
    finally:
        del frame
    torch.save(state, archive / f"{counter:04d}.pt")
    counter += 1
    print("VALIDATION_ONLY_ARCHIVED_UPDATE", counter, flush=True)
    return result


torch.optim.Adam.step = step
benchmark = Path(sys.argv[1])
sys.argv = sys.argv[1:]
sys.path.insert(0, str(benchmark.parent))
runpy.run_path(str(benchmark), run_name="__main__")
(archive / "complete.json").write_text(
    json.dumps(
        {
            "updates": counter,
            "timing_valid": False,
            "reason": "Every-update CPU output/gradient/checkpoint/Adam archival",
        }
    )
)

# Tensor copies and serialization make these validation-only samples.
result_path = Path(sys.argv[sys.argv.index("--out") + 1]) / "result.json"
result = json.loads(result_path.read_text())
result.update(timing_valid=False, trajectory_validation=True)
result_path.write_text(json.dumps(result, indent=2))
