"""Validation-only comparison of every one of 101 Adam updates."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

p = argparse.ArgumentParser()
p.add_argument("--library", type=Path, default=Path(__file__).resolve().parents[1])
for name in ("native", "application", "out"):
    p.add_argument("--" + name, type=Path, required=True)
p.add_argument("--tokens", type=int, default=5000)
p.add_argument("--width", type=int, default=16)
p.add_argument("--dropout", type=float, default=0.0)
p.add_argument("--active-grade", action="store_true")
p.add_argument("--stochastic-block-graphs", action="store_true")
p.add_argument("--early-guards", action="store_true")
p.add_argument("--experimental-portable", action="store_true")
p.add_argument("--updates", type=int, default=101)
a = p.parse_args()
if a.updates < 1:
    p.error("--updates must be positive")
a.out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(a.library / "benchmarks"))
from benchmark_abgatr_reproducibility import FEATURES

root = Path(__file__).resolve().parent
base = [
    str(a.library / "benchmarks/benchmark_library_network.py"),
    "--native-root",
    str(a.native),
    "--application-root",
    str(a.application),
    "--checkpoint",
    str(a.out / "checkpoint.pt"),
    "--n",
    str(a.tokens),
    "--width",
    str(a.width),
    "--repeats",
    str(a.updates),
    "--warmup",
    "0",
    "--data-variants",
    "3",
    "--no-input-gradients",
    "--architecture",
    "abgatr",
    "--application-runtime-optimizations",
    "--application-cuda-graphs",
    "--library-block-graphs",
    "--backend",
    "compensated_backward",
    "--features",
    FEATURES + (",active_grade" if a.active_grade else ""),
    "--dropout",
    str(a.dropout),
    "--tensor-archive-root",
    str(a.out / "arrays"),
]
if a.stochastic_block_graphs:
    base += ["--stochastic-block-graphs"]
if a.early_guards:
    base += ["--early-guards"]
env = dict(
    os.environ,
    CUBLAS_WORKSPACE_CONFIG=":4096:8",
    PYTHONDONTWRITEBYTECODE="1",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    NUMBA_NUM_THREADS="1",
    NUMEXPR_NUM_THREADS="1",
    TORCHINDUCTOR_COMPILE_THREADS="1",
    GATR_COMPENSATED_FORWARD="cached",
    GATR_COMPENSATED_WORD_ONLY="1",
    GATR_COMPENSATED_REUSE_CACHE="1",
    GATR_COMPENSATED_RANGE_POLICY="signal_budget",
    GATR_COMPENSATED_FUSE_SCORE_ADJOINT="1",
    GATR_COMPENSATED_MEMORY_BUDGET_MB="49152",
    GATR_COMPENSATED_CACHE_RESERVE_MB="8192",
    GATR_STEP_ARCHIVE=str(a.out / "updates"),
    GATR_STEP_REFERENCE=str(a.out / "updates"),
    GATR_STEP_COMPARISONS=str(a.out / "every-update.json"),
)
if a.experimental_portable:
    env["GATR_PORTABLE_RUNTIME_EXPERIMENT"] = "1"
for side, wrapper in [
    ("native", "run_step_archival_worker.py"),
    ("candidate", "run_step_comparison_worker.py"),
]:
    command = [
        sys.executable,
        str(root / wrapper),
        *base,
        "--worker",
        side,
        "--out",
        str(a.out / side),
    ]
    (a.out / (side + "-command.json")).write_text(json.dumps(command, indent=2))
    with (a.out / (side + ".log")).open("w") as log:
        status = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
    if status.returncode:
        raise SystemExit(status.returncode)
proof = json.loads((a.out / "complete.json").read_text())
assert proof["updates"] == a.updates and proof["passed"]
import torch
from benchmark_library_network import compare

native = json.loads((a.out / "native/result.json").read_text())
candidate = json.loads((a.out / "candidate/result.json").read_text())
checks = compare(
    torch.load(native["validation_archive"], weights_only=True, map_location="cpu"),
    torch.load(candidate["validation_archive"], weights_only=True, map_location="cpu"),
)
(a.out / "initial-final-precision.json").write_text(json.dumps(checks, indent=2))
assert all(c["passed"] for c in checks), "Initial/final precision failed"
proof.update(initial_final_checks=len(checks), seed=6119, data_variants=3)
(a.out / "complete.json").write_text(json.dumps(proof, indent=2))
# Preserve JSON proofs, initial/final arrays, hashes and commands. The large
# per-update Native tensor archive is transient and recreated by this script.
for tensor in (a.out / "updates").glob("*.pt"):
    tensor.unlink()
print(json.dumps(proof), flush=True)
