#!/usr/bin/env bash
# Reproduce this 5k-anchor study; the main production benchmark supports the
# full token sweep. Requires the working AB-GATr application environment.
set -euo pipefail
if [ "$#" -lt 4 ]; then
 echo "Usage: $0 PYTHON NATIVE_GATR APPLICATION OUTPUT [CUDA_DEVICE] [--bf16-control]" >&2
 exit 2
fi
py=$1; native=$2; application=$3; output=$4
native=$(cd -- "$native" && pwd)
application=$(cd -- "$application" && pwd)
export CUDA_VISIBLE_DEVICES=${5:-0}
script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
mkdir -p "$output"
output=$(cd -- "$output" && pwd)
prototype="$output/frozen-prototype"
"$py" - "$script_dir" "$prototype" <<'PYTHON'
import hashlib,json,pathlib,sys,zipfile,torch
r,d=map(pathlib.Path,sys.argv[1:]); checks=json.loads((r/'artifact-checksums.json').read_text())
assert all(hashlib.sha256((r/k).read_bytes()).hexdigest()==v for k,v in checks.items())
if not d.exists():
 d.mkdir()
 with zipfile.ZipFile(r/'experimental-source.zip')as z:z.extractall(d)
m=json.loads((d/'SOURCE_MANIFEST.json').read_text());assert all(hashlib.sha256((d/k).read_bytes()).hexdigest()==v for k,v in m.items())
p=torch.cuda.get_device_properties(0)
print('GPU:',p.name,'capability:',torch.cuda.get_device_capability(),'VRAM GiB:',p.total_memory/1024**3,flush=True)
PYTHON
export PYTHONPATH="$prototype:$application:$application/src:$script_dir/tools:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export GATR_PORTABLE_RUNTIME_EXPERIMENT=1 GATR_COMPENSATED_FORWARD=cached GATR_COMPENSATED_WORD_ONLY=1 GATR_COMPENSATED_REUSE_CACHE=1 GATR_COMPENSATED_RANGE_POLICY=signal_budget GATR_COMPENSATED_FUSE_SCORE_ADJOINT=1
cd "$prototype"
"$py" -m pytest -q tests/gatr/primitives/test_packed_projection_adjoint.py tests/gatr/primitives/test_row_planar_attention.py tests/gatr/primitives/test_attention_pipeline.py "$script_dir/tools/test_packed_projection_training.py" --junitxml="$output/unit.xml"
extra=()
if [ "${6:-}" = --bf16-control ]; then extra+=(--bf16-control); fi
"$py" "$script_dir/tools/run_projection_planar_probe.py" --library "$prototype" --native "$native" --application "$application" --out "$output/study" --tools "$script_dir/tools" "${extra[@]}"
