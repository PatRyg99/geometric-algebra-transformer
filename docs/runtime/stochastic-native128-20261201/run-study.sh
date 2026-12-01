#!/usr/bin/env bash
set -euo pipefail
: "${AB_ROOT:?Set AB_ROOT to the application checkout}"
: "${NATIVE_ROOT:?Set NATIVE_ROOT to pristine Qualcomm GATr}"
study_root="$(cd -- "$(dirname -- "$0")" && pwd)"
study_python="${PYTHON:-python}"
export PYTHONPATH="$study_root/tools:$study_root/library:$AB_ROOT:$AB_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
"$study_python" - <<'PY'
import json,torch
if not torch.cuda.is_available():raise SystemExit("CUDA GPU required")
p=torch.cuda.get_device_properties(0)
print(json.dumps(dict(gpu=p.name,capability=[p.major,p.minor],multiprocessors=p.multi_processor_count,
    total_vram_gib=p.total_memory/2**30,torch=torch.__version__,cuda=torch.version.cuda)),flush=True)
if p.major < 8: raise SystemExit("Performance runner requires SM80+; SM75 forcing is numerical qualification only")
PY
exec "$study_python" "$study_root/tools/run_stochastic_native128_probe.py" \
  --library "$study_root/library" --native "$NATIVE_ROOT" --application "$AB_ROOT" \
  --out "${OUT_ROOT:-$study_root/results}" --tools "$study_root/tools"
