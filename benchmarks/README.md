# Runtime profiling and validation

The supported optimization keeps native FP32 forward and uses guarded
three-product high/residual Tensor Core backward on SM75. External tensors,
weights, gradients and optimizer states remain FP32. Internal products use
normalized FP16 operands and FP32 accumulation; this is distinct from AMP.

All acceptance checks use `atol=1e-5, rtol=1.3e-6`. Unsupported layouts, devices,
precision settings, large adjoints, insufficient workspace and inconclusive
softmax distributions retain native behavior. Defaults and state-dict keys are
unchanged. Set highest precision **after application imports**:

```python
import torch
torch.set_float32_matmul_precision("highest")
torch.backends.cuda.matmul.allow_tf32 = False
```

For library use, set these before importing GATr:

```bash
export GATR_ATTENTION_BACKEND=compensated_backward
export GATR_FUSED_CUDA=attention,routing,norm,norm_fused,views,select,attention_strides,pack_shared_heads,gp_backward,join_backward
export GATR_COMPENSATED_WORD_ONLY=1 GATR_COMPENSATED_REUSE_CACHE=1
```

The compensated backend defaults to regions with at least 4096 tokens. Smaller
calls retain compact native attention. `GATR_COMPENSATED_QUERY_BLOCK=1024`
bounds quadratic workspace at a runtime cost. `gp_backward` and `join_backward`
are independent optional flags; small-width GP gains can be a statistical tie.
`mlp_graph,mlp_graph_shared,views` optionally shares MLP graph pools. Graph
capture retains native GP/join behavior, so isolated gains cannot be multiplied
by replay gains.

Run from the library checkout. Output directories are generated and ignored:

```bash
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TORCHINDUCTOR_COMPILE_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m pytest -q tests

# Every command covers 500/1000/2000/5000/10000 tokens and MV widths 8/16/32.
# Scalar widths are 4x MV widths; four heads use 2x expanded QKV projections.
GATR_COMPENSATED_WORD_ONLY=1 GATR_COMPENSATED_REUSE_CACHE=1 \
  python benchmarks/sweep_attention.py --backends compensated_backward-select \
  --scope geometric --adjoint-scale 1e-6 --out results/attention
GATR_COMPENSATED_WORD_ONLY=1 GATR_COMPENSATED_REUSE_CACHE=1 \
  python benchmarks/sweep_attention.py --backends compensated_backward-select \
  --scope core --adjoint-scale 1 --out results/large-adjoints

# Requires the VASCUL-AID application alongside the library; reads it unchanged.
for n in 500 1000 2000 5000 10000; do
  GATR_COMPENSATED_WORD_ONLY=1 GATR_COMPENSATED_REUSE_CACHE=1 \
    python benchmarks/profile_abgatr_5k.py --backend compensated_backward-select \
    --anchors "$n" --extra-queries 0 \
    --candidate-features attention_strides,pack_shared_heads,gp_backward,join_backward \
    --out "results/abgatr/$n"
done

# Loss scaling and changing-data optimizer trajectory.
GATR_COMPENSATED_WORD_ONLY=1 GATR_COMPENSATED_REUSE_CACHE=1 \
  python benchmarks/profile_abgatr_5k.py --backend compensated_backward-select \
  --anchors 5000 --widths 32 --extra-queries 0 --vary-data --loss-scale 100 \
  --candidate-features attention_strides,pack_shared_heads,gp_backward,join_backward \
  --out results/loss100
GATR_COMPENSATED_WORD_ONLY=1 GATR_COMPENSATED_REUSE_CACHE=1 \
  python benchmarks/profile_abgatr_5k.py --backend compensated_backward-select \
  --anchors 5000 --widths 32 --extra-queries 0 --vary-data --repeats 101 \
  --candidate-features attention_strides,pack_shared_heads,gp_backward,join_backward \
  --out results/long101

# Same input/weights in separate pristine and optimized library processes.
git worktree add /tmp/gatr-native origin/main
GATR_COMPENSATED_WORD_ONLY=1 GATR_COMPENSATED_REUSE_CACHE=1 \
  python benchmarks/benchmark_library_network.py --architecture abgatr \
  --native-root /tmp/gatr-native --backends compensated_backward --no-input-gradients \
  --features attention,routing,norm,norm_fused,views,select,attention_strides,pack_shared_heads,gp_backward,join_backward \
  --out results/pristine

for upt in config features; do
  GATR_COMPENSATED_WORD_ONLY=1 GATR_COMPENSATED_REUSE_CACHE=1 \
    python benchmarks/profile_abgatr_upt.py --upt "$upt" \
    --candidate-features attention_strides,pack_shared_heads,gp_backward,join_backward,views \
    --out "results/upt-$upt"
done
```

`profile_abgatr_5k.py --trace` exports a Chrome trace and operator tables.
Add `--compile-attention --compile-policy no-fma-rn-eager-kernels-uncached`
for the validated assembly-compilation experiment. Bare whole-model
`torch.compile` has no numerical guarantee from this work. Compilation and
profiler settings remain process-local.

`check_attention_edges.py` and `check_attention_optimizer_edges.py` reproduce
finite cancellation, nearly tied logits, low-score outliers and Adam states.
Use `--low-score-outliers 2`, `--orthogonal-key-variation`, or
`--tokens 33 --cases random offset_random cancelled_random rare_top` for the
additional optimizer families. `audit_finite_archives.py` explicitly checks
all tensors retained by the isolated pristine comparison.

## Ampere additions retained for hardware validation

The optional SM80/SM86 `triton-ieee`, `triton-tf32x3`,
`triton-compact-ieee` and `triton-compact-tf32x3` paths are retained at the
user's request. They are **compile-tested only**, with no accepted numerical
or speed claim on Ampere. Unsupported calls use native fallbacks. Run the
same tolerance gates before accepting a gain on that GPU:

```bash
python benchmarks/compile_attention_targets.py --compact --out results/ampere-compile.json
python benchmarks/check_attention_edges.py --backend triton-compact-tf32x3 \
  --out results/ampere-edges
python benchmarks/check_attention_optimizer_edges.py --backend triton-compact-tf32x3 \
  --out results/ampere-adam
python benchmarks/sweep_attention.py --backends triton-compact-tf32x3 \
  --adjoint-scale 1e-6 --out results/ampere-training
```

The local Torch 2.5.1 environment has no `torch.nn.attention.varlen`. Existing
capability-checked native varlen dispatch remains available where supported;
matching-length FP32 SDPA is separately tested. No BF16 training-stability
claim is made. The committed report contains measured training gains, FLOP
subtotals, memory costs and exclusions; bulk experiment dumps are omitted.

Legacy `flash`, `flash_aos` and `scalar_joint` forward flags now select native
behavior because stronger coupled checks rejected those variants. Use the
independent guarded `gp_backward` option for validated sparse GP gradients.
