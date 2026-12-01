# Runtime profiling and validation

The default optimization keeps native FP32 forward and uses guarded
three-product high/residual Tensor Core backward on SM75. Optional streaming
and cached forward strategies extend this path. External tensors,
weights, gradients and optimizer states remain FP32. Internal products use
normalized FP16 operands and FP32 accumulation; this is distinct from AMP.

FP32 acceptance checks use `atol=1e-5, rtol=1.3e-6`. BF16 uses PyTorch
dtype defaults (`atol=1e-5, rtol=0.016`); FP32 gradients, parameters and Adam
states retain the FP32 tolerance during BF16 autocast. Unsupported layouts, devices,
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

## Full training profiles

The new profiles preserve constructor signatures, parameter names and old state
dicts. Ordinary parameter training includes forward, loss, backward, zeroing
and Adam. The geometric benchmark has 13 transformer blocks, four heads and two
independent masked sequences; the token count is per sequence.

Run the complete 500/1k/5k/10k by 8/32, 16/64, 32/128 MV/scalar grid and 101
updates with three rotating geometric inputs:

```bash
CUDA_VISIBLE_DEVICES=0 python benchmarks/profile_library_training.py \
  --native-root /path/to/pristine-qualcomm-gatr \
  --memory-budget-gb 48 --out results/full-training
```

Add `--application-root /path/to/VASCUL-AID` for the read-only AB-GATr control.
BF16 is deferred explicitly on local hardware without native support; emulated
BF16 tensor operations do not qualify as a native BF16 attention baseline.
Native capacity failures are retried with identical block checkpointing on both
sides. Failed precision checks never count as accepted speedups. Raw validation
arrays remain outside Git under the output directory.

To use the new FP32 paths, extend the exports above before importing GATr:

```bash
export GATR_FUSED_CUDA="$GATR_FUSED_CUDA,inactive_grade"
export GATR_COMPENSATED_RANGE_POLICY=signal_budget
export GATR_COMPENSATED_FUSE_SCORE_ADJOINT=1
export GATR_COMPENSATED_FORWARD=streaming  # or cached
export GATR_COMPENSATED_MEMORY_BUDGET_MB=49152  # 48 GiB cache-planning budget
```

`native` remains the default forward policy and `conservative` the default range
policy. `inactive_grade` replaces inactive grade dropout with one owning copy
and the same nonfinite propagation. The signal-budget screen collects ranges
in fused kernels; the complete per-row logit-conditioning screen remains
mandatory. The score-adjoint fusion removes a temporary FP32 dP matrix. The key
translation correction prevents tiny numerical key-gradient sums from causing
Adam bias drift.

The streaming policy recomputes probabilities during backward. The cached
policy saves immutable packed probabilities and reduces backward work, using
more memory. At the measured 5k/16/64 target, cached training used about 16 GB
of allocated memory; streaming used about 5.6 GB. The cache reserve defaults to
8192 MiB and the per-call cache limit to 4096 MiB. Set
`GATR_COMPENSATED_CACHE_RESERVE_MB` and `GATR_COMPENSATED_CACHE_CALL_MB` to tune
these limits. `GATR_COMPENSATED_MEMORY_BUDGET_MB=0` uses actual device headroom;
a positive value caps the headroom used for cache decisions. These limits
leave space for later work and do not replace the framework allocator limit.
The profiler raises the reserve to 110% of measured native peak allocation
when that exceeds the requested reserve. Query blocking disables probability
caching. Unsupported shapes retain streaming or native attention.

The screens are empirical safeguards, not universal error certificates. The
committed tests cover output/VJP comparisons, all parameter gradients,
checkpoint and Adam state, near ties, cancellation, concentrated values,
repeated backward, higher derivatives, changing inputs and gradient
accumulation. The new presets do not combine MLP graph replay. Compilation of
whole blocks and MLPs passed the tested precision gates but reduced throughput
in the local study, so those experiments were not retained as optimizations.

For Ampere, opt in only while running the same validation protocol:

```bash
python benchmarks/compile_compensated_targets.py --out results/ampere-codegen.json
CUDA_VISIBLE_DEVICES=0 python benchmarks/profile_library_training.py \
  --native-root /path/to/pristine-qualcomm-gatr --experimental-ampere \
  --memory-budget-gb 48 --out results/ampere-training
```

The experimental compensated gate supports SM80/86 on Torch 2.5.1/Triton 3.1.
H100 is SM90 and is not enabled by the Ampere flag. A separate experimental
`--experimental-hopper` entry point is provided by
[`benchmark_abgatr_reproducibility.py`](benchmark_abgatr_reproducibility.py);
see [the protocol and H100 trace command](ABGATR_REPRODUCIBILITY.md).
The SM75 fused/PGA/MLP paths remain gated; H100 runtime validation is pending.
All 54 local code-generation cases compiled and fit their target shared-memory
limits. Packed-word products use a single-stage pipeline to avoid a Triton 3.1
Ampere code-generation failure. This is compile-only evidence: Ampere runtime,
BF16 stability and precision acceptance require the hardware run. BF16 retains
native attention. The prior Ampere alternatives below remain available.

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

Application controls use regular AB-GATr with both application runtime flags off by default. Add `--application-runtime-optimizations --application-cuda-graphs` to either training profiler to benchmark its existing structural optimizations and graph replay. The application source is read unchanged; result JSON records successful captures and training forward replays. Compare both native and candidate libraries with the same flags. Graph capture and compilation warm-up are excluded from steady-state timing.

The [November 2026 training report](../docs/runtime/training-20261128/report.html) contains the cumulative stage study, full size/width grid, independent changing-input controls, AB-GATr runtime/graph controls, precision maxima, FLOP/traffic estimates and memory tradeoffs. CSV/JSON and PNG/vector-PDF figures are stored alongside it. Re-render with `python benchmarks/report_library_training.py --manifest docs/runtime/training-20261128/data.json --out /path/to/report`.

Probability caching is switchable and **enabled by default** in the optimized
cached preset. Set `GATR_COMPENSATED_CACHE=0` to disable it, or pass
`--no-cache-probabilities` to either training profiler. Use
`GATR_COMPENSATED_CACHE=1` / `--cache-probabilities` to turn it on.
When off, the cached preset uses the lower-memory streaming/recompute strategy;
outputs and gradients retain the same tolerance checks. When on, the existing
physical-memory, planning-budget and reserve guards can still choose a fallback.
These switches apply to probability caching within the selected optimized
attention policy; the library's forward-policy default remains Native.

The [AB-GATr workspace-stage report](../docs/runtime/abgatr-20261128/report.html)
profiles graph-enabled 5k/10k training before the next optimization campaign.
Fused word backward budgets one transient matrix; unfused backward budgets two.
Cached probabilities separately reserve the largest extra score-adjoint matrix.
At 10k/16/64 this enables an existing backward path and improves full training
by 6.1% (within-run interval 4.6–6.7%), reaching 2.32x Native GATr with the same
application flags. Other widths are checked too; some trade more transient
memory for time. Native 10k/32/128 needs matched checkpointing on the local GPU.
The diagnostic trace preserves captured projection modules and verifies that
their forward replay counters advance during profiling.

The cached SM75 16-MV attention adjoint can store the already consumed high
halves in contiguous internal FP16 tapes. Public tensors and accumulation stay
FP32; the full saved probability words remain immutable. The default
`GATR_COMPENSATED_SCORE_TAPE=compact` writes probability and score high halves
in the score producer, then uses them for the existing one-product DV/DQ/DK.
The two half workspaces together occupy the former 32-bit score workspace.
Set `GATR_COMPENSATED_SCORE_TAPE=high` to compact only scores, or `legacy` to
use the prior word layout for matched controls. Other product counts, channel
families and hardware retain their existing implementations. This switch does
not enable the compensated attention backend or change its admission guards.

The [score-tape training report](../docs/runtime/score-tape-compaction/report.html)
records the full FP32 matrix, 101-update changing-input checks, kernel profiles,
and memory tradeoffs. Three clean-source ABBA cycles measure a 3.35% incremental
speedup (95% interval 0.78–5.98% under the stated cycle-level analysis). A fresh
regular AB-GATr 5k / 16-MV / 64-scalar comparison measures 3.160x full-training
speedup over pristine Native with application runtime optimizations and CUDA
graphs enabled on both sides. All 47 runs and 3,463 regression tests pass the
reported checks; 74 tests skip. The 4x target remains unmet. BF16 and Ampere
execution remain deferred to hardware validation.


## Large-region streaming adjoint

The [streaming-adjoint report](../docs/runtime/streaming-score-adjoint/report.html)
contains the refreshed regular AB-GATr results, the complete 500/1k/5k/10k ×
8/32, 16/64, 32/128 matrix with probability caching on/off, phase timings,
allocated/reserved peaks, and changing-input Adam checks. Application runtime
optimizations and CUDA graphs are enabled on both sides. The synthetic fixture
has zero extra queries and dropout disabled; these are not the separate AAA
profiler's dropout=0.1, one-query, forward/backward-only measurements.

`GATR_COMPENSATED_STREAMING_LSE_ADJOINT=1` is the default inside the supported
optimized path. It saves packed Q/K and row normalizers from the unchanged
three-product streaming forward and fuses backward score reconstruction,
normalization and score packing in feature tiles. It applies only to validated
FP32 SM75 calls with four heads, 128/160 packed QK/value widths and 8192–16384
tokens per region. Set the variable to `0` for the preceding streaming adjoint.
It leaves the 5k kernel path unchanged. It does not enable the compensated
backend by itself.

The logical matrix FLOP count is unchanged. Saved Q/K and row normalizers cost
additional linear memory; avoiding the old materialized FP32 scores and packed probability words does
not reduce total quadratic scratch because score/probability half tapes take
their place. `--no-cache-probabilities` still disables quadratic saved probabilities;
it can retain this linear tape. Unsupported, unsafe, partial and higher-order
calls keep the preceding or Native fallback. Shared or nearly identical query
heads use Native fallback after a stricter Adam trajectory exposed an error in
the preceding backend. Guard compilation failures also select Native.

Reproduce the ordinary parameter-training control from this checkout:

```bash
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TORCHINDUCTOR_COMPILE_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export GATR_COMPENSATED_WORD_ONLY=1 GATR_COMPENSATED_REUSE_CACHE=1
export GATR_COMPENSATED_RANGE_POLICY=signal_budget
export GATR_COMPENSATED_FUSE_SCORE_ADJOINT=1
export GATR_COMPENSATED_FORWARD=cached
export GATR_COMPENSATED_MEMORY_BUDGET_MB=49152
python benchmarks/benchmark_library_network.py \
  --native-root /path/to/pristine-qualcomm-gatr \
  --application-root /path/to/VASCUL-AID --architecture abgatr \
  --application-runtime-optimizations --application-cuda-graphs \
  --no-input-gradients --tokens 5000 10000 --widths 16 \
  --backends compensated_backward \
  --features attention,routing,norm,norm_fused,views,select,attention_strides,pack_shared_heads,gp_backward,join_backward,inactive_grade,mlp_graph,mlp_graph_sparse \
  --adaptive-cache-reserve --data-variants 3 --warmup 3 --repeats 98 \
  --cache-probabilities --out results/streaming-adjoint
```

Use `--no-cache-probabilities` and a separate output directory for the cache-off
control, or add `--trace` for kernel/operator profiles. The larger 10k/32/128
local-memory case requires `--checkpoint-blocks` on both sides; the matrix report
uses that setting only for that case. BF16 and Ampere runtime acceptance remain
pending user hardware validation; earlier Ampere additions are retained.

## Anchor/channel reproducibility and hardware dispatch

The [1k/5k/10k/15k AB-GATr report](../docs/runtime/abgatr-anchor-sweep-20261130/report.html)
includes all 12 local cases, peak allocated/reserved VRAM and the supplied H100
fallback results. The [source-backed diagnosis](../docs/runtime/abgatr-anchor-sweep-20261130/analysis.md)
explains width-16 specializations, memory/capture thresholds and the SM90 gate.
Use [the reproducibility script and H100 qualification command](ABGATR_REPRODUCIBILITY.md)
to identify actual custom forward/backward calls and collect post-timing traces.
That original sweep predates device execution of the SM90 path. Subsequent
hardware checks are recorded in the portable reports below; the cross-device
2–3× target remains unmet.

The [portable memory and attention report](../docs/runtime/portable-memory-20261201/report.html)
contains 13 matched RTX 6000/H100 controls, forward/backward phases, measured
peak VRAM, arithmetic tradeoffs and rejected allocation strategies. Bounded query
chunks improve the local 15k, 16/64 training step from 6.44 to 5.49 seconds while
passing strict tolerance checks and a separate 101-update trajectory. The H100
increment is only about 1.3% with dropout 0.1 and a tie with dropout 0.0, so the
prototype is supplied as a frozen experimental bundle rather than enabled in
the installed library. Its launcher prints GPU metadata before profiling.

Protected H100 traces preserve all 15 module replays. At 15k, 16/64 and dropout
0.1, native attention accounts for 88.87% of the current optimized GPU work,
including 63.70% in attention backward. The report includes raw kernel tables
and explains why changes to the other modules alone cannot deliver the target
in that configuration. These diagnostic kernel sums are separate from normal
wall-clock benchmark samples.

The [stochastic fallback follow-up](../docs/runtime/stochastic-native128-20261201/report.html)
qualifies an experimental native-forward/guarded-backward option for the
128-feature family when its centered cache cannot fit. H100 15k, 16/64 training
with dropout 0.1 falls from 1.708 to 1.313 seconds (1.30× incremental; 1.88× over
fresh native), with all benchmark checks and a separate 101-update H100
trajectory passing. The 5k and dropout-0 controls are inactive ties. The report
includes a frozen reproduction bundle. A subsequent 48 GB L40S control loses
14 of 15 block graphs to memory admission and regresses. The report records
this result and the inactive or tied layout/pipeline controls. This option is
not activated in the installed production library.

The [cold allocator follow-up](../docs/runtime/cold-reclaim-20261201/report.html)
passes 133 local tests, 45 L40S tests, all 13 full-model benchmark arms and a
separate 101-update check. It brings no repeat-controlled training improvement
on L40S or the RTX 6000 at 8/32, 16/64 and 32/128 channels. L40S graph coverage
recovers only from one to two modules, with higher reserved peak VRAM. This
experimental option is also withheld. The report includes all timing/memory
controls, dispatch counters and frozen source/tests for reproduction.

A separate forward/backward graph-pool control also passes every numerical
check without improving L40S training. Lowering the reserve to the existing
8 GiB library default restores 14 of 15 records, yet runtime remains unchanged.
Thus graph admission alone does not explain the regression. The same report
preserves these controls and their separate source/tests; neither option is
activated in the installed production library.

The [linear-workspace backward study](../docs/runtime/atomic-portability-20261201/report.html)
includes native/buffered/atomic kernel comparisons on RTX 6000, H100 and L40S,
109 tests on each device, a local 101-update qualification, and full L40S
training controls. The new path modestly improves one L40S case (about 4.7%
over the current optimized baseline), but H100 prefers the buffered kernel and
the largest channel width regresses. The 2–3× portable training target remains
unmet. The report preserves FLOP formulas, memory, samples and frozen source;
this candidate is also disabled in production.
