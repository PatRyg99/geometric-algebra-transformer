> Historical report: profiles using `flash`, `flash_aos` or `scalar_joint` are superseded. Those forward flags now retain native behavior after stronger checks failed. See the [current validated report](attention-runtime/REPORT.md).

# GATr runtime optimisation with accepted FP32 tolerances

Work is on `runtime-tolerant-optimisations`, branched from `runtime-optimisations` at `8f3122f`. The package checkout is `geometric-algebra-transformer/` in the VASCUL-AID workspace. The native Qualcomm reference is pinned at `6afc26f`.

The recommended additions are fused geometric normalization, capture-safe blade views, and feedforward CUDA graph replay with captured backward. Public layer signatures and state-dict keys stay unchanged. Joint scalar projection and the native-layout flash-clifford product are retained as explicit experimental options. They pass the full-model mean-loss checks, but some unnormalized composed adjoints exceed the accepted tolerance, so they are excluded from the recommendation.

## Measured result

The recommended profile reduces complete-model forward/backward runtime by approximately 43–44% against native Qualcomm GATr. All final confidence intervals below exclude 1.0×. The table reports paired medians, with 95% intervals for combined training.

| MV/scalars | Inference vs native | Backward vs native | Combined vs native [95% CI] | Combined vs prior [95% CI] |
| --- | --- | --- | --- | --- |
| 8/32 | 1.603× | 1.920× | 1.759× [1.742, 1.784] | 1.633× [1.626, 1.664] |
| 16/64 | 1.584× | 1.940× | 1.779× [1.767, 1.805] | 1.629× [1.616, 1.636] |
| 32/128 | 1.563× | 1.894× | 1.755× [1.728, 1.788] | 1.626× [1.588, 1.640] |

The final suite passed **1,608 tests**, with one skip. All 18 equal-weight AdamW/checkpointed-LoRA step comparisons pass. The 31-pair full-model checks have maximum output error 1.91e-6 and maximum parameter-gradient error 4.77e-7. A separate final-source recheck has maxima 2.09e-6 and 7.15e-7. Every checked element passes the accepted bound. Independent AdamW weight trajectories are separately documented below.

The local AB-UPT 192-channel configuration remains about 5.6–5.8× faster for combined training. Matching stored feature dimensions leaves AB-UPT about 4.2–5.9× faster, with substantially different parameter counts. The complete per-phase and model-size records are included in the raw comparison files.

[All timing, precision, memory and FLOP tables](study/tolerance-tables.md), [timing CSV](study/tolerance-timings.csv), [FLOP and kernel-count CSV](study/tolerance-flops.csv), [raw experiments](study/results/).

![Forward and backward speedups with paired confidence intervals](study/figures/tolerance-speedups.png)

![Normalization and feedforward graph ablations](study/figures/tolerance-stages.png)

![Transient and resident memory](study/figures/tolerance-memory.png)

![Isolated component measurements](study/figures/tolerance-components.png)

## Precision contract and measurements

Every element is checked with `abs(candidate-reference) <= 1e-5 + 1.3e-6 * abs(reference)`. Shape, dtype, gradient presence and finite-value behavior are checked separately. All computation stays FP32. TF32 and mixed precision are disabled. Higher derivatives use ordinary differentiable PyTorch paths where necessary.

The complete model is the local AB-GATr implementation with its actual boundary/domain stems, anchor pooling, alternating self/cross attention, feedforwards and task heads. The fixture has 512 surface and 1,024 domain tokens with supplied geometry edges and one anchor per four tokens. Every experiment uses 8/32, 16/64 and 32/128 multivector/scalar channels. A second 2,048-domain-token fixture checks a held-out length. This is a reproducible synthetic workload, not a dataset accuracy or convergence experiment.

The hardware is Quadro RTX 6000, SM75, with Torch 2.5.1+cu124, Triton 3.1.0 and xFormers 0.0.29.post1. Feature gates restrict the new CUDA paths to this validated stack. Other configurations use reference implementations.

Timings alternate reference and candidate inside one process using the same model and weights. Backward tape construction is outside the isolated-backward timer. Training includes forward and backward, excluding an optimizer step. Warmup and capture costs are recorded separately. Final native comparisons use 31 pairs per condition, and prior-branch controls use 21. Confidence intervals use 10,000 bootstrap resamples of paired runtime ratios. The identical-code A/A control is included. Earlier two-worker absolute timings could show substantial worker bias; those results are excluded from the new headline comparisons.

The pinned native functions are restored temporarily with [tolerance_native.py](study/tolerance_native.py), including imported aliases and the local EquiLinear bridge. Route reuse and optional kernels are disabled for that reference. Native join-table construction is warmed before steady-state timing.

## Decisions from the experiments

| Direction | Implemented or investigated | Decision |
| --- | --- | --- |
| Equivariant projection | Prior packed BMM path, compact BMM, nine structured GEMMs, packed adjoints, Triton packing, compiled projections | Keep the prior packed path. Alternative contraction layouts and structured GEMMs did not give a reliable complete-model improvement. Some compiled variants hit the Dynamo cache limit. |
| Scalar projection and gradient accumulation | Joint scalar GEMM and shared input adjoint | Experimental `scalar_joint`. Preserve separate original weight-gradient GEMMs after the joined weight adjoint failed a strict cancellation case. Composed arbitrary-adjoint cases still fail, so the recommended profile uses ordinary scalar projections. |
| Geometric normalization | Division/clamp variants, BMM formulation, compiled norm, fused Triton forward/backward | Recommend `norm_fused`. It removes intermediates and launches, keeps the clipping derivative, and passes isolated and composed adjoint checks. |
| Attention assembly and routing | Existing fused assembly and route reuse, direct distance features, static einsum paths, BMM substitutions | Keep the validated prior fused attention/routing paths. Further changes mostly tie or regress at model level. |
| Attention dispatch | Matching-head SDPA, block-wise SDPA, native varlen fallback | Preserve the existing optional dispatch. The measured SDPA alternatives do not establish a useful gain on this workload. |
| Native varlen | Both local Torch environments were probed at all widths | Torch 2.5 lacks the API. The newer environment's kernel rejects SM75. No native-varlen performance claim is made. |
| Kingdon | Eager Algebra backend, raw-object compile, tensor-only generated-expression compile | Eager is substantially slower. Raw-object compilation fails; compiling generated tensor expressions works but remains around parity. No new Kingdon dependency is added. |
| flash-clifford | Original layout conversion, tuned launch, native AoS layout, forward and backward | Experimental `flash_aos`. Isolated GP is faster and satisfies its gate. Combined mean-loss runs also pass, but some composed unnormalized parameter adjoints exceed tolerance. |
| torch.compile | Linear, norm, whole feedforward, reduce-overhead mode | Default compilation and full-graph compilation with uncached einsum were tested. The correctly configured screen has combined ratios 0.961×, 0.923× and 0.958× at 8/16/32 MV channels, with no significant gain. CUDA graph mode encountered output-lifetime and repeated recording problems. |
| Explicit feedforward graphs | Captured forward and backward, owned outputs/gradients, bounded cache and differentiable fallback | Recommend `mlp_graph` with `views`. It removes launch and Python overhead across projections, geometric products and feedforward activations without replacing their arithmetic. |
| Graph setup memory | Reuse one capture stream per device | Removes redundant cuBLAS workspaces from creating a warmup stream per module. Resident memory is reported separately from transient peaks. |

Full-graph compilation uses the upstream requirement `enable_cached_einsum(False)`. A final uncached-einsum Inductor sweep passes the precision gate at all widths. Its validation/warmup takes approximately 38–40 seconds per width. At 16/64 and 32/128 its combined-training confidence intervals are below 1.0×; 8/32 is inconclusive. It is excluded from the recommended profile.

## Tests attached to each implemented direction

| Direction | Regression source | Additional integration gate |
| --- | --- | --- |
| Fused normalization | `tests/gatr/primitives/test_tolerant_kernels.py` | Normalized feedforward random-adjoint sweep and complete AB-GATr outputs/gradients at every width. |
| Capture-safe views and feedforward graphs | `tests/gatr/layers/test_tolerant_runtime.py` | Full forward/backward comparisons, held-out length, accumulation, equal-state AdamW and checkpointed LoRA. |
| Joint scalar projections, experimental | `tests/gatr/layers/test_tolerant_runtime.py` | Isolated large-adjoint checks pass after preserving weight GEMMs. Some composed cases fail, so this flag is excluded from the recommendation. |
| Native-layout flash-clifford, experimental | `tests/gatr/primitives/test_tolerant_kernels.py` | Isolated forward/backward and complete-model mean-loss checks pass. Some composed cases fail, so this flag is excluded from the recommendation. |
| Existing attention, dispatch and projection optimizations | Existing `test_*_runtime.py` modules | Complete suite rerun and same-process native/prior/AB-UPT comparisons. |

Every screened prototype also goes through the complete-model output/parameter-gradient gate at all three widths. Rejected prototypes and configuration failures remain in the tables. None are represented as accepted gains merely because an isolated operation was faster.

## Why the graph path helps

The remaining feedforward cost includes many small projections, basis expansion, scalar corrections, products, gating operations and gradient accumulations. A faster geometric product removes only a small part of that work. Graph replay captures the whole feedforward forward and backward, eliminating much of the repeated Python, dispatcher and launch overhead around those operations.

Captured outputs are cloned into owned storage. Backward gradients are packed and cloned once, so later replays cannot overwrite gradients still in use. Generation tracking restores forward intermediates when a module is called multiple times before backward. Capture uses fresh autograd parameter leaves sharing the original parameter storage. Optimizer writes remain visible without copying weights, and an existing eager tape does not impose an illegal legacy-stream dependency. Captured intermediates are owned independently of checkpoint hooks; the public autograd function still saves inputs under the caller's hooks.

Each module keeps at most two cache entries. Shapes, strides, dtype, device, gradient requirements, parameter storage, training state, activation functions, feature flags, stream and thread identify entries. Moving the module clears its cache. Serialization/deepcopy excludes it. `clear_cuda_graph_cache(model)` releases cached records when no live autograd context needs them.

## FLOPs and memory

Runtime reduction from graph replay is primarily a reduction in launch and host overhead. It does not remove the captured matrix multiplications or geometric products. Do not interpret the profiler's smaller dispatcher FLOP count during replay as an arithmetic saving. The report includes CUDA event counts and the eager profiles needed to interpret captured work.

Fused normalization performs the same logical normalization with fewer intermediate tensors and kernels. Joint scalar projections retain approximately the same matrix arithmetic; the original per-output weight adjoints are preserved. A sparse PGA geometric product has 192 nonzero multiplication terms and 176 additions per multivector, or 368 logical FLOPs; its backward evaluates two sparse adjoints. Those counts exclude indexing, finite checks and data movement. The dispatcher does not count custom Triton arithmetic. Its native GP counts and the sparse logical counts are labelled separately, rather than treated as equivalent measurements.

CUDA graphs retain input, output, intermediate and backward buffers. This increases persistent GPU memory even when transient peaks and autograd tapes shrink. Tables show transient peak, retained tape, resident allocation above the warmed fixture and process reserved memory separately. The reference and candidate share a process, so reference absolute memory also includes any graph pools already created. The transient-peak difference alone is not a total-memory saving.

## Regression and optimizer coverage

The suite covers all requested widths, strided and batched tensors, zeros, tiny values, normalization clipping boundaries, nonfinite values, dtype/CPU/empty fallbacks, first and second derivatives, absent gradients, repeated calls, microbatch accumulation, optimizer updates, nonreentrant checkpointing, prepared projections, cache bounds, hooks, dropout and serialization. The old exact-normalization test keeps its bitwise assertion, with its monkeypatch restricted to its original `norm` flag.

Additional composed-adjoint sweeps test normalized feedforwards with random unnormalized upstream gradients at three seeds per width. These pass for the recommended profile. The scalar/flash profiles' failing cases remain in [the raw adjoint probe](study/results/tolerance-adjoint-probe.json).

Full-model optimizer tests use three AdamW steps with two accumulated microbatches, both with ordinary training and checkpointed LoRA. [Equal-weight checks](study/results/tolerance-training-equal-state.json) evaluate the implementations at identical weights before each step. [Independent trajectories](study/results/tolerance-training.json) measure accumulated differences separately. Small near-zero gradient differences produce weight differences around 1e-4 under AdamW. The trajectories are not bitwise or elementwise identical, and some later gradient comparisons exceed tolerance after the weights diverge. These are not comparisons of the same function inputs. The report does not claim identical optimizer trajectories or establish dataset convergence.

## Enabling the recommended profile

Set this before importing the package or the local AB-GATr architecture:

```bash
export GATR_FUSED_CUDA=attention,routing,norm,norm_fused,views,mlp_graph
```

Restore full FP32 matmul precision after importing the application models, because some transitive imports change the global setting:

```python
import torch
torch.set_float32_matmul_precision("highest")
torch.backends.cuda.matmul.allow_tf32 = False
```

For the smaller-memory kernel-only option, omit `mlp_graph`. Graph replay falls back to ordinary autograd under deterministic-algorithm mode, autocast, compilation, functorch, active dropout, module hooks, unsupported devices/dtypes, prepared-projection contexts, and enclosing CUDA capture. Shape changes can trigger recapture and cold latency. The benchmark's capture/warmup cost is separate from steady-state runtime.

The experimental flags `flash_aos` and `scalar_joint` are available for further evaluation but are excluded from the recommended tolerance profile. No public call signature or checkpoint key changes are required.

## Reproducing the study

Set `VASCUL_AID_ROOT` to the external VASCUL-AID checkout when running these scripts from this fork. The study harness requires that checkout, its AB-GATr/AB-UPT model dependencies, and the validated CUDA environment. It uses synthetic inputs and does not load patient data. Main scripts are [tolerance_study.py](study/tolerance_study.py), [tolerance_micro.py](study/tolerance_micro.py), [tolerance_training.py](study/tolerance_training.py), [tolerance_upt.py](study/tolerance_upt.py), [tolerance_profile.py](study/tolerance_profile.py) and [tolerance_report.py](study/tolerance_report.py).

```bash
GATR_FUSED_CUDA=attention,routing,norm \
CUBLAS_WORKSPACE_CONFIG=:4096:8 \
python docs/gatr_runtime/study/tolerance_study.py \
  --checkout geometric-algebra-transformer \
  --baseline-variant native \
  --variants norm_release+views+graph_release \
  --repeats 31 \
  --out docs/gatr_runtime/study/results/tolerance-accepted-native.json

python docs/gatr_runtime/study/tolerance_report.py
```

The final tables include AB-UPT at its local 192-channel/three-head configuration and at matching stored feature dimensions. These architectures implement different functions. Their runtime ratios are reference comparisons, not numerical-equivalence claims. Optimized AB-GATr remains slower than AB-UPT on this workload.
