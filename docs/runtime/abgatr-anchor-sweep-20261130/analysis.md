# AB-GATr anchor/channel sweep and portability diagnosis

The full local sweep passed all **64,620 pointwise tensor comparisons** (5,385 per cell). The numerical code measured is optimized commit `95469223518d1b8dce846679d0fa1991bfc53dbe`, against Native `6afc26f26b8fcf51136ae8c1d264a36e14b6e497`. The subsequent report commit adds plotting/dispatch reporting and a separate experimental SM90 entry point; none of these reported measurements use that new entry point. SM75 default arithmetic is unchanged. No application or experiment source was changed.

![Local median speedup](median-speedup.svg)

| Anchors/pool | RTX 8/32 | H100 8/32 | RTX 16/64 | H100 16/64 | RTX 32/128 | H100 32/128 |
|---|---|---|---|---|---|---|
| 1k | 1.77× | 1.04× | 1.77× | 1.05× | 1.78× | 1.05× |
| 5k | 2.11× | 1.07× | 3.55× | 1.15× | 2.52× | 1.13× |
| 10k | 2.41× | 1.19× | 3.81× | 1.20× | 2.05× ★ | 1.14× |
| 15k | 1.89× | 1.21× | 2.66× | 1.23× | 1.86× ★ | 1.15× |

★ Both Native and optimized arms checkpointed; all other local cells and all H100 cells are uncheckpointed. These are **regular ABGATr**, with application runtime optimizations and application CUDA graphs enabled on both sides, FP32/TF32 off, cache requested on. Three warmups, 15 measured Adam steps, one input variant and one process pair per configuration. Timings include zero_grad, forward, loss, backward and Adam; preparation/capture/compilation are excluded. Synthetic prepared inputs use no extra queries and four heads. See [protocol and commands](../../../benchmarks/ABGATR_REPRODUCIBILITY.md), [CSV](summary.csv), [precision summary](precision-summary.json) and [dispatch evidence](dispatch-evidence.json).

Pointwise PyTorch FP32 tolerance is atol=1e-5, rtol=1.3e-6. Initial/final outputs and gradients, final parameters and Adam state are compared; this sweep does **not** check every intermediate optimizer update. The H100 precision flags are those reported by the user's controller; its per-tensor archives were not supplied. No BF16 performance or stability result is inferred.

## The H100 result is a native-fallback result

The supplied H100 `experiment.json` and `results.json` identify SM90, Torch 2.5.1+cu124, Triton 3.1.0, xFormers 0.0.29.post1 and cuBLAS 12.4.5.8. All twelve rows have `optimized_stack_supported=false` and `optimized_probability_cache_active=false`, with `experimental_ampere=false`. Optimized and Native GATr source fingerprints match the local run exactly. Application model files also match; two unrelated utility files differ in the broader application manifest.

The [compensated attention gate](../../../gatr/primitives/_compensated_attention.py) in the measured revision accepts validated SM75, or explicitly enabled SM80/86. It **excludes SM90 even with `--experimental-ampere`**. The [fused/MLP gate](../../../gatr/utils/fused_cuda.py) accepts SM75 only. Consequently the 1.04–1.23× H100 curve does not measure the custom Tensor Core attention, fused primitives or library MLP graphs. All-precision-pass fallback results are valid for the fallback, not evidence validating inactive kernels. The earlier suggestion to use the Ampere flag on H100 was insufficient; the benchmark now prints this explicitly.

The second [H100 run with the Ampere flag on](h100-ampere-summary.csv) also has `optimized_stack_supported=false` in all twelve cells. At 5k/16 its gain is 1.158×, versus 1.152× with the flag off; at 10k/16 it is 1.203×, versus 1.202×. Both runs exercise the same hardware fallback. The second run therefore does not validate the Ampere kernels on H100.

![Dispatch comparison](gpu-dispatch-comparison.svg)

For 16/64, H100 Native/optimized median times are 583.17/506.30 ms at 5k and 1268.20/1054.84 ms at 10k; local times are 2058.95/580.15 ms and 6516.76/1711.52 ms respectively. The faster H100 fallback still runs different algorithms from the local custom path. At 1k all widths take about 0.49 s on H100 despite different matrix sizes, consistent with a launch/host overhead floor; a GPU/CPU trace is needed to assign its cost. No H100 trace or worker counters were supplied, so no per-operator H100 bottleneck attribution is claimed.

## Why the local gains favor 16/64 and are not monotonic

There are deliberate numerical specializations and discrete resource thresholds, rather than one generic fast kernel covering every cell. With four heads, 8/32, 16/64 and 32/128 map to compact QK feature widths 64, 128 and 256, and value widths 80, 160 and 320.

1. **Attention below 4,096 tokens remains native.** `_MIN_TOKENS` in the compensated dispatcher rejects all 1k cells. Their ~1.77× gain comes from other library primitives and graph replay. Increasing token count switches algorithms rather than simply scaling the same path.
2. **Reduced-product backward is restricted to 16/64.** `_reduced_vjp()` requires QK width 128. Width 8 failed earlier full-network Adam drift checks; it and width 32 retain three high/low products. Centered 16/64 adjoints can use one or two products under stronger guards. This changes the amount of work as well as kernel utilization; it cannot be extended to other widths merely by changing a tuning constant.
3. **Custom attention forward excludes 32/128.** Both [guarded forward](../../../gatr/primitives/_guarded_attention_forward.py) and [centered preparation](../../../gatr/primitives/_centered_attention_forward.py) accept QK widths 64/128, not 256. The 32/128 cells use Native forward, so backward acceleration faces an unaccelerated forward fraction. The [large-token fused streaming adjoint](../../../gatr/primitives/_streaming_attention_adjoint.py) additionally requires SM75, four heads, 128/160 dimensions and 8,192–16,384 tokens. It executed for 10k/16 and 15k/16, not the other widths.
4. **Quadratic scratch and caching reach hard boundaries.** One four-head FP32 square attention matrix costs 381 MiB at 5k, 1,526 MiB at 10k and 3,433 MiB at 15k. On the local ~24 GB device the per-call cache cap with library graphs is 1,500 MiB, plus a reserve and a separate backward score workspace. A single 10k region already exceeds that cap; multiple regions cost more. The global 4,096 MiB workspace limit and 75% current-headroom check produce `native_workspace` fallbacks at 15k. The 15k/16 worker also recorded six handled native-OOM fallbacks. Raising caps blindly would exchange fallbacks for OOM, not establish a speedup.
5. **MLP graph coverage shrinks with tokens × channels.** [Graph algebra](../../../gatr/utils/_graph_algebra.py) limits one record's dense PGA temporary to 1/64 of device capacity. Required bytes are `positions × projected_channels × 16 × 16 × 4`. Over-budget calls use ordinary autograd. Captured record counts fall from 15 to 9 at 10k/32, to 5 at 15k/16 and to zero at 15k/32. This also helps explain why memory can drop when a fast path stops being captured. Application projection graphs are separate and remain requested on both arms.
6. **Native-order sparse PGA forward uses a row whitelist.** [Its gate](../../../gatr/primitives/_native_pga_forward.py) admits 40k/80k/160k rows on the pinned SM75/cuBLAS stack. Many 15k-token projections have other row counts; no 15k cell recorded this forward specialization. The whitelist preserves the tested reduction order and cannot be widened without rerunning all tolerance/optimizer checks.
7. **The matrix tuning table stops at 10k.** [The table](../../../gatr/primitives/_compensated_attention_tuning.py) covers all three channel widths, so it was not exclusively tuned for 16/64. However, 15k uses generic launch heuristics, and the later largest algorithmic savings are width-16-only. The current table is Turing-derived, not an architecture-aware autotuner. No controlled ablation here quantifies the standalone penalty from missing 15k entries.
8. **Input-dependent guards and fixture distribution also change.** The deterministic fixture extends its spatial extent as token count grows; this is not sequence-length scaling at a fixed spatial distribution. Conditioning/range/gradient guards depend on weights, inputs, loss and training state. Different widths also have different parameter dimensions and initialization seeds. Each Native/candidate cell is matched, but accepted-forward call coverage varies between cells.

| Anchors | MV/scalar | Custom forward calls | Custom backward calls | MLP graph records | Sparse PGA forward graph records | MLP workspace rejections |
|---|---|---|---|---|---|---|
| 1000 | 8/32 | 0 | 0 | 15 | 0 | 0 |
| 1000 | 16/64 | 0 | 0 | 15 | 0 | 0 |
| 1000 | 32/128 | 0 | 0 | 15 | 0 | 0 |
| 5000 | 8/32 | 112 | 300 | 15 | 15 | 0 |
| 5000 | 16/64 | 298 | 300 | 15 | 15 | 0 |
| 5000 | 32/128 | 0 | 300 | 15 | 5 | 0 |
| 10000 | 8/32 | 69 | 300 | 15 | 15 | 0 |
| 10000 | 16/64 | 294 | 300 | 15 | 5 | 0 |
| 10000 | 32/128 | 0 | 300 | 9 | 0 | 400 |
| 15000 | 8/32 | 46 | 280 | 15 | 0 | 0 |
| 15000 | 16/64 | 107 | 274 | 5 | 0 | 200 |
| 15000 | 32/128 | 0 | 280 | 0 | 0 | 580 |

These counters cover the complete worker lifetime, including warmup, initial/final validation and checkpoint recomputation. They are coverage evidence, **not** fractions of measured time, FLOPs or per-optimization causal gains. `centered_forward` is an umbrella counter and is deliberately not added to the cached/streaming counts. Earlier ablations remain in the [final FP32 report](../final-abgatr-fp32/report.html).

| Anchors | MV/scalar | Forward gain | Backward gain |
|---|---|---|---|
| 1000 | 8/32 | 1.62× | 1.95× |
| 1000 | 16/64 | 1.60× | 1.95× |
| 1000 | 32/128 | 1.64× | 1.96× |
| 5000 | 8/32 | 1.36× | 2.79× |
| 5000 | 16/64 | 1.72× | 5.42× |
| 5000 | 32/128 | 1.19× | 3.50× |
| 10000 | 8/32 | 1.32× | 3.02× |
| 10000 | 16/64 | 1.99× | 5.13× |
| 10000 | 32/128 | 1.15× | 2.44× |
| 15000 | 8/32 | 1.20× | 2.17× |
| 15000 | 16/64 | 1.35× | 3.55× |
| 15000 | 32/128 | 1.14× | 2.16× |

These are ratios of phase medians, which do not sum to the whole-step median. The modest width-32 forward gains (about 1.14–1.19× at 5k+) limit the whole-step benefit even when its backward improves. Matched checkpointing at 10k/32 and 15k/32 adds recomputation to both arms and changes the workload compared with direct cells.

## Memory and reproducibility limits

![Peak VRAM](peak-vram.svg)

The optimized paths are a time/memory tradeoff. For 5k/16, peak allocated/reserved memory is 15.41/17.29 GiB versus Native 6.54/7.41 GiB. For 10k/16 it is 14.52/21.34 GiB versus 12.79/14.53 GiB. The 15k/16 optimized reserved peak reaches 22.93 GiB. At 15k/32, matched checkpointing and disabled library MLP graphs give 9.59 GiB optimized allocated versus 8.52 GiB Native; this is not a newly discovered low-memory fast kernel.

Peaks are PyTorch allocated/reserved maxima during timed steps after warmup; persistent graph/cache allocations are included, CUDA context/external allocations are not. Cache defaults on but bounded admission can disable it. `--no-cache-probabilities` retains the lower-memory control. One process pair and 15 updates establish this measured grid, not universal cross-machine confidence; longer multi-trial runs are supported by the script.

## Portability work indicated by the evidence

A separate **experimental, off-by-default `--experimental-hopper`** entry point has now been added for SM90 on Torch 2.5.1/Triton 3.1.0. It enables only compensated attention and keeps the SM75 fused/MLP/PGA gates intact. All 52 representative SM90 configurations [cross-compiled](hopper-codegen.json) and fit the [documented shared-memory limit](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html); none executed on H100 locally. This is code-generation evidence, not output/VJP/Adam acceptance or a speed claim. The existing Turing-derived tile table is retained as an initial experimental configuration, not presented as H100 tuning. The [ready-to-run H100 command](../../../benchmarks/ABGATR_REPRODUCIBILITY.md) enables actual dispatch, mandatory tolerance comparisons and post-timing CPU/CUDA traces.

The first remaining priority is actual-H100 output/VJP/Adam and full-network validation, followed by profiling. The existing SM75 gates must not simply be removed: several sparse/accumulator paths rely on reduction-order evidence specific to that stack. A version/capability check is necessary but is not a numerical certificate.

Next, calibrate per-device/per-shape kernel choices with Native included as a candidate, rejecting every choice that fails the dtype tolerance. Cache a choice using GPU architecture, software versions, dtype, full Q/K/V shapes/strides, training mode and precision settings. Timing calibration must not silently alter model weights or optimizer/RNG state. Establish measured crossover points instead of reusing the global 4k threshold and Turing tiles everywhere.

Then replace quadratic score/probability workspaces with streaming/tiled adjoints across all widths, and use an explicit total graph/cache/scratch budget derived from current headroom and the user cap. Model-wide graph admission should account for all retained records, not merely one record's fraction. Extend sparse PGA and reduced-product variants only after their specific pointwise gradient and optimizer checks pass. Profile H100 CPU launch gaps and per-module forward/backward CUDA time before choosing further fusions.

Finally, qualify the full 1k/5k/10k/15k × 8/32,16/64,32/128 matrix on each target architecture in FP32 and BF16, with checkpoint/cache policy reported. Report absolute step times as well as ratios: H100's Native baseline is already much faster. Similar gains are a target to test; this sweep does not establish a portable 3–4× result.

## Validation of the reporting and SM90 entry point

The local follow-up passed 43 orchestration/platform tests and 185 SM75 attention tests. A fresh 5k/16 regular AB-GATr run passed 5,385 tensor comparisons and verified that diagnostic trace collection preserves both application and library graph replay. Its three timed steps are a smoke check, not a replacement for the full 15-step sweep above. [Qualification evidence](qualification.json) records the scopes. H100 has cross-compilation evidence only; runtime precision, training stability and speed are pending hardware execution.
