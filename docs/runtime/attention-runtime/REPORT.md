# GATr runtime optimization report

**The 3–4× FP32 training target at 5k was not reached.** Only tolerance-validated local runtime changes are enabled. Ampere additions are retained explicitly for later hardware validation.

Branch: `runtime-tolerant-optimisations`. All changes are confined to the GATr fork. Application and experiment files are excluded from the commit.

## Applied changes

- Compact geometric Q/K with the original softmax scale; matching-length native SDPA and capability-checked native fallback.

- Shared-head layout/packing and component selection that avoid repeated KV copies.

- Native FP32 attention forward with guarded three-product high/residual backward. Larger adjoints, poor softmax conditioning, unsupported calls and insufficient workspace retain native derivatives.

- Probability-word storage that avoids writing a duplicate FP32 probability matrix.

- Native GP/join forward with bounded sparse FP32 backward; higher-order derivatives and unsupported cases retain native behavior.

- Optional shared MLP graph pools, preserving interfaces and state-dict keys. Replay and sparse-backward gains are not multiplicative.

- Optional geometric-attention assembly compilation under the tested no-FMA/rounded-division/eager-kernel policy. Legacy rejected forward flags fall back natively.

## Final 5k training gains

| group | width | scalars | accepted | speedup | ci_low | ci_high | forward_speedup | backward_speedup | memory_saved_MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| compiled | 8 | 32 | True | 1.313 | 1.296 | 1.328 | 1.005 | 1.516 | -437.991 |
| compiled | 16 | 64 | True | 1.741 | 1.733 | 1.750 | 1.072 | 2.177 | -135.101 |
| compiled | 32 | 128 | True | 1.917 | 1.909 | 1.920 | 1.088 | 2.419 | 488.932 |
| model | 8 | 32 | True | 1.322 | 1.318 | 1.326 | 1.023 | 1.504 | -367.708 |
| model | 16 | 64 | True | 1.733 | 1.732 | 1.737 | 1.064 | 2.157 | 26.741 |
| model | 32 | 128 | True | 1.908 | 1.907 | 1.910 | 1.086 | 2.398 | 803.868 |
| pristine | 8 | 32 | True | 1.638 | 1.629 | 1.649 | 1.395 | 1.818 | -201.258 |
| pristine | 16 | 64 | True | 1.972 | 1.963 | 1.980 | 1.236 | 2.453 | 353.274 |
| pristine | 32 | 128 | True | 1.871 | 1.821 | 1.880 | 1.153 | 2.245 | 1439.602 |

Ratios use their own matching references. `model` uses the prior optimized application stack calling native attention; `pristine` uses unmodified Qualcomm commit `6afc26f26b8fcf51136ae8c1d264a36e14b6e497` in isolated processes. The latter performs ordinary parameter training without differentiating mesh inputs. `compiled` adds the validated assembly policy and was measured before removal of dead research code. Within-run intervals do not measure cross-device or training-epoch uncertainty.

![Training gains](training-speedup.png)

## Requested token/channel grid

| tokens | width | scalars | status | accepted | speedup | precision_passed | max_absolute_error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 500 | 8 | 32 | measured | True | 0.991 | True | 0.000 |
| 500 | 16 | 64 | measured | True | 0.991 | True | 0.000 |
| 500 | 32 | 128 | measured | True | 0.993 | True | 0.000 |
| 1000 | 8 | 32 | measured | True | 1.003 | True | 0.000 |
| 1000 | 16 | 64 | measured | True | 0.996 | True | 0.000 |
| 1000 | 32 | 128 | measured | True | 0.987 | True | 0.000 |
| 2000 | 8 | 32 | measured | True | 0.993 | True | 0.000 |
| 2000 | 16 | 64 | measured | True | 0.988 | True | 0.000 |
| 2000 | 32 | 128 | measured | True | 1.309 | True | 0.000 |
| 5000 | 8 | 32 | measured | True | 1.322 | True | 0.000 |
| 5000 | 16 | 64 | measured | True | 1.733 | True | 0.000 |
| 5000 | 32 | 128 | measured | True | 1.908 | True | 0.000 |
| 10000 | 8 | 32 | measured | True | 1.363 | True | 0.000 |
| 10000 | 16 | 64 | measured | True | 1.368 | True | 0.000 |
| 10000 | 32 | 128 | failed | False | — | False | — |

The noncheckpointed 10k/32 native reference exceeds this GPU’s memory; it has no valid speedup ratio. Checkpointed controls are a separate fixture. All widths use four heads and scalar width 4× MV width. Standard 2× QKV expansion gives packed head width 10w and compact Q/K width 8w.

## Direct per-step effects

| group | width | accepted | speedup | ci_low | ci_high | forward_speedup | backward_speedup | memory_saved_MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gp | 8 | True | 0.999 | 0.991 | 1.004 | 1.031 | 0.982 | 0.000 |
| gp | 16 | True | 1.090 | 1.087 | 1.093 | 1.000 | 1.138 | 2.358 |
| gp | 32 | True | 1.142 | 1.140 | 1.143 | 1.002 | 1.217 | -0.442 |
| join | 8 | True | 1.020 | 1.015 | 1.028 | 1.020 | 1.021 | 0.000 |
| join | 16 | True | 1.104 | 1.099 | 1.105 | 1.000 | 1.160 | 2.358 |
| join | 32 | True | 1.146 | 1.144 | 1.148 | 0.999 | 1.230 | -0.442 |
| word | 8 | True | 1.026 | 1.018 | 1.030 | 1.004 | 1.033 | 0.000 |
| word | 16 | True | 1.015 | 1.011 | 1.019 | 0.999 | 1.021 | 2.358 |
| word | 32 | True | 1.008 | 1.005 | 1.019 | 0.999 | 1.012 | -0.442 |

Each ablation directly compares the preceding stack with the added option. A confidence interval crossing one is a tie. Earlier GP/join ablations retain unchanged kernel arithmetic; the final full stack is rechecked after source cleanup. These ratios must not be multiplied to predict the final gain.

![Individual changes](incremental-speedup.png)

## FLOPs and memory

| Change | Algorithmic work | Memory implication |
| --- | --- | --- |
| Compact Q/K | 11.43% fewer logical attention matrix FLOPs | Fewer packed columns; original scale retained |
| Compensated backward | Three products per logical matrix product | Quadratic temporary workspace; more FLOPs, faster hardware |
| Probability words | Matrix FLOPs unchanged | Avoids 800,000,000 logical probability-write bytes per 5k/four-head/two-sequence call; global peak is measured separately |
| Shared KV views | Matrix FLOPs unchanged | Avoids copies and repeated packing |
| Guarded GP | 17,632 → 9,184 scalar operations per eligible product | 47.9% ideal training operation reduction; native forward |
| Guarded join | 17,632 → 9,952 scalar operations per eligible product | 43.6% ideal reduction, including implemented padded backward |

These are implementation subtotals before GEMM tile padding, not hardware counters. Softmax, guard moments, scaling, layout and reference multiplication are excluded. A 5k/width-32 attention call has a native matrix subtotal of 896 GFLOPs; compact Q/K reduces it to 793.6 GFLOPs. Fully active three-product backward raises physical product work to 1,920 GFLOPs. Fallbacks change actual work and are counted in the raw profiler output. Isolated GP/join scratch reductions do not necessarily reduce full-model peak allocation.

![Peak memory](peak-memory.png)

## AB-UPT reference

| group | width | scalars | accepted | ga_to_upt_ratio | ga_parameters | upt_parameters |
| --- | --- | --- | --- | --- | --- | --- |
| upt-config | 8 | 32 | True | 1.721 | 410480 | 6971144 |
| upt-config | 16 | 64 | True | 2.515 | 1619932 | 6971144 |
| upt-config | 32 | 128 | True | 4.422 | 6435764 | 6971144 |
| upt-features | 8 | 32 | True | 1.614 | 410480 | 4846728 |
| upt-features | 16 | 64 | True | 1.365 | 1619932 | 19319048 |
| upt-features | 32 | 128 | True | 1.218 | 6435764 | 77140488 |

Ratios above one mean AB-UPT trains faster. The existing 192-feature/3-head configuration and the comparator matching flattened feature width 20w are different capacities and functions, not matched-accuracy models.

## Numerical validation

`abs(candidate-reference) <= 1e-5 + 1.3e-6*abs(reference)` applies pointwise to outputs, required gradients, loaded/updated checkpoints and Adam states. TF32 is disabled and matmul precision is highest. External values and master states remain FP32; compensated backward internally uses normalized FP16 high/residual operands with FP32 accumulation. This is distinct from ordinary AMP and strict IEEE FP32 multiplication.

The attention guard checks per-row finite/range values, adjoint RMS² ≤1e-10, a coupled per-head Q/K dot bound ≤32, and complete probability-weighted logit standard deviation for every query/head/mask region. Inconclusive cases use native backward. These are empirical safeguards rather than a universal error certificate for arbitrary trajectories.

Regression and required final stress results:

| check | status | details |
| --- | --- | --- |
| Retained complete suite | passed | 2484 passed, 74 skipped in 171.00s (0:02:50) |
| long101 | passed | Outputs, gradients, parameters and Adam states; matched training ratio 1.901x |
| abgatr-probability-word-join-loss10 | passed | Outputs, gradients, parameters and Adam states; matched training ratio 1.911x |
| abgatr-probability-word-join-loss100 | passed | Outputs, gradients, parameters and Adam states; matched training ratio 1.903x |
| abgatr-probability-word-join-checkpoint10k | passed | Outputs, gradients, parameters and Adam states; matched training ratio 1.279x |
| abgatr-probability-compile-loss100 | passed | Outputs, gradients, parameters and Adam states; matched training ratio 1.916x |
| Final pristine tensor finiteness | passed | 6 archives / 31842 tensors |

The tests cover ragged/rectangular masks, shared heads, strides, aliases, partial gradients, higher derivatives, nonfinite propagation, gradient accumulation, checkpoint loading, Adam updates and late-allocation fallback. Initial/final retained pristine tensors were explicitly audited for finiteness. Mathematical equivariance rounding is distinguished from candidate-versus-native error; the stock cross-attention shape test uses a reproducible transform seed with unchanged assertions/tolerances.

## Excluded and retained experimental work

Approximate forward, unrestricted Flash-Clifford forward, Kingdon, reduced-product attention, direct MMA accumulation and fused assembly were excluded because required numerical or derivative checks failed. Sparse projection variants regressed runtime. Superseded range-only attention guards failed adversarial Adam trajectories. Their implementations and bulk dumps are omitted from this bundle.

Ampere SM80/SM86 IEEE/tf32x3 streaming kernels and compile/profiling support are retained at the user’s request. They have **compile-only validation** here; no Ampere tolerance or speed claim is accepted. The local environment has no `torch.nn.attention.varlen`; native varlen fallback remains available where supported. BF16 deep-training stability is unvalidated.

## Remaining limit

Native forward attention, attention backward and the remaining projection/MLP work still dominate at 5k. The guarded fast-path fraction also depends on model values: in the earlier 5k/32 paired fixture it was 14/15 calls, versus 10/15 for the pristine comparison’s different weight seed. Faster isolated products therefore do not imply proportional end-to-end gains. A validated faster forward or a fused tiled backward with less quadratic traffic is needed for the remaining target.

[Profiling and reproduction](../../../benchmarks/README.md) · [All compact measurements](timings.csv) · [Machine-readable evidence](results.json)
