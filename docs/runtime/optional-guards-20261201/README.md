# Optional early guard publication

`replay_modules(..., early_guards=True)` lets the host queue later CUDA work once numerical guards have completed. A CUDA kernel publishes the decision with a system-release store into mapped pinned host memory. Outputs and gradient consumers remain ordered after the full CUDA graph. The library checks host architecture, the actual CUDA mapping and capture guard signatures; it uses synchronized reads for unsupported mappings, separate PGA guard graphs, changed signatures and timeouts. First-use JSON logs show the selected path and reason. GPU model names do not select this strategy.

The option defaults **False**. Default replay uses the original built-in flag lists and synchronized reads, without allocating early-publication workspaces. This is deliberately opt-in while broader portability and run-to-run effects remain under investigation. Interfaces and checkpoint keys are preserved.

These are **regular ABGATr full training-step** measurements, not isolated GATr attention timings or ABGATrOptimized. Both sides enable the application's runtime optimizations and CUDA graphs; optimized arms also use library block replay. Zero extra queries, synthetic prepared inputs, FP32 highest precision, TF32 off, 4 scalar channels per MV channel, 3 warmups and 15 measured Adam updates. Timing includes zero-grad, forward, loss, backward and Adam; it excludes preparation, JIT/capture, serialization and mask audits. Native is Qualcomm `6afc26f`. FP32 uses atol=1e-5, rtol=1.3e-6. Seeds match per phase/update and change across updates; CUDA/CPU RNG states are compared. BF16 is not newly qualified by this change.

| GPU | MV/scalar | Dropout | Native ms | Prior f03-path ms | Default ms | Opt-in ms | Native/opt-in | Default/opt-in | Opt-in allocated/reserved GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX 6000 | 16/64 | 0.1 | 1997.50 | 746.16 | 755.83 | 738.95 | 2.703× | 1.023× | 7.00/7.89 |
| RTX 6000 | 32/128 | 0.1 | 3897.30 | 1628.38 | 1654.20 | 1593.19 | 2.446× | 1.038× | 13.06/14.91 |
| H100 | 16/64 | 0.0 | 580.44 | 276.55 | 276.05 | 249.78 | 2.324× | 1.105× | 15.69/17.66 |
| H100 | 16/64 | 0.1 | 591.53 | 273.05 | 272.49 | 248.77 | 2.378× | 1.095× | 16.46/17.95 |
| H100 | 32/128 | 0.1 | 854.65 | 466.30 | 466.47 | 426.71 | 2.003× | 1.093× | 13.11/14.57 |
| L40S | 16/64 | 0.0 | 693.36 | 411.24 | 411.14 | 366.54 | 1.892× | 1.122× | 15.68/17.45 |
| L40S | 16/64 | 0.1 | 706.91 | 383.02 | 345.68 | 358.48 | 1.972× | 0.964× | 16.46/17.70 |
| L40S | 32/128 | 0.1 | 1095.21 | 661.49 | 661.44 | 634.21 | 1.727× | 1.043× | 13.03/14.90 |

![Training step, incremental gain, phases and VRAM](comparison.svg)

Local Native values reuse exact matching archives, with sequential isolated candidate processes. The RTX rows use a fixed 8 GiB reserve (`--no-adaptive-cache-reserve --cache-reserve-mb 8192`). Remote rows use the existing adaptive reserve: at least 8 GiB, increased to about 14.5 GiB at 32/128 from the Native peak. Add the fixed-reserve flags to the example below to reproduce the RTX settings; identical reserve policy matters for capture admission. Remote Native/default/opt-in/prior controls are fresh within the same GPU allocation. Single-cell confidence intervals in summary.csv use an unpaired within-run bootstrap; they do not represent between-machine variability. All raw samples and content-addressed source identities are in measurements.json. The final source freeze is 75a340d36b915d3acc315022e8222ef5be2bbf2230c576519d84a1fdb48891b2. The local macro freeze predates only added tests, with identical production code.

The final implementation passed 124 unique local unit/regression cases across the recorded suites, including real dropout masks, RNG states, gradients, weights and Adam after 20 seeded updates at dropout 0.0/0.1; unsafe guards; repeated/partial/higher derivatives; buffer reloads; stream/pool ownership; and benchmark argument forwarding. Final H100 and L40S targeted results are included. Every measured final arm in the table passed all 5,387 initial/final output, gradient, weight, Adam and RNG comparisons. A default-enabled prototype of the same publication algorithm also passed 101 updates with three input variants: 450,460 per-update and 5,411 initial/final comparisons. That archival run is validation-only and contributes no timing claim.

The largest absolute floating-point difference in the measured opt-in arms ranges from 2.38e-6 to 5.91e-6 across cells. Every tensor passed its pointwise dtype-specific tolerance; integer and RNG comparisons remain exact. Per-cell maxima are in summary.csv.

FLOPs: this scheduling change removes no nominal model matrix multiplications. It adds Boolean aggregation and a small integer publication kernel, then overlaps host scheduling with post-guard CUDA work. Allocation layout can also affect admission of existing replay paths: local 32-channel opt-in/default records and memory fallbacks differ, so that point is not a pure guard-latency measurement. Peak allocated and peak reserved memory are separate metrics and are both recorded.

Portability remains incomplete. The final L40S dropout 0.1 16/64 opt-in case is about 3.7% slower than the default in this allocation (358.48 ms versus 345.68 ms), despite improving over the separate prior-version control. Its backward phase medians are nearly identical (179.89 versus 180.20 ms), while the optimizer phase is 17.67 versus 6.73 ms. These CUDA-event intervals include host scheduling gaps, so they do not prove that optimizer GPU kernels became slower. This is another reason to keep the option off by default. Earlier L40S prototype results included a dropout 0.0 on 363.91 ms/prior 343.77 ms regression. A balanced same-source on/off repeat with 3 trials per dropout subsequently improved in all 6 pairs (12.5–14.2%). Those repeats used a Native archive from a prior allocation, so their absolute Native speedups are not treated as fresh baselines. The earlier fast prior control is preserved rather than discarded; its discrepancy is unresolved. Before/after telemetry was collected outside the timed GPU phase and does not establish a clock or power cause. This evidence supports exposing an option, not promising a universal default improvement. A40/L40 and the full 1k/5k/10k/15k grid still need final-version qualification; the consistent 2–3× goal remains open.

Reproduce the opt-in case from this checkout:

```bash
CUDA_VISIBLE_DEVICES=0 python benchmarks/benchmark_abgatr_reproducibility.py \
  --native-root /path/to/pristine-gatr --application-root /path/to/VASCUL-AID \
  --out /path/to/results --tokens 5000 --widths 16 32 --dropout 0.1 \
  --checkpoint never --library-block-graphs --stochastic-block-graphs \
  --active-grade-dropout --experimental-portable --early-guards
```

HPC cost for final qualification and the combined kernel probe: H100 job 29908276 completed 420 seconds (0.11667 GPU hours); L40S job 865908 completed 565 seconds (0.15694 GPU hours). Earlier balanced repeats cost 431 seconds; the failed repeat launcher cost 54 seconds and contributes no timing claim. The H100 and L40S pure-kernel probes evaluated 48 and 96 resource-safe alternatives respectively, all bitwise equal to the current kernels. Some individual GEMMs improved by 3–17%, but these tiles are not installed; full-model validation is still required. Raw probe data accompanies this report.

Omit `--early-guards` for the default control. Probability caching stays configurable with its existing on/off flag and defaults on. The script prints GPU type and records peak allocated/reserved VRAM, forward/backward/Adam timings, precision and first-use dispatch logs. Experiments and application model source were not edited.

The earlier default-enabled prototype also passed the local 1k-anchor grid at all three channel widths and both dropout rates (2.31–4.89× total speedup), plus 5k dropout 0.0 at 16/64 and 32/128 (2.77× and 2.55×). Those results, settings and source hashes are in `prototype-local-grid.json`; they are not additional hardware qualification of the final optional default.
