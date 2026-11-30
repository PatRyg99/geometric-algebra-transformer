# Identical-buffer capture reuse

This change reuses an existing module CUDA capture when a buffer version changes but its object, pointer, metadata and exact bytes still match the captured clone. It checks bytes only on a cache miss. Normal training cache hits add no GPU synchronization. Signed zero, changed values, layouts, shapes and replacement objects invalidate normally. Live parameter aliases and native autograd version checks remain intact. No public call signatures or checkpoint keys change.

This is a capture lifecycle and allocator stability improvement. The benchmark restores a checkpoint after warmup, previously producing another capture for identical rotary buffers. Avoiding that duplication reduces capture work and peak reserved VRAM. It does **not** remove steady-state model FLOPs. Training without such a reload already captured once; do not interpret these numbers as a new arithmetic kernel speedup. Capture time itself was not separately timed.

Both Native and optimized use regular ABGATr with application runtime optimizations and CUDA graphs on, zero extra queries, synthetic prepared inputs, FP32 highest precision and TF32 off. Timings include forward, loss, backward and Adam, excluding input preparation, capture/JIT and mask audits. There are 3 warmups and 15 measured updates. Matched per-update seeds change between updates; full RNG states are compared. Native is Qualcomm 6afc26f. FP32 uses atol=1e-5, rtol=1.3e-6. Dropout is 0.0 or 0.1 as shown. These are isolated one-trial points, not proof of the complete shape/device goal. Local Native measurements reuse pinned matching archives; remote Native/prior/new controls ran sequentially in the same GPU allocation. Confidence intervals are within-run unpaired bootstrap intervals, not repeated-machine uncertainty.

| GPU | MV/scalar | Dropout | Native ms | Prior ms | New ms | Native/new | Prior/new | Peak reserved GiB prior → new | Peak allocated GiB prior → new | Captures prior → new |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX 6000 | 16/64 | 0.1 | 1997.50 | 763.33 | 746.16 | 2.677× | 1.023× | 9.23 → 8.25 | 6.64 → 7.00 | 30 → 15 |
| RTX 6000 | 32/128 | 0.1 | 3897.30 | 1626.33 | 1628.38 | 2.393× | 0.999× | 15.70 → 15.36 | 13.02 → 13.01 | 27 → 13 |
| H100 | 16/64 | 0.0 | 586.52 | 276.21 | 275.87 | 2.126× | 1.001× | 18.25 → 17.65 | 15.69 → 15.69 | 30 → 15 |
| H100 | 16/64 | 0.1 | 588.91 | 272.66 | 270.48 | 2.177× | 1.008× | 18.64 → 17.94 | 16.47 → 16.45 | 30 → 15 |
| H100 | 32/128 | 0.1 | 855.03 | 466.42 | 467.14 | 1.830× | 0.998× | 15.61 → 14.57 | 13.09 → 13.11 | 30 → 15 |
| L40S | 16/64 | 0.0 | 642.14 | 421.86 | 416.98 | 1.540× | 1.012× | 18.21 → 17.45 | 14.96 → 15.68 | 30 → 15 |
| L40S | 16/64 | 0.1 | 629.73 | 407.67 | 398.40 | 1.581× | 1.023× | 17.97 → 17.70 | 15.73 → 16.46 | 30 → 15 |
| L40S | 32/128 | 0.1 | 1114.76 | 669.45 | 664.36 | 1.678× | 1.008× | 16.65 → 14.90 | 13.04 → 13.03 | 30 → 15 |

![Training and reserved memory comparison](comparison.svg)

All 16 optimized model arms (8 new, 8 prior controls) passed all 5,387 initial/final output, parameter-gradient, weight, Adam-state and RNG comparisons: 86,192 comparisons total. The new targeted suite passed 21 cases locally, on H100 and on L40S, including 20 seeded Adam updates with a mid-training reload at both dropout rates, actual dropout masks, RNG states, changed-buffer invalidation and higher/partial/old-tape behavior. Local existing replay/attention/mask regression checks also passed. The H100/L40S source freeze is SHA256 e927a43aeafbe78a7a179feb7a38e239db7091dc95e19dbba3b65fb8196accf8; local macro freeze 758e8e2dd388d7c47188c4381140a9f0dffb9e76e60bdaf65b34843b1b70b044 predates additional tests, with the same production patch. Source manifests are in the raw measurements. Final formatting changes are whitespace only.

Training throughput is broadly unchanged. Peak reserved VRAM fell in every measured case, but peak allocated memory increased by about 0.73 GiB in L40S 16-channel cases and about 0.35 GiB locally at 16 channels; allocator reservation and live tensor storage are different metrics. Shared-pool capture layout can affect both, so neither is a guaranteed upper bound for other shapes. No A40/L40, 1k/10k/15k or BF16 validation is newly claimed for this lifecycle patch. Previous qualified arithmetic/dispatch gates remain unchanged.

HPC cost: H100 job29906043 completed289seconds (0.08028 GPUh); L40S job865706 completed433seconds (0.12028 GPUh). No further hardware allocation was spent on this patch. Raw results, commands, samples and source hashes are in measurements.json; summary.csv is machine readable.

Other local proposals were excluded: a sparse equivariant projection with exact native weight-gradient reduction passed43 tests but was slower in a CUDA-graph microbenchmark at all three widths (native/candidate 0.415,0.615,0.869×). Its eager launch-overhead improvement does not justify replacing the graph path. A frozen FX attention-preparation compiler passed298 replay/safety cases and a full 5k16/dropout0.1 model comparison, but did not show a material end-to-end gain. These proposals are not enabled.
