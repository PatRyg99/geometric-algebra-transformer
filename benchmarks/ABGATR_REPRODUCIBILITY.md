# AB-GATr median-speedup and VRAM sweep

Run this from the environment that already runs your VASCUL-AID AB-GATr.
The optimized and pristine libraries are imported in separate child processes;
an editable installation is not required to select either implementation.

```bash
git clone https://github.com/PatRyg99/geometric-algebra-transformer.git gatr-optimized
git -C gatr-optimized checkout runtime-tolerant-optimisations
git clone https://github.com/Qualcomm-AI-research/geometric-algebra-transformer.git gatr-native
git -C gatr-native checkout 6afc26f26b8fcf51136ae8c1d264a36e14b6e497

CUDA_VISIBLE_DEVICES=0 python gatr-optimized/benchmarks/benchmark_abgatr_reproducibility.py \
  --native-root "$PWD/gatr-native" \
  --application-root /path/to/VASCUL-AID \
  --out "$PWD/abgatr-results"
```

The first output line identifies the GPU, compute capability, memory capacity,
PyTorch and CUDA versions. `experiment.json` also records the driver, cuDNN,
Triton, xFormers and cuBLAS versions, CPU affinity, settings and source hashes.
Keep the same application revision and environment when reproducing a result.
The original local optimized stack is PyTorch 2.5.1+cu124 / Triton 3.1.0 /
cuBLAS 12.4.5.8 on SM75. Version/hardware-gated kernels select fallbacks on
other stacks; inspect `optimized_stack_supported` and the worker `result.json`.
For the existing experimental SM80/86 attention path, add `--experimental-ampere`;
the numerical checks still have to pass. BF16 can be tested with
`--dtype bfloat16` on supported hardware.

Defaults are FP32; 1k, 5k, 10k and 15k anchors **per geometry/domain pool**;
8/32, 16/64 and 32/128 MV/scalar channels; three warmups and 15 measured steps.
The regular `ABGATr` implementation has runtime optimizations and CUDA graphs
enabled on both sides. There are zero extra queries, dropout is zero, four
attention heads, blocks `scscscscs`, two boundary/domain blocks and one output
vector/scalar per pool. Inputs use the deterministic prepared synthetic fixture.
The loss is the sum of surface/domain squared means. Measured time includes
`zero_grad`, forward, loss, backward and Adam; it excludes data loading, anchor
selection, radius-graph construction and warmup/compilation/capture.

Only cases passing PyTorch dtype-specific pointwise output, parameter-gradient,
final checkpoint and Adam-state checks are plotted. The sweep checks initial
and final states, rather than comparing every optimizer update. FP32 uses
`atol=1e-5, rtol=1.3e-6`; BF16 tensors use PyTorch's BF16 defaults while FP32
master parameters/gradients/optimizer tensors retain FP32 defaults.

The default `--checkpoint auto` retries **both** implementations with attention
and MLP checkpointing if either runs out of memory. The unmatched attempt is
discarded. Stars identify checkpointed cases. Cases that still cannot fit are
recorded as OOM and left as plot gaps, never estimated. Use `--checkpoint always`
for a uniform checkpointing policy across the whole grid, or `never` to disable
the retry. The script exits nonzero if any requested case fails or cannot fit;
it still saves the completed results and plots.

Outputs:

- `median-speedup.png` / `.svg`: native median step time / optimized median step time.
- `peak-vram.png` / `.svg`: native/optimized peak allocated and reserved PyTorch VRAM.
- `summary.csv`, `results.json`, `report.html`: timing, precision status, checkpointing,
  memory and both median and mean gains. The JSON includes within-run bootstrap
  intervals, which do not measure cross-machine uncertainty.
- `cells/`: exact worker commands, logs, full samples, source snapshots and precision results.
- `checkpoints/`, `validation-arrays/`: identical initial weights and validation evidence.

VRAM peaks use `torch.cuda.max_memory_allocated` and `max_memory_reserved` over
the timed steps after warmup; live graph/cache allocations remain included.
CUDA context and allocations outside PyTorch are excluded, so these are not
identical to the process total reported by `nvidia-smi`. Caching is requested by
default, subject to bounded memory admission. Use `--no-cache-probabilities` for
recomputation; `--memory-budget-gb 40` or `48` sets the cache planning budget.

Useful variations:

```bash
# Three independent process pairs per configuration, longer changing-input runs.
CUDA_VISIBLE_DEVICES=0 python gatr-optimized/benchmarks/benchmark_abgatr_reproducibility.py \
  --native-root "$PWD/gatr-native" --application-root /path/to/VASCUL-AID \
  --out "$PWD/abgatr-long" --trials 3 --repeats 98 --data-variants 3

# Lower-memory cache-off comparison; keep a separate output directory.
CUDA_VISIBLE_DEVICES=0 python gatr-optimized/benchmarks/benchmark_abgatr_reproducibility.py \
  --native-root "$PWD/gatr-native" --application-root /path/to/VASCUL-AID \
  --out "$PWD/abgatr-cache-off" --no-cache-probabilities

# Resume with the identical command/settings plus --resume, or replot without a GPU.
python gatr-optimized/benchmarks/benchmark_abgatr_reproducibility.py \
  --out "$PWD/abgatr-results" --plot-only
```

Use `--cpu-cores 0,1` only if those CPUs are available on your machine. All workers
use one PyTorch/BLAS/OpenMP thread and execute serially; avoid competing GPU jobs.
No application or experiment files are modified.
