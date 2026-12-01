#!/usr/bin/env python3
"""Compare unmodified Qualcomm GATr with this checkout in isolated processes.

The native root must be a separately extracted, unmodified library checkout.
Each process records its actual import path and uses identical checkpoint/data.
Training time includes zero_grad, loss, backward and Adam; validation compares
outputs, input/parameter gradients and post-training parameters/Adam state.
Timings are independent process groups, not alternating paired kernel samples.
"""
import argparse
import csv
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tokens", nargs="+", type=int, default=[500, 1000, 2000, 5000, 10000])
    p.add_argument("--widths", nargs="+", type=int, default=[8, 16, 32])
    p.add_argument("--backends", nargs="+", default=["compensated_backward"])
    p.add_argument("--features", default="attention,routing,norm,norm_fused,views,mlp_graph")
    p.add_argument("--layers", type=int, default=13)
    p.add_argument("--blocks", type=int, default=2)
    p.add_argument("--repeats", type=int, default=31)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--checkpoint-blocks", action="store_true")
    p.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    p.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Set PyTorch deterministic algorithms in both workers; unset inherits the process setting",
    )
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=6119)
    p.add_argument(
        "--audit-dropout-masks",
        action="store_true",
        help="Validation only: reconstruct and compare dropout masks; timings are invalid",
    )
    p.add_argument(
        "--data-variants",
        type=int,
        default=1,
        help="Rotate deterministic geometric inputs between updates (GATr, no input grads)",
    )
    p.add_argument(
        "--adaptive-cache-reserve",
        action="store_true",
        help="Reserve at least 110 percent of native peak allocation before enabling cached forward",
    )
    p.add_argument("--trace", action="store_true")
    p.add_argument("--range-diagnostics", action="store_true")
    p.add_argument(
        "--candidate-hook",
        help="Optional experiment module; install(args) runs only in candidate workers",
    )
    p.add_argument(
        "--no-input-gradients",
        action="store_true",
        help="Compare ordinary parameter training without differentiating mesh input fields",
    )
    p.add_argument("--architecture", choices=("gatr", "abgatr", "mlp"), default="gatr")
    p.add_argument("--application-root", type=Path, default=ROOT.parent)
    p.add_argument("--application-runtime-optimizations", action="store_true")
    p.add_argument("--application-cuda-graphs", action="store_true")
    p.add_argument(
        "--library-block-graphs",
        action="store_true",
        help="Use the library's optional owned replay for regular transformer blocks",
    )
    p.add_argument(
        "--early-guards", action="store_true", help="Opt into mapped-host module replay guards"
    )
    p.add_argument(
        "--stochastic-block-graphs",
        action="store_true",
        help="Optional whole-block capture with owned native dropout RNG states",
    )
    p.add_argument(
        "--cache-probabilities",
        action=argparse.BooleanOptionalAction,
        default=os.environ.get("GATR_COMPENSATED_CACHE", "1") == "1",
        help="Allow probability caching for the cached forward policy (default: on); off recomputes probabilities",
    )
    p.add_argument("--worker", choices=["native", "candidate"])
    p.add_argument("--backend", default="compensated_backward")
    p.add_argument("--width", type=int)
    p.add_argument("--n", type=int)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--tensor-archive-root", type=Path, default=None)
    return p


def worker(a):
    if a.data_variants < 1 or (
        a.data_variants > 1
        and (a.architecture not in ("gatr", "abgatr") or not a.no_input_gradients)
    ):
        raise ValueError("Multiple data variants require GATr/AB-GATr and --no-input-gradients")
    select_variant = lambda index: None
    from source_manifest import snapshot_sources

    source_snapshot = snapshot_sources(
        a.native_root.resolve() if a.worker == "native" else ROOT, a.out / "source-snapshots"
    )
    os.environ["GATR_ATTENTION_BACKEND"] = (
        "xformers"
        if a.worker == "native"
        else ("compact" if a.backend.startswith("mlp-") else a.backend)
    )
    os.environ["GATR_COMPENSATED_CACHE"] = "1" if a.cache_probabilities else "0"
    features = a.features
    if a.backend == "mlp-private":
        features += ",views,mlp_graph"
    if a.backend == "mlp-shared":
        features += ",views,mlp_graph,mlp_graph_shared"
    os.environ["GATR_FUSED_CUDA"] = "" if a.worker == "native" else features
    selected = a.native_root.resolve() if a.worker == "native" else ROOT
    sys.path.insert(0, str(selected))
    import torch
    from xformers.ops.fmha import BlockDiagonalMask

    import gatr
    from gatr.interface import embed_point
    from gatr.layers.attention.config import SelfAttentionConfig
    from gatr.layers.mlp.config import MLPConfig
    from gatr.nets import GATr

    def embed_direction(x):
        result = embed_point(x)
        result[..., 14] = 0.0
        return result

    assert Path(gatr.__file__).resolve().parent == selected / "gatr"
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if a.deterministic is not None:
        torch.use_deterministic_algorithms(a.deterministic)
    if a.worker == "candidate" and a.candidate_hook:
        import hashlib
        import importlib

        hook = importlib.import_module(a.candidate_hook)
        hook.install(a)
        hook_directory = Path(hook.__file__).resolve().parent
        a.out.mkdir(parents=True, exist_ok=True)
        snapshot = a.out / "hook-source"
        snapshot.mkdir(exist_ok=True)
        hook_hashes = {}
        for file in hook_directory.glob("*.py"):
            data = file.read_bytes()
            (snapshot / file.name).write_bytes(data)
            hook_hashes[file.name] = hashlib.sha256(data).hexdigest()
    if a.architecture == "abgatr":
        sys.path.extend([str(a.application_root), str(a.application_root / "src")])
        from abgatr_fixture import fixture
        from src.vascul_aid.models.architectures.abgatr import ABGATr

        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.manual_seed(a.seed + a.width)
        model = (
            ABGATr(
                2,
                2,
                2,
                3,
                d_model=a.width,
                num_attn_heads=4,
                blocks="scscscscs",
                num_boundary_blocks=2,
                num_domain_blocks=2,
                dropout_probability=a.dropout,
                pooling_mode="message_passing",
                runtime_optimizations=a.application_runtime_optimizations,
                runtime_cuda_graphs=a.application_cuda_graphs,
                checkpoint=["mlp", "attention"] if a.checkpoint_blocks else None,
            )
            .cuda()
            .train()
        )
        variants = [
            fixture(a.n, torch.device("cuda"), 0, seed=6017 + index)
            for index in range(a.data_variants)
        ]
        data = variants[0]
        leaves = [
            value.requires_grad_(not a.no_input_gradients)
            for variant in variants
            for branch in variant.values()
            for value in branch.values()
            if isinstance(value, torch.Tensor) and value.is_floating_point()
        ]

        def select_variant(index):
            nonlocal data
            data = variants[index % len(variants)]

        def predictions(value):
            if isinstance(value, torch.Tensor):
                return [value] if value.ndim >= 2 and value.is_floating_point() else []
            if isinstance(value, dict):
                return [t for child in value.values() for t in predictions(child)]
            if isinstance(value, (list, tuple)):
                return [t for child in value for t in predictions(child)]
            return []

        def forward():
            return predictions(model(data))

        def loss(out):
            return out[0].square().mean() + out[4].square().mean()

    elif a.architecture == "mlp":
        from gatr.layers.mlp.mlp import GeoMLP

        torch.manual_seed(a.seed + a.width)
        model = (
            torch.nn.ModuleList(
                [
                    GeoMLP(
                        MLPConfig(
                            mv_channels=[a.width, 2 * a.width, a.width],
                            s_channels=[4 * a.width, 8 * a.width, 4 * a.width],
                            dropout_prob=a.dropout,
                        )
                    )
                    for _ in range(a.layers)
                ]
            )
            .cuda()
            .train()
        )
        generator = torch.Generator().manual_seed(8019 + a.width)
        mv = (
            (torch.randn(1, a.n * a.blocks, a.width, 16, generator=generator) * 0.1)
            .cuda()
            .requires_grad_()
        )
        scalars = (
            (torch.randn(1, a.n * a.blocks, 4 * a.width, generator=generator) * 0.1)
            .cuda()
            .requires_grad_()
        )
        reference = (torch.randn(1, 1, 16, generator=generator) * 0.1).cuda().requires_grad_()
        leaves = [mv, scalars, reference]

        def forward():
            return tuple(
                t for module in model for t in module(mv, scalars=scalars, reference_mv=reference)
            )

        def loss(out):
            return sum(t.square().mean() for t in out)

    else:
        torch.manual_seed(a.seed + a.width)
        model = (
            GATr(
                3,
                2,
                a.width,
                4,
                4,
                4 * a.width,
                SelfAttentionConfig(num_heads=4, multi_query=True),
                MLPConfig(),
                num_blocks=a.layers,
                dropout_prob=a.dropout,
                checkpoint=["block"] if a.checkpoint_blocks else None,
            )
            .cuda()
            .train()
        )
    if a.checkpoint.exists():
        model.load_state_dict(torch.load(a.checkpoint, weights_only=True), strict=True)
    else:
        a.checkpoint.parent.mkdir(exist_ok=True, parents=True)
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, a.checkpoint)
    replay_controller = None
    if a.worker == "candidate" and a.library_block_graphs:
        from contextlib import contextmanager
        from gatr.utils.module_replay import replay_modules

        @contextmanager
        def capture_context():
            # This adapter belongs to the application benchmark. The library
            # utility itself has no dependency on VASCUL-AID.
            if a.architecture != "abgatr" or not a.application_runtime_optimizations:
                yield
                return
            from src.vascul_aid.models.nn.geometric_algebra import exact_runtime

            token = exact_runtime._CURRENT.set(None)
            try:
                yield
            finally:
                exact_runtime._CURRENT.reset(token)

        block_names = {
            "GATrBlock",
            "SelfAttentionBlock",
            "AnchorAttentionBlock",
            "CrossAttentionBlock",
        }
        replay_controller = replay_modules(
            [m for m in model.modules() if type(m).__name__ in block_names],
            capture_context=capture_context,
            memory_budget_mb=int(os.environ.get("GATR_COMPENSATED_MEMORY_BUDGET_MB", "49152")),
            reserve_mb=int(os.environ.get("GATR_COMPENSATED_CACHE_RESERVE_MB", "8192")),
            stochastic_replay=a.stochastic_block_graphs,
            early_guards=a.early_guards,
        )
        replay_controller.__enter__()
    if a.architecture == "gatr":
        generator = torch.Generator().manual_seed(8019 + a.width)
        i = torch.arange(a.n * a.blocks) % a.n
        center = torch.stack((i % 16, i // 16 % 16, i // 256), -1).float()
        pos = 1 + 0.02 * center + 0.001 * torch.rand((len(i), 3), generator=generator)
        mv = (
            torch.stack(
                (
                    embed_point(pos),
                    embed_direction(torch.randn(len(i), 3, generator=generator) * 0.1),
                    embed_direction(torch.randn(len(i), 3, generator=generator) * 0.1),
                ),
                dim=-2,
            )
            .unsqueeze(0)
            .cuda()
            .requires_grad_()
        )
        scalars = (torch.randn((1, len(i), 4), generator=generator) * 0.1).cuda().requires_grad_()
        mask = BlockDiagonalMask.from_seqlens([a.n] * a.blocks, device=mv.device)
        leaves = [mv, scalars]
        variants = [(mv, scalars)]
        for _ in range(1, a.data_variants):
            points = pos + 0.005 * torch.randn(pos.shape, generator=generator)
            alternate = (
                torch.stack(
                    (
                        embed_point(points),
                        embed_direction(torch.randn(len(i), 3, generator=generator) * 0.1),
                        embed_direction(torch.randn(len(i), 3, generator=generator) * 0.1),
                    ),
                    dim=-2,
                )
                .unsqueeze(0)
                .cuda()
            )
            auxiliary = (torch.randn((1, len(i), 4), generator=generator) * 0.1).cuda()
            variants.append((alternate, auxiliary))

        def select_variant(index):
            nonlocal mv, scalars
            mv, scalars = variants[index % len(variants)]

        def forward():
            return model(mv, scalars=scalars, attention_mask=mask, join_reference="canonical")

        def loss(out):
            return sum(t.square().mean() for t in out)

    for value in leaves:
        value.requires_grad_(not a.no_input_gradients)
    original_forward = forward

    def forward():
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.dtype == "bfloat16"):
            return original_forward()

    if a.dtype == "bfloat16":
        original_loss = loss

        def loss(out):
            return original_loss([t.float() for t in out])

    def cpu(value):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().clone()
        if isinstance(value, dict):
            return {k: cpu(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [cpu(v) for v in value]
        return value

    from dropout_protocol import DropoutAudit, phase_seed

    audit = DropoutAudit().install() if a.audit_dropout_masks else None

    def reset_randomness(phase):
        torch.manual_seed(phase_seed(a.seed, a.width, phase))
        if audit is not None:
            audit.phase = str(phase)

    reset_randomness("initial")
    model.zero_grad(set_to_none=True)
    output = forward()
    objective = loss(output)
    if not bool(torch.isfinite(objective)):
        raise RuntimeError("Nonfinite baseline/candidate loss")
    objective.backward()
    initial = dict(
        outputs=cpu(output),
        parameter_gradients={name: cpu(p.grad) for name, p in model.named_parameters()},
        input_gradients=cpu([t.grad for t in leaves]),
        cuda_rng_state=torch.cuda.get_rng_state(),
    )
    if audit is not None:
        initial["dropout_masks"] = audit.snapshot()
    del output, objective
    model.zero_grad(set_to_none=True)
    for t in leaves:
        t.grad = None
    model.load_state_dict(torch.load(a.checkpoint, weights_only=True), strict=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    step_index = 0

    def step():
        nonlocal step_index
        select_variant(step_index)
        step_index += 1
        # Reset outside the timer: graph/JIT warmup and prior validation must
        # not shift the random masks of a matched training update.
        reset_randomness(step_index)
        begin = time.perf_counter_ns()
        events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        model.zero_grad(set_to_none=True)
        for t in leaves:
            t.grad = None
        events[0].record()
        out = forward()
        events[1].record()
        objective = loss(out)
        objective.backward()
        events[2].record()
        optimizer.step()
        events[3].record()
        torch.cuda.synchronize()
        return dict(
            wall_ms=(time.perf_counter_ns() - begin) / 1e6,
            forward_ms=events[0].elapsed_time(events[1]),
            backward_ms=events[1].elapsed_time(events[2]),
            optimizer_ms=events[2].elapsed_time(events[3]),
            gpu_ms=events[0].elapsed_time(events[3]),
            loss=float(objective),
        )

    for _ in range(a.warmup):
        step()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    base_reserved = torch.cuda.memory_reserved()
    free_before = torch.cuda.mem_get_info()[0]
    torch.cuda.reset_peak_memory_stats()
    samples = [step() for _ in range(a.repeats)]
    if not all(__import__("math").isfinite(s["loss"]) for s in samples):
        raise RuntimeError("Nonfinite training loss")
    peak = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()
    final = dict(
        parameters=cpu(model.state_dict()),
        optimizer={name: cpu(optimizer.state[p]) for name, p in model.named_parameters()},
    )
    model.zero_grad(set_to_none=True)
    for t in leaves:
        t.grad = None
    select_variant(0)
    reset_randomness("final")
    updated = forward()
    loss(updated).backward()
    final.update(
        outputs=cpu(updated),
        parameter_gradients={name: cpu(p.grad) for name, p in model.named_parameters()},
        input_gradients=cpu([t.grad for t in leaves]),
        cuda_rng_state=torch.cuda.get_rng_state(),
    )
    if audit is not None:
        final["dropout_masks"] = audit.snapshot()
        audit.close()
    del updated
    a.out.mkdir(exist_ok=True, parents=True)
    # Raw validation arrays are large. Keep a transparent symlink in the run
    # directory and retain their actual storage on the workspace volume.
    validation = a.out / "validation.pt"
    archive = (
        a.tensor_archive_root
        / a.out.parent.parent.name
        / a.out.parent.name
        / a.out.name
        / "validation.pt"
    )
    archive.parent.mkdir(parents=True, exist_ok=True)
    ignore = a.tensor_archive_root / ".gitignore"
    if not ignore.exists():
        ignore.write_text("*\n!.gitignore\n")
    torch.save(dict(initial=initial, final=final), archive)
    if validation.exists() or validation.is_symlink():
        validation.unlink()
    validation.symlink_to(archive.resolve())
    result = dict(
        side=a.worker,
        backend=a.backend,
        features=os.environ["GATR_FUSED_CUDA"],
        source_snapshot=source_snapshot,
        candidate_hook=a.candidate_hook,
        candidate_hook_files=hook_hashes if a.worker == "candidate" and a.candidate_hook else None,
        experimental_adaptive_range=os.environ.get("GATR_EXPERIMENT_ADAPTIVE_RANGE") == "1",
        experimental_range_budget=os.environ.get("GATR_EXPERIMENT_RANGE_BUDGET") == "1",
        root=str(selected),
        actual_import=str(Path(gatr.__file__).resolve()),
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(),
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        capability=torch.cuda.get_device_capability(),
        highest=True,
        tf32=False,
        width=a.width,
        scalars=4 * a.width,
        tokens=a.n,
        blocks=a.blocks,
        layers=a.layers,
        architecture=a.architecture,
        application_runtime_optimizations=a.application_runtime_optimizations,
        application_cuda_graphs=a.application_cuda_graphs,
        input_gradients=not a.no_input_gradients,
        checkpoint_blocks=a.checkpoint_blocks,
        dtype=a.dtype,
        dropout=a.dropout,
        stochastic_block_graphs=a.stochastic_block_graphs,
        early_guards_requested=a.early_guards,
        seed=a.seed,
        rng_protocol="seed reset before initial/final validation and every matched update; RNG states compared",
        dropout_mask_audit=a.audit_dropout_masks,
        timing_valid=not a.audit_dropout_masks,
        data_variants=a.data_variants,
        bf16_hardware=torch.cuda.is_bf16_supported(including_emulation=False),
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        validation_archive=str(archive.resolve()),
        parameters=sum(p.numel() for p in model.parameters()),
        samples=samples,
        base_bytes=base,
        peak_bytes=peak,
        base_reserved_bytes=base_reserved,
        peak_reserved_bytes=peak_reserved,
        free_bytes_after_warmup=free_before,
    )
    if a.architecture == "abgatr":
        result["application_fixture"] = dict(
            graphs=1,
            anchors_per_pool=a.n,
            pools=["geometry", "domain"],
            extra_queries=0,
            effective_data_variants=len(variants),
        )
    state = getattr(model, "_exact_runtime_state", None)
    if state is not None:
        named = dict((id(module), name) for name, module in model.named_modules())
        result["application_graph_statistics"] = dict(
            captured_records=sum(len(cache) for cache in state.graphs.values()),
            failed_layouts=len(state.failed_layouts),
            training_forward_replays=sum(
                getattr(record, "generation", 0)
                for cache in state.graphs.values()
                for record in cache.values()
            ),
            captured_modules=[
                named.get(id(module), type(module).__name__)
                for module, cache in state.graphs.items()
                if cache
            ],
        )
    if a.worker == "candidate" and a.backend == "compensated_backward":
        from gatr.primitives import _attention_distribution_guard as guard
        from gatr.primitives import _compensated_attention as comp
        from gatr.primitives import _guarded_attention_forward as forward_guard

        result.update(
            max_dot_bound=guard._MAX_DOT_BOUND,
            minimum_probability_std_ratio=guard._MIN_PROB_STD_RATIO,
            runtime_statistics={"compensated": comp.runtime_statistics()},
            compensated_adjoint_rms_sq_limit=comp._ADJOINT_RMS_SQ_LIMIT,
            compensated_forward_requested=comp._FORWARD,
            compensated_forward_active=bool(
                comp.runtime_statistics().get("streaming_forward", 0)
                + comp.runtime_statistics().get("cached_forward", 0)
                + comp.runtime_statistics().get("centered_streaming_forward", 0)
            ),
            compensated_centered_forward_enabled=comp._CENTERED_FORWARD,
            compensated_reduced_vjp_enabled=comp._REDUCED_VJP,
            compensated_centered_score_vjp_enabled=comp._CENTERED_SCORE_VJP,
            compensated_forward_policy=comp._FORWARD_POLICY,
            compensated_range_policy=comp._RANGE_POLICY,
            compensated_cache_enabled=comp._CACHE_ENABLED,
            compensated_cache_active=bool(comp.runtime_statistics().get("cached_forward", 0)),
            cache_reserve_mb=comp._CACHE_RESERVE_MB,
            cache_call_mb=comp._CACHE_CALL_MB,
            cache_graph_fraction=comp._CACHE_GRAPH_FRACTION,
            cache_small_device_call_mb=forward_guard._SMALL_DEVICE_CACHE_CALL_MB,
            score_tape_mode=forward_guard._SCORE_TAPE,
            streaming_lse_adjoint_requested=os.environ.get(
                "GATR_COMPENSATED_STREAMING_LSE_ADJOINT", "1"
            )
            == "1",
            streaming_lse_adjoint_scope="Guarded FP32 SM75, 8192..16384 tokens per region, 16 MV / 64 scalar",
            cache_effective_call_limit_bytes=forward_guard._cache_call_limit(
                next(model.parameters())
            ),
            cache_memory_budget_mb=comp._CACHE_MEMORY_MB,
            runtime_stack_supported=comp._supported(torch.device("cuda")),
            experimental_ampere_requested=comp._EXPERIMENTAL_AMPERE,
            experimental_hopper_requested=comp._EXPERIMENTAL_HOPPER,
            hopper_runtime_validation="SM90 has scoped FP32 training validation; this configuration must pass every precision check",
            ampere_runtime_validation="Pending user hardware validation; opt-in results are valid only when this run passes every precision check",
        )
        for module_name, key in (
            ("gatr.primitives._compensated_attention_kernels", "pack"),
            ("gatr.primitives._compensated_word_attention", "words"),
            ("gatr.primitives._streaming_attention_adjoint", "streaming_adjoint"),
        ):
            module = sys.modules.get(module_name)
            if module is not None:
                result["runtime_statistics"][key] = dict(
                    module.PACK_COUNTS if key == "pack" else module.COUNTS
                )
    if a.worker == "candidate":
        packed_runtime = sys.modules.get("gatr.primitives._compensated_attention_kernels")
        graph_runtime = sys.modules.get("gatr.utils.cuda_graphs")
        pga_adjoint = sys.modules.get("gatr.primitives._sparse_pga_adjoint")
        result["generated_pga_adjoint_requested"] = bool(getattr(pga_adjoint, "_ENABLED", False))
        result["generated_pga_adjoint_scope"] = "Existing guarded FP32 SM75 paths only"
        result["persistent_accumulator_requested"] = bool(
            getattr(packed_runtime, "_PERSISTENT_ACCUMULATOR", False)
        )
        result["persistent_accumulator_validated_widths"] = [16]
        result["batched_graph_copies_requested"] = bool(
            getattr(graph_runtime, "_BATCHED_INPUT_COPIES", False)
        )
        graph_algebra = sys.modules.get("gatr.utils._graph_algebra")
        result["library_graph_statistics"] = dict(
            captured_records=sum(
                len(getattr(module, "_cuda_graph_cache", {})) for module in model.modules()
            ),
            forward_replays=sum(
                record.counter
                for module in model.modules()
                for record in getattr(module, "_cuda_graph_cache", {}).values()
            ),
            algebra=graph_algebra.runtime_statistics() if graph_algebra is not None else {},
            engine=(
                sys.modules["gatr.utils.cuda_graphs"].runtime_statistics()
                if "gatr.utils.cuda_graphs" in sys.modules
                else {}
            ),
        )
        if replay_controller is not None:
            from gatr.utils.module_replay import runtime_statistics

            result["library_block_graph_statistics"] = runtime_statistics()
    if a.range_diagnostics and a.worker == "candidate":
        from attention_diagnostics import observe

        from gatr.primitives import _compensated_attention as comp

        result["range_diagnostics"] = observe(comp, step, a.out / "range-diagnostics")
    if a.trace:
        from network_trace import trace_step

        result["trace"] = trace_step(model, step, a.out / "trace")
    (a.out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "samples"}), flush=True)


def compare(a, b, path=""):
    import torch

    if isinstance(a, torch.Tensor):
        if not isinstance(b, torch.Tensor) or a.shape != b.shape or a.dtype != b.dtype:
            return [dict(path=path, passed=False, reason="shape/dtype")]
        delta = (a.double() - b.double()).abs()
        from torch.testing._comparison import default_tolerances

        rtol, atol = default_tolerances(a.dtype)
        # RNG/mask hashes require integer equality. Converting adjacent int64
        # values above 2**53 to double can erase their difference.
        ok = (
            torch.isfinite(a) & torch.isfinite(b) & (delta <= atol + rtol * a.double().abs())
            if a.is_floating_point() or a.is_complex()
            else a == b
        )
        maximum = float(delta.max()) if delta.numel() else 0.0
        if not (a.is_floating_point() or a.is_complex()) and not bool(ok.all()):
            maximum = float(
                max(abs(int(x) - int(y)) for x, y in zip(a[~ok].tolist(), b[~ok].tolist()))
            )
        return [
            dict(
                path=path,
                passed=bool(ok.all()),
                mismatched=int((~ok).sum()),
                max_absolute=maximum,
                atol=atol,
                rtol=rtol,
            )
        ]
    if isinstance(a, dict):
        if not isinstance(b, dict) or a.keys() != b.keys():
            return [dict(path=path, passed=False, reason="keys")]
        return [r for k in a for r in compare(a[k], b[k], path + "/" + str(k))]
    if isinstance(a, list):
        if not isinstance(b, list) or len(a) != len(b):
            return [dict(path=path, passed=False, reason="length")]
        return [r for i, (x, y) in enumerate(zip(a, b)) for r in compare(x, y, path + "/" + str(i))]
    return [dict(path=path, passed=a == b)]


def main(a):
    import torch

    a.out.mkdir(exist_ok=True, parents=True)
    rows = []
    from source_manifest import snapshot_sources

    (a.out / "environment.json").write_text(
        json.dumps(
            dict(
                argv=sys.argv,
                architecture=a.architecture,
                application_runtime_optimizations=a.application_runtime_optimizations,
                application_cuda_graphs=a.application_cuda_graphs,
                dtype=a.dtype,
                application_root=str(a.application_root),
                native_root=str(a.native_root),
                candidate_root=str(ROOT),
                atol=1e-5,
                rtol=1.3e-6,
                source_snapshot=snapshot_sources(ROOT, a.out / "source-snapshots"),
                note="Different implementations run in isolated processes. Bootstrap intervals are unpaired within-run estimates; no cross-device or epoch-speed inference.",
            ),
            indent=2,
        )
        + "\n"
    )
    for n in a.tokens:
        for w in a.widths:
            folder = a.out / f"{n}-{w}"
            folder.mkdir(exist_ok=True)
            checkpoint = a.out / "checkpoints" / f"{w}.pt"
            configs = [("native", "xformers"), *[("candidate", b) for b in a.backends]]
            paths = {}
            for side, backend in configs:
                directory = folder / ("native" if side == "native" else backend)
                directory.mkdir(exist_ok=True)
                command = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker",
                    side,
                    "--native-root",
                    str(a.native_root),
                    "--out",
                    str(directory),
                    "--backend",
                    backend,
                    "--features",
                    a.features,
                    "--layers",
                    str(a.layers),
                    "--blocks",
                    str(a.blocks),
                    "--repeats",
                    str(a.repeats),
                    "--warmup",
                    str(a.warmup),
                    "--n",
                    str(n),
                    "--width",
                    str(w),
                    "--checkpoint",
                    str(checkpoint),
                    "--dtype",
                    a.dtype,
                    "--dropout",
                    str(a.dropout),
                    "--seed",
                    str(a.seed),
                    "--data-variants",
                    str(a.data_variants),
                ]
                if a.trace:
                    command.append("--trace")
                if a.range_diagnostics:
                    command.append("--range-diagnostics")
                if a.candidate_hook:
                    command += ["--candidate-hook", a.candidate_hook]
                command += [
                    "--architecture",
                    a.architecture,
                    "--application-root",
                    str(a.application_root),
                ]
                command += ["--tensor-archive-root", str(a.tensor_archive_root)]
                if a.checkpoint_blocks:
                    command.append("--checkpoint-blocks")
                if a.no_input_gradients:
                    command.append("--no-input-gradients")
                if a.application_runtime_optimizations:
                    command.append("--application-runtime-optimizations")
                if a.application_cuda_graphs:
                    command.append("--application-cuda-graphs")
                if a.library_block_graphs:
                    command.append("--library-block-graphs")
                if a.stochastic_block_graphs:
                    command.append("--stochastic-block-graphs")
                if a.early_guards:
                    command.append("--early-guards")
                if a.audit_dropout_masks:
                    command.append("--audit-dropout-masks")
                command.append(
                    "--cache-probabilities" if a.cache_probabilities else "--no-cache-probabilities"
                )
                worker_env = None
                if side == "candidate" and a.adaptive_cache_reserve:
                    native_result = folder / "native" / "result.json"
                    if native_result.exists():
                        native_peak = json.loads(native_result.read_text())["peak_bytes"]
                        reserve = max(
                            int(os.environ.get("GATR_COMPENSATED_CACHE_RESERVE_MB", "8192")),
                            math.ceil(1.1 * native_peak / 1024**2),
                        )
                        worker_env = {
                            **os.environ,
                            "GATR_COMPENSATED_CACHE_RESERVE_MB": str(reserve),
                        }
                with (directory / "run.log").open("w") as log:
                    done = subprocess.run(
                        command, env=worker_env, stdout=log, stderr=subprocess.STDOUT
                    )
                paths[backend] = directory
                if done.returncode:
                    row = dict(
                        n=n,
                        width=w,
                        backend=backend,
                        status="failed",
                        returncode=done.returncode,
                        log=str(directory / "run.log"),
                    )
                    rows.append(row)
                    print(json.dumps(row), flush=True)
            native = paths["xformers"]
            if not (native / "result.json").exists():
                continue
            expected = torch.load(native / "validation.pt", weights_only=True)
            native_timing = json.loads((native / "result.json").read_text())
            for backend in a.backends:
                candidate = paths[backend]
                if not (candidate / "result.json").exists():
                    continue
                actual = torch.load(candidate / "validation.pt", weights_only=True)
                checks = compare(expected, actual)
                (candidate / "precision.json").write_text(json.dumps(checks, indent=2) + "\n")
                timing = json.loads((candidate / "result.json").read_text())
                passed = all(x["passed"] for x in checks)
                if not native_timing.get("timing_valid", True) or not timing.get(
                    "timing_valid", True
                ):
                    row = dict(
                        n=n,
                        width=w,
                        scalars=4 * w,
                        backend=backend,
                        status="validated" if passed else "rejected",
                        precision_passed=passed,
                        timing_valid=False,
                        dropout_mask_audit=True,
                    )
                    rows.append(row)
                    print(json.dumps(row), flush=True)
                    continue
                base_samples = native_timing["samples"]
                new_samples = timing["samples"]
                base = statistics.median(s["wall_ms"] for s in base_samples)
                new = statistics.median(s["wall_ms"] for s in new_samples)
                rng = random.Random(6119)
                boot = sorted(
                    statistics.median(
                        rng.choices([s["wall_ms"] for s in base_samples], k=len(base_samples))
                    )
                    / statistics.median(
                        rng.choices([s["wall_ms"] for s in new_samples], k=len(new_samples))
                    )
                    for _ in range(5000)
                )
                row = dict(
                    n=n,
                    width=w,
                    scalars=4 * w,
                    backend=backend,
                    status="measured" if passed else "rejected",
                    precision_passed=passed,
                    input_gradients=not a.no_input_gradients,
                    speedup=base / new,
                    ci95=[boot[125], boot[4874]],
                    baseline_wall_ms=base,
                    candidate_wall_ms=new,
                    baseline_peak_bytes=native_timing["peak_bytes"],
                    candidate_peak_bytes=timing["peak_bytes"],
                    dense_adjoint_rms_sq_limit=timing.get("dense_adjoint_rms_sq_limit"),
                    compensated_adjoint_rms_sq_limit=timing.get("compensated_adjoint_rms_sq_limit"),
                    compensated_forward_active=timing.get("compensated_forward_active", False),
                    minimum_key_spread=timing.get("minimum_key_spread"),
                    minimum_logit_spread=timing.get("minimum_logit_spread"),
                    max_dot_bound=timing.get("max_dot_bound"),
                    minimum_probability_std_ratio=timing.get("minimum_probability_std_ratio"),
                    runtime_statistics=timing.get("runtime_statistics", {}),
                    statistical_note="Unpaired bootstrap, 5000 resamples of independent sequential process groups; not cross-session uncertainty",
                )
                rows.append(row)
                print(json.dumps(row), flush=True)
            (a.out / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
    (a.out / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
    if any(r["status"] not in ("measured", "validated") for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    args = parser().parse_args()
    if args.tensor_archive_root is None:
        args.tensor_archive_root = args.out / "validation-arrays"
    if args.worker:
        worker(args)
    else:
        main(args)
