"""Checks that benchmark failures cannot become mismatched or misleading gains."""
import importlib.util
import csv
from pathlib import Path
from types import SimpleNamespace

import pytest

path = Path(__file__).resolve().parents[2] / "benchmarks/benchmark_abgatr_reproducibility.py"
spec = importlib.util.spec_from_file_location("abgatr_repro", path)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def test_explicit_reserve_can_be_reproduced_without_native_peak_growth():
    native_peak = 16 * 1024**3
    assert bench.candidate_reserve_mb(SimpleNamespace(cache_reserve_mb=8192), native_peak) == 18023
    assert (
        bench.candidate_reserve_mb(
            SimpleNamespace(cache_reserve_mb=8192, adaptive_cache_reserve=False), native_peak
        )
        == 8192
    )


@pytest.mark.parametrize(
    "policy,expected", [("auto", [False, True]), ("always", [True]), ("never", [False])]
)
def test_oom_retries_whole_pair_with_matching_checkpointing(policy, expected):
    calls = []

    def pair(checkpointed):
        calls.append(checkpointed)
        return dict(status="oom")

    assert bench.matched_attempts(pair, policy)["status"] == "oom"
    assert calls == expected


@pytest.mark.parametrize("status", ["measured", "precision_failed", "error"])
def test_never_hides_precision_or_runtime_failures_with_checkpoint_retry(status):
    calls = []

    def pair(checkpointed):
        calls.append(checkpointed)
        return dict(status=status)

    assert bench.matched_attempts(pair, "auto")["status"] == status
    assert calls == [False]


@pytest.mark.parametrize("block_records", [0, 7])
def test_medians_means_and_peak_memory_are_distinct_metrics(block_records):
    def worker(values, allocated, reserved):
        return dict(
            samples=[
                dict(wall_ms=v, forward_ms=v / 3, backward_ms=v / 2, optimizer_ms=v / 6)
                for v in values
            ],
            peak_bytes=allocated * 1024**3,
            peak_reserved_bytes=reserved * 1024**3,
            checkpoint_blocks=True,
            runtime_stack_supported=True,
            runtime_statistics=dict(compensated=dict(compensated_backward=3, cached_forward=2)),
            library_graph_statistics=dict(captured_records=5),
            library_block_graph_statistics=dict(captured_records=block_records),
        )

    pairs = [
        (worker([1, 2, 100], 2, 3), worker([1, 1, 1], 4, 5)),
        (worker([1, 2, 100], 6, 7), worker([1, 1, 1], 8, 9)),
    ]
    row = bench.summarize(
        pairs, 5000, 16, SimpleNamespace(dtype="float32", cache_probabilities=True)
    )
    assert row["median_speedup"] == 2
    assert row["mean_speedup"] == pytest.approx(103 / 3)
    assert row["native_peak_allocated_gib"] == 6
    assert row["optimized_peak_reserved_gib"] == 9
    assert row["scalar_channels"] == 64 and row["measured_steps"] == 6
    assert row["dropout"] == 0.0
    assert row["checkpointed"] is True
    assert row["optimized_attention_forward_calls"] == 4
    assert row["optimized_attention_backward_calls"] == 6
    assert row["optimized_library_graph_records"] == 10
    assert row["optimized_library_block_graph_records"] == 2 * block_records
    assert row["optimized_total_library_graph_records"] == 10 + 2 * block_records
    assert row["optimized_native_platform_calls"] == 0


def test_mask_audits_cannot_be_reported_as_performance_results():
    with pytest.raises(ValueError, match="validation only"):
        bench.summarize(
            [[dict(timing_valid=False), dict(timing_valid=True)]], 5000, 16, SimpleNamespace()
        )


def test_inherited_experimental_flags_do_not_change_preset(monkeypatch):
    monkeypatch.setenv("GATR_COMPENSATED_STREAMING_LSE_ADJOINT", "0")
    monkeypatch.setenv("GATR_RESEARCH_UNVALIDATED", "1")
    monkeypatch.setenv("GATR_COMPENSATED_EXPERIMENTAL_HOPPER", "1")
    env = bench.environment(
        SimpleNamespace(
            cache_probabilities=False,
            memory_budget_gb=48,
            cache_graph_fraction=1 / 12,
            experimental_ampere=False,
        )
    )
    assert "GATR_RESEARCH_UNVALIDATED" not in env
    assert "GATR_COMPENSATED_STREAMING_LSE_ADJOINT" not in env
    assert "GATR_COMPENSATED_EXPERIMENTAL_HOPPER" not in env
    assert env["GATR_COMPENSATED_CACHE"] == "0"


def test_plotting_works_without_cuda_and_keeps_oom_as_missing_data(tmp_path):
    settings = dict(tokens=[1000, 15000], widths=[8], dtype="float32", cache_probabilities=True)
    bench.save_json(
        tmp_path / "experiment.json",
        dict(settings=settings, gpu=dict(name="CPU-only plot test", total_bytes=24 * 1024**3)),
    )
    bench.save_json(
        tmp_path / "results.json",
        [
            dict(
                tokens=1000,
                mv_channels=8,
                scalar_channels=32,
                status="measured",
                checkpointed=True,
                native_median_ms=4.0,
                optimized_median_ms=2.0,
                median_speedup=2.0,
                mean_speedup=1.9,
                native_peak_allocated_gib=1.0,
                native_peak_reserved_gib=2.0,
                optimized_peak_allocated_gib=3.0,
                optimized_peak_reserved_gib=4.0,
                optimized_stack_supported=False,
            ),
            dict(tokens=15000, mv_channels=8, scalar_channels=32, status="oom", checkpointed=True),
        ],
    )
    bench.render(tmp_path)
    assert (tmp_path / "median-speedup.png").is_file()
    assert (tmp_path / "peak-vram.svg").is_file()
    assert "oom" in (tmp_path / "report.html").read_text()
    assert "Custom attention unavailable in 1/1" in (tmp_path / "report.html").read_text()
    with (tmp_path / "summary.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    missing = next(row for row in rows if row["tokens"] == "15000")
    assert missing["status"] == "oom"
    assert missing["median_speedup"] == ""
    assert missing["optimized_peak_allocated_gib"] == ""


def test_training_dropout_is_included_in_figure_title(tmp_path):
    settings = dict(
        tokens=[1000], widths=[8], dtype="float32", cache_probabilities=True, dropout=0.1
    )
    bench.save_json(
        tmp_path / "experiment.json",
        dict(settings=settings, gpu=dict(name="CPU", total_bytes=24 * 1024**3)),
    )
    bench.save_json(
        tmp_path / "results.json",
        [dict(tokens=1000, mv_channels=8, status="oom", checkpointed=True)],
    )
    bench.render(tmp_path)
    assert "dropout=0.1" in (tmp_path / "median-speedup.svg").read_text()


@pytest.mark.parametrize("early_guards", [False, True])
@pytest.mark.parametrize("deterministic", [None, False, True])
def test_worker_archive_roots_cannot_overwrite_another_cell(
    tmp_path, monkeypatch, early_guards, deterministic
):
    monkeypatch.syspath_prepend(str(path.parent))
    commands = []

    def oom(command, **kwargs):
        commands.append(command)
        kwargs["stdout"].write("CUDA out of memory")
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(bench.subprocess, "run", oom)
    args = SimpleNamespace(
        out=tmp_path,
        native_root=tmp_path / "native",
        application_root=tmp_path / "app",
        trials=1,
        dtype="float32",
        repeats=1,
        warmup=0,
        data_variants=1,
        cache_probabilities=True,
        application_runtime_optimizations=True,
        application_cuda_graphs=True,
        cache_reserve_mb=8192,
        checkpoint="never",
        early_guards=early_guards,
        deterministic=deterministic,
    )
    for n, w in ((1000, 8), (5000, 8), (5000, 16)):
        assert bench.run_case(args, {}, n, w)["status"] == "oom"
    roots = [command[command.index("--tensor-archive-root") + 1] for command in commands]
    assert len(set(roots)) == 3
    assert all(("--early-guards" in command) == early_guards for command in commands)
    assert all(("--deterministic" in command) == (deterministic is True) for command in commands)
    assert all(
        ("--no-deterministic" in command) == (deterministic is False) for command in commands
    )


@pytest.mark.parametrize(
    "option,expected", [([], None), (["--deterministic"], True), (["--no-deterministic"], False)]
)
def test_worker_determinism_is_explicit_and_unset_preserves_wrappers(option, expected):
    worker_path = path.with_name("benchmark_library_network.py")
    spec = importlib.util.spec_from_file_location("network_bench_flags", worker_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    args = module.parser().parse_args(
        ["--native-root", "/tmp/native", "--out", "/tmp/out", *option]
    )
    assert args.deterministic is expected


@pytest.mark.parametrize("ampere", [False, True])
def test_h100_preflight_explains_native_fallback_even_with_ampere_flag(ampere):
    gpu = dict(capability=[9, 0], compensated_attention_eligible=False, fused_cuda_eligible=False)
    messages = " ".join(bench.dispatch_messages(gpu, "float32", ampere))
    assert "SM90 (Hopper) is excluded" in messages
    assert "including with --experimental-ampere" in messages
    assert "MLP CUDA graphs are inactive" in messages


def test_eligible_hardware_is_not_a_numerical_validation_claim():
    gpu = dict(capability=[7, 5], compensated_attention_eligible=True, fused_cuda_eligible=True)
    messages = " ".join(bench.dispatch_messages(gpu, "float32", False))
    assert "eligible" in messages and "guards still apply" in messages
    assert "fallback" not in messages
    messages = " ".join(bench.dispatch_messages(gpu, "bfloat16", False))
    assert "BF16 uses native attention" in messages


def test_ampere_missing_opt_in_is_distinct_from_wrong_software_stack():
    gpu = dict(capability=[8, 0], compensated_attention_eligible=False, fused_cuda_eligible=False)
    assert "requires --experimental-ampere" in " ".join(
        bench.dispatch_messages(gpu, "float32", False)
    )
    assert "software version" in " ".join(bench.dispatch_messages(gpu, "float32", True))


def test_hopper_requires_explicit_flag_and_reports_unvalidated_status():
    args = SimpleNamespace(
        cache_probabilities=True,
        memory_budget_gb=48,
        cache_graph_fraction=1 / 12,
        experimental_ampere=False,
        experimental_hopper=True,
    )
    env = bench.environment(args)
    assert env["GATR_COMPENSATED_EXPERIMENTAL_HOPPER"] == "1"
    assert "GATR_COMPENSATED_EXPERIMENTAL_AMPERE" not in env
    gpu = dict(capability=[9, 0], compensated_attention_eligible=True, fused_cuda_eligible=False)
    messages = " ".join(bench.dispatch_messages(gpu, "float32", False, True))
    assert "scoped H100 validation exists" in messages
    assert "MLP CUDA graphs are inactive" in messages
