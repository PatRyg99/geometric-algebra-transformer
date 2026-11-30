"""Large mask hashes cannot pass through rounded floating-point equality."""
import importlib.util
from pathlib import Path

import pytest
import torch

spec = importlib.util.spec_from_file_location(
    "benchmark_integer_precision",
    Path(__file__).parents[1] / "benchmarks/benchmark_library_network.py",
)
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


@pytest.mark.parametrize("value", [2**53, 2**62, -(2**62), -(2**63)])
def test_adjacent_integer_hashes_differ(value):
    native = torch.tensor([value], dtype=torch.int64)
    candidate = torch.tensor([value + 1], dtype=torch.int64)
    result = benchmark.compare(native, candidate)[0]
    assert not result["passed"]
    assert result["max_absolute"] == 1
    assert benchmark.compare(native, native.clone())[0]["passed"]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.uint8, torch.bool])
def test_dtype_comparisons_keep_their_contract(dtype):
    native = torch.tensor([0], dtype=dtype)
    candidate = torch.tensor([1], dtype=dtype)
    assert not benchmark.compare(native, candidate)[0]["passed"]
    assert benchmark.compare(native, native.clone())[0]["passed"]
