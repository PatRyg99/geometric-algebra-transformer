"""Acceptance tests for opt-in FP32 kernels under the project tolerance."""
from contextlib import contextmanager

import pytest
import torch

from gatr.primitives.bilinear import geometric_product
from gatr.primitives.normalization import equi_layer_norm
from gatr.utils import fused_cuda

ATOL, RTOL = 1e-5, 1.3e-6


@contextmanager
def features(names):
    original = fused_cuda._REQUESTED
    fused_cuda._REQUESTED = frozenset(names)
    try:
        yield
    finally:
        fused_cuda._REQUESTED = original


def close(actual, reference):
    torch.testing.assert_close(actual, reference, atol=ATOL, rtol=RTOL, equal_nan=True)


@pytest.mark.parametrize("width", (8, 16, 32))
@pytest.mark.parametrize("kernel", ("flash", "flash_aos", "norm_fused"))
@pytest.mark.parametrize(
    "case",
    ("regular", "strided", "batched", "zero", "small", "clip_below", "clip_above", "nonfinite"),
)
def test_outputs_and_first_and_second_derivatives(width, kernel, case):
    if not torch.cuda.is_available():
        pytest.skip("CUDA kernels required")
    torch.manual_seed(340 + width)
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        shape = (
            (2, 7, width, 16) if case == "batched" else (7, width, 32 if case == "strided" else 16)
        )
        x = torch.randn(shape, device="cuda")
        if case == "strided":
            x = x[..., ::2]
        if case == "zero":
            x.zero_()
        if case == "small":
            x.mul_(1e-6)
        if case.startswith("clip_"):
            x.fill_((0.01 / 8) ** 0.5 * (1.0 - 1e-4 if case == "clip_below" else 1.0 + 1e-4))
        if case == "nonfinite":
            x.reshape(-1)[0:3] = torch.tensor(
                [float("nan"), float("inf"), -float("inf")], device="cuda"
            )
        x.requires_grad_()
        y = torch.randn_like(x, requires_grad=True)
        upstream = torch.randn_like(x)
        inputs = (x, y) if kernel.startswith("flash") else (x,)

        def run(enabled, higher=False):
            with features((kernel,) if enabled else ()):
                out = geometric_product(x, y) if kernel.startswith("flash") else equi_layer_norm(x)
                first = torch.autograd.grad(out, inputs, upstream, create_graph=higher)
                second = ()
                if higher:
                    second = torch.autograd.grad(
                        sum(t.square().mean() for t in first), inputs, allow_unused=True
                    )
            return out, first, second

        for higher in (False, True):
            a, b = run(False, higher), run(True, higher)
            close(b[0], a[0])
            for aa, bb in zip(a[1] + a[2], b[1] + b[2]):
                assert (aa is None) == (bb is None)
                if aa is not None:
                    close(bb, aa)
    finally:
        torch.use_deterministic_algorithms(previous)


@pytest.mark.parametrize("kernel", ("flash", "flash_aos", "norm_fused"))
@pytest.mark.parametrize("dtype", (torch.float64, torch.float16, torch.bfloat16))
def test_dtype_fallback(kernel, dtype):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.randn(5, 8, 16, device=device, dtype=dtype, requires_grad=True)
    operation = (
        (lambda: geometric_product(x, x))
        if kernel.startswith("flash")
        else (lambda: equi_layer_norm(x))
    )
    with features(()):
        native = operation()
    with features((kernel,)):
        candidate = operation()
    torch.testing.assert_close(candidate, native, rtol=0, atol=0)


@pytest.mark.parametrize("kernel", ("flash", "flash_aos", "norm_fused"))
def test_cpu_and_empty_fallback(kernel):
    for shape in ((5, 8, 16), (0, 8, 16)):
        x = torch.randn(shape)
        operation = (
            (lambda: geometric_product(x, x))
            if kernel.startswith("flash")
            else (lambda: equi_layer_norm(x))
        )
        with features(()):
            try:
                native = operation()
            except Exception as error:
                with features((kernel,)), pytest.raises(type(error)):
                    operation()
                continue
        with features((kernel,)):
            candidate = operation()
        torch.testing.assert_close(candidate, native, rtol=0, atol=0)
