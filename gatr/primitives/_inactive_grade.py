"""Optional one-pass inactive-grade projection with native nonfinite behavior."""
import torch
import triton
import triton.language as tl

from gatr.utils.fused_cuda import _supported

from .dropout import _grade_dropout_native as native


@triton.jit
def _identity(X, Y, N: tl.constexpr, EXP: tl.constexpr, NAN: tl.constexpr, B: tl.constexpr = 32):
    row = tl.program_id(0) * B + tl.arange(0, B)
    blade = tl.arange(0, 16)
    value = tl.load(X + row[:, None] * 16 + blade[None, :], row[:, None] < N, 0.0)
    invalid = tl.sum(((value & EXP) == EXP).to(tl.int32), 1) > 0
    result = tl.where(invalid[:, None], NAN, value)
    tl.store(Y + row[:, None] * 16 + blade[None, :], result, row[:, None] < N)


@torch.library.custom_op("gatr_runtime::inactive_grade", mutates_args=(), device_types="cuda")
def inactive_grade(x: torch.Tensor) -> torch.Tensor:
    if not _supported(x.device) or (
        x.dtype == torch.float32
        and (
            torch.backends.cuda.matmul.allow_tf32
            or torch.get_float32_matmul_precision() != "highest"
        )
    ):
        return native(x, 0.0, True)
    source = x.contiguous()
    result = torch.empty_like(source)
    n = x.numel() // 16
    if n:
        storage, exponent, nan = {
            torch.float32: (torch.int32, 0x7F800000, 0x7FC00000),
            torch.float16: (torch.uint16, 0x7C00, 0x7E00),
            torch.bfloat16: (torch.uint16, 0x7F80, 0x7FC0),
        }[x.dtype]
        _identity[(triton.cdiv(n, 32),)](
            source.view(storage), result.view(storage), n, exponent, nan
        )
    return result


@inactive_grade.register_fake
def _fake(x):
    return torch.empty_like(x, memory_format=torch.contiguous_format)


def _backward(ctx, grad):
    return inactive_grade(grad)


inactive_grade.register_autograd(_backward)
