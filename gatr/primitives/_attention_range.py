"""FP32 finite-value and row-norm checks for guarded attention backward."""
import triton
import triton.language as tl


@triton.jit
def _guard(
    X,
    FLAGS,
    N: tl.constexpr,
    F: tl.constexpr,
    xh: tl.constexpr,
    xn: tl.constexpr,
    xf: tl.constexpr,
    LIMIT: tl.constexpr,
    BLOCK: tl.constexpr,
    STATS=None,
    WRITE_STATS: tl.constexpr = False,
):
    h = tl.program_id(0)
    i = tl.program_id(1)
    j = tl.arange(0, BLOCK)
    x = tl.load(X + h * xh + i * xn + j * xf, j < F, 0.0)
    norm = tl.sum(x * x, 0) / F
    ok = (norm <= LIMIT) & tl.min((tl.abs(x) < float("inf")).to(tl.int32), 0)
    tl.store(FLAGS + h * N + i, ok)
    if WRITE_STATS:
        tl.store(STATS + h * N + i, norm)
