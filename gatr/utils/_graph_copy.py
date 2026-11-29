"""Bit-preserving copies into owned, contiguous FP32 graph inputs."""
import torch
import triton
import triton.language as tl


@triton.jit
def _copy(A, B, C, X, Y, Z, N: tl.constexpr, M: tl.constexpr, K: tl.constexpr, T: tl.constexpr):
    i = tl.program_id(0) * T + tl.arange(0, T)
    a = tl.load(A + i, i < N, 0.0)
    b = tl.load(B + i, i < M, 0.0)
    c = tl.load(C + i, i < K, 0.0)
    tl.store(X + i, a, i < N)
    tl.store(Y + i, b, i < M)
    tl.store(Z + i, c, i < K)


def copy_tensors(targets, sources):
    if len(targets) != len(sources) or len(targets) not in (2, 3):
        return False
    if not all(a.shape == b.shape and a.device == b.device for a, b in zip(targets, sources)):
        return False
    if not all(
        t.is_cuda and t.dtype == torch.float32 and t.is_contiguous() for t in (*targets, *sources)
    ):
        return False
    if len({t.device for t in (*targets, *sources)}) != 1:
        return False
    aa = list(sources)
    bb = list(targets)
    sizes = [t.numel() for t in sources]
    if len(aa) == 2:
        aa.append(aa[0])
        bb.append(bb[0])
        sizes.append(0)
    if max(sizes) == 0:
        return True
    _copy[(triton.cdiv(max(sizes), 1024),)](*aa, *bb, *sizes, 1024, num_warps=4)
    return True
