"""Shared layout validation and higher-order FP32 reference for attention."""
import torch
from xformers.ops.fmha.attn_bias import BlockDiagonalMask


def _layout(q, k, v, mask):
    if (
        not q.is_cuda
        or q.ndim != 4
        or k.ndim != 4
        or v.ndim != 4
        or q.device != k.device
        or q.device != v.device
        or q.dtype != torch.float32
        or k.dtype != q.dtype
        or v.dtype != q.dtype
        or q.shape[0] != 1
        or k.shape[0] != 1
        or v.shape[0] != 1
        or q.shape[1] != k.shape[1]
        or q.shape[1] != v.shape[1]
        or q.shape[-1] != k.shape[-1]
        or k.shape[-2] != v.shape[-2]
        or not q.numel()
        or not k.numel()
        or not v.numel()
        or torch.is_autocast_enabled("cuda")
        or torch._C._are_functorch_transforms_active()
    ):
        return None
    if mask is None:
        return [0, q.shape[-2]], [0, k.shape[-2]]
    if type(mask) is not BlockDiagonalMask:
        return None
    qs, ks = mask.q_seqinfo.seqstart_py, mask.k_seqinfo.seqstart_py
    if (
        len(qs) != len(ks)
        or qs[-1] != q.shape[-2]
        or ks[-1] != k.shape[-2]
        or any(b <= a for seq in (qs, ks) for a, b in zip(seq, seq[1:]))
    ):
        return None
    return qs, ks


def _reference(q, k, v, starts, scale):
    qs, ks = starts
    return torch.cat(
        [
            torch.softmax((q[..., a:b, :] @ k[..., c:d, :].transpose(-1, -2)) * scale, -1)
            @ v[..., c:d, :]
            for a, b, c, d in zip(qs, qs[1:], ks, ks[1:])
        ],
        dim=-2,
    )
