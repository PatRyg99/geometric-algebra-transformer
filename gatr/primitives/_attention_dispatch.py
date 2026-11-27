"""Optional PyTorch packed attention with capability and mask checks."""
from functools import lru_cache
from importlib import import_module

import torch
from xformers.ops.fmha import BlockDiagonalMask


@lru_cache(None)
def _varlen_operator():
    try:
        module = import_module("torch.nn.attention.varlen")
    except ModuleNotFoundError as error:
        if error.name in ("torch.nn.attention", "torch.nn.attention.varlen"):
            return None
        raise
    return getattr(module, "varlen_attn", None)


def _supports_varlen(query, key, value, mask):
    # Only the plain mask expresses the full attention semantics of varlen's
    # default window. Causal, padded and local subclasses retain their backend.
    return (
        type(mask) is BlockDiagonalMask
        and query.ndim == key.ndim == value.ndim == 4
        and query.is_cuda
        and key.device == value.device == query.device
        and query.dtype == key.dtype == value.dtype
        and query.dtype in (torch.float16, torch.bfloat16)
        and torch.cuda.get_device_capability(query.device)[0] >= 8
        and query.shape[0] == key.shape[0] == value.shape[0] == 1
        and query.shape[1] == key.shape[1] == value.shape[1]
        and key.shape[-2] == value.shape[-2]
        and query.shape[-1] == key.shape[-1] == value.shape[-1]
        and 0 < query.shape[-1] <= 256
        and query.shape[-1] % 8 == 0
        and mask.q_seqinfo.min_seqlen > 0
        and mask.k_seqinfo.min_seqlen > 0
        and len(mask.q_seqinfo.seqstart_py) == len(mask.k_seqinfo.seqstart_py)
        and mask.q_seqinfo.seqstart_py[-1] == query.shape[-2]
        and mask.k_seqinfo.seqstart_py[-1] == key.shape[-2]
    )


def varlen_attention(query, key, value, mask):
    """Return a packed result or None when this host or input needs another backend."""
    if not _supports_varlen(query, key, value, mask):
        return None
    operator = _varlen_operator()
    if operator is None:
        return None
    # Preserve the caller's dtype and the independently packed query/KV lengths.
    q, k, v = (t[0].transpose(0, 1).contiguous() for t in (query, key, value))
    q_info, k_info = mask.q_seqinfo, mask.k_seqinfo
    out = operator(
        q,
        k,
        v,
        q_info.seqstart.to(device=query.device, dtype=torch.int32),
        k_info.seqstart.to(device=query.device, dtype=torch.int32),
        q_info.max_seqlen,
        k_info.max_seqlen,
    )
    return out.transpose(0, 1).unsqueeze(0)


def uniform_lengths(query, key, value, mask):
    """Check for independent, equally sized sequences with matching Q/K/V shapes."""
    if (
        type(mask) is not BlockDiagonalMask
        or query.shape != key.shape
        or query.shape != value.shape
        or query.ndim != 4
        or query.shape[0] != 1
        or query.shape[-1] <= 0
        or not query.numel()
    ):
        return None
    q_info, k_info = mask.q_seqinfo, mask.k_seqinfo
    if (
        q_info.min_seqlen != q_info.max_seqlen
        or q_info.max_seqlen <= 0
        or q_info.seqstart_py != k_info.seqstart_py
        or q_info.seqstart_py[-1] != query.shape[-2]
    ):
        return None
    return len(q_info.seqstart_py) - 1, q_info.max_seqlen


def uniform_sdpa(query, key, value, lengths, scale=None):
    """Run unmasked native attention per sequence with its original token boundaries."""
    batch, tokens = lengths
    q, k, v = (
        t.transpose(1, 2)
        .contiguous()
        .reshape(batch, tokens, t.shape[1], t.shape[-1])
        .transpose(1, 2)
        for t in (query, key, value)
    )
    out = torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=scale)
    return (
        out.transpose(1, 2).reshape(1, batch * tokens, out.shape[1], out.shape[-1]).transpose(1, 2)
    )


def matching_lengths(query, key, value, mask):
    """Equal token layouts; V's feature dimension may differ from Q/K's."""
    if (
        query.ndim != 4
        or key.ndim != 4
        or value.ndim != 4
        or query.shape[0] != 1
        or query.shape[:-1] != key.shape[:-1]
        or query.shape[:-1] != value.shape[:-1]
        or query.shape[-1] != key.shape[-1]
        or not query.numel()
        or not value.numel()
    ):
        return None
    if mask is None:
        return (1, query.shape[-2])
    if type(mask) is not BlockDiagonalMask:
        return None
    q, k = mask.q_seqinfo, mask.k_seqinfo
    if (
        q.min_seqlen <= 0
        or q.min_seqlen != q.max_seqlen
        or q.seqstart_py != k.seqstart_py
        or q.seqstart_py[-1] != query.shape[-2]
    ):
        return None
    return (len(q.seqstart_py) - 1, q.max_seqlen)


def matching_sdpa(query, key, value, mask, scale=None):
    """Return a fast native unmasked result, or None for the existing dispatcher.

    Never remove causal/local masks, merge sequence boundaries, or silently
    replace memory-efficient attention with the quadratic math implementation.
    """
    if (
        not query.is_cuda
        or query.device != key.device
        or query.device != value.device
        or query.dtype != key.dtype
        or query.dtype != value.dtype
        or query.dtype != torch.float32
        or torch.is_autocast_enabled("cuda")
    ):
        return None
    lengths = matching_lengths(query, key, value, mask)
    if lengths is None:
        return None
    params = torch.backends.cuda.SDPAParams(query, key, value, None, 0.0, False, False)
    if not torch.backends.cuda.can_use_efficient_attention(params):
        return None
    return uniform_sdpa(query, key, value, lengths, scale)
