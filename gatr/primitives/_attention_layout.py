"""Optional native attention views; default layout conversion is unchanged."""
from collections import Counter

import torch

from gatr.utils.fused_cuda import enabled

_COUNTS = Counter()


def runtime_statistics(reset=False):
    result = dict(_COUNTS)
    if reset:
        _COUNTS.clear()
    return result


def native_inputs(q, k, v):
    shared = enabled("attention_strides", q.device)
    all_views = enabled("attention_strides_all", q.device)
    if not (shared or all_views):
        return tuple(t.transpose(1, 2).contiguous() for t in (q, k, v))
    result = []
    for index, t in enumerate((q, k, v)):
        view = t.transpose(1, 2)
        allowed = (
            not torch.compiler.is_compiling()
            and t.is_cuda
            and t.dtype == torch.float32
            and t.ndim == 4
            and t.stride(-1) == 1
            and view.storage_offset() % 8 == 0
            and all(s % 8 == 0 and s >= 0 for s in view.stride()[:-1])
        )
        use = allowed and (
            all_views or (shared and index > 0 and t.shape[1] > 1 and t.stride(1) == 0)
        )
        if use:
            if not view.is_contiguous():
                _COUNTS["avoided_copies"] += 1
                _COUNTS["avoided_copy_bytes"] += view.numel() * view.element_size()
            result.append(view)
        else:
            result.append(view.contiguous())
    return tuple(result)
