"""Feature gate for kernels validated on Torch 2.5 / Triton 3.1 and Turing."""
import os
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version

import torch

_REQUESTED = frozenset(os.environ.get("GATR_FUSED_CUDA", "").split(","))
# These earlier experimental forward paths failed the stronger coupled
# gradient/optimizer checks. Keep legacy configuration strings loadable,
# selecting the native implementation instead. Guarded gp_backward is separate.
_RETIRED = frozenset(("flash", "flash_aos", "scalar_joint"))


@lru_cache(None)
def _supported(device):
    try:
        triton_version = version("triton")
    except PackageNotFoundError:
        return False
    return (
        device.type == "cuda"
        and triton_version == "3.1.0"
        and torch.cuda.get_device_capability(device) == (7, 5)
        and torch.__version__.split("+", 1)[0] == "2.5.1"
    )


def enabled(name, device):
    return name not in _RETIRED and name in _REQUESTED and _supported(device)
