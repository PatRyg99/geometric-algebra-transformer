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
_HOPPER_EXPERIMENT = os.environ.get("GATR_COMPENSATED_EXPERIMENTAL_HOPPER", "0") == "1"
_AMPERE_EXPERIMENT = os.environ.get("GATR_COMPENSATED_EXPERIMENTAL_AMPERE", "0") == "1"
_PORTABLE_EXPERIMENT = os.environ.get("GATR_PORTABLE_RUNTIME_EXPERIMENT", "0") == "1"
_HOPPER_PORTABLE = frozenset(
    (
        "mlp_graph",
        "views",
        "norm_fused",
        "select",
        "attention_strides",
        "pack_shared_heads",
        "attention_graph",
        "attention",
        "active_grade",
    )
)


_HOPPER_GRAPH_PGA = frozenset(("mlp_graph_sparse", "pga_native_order", "pga_native_order_eager"))
_HOPPER_OWNED_PGA = frozenset(("gp_backward", "join_backward", "pga_guarded_forward"))
_PORTABLE_OWNED_BACKWARD = frozenset(
    ("mlp_graph_sparse", "pga_native_order", "gp_backward", "join_backward")
)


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


@lru_cache(None)
def _portable_hopper_supported(device):
    """Native algebra replay and portable layout kernels, under the SM90 opt-in.

    This gate does not enable the SM75 PGA kernels or reduction specializations.
    """
    try:
        return (
            (_HOPPER_EXPERIMENT or _PORTABLE_EXPERIMENT)
            and device.type == "cuda"
            and torch.__version__.split("+", 1)[0] == "2.5.1"
            and version("triton") == "3.1.0"
            and torch.cuda.get_device_capability(device) == (9, 0)
        )
    except PackageNotFoundError:
        return False


@lru_cache(None)
def _portable_cuda_supported(device):
    """Opt-in portable replay/layout kernels; arithmetic-specific gates stay separate.

    SM86/89 have scoped FP32 training qualification; see the portable PGA report.
    SM80 remains experimental. Arithmetic-specific ownership gates apply below.
    """
    if _portable_hopper_supported(device):
        return True
    try:
        return (
            (_AMPERE_EXPERIMENT or _PORTABLE_EXPERIMENT)
            and device.type == "cuda"
            and torch.__version__.split("+", 1)[0] == "2.5.1"
            and version("triton") == "3.1.0"
            and torch.cuda.get_device_capability(device) in ((8, 0), (8, 6), (8, 9))
        )
    except PackageNotFoundError:
        return False


def enabled(name, device):
    if (
        name in _PORTABLE_OWNED_BACKWARD
        and name in _REQUESTED
        and _portable_cuda_supported(device)
        and not _portable_hopper_supported(device)
    ):
        if name == "mlp_graph_sparse":
            return True
        from ._graph_algebra import _OWNER

        return _OWNER.get() is not None
    if name in _HOPPER_OWNED_PGA and name in _REQUESTED and _portable_hopper_supported(device):
        from ._graph_algebra import _OWNER

        return _OWNER.get() is not None
    return (
        name not in _RETIRED
        and name in _REQUESTED
        and (
            _supported(device)
            or (
                (name in _HOPPER_PORTABLE and _portable_cuda_supported(device))
                or (name in _HOPPER_GRAPH_PGA and _portable_hopper_supported(device))
            )
        )
    )
