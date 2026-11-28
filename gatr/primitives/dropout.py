# Copyright (c) 2023 Qualcomm Technologies, Inc.
# All rights reserved.
import torch

from gatr.primitives.linear import grade_project


def _grade_dropout_native(x: torch.Tensor, p: float, training: bool = True) -> torch.Tensor:
    """Multivector dropout, dropping out grades independently.

    Parameters
    ----------
    x : torch.Tensor with shape (..., 16)
        Input data.
    p : float
        Dropout probability (assumed the same for each grade).
    training : bool
        Switches between train-time and test-time behaviour.

    Returns
    -------
    outputs : torch.Tensor with shape (..., 16)
        Inputs with dropout applied.
    """

    # Project to grades
    x = grade_project(x)

    # Apply standard 1D dropout
    # For whatever reason, that only works with a single batch dimension, so let's reshape a bit
    h = x.view(-1, 5, 16)
    h = torch.nn.functional.dropout1d(h, p=p, training=training, inplace=False)
    h = h.view(x.shape)

    # Combine grades again
    h = torch.sum(h, dim=-2)

    return h


# Register before tracing, so the optional path also supports a cold full graph.
_inactive_grade = None
if hasattr(torch.library, "custom_op"):
    try:
        from ._inactive_grade import inactive_grade as _inactive_grade
    except ImportError:
        pass  # Triton is optional for native-only installations.


def grade_dropout(x: torch.Tensor, p: float, training: bool = True) -> torch.Tensor:
    """Drop grades independently, with an optional fused inactive projection."""
    from gatr.utils import fused_cuda

    if (
        _inactive_grade is not None
        and "inactive_grade" in fused_cuda._REQUESTED
        and isinstance(p, (float, int))
        and 0 <= p <= 1
        and (not training or p == 0)
        and x.is_cuda
        and x.shape[-1] == 16
        and x.numel() > 0
        and x.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and not torch.is_autocast_enabled("cuda")
    ):
        if not torch.compiler.is_compiling() and torch._C._are_functorch_transforms_active():
            return _grade_dropout_native(x, p, training)
        return _inactive_grade(x)
    return _grade_dropout_native(x, p, training)
