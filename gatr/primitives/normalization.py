# Copyright (c) 2023 Qualcomm Technologies, Inc.
# All rights reserved.
import torch

from gatr.primitives.invariants import inner_product
from gatr.utils.fused_cuda import enabled as fused_cuda_enabled
from gatr.utils.misc import minimum_autocast_precision


@minimum_autocast_precision(torch.float32)
def equi_layer_norm(
    x: torch.Tensor, channel_dim: int = -2, gain: float = 1.0, epsilon: float = 0.01
) -> torch.Tensor:
    """Equivariant LayerNorm for multivectors.

    Rescales input such that `mean_channels |inputs|^2 = 1`, where the norm is the GA norm and the
    mean goes over the channel dimensions.

    Using a factor `gain > 1` makes up for the fact that the GP norm overestimates the actual
    standard deviation of the input data.

    Parameters
    ----------
    x : torch.Tensor with shape `(batch_dim, *channel_dims, 16)`
        Input multivectors.
    channel_dim : int
        Channel dimension index. Defaults to the second-last entry (last are the multivector
        components).
    gain : float
        Target output scale.
    epsilon : float
        Small numerical factor to avoid instabilities. By default, we use a reasonably large number
        to balance issues that arise from some multivector components not contributing to the norm.

    Returns
    -------
    outputs : torch.Tensor with shape `(batch_dim, *channel_dims, 16)`
        Normalized inputs.
    """

    if (
        x.is_cuda
        and x.dtype == torch.float32
        and x.ndim >= 2
        and x.shape[-1] == 16
        and 0 < x.shape[-2] <= 128
        and x.numel()
        and channel_dim in (-2, x.ndim - 2)
        and type(gain) in (float, int)
        and type(epsilon) in (float, int)
        and not torch.is_autocast_enabled()
        and not torch.compiler.is_compiling()
        and not torch._C._are_functorch_transforms_active()
        and fused_cuda_enabled("norm_fused", x.device)
    ):
        from ._triton_norm import FusedNorm

        return FusedNorm.apply(x.contiguous(), float(gain), float(epsilon))

    # Compute mean_channels |inputs|^2
    squared_norms = inner_product(x, x)
    squared_norms = torch.mean(squared_norms, dim=channel_dim, keepdim=True)

    # Insure against low-norm tensors (which can arise even when `x.var(dim=-1)` is high b/c some
    # entries don't contribute to the inner product / GP norm!)
    squared_norms = torch.clamp(squared_norms, epsilon)

    # Rescale inputs
    if (
        not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and not torch._C._are_functorch_transforms_active()
        and type(gain) is float
        and gain == 1.0
        and x.is_contiguous()
        and x.dtype == torch.float32
        and fused_cuda_enabled("norm", x.device)
    ):
        return x / torch.sqrt(squared_norms)
    return gain * x / torch.sqrt(squared_norms)
