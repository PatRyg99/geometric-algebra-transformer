# Copyright (c) 2024 Qualcomm Technologies, Inc.
# All rights reserved.

import math
from contextlib import contextmanager
from contextvars import ContextVar

import torch

from gatr.utils import einsum
from gatr.utils.einsum import gatr_cache, gatr_einsum, gatr_einsum_with_path


@gatr_cache
def _compute_pin_equi_linear_basis(
    device=torch.device("cpu"), dtype=torch.float32, normalize=True
) -> torch.Tensor:
    """Constructs basis elements for Pin(3,0,1)-equivariant linear maps between multivectors.

    This function is cached.

    Parameters
    ----------
    device : torch.device
        Device
    dtype : torch.dtype
        Dtype
    normalize : bool
        Whether to normalize the basis elements

    Returns
    -------
    basis : torch.Tensor with shape (7, 16, 16)
        Basis elements for equivariant linear maps.
    """

    # We constructed these manually in a notebook, here hardcoded for convenience
    basis_elements = [
        [0],
        [1, 2, 3, 4],
        [5, 6, 7, 8, 9, 10],
        [11, 12, 13, 14],
        [15],
        [(1, 0)],
        [(5, 2), (6, 3), (7, 4)],
        [(11, 8), (12, 9), (13, 10)],
        [(15, 14)],
    ]
    basis = []

    for elements in basis_elements:
        w = torch.zeros((16, 16))
        for element in elements:
            try:
                i, j = element
                w[i, j] = 1.0
            except TypeError:
                w[element, element] = 1.0

        if normalize:
            w /= torch.linalg.norm(w)

        w = w.unsqueeze(0)
        basis.append(w)

    catted_basis = torch.cat(basis, dim=0)

    return catted_basis.to(device=device, dtype=dtype)


@gatr_cache
def _compute_reversal(device=torch.device("cpu"), dtype=torch.float32) -> torch.Tensor:
    """Constructs a matrix that computes multivector reversal.

    Parameters
    ----------
    device : torch.device
        Device
    dtype : torch.dtype
        Dtype

    Returns
    -------
    reversal_diag : torch.Tensor with shape (16,)
        The diagonal of the reversal matrix, consisting of +1 and -1 entries.
    """
    reversal_flat = torch.ones(16, device=device, dtype=dtype)
    reversal_flat[5:15] = -1
    return reversal_flat


@gatr_cache
def _compute_grade_involution(device=torch.device("cpu"), dtype=torch.float32) -> torch.Tensor:
    """Constructs a matrix that computes multivector grade involution.

    Parameters
    ----------
    device : torch.device
        Device
    dtype : torch.dtype
        Dtype

    Returns
    -------
    involution_diag : torch.Tensor with shape (16,)
        The diagonal of the involution matrix, consisting of +1 and -1 entries.
    """
    involution_flat = torch.ones(16, device=device, dtype=dtype)
    involution_flat[1:5] = -1
    involution_flat[11:15] = -1
    return involution_flat


NUM_PIN_LINEAR_BASIS_ELEMENTS = len(_compute_pin_equi_linear_basis())


_PREPARED_WEIGHTS = ContextVar("gatr_prepared_projection_weights", default=None)


def _supports_packed_projection(x: torch.Tensor, coeffs: torch.Tensor) -> bool:
    return (
        einsum._gatr_einsum_with_path is einsum._einsum_with_path
        and x.is_cuda
        and x.dtype == coeffs.dtype == torch.float32
        and not torch.is_autocast_enabled()
        and not torch.compiler.is_compiling()
        and not torch._C._are_functorch_transforms_active()
        and x.ndim >= 2
        and coeffs.ndim == 3
        and x.shape[-1] == 16
        and x.shape[-2] == coeffs.shape[1] > 1
        and coeffs.shape[0] > 0
        and coeffs.shape[-1] == NUM_PIN_LINEAR_BASIS_ELEMENTS
        and x.numel() != 0
    )


def _use_packed_projection(x: torch.Tensor, coeffs: torch.Tensor) -> bool:
    """Use the layout-preserving CUDA FP32 training path."""
    return torch.is_grad_enabled() and _supports_packed_projection(x, coeffs)


def _reference_packed_weight(coeffs: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    out_channels, in_channels, num_basis = coeffs.shape
    expanded = torch.bmm(
        coeffs.reshape(1, out_channels * in_channels, num_basis),
        basis.reshape(1, num_basis, 256),
    )
    # The reference einsum contracts over blade before input channel.
    return (
        expanded.reshape(out_channels, in_channels, 16, 16)
        .permute(3, 1, 0, 2)
        .reshape(1, 16 * in_channels, 16 * out_channels)
    )


def _project_with_packed_weight(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    inputs = x.transpose(-1, -2).reshape(1, math.prod(x.shape[:-2]), 16 * x.shape[-2])
    return torch.bmm(inputs, weight)


def _packed_projection(x: torch.Tensor, coeffs: torch.Tensor) -> torch.Tensor:
    """Return the owning BMM output before reshaping to the caller's token dimensions."""
    basis = _compute_pin_equi_linear_basis(x.device, x.dtype)
    weight = _reference_packed_weight(coeffs, basis)
    return _project_with_packed_weight(x, weight)


@contextmanager
def prepared_equi_linear(model: torch.nn.Module):
    """Prepack projections for repeated eager FP32 CUDA evaluation with fixed weights.

    Enter with an evaluation-mode model and use no-grad or inference mode for the calls.
    Parameters must stay fixed for the scope of this context. Standard in-place updates
    invalidate their entries through the parameter version counter. The packed matrices
    are local to the context and are released on exit.
    """
    from gatr.layers.linear import EquiLinear

    if model.training:
        raise ValueError("Call model.eval() before preparing its projections")
    matrices = {}
    with torch.inference_mode(False), torch.no_grad(), torch.autocast("cuda", enabled=False):
        for layer in model.modules():
            if not isinstance(layer, EquiLinear):
                continue
            weight = layer.weight
            if (
                not weight.is_cuda
                or weight.dtype != torch.float32
                or weight.shape[1] <= 1
                or weight.is_inference()
                or torch.backends.cuda.matmul.allow_tf32
            ):
                continue
            basis = _compute_pin_equi_linear_basis(weight.device, weight.dtype)
            matrices[id(weight)] = (
                weight,
                _reference_packed_weight(weight, basis),
                weight._version,
            )
    token = _PREPARED_WEIGHTS.set(matrices)
    try:
        yield
    finally:
        _PREPARED_WEIGHTS.reset(token)


def _prepared_projection(x: torch.Tensor, coeffs: torch.Tensor):
    if torch.is_grad_enabled() or torch.compiler.is_compiling():
        return None
    matrices = _PREPARED_WEIGHTS.get()
    if matrices is None:
        return None
    entry = matrices.get(id(coeffs))
    if (
        entry is None
        or coeffs._version != entry[2]
        or not _supports_packed_projection(x, coeffs)
        or entry[1].device != x.device
        or torch.backends.cuda.matmul.allow_tf32
    ):
        return None
    return _project_with_packed_weight(x, entry[1])


def equi_linear(x: torch.Tensor, coeffs: torch.Tensor) -> torch.Tensor:
    """Pin-equivariant linear map f(x) = sum_{a,j} coeffs_a W^a_ij x_j.

    The W^a are 9 pre-defined basis elements.

    Parameters
    ----------
    x : torch.Tensor with shape (..., in_channels, 16)
        Input multivector. Batch dimensions must be broadcastable between x and coeffs.
    coeffs : torch.Tensor with shape (out_channels, in_channels, 9)
        Coefficients for the 9 basis elements. Batch dimensions must be broadcastable between x and
        coeffs.

    Returns
    -------
    outputs : torch.Tensor with shape (..., 16)
        Result. Batch dimensions are result of broadcasting between x and coeffs.
    """
    if _use_packed_projection(x, coeffs):
        return _packed_projection(x, coeffs).reshape(*x.shape[:-2], coeffs.shape[0], 16)

    prepared = _prepared_projection(x, coeffs)
    if prepared is not None:
        return prepared.reshape(*x.shape[:-2], coeffs.shape[0], 16)

    basis = _compute_pin_equi_linear_basis(x.device, x.dtype)
    return gatr_einsum_with_path(
        "y x a, a i j, ... x j -> ... y i", coeffs, basis, x, path=[0, 1, 0, 1]
    )


def grade_project(x: torch.Tensor) -> torch.Tensor:
    """Projects an input tensor to the individual grades.

    The return value is a single tensor with a new grade dimension.

    NOTE: this primitive is not used widely in our architectures.

    Parameters
    ----------
    x : torch.Tensor with shape (..., 16)
        Input multivector.

    Returns
    -------
    outputs : torch.Tensor with shape (..., 5, 16)
        Output multivector. The second-to-last dimension indexes the grades.
    """

    # Select kernel on correct device
    basis = _compute_pin_equi_linear_basis(x.device, x.dtype, False)

    # First five basis elements are grade projections
    basis = basis[:5]

    # Project to grades
    projections = gatr_einsum("g i j, ... j -> ... g i", basis, x)

    return projections


def reverse(x: torch.Tensor) -> torch.Tensor:
    """Computes the reversal of a multivector.

    The reversal has the same scalar, vector, and pseudoscalar components, but flips sign in the
    bivector and trivector components.

    Parameters
    ----------
    x : torch.Tensor with shape (..., 16)
        Input multivector.

    Returns
    -------
    outputs : torch.Tensor with shape (..., 16)
        Output multivector.
    """
    return _compute_reversal(x.device, x.dtype) * x


def grade_involute(x: torch.Tensor) -> torch.Tensor:
    """Computes the grade involution of a multivector.

    The reversal has the same scalar, bivector, and pseudoscalar components, but flips sign in the
    vector and trivector components.

    Parameters
    ----------
    x : torch.Tensor with shape (..., 16)
        Input multivector.

    Returns
    -------
    outputs : torch.Tensor with shape (..., 16)
        Output multivector.
    """

    return _compute_grade_involution(x.device, x.dtype) * x
