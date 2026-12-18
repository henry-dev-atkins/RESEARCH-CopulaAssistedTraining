"""Small analytic VQC diagnostic fixture."""

from __future__ import annotations

import math

import torch
from torch import nn

from cat.common import CATConfigurationError, derive_seed


class VQCModel(nn.Module):
    """Three-parameter CPU analytic diagnostic fixture.

    This deliberately small model exists only for deterministic diagnostic and
    gradient tests.  It is not a statevector simulator, has no shot semantics,
    and cannot satisfy either paper VQC protocol card.
    """

    def __init__(
        self,
        *,
        root_seed: int = 0,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        """Initialise the VQCModel from the supplied arguments."""
        super().__init__()
        if dtype not in {torch.float32, torch.float64}:
            raise CATConfigurationError("analytic VQC dtype must be float32 or float64")
        generator = torch.Generator(device="cpu")
        if type(root_seed) is not int or root_seed < 0:
            raise CATConfigurationError("analytic VQC root_seed must be a non-negative integer")
        generator.manual_seed(derive_seed(root_seed, "analytic_vqc_initialisation", 0))
        self.parameters_flat = nn.Parameter(
            torch.empty(3, device="cpu", dtype=dtype).uniform_(
                -math.pi,
                math.pi,
                generator=generator,
            )
        )
        self._backend = _AnalyticVQCCircuitBackend()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Evaluate the diagnostic circuit fixture."""

        return self._backend.probability(inputs, self.parameters_flat)

    def flat_parameters(self) -> torch.Tensor:
        """Return the exact three-value diagnostic parameter order."""

        return self.parameters_flat


class _AnalyticVQCCircuitBackend:
    """Analytic test backend that cannot satisfy a paper VQC TOML."""

    def probability(self, inputs: torch.Tensor, parameters: torch.Tensor) -> torch.Tensor:
        """Return ``sin²((theta0 + theta1*x0 + theta2*x1)/2)``.

        The operation is intentionally ordinary differentiable PyTorch algebra.
        It accepts one feature pair or a batch whose final dimension is two.
        """

        if not isinstance(inputs, torch.Tensor) or not isinstance(parameters, torch.Tensor):
            raise CATConfigurationError("analytic VQC inputs and parameters must be tensors")
        if inputs.device.type != "cpu" or parameters.device.type != "cpu":
            raise CATConfigurationError("analytic VQC is a CPU-only diagnostic fixture")
        if not inputs.dtype.is_floating_point or not parameters.dtype.is_floating_point:
            raise CATConfigurationError("analytic VQC inputs and parameters must be floating point")
        if inputs.ndim < 1 or inputs.shape[-1] != 2:
            raise CATConfigurationError("analytic VQC inputs must have final shape dimension 2")
        if tuple(parameters.shape) != (3,):
            raise CATConfigurationError("analytic VQC parameter vector must have shape (3,)")
        if inputs.dtype != parameters.dtype:
            raise CATConfigurationError("analytic VQC input and parameter dtypes must match")
        if not bool(torch.isfinite(inputs).all()) or not bool(torch.isfinite(parameters).all()):
            raise CATConfigurationError("analytic VQC inputs and parameters must be finite")
        phase = parameters[0] + parameters[1] * inputs[..., 0] + parameters[2] * inputs[..., 1]
        return torch.sin(phase * 0.5).square()
__all__ = ["VQCModel"]
