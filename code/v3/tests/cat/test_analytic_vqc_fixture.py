"""Direct tests for the non-paper analytic VQC diagnostic fixture."""

from __future__ import annotations


import pytest
import torch

from cat.common import CATConfigurationError
from cat.quantum_vqc_252 import VQCModel, _AnalyticVQCCircuitBackend


def test_analytic_vqc_matches_hand_formula_and_batches() -> None:
    backend = _AnalyticVQCCircuitBackend()
    theta = torch.tensor([0.2, -0.4, 0.8], dtype=torch.float64, requires_grad=True)
    inputs = torch.tensor([[1.0, 0.5], [-1.0, 2.0]], dtype=torch.float64)
    result = backend.probability(inputs, theta)
    expected = torch.sin(
        (theta[0] + theta[1] * inputs[:, 0] + theta[2] * inputs[:, 1]) / 2.0
    ).square()
    torch.testing.assert_close(result, expected)
    assert result.shape == (2,)


def test_analytic_vqc_gradient_matches_finite_difference() -> None:
    model = VQCModel(root_seed=7)
    inputs = torch.tensor([0.25, -0.5], dtype=torch.float64)
    value = model(inputs)
    gradient = torch.autograd.grad(value, model.parameters_flat)[0]
    epsilon = 1.0e-6
    finite = []
    with torch.no_grad():
        original = model.parameters_flat.detach().clone()
        for index in range(3):
            model.parameters_flat.copy_(original)
            model.parameters_flat[index] += epsilon
            plus = float(model(inputs))
            model.parameters_flat.copy_(original)
            model.parameters_flat[index] -= epsilon
            minus = float(model(inputs))
            finite.append((plus - minus) / (2.0 * epsilon))
        model.parameters_flat.copy_(original)
    torch.testing.assert_close(gradient, torch.tensor(finite, dtype=torch.float64), rtol=1e-5, atol=1e-7)


def test_analytic_vqc_initialisation_and_parameter_order_are_deterministic() -> None:
    first = VQCModel(root_seed=11)
    second = VQCModel(root_seed=11)
    third = VQCModel(root_seed=12)
    torch.testing.assert_close(first.flat_parameters(), second.flat_parameters())
    assert not torch.equal(first.flat_parameters(), third.flat_parameters())
    assert first.flat_parameters().shape == (3,)


def test_analytic_vqc_rejects_non_fixture_shapes_and_dtypes() -> None:
    backend = _AnalyticVQCCircuitBackend()
    theta = torch.zeros(3, dtype=torch.float64)
    with pytest.raises(CATConfigurationError, match="final shape dimension 2"):
        backend.probability(torch.zeros(3, dtype=torch.float64), theta)
    with pytest.raises(CATConfigurationError, match=r"shape \(3,\)"):
        backend.probability(torch.zeros(2, dtype=torch.float64), torch.zeros(4, dtype=torch.float64))
    with pytest.raises(CATConfigurationError, match="dtypes must match"):
        backend.probability(torch.zeros(2, dtype=torch.float32), theta)
