"""Device contracts for the prepared graph numerical guard."""

import pytest
import torch

from cat.kernels.build import ensure_lowrank_extension_loaded
from diagnostics import graph_scaling as graph

pytestmark = pytest.mark.cuda


@pytest.fixture
def guard() -> object:
    """Load the prepared extension and return the graph guard operation."""
    ensure_lowrank_extension_loaded()
    return torch.ops.graph_diagnostic.guarded_update


def _state(size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate candidate storage and initial failure and completion scalars."""
    return (
            torch.empty(size, device="cuda", dtype=torch.float32),
            torch.zeros((), device="cuda", dtype=torch.int32),
            torch.full((), -1, device="cuda", dtype=torch.int32),
            torch.full((), -1, device="cuda", dtype=torch.int32),
            )


@pytest.mark.parametrize("failure", ["loss", "gradient", "discarded_gradient", "candidate"])
def test_device_failure_latches_and_suppresses_queued_updates(guard: object, failure: str) -> None:
    """A bad step and its queued successor leave the last successful state intact."""
    first = torch.tensor([1.0, 2.0], device="cuda")
    discarded = torch.tensor([3.0, 4.0], device="cuda")
    parameters = [first, discarded]
    good_loss = torch.tensor(1.0, device="cuda")
    good_gradients = [torch.tensor([0.5, 0.25], device="cuda"), torch.ones(2, device="cuda")]
    candidate, status, failed_step, completed_step = _state(4)
    guard(good_loss, parameters, good_gradients, [1, 0], candidate, status, failed_step, completed_step, 0, 1.0)
    expected = first.clone()
    loss = torch.tensor(float("nan") if failure == "loss" else 1.0, device="cuda")
    gradients = [torch.ones(2, device="cuda"), torch.ones(2, device="cuda")]
    if failure == "gradient":
        gradients[0][0] = float("nan")
    elif failure == "discarded_gradient":
        gradients[1][0] = float("nan")
    elif failure == "candidate":
        gradients[0][0] = -torch.finfo(torch.float32).max
        first[0] = torch.finfo(torch.float32).max
        expected = first.clone()
    guard(loss, parameters, gradients, [1, 0], candidate, status, failed_step, completed_step, 1, 1.0)
    guard(good_loss, parameters, good_gradients, [1, 0], candidate, status, failed_step, completed_step, 2, 1.0)
    torch.cuda.current_stream().synchronize()
    assert status.item() != 0
    assert failed_step.item() == 1
    assert completed_step.item() == 0
    assert torch.equal(first, expected)
    assert torch.equal(discarded, torch.tensor([3.0, 4.0], device="cuda"))


def test_device_update_matches_separate_fp32_multiply_and_subtract(guard: object) -> None:
    """The selected update matches PyTorch's two separately rounded operations."""
    parameter = torch.tensor([1.0000001, -10.125, 0.03125], device="cuda")
    gradient = torch.tensor([0.33333334, -0.12345679, 100.25], device="cuda")
    expected = parameter.clone() - (0.01 * gradient)
    candidate, status, failed_step, completed_step = _state(parameter.numel())
    guard(torch.tensor(1.0, device="cuda"), [parameter], [gradient], [1],
          candidate, status, failed_step, completed_step, 0, 0.01)
    torch.cuda.current_stream().synchronize()
    assert status.item() == 0
    assert completed_step.item() == 0
    assert torch.equal(parameter.view(torch.int32), expected.view(torch.int32))


def test_device_update_rejects_overlapping_candidate_storage(guard: object) -> None:
    """Scratch storage cannot overlap a parameter that may be committed."""
    parameter = torch.ones(2, device="cuda")
    _, status, failed_step, completed_step = _state(2)
    with pytest.raises(RuntimeError, match="overlap|single memory location"):
        guard(torch.tensor(1.0, device="cuda"), [parameter], [torch.ones_like(parameter)], [1],
              parameter, status, failed_step, completed_step, 0, 0.01)


@pytest.mark.parametrize("algorithm,expert", [
        ("full_backward", 0), ("mask_after_backward", 15), ("graph_closed", 0),
        ])
def test_real_graph_route_rejects_nonfinite_executed_gradient(
        guard: object, algorithm: str, expert: int) -> None:
    """Each real route rejects a bad first gradient before any model mutation."""
    model = graph._SixteenExpertModel().to("cuda")
    parameters = tuple(model.parameters())
    before = [parameter.detach().clone() for parameter in parameters]
    model.experts[expert].in_proj.weight.register_hook(lambda gradient: torch.full_like(gradient, float("nan")))
    snapshots = graph._GraphSnapshots(parameters, steps=1, device="cuda")
    device_guard = graph._GraphGuard(parameters)
    inputs = torch.randn((2, 64), device="cuda")
    targets = torch.randn((2, 64), device="cuda")
    selected = (0, 1)
    if algorithm == "graph_closed":
        graph._selected_step(model, inputs, targets, selected, snapshots=snapshots, guard=device_guard)
    else:
        updated = tuple(range(16)) if algorithm == "full_backward" else selected
        graph._dense_step(model, inputs, targets, update_experts=updated,
                          selected_experts=selected, snapshots=snapshots, guard=device_guard)
    torch.cuda.current_stream().synchronize()
    completed, failed, reason = graph._read_graph_guard(device_guard)
    assert (completed, failed, reason) == (-1, 0, "non-finite gradient")
    assert all(torch.equal(parameter, original) for parameter, original in zip(parameters, before))


@pytest.mark.parametrize("invalid", ["dtype", "size", "selection", "gradient_shape"])
def test_device_update_rejects_invalid_operands(guard: object, invalid: str) -> None:
    """Invalid operand metadata fails before the guard launches kernels."""
    parameter = torch.ones(2, device="cuda")
    gradient = torch.ones_like(parameter)
    candidate, status, failed_step, completed_step = _state(2)
    selected = [1]
    if invalid == "dtype":
        gradient = gradient.to(torch.float64)
    elif invalid == "size":
        candidate = candidate[:1]
    elif invalid == "selection":
        selected = [2]
    elif invalid == "gradient_shape":
        gradient = gradient[:1]
    with pytest.raises(RuntimeError):
        guard(torch.tensor(1.0, device="cuda"), [parameter], [gradient], selected,
              candidate, status, failed_step, completed_step, 0, 0.01)
    torch.cuda.current_stream().synchronize()
    assert torch.equal(parameter, torch.ones_like(parameter))
    assert status.item() == 0
    assert completed_step.item() == -1
