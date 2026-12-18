"""Selected convolution validation geometry and argument routing."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from validation import flop_cases, flop_runner


def dimensions(**changes: Any) -> dict[str, Any]:
    """Return a small selected convolution case with requested changes."""
    values = dict(batch=1, input_channels=1, output_channels=3, height=5, width=7,
                  kernel_height=3, kernel_width=3, padding=0, active_channels=1, bias=True)
    values.update(changes)
    return values


def payload(values: dict[str, Any]) -> dict[str, Any]:
    """Wrap dimensions in the direct case contract."""
    return dict(format_version=1, case="selected_convolution_channels", dimensions=values, repetitions=1)


def test_dimensions_accept_supported_geometry_and_reject_invalid_output(monkeypatch: Any, tmp_path: Path) -> None:
    """Validate output extents before reserving a directory or launching a worker."""
    for values in (dimensions(), dimensions(padding=2, kernel_width=5),
                   dimensions(height=3, width=3)):
        assert flop_cases.validate_direct_case(payload(values))["dimensions"] == values
    launched = []
    monkeypatch.setattr(flop_runner, "_run_worker", lambda *args: launched.append(args))
    for values in (dimensions(height=2), dimensions(width=1), dimensions(padding=-1),
                   dimensions(padding=True), dimensions(active_channels=4)):
        with pytest.raises(flop_cases.FlopValidationError):
            flop_cases.validate_direct_case(payload(values))
        output = tmp_path / "absent"
        with pytest.raises(flop_cases.FlopValidationError):
            flop_runner.run_flop_validation("selected_convolution_channels", dimensions=values,
                                            repetitions=1, output_root=output)
        assert not output.exists()
    assert not launched


def test_selected_convolution_output_geometry_and_native_arguments(monkeypatch: Any) -> None:
    """Host allocations and an operation double expose native argument routing."""
    calls = []
    def allocate(fn: Any) -> Any:
        def host(*args: Any, **kwargs: Any) -> Any:
            kwargs.pop("device", None)
            return fn(*args, **kwargs)
        return host
    host = SimpleNamespace(Generator=lambda **kwargs: torch.Generator(), int64=torch.int64,
                           int32=torch.int32, randn=allocate(torch.randn),
                           empty=allocate(torch.empty), zeros=allocate(torch.zeros),
                           arange=allocate(torch.arange), tensor=allocate(torch.tensor),
                           ops=SimpleNamespace(CAT=SimpleNamespace(
                               conv2d_selected_output_channel_backward_values=lambda *args: calls.append(args))))
    monkeypatch.setattr(flop_cases, "_torch_cuda", lambda: host)
    monkeypatch.setattr(flop_cases, "_load_registered_operations", lambda *args: ())
    monkeypatch.setattr(flop_cases, "_with_loaded_extensions", lambda state, loaded: state)
    values = dimensions(input_channels=2, output_channels=4, active_channels=2,
                        kernel_height=2, kernel_width=3, padding=2)
    body, state = flop_cases._make_cuda_body("selected_convolution_channels", values)
    assert state["x"].shape == (1, 2, 5, 7)
    assert state["grad"].shape == (1, 4, 8, 9)
    assert state["active_indices"][:26].tolist() == list(range(24)) + [48, 49]
    assert state["values_out"].numel() == 52
    assert int(state["active_count"]) == 26
    body(state)
    args = calls[0]
    assert args[4:17] == (52, 0, 48, 4, 2, 3, 1, 1, 2, 2, 1, 1, 1)
    assert args[17] is True
    assert args[18] is state["fatal_selector_status"]
    assert args[19] is state["fatal_estimator_status"]
    assert args[18] is not args[19]
    assert args[20] is state["values_out"]
    assert state["outputs"][-1].numel() == 26


def test_selected_convolution_flops_use_output_geometry() -> None:
    """Count arithmetic over output positions for each declared geometry."""
    for values, expected in ((dimensions(), 284), (dimensions(padding=2), 1196),
                             (dimensions(kernel_height=2, kernel_width=3, bias=False,
                                         active_channels=2), 480)):
        assert flop_cases._flops_for_case("selected_convolution_channels", values) == (expected, "custom")


@pytest.mark.cuda
@pytest.mark.parametrize("changes", [dict(padding=0), dict(padding=2),
                                   dict(kernel_height=2, kernel_width=3, bias=False),
                                   dict(padding=1)])
def test_real_selected_convolution_variable_geometry(changes: dict[str, Any]) -> None:
    """Check native numerical and trajectory evidence for variable geometry."""
    result = flop_cases.case_result(payload(dimensions(**changes)))
    assert result["pass"] is True
    assert result["numerical_check_passed"] is True
    assert result["trajectory_passed"] is True
