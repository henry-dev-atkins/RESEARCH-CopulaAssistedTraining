"""CPU checks for missing gradients in graph diagnostic steps."""

import json
import importlib.util
import tomllib
from pathlib import Path

import pytest
import torch

from diagnostics import graph_scaling as graph

_spec = importlib.util.spec_from_file_location("graph_scaling_test_helpers", Path(__file__).with_name("test_graph_scaling.py"))
_helpers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_helpers)
FIXTURE_ROOT = _helpers.FIXTURE_ROOT
_dump_fixture = _helpers._dump_fixture
graph_host_boundaries = _helpers.graph_host_boundaries
graph_host_forbidden_boundaries = _helpers.graph_host_forbidden_boundaries


class Event:
    """Stand in for an event while exercising host step control flow."""

    def record(self) -> None:
        """Accept a section boundary."""


def run_step(model: graph._SixteenExpertModel, route: str, snapshots: graph._GraphSnapshots,
             guard: object | None = None) -> None:
    """Run one graph route on host tensors with real autograd."""
    inputs = torch.randn(2, 64)
    targets = torch.randn(2, 64)
    selected = (0, 1)
    if route == "graph_closed":
        graph._selected_step(model, inputs, targets, selected, snapshots=snapshots, guard=guard)
    else:
        updated = tuple(range(16)) if route == "full_backward" else selected
        graph._dense_step(model, inputs, targets, update_experts=updated,
                          selected_experts=selected, snapshots=snapshots, guard=guard)


class HostGuard:
    """Apply the test update without requiring the CUDA-only native operator."""

    def apply(self, model: graph._SixteenExpertModel, loss: torch.Tensor,
              update_experts: set[int], step: int) -> None:
        """Apply the same parameter update shape used by the host control-flow test."""
        del loss, step
        for expert_id, expert in enumerate(model.experts):
            if expert_id in update_experts:
                for parameter in expert.parameters():
                    if parameter.grad is not None:
                        parameter.data.sub_(graph._LEARNING_RATE * parameter.grad)


@pytest.mark.parametrize("route,expert,name", [
    ("full_backward", 0, "in_proj.weight"),
    ("full_backward", 15, "out_proj.bias"),
    ("mask_after_backward", 15, "out_proj.bias"),
    ("graph_closed", 0, "in_proj.weight"),
    ("graph_closed", 1, "out_proj.bias"),
])
@pytest.mark.usefixtures("graph_host_forbidden_boundaries")
def test_missing_executed_gradient_fails_before_update_and_snapshots(
        monkeypatch: pytest.MonkeyPatch, route: str, expert: int, name: str) -> None:
    """A missing executed gradient leaves parameters and remaining gradients intact."""
    monkeypatch.setattr(torch.cuda, "Event", lambda **_kwargs: Event())
    model = graph._SixteenExpertModel()
    parameters = tuple(model.parameters())
    before = [parameter.detach().clone() for parameter in parameters]
    snapshots = graph._GraphSnapshots(parameters, steps=1, device="cpu")
    for slot in snapshots.parameters:
        slot.fill_(123)
    original = torch.Tensor.backward
    saved = []

    def backward(tensor: torch.Tensor, *args: object, **kwargs: object) -> None:
        original(tensor, *args, **kwargs)
        dict(model.experts[expert].named_parameters())[name].grad = None
        saved.extend(None if p.grad is None else p.grad.clone() for p in parameters)

    monkeypatch.setattr(torch.Tensor, "backward", backward)
    with pytest.raises(RuntimeError, match=rf"expert {expert}.*{name.replace('.', '[.]')}"):
        run_step(model, route, snapshots)
    assert all(torch.equal(p, value) for p, value in zip(parameters, before))
    assert all((p.grad is None if value is None else torch.equal(p.grad, value))
               for p, value in zip(parameters, saved))
    assert not any(snapshots.gradient_present[0])
    assert all(torch.all(slot == 123) for slot in snapshots.parameters)


@pytest.mark.parametrize("route", ["full_backward", "mask_after_backward", "graph_closed"])
def test_successful_step_records_executed_gradient_presence(monkeypatch: pytest.MonkeyPatch, route: str) -> None:
    """Snapshots retain the true executed graph's gradient-presence flags."""
    monkeypatch.setattr(torch.cuda, "Event", lambda **_kwargs: Event())
    model = graph._SixteenExpertModel()
    parameters = tuple(model.parameters())
    snapshots = graph._GraphSnapshots(parameters, steps=1, device="cpu")
    run_step(model, route, snapshots, HostGuard())
    expected = [route != "graph_closed" or index < 8 for index in range(len(parameters))]
    assert snapshots.gradient_present[0] == expected


@pytest.mark.parametrize("failed_step,fail_join", [(0, False), (1, False), (1, True)])
def test_worker_missing_gradient_preserves_joined_prefix(
        graph_host_boundaries: tuple[object, dict[str, object], Path],
        monkeypatch: pytest.MonkeyPatch, failed_step: int, fail_join: bool) -> None:
    """A worker failure publishes only steps confirmed by the final host join."""
    _, state, result_dir = graph_host_boundaries
    state["fail_join"] = fail_join
    resolved = result_dir / "resolved.toml"
    document = tomllib.loads((FIXTURE_ROOT / "graph_closed.toml").read_text(encoding="utf-8"))
    document["graph_scaling"].update(steps=2, batch_size=2)
    resolved.write_text(_dump_fixture(document), encoding="utf-8")
    monkeypatch.setattr(graph, "_require_cuda", lambda: None)
    original_step = graph._selected_step
    original_backward = torch.Tensor.backward
    count = 0

    def step(model: graph._SixteenExpertModel, inputs: torch.Tensor, targets: torch.Tensor,
             selected: tuple[int, ...], **kwargs: object) -> object:
        nonlocal count
        current = count
        count += 1
        def backward(tensor: torch.Tensor, *args: object, **inner_kwargs: object) -> None:
            original_backward(tensor, *args, **inner_kwargs)
            if current == failed_step:
                model.experts[selected[0]].in_proj.weight.grad = None
        monkeypatch.setattr(torch.Tensor, "backward", backward)
        return original_step(model, inputs, targets, selected, **kwargs)

    monkeypatch.setattr(graph, "_selected_step", step)
    with pytest.raises(RuntimeError):
        graph._run_graph_scaling_worker(resolved_path=resolved, result_dir=result_dir,
                expected_resolved_sha256=graph._sha256_file(resolved), source_config="configs/graph.toml")
    calls = state["events"]
    assert state["joins"] == 2
    rows_path = result_dir / "steps.jsonl"
    rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines()] if rows_path.exists() else []
    assert [row["step"] for row in rows] == ([] if fail_join or failed_step == 0 else [0])
    if rows:
        assert calls.index(("join", 2)) < calls.index(("persist",))
    status = json.loads((result_dir / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "failed"
    assert status["failure_stage"] == "training"
    assert status["completed_global_step"] == (-1 if fail_join or failed_step == 0 else 0)
