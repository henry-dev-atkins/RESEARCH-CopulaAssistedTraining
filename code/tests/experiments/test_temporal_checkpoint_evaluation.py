"""Temporal epoch evidence follows the saved checkpoint boundary."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import pytest
import torch

from experiments.training import run_training
from tests.experiments.test_training_sections import (
    _Workload,
    _recorder,
    _snapshot_entry,
    _temporal_config,
    _terminal_metadata,
)


def _run_temporal_case(root: Path, *, row_defect: str | None = None,
                       events: list[str] | None = None) -> tuple[list[str], torch.nn.Module]:
    """Run two CPU-only epochs with separately saved states and controlled checkpoint rows."""

    (root / "resolved.toml").write_text('schema_version = "1.0"\n', encoding="utf-8")
    workload = _Workload(planned_steps=4)
    workload.train_loader = [object(), object()]
    workload.model = torch.nn.Linear(1, 1, bias=False)
    recorder = _recorder(root, event_capacity=4, config=_temporal_config())
    events = events if events is not None else []
    previous_update = workload.apply_update
    previous_end = recorder.end_trajectory
    previous_record = recorder.record_snapshot_completion
    previous_boundary = recorder.snapshot_boundary
    previous_materialize = recorder.materialize_temporal_losses
    materialized = False

    def materialize(start: int, end: int) -> list[float]:
        """Mark the loss boundary while retaining the real recorder evidence."""

        nonlocal materialized
        losses = previous_materialize(start, end)
        materialized = True
        return losses

    def boundary() -> float:
        """Separate the epoch clock from the indexed snapshot clock."""

        if recorder._ended:
            return previous_boundary()
        return 0.125 if materialized else 0.05

    def update(selection: Any, exact: Any, estimate: Any, *, step: int) -> Any:
        """Assign a distinct model state to each completed epoch."""

        with torch.no_grad():
            workload.model.weight.fill_(step + 1)
        events.append(f"step:{step}")
        return previous_update(selection, exact, estimate, step=step)

    def snapshot_writer(*, result_dir: Path, global_step: int, epoch: str,
                        resolved_toml_sha256: str, cumulative_training_wall_time_seconds: float) -> dict:
        """Save the current model value and a normal indexed snapshot entry."""

        del resolved_toml_sha256, cumulative_training_wall_time_seconds
        events.append(f"snapshot:{epoch}")
        value = str(float(workload.model.weight.detach().item())).encode("ascii")
        return _snapshot_entry(result_dir, f"{epoch}.pt", value,
                               snapshot_epoch=int(epoch.removeprefix("epoch_")),
                               completed_optimizer_steps=global_step)

    def record_snapshot(*args: Any, **kwargs: Any) -> None:
        """Record real completion evidence before marking the test event."""

        previous_record(*args, **kwargs)
        events.append(f"snapshot_recorded:{kwargs['checkpoint_id']}")

    def end_trajectory(*, outcome: str) -> None:
        """Record completion of the measured trajectory."""

        previous_end(outcome=outcome)
        events.append(f"end:{outcome}")

    def evaluate_live() -> dict[str, float]:
        """Record live-model validation for the ordering assertion."""

        events.append("live_evaluation")
        return {"validation_accuracy": 0.75, "validation_cross_entropy": 0.25}

    def evaluate_checkpoints(**kwargs: Any) -> dict[str, Any]:
        """Read indexed saved states in order and return real validator inputs."""

        assert recorder._ended, "checkpoint evaluation occurred before trajectory closure"
        assert kwargs["completed_steps"] == 4
        events.append("checkpoint_evaluation")
        index = json.loads((root / "snapshots" / "index.json").read_text(encoding="utf-8"))
        rows = []
        original = {name: value.detach().clone() for name, value in workload.model.state_dict().items()}
        original_mode = workload.model.training
        try:
            for item in index["snapshots"]:
                value = float((root / item["path"]).read_text(encoding="ascii"))
                workload.model.load_state_dict({"weight": torch.tensor([[value]])})
                workload.model.eval()
                events.append(f"evaluated:{value}")
                if row_defect == "failure":
                    raise RuntimeError("checkpoint evaluation failed")
                rows.append({
                    "completed_global_step": item["completed_global_step"],
                    "checkpoint_id": item["checkpoint_id"],
                    "path": item["path"],
                    "sha256": item["sha256"],
                    "cumulative_training_wall_time_seconds_at_checkpoint": item[
                        "cumulative_training_wall_time_seconds_at_checkpoint"],
                    "checkpoint_validation_accuracy": 0.75,
                    "checkpoint_validation_cross_entropy": value,
                })
        finally:
            workload.model.load_state_dict(original)
            workload.model.train(original_mode)
            events.append(f"restored:{float(workload.model.weight.detach().item())}:{workload.model.training}")
        if row_defect == "missing":
            rows.pop()
        elif row_defect == "duplicate":
            rows.append(dict(rows[-1]))
        elif row_defect == "extra":
            rows.append({**rows[-1], "checkpoint_id": "extra"})
        elif row_defect == "mismatch":
            rows[0]["sha256"] = "0" * 64
        return {"_checkpoint_metric_rows": rows}

    workload.apply_update = update
    workload.evaluator = evaluate_live
    workload.evaluate_after_training_range = evaluate_checkpoints
    recorder.end_trajectory = end_trajectory
    recorder.record_snapshot_completion = record_snapshot
    recorder.materialize_temporal_losses = materialize
    recorder.snapshot_boundary = boundary
    run_training(
        workload=workload, batches=[10, 20, 30, 40], recorder=recorder,
        terminal_metadata=_terminal_metadata(), planned_steps=4,
        snapshot_after_steps={2: "epoch_1", 4: "epoch_2"}, snapshot_writer=snapshot_writer,
    )
    return events, workload.model


def test_temporal_checkpoint_evaluation_follows_snapshot_and_range(tmp_path: Path) -> None:
    """Keep epoch state, indexed timing and resource prefixes paired after closure."""

    events, model = _run_temporal_case(tmp_path)
    assert events == ["step:0", "step:1", "snapshot:epoch_1", "snapshot_recorded:epoch_1",
                      "step:2", "step:3", "end:completed", "snapshot:epoch_2",
                      "snapshot_recorded:epoch_2", "live_evaluation", "checkpoint_evaluation", "evaluated:2.0",
                      "evaluated:4.0", "restored:4.0:True"]
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    epochs = [row for row in rows if "completed_epoch" in row]
    index = json.loads((tmp_path / "snapshots" / "index.json").read_text())["snapshots"]
    assert [row["completed_global_step"] for row in epochs] == [2, 4]
    assert [row["train_loss"] for row in epochs] == [0.5, 2.5]
    assert [row["checkpoint_validation_cross_entropy"] for row in epochs] == [2.0, 4.0]
    assert [row["cumulative_training_gpu_time_ms_at_checkpoint"] for row in epochs] == [None, None]
    assert [row["cumulative_training_wall_time_seconds_at_checkpoint"] for row in epochs] == [
        row["cumulative_training_wall_time_seconds_at_checkpoint"] for row in index]
    assert index[0]["cumulative_training_wall_time_seconds_at_checkpoint"] == 0.125
    assert float(model.weight.detach().item()) == 4.0


def test_partial_vision_evaluates_live_weights_and_restores_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The final live model differs from its last completed-epoch snapshot."""

    from dataclasses import replace
    from experiments.config import load_and_validate_config
    from experiments.workloads import mnist

    (tmp_path / "resolved.toml").write_text('schema_version = "1.0"\n', encoding="utf-8")
    source = Path("configs/diagnostics/temporal_fill/linear_mnist/ema/seed0/experiment.toml")
    original = load_and_validate_config(source)
    config = replace(original, training=replace(
        original.training, epochs=3, max_steps=5, validation_max_batches=0))
    workload = _Workload(planned_steps=5)
    workload.model = torch.nn.Linear(1, 1, bias=False)
    workload.train_loader = range(2)
    workload.evaluation_loader = ()
    previous_update = workload.apply_update
    def update(selection: Any, exact: Any, estimate: Any, *, step: int) -> Any:
        with torch.no_grad():
            workload.model.weight.fill_(step + 1)
        return previous_update(selection, exact, estimate, step=step)
    def quality(model: torch.nn.Module, loader: Any, limit: int) -> dict[str, float]:
        value = float(model.weight.detach().item())
        return {"validation_accuracy": value / 10, "validation_cross_entropy": value}
    workload.apply_update = update
    workload.evaluator = lambda: quality(workload.model, None, 0)
    monkeypatch.setattr(mnist, "_evaluate", quality)
    mnist._with_mnist_checkpoints(config, workload, name_prefix="mnist_linear")
    recorder = _recorder(tmp_path, event_capacity=2, workload=workload)
    run_training(workload=workload, batches=[10, 20, 30, 40, 50], recorder=recorder,
                 terminal_metadata=_terminal_metadata(), planned_steps=5,
                 snapshot_after_steps=workload.snapshot_after_steps, snapshot_writer=workload.snapshot_writer)
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    checkpoints = [row for row in rows if row.get("checkpoint_id")]
    assert [row["checkpoint_validation_cross_entropy"] for row in checkpoints] == [2.0, 4.0]
    assert rows[-1]["validation_cross_entropy"] == 5.0
    assert float(workload.model.weight.detach().item()) == 5.0
    assert workload.model.training


@pytest.mark.parametrize("saved_bits,terminal_bits,saved_kind,terminal_kind", [
    ("7ff8000000001234", "7ff0000000000000", "nan", "positive_infinity"),
    ("fff0000000000000", "7ff8000000000000", "negative_infinity", "nan"),
    ("7ff0000000000000", "fff0000000000000", "positive_infinity", "negative_infinity"),
])
def test_vision_quality_errors_preserve_checkpoint_and_terminal_observations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, saved_bits: str, terminal_bits: str,
    saved_kind: str, terminal_kind: str,
) -> None:
    """Record a quality error for each affected saved and live evaluation."""

    from dataclasses import replace
    from experiments.config import load_and_validate_config
    from experiments.workloads import mnist

    (tmp_path / "resolved.toml").write_text('schema_version = "1.0"\n', encoding="utf-8")
    source = Path("configs/test-suite/linear_mnist/baseline_torch/experiment.toml")
    original = load_and_validate_config(source)
    config = replace(original, training=replace(original.training, epochs=1, max_steps=2))
    workload = _Workload(planned_steps=2)
    workload.model = torch.nn.Linear(1, 1, bias=False)
    workload.train_loader = range(2)
    workload.evaluation_loader = ()
    saved_value = struct.unpack(">d", bytes.fromhex(saved_bits))[0]
    terminal_value = struct.unpack(">d", bytes.fromhex(terminal_bits))[0]
    workload.evaluator = lambda: {"validation_accuracy": 0.5, "validation_cross_entropy": terminal_value}
    monkeypatch.setattr(mnist, "_evaluate", lambda *args: {
        "validation_accuracy": 0.5, "validation_cross_entropy": saved_value})
    mnist._with_mnist_checkpoints(config, workload, name_prefix="mnist_linear")
    recorder = _recorder(tmp_path, event_capacity=2, workload=workload, config=config)
    run_training(workload=workload, batches=[10, 20], recorder=recorder,
                 terminal_metadata=_terminal_metadata(), planned_steps=2,
                 snapshot_after_steps=workload.snapshot_after_steps, snapshot_writer=workload.snapshot_writer)
    def reject_constant(value: str) -> None:
        raise ValueError(f"non-standard JSON constant: {value}")
    rows = [json.loads(line, parse_constant=reject_constant)
            for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    saved = next(row for row in rows if row.get("row_type") == "checkpoint")
    terminal = next(row for row in rows if row.get("row_type") == "terminal")
    assert saved["checkpoint_validation_accuracy"] == terminal["validation_accuracy"] == 0.5
    assert saved["checkpoint_validation_cross_entropy"] is None
    assert terminal["validation_cross_entropy"] is None
    summary = json.loads((tmp_path / "summary.json").read_text(), parse_constant=reject_constant)
    errors = summary["checks"]["quality"]["errors"]
    assert summary["checks"]["quality"]["state"] == "error"
    assert {error["observed"]["checkpoint_id"] for error in errors} == {"epoch_1", "terminal"}
    observed = {error["observed"]["checkpoint_id"]: error["observed"]["raw"] for error in errors}
    assert observed == {
        "epoch_1": {"classification": saved_kind, "float64_bits": saved_bits},
        "terminal": {"classification": terminal_kind, "float64_bits": terminal_bits},
    }
    for identity, bits in (("epoch_1", saved_bits), ("terminal", terminal_bits)):
        assert struct.pack(">d", struct.unpack(">d", bytes.fromhex(observed[identity]["float64_bits"]))[0]).hex() == bits


@pytest.mark.parametrize("maximum,steps", [(0, 20), (5, 5)])
def test_temporal_routing_uses_real_snapshots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, maximum: int, steps: int,
) -> None:
    """Join ten epoch snapshots and keep bounded diagnostics on their own route."""

    from dataclasses import replace
    from experiments.config import load_and_validate_config
    from experiments.workloads import mnist

    (tmp_path / "resolved.toml").write_text('schema_version = "1.0"\n', encoding="utf-8")
    source = Path("configs/test-suite/linear_mnist/baseline_torch/experiment.toml")
    original = load_and_validate_config(source)
    config = replace(original, training=replace(original.training, epochs=10, max_steps=maximum,
                                                validation_max_batches=0))
    workload = _Workload(planned_steps=steps)
    workload.model = torch.nn.Linear(1, 1, bias=False)
    workload.train_loader = range(2)
    workload.evaluation_loader = ()
    previous_update = workload.apply_update
    def update(selection: Any, exact: Any, estimate: Any, *, step: int) -> Any:
        with torch.no_grad():
            workload.model.weight.fill_(step + 1)
        return previous_update(selection, exact, estimate, step=step)
    def quality(model: torch.nn.Module, loader: Any, limit: int) -> dict[str, float]:
        value = float(model.weight.detach().item())
        return {"validation_accuracy": value / 100, "validation_cross_entropy": value}
    workload.apply_update = update
    workload.evaluator = lambda: quality(workload.model, None, 0)
    monkeypatch.setattr(mnist, "_evaluate", quality)
    mnist._with_mnist_checkpoints(config, workload, name_prefix="mnist_linear")
    temporal_config = _temporal_config()
    temporal_config.training = {"max_steps": maximum}
    recorder = _recorder(tmp_path, event_capacity=2, workload=workload, config=temporal_config)
    run_training(workload=workload, batches=list(range(steps)), recorder=recorder,
                 terminal_metadata=_terminal_metadata(), planned_steps=steps,
                 snapshot_after_steps=workload.snapshot_after_steps, snapshot_writer=workload.snapshot_writer)
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    epochs = [row for row in rows if "completed_epoch" in row]
    checkpoints = [row for row in rows if row.get("checkpoint_id")]
    boundaries = list(range(2, steps + 1, 2))
    assert [row["completed_global_step"] for row in checkpoints] == boundaries
    assert [row["checkpoint_validation_cross_entropy"] for row in checkpoints] == boundaries
    if maximum == 0:
        assert [row["completed_epoch"] for row in epochs] == list(range(1, 11))
        assert [row["train_loss"] for row in epochs] == [step + 0.5 for step in range(0, 20, 2)]
    else:
        assert epochs == []
    assert rows[-1]["validation_cross_entropy"] == steps
    assert float(workload.model.weight.detach().item()) == steps
    assert workload.model.training


@pytest.mark.parametrize("maximum,expected_steps", [(0, 20), (5, 5), (1, 1), (2, 2)])
def test_temporal_builder_passes_real_capacity_to_recorder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, maximum: int, expected_steps: int,
) -> None:
    """Trace real linear builder and CAT recorder binding with host-only boundaries."""

    from dataclasses import replace
    from types import SimpleNamespace
    from experiments import measurements, runner
    from experiments.config import load_and_validate_config
    from experiments.workloads import _reference, mnist
    from tests.experiments.test_training_sections import _Event
    from tests.experiments.test_vision_loaded_data_identity import VerifiedTestLoader

    source = Path("configs/diagnostics/temporal_fill/linear_mnist/ema/seed0/experiment.toml")
    original = load_and_validate_config(source)
    config = replace(original, training=replace(original.training, max_steps=maximum))
    def forbid_cuda_initialisation() -> None:
        raise AssertionError("host fixture attempted CUDA initialisation")
    def unavailable_memory(*args, **kwargs):
        raise RuntimeError("CUDA memory counters unavailable in host fixture")
    monkeypatch.setattr(torch.cuda, "_lazy_init", forbid_cuda_initialisation)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", unavailable_memory)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", unavailable_memory)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(mnist, "_seed_process", lambda config: None)
    monkeypatch.setattr(mnist, "_build_model_with_initialisation_stream",
                        lambda factory, root_seed: factory())
    loader = VerifiedTestLoader(range(2))
    monkeypatch.setattr(mnist, "build_mnist_data", lambda config: (loader, ()))
    monkeypatch.setattr(mnist, "ensure_lowrank_extension_loaded", lambda *args: None)
    monkeypatch.setattr(mnist, "require_registered_ops", lambda *args: None)
    monkeypatch.setattr(mnist, "_model_applier_provenance", lambda model, optimiser: {})
    for name in ("empty", "zeros", "full"):
        original_factory = getattr(torch, name)
        def host_factory(*args, _original=original_factory, **kwargs):
            if kwargs.get("device") == "cuda":
                kwargs["device"] = "cpu"
            return _original(*args, **kwargs)
        monkeypatch.setattr(torch, name, host_factory)
    original_recorder = measurements.UnifiedMeasurements
    def host_recorder(*args, **kwargs):
        return original_recorder(*args, **kwargs, event_factory=_Event, synchronizer=lambda: None,
                                 elapsed_ms=lambda *_: 1.0)
    monkeypatch.setattr(measurements, "UnifiedMeasurements", host_recorder)
    received = {}
    def native_boundary(model, **kwargs):
        received["recorder"] = kwargs["recorder"]
        received["planned"] = kwargs["options"].planned_steps
        selector_status = torch.zeros((), dtype=torch.int32, device="cpu")
        estimator_status = torch.zeros((), dtype=torch.int32, device="cpu")
        return SimpleNamespace(
            estimator=SimpleNamespace(
                fatal_estimator_status=estimator_status,
                report=lambda: {},
            ), optimiser=object(),
            selector=SimpleNamespace(fatal_selector_status=selector_status),
            fatal_selector_status=selector_status,
            fatal_estimator_status=estimator_status,
            report=lambda: {"estimator": {}},
        )
    monkeypatch.setattr(_reference, "build_cat_step", native_boundary)
    workload = mnist.build_mnist_workload(config, recorder_factory=runner._ordinary_recorder_factory(config, tmp_path))
    assert workload.metadata["vision_raw_data_identity"] is loader.vision_raw_data_identity
    boundaries = [0, *workload.snapshot_after_steps, expected_steps]
    assert received["planned"] == expected_steps
    assert received["recorder"].event_capacity == max(b - a for a, b in zip(boundaries, boundaries[1:]))
    assert workload.cat_step is not None


def test_cat_warmup_budget_and_active_only_transaction_host() -> None:
    """Trace CAT's post-acquisition routing with controlled host inputs."""

    from types import SimpleNamespace
    from cat.estimators.base import EstimateResult
    from cat.selectors.base import SelectorEngine
    from cat.step import CATStep

    selector = SelectorEngine.__new__(SelectorEngine)
    selector.geometry = SimpleNamespace(candidate_indices=(0, 1, 2, 3))
    selector.active_ratio = None
    selector.active_count = 2
    selector.warmup_steps = 32
    selector._selection_warmup_step = None
    assert [selector.selection_is_full_active(step) for step in range(34)] == [True] * 32 + [False] * 2
    events: list[tuple[str, int, tuple[float, ...]]] = []
    class Estimator:
        options = SimpleNamespace(name="ema")
        def estimate(self, active, active_count, dormant, dormant_count, values, *, step):
            events.append(("estimate", step, tuple(values.tolist())))
            return EstimateResult(torch.zeros(4), "estimated", None)
        def observe(self, active, active_count, values, *, step):
            events.append(("observe", step, tuple(values.tolist())))
    runtime = CATStep.__new__(CATStep)
    runtime._selector = selector
    runtime._estimator = Estimator()
    runtime._host_estimator_counts = None
    runtime._energy_applicable = False
    runtime._selected_variance_fidelity_device = None
    runtime._retire_lre_history = False
    runtime._optimiser = SimpleNamespace()
    runtime._recorder = SimpleNamespace(capture_cat_step=lambda **kwargs: None)
    runtime._begin_section = lambda *args: None
    runtime._end_section = lambda *args, **kwargs: None
    runtime._prepare_update = lambda *args, **kwargs: events.append(("prepare", args[-1], tuple(runtime._geometry.exact_values.tolist())))
    runtime._apply_update = lambda *args, **kwargs: events.append(("apply", args[-1], tuple(runtime._geometry.exact_values.tolist())))
    runtime._commit_step = lambda step: events.append(("commit", step, ()))
    for step in (31, 32):
        full = selector.selection_is_full_active(step)
        active = torch.tensor([0, 1, 2, 3] if full else [0, 2, 0, 0])
        dormant = torch.tensor([0, 0, 0, 0] if full else [1, 3, 0, 0])
        values = torch.tensor([10., 20., 30., 40.] if full else [10., 30., 0., 0.])
        runtime._geometry = SimpleNamespace(active_indices=active, dormant_indices=dormant,
                                            active_count=torch.tensor(4 if full else 2),
                                            dormant_count=torch.tensor(0 if full else 2),
                                            exact_values=values)
        runtime._post_acquisition(step, exact_values_validated=True)
    assert [event[:2] for event in events] == [
        (name, step) for step in (31, 32) for name in ("estimate", "prepare", "apply", "observe", "commit")]
    assert all(values == (10., 30., 0., 0.) for name, step, values in events if step == 32 and name != "commit")


@pytest.mark.parametrize("row_defect", ["missing", "duplicate", "extra", "mismatch", "failure"])
def test_temporal_checkpoint_failure_blocks_success(tmp_path: Path, row_defect: str) -> None:
    """Missing, duplicate or failed checkpoint evidence cannot finalise successfully."""

    events: list[str] = []
    with pytest.raises((ValueError, RuntimeError)) as error:
        _run_temporal_case(tmp_path, row_defect=row_defect, events=events)
    assert "checkpoint_evaluation" in events
    assert "restored:4.0:True" in events
    if row_defect == "failure":
        assert str(error.value) == "checkpoint evaluation failed"
    elif row_defect == "missing":
        assert "do not match retained epochs" in str(error.value)
    elif row_defect in {"duplicate", "extra"}:
        assert "unexpected or duplicate identity" in str(error.value)
    else:
        assert "checkpoint metric row sha256 does not match snapshot completion" in str(error.value)
    summary = tmp_path / "summary.json"
    assert not summary.exists()
