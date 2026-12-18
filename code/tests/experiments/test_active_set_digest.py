"""Behavioural checks for counted active-set digest capture."""

from types import SimpleNamespace
from dataclasses import replace
import hashlib
import itertools
import json
from pathlib import Path
import struct

import pytest
import torch

from cat.step import CATStep
from experiments.measurements import UnifiedMeasurements


def _step_with_events(events: list[str], *, fail_capture: bool = False) -> CATStep:
    """Build an in-process CAT body with observed boundary calls."""

    step = object.__new__(CATStep)
    exact = object()
    step._geometry = SimpleNamespace(
        active_indices=object(), active_count=object(), dormant_indices=object(),
        dormant_count=object(), exact_values=exact,
    )
    step._selector = SimpleNamespace(_selection_is_full_active=lambda _: True)
    step._estimator = SimpleNamespace(
        options=SimpleNamespace(name="zero"),
        observe=lambda *_args, **_kwargs: events.append("observe"),
    )
    def capture(**_kwargs: object) -> None:
        events.append("capture")
        if fail_capture:
            raise RuntimeError("capture failed")

    step._recorder = SimpleNamespace(
        record_observe_operation_succeeded=lambda _step: events.append("observe_end"),
        capture_cat_step=capture,
    )
    step._last_selection = object()
    step._optimiser = None
    step._host_estimator_counts = None
    step._retire_lre_history = False
    step._selected_variance_fidelity_device = None
    step._begin_section = lambda section, _step: events.append(f"begin:{section}")
    step._end_section = lambda section, _step, **_kwargs: events.append(f"end:{section}")
    step._prepare_update = lambda *_args, **_kwargs: None
    step._apply_update = lambda *_args, **_kwargs: None
    step._commit_step = lambda _step: events.append("commit")
    return step


def test_capture_and_estimator_event_order() -> None:
    """Capture follows observation timing and precedes commit and section end."""

    events: list[str] = []
    step = _step_with_events(events)
    step._post_acquisition(0, exact_values_validated=True, capture_ordinary=True)
    assert events[-5:] == ["observe", "observe_end", "capture", "commit", "end:observe_active"]


def test_capture_failure_prevents_step_commit() -> None:
    """A synchronous capture failure does not commit the step."""

    events: list[str] = []
    step = _step_with_events(events, fail_capture=True)
    with pytest.raises(RuntimeError, match="capture failed"):
        step._post_acquisition(0, exact_values_validated=True, capture_ordinary=True)
    assert "commit" not in events


def test_replay_partition_digest_uses_published_coordinates() -> None:
    """Replay keeps its ordinary body and produces no diagnostic capture."""

    events: list[str] = []
    step = _step_with_events(events)
    step._geometry = SimpleNamespace(
        active_indices=torch.full((4,), -1, dtype=torch.int64),
        active_count=torch.zeros((), dtype=torch.int64),
        dormant_indices=torch.empty(4, dtype=torch.int64),
        dormant_count=torch.zeros((), dtype=torch.int64),
        exact_values=torch.empty(4), total_coordinates=4,
        parameter_bindings=(object(), ()),
    )
    step._selector._set_selection_context = lambda **_kwargs: None
    step._selector._clear_selection_context = lambda: None
    step._selector.warmup_steps = 1
    step._recorder.begin_step = lambda _step: None
    step._recorder.end_step = lambda **_kwargs: None
    step._publish_replay_partition = lambda indices, count, _step: events.append(
        f"published:{indices[:count].tolist()}"
    )
    step._replay_partition_is_full = False
    step._host_failed_step = -1
    step._next_submitted_step = 0
    step._replay_exact_updates([{
        "local_step": 0, "active_indices": torch.tensor([1, 3]),
        "exact_values": torch.tensor([2.0, 4.0]),
    }], defer_synchronization=True, return_result=False)
    assert "published:[1, 3]" in events
    assert step._geometry.exact_values[:2].tolist() == [2.0, 4.0]
    assert "observe" in events
    assert "commit" in events
    assert "capture" not in events


def test_schedule_budget_disagreement_uses_published_coordinates(monkeypatch: pytest.MonkeyPatch) -> None:
    """The recorder passes the published prefix directly to the digest operation."""

    recorder = object.__new__(UnifiedMeasurements)
    recorder._active_set_digest_snapshots = torch.zeros((1, 32), dtype=torch.uint8)
    recorder._deferred_diagnostic_metric_rows = []
    recorder._slot_for_step = lambda _step: 0
    indices = torch.tensor([3, 9, 12, -1], dtype=torch.int64)
    count = torch.tensor(3, dtype=torch.int64)
    statuses = (torch.tensor(0, dtype=torch.int32), torch.tensor(0, dtype=torch.int32))

    def digest_prefix(values: torch.Tensor, n: torch.Tensor, _runtime: torch.Tensor,
                      _estimator: torch.Tensor, out: torch.Tensor) -> None:
        digest = hashlib.sha256(b"".join(int(i).to_bytes(8, "little") for i in values[:int(n)])).digest()
        out.copy_(torch.tensor(list(digest), dtype=torch.uint8))

    monkeypatch.setattr(torch.ops.CAT, "active_set_digest_out", digest_prefix, raising=False)
    recorder.stage_diagnostic_metric_row(
        {"completed_global_step": 1, "source_step": 0},
        active_indices=indices, active_count=count,
        fatal_selector_status=statuses[0], fatal_estimator_status=statuses[1],
    )
    expected = hashlib.sha256(b"".join(i.to_bytes(8, "little") for i in (3, 9, 12))).digest()
    assert bytes(recorder._active_set_digest_snapshots[0].tolist()) == expected
    assert recorder._deferred_diagnostic_metric_rows[0]["_active_set_digest_snapshot_slot"] == 0

    import experiments.training as training

    arguments: dict[str, object] = {}
    selector = SimpleNamespace(selector_name="max_var", fatal_selector_status=statuses[0],
                               selection_is_full_active=lambda _step: True)
    estimator = SimpleNamespace(variance_score_available=True, fatal_estimator_status=statuses[1],
                                pre_observation_state_digest_device=object())
    runtime = SimpleNamespace(selector=selector, estimator=estimator,
                              selected_mean_energy_fraction_applicable_device=object(),
                              selected_mean_energy_fraction_device=object())
    selection = SimpleNamespace(active_indices=indices,
                                diagnostics=SimpleNamespace(active_count_device=count,
                                                            selected_variance_mass_device=object()))
    monkeypatch.setattr(training, "variance_mass_report", lambda *_args, **_kwargs: {})
    training._record_selected_energy_metric_row(
        recorder=SimpleNamespace(stage_diagnostic_metric_row=lambda _row, **kwargs: arguments.update(kwargs)),
        runtime=runtime, step=0, selection=selection,
    )
    assert selector.selection_is_full_active(0)
    assert arguments["active_indices"] is indices
    assert arguments["active_count"] is count


def test_published_active_set_digest_ignores_history_and_unused_tail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Confirmed rows identify their counted coordinates, independent of earlier selections."""

    def digest_prefix(values: torch.Tensor, count: torch.Tensor, _runtime: torch.Tensor,
                      _estimator: torch.Tensor, out: torch.Tensor) -> None:
        prefix = values[:int(count)].tolist()
        encoded = struct.pack(f"<{len(prefix)}q", *prefix)
        out.copy_(torch.tensor(list(hashlib.sha256(encoded).digest()), dtype=torch.uint8))

    monkeypatch.setattr(torch.ops.CAT, "active_set_digest_out", digest_prefix, raising=False)
    statuses = (torch.tensor(0, dtype=torch.int32), torch.tensor(0, dtype=torch.int32))
    trajectories = (
        ((1, 4, 8, -1, -2), (3, 9, 12, -1, -2), (2, 5, 11, -1, -2)),
        ((0, 6, 10, -3, -4), (3, 9, 12, 98, 99), (2, 5, 11, 98, 99)),
        ((1, 4, 8, -5, -6), (3, 9, 13, 98, 99), (2, 5, 11, -5, -6)),
    )
    confirmed_digests = []
    for trajectory in trajectories:
        recorder = object.__new__(UnifiedMeasurements)
        recorder._active_set_digest_snapshots = torch.zeros((3, 32), dtype=torch.uint8)
        recorder._selected_energy_fraction_snapshots = torch.full((3,), 0.25)
        recorder._selected_energy_applicable_snapshots = torch.ones(3, dtype=torch.bool)
        recorder._deferred_diagnostic_metric_rows = []
        recorder._slot_for_step = lambda step: step
        for step, values in enumerate(trajectory):
            recorder.stage_diagnostic_metric_row(
                {"completed_global_step": step + 1, "source_step": step},
                active_indices=torch.tensor(values, dtype=torch.int64),
                active_count=torch.tensor(3, dtype=torch.int64),
                fatal_selector_status=statuses[0], fatal_estimator_status=statuses[1],
            )
            recorder._deferred_diagnostic_metric_rows[-1]["_selected_energy_snapshot_slot"] = step

        recorder._materialize_deferred_selected_energy_rows([0, 1])
        rows = recorder._deferred_diagnostic_metric_rows
        for step in (0, 1):
            expected = hashlib.sha256(b"".join(
                coordinate.to_bytes(8, "little", signed=True)
                for coordinate in trajectory[step][:3]
            )).hexdigest()
            assert rows[step]["active_set_digest"] == expected
        assert rows[2]["active_set_digest"] is None
        assert rows[2]["_active_set_digest_snapshot_slot"] == 2
        confirmed_digests.append(rows[1]["active_set_digest"])

    assert confirmed_digests[0] == confirmed_digests[1]
    assert confirmed_digests[0] != confirmed_digests[2]


def test_consecutive_full_active_digest_reuses_the_previous_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Consecutive canonical full-active rows do not rehash the same index list."""

    recorder = object.__new__(UnifiedMeasurements)
    recorder._active_set_digest_snapshots = torch.zeros((2, 32), dtype=torch.uint8)
    recorder._active_set_digest_snapshots[0].fill_(17)
    recorder._last_full_active_digest_snapshot = torch.full((32,), 17, dtype=torch.uint8)
    recorder._deferred_diagnostic_metric_rows = []
    recorder._last_full_active_digest_step = 0
    recorder._slot_for_step = lambda step: step
    statuses = (torch.tensor(0, dtype=torch.int32), torch.tensor(0, dtype=torch.int32))
    called = False

    def fail_digest(*_args: object, **_kwargs: object) -> None:
        nonlocal called
        called = True

    monkeypatch.setattr(torch.ops.CAT, "active_set_digest_out", fail_digest, raising=False)
    recorder.stage_diagnostic_metric_row(
        {"completed_global_step": 2, "source_step": 1},
        active_indices=torch.arange(4, dtype=torch.int64),
        active_count=torch.tensor(4, dtype=torch.int64),
        full_active=True,
        fatal_selector_status=statuses[0], fatal_estimator_status=statuses[1],
    )

    assert not called
    assert recorder._active_set_digest_snapshots[1].tolist() == [17] * 32


def test_digest_survives_slot_reuse() -> None:
    """Only confirmed rows consume the slot and retain independent digest bytes."""

    recorder = object.__new__(UnifiedMeasurements)
    recorder._selected_energy_fraction_snapshots = torch.tensor([0.25])
    recorder._selected_energy_applicable_snapshots = torch.tensor([True])
    first = hashlib.sha256((3).to_bytes(8, "little")).digest()
    second = hashlib.sha256((9).to_bytes(8, "little")).digest()
    recorder._active_set_digest_snapshots = torch.tensor([list(first)], dtype=torch.uint8)
    recorder._deferred_diagnostic_metric_rows = [{
        "source_step": 0, "_selected_energy_snapshot_slot": 0,
        "_active_set_digest_snapshot_slot": 0, "active_set_digest": None,
    }]
    recorder._materialize_deferred_selected_energy_rows([])
    assert recorder._deferred_diagnostic_metric_rows[0]["active_set_digest"] is None
    recorder._materialize_deferred_selected_energy_rows([0])
    recorder._active_set_digest_snapshots[0].copy_(torch.tensor(list(second), dtype=torch.uint8))
    recorder._deferred_diagnostic_metric_rows.append({
        "source_step": 1, "_selected_energy_snapshot_slot": 0,
        "_active_set_digest_snapshot_slot": 0, "active_set_digest": None,
    })
    recorder._materialize_deferred_selected_energy_rows([1])
    assert [row["active_set_digest"] for row in recorder._deferred_diagnostic_metric_rows] == [
        first.hex(), second.hex(),
    ]


def _real_mnist_digest_proof(config_path: str, tmp_path: Path) -> None:
    """Compare output rows with independent device snapshots of published selections."""

    from experiments.config import load_and_validate_config
    from experiments.training import run_training
    from experiments.workloads import mnist
    from tests.workloads.test_linear_mnist_protocol import _terminal_metadata

    config = load_and_validate_config(Path(config_path))
    assert config.data.num_workers == 0
    assert config.cat.warmup_steps == 32
    raw = dict(config.raw)
    raw["training"] = dict(raw["training"], max_steps=34)
    config = replace(config, training=replace(config.training, max_steps=34), raw=raw)

    def recorder_factory(workload: object) -> UnifiedMeasurements:
        return UnifiedMeasurements(tmp_path, event_capacity=34, config=config, workload=workload)

    workload = mnist.build_mnist_workload(config, recorder_factory=recorder_factory)
    runtime = workload.metadata["cat_runtime"]
    recorder = workload.cat_step._recorder
    dimension = runtime._geometry.total_coordinates
    captured_indices = torch.empty((34, dimension), dtype=torch.int64, device="cuda")
    captured_counts = torch.empty(34, dtype=torch.int64, device="cuda")
    selector = runtime._selector
    dormant = torch.empty(dimension, dtype=torch.int64, device="cuda")
    dormant_count = torch.empty((), dtype=torch.int64, device="cuda")
    status = torch.zeros((), dtype=torch.int32, device="cuda")
    estimator_status = torch.zeros_like(status)
    validation_scratch = torch.empty((), dtype=torch.int64, device="cuda")
    parameter_count = selector.parameter_start_offsets.numel()
    descriptors = [torch.empty((parameter_count, 2), dtype=torch.int64, device="cuda")
                   for _ in range(8)]
    original_select = runtime._select

    def select(step: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Copy only the device-counted active prefix into independent test storage."""

        selection = original_select(step)
        torch.ops.CAT.publish_counted_partition_out(
            selection[0], selection[1], selector.trainable_indices_tensor,
            selector.forced_indices_tensor, selector.parameter_start_offsets,
            selector.parameter_stop_offsets, status, estimator_status, validation_scratch,
            captured_indices[step], dormant, captured_counts[step], dormant_count,
            *descriptors,
        )
        return selection

    runtime._select = select
    run_training(
        workload=workload, batches=itertools.islice(workload.train_loader, 34),
        recorder=recorder, runtime=runtime, terminal_metadata=_terminal_metadata(config, tmp_path),
        snapshot_after_steps=workload.snapshot_after_steps, snapshot_writer=workload.snapshot_writer,
    )
    assert status.item() == 0 and estimator_status.item() == 0
    counts = captured_counts.cpu().tolist()
    assert counts[:32] == [dimension] * 32
    assert all(0 < count < dimension for count in counts[32:])
    expected = [
        hashlib.sha256(b"".join(int(index).to_bytes(8, "little") for index in
                                captured_indices[step, :count].cpu().tolist())).hexdigest()
        for step, count in enumerate(counts)
    ]
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    actual = {row["source_step"]: row["active_set_digest"] for row in rows
              if row.get("row_type") == "step_diagnostic"}
    def assert_digests(rows: dict[int, str]) -> None:
        assert rows == dict(enumerate(expected))

    assert_digests(actual)
    stale = dict(actual)
    stale[33] = ("0" if actual[33][0] != "0" else "1") + actual[33][1:]
    with pytest.raises(AssertionError):
        assert_digests(stale)


@pytest.mark.cuda
def test_real_mnist_max_var_metrics_digest_matches_selection(tmp_path: Path) -> None:
    """Every max-variance metric matches the independently captured partition."""

    _real_mnist_digest_proof("configs/test-suite/linear_mnist/reference_condition/experiment.toml", tmp_path)


@pytest.mark.cuda
def test_real_mnist_min_var_metrics_digest_matches_selection(tmp_path: Path) -> None:
    """Every min-variance metric matches the independently captured partition."""

    _real_mnist_digest_proof(
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_min_var_gradient_cpp/seed0/experiment.toml", tmp_path
    )


@pytest.mark.cuda
def test_real_mnist_digest_event_reconciliation(tmp_path: Path) -> None:
    """Reconcile every confirmed real step without the selection-copy observer."""

    from experiments.config import load_and_validate_config
    from experiments.training import run_training
    from experiments.workloads import mnist
    from tests.workloads.test_linear_mnist_protocol import _terminal_metadata

    config = load_and_validate_config(Path("configs/test-suite/linear_mnist/reference_condition/experiment.toml"))
    assert config.data.num_workers == 0
    raw = dict(config.raw)
    raw["training"] = dict(raw["training"], max_steps=34)
    config = replace(config, training=replace(config.training, max_steps=34), raw=raw)

    def recorder_factory(workload: object) -> UnifiedMeasurements:
        """Create the ordinary recorder for the bounded trajectory."""

        return UnifiedMeasurements(tmp_path, event_capacity=34, config=config, workload=workload)

    workload = mnist.build_mnist_workload(config, recorder_factory=recorder_factory)
    runtime = workload.metadata["cat_runtime"]
    recorder = workload.cat_step._recorder
    run_training(
        workload=workload, batches=itertools.islice(workload.train_loader, 34),
        recorder=recorder, runtime=runtime, terminal_metadata=_terminal_metadata(config, tmp_path),
        snapshot_after_steps=workload.snapshot_after_steps, snapshot_writer=workload.snapshot_writer,
    )
    assert set(recorder._flushed_step_rows) == set(range(34))
    for row in recorder._flushed_step_rows.values():
        step_ms = row["step_gpu_ms"]
        section_ms = sum(row["section_gpu_ms"].values())
        assert abs(step_ms - section_ms) <= max(0.005, 0.01 * step_ms)
        assert row["section_sum_reconciles"] is True
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["checks"]["gpu_time"]["state"] == "ok"
    assert summary["checks"]["gpu_time"]["errors"] == []
