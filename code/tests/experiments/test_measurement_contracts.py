"""Static guards for the three independent measurement products."""

from __future__ import annotations

import ast
import builtins
import hashlib
import inspect
import json
import sys
import textwrap
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cat.common import CATConfigurationError
from experiments import measurements as measurements_module
from experiments.metrics.evidence import _generic_health, _json_scalar, _lowrank_health, runtime_checkpoint_evidence
from experiments.metrics.flops import reduce_calculated_flops
from experiments.measurements import UnifiedMeasurements, _warmup_activity_step
from experiments.training import CANONICAL_SECTION_IDS
from experiments.metrics.timing import _DeviceStepActivity


def test_confirmed_step_publication_validates_existing_prefix_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reuse the checked ordinary prefix without reparsing published rows."""

    recorder = object.__new__(UnifiedMeasurements)
    recorder.result_dir = tmp_path
    recorder._calculated_flop_rows = []
    recorder._flushed_step_rows = {}
    recorder._step_activity = {}
    recorder.workload = SimpleNamespace()
    recorder._flop_export_rows = lambda _rows: {}
    recorder._flops_applicable = lambda _metrics: False
    recorder._gpu_rows = lambda steps: (
        ([{"global_step": step, "metric": step} for step in steps], {}, {}, {})
    )

    recorder._publish_confirmed_step_rows(1)
    original_loads = measurements_module.json.loads

    def fail_if_existing_prefix_is_reparsed(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("published ordinary rows were reparsed")

    monkeypatch.setattr(measurements_module.json, "loads", fail_if_existing_prefix_is_reparsed)
    monkeypatch.setattr(
        measurements_module,
        "append_jsonl",
        lambda *_args, **_kwargs: pytest.fail("each published row was flushed separately"),
    )
    recorder._publish_confirmed_step_rows(2)
    monkeypatch.setattr(measurements_module.json, "loads", original_loads)

    rows = [json.loads(line) for line in (tmp_path / "steps.jsonl").read_text().splitlines()]
    assert [row["global_step"] for row in rows] == [0, 1]


def test_finalisation_reuses_recorder_rows_after_checkpoint_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finalisation must not parse the recorder's already-published ordinary prefix."""

    from tests.experiments.test_outputs import _finalized_recorder

    original_loads = measurements_module.json.loads

    def fail_if_finalisation_reparses_rows(*_args: Any, **_kwargs: Any) -> Any:
        if any(isinstance(value, str) and value.startswith('{"cat_estimator_flops"') for value in _args):
            raise AssertionError("finalisation reparsed published ordinary rows")
        return original_loads(*_args, **_kwargs)

    def block_after_first_step(_recorder: UnifiedMeasurements, step: int) -> None:
        if step == 0:
            monkeypatch.setattr(measurements_module.json, "loads", fail_if_finalisation_reparses_rows)

    monkeypatch.setattr(measurements_module, "finalize_ordinary_completed_result", lambda *_args, **_kwargs: None)
    _finalized_recorder(
        tmp_path,
        {"validation_accuracy": 0.5},
        steps=2,
        protocol_id="mnist_linear",
        checkpoint_steps=(1,),
        capture_step=block_after_first_step,
    )
    monkeypatch.setattr(measurements_module.json, "loads", original_loads)
    rows = [json.loads(line) for line in (tmp_path / "steps.jsonl").read_text().splitlines()]
    assert [row["global_step"] for row in rows] == [0, 1]
    assert [row["row_type"] for row in rows] == ["training_step", "training_step"]


def _assert_unknown_flop_row(row: dict[str, Any], step: int) -> None:
    """Check the facts retained when a step has no FLOP evidence."""
    assert row["global_step"] == step
    assert row["operation_flops"] == {}
    assert row["operation_sections"] == {}
    assert row["section_flops"] == {name: None for name in CANONICAL_SECTION_IDS}
    assert row["step_flops"] is None
    assert row["model_training_flops"] is None
    assert row["optimizer_flops"] is None
    assert row["cat_estimator_flops"] is None
    assert row["physical_norm_flops"] is None


def _assert_flop_error(error: dict[str, Any], kind: str, step: int) -> None:
    """Check the method and complete shape of a FLOP measurement error."""
    assert set(error) == {"code", "global_step", "field", "expected", "observed", "message"}
    assert error["code"] == f"missing_{kind}_flop_facts"
    assert error["global_step"] == step
    assert error["field"] == "step_flops"
    assert error["expected"] == "complete FLOP facts"
    assert error["observed"] is None
    assert error["message"]


def test_federated_activity_uses_selector_context_warmup_step() -> None:
    """Federated activity labels use the client-local selector context."""

    runtime = SimpleNamespace(
        selector=SimpleNamespace(selection_warmup_step=41),
        options=SimpleNamespace(warmup_steps=32),
    )

    assert _warmup_activity_step(runtime, step=73) == 41


def test_learned_evidence_serialisation_fails_without_tensor_support(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Learned evidence must not replace an unavailable tensor with repr text."""

    monkeypatch.setitem(sys.modules, "torch", None)

    with pytest.raises(RuntimeError, match="tensor support"):
        _json_scalar(object())


def test_learned_evidence_serialisation_fails_clearly_when_tensor_import_is_broken(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Learned evidence must expose one clear failure for a broken tensor import."""

    original_import = builtins.__import__

    def broken_tensor_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "torch":
            raise ImportError("tensor package is broken")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", broken_tensor_import)
    with pytest.raises(RuntimeError, match="tensor support"):
        _json_scalar(object())


def test_begin_trajectory_fails_if_cuda_peak_reset_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A real CUDA trajectory must not report allocator peaks from an older run."""

    recorder = object.__new__(UnifiedMeasurements)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    def fail_reset() -> None:
        raise RuntimeError("peak reset failed")

    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", fail_reset)

    with pytest.raises(RuntimeError, match="peak reset failed"):
        recorder.begin_trajectory()


def test_cuda_peak_read_failure_is_retained_as_a_memory_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing allocator peak must not be reported as a healthy memory check."""

    recorder = object.__new__(UnifiedMeasurements)
    recorder._flop_measurement_errors = []
    recorder._update_stream_resident_bytes = None
    recorder._update_stream_peak_resident_bytes = None

    def fail_read() -> int:
        raise RuntimeError("peak read failed")

    monkeypatch.setattr(torch.cuda, "max_memory_allocated", fail_read)

    recorder._cuda_peak_memory_summary()

    assert recorder._cuda_peak_memory_error == "cuda_peak_memory_unavailable"
    checks = recorder._measurement_checks(
        public_metrics={"validation_accuracy": 0.5},
        product_reasons={"memory": [recorder._cuda_peak_memory_error]},
        details={
            "flops": {"flops_applicable": True},
            "protocol_resources": {"applicable": False},
            "sparse_conformance": {"applicable": False},
        },
    )
    assert checks["memory"]["state"] == "error"
    assert checks["memory"]["errors"][0]["code"] == "cuda_peak_memory_unavailable"


def _public_workload(total_coordinates: int) -> SimpleNamespace:
    """Return a workload with the public trainable-parameter interface."""

    parameter = torch.nn.Parameter(torch.ones(total_coordinates, device="cuda"))
    return SimpleNamespace(model=SimpleNamespace(parameters=lambda: iter((parameter,))))


@pytest.mark.parametrize("confirmed_prefix", [None, 0, 1])
def test_final_wall_timer_stops_before_reporting_work(
        monkeypatch: pytest.MonkeyPatch, confirmed_prefix: int | None,
        ) -> None:
    """Reporting after the final stream join must not increase training wall time."""
    from experiments import measurements

    recorder = object.__new__(UnifiedMeasurements)
    recorder.diagnostic_only = False
    recorder._started = True
    recorder._trajectory_start_ns = 0
    recorder._active_steps = set()
    recorder._active_sections = {}
    recorder._active_estimates = {}
    recorder._active_observes = {}
    recorder._language_activity_rows = []
    recorder._step_outcomes = {0: "completed"}
    recorder.execution_report_reader = (
        None if confirmed_prefix is None else lambda: {"completed_global_step": confirmed_prefix}
    )
    recorder._native_dense_report_bound = False
    clock = [0]

    def join() -> None:
        """Complete all training at the declared final wall boundary."""
        clock[0] = 100

    def report(*_args: Any) -> None:
        """Represent host reporting after training has completed."""
        clock[0] += 100

    monkeypatch.setattr(measurements, "perf_counter_ns", lambda: clock[0])
    recorder._synchronize = join
    recorder._check_route_statuses = report
    recorder._confirm_generated_dense = report
    recorder._materialize_device_step_activity = report
    recorder._materialize_lre_observe_facts = report
    recorder._materialize_deferred_calculated_step_flops = report

    if confirmed_prefix == 0:
        recorder.end_trajectory(outcome="completed")
        assert recorder._trajectory_end_ns == 100
        assert clock[0] == 600
        assert recorder._ended
        return

    recorder.end_trajectory(outcome="completed")

    assert recorder._trajectory_end_ns == 100
    assert clock[0] == 600
    assert recorder._ended


@pytest.mark.parametrize("checkpoint_id", [None, "epoch_1"])
@pytest.mark.parametrize("step_diagnostic", [False, True])
def test_snapshot_identity_merge_preserves_evaluator_quality(
        tmp_path: Path, checkpoint_id: str | None, step_diagnostic: bool,
        ) -> None:
    """Attach snapshot identity without discarding the evaluated quality at that step."""

    recorder = object.__new__(UnifiedMeasurements)
    recorder.config = SimpleNamespace(use_case=SimpleNamespace(protocol_id="mnist_linear"))
    recorder.result_dir = tmp_path
    row = {"row_type": "checkpoint", "completed_global_step": 1,
           "checkpoint_validation_accuracy": 0.75}
    if checkpoint_id is not None:
        row["checkpoint_id"] = checkpoint_id
    recorder._diagnostic_metric_rows = [row]
    if step_diagnostic:
        recorder._diagnostic_metric_rows.append({"row_type": "step_diagnostic",
                                                "checkpoint_id": "epoch_1", "source_step": 0})
    snapshot = {"checkpoint_id": "epoch_1", "completed_global_step": 1,
                "evaluation_role": "test_checkpoint",
                    "path": "snapshots/epoch_1.pt", "sha256": "a" * 64,
                "cumulative_training_wall_time_seconds_at_checkpoint": 1.0,
                "checkpoint_artifact_completion_elapsed_seconds": 0.1}
    (tmp_path / "snapshots").mkdir()
    (tmp_path / "snapshots/index.json").write_text(
        json.dumps({"format": "cat_snapshot_index", "snapshots": [snapshot]}), encoding="utf-8")

    recorder._ensure_snapshot_metric_rows()

    assert len(recorder._diagnostic_metric_rows) == 1 + step_diagnostic
    merged = recorder._diagnostic_metric_rows[0]
    assert merged["checkpoint_validation_accuracy"] == 0.75
    assert merged["checkpoint_id"] == "epoch_1"


@pytest.mark.parametrize("snapshots", [
    None, {}, [None], [1], [{}],
    [{"checkpoint_id": "", "completed_global_step": 1}],
    [{"checkpoint_id": "epoch_1", "completed_global_step": True}],
    [{"checkpoint_id": "epoch_1", "completed_global_step": -1}],
    [{"checkpoint_id": "epoch_1", "completed_global_step": "1"}],
    [{"checkpoint_id": "epoch_1", "completed_global_step": 1},
     {"checkpoint_id": "epoch_1", "completed_global_step": 2}],
    [{"checkpoint_id": "epoch_1", "completed_global_step": 1},
     {"checkpoint_id": "epoch_2", "completed_global_step": 1}],
])
def test_snapshot_metric_merge_rejects_malformed_index(
        tmp_path: Path, snapshots: Any,
        ) -> None:
    """Malformed retained evidence must fail before checkpoint metrics are changed."""

    recorder = object.__new__(UnifiedMeasurements)
    recorder.config = SimpleNamespace(use_case=SimpleNamespace(protocol_id="mnist_linear"))
    recorder.result_dir = tmp_path
    recorder._diagnostic_metric_rows = [{"row_type": "checkpoint", "completed_global_step": 1}]
    before = list(recorder._diagnostic_metric_rows)
    (tmp_path / "snapshots").mkdir()
    if isinstance(snapshots, list):
        snapshots = [
            {**snapshot, "evaluation_role": "test_checkpoint"}
            if isinstance(snapshot, dict) else snapshot
            for snapshot in snapshots
        ]
    (tmp_path / "snapshots/index.json").write_text(
        json.dumps({"snapshots": snapshots}), encoding="utf-8")

    with pytest.raises(RuntimeError, match="snapshot index"):
        recorder._ensure_snapshot_metric_rows()

    assert recorder._diagnostic_metric_rows == before


def test_snapshot_provenance_rejects_malformed_required_index(tmp_path: Path) -> None:
    """A declared snapshot index cannot degrade into hash-only provenance."""

    recorder = object.__new__(UnifiedMeasurements)
    recorder.result_dir = tmp_path
    recorder._snapshot_artifact_paths = {"snapshots/index.json"}

    with pytest.raises(RuntimeError, match="required snapshot index is missing"):
        recorder._snapshot_provenance_updates()

    (tmp_path / "snapshots").mkdir()
    index_path = tmp_path / "snapshots" / "index.json"
    index_path.write_text("{", encoding="utf-8")
    with pytest.raises(RuntimeError, match="required snapshot index is unreadable"):
        recorder._snapshot_provenance_updates()

    index_path.write_text(json.dumps({}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="missing snapshots"):
        recorder._snapshot_provenance_updates()

    index_path.write_text(json.dumps({"snapshots": [{}]}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="exact step identity"):
        recorder._snapshot_provenance_updates()

    index_path.write_text(json.dumps({"snapshots": [{"epoch": 0, "step": 0}]}), encoding="utf-8")
    assert recorder._snapshot_provenance_updates()["heldout_snapshot_index"]["snapshot_count"] == 1


def test_temporal_fill_runtime_evidence_preserves_truth_firewall_report() -> None:
    """Temporal-fill firewall fields remain available to ordinary output writing."""

    report = {
        "estimator_name": "ema",
        "dormant_truth_exposed_to_cat_count": 0,
        "dormant_truth_read_by_estimator_count": 0,
        "dormant_truth_read_by_optimizer_count": 0,
        "dormant_truth_written_to_output_count": 0,
        "dense_exact_gradient_materialised_count": 1,
        "temporal_fill_truth_firewall_passed": True,
    }
    runtime = SimpleNamespace(
        estimator=SimpleNamespace(options=SimpleNamespace(name="ema")),
        _temporal_fill_report=report,
        _temporal_fill_dense_gradient_steps=[0, 1],
        options=SimpleNamespace(),
    )

    evidence = runtime_checkpoint_evidence(
        runtime,
        completed_global_step=1,
        checkpoint_id="epoch_1",
    )

    assert evidence["temporal_fill_report"] == report


def test_ordinary_query_reconciliation_has_one_measurement_owner() -> None:
    """Only experiments.measurements owns the ordinary query and reconciliation implementation."""

    repository = Path(__file__).parents[2]
    owner = repository / "src/experiments/measurements.py"
    assert "class UnifiedMeasurements" in owner.read_text(encoding="utf-8")
    for path in (repository / "src").rglob("*.py"):
        if path == owner:
            continue
        source = path.read_text(encoding="utf-8")
        assert "class UnifiedMeasurements" not in source, path
        assert "def prepare_unified_measurements" not in source, path


@pytest.mark.cuda
def test_federated_recorder_exposes_setup_owned_exact_capture_sink(tmp_path: Path) -> None:
    """Federated CAT capture is allocated by the public recorder before execution."""

    if not torch.cuda.is_available():
        pytest.skip("CUDA recorder contract requires CUDA")
    workload = _public_workload(8)
    recorder = UnifiedMeasurements(
        tmp_path,
        event_capacity=2,
        config=SimpleNamespace(cat=SimpleNamespace(name="cat")),
        workload=workload,
        federated_bytes_required=True,
    )
    assert recorder.exact_capture_available
    layout = recorder._step_recorder._layout
    assert layout is not None
    assert layout.exact_values.shape == (2, 8)
    recorder.begin_trajectory()
    recorder.begin_step(0)
    indices = torch.arange(8, device="cuda", dtype=torch.int64).to(dtype=torch.uint32)
    count = torch.tensor(8, device="cuda", dtype=torch.int64)
    values = torch.arange(8, device="cuda", dtype=torch.float32)
    recorder.capture_exact(indices, count, values, 0)
    recorder.end_step(0, outcome="failed")
    capture = recorder.exact_capture_for_step(0)
    assert capture.indices.data_ptr() == layout.exact_indices[0].data_ptr()
    assert capture.count.data_ptr() == layout.exact_counts[0].data_ptr()
    assert capture.values.data_ptr() == layout.exact_values[0].data_ptr()
    assert capture.local_step == 0
    recorder.end_trajectory(outcome="failed")


def test_checkpoint_metrics_queue_until_finalisation_copy_boundary() -> None:
    """Checkpoint rows queue in memory and reach JSON output only at finalisation."""

    record_source = inspect.getsource(UnifiedMeasurements.record_diagnostic_metric_row)
    finalise_source = inspect.getsource(UnifiedMeasurements._write_metrics)
    assert "self._diagnostic_metric_rows.append(output)" in record_source
    assert record_source.index("self._diagnostic_metric_rows.append(output)") > record_source.index(
        "self._flush_completed_prefix"
    )
    assert "for metric_row_id, buffered in enumerate(" in finalise_source
    assert "self._merged_diagnostic_metric_rows(selector_metric_rows)" in finalise_source
    merge_source = inspect.getsource(UnifiedMeasurements._merged_diagnostic_metric_rows)
    assert "self._diagnostic_metric_rows" in merge_source
    assert "self._checkpoint_row(" in finalise_source
    assert "append_jsonl(" in finalise_source
    assert "metrics.jsonl" in finalise_source


def test_selector_facts_join_the_matching_staged_diagnostic_row() -> None:
    """One completed CAT step produces one diagnostic row with all owned facts."""

    recorder = object.__new__(UnifiedMeasurements)
    recorder._diagnostic_metric_rows = [
        {
            "row_type": "step_diagnostic",
            "completed_global_step": 1,
            "source_step": 0,
            "selected_mean_energy_fraction": 0.25,
        }
    ]

    rows = recorder._merged_diagnostic_metric_rows(
        [
            {
                "row_type": "step_diagnostic",
                "global_step": 0,
                "completed_global_step": 1,
                "active_coordinate_count": 4,
                "dormant_coordinate_count": 6,
            },
            {
                "row_type": "step_diagnostic",
                "global_step": 1,
                "completed_global_step": 2,
                "active_coordinate_count": 5,
                "dormant_coordinate_count": 5,
            },
        ]
    )

    assert len(rows) == 2
    assert rows[0]["source_step"] == 0
    assert rows[0]["selected_mean_energy_fraction"] == 0.25
    assert rows[0]["active_coordinate_count"] == 4
    assert rows[1]["completed_global_step"] == 2


def test_deferred_step_diagnostic_row_does_not_require_checkpoint_wall_time() -> None:
    """Deferred per-step diagnostics retain their own identity without a fake boundary time."""

    recorder = object.__new__(UnifiedMeasurements)
    recorder._step_outcomes = {0: "completed"}
    recorder._flushed_step_rows = {0: {
        "step_gpu_ms": 1.0,
        "section_gpu_ms": {section: 0.0 for section in CANONICAL_SECTION_IDS},
        "section_sum_reconciles": True,
    }}
    recorder._flushed_section_rows = {0: []}
    recorder._step_activity = {}
    recorder.config = SimpleNamespace(source_config="config.toml")
    metadata = SimpleNamespace(
        provenance={"source_config": "config.toml", "resolved_toml_sha256": "digest"}
    )

    row = recorder._checkpoint_row(
        {"row_type": "step_diagnostic", "completed_global_step": 1, "source_step": 0},
        metadata,
        metric_row_id=0,
        flops_applicable=False,
        flop_rows=(),
    )

    assert row["row_type"] == "step_diagnostic"
    assert row["completed_global_step"] == 1
    assert "cumulative_training_wall_time_seconds_at_checkpoint" not in row


def test_disabled_language_checkpoint_publishes_coordinate_activity() -> None:
    """Dense language controls retain factual coordinate activity at checkpoints."""

    recorder = object.__new__(UnifiedMeasurements)
    recorder._step_outcomes = {0: "completed", 1: "completed"}
    recorder._step_activity = {
        0: {
            "realised_active_coordinate_count": 3,
            "realised_dormant_coordinate_count": 1,
        },
        1: {
            "realised_active_coordinate_count": 5,
            "realised_dormant_coordinate_count": 5,
        },
    }
    recorder._gpu_prefix = lambda completed_indices: 1.0
    recorder.config = SimpleNamespace(
        cat=SimpleNamespace(enabled=False),
        use_case=SimpleNamespace(protocol_id="moe_wikitext2"),
    )
    metadata = SimpleNamespace(
        provenance={"source_config": "config.toml", "resolved_toml_sha256": "digest"}
    )

    row = recorder._checkpoint_row(
        {
            "row_type": "checkpoint",
            "completed_global_step": 2,
            "cumulative_training_wall_time_seconds_at_checkpoint": 2.0,
        },
        metadata,
        metric_row_id=0,
        flops_applicable=False,
        flop_rows=(),
    )

    assert row["cumulative_functional_a_t_at_checkpoint"] == pytest.approx(8.0 / 14.0)


def test_disabled_cifar_kd_checkpoint_hides_cat_activity_prefix() -> None:
    """CAT-disabled CIFAR KD prerequisites do not publish CAT activity prefixes."""

    recorder = object.__new__(UnifiedMeasurements)
    recorder._step_outcomes = {0: "completed"}
    recorder._step_activity = {
        0: {
            "realised_active_coordinate_count": 3,
            "realised_dormant_coordinate_count": 0,
        },
    }
    recorder._gpu_prefix = lambda completed_indices: 1.0
    recorder.config = SimpleNamespace(
        cat=SimpleNamespace(enabled=False),
        use_case=SimpleNamespace(protocol_id="cifar10_kd"),
    )
    metadata = SimpleNamespace(
        provenance={"source_config": "config.toml", "resolved_toml_sha256": "digest"}
    )

    row = recorder._checkpoint_row(
        {
            "row_type": "checkpoint",
            "completed_global_step": 1,
            "cumulative_training_wall_time_seconds_at_checkpoint": 1.0,
        },
        metadata,
        metric_row_id=0,
        flops_applicable=False,
        flop_rows=(),
    )

    assert row["cumulative_functional_a_t_at_checkpoint"] is None


def test_deferred_diagnostic_row_requires_estimator_state_identity() -> None:
    """Deferred CAT rows cannot be finalised without their source-state identity."""
    recorder = object.__new__(UnifiedMeasurements)
    with pytest.raises(RuntimeError, match="estimator-state digest"):
        recorder.stage_diagnostic_metric_row(
            {
                "row_type": "step_diagnostic",
                "completed_global_step": 1,
                "source_step": 0,
                "applicability": "deferred",
            }
        )


def test_deferred_selected_energy_is_materialised_once_at_completed_prefix() -> None:
    """Deferred selected-energy scalars are read once and retain their row values."""

    recorder = object.__new__(UnifiedMeasurements)
    recorder._deferred_diagnostic_metric_rows = [
        {
            "source_step": 0,
            "selected_mean_energy_fraction": None,
            "applicability": "deferred",
            "validity": "deferred",
            "reason": None,
            "_selected_energy_snapshot_slot": 0,
        }
    ]
    recorder._selected_energy_fraction_snapshots = torch.tensor([0.25])
    recorder._selected_energy_applicable_snapshots = torch.tensor([True])
    expected_digest = hashlib.sha256(
        b"".join(index.to_bytes(8, "little") for index in (3, 9, 12))
    ).digest()
    recorder._active_set_digest_snapshots = torch.tensor(
        [list(expected_digest)], dtype=torch.uint8
    )
    recorder._variance_requested_snapshots = torch.tensor([10.0], dtype=torch.float64)
    recorder._variance_selected_snapshots = torch.tensor([3.0], dtype=torch.float64)
    recorder._variance_fidelity_snapshots = torch.tensor([0], dtype=torch.uint8)
    recorder._deferred_diagnostic_metric_rows[0][
        "_active_set_digest_snapshot_slot"
    ] = 0
    recorder._deferred_diagnostic_metric_rows[0]["active_set_digest"] = None
    recorder._deferred_diagnostic_metric_rows[0]["_variance_snapshot_slot"] = 0
    recorder._deferred_diagnostic_metric_rows[0]["variance_mass_selected"] = None
    recorder._deferred_diagnostic_metric_rows[0]["variance_mass_applicability"] = "deferred"
    recorder._deferred_diagnostic_metric_rows[0]["variance_mass_reason"] = None
    recorder._deferred_diagnostic_metric_rows[0]["variance_mass_interpretation"] = "deferred"

    recorder._materialize_deferred_selected_energy_rows([0])

    row = recorder._deferred_diagnostic_metric_rows[0]
    assert row["selected_mean_energy_fraction"] == 0.25
    assert row["applicability"] == "applicable"
    assert row["validity"] == "valid"
    assert row["active_set_digest"] == expected_digest.hex()
    assert row["variance_mass_selected"] == 0.3
    assert row["variance_mass_applicability"] == "applicable"
    assert row["variance_mass_interpretation"] == "heuristic_only"
    assert "_selected_energy_snapshot_slot" not in row
    assert "_active_set_digest_snapshot_slot" not in row
    assert "_variance_snapshot_slot" not in row

    recorder._selected_energy_fraction_snapshots[0] = 0.75
    recorder._active_set_digest_snapshots[0, 0] ^= 0xff
    recorder._variance_selected_snapshots[0] = 4.0
    recorder._materialize_deferred_selected_energy_rows([0])
    assert row["selected_mean_energy_fraction"] == 0.25
    assert row["active_set_digest"] == expected_digest.hex()
    assert row["variance_mass_selected"] == 0.3


def test_query_fact_snapshots_are_reconciled_as_per_query_values() -> None:
    """Each native query snapshot contributes its own executed branch facts."""

    source = Path("src/experiments/measurements.py").read_text(encoding="utf-8")
    assert "active_clamp_delta" in source
    assert "query_values[:6]" in source
    assert '"active_diagonal_clamp_count": active_clamp_delta' in source
    assert "query_values[2] - self._previous_active_diagonal_clamp_count" not in source


def test_query_fact_materialisation_keeps_repeated_per_query_counts() -> None:
    """A later query with fewer events must not create a negative step fact."""

    recorder = object.__new__(UnifiedMeasurements)
    recorder._lre_observe_fact_steps = {0, 1}
    recorder._lre_observe_fact_slots = {0: 0, 1: 1}
    recorder._lre_query_rank_by_step = {0: 2, 1: 2}
    recorder._lre_observe_i64_snapshots = torch.tensor(
        [[2, 1, 0, 3], [2, 2, 0, 4]], dtype=torch.int64
    )
    recorder._lre_query_i64_snapshots = torch.tensor(
        [[1, 0, 2, 0, 2, 1, 17], [1, 1, 3, 0, 0, 0, 33]], dtype=torch.int64
    )
    recorder._lre_query_f64_snapshots = torch.tensor([[0.5, 0.0], [0.0, 0.0]], dtype=torch.float64)
    recorder._lre_factor_width_snapshots = torch.tensor([1, 1], dtype=torch.int64)
    recorder._previous_projection_count = 0
    recorder._previous_rank_truncation_count = 0
    recorder._lre_observe_facts_by_step = {}
    recorder._lre_query_facts_by_step = {}

    recorder._materialize_lre_observe_facts()

    assert recorder._lre_query_facts_by_step[0]["rescue_count"] == 1
    assert recorder._lre_query_facts_by_step[0]["active_diagonal_clamp_count"] == 2
    assert recorder._lre_query_facts_by_step[1]["rescue_count"] == 1
    assert recorder._lre_query_facts_by_step[1]["eigen_floor_rescue_count"] == 1
    assert recorder._lre_query_facts_by_step[1]["active_diagonal_clamp_count"] == 3
    assert recorder._lre_query_facts_by_step[0]["rescue_arithmetic_flops"] == 17
    assert recorder._lre_query_facts_by_step[1]["rescue_arithmetic_flops"] == 33
    assert recorder._lre_query_facts_by_step[0]["psd_jitter_used_last"] == 0.5
    assert recorder._lre_query_facts_by_step[1]["psd_jitter_used_last"] == 0.0


def test_query_floor_after_jitter_preserves_single_rescue_fact() -> None:
    """Keep retry work when the floor, rather than jitter, is accepted."""

    recorder = object.__new__(UnifiedMeasurements)
    recorder._lre_observe_fact_steps = {0}
    recorder._lre_observe_fact_slots = {0: 0}
    recorder._lre_query_rank_by_step = {0: 1}
    recorder._lre_observe_i64_snapshots = torch.tensor([[1, 1, 0, 0]])
    recorder._lre_query_i64_snapshots = torch.tensor([[1, 1, 0, 0, 1, 1, 17]])
    recorder._lre_query_f64_snapshots = torch.tensor([[0.0, 0.5]], dtype=torch.float64)
    recorder._lre_factor_width_snapshots = torch.tensor([1])
    recorder._previous_projection_count = 0
    recorder._previous_rank_truncation_count = 0
    recorder._lre_observe_facts_by_step = {}
    recorder._lre_query_facts_by_step = {}
    recorder._materialize_lre_observe_facts()
    facts = recorder._lre_query_facts_by_step[0]
    assert facts["rescue_count"] == facts["eigen_floor_rescue_count"] == 1
    assert facts["jitter_retry_count"] == 1
    assert facts["psd_jitter_used_last"] == 0.0
    assert facts["rescue_arithmetic_flops"] == 17


@pytest.mark.parametrize("jitter", [0.5, float("nan"), float("inf")])
def test_query_fact_materialisation_rejects_floor_with_nonzero_jitter(jitter: float) -> None:
    """A floor receipt cannot publish a nonzero or nonfinite accepted jitter."""

    recorder = object.__new__(UnifiedMeasurements)
    recorder._lre_observe_fact_steps = {0}
    recorder._lre_observe_fact_slots = {0: 0}
    recorder._lre_query_rank_by_step = {0: 1}
    recorder._lre_observe_i64_snapshots = torch.tensor([[1, 1, 0, 0]])
    recorder._lre_query_i64_snapshots = torch.tensor([[1, 1, 0, 0, 1, 1, 17]])
    recorder._lre_query_f64_snapshots = torch.tensor([[jitter, 0.5]], dtype=torch.float64)
    recorder._lre_factor_width_snapshots = torch.tensor([1])
    recorder._previous_projection_count = 0
    recorder._previous_rank_truncation_count = 0
    recorder._lre_observe_facts_by_step = {}
    recorder._lre_query_facts_by_step = {}
    recorder._materialize_lre_observe_facts()
    assert recorder._lre_query_facts_by_step == {}
    assert recorder._lre_query_errors_by_step[0]
    assert recorder._lre_observe_facts_by_step[0]["projection_count"] == 1
    assert recorder._previous_projection_count == 1
    assert recorder._previous_rank_truncation_count == 0


def test_lowrank_jacobi_fact_snapshot_and_deferred_reconciliation() -> None:
    """Keep separate query work values when equal retry counts are materialised."""

    recorder = object.__new__(UnifiedMeasurements)
    recorder._lre_observe_fact_steps = {0, 1}
    recorder._lre_observe_fact_slots = {0: 0, 1: 1}
    recorder._lre_query_rank_by_step = {0: 1, 1: 1}
    recorder._lre_observe_i64_snapshots = torch.tensor([[1, 1, 0, 0], [1, 2, 0, 0]])
    recorder._lre_query_i64_snapshots = torch.tensor([[1, 0, 0, 0, 1, 1, 17],
                                                       [1, 0, 0, 0, 1, 1, 33]])
    recorder._lre_query_f64_snapshots = torch.zeros((2, 2), dtype=torch.float64)
    recorder._lre_factor_width_snapshots = torch.tensor([1, 1])
    recorder._previous_projection_count = 0
    recorder._previous_rank_truncation_count = 0
    recorder._lre_observe_facts_by_step = {}
    recorder._lre_query_facts_by_step = {}

    recorder._materialize_lre_observe_facts()

    assert recorder._lre_query_facts_by_step[0]["rescue_arithmetic_flops"] == 17
    assert recorder._lre_query_facts_by_step[1]["rescue_arithmetic_flops"] == 33
    recorder._lre_query_i64_snapshots[:, 6] = 0
    assert recorder._lre_query_facts_by_step[0]["rescue_arithmetic_flops"] == 17
    assert recorder._lre_query_facts_by_step[1]["rescue_arithmetic_flops"] == 33


def _host_retry_recorder(capacity: int) -> UnifiedMeasurements:
    """Allocate host snapshot storage for isolated recorder reconciliation tests."""

    recorder = object.__new__(UnifiedMeasurements)
    recorder._flop_measurement_errors = []
    recorder._pending_completed_work = {}
    recorder._language_activity_rows = []
    recorder._device_step_activity = {}
    recorder._step_slots = {step: step for step in range(capacity)}
    recorder._step_outcomes = {}
    recorder._lre_observe_i64_snapshots = torch.zeros((capacity, 4), dtype=torch.int64)
    recorder._lre_query_i64_snapshots = torch.zeros((capacity, 7), dtype=torch.int64)
    recorder._lre_query_f64_snapshots = torch.zeros((capacity, 2), dtype=torch.float64)
    recorder._lre_factor_width_snapshots = torch.zeros(capacity, dtype=torch.int64)
    recorder._lre_observe_fact_steps = set()
    recorder._lre_observe_fact_slots = {}
    recorder._lre_query_rank_by_step = {}
    recorder._lre_observe_facts_by_step = {}
    recorder._lre_query_facts_by_step = {}
    recorder._temporal_fact_slots = {}
    recorder._previous_projection_count = 0
    recorder._previous_rank_truncation_count = 0
    return recorder


def _host_retry_owner(rank: Any, *, observation_width: int, retries: int, updates: int,
                      projection_count: int = 1, arithmetic: int = 17) -> SimpleNamespace:
    """Provide controlled CPU snapshots at the estimator capture boundary."""

    def _capture_step_telemetry(**kwargs: Any) -> bool:
        kwargs["observe_i64_destination"].copy_(torch.tensor([observation_width, projection_count, 0, 0]))
        kwargs["query_i64_destination"].copy_(torch.tensor([int(retries > 0), 0, 0, 0, updates, retries, arithmetic]))
        kwargs["query_f64_destination"].copy_(torch.tensor([100.0 if retries else 0.0, 0.0]))
        kwargs["factor_width_destination"].fill_(2 if rank else 0)
        return True

    return SimpleNamespace(r_max=rank, _capture_step_telemetry=_capture_step_telemetry)


def _host_runtime(owner: Any) -> SimpleNamespace:
    """Provide the CAT-owned telemetry boundary for host-only tests."""

    capture = getattr(owner, "_capture_step_telemetry", None)
    if capture is None:
        capture = owner._copy_step_telemetry
    return SimpleNamespace(
        estimator=owner,
        _capture_lowrank_telemetry=capture,
        _lowrank_query_rank=lambda: owner.r_max,
    )


def test_query_retry_reconciliation_uses_captured_query_rank() -> None:
    """Reconcile each buffered query against its owner's width, not observation width."""

    recorder = _host_retry_recorder(3)
    cases = ((3, 5, 1, 3), (2, 5, 2, 4), (0, 1, 0, 0))
    for step, (rank, observation_width, retries, updates) in enumerate(cases):
        owner = _host_retry_owner(rank, observation_width=observation_width, retries=retries,
                                  updates=updates, projection_count=step + 1)
        recorder._snapshot_lre_observe_facts(step=step, runtime=_host_runtime(owner))
    recorder._materialize_lre_observe_facts()

    assert [recorder._lre_query_facts_by_step[step]["jitter_retry_count"] for step in range(3)] == [1, 2, 0]
    assert recorder._lre_observe_facts_by_step[0]["signed_core_input_width"] == 5
    assert recorder._lre_observe_facts_by_step[0]["retained_rank"] == 2


@pytest.mark.parametrize(
                        ("rank", "updates", "message"),
                        [(3, 5, "LowRankDiagonal retry facts do not match jitter updates"),
                         (None, 3, "LowRankDiagonal retry facts require positive query rank"),
                         (-1, 3, "LowRankDiagonal retry facts require positive query rank"),
                         (True, 3, "LowRankDiagonal retry facts require positive query rank"),
                         (0, 0, "LowRankDiagonal retry facts require positive query rank")],
                        )
def test_query_retry_reconciliation_rejects_invalid_width_or_updates(
        rank: Any, updates: int, message: str,
        ) -> None:
    """Reject invalid retry widths and inconsistent work before publishing query facts."""

    recorder = _host_retry_recorder(1)
    owner = _host_retry_owner(rank, observation_width=5, retries=1, updates=updates)
    recorder._snapshot_lre_observe_facts(step=0, runtime=_host_runtime(owner))
    recorder._materialize_lre_observe_facts()
    assert recorder._lre_query_facts_by_step == {}
    assert recorder._lre_query_errors_by_step[0] == message
    assert recorder._lre_observe_facts_by_step[0]["projection_count"] == 1
    assert recorder._previous_projection_count == 1
    assert recorder._previous_rank_truncation_count == 0


def test_query_retry_rank_follows_resolved_config_and_captured_owner(monkeypatch: pytest.MonkeyPatch) -> None:
    """Carry the actual resolved LowRank option through the estimator capture owner."""

    from experiments.config import load_and_validate_config
    from experiments.workloads._reference import estimator_options
    from cat.estimators.base import _EstimatorRuntime as EstimatorRuntime
    from cat.estimators import lowrank_diagonal

    config = load_and_validate_config("configs/test-suite/linear_mnist/cat_ar0p1_lre_random_gradient_cpp/experiment.toml")
    options = estimator_options(config)
    rank = options.lowrank.r_max
    assert rank == config.cat.estimator["lowrank"]["r_max"] and rank > 0
    dimension = 2 * rank + 2
    class HostTorch:
        """Redirect constructor allocations and native calls to finite CPU fakes."""

        cuda = SimpleNamespace(is_available=lambda: True)
        ops = SimpleNamespace(CAT=SimpleNamespace(lowrank_state_token_out=lambda *args: None))

        def __getattr__(self, name: str) -> Any:
            original = getattr(torch, name)
            if name not in {"zeros", "ones", "empty", "full", "tensor"}:
                return original

            def allocate(*args: Any, **kwargs: Any) -> Any:
                if "device" in kwargs:
                    kwargs["device"] = "cpu"
                return original(*args, **kwargs)

            return allocate

    monkeypatch.setattr(lowrank_diagonal, "torch", HostTorch())
    monkeypatch.setattr(lowrank_diagonal.build, "ensure_lowrank_extension_loaded", lambda *args: None)
    monkeypatch.setattr(lowrank_diagonal, "require_registered_ops", lambda *args: None)
    monkeypatch.setattr(lowrank_diagonal, "require_cuda_tensor", lambda *args, **kwargs: None)
    monkeypatch.setattr(lowrank_diagonal.build, "query_workspace_sizes", lambda *args, **kwargs: {
        "algorithm_workspace_bytes": 0, "solver_workspace_bytes": 0,
    })
    owner = lowrank_diagonal.LowRankDiagonalEstimator(
        dimension, options=options, runtime=EstimatorRuntime(device=torch.device("cuda")),
    )
    assert owner.r_max == rank
    fake_capture = _host_retry_owner(rank, observation_width=rank + 1, retries=1, updates=rank)
    monkeypatch.setattr(owner, "_copy_step_telemetry", fake_capture._capture_step_telemetry)
    recorder = _host_retry_recorder(1)
    recorder.config = config
    recorder._snapshot_lre_observe_facts(step=0, runtime=_host_runtime(owner))
    recorder._materialize_lre_observe_facts()
    assert recorder._lre_query_facts_by_step[0]["jitter_retry_count"] == 1


def test_query_retry_deferred_provider_reports_actual_flops() -> None:
    """Forward per-step materialised facts and accumulate each provider result once."""

    from cat.flops import build_step_flops
    from experiments.metrics.timing import _DeferredStepFlops

    recorder = _host_retry_recorder(2)
    recorder._step_activity = {}
    recorder._deferred_calculated_step_flops = []
    recorder._calculated_flop_rows = []
    recorder._training_flops = 0
    received: list[tuple[int, dict[str, Any]]] = []

    def provider(**kwargs: Any) -> Any:
        step = kwargs["step"]
        received.append((step, dict(kwargs["selection"].diagnostics.lre_query_facts)))
        return build_step_flops(operation_flops={"query": 17 + step},
                                operation_sections={"query": "estimate_dormant"},
                                physical_norm_flops=0)

    for step in range(2):
        owner = _host_retry_owner(3, observation_width=5, retries=1, updates=3,
                                  projection_count=step + 1, arithmetic=17 + step)
        runtime = _host_runtime(owner)
        recorder._snapshot_lre_observe_facts(step=step, runtime=runtime)
        recorder._step_activity[step] = {"realised_active_coordinate_count": 4,
                                         "realised_dormant_coordinate_count": 4,
                                         "realised_forced_coordinate_count": 0}
        recorder._deferred_calculated_step_flops.append(
            _DeferredStepFlops(step=step, examples=1,
                               selection=SimpleNamespace(diagnostics=SimpleNamespace()),
                               estimate=None, step_flops_provider=provider))
    recorder._materialize_lre_observe_facts()
    recorder._materialize_deferred_calculated_step_flops()
    recorder._materialize_deferred_calculated_step_flops()

    assert [step for step, _ in received] == [0, 1]
    for step, facts in received:
        assert (facts["rescue_count"], facts["jitter_retry_count"], facts["psd_jitter_used_last"],
                facts["rescue_arithmetic_flops"]) == (1, 1, 100.0, 17 + step)
    assert [row["section_flops"]["estimate_dormant"] for row in recorder._calculated_flop_rows] == [17, 18]
    assert [row["step_flops"] for row in recorder._calculated_flop_rows] == [17, 18]
    assert [row["training_flops"] for row in recorder._calculated_flop_rows] == [17, 35]


def test_language_summary_reports_token_throughput_from_completed_tokens() -> None:
    source = inspect.getsource(UnifiedMeasurements.finalize)
    assert '"throughput_tokens_per_second"' in source
    assert "self._completed_tokens / wall_time_seconds" in source


def test_ws007_measurement_geometry_reads_are_private_and_complete() -> None:
    """The five measurement methods read private geometry without public maps."""

    method_names = (
        "_aggregate_minimum_constraint_applied",
        "_runtime_total_coordinates",
        "_runtime_candidate_coordinates",
        "_runtime_unit_count",
        "_runtime_forced_coordinates",
    )
    for method_name in method_names:
        source = inspect.getsource(getattr(UnifiedMeasurements, method_name))
        tree = ast.parse(textwrap.dedent(source))
        attribute_names = {
            node.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute)
        }
        assert "selector_" + "state" not in source
        assert "parameter_map" not in source
        assert "parameter_map" not in attribute_names


def test_ws007_measurements_keep_total_coordinates_outside_runtime_geometry() -> None:
    """The total coordinate denominator does not come from CAT private geometry."""

    recorder = object.__new__(UnifiedMeasurements)
    recorder.workload = SimpleNamespace()
    recorder._workload_total_coordinates = 10
    runtime = SimpleNamespace(
        report=lambda: {
            "selection": {
                "candidate_coordinate_count": 4,
                "unit_count": 2,
                "forced_active_coordinate_count": 1,
            }
        },
        selector=SimpleNamespace(_native_minimum_per_stratum=1),
    )

    assert recorder._aggregate_minimum_constraint_applied(runtime) is True
    assert recorder._runtime_total_coordinates(runtime) == 10
    assert recorder._runtime_candidate_coordinates(runtime) == 4
    assert recorder._runtime_unit_count(runtime) == 2
    assert recorder._runtime_forced_coordinates(runtime) == 1

    workload_only_runtime = SimpleNamespace()
    assert recorder._aggregate_minimum_constraint_applied(workload_only_runtime) is False
    assert recorder._runtime_total_coordinates(workload_only_runtime) == 10
    assert recorder._runtime_candidate_coordinates(workload_only_runtime) == 10
    assert recorder._runtime_unit_count(workload_only_runtime) == 0
    assert recorder._runtime_forced_coordinates(workload_only_runtime) == 0

    empty_recorder = object.__new__(UnifiedMeasurements)
    empty_recorder.workload = SimpleNamespace()
    empty_recorder._workload_total_coordinates = None
    assert empty_recorder._aggregate_minimum_constraint_applied(None) is False
    assert empty_recorder._runtime_total_coordinates(None) is None
    assert empty_recorder._runtime_candidate_coordinates(None) is None
    assert empty_recorder._runtime_unit_count(None) == 0
    assert empty_recorder._runtime_forced_coordinates(None) == 0


def test_measurements_use_public_cat_options_and_selector() -> None:
    """Measurement activity reads setup state through CAT's public properties."""

    import inspect
    from experiments import measurements

    source = inspect.getsource(measurements.UnifiedMeasurements)

    assert 'getattr(runtime, "_selector"' not in source
    assert 'getattr(runtime, "_options"' not in source


def test_measurements_cache_public_selection_facts_before_step() -> None:
    """Step capture does not call the public report after timing starts."""

    recorder = object.__new__(UnifiedMeasurements)
    recorder._static_selection_reports = {}
    recorder._started = False
    runtime = SimpleNamespace(
        report=lambda: {"selection": {"candidate_coordinate_count": 4}},
    )

    assert recorder._runtime_candidate_coordinates(runtime) == 4
    recorder._started = True
    runtime.report = lambda: (_ for _ in ()).throw(AssertionError("report called during step"))
    assert recorder._runtime_candidate_coordinates(runtime) == 4


def test_runtime_selection_report_uses_setup_geometry_before_first_selection() -> None:
    """Federated setup reporting must not require a completed CAT selection."""

    recorder = object.__new__(UnifiedMeasurements)
    recorder._static_selection_reports = {}
    recorder._started = False
    runtime = SimpleNamespace(
        geometry=SimpleNamespace(
            candidate_indices=(1, 2, 3),
            forced_indices=(0,),
            total_coordinates=4,
            units=(SimpleNamespace(coordinate_cost=3),),
        ),
        selector=SimpleNamespace(max_unit_coordinate_cost=3),
        report=lambda: (_ for _ in ()).throw(AssertionError("report called before selection")),
    )

    assert recorder._runtime_candidate_coordinates(runtime) == 3
    assert recorder._runtime_forced_coordinates(runtime) == 1
    assert recorder._runtime_unit_count(runtime) == 1


def test_sparse_conformance_is_not_applicable_for_a_missing_dense_guard() -> None:
    """A placeholder dense-guard key must not create a false sparse claim."""

    recorder = object.__new__(UnifiedMeasurements)

    assert recorder._sparse_conformance_applicable(
        private={"_dense_guard": None},
        flops_applicable=True,
    ) is False

    assert recorder._sparse_conformance_applicable(
        private={"_dense_guard": {"passed": True}},
        flops_applicable=True,
    ) is True


def test_lowrank_retry_count_uses_executed_operation_fact() -> None:
    """LowRank retry facts must come from native operation facts."""

    source = Path("src/cat/estimators/lowrank_diagonal.py").read_text(encoding="utf-8")

    assert "LOWRANK_QUERY_JITTER_DIAGONAL_UPDATE_FACT_SLOT" in source
    assert "LOWRANK_QUERY_JITTER_RETRY_FACT_SLOT" in source
    assert "_resolve_jitter_retry_count" not in source
    assert "psd_options" not in source


def test_generic_estimator_health_preserves_non_gaussian_report_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    """Generic health rows retain the estimator-specific scientific output contract."""

    summary = SimpleNamespace(state_digest="state", factor_width=0, observation_count=256)
    monkeypatch.setattr("experiments.metrics.evidence.summarize_estimator_state", lambda estimator: summary)
    estimator = SimpleNamespace(
        report=lambda: {
            "student_t_nu": 5.0,
            "conditional_samples": 64,
            "empirical_forward_cdf_id": "empirical_forward_cdf",
        }
    )

    health = _generic_health(estimator, completed_global_step=255, checkpoint_id="checkpoint_255")

    assert health["student_t_nu"] == 5.0
    assert health["conditional_samples"] == 64
    assert health["empirical_forward_cdf_id"] == "empirical_forward_cdf"
    assert health["fit_state_sha256"] == "state"


def test_runtime_evidence_identifies_catstep_history_estimator(monkeypatch: pytest.MonkeyPatch) -> None:
    """CATStep evidence uses the estimator option name when CATOptions has no estimator name."""

    monkeypatch.setattr(
        "experiments.metrics.evidence.summarize_estimator_state",
        lambda estimator: SimpleNamespace(state_digest="history-state", factor_width=16, observation_count=40),
    )
    estimator = SimpleNamespace(
        options=SimpleNamespace(name="history_svd_ridge"),
        report=lambda: {
            "history_numerical_rank": 16,
            "retained_history_rows": 40,
            "history_length": 256,
            "ridge": 1.0e-6,
        },
    )
    runtime = SimpleNamespace(
        estimator=estimator,
        options=SimpleNamespace(),
    )

    evidence = runtime_checkpoint_evidence(runtime, completed_global_step=40, checkpoint_id=None)

    assert evidence["estimator_health"]["history_numerical_rank"] == 16
    assert evidence["estimator_health"]["retained_history_rows"] == 40
    assert evidence["psd_report"]["history_length"] == 256


def test_runtime_evidence_rejects_missing_public_estimator_name() -> None:
    runtime = SimpleNamespace(estimator=SimpleNamespace(options=SimpleNamespace()))

    with pytest.raises(CATConfigurationError, match="estimator name"):
        runtime_checkpoint_evidence(runtime, completed_global_step=40, checkpoint_id=None)


@pytest.mark.parametrize("step", [-1, True, 1.5])
def test_runtime_evidence_validates_step_without_runtime(step: object) -> None:
    with pytest.raises(ValueError, match="non-negative integer"):
        runtime_checkpoint_evidence(None, completed_global_step=step, checkpoint_id=None)


def test_lowrank_health_preserves_historical_runtime_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    """Estimator-health rows retain produced runtime fields instead of rebuilding them."""

    summary = SimpleNamespace(state_digest="state")
    historical = {
        "observation_count": 7,
        "factor_width": 3,
        "rank_projection_block_fidelity": False,
        "solve_clamp_fraction_fidelity": True,
        "projection_AA_residual_fro_last": 0.25,
        "projection_AA_residual_fro_max": 0.5,
        "projection_marginal_residual_last": 0.75,
        "projection_marginal_residual_max": 1.0,
        "raw_target_trace_last": 12.0,
        "committed_trace_last": 11.5,
        "diagonal_min": 0.01,
        "diagonal_max": 4.0,
        "conditional_solve_call_count": 2,
        "projection_ridge": 0.375,
        "solve_clamp_fraction": 0.125,
        "psd_jitter_used_last": 0.125,
        "psd_condition_M_last": 9.0,
    }
    monkeypatch.setattr("experiments.metrics.evidence.summarize_estimator_state", lambda estimator: summary)
    estimator = SimpleNamespace(
        report=lambda: {
            **historical,
            "rank_projection_block_fidelity": False,
            "rank_projection_block_fidelity_step": False,
            "factor_width": historical["factor_width"],
            "solve_metrics_applicable": True,
            "committed_trace_last": historical["committed_trace_last"],
        },
        D=None,
        U_storage=None,
        dimension=8,
    )

    health = _lowrank_health(estimator, completed_global_step=7, checkpoint_id="checkpoint_7")

    for field, value in historical.items():
        assert health[field] == value
    assert health["applicability"] == "invalid"
    assert health["reason_codes"] == ["rank_projection_block_fidelity_failed"]


@pytest.mark.cuda
def test_selected_index_staging_accepts_prefix_shorter_than_reserved_capacity(tmp_path: Path) -> None:
    """A compact staging buffer may reserve more entries than one step selects."""

    assert torch.cuda.is_available()
    recorder = UnifiedMeasurements(
        tmp_path,
        event_capacity=1,
        workload=_public_workload(8),
    )
    recorder._selected_index_snapshots = torch.full(
        (1, 4),
        -1,
        dtype=torch.int64,
        device="cuda",
    )
    recorder._active_count_snapshots = torch.zeros(1, dtype=torch.int64, device="cuda")
    recorder._step_slots[0] = 0
    recorder._slot_steps[0] = 0
    selected = torch.tensor([2, 5, -1, -1], dtype=torch.int64, device="cuda")
    recorder._active_count_snapshots[0] = 2

    slot = recorder._snapshot_selected_indices(step=0, value=selected)
    activity = _DeviceStepActivity(
        active_count_slot=0,
        dormant_count_slot=0,
        selected_index_slot=slot,
        selected_unit_mask_slot=None,
        whole_unit_overshoot_slot=None,
        unsupported_count_names=(),
        unsupported_aggregate_names=(),
        aggregate_selector_kind=None,
        aggregate_ids_selected=(),
        aggregate_unit_ids=(),
        aggregate_budget_overshoot_reason=None,
        aggregate_minimum_constraint_applied=False,
        forced_count=0,
        total_count=8,
        candidate_count=8,
        requested_active_ratio=0.25,
        requested_active_count=2,
        flat_indices_selected=None,
        unit_count=0,
        host_selected_unit_count=None,
        host_whole_unit_overshoot=None,
        warmup_step=False,
        full_active=False,
    )

    assert list(recorder._materialize_selected_indices(activity)) == [2, 5]


def test_activity_rows_omit_full_active_index_materialisation() -> None:
    """Full-active counts describe membership without serialising every coordinate."""

    recorder = UnifiedMeasurements.__new__(UnifiedMeasurements)
    recorder._aggregate_ids_selected = lambda activity: activity.aggregate_ids_selected
    base = {
        "active": 3,
        "dormant": 0,
        "forced_count": 0,
        "total_count": 3,
        "candidate_count": 3,
        "requested_active_ratio": None,
        "requested_active_count": None,
        "flat_indices_selected": (0, 1, 2),
        "aggregate_ids_selected": (),
        "host_selected_unit_count": 0,
        "host_whole_unit_overshoot": 0,
        "aggregate_whole_unit_overshoot": 0,
        "aggregate_budget_overshoot_reason": None,
        "aggregate_minimum_constraint_applied": False,
        "aggregate_selector_kind": None,
        "unit_count": 0,
        "warmup_step": False,
    }
    full = SimpleNamespace(**base, full_active=True)
    sparse = SimpleNamespace(**base, full_active=False)

    full_row = recorder._activity_row_from_counts(active=3, dormant=0, activity=full)
    sparse_row = recorder._activity_row_from_counts(active=3, dormant=0, activity=sparse)

    assert full_row["full_active"] is True
    assert full_row["flat_indices_selected"] is None
    assert sparse_row["flat_indices_selected"] == [0, 1, 2]


def test_activity_rows_omit_coordinate_lists_for_aggregate_selection() -> None:
    """Aggregate unit IDs describe membership without repeating every coordinate."""

    recorder = UnifiedMeasurements.__new__(UnifiedMeasurements)
    recorder._aggregate_ids_selected = lambda activity: activity.aggregate_ids_selected
    activity = SimpleNamespace(
        active=3,
        dormant=5,
        forced_count=0,
        total_count=8,
        candidate_count=8,
        requested_active_ratio=0.25,
        requested_active_count=2,
        flat_indices_selected=tuple(range(3)),
        aggregate_ids_selected=("linear_row:0",),
        host_selected_unit_count=1,
        host_whole_unit_overshoot=0,
        aggregate_whole_unit_overshoot=0,
        aggregate_budget_overshoot_reason=None,
        aggregate_minimum_constraint_applied=False,
        aggregate_selector_kind="linear_row",
        unit_count=2,
        warmup_step=False,
        full_active=False,
    )

    row = recorder._activity_row_from_counts(active=3, dormant=5, activity=activity)

    assert row["aggregate_ids_selected"] == ("linear_row:0",)
    assert row["flat_indices_selected"] is None


@pytest.mark.cuda
def test_ws007_cuda_copies_are_inside_final_section_and_reuse_slots(tmp_path: Path) -> None:
    """Real CUDA events contain snapshot copies and exclude them from estimator time."""
    assert torch.cuda.is_available()
    recorder = UnifiedMeasurements(
                                    tmp_path, event_capacity=1,
                                    workload=_public_workload(8),
                                    )
    count = torch.tensor(3, dtype=torch.int64, device="cuda")
    def _capture_step_telemetry(**kwargs: Any) -> bool:
        """Populate recorder-owned destinations through the estimator boundary."""

        kwargs["observe_i64_destination"].zero_()
        kwargs["query_i64_destination"].zero_()
        kwargs["query_f64_destination"].zero_()
        kwargs["factor_width_destination"].fill_(1)
        return True

    runtime = SimpleNamespace(
        estimator=SimpleNamespace(r_max=1, _capture_step_telemetry=_capture_step_telemetry),
        _lowrank_query_rank=lambda: 1,
        _capture_lowrank_telemetry=lambda **kwargs: _capture_step_telemetry(**kwargs),
    )
    copy_begin = torch.cuda.Event(enable_timing=True)
    copy_end = torch.cuda.Event(enable_timing=True)
    recorder.begin_trajectory()
    for step in range(3):
        recorder.begin_step(step)
        for section in CANONICAL_SECTION_IDS[:-1]:
            recorder.begin_section(section, step)
            recorder.end_section(section, step, outcome="completed")
        recorder.begin_section("observe_active", step)
        recorder.record_observe_operation_succeeded(step)
        copy_begin.record()
        recorder._snapshot_selector_count(
                                        step=step, value=count, name="active_count_device",
                                        buffer_name="_active_count_snapshots",
                                        )
        recorder._snapshot_lre_observe_facts(step=step, runtime=runtime)
        copy_end.record()
        recorder.end_section("observe_active", step, outcome="completed")
        recorder.end_step(step, outcome="completed")
        recorder.record_completed_work(step=step, examples=0)
        recorder._flush_completed_prefix(step + 1, synchronize=True)
        torch.cuda.synchronize()

        boundaries = recorder._boundary_events[0]
        assert boundaries[-3].elapsed_time(copy_begin) >= 0.0
        assert copy_begin.elapsed_time(copy_end) >= 0.0
        assert copy_end.elapsed_time(boundaries[-1]) >= 0.0
        assert copy_begin.elapsed_time(recorder._observe_events[0][1]) >= 0.0
        assert sum(start.elapsed_time(end) for start, end in zip(boundaries, boundaries[1:])) == pytest.approx(
                        boundaries[0].elapsed_time(boundaries[-1]), abs=0.01,
                        )
        assert recorder._active_count_snapshots[0].item() == 3
        assert recorder._lre_factor_width_snapshots[0].item() == 1
    recorder.end_trajectory(outcome="completed")


@pytest.mark.cuda
@pytest.mark.parametrize(
                        ("attribute", "width", "error"),
                        (
                            ("observe_i64", 21, "observe_i64 must contain exactly 22 elements"),
                            ("observe_i64", 23, "observe_i64 must contain exactly 22 elements"),
                            ("observe_f64", 18, "observe_f64 must contain exactly 19 elements"),
                            ("observe_f64", 20, "observe_f64 must contain exactly 19 elements"),
                            ),
                        )
def test_lowrank_recorder_rejects_noncanonical_observation_lengths(
                                                                    tmp_path: Path,
                                                                    attribute: str,
                                                                    width: int,
                                                                    error: str,
                                                                    ) -> None:
    """Measurement capture accepts only the canonical observation ABI lengths."""

    assert torch.cuda.is_available()
    recorder = UnifiedMeasurements(
                                    tmp_path, event_capacity=1,
                                    workload=_public_workload(8),
                                    )
    def _capture_step_telemetry(**kwargs: Any) -> bool:
        """Represent estimator-owned validation for one malformed source case."""

        raise RuntimeError(error)

    estimator = SimpleNamespace(
        _capture_step_telemetry=_capture_step_telemetry,
        _lowrank_query_rank=lambda: None,
    )
    recorder.begin_trajectory()
    recorder.begin_step(0)

    with pytest.raises(RuntimeError, match=error):
        recorder._snapshot_lre_observe_facts(step=0, runtime=_host_runtime(estimator))


@pytest.mark.cuda
def test_ws007_device_snapshot_rejects_completed_step(tmp_path: Path) -> None:
    """A closed step cannot enqueue a measurement copy outside its event interval."""
    assert torch.cuda.is_available()
    recorder = UnifiedMeasurements(
                                    tmp_path, event_capacity=1,
                                    workload=_public_workload(8),
                                    )
    count = torch.tensor(3, dtype=torch.int64, device="cuda")
    recorder.begin_trajectory()
    recorder.begin_step(0)
    for section in CANONICAL_SECTION_IDS:
        recorder.begin_section(section, 0)
        recorder.end_section(section, 0, outcome="completed")
    recorder.end_step(0, outcome="completed")

    with pytest.raises(RuntimeError, match="completed step"):
        recorder._snapshot_selector_count(
                                        step=0, value=count, name="active_count_device",
                                        buffer_name="_active_count_snapshots",
                                        )
    recorder.end_trajectory(outcome="completed")


def test_all_deferred_device_snapshot_paths_guard_completed_steps() -> None:
    """Every scientific device-copy helper rejects work after the complete-step end event."""

    import inspect

    for name in (
        "_snapshot_selector_count",
        "_snapshot_selected_unit_mask",
        "_snapshot_lre_observe_facts",
    ):
        source = inspect.getsource(getattr(UnifiedMeasurements, name))
        assert "if step in self._step_outcomes" in source


def _flop_row(section: str, value: int, *, step_flops: int | None = None) -> dict[str, object]:
    """Return one reducer row with explicit operation ownership."""

    return {
        "global_step": 0,
        "operation_flops": {"op": value},
        "operation_sections": {"op": section},
        "section_flops": {section: value},
        "step_flops": value if step_flops is None else step_flops,
        "physical_norm_flops": 0,
    }


@pytest.mark.parametrize("case", ["section_missing", "section_missing_apply", "section_negative", "section_bool",
                                   "section_overflow", "section_mismatch", "step_string", "step_negative",
                                   "step_mismatch", "section_category_overflow", "section_prefix_overflow"])
def test_provider_ingestion_checked_row(case: str) -> None:
    """Keep checked provider facts when one declared field cannot reconcile."""
    from cat.flops import StepFlops

    recorder = object.__new__(UnifiedMeasurements)
    recorder._flop_measurement_errors = []
    recorder._calculated_flop_rows = []
    recorder._flushed_step_rows = {}
    recorder._training_flops = 0
    operations = {f"op_{section}": 1 for section in CANONICAL_SECTION_IDS}
    owners = {f"op_{section}": section for section in CANONICAL_SECTION_IDS}
    sections = {section: 1 for section in CANONICAL_SECTION_IDS}
    step_total = 10
    if case == "section_missing":
        del sections["forward"]
    elif case == "section_missing_apply":
        del sections["apply_update"]
    elif case == "section_negative":
        sections["forward"] = -1
    elif case == "section_bool":
        sections["forward"] = True
    elif case == "section_overflow":
        sections["forward"] = 2**63
    elif case == "section_mismatch":
        sections["forward"] = 2
    elif case == "step_string":
        step_total = "bad"
    elif case == "step_negative":
        step_total = -1
    elif case in {"section_category_overflow", "section_prefix_overflow"}:
        operations["op_forward"] = sections["forward"] = 2**63 - 1
        step_total = 2**63 - 1
        if case == "section_prefix_overflow":
            for section in CANONICAL_SECTION_IDS:
                if section != "forward":
                    operations[f"op_{section}"] = sections[section] = 0
            recorder._training_flops = 1
    else:
        step_total = 11
    malformed = object.__new__(StepFlops)
    object.__setattr__(malformed, "operation_flops", operations)
    object.__setattr__(malformed, "operation_sections", owners)
    object.__setattr__(malformed, "section_flops", sections)
    object.__setattr__(malformed, "step_flops", step_total)
    object.__setattr__(malformed, "physical_norm_flops", 0)
    recorder._record_provider_step_flops(step=1, step_flops=malformed)
    row = recorder._calculated_flop_rows[0]
    assert row["step_flops"] == (2**63 - 1 if case == "section_prefix_overflow" else None)
    assert row["operation_flops"] == operations
    assert row["operation_sections"] == owners
    assert row["physical_norm_flops"] == 0
    if case in {"section_missing", "section_negative", "section_bool", "section_overflow", "section_mismatch"}:
        assert row["section_flops"]["forward"] is None
    elif case == "section_missing_apply":
        assert row["section_flops"]["apply_update"] is None
    assert recorder._flop_measurement_errors


def test_flop_reducer_accepts_zero_section_counts() -> None:
    result = reduce_calculated_flops(
        [
            {
                "global_step": 0,
                "operation_flops": {},
                "operation_sections": {},
                "section_flops": {"select_active": 0, "estimate_dormant": 0},
                "step_flops": 0,
                "physical_norm_flops": 0,
            }
        ],
        applicable_sections=("select_active", "estimate_dormant"),
        training_flops=0,
    )

    assert result.training_flops == 0
    assert result.steps[0]["step_flops"] == 0


@pytest.mark.parametrize("extra", [("loss", 0), ("loss", 1), ("loss", -1), ("loss", True),
                                    ("loss", 1.0), ("loss", 2**63), ("unknown", 0), ("unknown", 1)])
def test_recorder_strict_reducer_subset_extra_sections(extra: tuple[str, Any]) -> None:
    """The private subset route retains the strict reducer's extra-section rules."""
    recorder = object.__new__(UnifiedMeasurements)
    recorder.workload = None
    recorder.config = None
    recorder._flop_measurement_errors = []
    recorder._lowrank_flop_error = None
    recorder._temporal_flop_error = None
    recorder._calculated_flop_rows = []
    recorder._training_flops = 3
    sections = {"forward": 3, extra[0]: extra[1]}
    row = {"global_step": 0, "operation_flops": {"op": 3}, "operation_sections": {"op": "forward"},
           "section_flops": sections, "step_flops": 3, "physical_norm_flops": 0}
    reasons: list[str] = []
    summary, rows = recorder._flop_summary({"_calculated_flop_rows": [row],
                                             "_applicable_flop_sections": ("forward",),
                                             "_training_flops": 3}, reasons)
    if extra == ("loss", 0):
        assert summary["training_flops"] == 3
        assert rows[0]["section_flops"] == sections
        assert not reasons
    else:
        assert summary["training_flops"] is None
        assert not rows
        assert reasons == ["calculated_flop_reduction_failed"]


@pytest.mark.parametrize("case", ["unknown", "partial", "provider_error", "prefix_overflow"])
def test_provider_private_prefix_retains_confirmed_rows(case: str) -> None:
    """Preserve the first prefix and retain null after each unknown or overflow."""
    from cat.flops import FlopCountError, build_partial_step_flops, build_step_flops

    recorder = object.__new__(UnifiedMeasurements)
    recorder._flop_measurement_errors = []
    recorder._calculated_flop_rows = []
    recorder._training_flops = 0

    def complete(count: int) -> Any:
        """Build one checked host-only provider row."""
        return build_step_flops(operation_flops={"op": count}, operation_sections={"op": "forward"},
                                physical_norm_flops=0)

    first = 2**63 - 1 if case == "prefix_overflow" else 3
    recorder._record_provider_step_flops(step=0, step_flops=complete(first))
    if case == "partial":
        partial = build_partial_step_flops(operation_flops={}, operation_sections={},
                    complete_sections=tuple(name for name in CANONICAL_SECTION_IDS if name != "forward"),
                    missing_components=(("missing_forward", "forward", "unavailable"),), physical_norm_flops=0)
        recorder._record_provider_step_flops(step=1, step_flops=partial)
    elif case == "provider_error":
        recorder._record_numeric_flop_error(1, FlopCountError("provider_count", -1))
    else:
        recorder._record_provider_step_flops(step=1, step_flops=complete(1) if case == "prefix_overflow" else None)
    recorder._record_provider_step_flops(step=2, step_flops=complete(2))
    assert [row["training_flops"] for row in recorder._calculated_flop_rows] == [first, None, None]
    assert [row["step_flops"] for row in recorder._calculated_flop_rows] == [first, 1 if case == "prefix_overflow" else None, 2]


@pytest.mark.parametrize("extra", [("", 0), (1, 0), ("extra", {"unsupported": 1})])
def test_provider_extra_unsupported_fails_loudly(extra: tuple[Any, Any]) -> None:
    """Reject unsupported extra keys and values without inventing observations."""
    from cat.flops import StepFlops, build_step_flops

    def raw_step(operation_flops: Any, operation_sections: Any, section_flops: Any,
                 step_flops: Any, physical_norm_flops: Any) -> StepFlops:
        value = object.__new__(StepFlops)
        object.__setattr__(value, "operation_flops", operation_flops)
        object.__setattr__(value, "operation_sections", operation_sections)
        object.__setattr__(value, "section_flops", section_flops)
        object.__setattr__(value, "step_flops", step_flops)
        object.__setattr__(value, "physical_norm_flops", physical_norm_flops)
        return value

    recorder = object.__new__(UnifiedMeasurements)
    recorder._flop_measurement_errors = []
    recorder._calculated_flop_rows = []
    recorder._training_flops = 0
    row = build_step_flops(operation_flops={}, operation_sections={}, physical_norm_flops=0)
    sections = dict(row.section_flops)
    sections[extra[0]] = extra[1]
    with pytest.raises(TypeError):
        recorder._record_provider_step_flops(step=0, step_flops=raw_step(
            row.operation_flops, row.operation_sections, sections, row.step_flops, 0))


@pytest.mark.parametrize("case", ["missing_first", "missing_middle", "private_order", "overflow", "duplicate", "outside"])
def test_finalised_private_flop_prefix_order(tmp_path: Path, case: str) -> None:
    """Finalise confirmed host rows in step order and retain checked prefixes."""
    import json
    from tests.experiments.test_outputs import _finalized_recorder, _one_step_flops, _public_workload

    root = tmp_path / "result"
    root.mkdir()
    workload = _public_workload(1)
    workload.step_flops = _one_step_flops
    metrics: dict[str, Any] = {"validation_accuracy": 0.5}
    record = True
    record_steps = (1, 2) if case == "missing_first" else (0, 2)
    if case in {"private_order", "overflow", "duplicate", "outside"}:
        record = False
        rows = []
        for step in range(3):
            value = 2**63 - 1 if case == "overflow" and step == 0 else 1
            sections = {name: 0 for name in CANONICAL_SECTION_IDS}
            sections["forward"] = value
            rows.append({"global_step": step, "operation_flops": {"op": value},
                         "operation_sections": {"op": "forward"}, "section_flops": sections,
                         "step_flops": value, "physical_norm_flops": 0})
        if case == "duplicate":
            rows[1]["global_step"] = 0
        elif case == "outside":
            rows[1]["global_step"] = 5
        metrics.update({"_calculated_flop_rows": list(reversed(rows)),
                        "_applicable_flop_sections": CANONICAL_SECTION_IDS, "_training_flops": 0})
    if case in {"duplicate", "outside"}:
        with pytest.raises(RuntimeError, match="confirmed prefix"):
            _finalized_recorder(root, metrics, workload=workload, record_flops=record,
                                steps=3, protocol_id="mnist_linear")
        return
    recorder = _finalized_recorder(root, metrics, workload=workload, record_flops=record,
                                   record_flop_steps=record_steps, steps=3, protocol_id="mnist_linear",
                                   checkpoint_steps=(1, 2))
    expected = {"missing_first": [None, None, None], "missing_middle": [10, None, None],
                "private_order": [1, 2, 3], "overflow": [2**63 - 1, None, None]}[case]
    assert [row["global_step"] for row in recorder._calculated_flop_rows] == [0, 1, 2]
    assert [row["training_flops"] for row in recorder._calculated_flop_rows] == expected
    assert recorder._training_flops == expected[-1]
    public = [json.loads(line) for line in (root / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    checkpoints = [json.loads(line) for line in (root / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all("training_flops" not in row for row in public)
    assert summary["flops"]["training_flops"] == expected[-1]
    assert [row["cumulative_training_flops_at_checkpoint"] for row in checkpoints
            if row["row_type"] == "checkpoint"] == expected[:2]


@pytest.mark.parametrize("case", ["missing_first", "sorted_overflow", "provider_training", "collision", "private_gap",
                                  "category_trajectory", "physical_overflow", "unknown_category"])
def test_finalised_prefix_overflow_reconciliation(tmp_path: Path, case: str) -> None:
    """Keep sorted prefixes and independent provider and aggregate errors through reuse."""
    import json
    import shutil
    from cat.flops import FlopCountError, StepFlops, build_partial_step_flops
    from experiments.config import load_and_validate_config
    from experiments.outputs import (ExistingResultError, finalize_ordinary_completed_result,
                                     load_ordinary_status, ordinary_required_artifacts, sha256_file,
                                     verify_ordinary_reusable_or_block, write_json_atomic)
    from tests.experiments.test_outputs import _finalized_recorder, _public_workload, _terminal_metadata, _write_ordinary_test_provenance

    maximum = 2**63 - 1
    config = load_and_validate_config(Path("configs/test-suite/linear_mnist/baseline_torch/experiment.toml"))
    required = ordinary_required_artifacts(snapshots=True)
    root = tmp_path / "result"
    root.mkdir()
    workload = _public_workload(1)

    def raw_step(operation_flops: Any, operation_sections: Any, section_flops: Any,
                 step_flops: Any, physical_norm_flops: Any) -> StepFlops:
        value = object.__new__(StepFlops)
        object.__setattr__(value, "operation_flops", operation_flops)
        object.__setattr__(value, "operation_sections", operation_sections)
        object.__setattr__(value, "section_flops", section_flops)
        object.__setattr__(value, "step_flops", step_flops)
        object.__setattr__(value, "physical_norm_flops", physical_norm_flops)
        return value

    def provider(**kwargs: Any) -> Any:
        """Return checked host rows or a real provider count error."""
        step = kwargs["step"]
        if step == 0 and case in {"provider_training", "collision"}:
            raise FlopCountError("training_flops" if case == "provider_training" else "model_training_flops", -1)
        if step == 0 and case == "unknown_category":
            return build_partial_step_flops(operation_flops={}, operation_sections={},
                complete_sections=tuple(name for name in CANONICAL_SECTION_IDS if name != "forward"),
                missing_components=(("missing_forward", "forward", "unavailable"),), physical_norm_flops=0)
        sections = {name: 0 for name in CANONICAL_SECTION_IDS}
        sections["forward"] = maximum if (step == 1 and case in {"missing_first", "collision", "provider_training", "unknown_category"}) or (step == 0 and case in {"sorted_overflow", "category_trajectory"}) else 10
        if case == "physical_overflow" or (case == "category_trajectory" and step == 1):
            sections["forward"] = 1
        if step == 1 and case in {"collision", "provider_training"}:
            sections["loss"] = 1
        operations = {name: value for name, value in sections.items()}
        if step == 2 and case in {"physical_overflow", "category_trajectory"}:
            sections["extra"] = 0
        physical = (maximum if step == 0 else 1 if step == 1 else 0) if case == "physical_overflow" else 0
        return raw_step(operations, {name: name for name in operations}, sections,
                        min(sum(sections.values()), maximum), physical)

    workload.step_flops = provider
    metrics: dict[str, Any] = {"validation_accuracy": 0.5}
    if case == "private_gap":
        rows = []
        for step, count in ((2, 10), (1, maximum)):
            sections = {name: 0 for name in CANONICAL_SECTION_IDS}
            sections["forward"] = count
            rows.append({"global_step": step, "operation_flops": {"op": count},
                         "operation_sections": {"op": "forward"}, "section_flops": sections,
                         "step_flops": count, "physical_norm_flops": 0})
        metrics.update({"_calculated_flop_rows": rows, "_applicable_flop_sections": CANONICAL_SECTION_IDS,
                        "_training_flops": 0})
    recorder = _finalized_recorder(root, metrics, workload=workload, record_flops=case != "private_gap",
        record_flop_steps=(1, 2) if case == "missing_first" else None, config=config,
        protocol_id="mnist_linear", steps=3, checkpoint_steps=(1, 2), real_checkpoints=True)
    status = load_ordinary_status(root)
    if case == "private_gap":
        assert status.state == "failed"
        assert "section error" in status.exception_message
        return
    assert status.state == "completed"
    rows = [json.loads(line) for line in (root / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    checkpoints = [json.loads(line) for line in (root / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    expected = ([maximum, None, None] if case in {"sorted_overflow", "category_trajectory"}
                else [1, 2, None] if case == "physical_overflow" else [None, None, None])
    assert [row["training_flops"] for row in recorder._calculated_flop_rows] == expected
    assert recorder._training_flops == expected[-1] == summary["flops"]["training_flops"]
    assert [row["cumulative_training_flops_at_checkpoint"] for row in checkpoints if row["row_type"] == "checkpoint"] == expected[:2]
    assert all("training_flops" not in row for row in rows)
    errors = summary["checks"]["flops"]["errors"]
    prefix_errors = [item for item in errors if item["code"] == "invalid_flop_count" and item["field"] == "training_flops"]
    if case in {"sorted_overflow", "category_trajectory"}:
        assert [(item["global_step"], item["observed"]) for item in prefix_errors] == [(1, 2**63 + (9 if case == "sorted_overflow" else 0))]
    else:
        assert not prefix_errors
    if case == "provider_training":
        assert any(item["code"] == "invalid_provider_flop_count" and item["field"] == "training_flops"
                   and item["global_step"] == 0 and item["observed"] == -1 for item in errors)
    if case in {"collision", "provider_training"}:
        assert rows[1]["section_flops"]["forward"] == maximum and rows[1]["section_flops"]["loss"] == 1
        assert any(item["code"] == "section_sum_overflow" and item["global_step"] == 1 for item in errors)
        model_errors = [item for item in errors if item["code"] == "invalid_flop_count" and item["field"] == "model_training_flops"]
        assert [(item["global_step"], item["observed"]) for item in model_errors] == [(1, 2**63)]
        if case == "collision":
            assert any(item["code"] == "invalid_provider_flop_count" and item["field"] == "model_training_flops"
                       and item["global_step"] == 0 and item["observed"] == -1 for item in errors)
        recorder._flop_summary({}, [])
        assert len([item for item in recorder._flop_measurement_errors if item["code"] == "invalid_flop_count" and item["field"] == "model_training_flops"]) == len(model_errors)
    identity = {"python_sources_sha256": "a" * 64}
    _write_ordinary_test_provenance(root, identity=identity)
    kwargs = {"expected_digest": sha256_file(root / "resolved.toml"), "expected_execution_identity": identity,
              "required_artifacts": required}
    before = {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    assert verify_ordinary_reusable_or_block(root, **kwargs) == root
    assert before == {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    if case in {"collision", "sorted_overflow", "category_trajectory", "physical_overflow"}:
        field = {"collision": "model_training_flops", "sorted_overflow": "training_flops",
                 "category_trajectory": "model_training_flops", "physical_overflow": "physical_norm_flops"}[case]
        target = next(item for item in errors if item["code"] == "invalid_flop_count"
                      and item["global_step"] == 1 and item["field"] == field)
        if case == "physical_overflow":
            assert target["observed"] == 2**63 and summary["flops"][field] is None
            assert any(item["code"] == "noncanonical_section_flops" for item in errors)
            assert next(row for row in checkpoints if row.get("completed_global_step") == 2)["cumulative_training_flops_at_checkpoint"] == 2
        for boundary in ("completion", "reuse"):
            staged = tmp_path / ("missing_" + boundary)
            shutil.copytree(root, staged)
            path = staged / "summary.json"
            document = json.loads(path.read_text(encoding="utf-8"))
            document["checks"]["flops"]["errors"].remove(target)
            write_json_atomic(path, document)
            if boundary == "reuse":
                with pytest.raises(ExistingResultError, match="FLOP"):
                    verify_ordinary_reusable_or_block(staged, **kwargs)
            else:
                status = finalize_ordinary_completed_result(staged, metadata=_terminal_metadata(kwargs["expected_digest"]),
                                                            required_artifacts=required, completed_global_step=2)
                assert status.state == "failed" and status.failure_stage == "output" and "FLOP" in status.exception_message
    if case == "collision":
        damaged = tmp_path / "duplicate"
        shutil.copytree(root, damaged)
        document = json.loads((damaged / "summary.json").read_text(encoding="utf-8"))
        duplicate = dict(model_errors[-1], observed=2**63 + 1)
        document["checks"]["flops"]["errors"].append(duplicate)
        write_json_atomic(damaged / "summary.json", document)
        with pytest.raises(ExistingResultError, match="FLOP"):
            verify_ordinary_reusable_or_block(damaged, **kwargs)
        conflicting = next(item for item in recorder._flop_measurement_errors
                           if item["code"] == "invalid_flop_count" and item["global_step"] == 1
                           and item["field"] == "model_training_flops")
        conflicting["observed"] += 1
        with pytest.raises(RuntimeError, match="conflicting FLOP overflow"):
            recorder._flop_summary({}, [])


def test_flop_reducer_rejects_invalid_int64_values() -> None:
    with pytest.raises(ValueError, match="checked int64"):
        reduce_calculated_flops(
            [_flop_row("select_active", -1)],
            applicable_sections=("select_active",),
            training_flops=-1,
        )

    with pytest.raises(ValueError, match="checked int64"):
        reduce_calculated_flops(
            [
                {
                    "global_step": 0,
                    "operation_flops": {"op": 2**63},
                    "operation_sections": {"op": "select_active"},
                    "section_flops": {"select_active": 2**63},
                    "step_flops": 2**63,
                }
            ],
            applicable_sections=("select_active",),
            training_flops=2**63,
        )


def test_flop_reducer_rejects_section_to_step_mismatch() -> None:
    with pytest.raises(ValueError, match="section to step"):
        reduce_calculated_flops(
            [_flop_row("select_active", 2, step_flops=3)],
            applicable_sections=("select_active",),
            training_flops=3,
        )


def test_flop_reducer_rejects_step_to_trajectory_mismatch() -> None:
    with pytest.raises(ValueError, match="step to trajectory"):
        reduce_calculated_flops(
            [_flop_row("select_active", 2)],
            applicable_sections=("select_active",),
            training_flops=3,
        )


def test_flop_reducer_names_missing_provider_boundary() -> None:
    with pytest.raises(ValueError, match="missing calculated FLOP provider boundary"):
        reduce_calculated_flops(
            [{"global_step": 0, "section_flops": {}, "step_flops": 0}],
            applicable_sections=("select_active",),
            training_flops=0,
        )


def test_flop_reducer_has_no_profiler_or_ncu_input() -> None:
    signature = inspect.signature(reduce_calculated_flops)
    source = inspect.getsource(reduce_calculated_flops).lower()

    assert "ncu" not in signature.parameters
    assert "profiler" not in signature.parameters
    assert "formula" not in signature.parameters
    assert "ncu" not in source
    assert "profiler" not in source
    assert "formula_registry" not in source


def test_measurement_boundaries_reconcile_all_completed_rows_without_warmup_filter() -> None:
    """Measurement boundaries retain every completed step and declared section."""

    gpu_source = inspect.getsource(UnifiedMeasurements._gpu_rows)
    flop_source = inspect.getsource(UnifiedMeasurements._flop_summary)

    assert "for step in completed_steps:" in gpu_source
    assert "section_sum_reconciliation_failed" in gpu_source
    assert "warmup" not in gpu_source.lower()
    assert "overhead" not in gpu_source.lower()
    assert "reduce_calculated_flops(" in flop_source
    assert '"training_flops": reduction.training_flops' in flop_source


def test_full_training_profiler_is_not_exported() -> None:
    assert not hasattr(__import__("experiments.metrics"), "Flop" + "CountingRecorder")


class _LowRankReportFixture(SimpleNamespace):
    """Supply already-produced scalar telemetry to the actual boundary decoder."""

    def report(self) -> dict[str, object]:
        from cat.estimators.lowrank_diagonal import (
            LOWRANK_OBSERVE_OPERATION_FACTS,
            LowRankDiagonalEstimator,
        )
        self.runtime = SimpleNamespace(warmup_steps_configured=None)
        self.fatal_estimator_status = torch.zeros((), dtype=torch.int32, device=self.D.device)
        if not hasattr(self, "observe_operation_facts"):
            self.observe_operation_facts = torch.zeros(
                LOWRANK_OBSERVE_OPERATION_FACTS,
                dtype=torch.int64,
                device=self.D.device,
            )
        return dict(LowRankDiagonalEstimator.report(self))


def test_lowrank_clamp_failure_gates_covariance_health() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for LowRank health tensors")
    estimator = _LowRankReportFixture(
        D=torch.tensor([1.0], device="cuda"),
        U_storage=torch.zeros((1, 1), device="cuda"),
        factor_width=torch.tensor(0, device="cuda"),
        observation_count_device=torch.tensor(0, device="cuda"),
        query_i64=torch.zeros(20, dtype=torch.int64, device="cuda"),
        query_f64=torch.zeros(13, dtype=torch.float64, device="cuda"),
        observe_i64=torch.zeros(22, dtype=torch.int64, device="cuda"),
        observe_f64=torch.zeros(19, dtype=torch.float64, device="cuda"),
        rank_projection_block_fidelity=torch.tensor(1, dtype=torch.uint8, device="cuda"),
    )
    estimator.query_i64[0] = 1
    estimator.query_i64[1] = 1
    estimator.query_i64[13] = 0
    estimator.query_i64[14] = 3
    estimator.query_f64[6] = 0.5
    estimator.query_f64[7] = 0.75
    stored_state_before = estimator.D.clone()

    health = _lowrank_health(estimator, completed_global_step=1, checkpoint_id="ckpt")

    assert health["applicability"] == "invalid"
    assert health["reason_codes"] == ["solve_clamp_fraction_fidelity_failed"]
    assert health["solve_active_diagonal_clamp_count_total"] == 3
    assert health["solve_active_diagonal_clamp_fraction_max"] == pytest.approx(0.75)
    assert torch.equal(estimator.D, stored_state_before)


def test_lowrank_projection_failure_gates_covariance_health() -> None:
    """MOVIELENS-FIDELITY-001: projection fidelity failure invalidates estimator health."""

    if not torch.cuda.is_available():
        pytest.skip("CUDA required for LowRank health tensors")
    estimator = _LowRankReportFixture(
        D=torch.tensor([1.0], device="cuda"),
        U_storage=torch.zeros((1, 1), device="cuda"),
        factor_width=torch.tensor(0, device="cuda"),
        observation_count_device=torch.tensor(0, device="cuda"),
        query_i64=torch.zeros(20, dtype=torch.int64, device="cuda"),
        query_f64=torch.zeros(13, dtype=torch.float64, device="cuda"),
        observe_i64=torch.zeros(22, dtype=torch.int64, device="cuda"),
        observe_f64=torch.zeros(19, dtype=torch.float64, device="cuda"),
        rank_projection_block_fidelity=torch.tensor(0, dtype=torch.uint8, device="cuda"),
    )
    estimator.query_i64[0] = 1
    estimator.query_i64[1] = 1
    estimator.query_i64[13] = 1

    health = _lowrank_health(estimator, completed_global_step=1, checkpoint_id="ckpt")

    assert health["applicability"] == "invalid"
    assert health["rank_projection_block_fidelity"] is False
    assert health["solve_clamp_fraction_fidelity"] is True
    assert health["reason_codes"] == ["rank_projection_block_fidelity_failed"]


def test_lowrank_multiple_fidelity_failures_report_all_reasons() -> None:
    """MOVIELENS-FIDELITY-001: repeated fidelity failures remain separately visible."""

    if not torch.cuda.is_available():
        pytest.skip("CUDA required for LowRank health tensors")
    estimator = _LowRankReportFixture(
        D=torch.tensor([1.0], device="cuda"),
        U_storage=torch.zeros((1, 1), device="cuda"),
        factor_width=torch.tensor(0, device="cuda"),
        observation_count_device=torch.tensor(0, device="cuda"),
        query_i64=torch.zeros(20, dtype=torch.int64, device="cuda"),
        query_f64=torch.zeros(13, dtype=torch.float64, device="cuda"),
        observe_i64=torch.zeros(22, dtype=torch.int64, device="cuda"),
        observe_f64=torch.zeros(19, dtype=torch.float64, device="cuda"),
        rank_projection_block_fidelity=torch.tensor(0, dtype=torch.uint8, device="cuda"),
    )
    estimator.query_i64[0] = 1
    estimator.query_i64[1] = 1
    estimator.query_i64[13] = 0

    health = _lowrank_health(estimator, completed_global_step=1, checkpoint_id="ckpt")

    assert health["applicability"] == "invalid"
    assert health["rank_projection_block_fidelity"] is False
    assert health["solve_clamp_fraction_fidelity"] is False
    assert health["reason_codes"] == [
        "rank_projection_block_fidelity_failed",
        "solve_clamp_fraction_fidelity_failed",
    ]


def test_lowrank_health_state_digest_includes_full_tensor_bytes() -> None:
    """LowRank estimator state hashes change when only tensor bytes change."""

    def estimator(factor_sign: float) -> SimpleNamespace:
        """Return LowRank state with identical scalar telemetry."""

        state = _LowRankReportFixture(
            D=torch.tensor([1.0], dtype=torch.float32),
            U_storage=torch.tensor([[factor_sign]], dtype=torch.float32),
            factor_width=torch.tensor(1, dtype=torch.int64),
            observation_count_device=torch.tensor(0, dtype=torch.int64),
            query_i64=torch.zeros(20, dtype=torch.int64),
            query_f64=torch.zeros(13, dtype=torch.float64),
            observe_i64=torch.zeros(22, dtype=torch.int64),
            observe_f64=torch.zeros(19, dtype=torch.float64),
            rank_projection_block_fidelity=torch.tensor(1, dtype=torch.uint8),
        )
        state.query_i64[0] = 1
        state.query_i64[1] = 1
        state.query_i64[13] = 1
        return state

    first = _lowrank_health(estimator(1.0), completed_global_step=1, checkpoint_id="ckpt")
    second = _lowrank_health(estimator(-1.0), completed_global_step=1, checkpoint_id="ckpt")

    assert first["lowrank_scalar_telemetry_sha256"] == second["lowrank_scalar_telemetry_sha256"]
    assert first["estimator_state_sha256"] != second["estimator_state_sha256"]


def test_lowrank_semantic_labels_are_persisted_in_health() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for LowRank health tensors")
    estimator = _LowRankReportFixture(
        D=torch.tensor([1.0], device="cuda"),
        U_storage=torch.zeros((1, 1), device="cuda"),
        factor_width=torch.tensor(0, device="cuda"),
        observation_count_device=torch.tensor(0, device="cuda"),
        query_i64=torch.zeros(20, dtype=torch.int64, device="cuda"),
        query_f64=torch.zeros(13, dtype=torch.float64, device="cuda"),
        observe_i64=torch.zeros(22, dtype=torch.int64, device="cuda"),
        observe_f64=torch.zeros(19, dtype=torch.float64, device="cuda"),
        rank_projection_block_fidelity=torch.tensor(1, dtype=torch.uint8, device="cuda"),
    )
    estimator.query_i64[0] = 1
    estimator.query_i64[1] = 1
    estimator.query_i64[13] = 1
    estimator.query_i64[15] = 1
    estimator.query_i64[16] = 2
    estimator.query_i64[17] = 0

    health = _lowrank_health(estimator, completed_global_step=1, checkpoint_id="ckpt")

    assert health["conditional_query_semantics_label"] == "unregularised"
    assert health["conditional_trace_semantics_label"] == "regularised_surrogate"
    assert health["rb_gain_semantics_label"] == "not_applicable"
    assert health["applicability"] == "valid"
    assert health["reason_codes"] == []


def test_vine_report_health_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """Estimator health preserves actual committed Vine reporting fields."""
    import runpy
    from pathlib import Path
    import cat.estimators.vine_copula as module

    namespace = runpy.run_path(str(Path(__file__).parents[1] / "cat" / "test_vine_copula_conformance.py"))
    estimator = namespace["_host_vine_estimator"]()
    monkeypatch.setattr(module, "_fit_parameter", lambda u, v, family: (0.2, 3.0))
    estimator._refit()
    estimator.M[0, 3] = False
    estimator.observation_count += 1
    estimator._refit()
    report = estimator.report()
    health = _generic_health(estimator, completed_global_step=256, checkpoint_id="checkpoint_256")
    for key in ("warmup_edge_support_min", "tree_one_online_support_min", "tree_one_online_support_quantiles", "tree_two_online_support_min", "tree_two_online_support_quantiles", "online_fit_commit_count", "fit_commit_count"):
        assert health[key] == report[key]


def test_host_lre_realised_missing_facts_are_flop_error() -> None:
    """A missing observation receipt invalidates FLOPs while quality remains available."""
    from cat.flops import LowRankFlopFactError
    from experiments.metrics.timing import _DeferredStepFlops

    recorder = object.__new__(UnifiedMeasurements)
    recorder._flop_measurement_errors = []
    recorder._lowrank_flop_error = None
    recorder._calculated_flop_rows = []
    recorder._training_flops = 0
    recorder._flushed_step_rows = {}
    recorder.workload = None
    recorder.config = None
    recorder._lre_observe_facts_by_step = {}
    recorder._lre_query_facts_by_step = {}
    recorder._step_activity = {0: {"realised_active_coordinate_count": 4,
                                    "realised_dormant_coordinate_count": 6,
                                    "realised_forced_coordinate_count": 0}}

    def provider(**kwargs: Any) -> Any:
        from cat.flops import require_lowrank_flop_facts
        diagnostics = getattr(kwargs["selection"], "diagnostics", None)
        require_lowrank_flop_facts(active=4, dormant=6, rank=2,
                                   observe=getattr(diagnostics, "lre_observe_facts", None),
                                   query=getattr(diagnostics, "lre_query_facts", None))
        raise AssertionError("missing facts were accepted")

    recorder._deferred_calculated_step_flops = [_DeferredStepFlops(
        step=0, examples=1, selection=SimpleNamespace(diagnostics=None),
        estimate=None, step_flops_provider=provider)]
    recorder._materialize_deferred_calculated_step_flops()
    reasons: list[str] = []
    summary, rows = recorder._flop_summary({}, reasons)
    checks = recorder._measurement_checks(public_metrics={"accuracy": 0.75},
        product_reasons={"flops": reasons}, details={"flops": {"flops_applicable": True}})
    assert isinstance(LowRankFlopFactError(recorder._lowrank_flop_error), ValueError)
    assert summary["training_flops"] is None
    assert len(rows) == 1
    _assert_unknown_flop_row(rows[0], 0)
    _assert_flop_error(checks["flops"]["errors"][0], "lowrank", 0)
    assert checks["flops"]["state"] == "error" and checks["quality"]["state"] == "ok"


def test_host_temporal_missing_facts_are_not_lowrank_errors() -> None:
    """Temporal accounting failures preserve quality and identify the affected method."""

    from cat.flops import TemporalFlopFactError
    from experiments.metrics.timing import _DeferredStepFlops

    recorder = object.__new__(UnifiedMeasurements)
    recorder._flop_measurement_errors = []
    recorder._lowrank_flop_error = None
    recorder._calculated_flop_rows = []
    recorder._training_flops = 0
    recorder.workload = None
    recorder.config = None
    recorder._lre_observe_facts_by_step = {}
    recorder._lre_query_facts_by_step = {}
    recorder._step_activity = {0: {"realised_active_coordinate_count": 4,
                                    "realised_dormant_coordinate_count": 6,
                                    "realised_forced_coordinate_count": 0}}

    def provider(**kwargs: Any) -> Any:
        raise TemporalFlopFactError("missing temporal facts")

    recorder._deferred_calculated_step_flops = [_DeferredStepFlops(
        step=0, examples=1, selection=SimpleNamespace(diagnostics=None),
        estimate=None, step_flops_provider=provider)]
    recorder._materialize_deferred_calculated_step_flops()
    reasons: list[str] = []
    summary, rows = recorder._flop_summary({}, reasons)
    checks = recorder._measurement_checks(public_metrics={"accuracy": 0.75},
        product_reasons={"flops": reasons}, details={"flops": {"flops_applicable": True}})
    assert recorder._lowrank_flop_error is None
    assert summary["training_flops"] is None
    assert len(rows) == 1
    _assert_unknown_flop_row(rows[0], 0)
    assert reasons == ["incomplete_flop_evidence"]
    _assert_flop_error(checks["flops"]["errors"][0], "temporal", 0)
    assert checks["flops"]["state"] == "error" and checks["quality"]["state"] == "ok"


def test_host_temporal_immediate_error_retains_its_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    """An immediate temporal error is attributed at the confirmed boundary."""

    from cat.flops import TemporalFlopFactError

    recorder = _host_retry_recorder(1)
    recorder._diagnostic_sealed = False
    recorder.section_flops_enabled = True
    recorder._lowrank_flop_error = None
    recorder._deferred_calculated_step_flops = []
    recorder._flushed_step_rows = {}
    recorder._step_activity = {0: {"realised_active_coordinate_count": 4,
                                  "realised_dormant_coordinate_count": 4,
                                  "realised_forced_coordinate_count": 0}}
    recorder._calculated_flop_rows = []
    recorder._training_flops = 0
    monkeypatch.setattr(recorder, "_flops_applicable", lambda *args, **kwargs: True)
    monkeypatch.setattr(recorder, "_snapshot_lre_observe_facts", lambda **kwargs: None)
    monkeypatch.setattr(recorder, "_snapshot_dormant_clip_scale_fact", lambda *args: None)
    monkeypatch.setattr(recorder, "_snapshot_moe_route_facts", lambda *args: None)

    def invalid(**kwargs: Any) -> Any:
        raise TemporalFlopFactError("missing temporal facts")

    recorder.record_calculated_step_flops(step=0, examples=1, runtime=None, step_flops_provider=invalid)
    assert getattr(recorder, "_temporal_flop_error", None) is None
    recorder._materialize_deferred_calculated_step_flops([0])
    reasons: list[str] = []
    summary, rows = recorder._flop_summary({}, reasons)
    assert recorder._lowrank_flop_error is None
    assert "missing temporal facts" in recorder._flop_measurement_errors[0]["message"]
    assert summary["training_flops"] is None
    assert len(rows) == 1
    _assert_unknown_flop_row(rows[0], 0)
    assert reasons == ["incomplete_flop_evidence"]
    _assert_flop_error(recorder._flop_measurement_errors[0], "temporal", 0)


def test_temporal_only_facts_do_not_require_optimizer_clipping_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Temporal facts alone must not be treated as optimiser clipping evidence."""

    recorder = _host_retry_recorder(1)
    recorder._diagnostic_sealed = False
    recorder.section_flops_enabled = True
    recorder._deferred_calculated_step_flops = []
    recorder._step_activity = {0: {"realised_active_coordinate_count": 4}}
    monkeypatch.setattr(recorder, "_flops_applicable", lambda *args, **kwargs: True)
    monkeypatch.setattr(recorder, "_snapshot_lre_observe_facts", lambda **kwargs: None)
    monkeypatch.setattr(recorder, "_snapshot_moe_route_facts", lambda *args: None)
    observed: list[dict[str, Any]] = []

    def provider(**kwargs: Any) -> None:
        observed.append(kwargs["flop_facts"])

    recorder.record_calculated_step_flops(
        step=0, examples=1, runtime=None, step_flops_provider=provider,
        flop_facts={"temporal_query_flops": 0, "temporal_observe_flops": 6},
    )

    assert observed == [{"temporal_query_flops": 0, "temporal_observe_flops": 6}]


def test_deferred_temporal_facts_are_selected_per_step() -> None:
    """Post-join providers receive their own staged temporal branch counts."""

    from experiments.metrics.timing import _DeferredStepFlops

    recorder = object.__new__(UnifiedMeasurements)
    recorder._flop_measurement_errors = []
    recorder._calculated_flop_rows = []
    recorder._training_flops = 0
    recorder._lowrank_flop_error = None
    recorder._temporal_flop_error = None
    recorder._lre_observe_facts_by_step = {}
    recorder._lre_query_facts_by_step = {}
    recorder._temporal_fact_slots = {0: 0, 1: 1}
    recorder._temporal_fact_snapshots = torch.tensor([[0, 0], [2, 7]], dtype=torch.int64)
    recorder._step_activity = {
        step: {"realised_active_coordinate_count": 4, "realised_dormant_coordinate_count": 4,
               "realised_forced_coordinate_count": 0}
        for step in (0, 1)
    }
    observed: list[tuple[int, dict[str, int]]] = []

    def provider(**kwargs: Any) -> None:
        observed.append((kwargs["step"], kwargs["flop_facts"]))

    recorder._deferred_calculated_step_flops = [
        _DeferredStepFlops(step=step, examples=1,
                           selection=SimpleNamespace(diagnostics=None), estimate=None,
                           step_flops_provider=provider)
        for step in (0, 1)
    ]
    recorder._materialize_deferred_calculated_step_flops()

    assert observed == [(0, {"temporal_query_flops": 0, "temporal_observe_flops": 0}),
                        (1, {"temporal_query_flops": 2, "temporal_observe_flops": 7})]
    assert recorder._flop_measurement_errors == [
        {"code": "missing_flop_evidence", "global_step": step, "field": "step_flops",
         "expected": "complete FLOP facts", "observed": None,
         "message": "FLOP provider returned no step evidence"}
        for step in (0, 1)
    ]
    assert recorder._calculated_flop_rows == [
        {"global_step": step, "operation_flops": {}, "operation_sections": {},
         "section_flops": {name: None for name in CANONICAL_SECTION_IDS},
         "step_flops": None, "physical_norm_flops": None, "training_flops": None}
        for step in (0, 1)
    ]
    assert recorder._training_flops is None
    assert not recorder._deferred_calculated_step_flops


def test_temporal_fact_slot_is_released_after_prefix_flush(monkeypatch: pytest.MonkeyPatch) -> None:
    """A flushed slot cannot retain its old step identity when it is reused."""

    recorder = object.__new__(UnifiedMeasurements)
    recorder._pending_completed_work = {0: (0, 0)}
    recorder._language_activity_rows = []
    recorder._last_flushed_completed_step = 0
    recorder._step_outcomes = {0: "completed"}
    recorder._device_step_activity = {}
    recorder._step_slots = {0: 0}
    recorder._slot_steps = {0: 0}
    recorder._temporal_fact_slots = {0: 0}
    recorder._flushed_step_rows = {}
    recorder._calculated_flop_rows = []
    recorder._step_recorder = None
    recorder._lowrank_flop_error = None
    monkeypatch.setattr(recorder, "_materialize_deferred_selected_energy_rows", lambda steps: None)
    monkeypatch.setattr(recorder, "_materialize_lre_observe_facts", lambda steps: None)
    monkeypatch.setattr(recorder, "_materialize_deferred_calculated_step_flops", lambda steps: None)
    monkeypatch.setattr(recorder, "_store_flushed_step", lambda step: None)
    monkeypatch.setattr(recorder, "_publish_confirmed_step_rows", lambda step: None)

    recorder._flush_completed_prefix(1, synchronize=False)

    assert recorder._temporal_fact_slots == {}


def test_host_lre_realised_query_counts_across_flushes() -> None:
    """Per-query events stay independent while observation counters advance across flushes."""
    recorder = object.__new__(UnifiedMeasurements)
    recorder._lre_observe_fact_steps = {0, 1, 2}
    recorder._lre_observe_fact_slots = {0: 0, 1: 1, 2: 2}
    recorder._lre_query_rank_by_step = {0: 1, 1: 1, 2: 1}
    recorder._lre_observe_i64_snapshots = torch.tensor([[1, 1, 0, 0], [1, 2, 0, 1], [1, 3, 0, 2]])
    recorder._lre_query_i64_snapshots = torch.tensor([[1, 0, 0, 0, 1, 1, 17],
                                                       [0, 0, 0, 0, 0, 0, 0],
                                                       [1, 0, 0, 0, 1, 1, 17]])
    recorder._lre_query_f64_snapshots = torch.tensor([[0.1, 0.0], [0.0, 0.0], [0.1, 0.0]])
    recorder._lre_factor_width_snapshots = torch.tensor([0, 1, 1])
    recorder._lre_observe_facts_by_step = {}
    recorder._lre_query_facts_by_step = {}
    recorder._previous_projection_count = 0
    recorder._previous_rank_truncation_count = 0
    recorder._materialize_lre_observe_facts([0])
    assert recorder._lre_observe_fact_steps == {1, 2}
    assert set(recorder._lre_query_facts_by_step) == {0}
    recorder._materialize_lre_observe_facts([1])
    recorder._materialize_lre_observe_facts([2])
    assert [recorder._lre_query_facts_by_step[i]["jitter_retry_count"] for i in range(3)] == [1, 0, 1]
    assert [recorder._lre_observe_facts_by_step[i]["projection_count"] for i in range(3)] == [1, 1, 1]
    assert [recorder._lre_observe_facts_by_step[i]["diagonal_projection_counts"] for i in range(3)] == [(0,), (1,), (2,)]
    recorder._lre_observe_fact_steps.add(3)
    recorder._lre_observe_fact_slots[3] = 0
    recorder._lre_query_rank_by_step[3] = 1
    recorder._materialize_lre_observe_facts([3])
    assert 3 not in recorder._lre_observe_facts_by_step
    assert "backwards" in recorder._lre_observe_errors_by_step[3]
    assert 3 in recorder._lre_query_facts_by_step


def test_host_lre_prefix_only_materialises_requested_steps() -> None:
    from cat.flops import build_step_flops
    from experiments.metrics.timing import _DeferredStepFlops

    recorder = _host_retry_recorder(2)
    recorder._step_activity = {step: {"realised_active_coordinate_count": 4,
        "realised_dormant_coordinate_count": 4, "realised_forced_coordinate_count": 0}
        for step in (0, 1)}
    recorder._lre_observe_facts_by_step = {}
    recorder._lre_query_facts_by_step = {}
    recorder._calculated_flop_rows = []
    recorder._training_flops = 0
    recorder._lowrank_flop_error = None
    calls = []
    def provider(**kwargs: Any) -> Any:
        calls.append(kwargs["step"])
        return build_step_flops(operation_flops={"query": 1},
            operation_sections={"query": "estimate_dormant"}, physical_norm_flops=0)
    recorder._deferred_calculated_step_flops = [
        _DeferredStepFlops(step=step, examples=1,
            selection=SimpleNamespace(diagnostics=SimpleNamespace()), estimate=None,
            step_flops_provider=provider) for step in (0, 1)]
    recorder._materialize_deferred_calculated_step_flops([0])
    assert calls == [0]
    assert [row.step for row in recorder._deferred_calculated_step_flops] == [1]
    recorder._materialize_deferred_calculated_step_flops([1])
    assert calls == [0, 1]


def test_host_lre_prefix_route_snapshot_owns_each_step() -> None:
    from functools import partial

    recorder = _host_retry_recorder(2)
    recorder._step_slots = {0: 0, 1: 1}
    recorder._moe_route_fact_snapshots = torch.empty((2, 2, 4), dtype=torch.int64)
    source = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]])
    model = SimpleNamespace(moe_route_count_device_facts_for_step=lambda step: tuple(source))
    provider = partial(lambda **kwargs: None, model=model)
    first = recorder._snapshot_moe_route_facts(provider, 0)
    source.fill_(9)
    second = recorder._snapshot_moe_route_facts(provider, 1)
    source.zero_()
    assert first[0].tolist() == [1, 2, 3, 4]
    assert second[1].tolist() == [9, 9, 9, 9]


def test_host_lre_prefix_flush_materialises_before_slot_release(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = object.__new__(UnifiedMeasurements)
    recorder._pending_completed_work = {}
    recorder._language_activity_rows = []
    recorder._last_flushed_completed_step = 0
    recorder._step_outcomes = {0: "completed", 1: "completed"}
    recorder._pending_completed_work = {0: (0, 0), 1: (0, 0)}
    recorder._device_step_activity = {}
    recorder._step_slots = {0: 0, 1: 1}
    recorder._slot_steps = {0: 0, 1: 1}
    recorder._flushed_step_rows = {}
    recorder._calculated_flop_rows = []
    recorder._step_recorder = None
    recorder._lowrank_flop_error = None
    order: list[object] = []
    monkeypatch.setattr(recorder, "_materialize_deferred_selected_energy_rows", lambda steps: None)
    monkeypatch.setattr(recorder, "_materialize_lre_observe_facts", lambda steps: order.append(("facts", tuple(steps))))
    monkeypatch.setattr(recorder, "_materialize_deferred_calculated_step_flops", lambda steps: order.append(("flops", tuple(steps))))
    monkeypatch.setattr(recorder, "_store_flushed_step", lambda step: order.append(("release", step)))
    monkeypatch.setattr(recorder, "_publish_confirmed_step_rows", lambda step: None)
    recorder._flush_completed_prefix(1, synchronize=False)
    assert order == [("facts", (0,)), ("flops", (0,)), ("release", 0)]
    assert recorder._step_slots == {1: 1}
    recorder._flush_completed_prefix(2, synchronize=False)
    assert order[-3:] == [("facts", (1,)), ("flops", (1,)), ("release", 1)]


@pytest.mark.parametrize("case", ["both", "query_established", "query_inapplicable",
                                 "transfer", "nonvision", "zero"])
def test_vision_outer_lowrank_failure_preserves_partial_facts(monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    """An outer LowRank fact failure must not discard the vision provider."""
    from functools import partial
    from cat.flops import LowRankFlopFactError
    from experiments.metrics.timing import _DeferredStepFlops
    from experiments.workloads import mnist
    from tests.workloads.test_vision_closure_membership import _closure_host_case

    config, model, geometry, runtime, selection = _closure_host_case("mnist_convnet", "tensor", (1, 7, 29))
    assert len(geometry.forced_indices) == 874
    assert selection.diagnostics.active_count_device >= len(geometry.forced_indices)
    recorder = _host_retry_recorder(2)
    recorder._last_flushed_completed_step = 0
    recorder.execution_report_reader = None
    recorder._native_dense_report_bound = False
    recorder._step_outcomes = {0: "completed", 1: "failed"}
    recorder._pending_completed_work = {0: (1, 0)}
    recorder._device_step_activity = {}
    recorder._slot_steps = {0: 0, 1: 1}
    recorder._calculated_flop_rows = []
    recorder._flushed_step_rows = {}
    recorder._training_flops = 0
    recorder._lowrank_flop_error = None
    recorder._completed_examples = recorder._completed_tokens = 0
    recorder._lre_query_rank_by_step = {0: 2}
    recorder._lre_observe_fact_steps = {0}
    recorder._lre_observe_fact_slots = {0: 0}
    recorder._step_activity = {0: {"realised_active_coordinate_count": selection.diagnostics.active_count_device,
        "realised_dormant_coordinate_count": geometry.total_coordinates - selection.diagnostics.active_count_device,
        "realised_forced_coordinate_count": len(geometry.forced_indices),
        "aggregate_ids_selected": selection.diagnostics.selected_unit_ids}}
    if case == "query_established":
        recorder._lre_query_facts_by_step[0] = selection.diagnostics.lre_query_facts
    elif case == "query_inapplicable":
        recorder._lre_query_rank_by_step[0] = 0
        recorder._step_activity[0]["realised_active_coordinate_count"] = geometry.total_coordinates
        recorder._step_activity[0]["realised_dormant_coordinate_count"] = 0
        recorder._step_activity[0]["aggregate_ids_selected"] = tuple(unit.unit_id for unit in geometry.units)
        runtime.selector.selection_is_full_active = lambda step: True
    elif case == "zero":
        runtime.estimator.options.name = "zero"
        estimator = dict(config.cat.estimator)
        estimator["name"] = "zero"
        config = replace(config, cat=replace(config.cat, estimator=estimator))
    recorder._step_activity[0]["full_active"] = bool(
        runtime.selector.selection_is_full_active(0)
    )
    released = []
    recorder._step_recorder = SimpleNamespace(release_slot=lambda slot: released.append(slot))
    bound = partial(
        mnist._vision_image_flop_provider,
        config=config,
        model=model,
        geometry=geometry,
        runtime=runtime,
    )
    if case == "nonvision":
        def bound(**kwargs: Any) -> None:
            return None
    recorder._deferred_calculated_step_flops = [_DeferredStepFlops(step=step, examples=1,
        selection=selection, estimate=None, step_flops_provider=bound,
        full_active=runtime.selector.selection_is_full_active(step),
        host_flop_facts={"vision_closure_valid": False, "vision_closure_channels": 3}) for step in (0, 1)]
    def invalid(steps: Any) -> None:
        """Inject the outer fact error before the provider is evaluated."""
        if case == "zero":
            return
        if case == "transfer":
            raise RuntimeError("device transfer sentinel")
        raise LowRankFlopFactError("outer LowRank sentinel")
    monkeypatch.setattr(recorder, "_materialize_lre_observe_facts", invalid)
    monkeypatch.setattr(recorder, "_materialize_deferred_selected_energy_rows", lambda steps: None)
    monkeypatch.setattr(recorder, "_store_flushed_step", lambda step: None)
    monkeypatch.setattr(recorder, "_publish_confirmed_step_rows", lambda step: None)
    if case == "transfer":
        with pytest.raises(RuntimeError, match="device transfer sentinel"):
            recorder._flush_completed_prefix(1, synchronize=False)
        assert not recorder._flop_measurement_errors and released == []
        return
    recorder._flush_completed_prefix(1, synchronize=False)
    row = recorder._calculated_flop_rows[0]
    if case == "nonvision":
        assert row["step_flops"] is None and row["operation_flops"] == {}
        assert recorder._flop_measurement_errors[0]["field"] == "step_flops"
        assert released == [0]
        return
    if case == "zero":
        assert row["operation_flops"]["vision_convnet_fc2_forward"] == 1290
        assert not any(error["code"] == "missing_lowrank_flop_facts" for error in recorder._flop_measurement_errors)
        assert released == [0]
        return
    assert row["operation_flops"]["vision_convnet_fc2_forward"] == 1290
    assert row["section_flops"]["loss"] == 41 and row["step_flops"] is None
    expected = {"vision_parameter_closure_forward", "vision_parameter_closure_exact_values"}
    if case not in {"query_established", "query_inapplicable"}:
        expected.add("section_flops.estimate_dormant")
    expected.add("section_flops.observe_active")
    assert {error["field"] for error in recorder._flop_measurement_errors} == expected
    if case == "query_established":
        assert row["section_flops"]["estimate_dormant"] is not None
    assert released == [0] and [item.step for item in recorder._deferred_calculated_step_flops] == [1]


def test_host_lre_prefix_invalid_facts_preserve_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    from experiments.metrics.timing import _DeferredStepFlops

    recorder = object.__new__(UnifiedMeasurements)
    recorder._pending_completed_work = {}
    recorder._language_activity_rows = []
    recorder._last_flushed_completed_step = 0
    recorder._step_outcomes = {0: "completed"}
    recorder._pending_completed_work = {0: (0, 0)}
    recorder._device_step_activity = {}
    recorder._step_slots = {0: 0}
    recorder._slot_steps = {0: 0}
    events: list[tuple[str, int]] = []
    recorder._step_recorder = SimpleNamespace(release_slot=lambda slot: events.append(("release", slot)))
    recorder._lowrank_flop_error = None
    recorder._flop_measurement_errors = []
    recorder._calculated_flop_rows = []
    recorder._flushed_step_rows = {}
    recorder._training_flops = 0
    recorder._completed_examples = 0
    recorder._completed_tokens = 0
    calls: list[int] = []

    def provider(**kwargs: Any) -> None:
        calls.append(kwargs["step"])
        raise AssertionError("unexpected deferred provider call")

    pending = [
        _DeferredStepFlops(step=step, examples=1, selection=None,
                           estimate=None, step_flops_provider=provider)
        for step in (0, 1)
    ]
    recorder._deferred_calculated_step_flops = list(pending)
    assert recorder._deferred_calculated_step_flops == pending
    recorder._lre_observe_fact_steps = {0}
    recorder._lre_observe_fact_slots = {0: 0}
    recorder._lre_query_rank_by_step = {0: 1}
    monkeypatch.setattr(recorder, "_materialize_deferred_selected_energy_rows", lambda steps: None)
    def invalid(steps: Any) -> None:
        from cat.flops import LowRankFlopFactError
        raise LowRankFlopFactError("bad projection counter")
    monkeypatch.setattr(recorder, "_materialize_lre_observe_facts", invalid)
    monkeypatch.setattr(recorder, "_store_flushed_step", lambda step: events.append(("store", step)))
    monkeypatch.setattr(recorder, "_publish_confirmed_step_rows", lambda step: None)
    recorder._flush_completed_prefix(1, synchronize=False)
    assert "bad projection counter" in recorder._flop_measurement_errors[0]["message"]
    assert recorder._last_flushed_completed_step == 1
    assert not recorder._step_slots
    assert not recorder._slot_steps
    assert events == [("store", 0), ("release", 0)]
    assert recorder._deferred_calculated_step_flops == [pending[1]]
    assert not calls
    assert recorder._flop_measurement_errors == [{
        "code": "missing_lowrank_flop_facts", "global_step": 0,
        "field": "step_flops", "expected": "complete FLOP facts",
        "observed": None, "message": "bad projection counter",
    }]
    assert recorder._training_flops is None
    assert recorder._calculated_flop_rows == [{
        "global_step": 0, "operation_flops": {}, "operation_sections": {},
        "section_flops": {name: None for name in CANONICAL_SECTION_IDS},
        "step_flops": None, "physical_norm_flops": None, "training_flops": None,
    }]


def test_host_lre_prefix_baseline_receives_owned_route_facts() -> None:
    from cat.flops import build_step_flops
    from experiments.metrics.timing import _DeferredStepFlops

    recorder = _host_retry_recorder(1)
    recorder._step_activity = {0: {"realised_active_coordinate_count": 8,
        "realised_dormant_coordinate_count": 0, "realised_forced_coordinate_count": 0}}
    recorder._lre_observe_facts_by_step = {}
    recorder._lre_query_facts_by_step = {}
    recorder._calculated_flop_rows = []
    recorder._training_flops = 0
    recorder._lowrank_flop_error = None
    received: list[Any] = []
    def provider(**kwargs: Any) -> Any:
        received.append((kwargs["selection"], kwargs["flop_facts"]["moe_route_facts"]))
        return build_step_flops(operation_flops={"forward": 9},
            operation_sections={"forward": "forward"}, physical_norm_flops=0)
    recorder._deferred_calculated_step_flops = [_DeferredStepFlops(
        step=0, examples=1, selection=None, estimate=None,
        step_flops_provider=provider, route_facts=(torch.tensor([1, 2, 3, 4]),))]
    recorder._materialize_deferred_calculated_step_flops([0])
    assert received == [(None, ((1, 2, 3, 4),))]
    assert recorder._training_flops == 9


def test_host_lre_prefix_failed_trajectory_preserves_only_confirmed_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    from experiments.metrics.timing import _DeferredStepFlops

    recorder = object.__new__(UnifiedMeasurements)
    recorder._flop_measurement_errors = []
    recorder._calculated_flop_rows = []
    recorder._flushed_step_rows = {}
    recorder._training_flops = 0
    recorder._pending_completed_work = {}
    recorder._language_activity_rows = []
    recorder._diagnostic_sealed = False
    recorder.diagnostic_only = False
    recorder.execution_report_reader = None
    recorder._deferred_calculated_step_flops = []
    recorder._deferred_diagnostic_metric_rows = []
    recorder._lre_observe_fact_steps = set()
    recorder._lre_observe_fact_slots = {}
    recorder._lre_query_rank_by_step = {}
    recorder._lre_observe_facts_by_step = {}
    recorder._lre_query_facts_by_step = {}
    recorder._temporal_fact_slots = {0: 0, 1: 1}
    recorder._temporal_fact_snapshots = torch.tensor([[0, 3], [2, 7]], dtype=torch.int64)
    recorder._step_activity = {
        step: {"realised_active_coordinate_count": 4, "realised_dormant_coordinate_count": 4,
               "realised_forced_coordinate_count": 0}
        for step in (0, 1)
    }
    recorder.event_capacity = 2
    recorder._started = True
    recorder._trajectory_start_ns = 1
    recorder._active_steps = set()
    recorder._active_sections = set()
    recorder._active_estimates = set()
    recorder._active_observes = set()
    recorder._ended = False
    recorder._last_flushed_completed_step = 0
    recorder._step_outcomes = {0: "completed", 1: "failed"}
    recorder._pending_completed_work = {0: (0, 0)}
    recorder._device_step_activity = {}
    recorder._step_slots = {0: 0, 1: 1}
    recorder._slot_steps = {0: 0, 1: 1}
    recorder._step_recorder = None
    recorder._lowrank_flop_error = None
    calls: list[Any] = []
    def provider(**kwargs: Any) -> None:
        calls.append((kwargs["step"], kwargs["flop_facts"], dict(recorder._temporal_fact_slots)))
    recorder._deferred_calculated_step_flops = [
        _DeferredStepFlops(step=step, examples=1,
                           selection=SimpleNamespace(diagnostics=None), estimate=None,
                           step_flops_provider=provider)
        for step in (0, 1)
    ]
    monkeypatch.setattr(recorder, "_synchronize", lambda: calls.append("join"))
    monkeypatch.setattr(recorder, "_materialize_deferred_selected_energy_rows", lambda steps: None)
    monkeypatch.setattr(recorder, "_materialize_lre_observe_facts", lambda steps: None)
    monkeypatch.setattr(recorder, "_store_flushed_step", lambda step: None)
    monkeypatch.setattr(recorder, "_publish_confirmed_step_rows", lambda step: None)
    recorder.end_trajectory(outcome="failed")
    assert calls == ["join", (0, {"temporal_query_flops": 0, "temporal_observe_flops": 3}, {0: 0, 1: 1})]
    assert recorder._flop_measurement_errors == [{
        "code": "missing_flop_evidence", "global_step": 0, "field": "step_flops",
        "expected": "complete FLOP facts", "observed": None,
        "message": "FLOP provider returned no step evidence",
    }]
    assert recorder._calculated_flop_rows == [{
        "global_step": 0, "operation_flops": {}, "operation_sections": {},
        "section_flops": {name: None for name in CANONICAL_SECTION_IDS},
        "step_flops": None, "physical_norm_flops": None, "training_flops": None,
    }]
    assert recorder._training_flops is None
    assert not recorder._deferred_calculated_step_flops
    assert recorder._last_flushed_completed_step == 1
    assert not recorder._step_slots
    assert not recorder._temporal_fact_slots
    assert recorder._assign_slot(2) == 0
    assert 0 not in recorder._temporal_fact_slots


@pytest.mark.cuda
def test_lre_prefix_cuda_route_capture_survives_source_reuse() -> None:
    """The event-slot copy owns route counts until its prefix is consumed."""
    from functools import partial

    assert torch.cuda.is_available()
    recorder = _host_retry_recorder(2)
    recorder._step_slots = {0: 0, 1: 1}
    recorder._moe_route_fact_snapshots = torch.empty((2, 2, 4), dtype=torch.int64, device="cuda")
    source = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]], device="cuda")
    model = SimpleNamespace(moe_route_count_device_facts_for_step=lambda step: tuple(source))
    provider = partial(lambda **kwargs: None, model=model)
    first = recorder._snapshot_moe_route_facts(provider, 0)
    source.fill_(9)
    second = recorder._snapshot_moe_route_facts(provider, 1)
    torch.cuda.synchronize()
    assert first[0].cpu().tolist() == [1, 2, 3, 4]
    assert second[1].cpu().tolist() == [9, 9, 9, 9]


def test_host_lre_prefix_valid_row_survives_later_invalid_fact(monkeypatch: pytest.MonkeyPatch) -> None:
    from cat.flops import build_step_flops
    from experiments.metrics.timing import _DeferredStepFlops

    recorder = _host_retry_recorder(2)
    recorder._last_flushed_completed_step = 0
    recorder._step_outcomes = {0: "completed", 1: "completed"}
    recorder._pending_completed_work = {0: (0, 0), 1: (0, 0)}
    recorder._device_step_activity = {}
    recorder._step_slots = {0: 0, 1: 1}
    recorder._slot_steps = {0: 0, 1: 1}
    recorder._step_recorder = None
    recorder._lowrank_flop_error = None
    recorder._step_activity = {step: {"realised_active_coordinate_count": 4,
        "realised_dormant_coordinate_count": 4, "realised_forced_coordinate_count": 0}
        for step in (0, 1)}
    recorder._lre_observe_facts_by_step = {}
    recorder._lre_query_facts_by_step = {}
    recorder._lre_observe_fact_steps = {0, 1}
    recorder._lre_observe_fact_slots = {0: 0, 1: 1}
    recorder._lre_query_rank_by_step = {0: 1, 1: 1}
    recorder._calculated_flop_rows = []
    recorder._flushed_step_rows = {}
    recorder._training_flops = 0
    calls = []
    def provider(**kwargs: Any) -> Any:
        calls.append(kwargs["step"])
        return build_step_flops(operation_flops={"query": kwargs["step"] + 3},
            operation_sections={"query": "estimate_dormant"}, physical_norm_flops=0)
    recorder._deferred_calculated_step_flops = [
        _DeferredStepFlops(step=step, examples=1,
            selection=SimpleNamespace(diagnostics=SimpleNamespace()), estimate=None,
            step_flops_provider=provider) for step in (0, 1)]
    def facts(steps: Any) -> None:
        if 1 in steps:
            from cat.flops import LowRankFlopFactError
            raise LowRankFlopFactError("invalid step one")
    monkeypatch.setattr(recorder, "_materialize_lre_observe_facts", facts)
    monkeypatch.setattr(recorder, "_materialize_deferred_selected_energy_rows", lambda steps: None)
    monkeypatch.setattr(recorder, "_store_flushed_step", lambda step: None)
    monkeypatch.setattr(recorder, "_publish_confirmed_step_rows", lambda step: None)
    recorder._flush_completed_prefix(2, synchronize=False)
    assert [row["global_step"] for row in recorder._calculated_flop_rows] == [0, 1]
    first, second = recorder._calculated_flop_rows
    assert first["operation_flops"] == {"query": 3}
    assert first["operation_sections"] == {"query": "estimate_dormant"}
    assert first["step_flops"] == first["training_flops"] == 3
    assert second == {
        "global_step": 1, "operation_flops": {}, "operation_sections": {},
        "section_flops": {name: None for name in CANONICAL_SECTION_IDS},
        "step_flops": None, "physical_norm_flops": None, "training_flops": None,
    }
    assert recorder._training_flops is None
    assert recorder._flop_measurement_errors == [{
        "code": "missing_lowrank_flop_facts", "global_step": 1,
        "field": "step_flops", "expected": "complete FLOP facts",
        "observed": None, "message": "invalid step one",
    }]
    assert calls == [0]
    assert recorder._last_flushed_completed_step == 2
    assert not recorder._step_slots
    assert not recorder._deferred_calculated_step_flops
    assert "invalid step one" in recorder._flop_measurement_errors[0]["message"]


def test_host_lre_prefix_activity_keeps_unconfirmed_suffix(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = object.__new__(UnifiedMeasurements)
    activity = SimpleNamespace(unsupported_count_names=(), unsupported_aggregate_names=(),
        active_count_slot=0, dormant_count_slot=0, flat_indices_selected=())
    recorder._device_step_activity = {0: activity, 1: activity}
    recorder._step_activity = {}
    recorder._active_count_snapshots = [4]
    recorder._dormant_count_snapshots = [2]
    monkeypatch.setattr(recorder, "_selector_count_to_int", lambda value, name: value)
    monkeypatch.setattr(recorder, "_activity_row_from_counts", lambda **kwargs: kwargs)
    recorder._materialize_device_step_activity([0])
    assert set(recorder._step_activity) == {0}
    assert set(recorder._device_step_activity) == {1}
    recorder._materialize_device_step_activity([1])
    assert set(recorder._step_activity) == {0, 1}
    assert not recorder._device_step_activity


def test_host_lre_prefix_invalid_query_facts_are_atomic() -> None:
    recorder = _host_retry_recorder(1)
    recorder._lre_observe_fact_steps = {0}
    recorder._lre_observe_fact_slots = {0: 0}
    recorder._lre_query_rank_by_step = {0: 1}
    recorder._lre_observe_i64_snapshots = torch.zeros((1, 4), dtype=torch.int64)
    recorder._lre_observe_i64_snapshots[0, 1] = 1
    recorder._lre_query_i64_snapshots = torch.zeros((1, 7), dtype=torch.int64)
    recorder._lre_query_i64_snapshots[0, 5] = 1
    recorder._lre_query_f64_snapshots = torch.zeros((1, 2), dtype=torch.float64)
    recorder._lre_factor_width_snapshots = torch.zeros(1, dtype=torch.int64)
    recorder._previous_projection_count = 0
    recorder._previous_rank_truncation_count = 0
    recorder._lre_observe_facts_by_step = {}
    recorder._lre_query_facts_by_step = {}
    recorder._materialize_lre_observe_facts([0])
    assert recorder._lre_observe_facts_by_step[0]["projection_count"] == 1
    assert not recorder._lre_query_facts_by_step
    assert "jitter updates" in recorder._lre_query_errors_by_step[0]
    assert recorder._previous_projection_count == 1
    assert recorder._previous_rank_truncation_count == 0


@pytest.mark.parametrize("fail_immediate", [False, True])
def test_host_lre_prefix_immediate_error_waits_for_earlier_deferred(
    monkeypatch: pytest.MonkeyPatch, fail_immediate: bool,
) -> None:
    from cat.flops import LowRankFlopFactError, build_step_flops
    from experiments.metrics.timing import _DeferredStepFlops

    recorder = _host_retry_recorder(2)
    recorder._diagnostic_sealed = False
    recorder.section_flops_enabled = True
    recorder._last_flushed_completed_step = 0
    recorder._step_outcomes = {0: "completed", 1: "completed"}
    recorder._pending_completed_work = {0: (0, 0), 1: (0, 0)}
    recorder._slot_steps = {0: 0, 1: 1}
    recorder._completed_examples = 0
    recorder._completed_tokens = 0
    recorder._step_recorder = None
    recorder._device_step_activity = {}
    recorder._step_activity = {step: {"realised_active_coordinate_count": 4,
        "realised_dormant_coordinate_count": 4, "realised_forced_coordinate_count": 0} for step in (0, 1)}
    recorder._lowrank_flop_error = None
    recorder._calculated_flop_rows = []
    recorder._training_flops = 0
    recorder._flushed_step_rows = {}
    def valid(**kwargs: Any) -> Any:
        return build_step_flops(operation_flops={"query": 3},
            operation_sections={"query": "estimate_dormant"}, physical_norm_flops=0)
    def invalid(**kwargs: Any) -> Any:
        raise LowRankFlopFactError("invalid immediate")
    recorder._deferred_calculated_step_flops = [_DeferredStepFlops(step=0, examples=1,
        selection=SimpleNamespace(diagnostics=SimpleNamespace()), estimate=None,
        step_flops_provider=valid)]
    monkeypatch.setattr(recorder, "_flops_applicable", lambda *args, **kwargs: True)
    monkeypatch.setattr(recorder, "_snapshot_lre_observe_facts", lambda **kwargs: None)
    monkeypatch.setattr(recorder, "_snapshot_dormant_clip_scale_fact", lambda *args: None)
    monkeypatch.setattr(recorder, "_snapshot_moe_route_facts", lambda *args: None)
    monkeypatch.setattr(recorder, "_materialize_deferred_selected_energy_rows", lambda steps: None)
    monkeypatch.setattr(recorder, "_store_flushed_step", lambda step: None)
    monkeypatch.setattr(recorder, "_publish_confirmed_step_rows", lambda step: None)
    recorder.record_calculated_step_flops(step=1, examples=1, runtime=None,
        step_flops_provider=invalid if fail_immediate else valid)
    assert recorder._lowrank_flop_error is None
    assert not recorder._calculated_flop_rows
    recorder._flush_completed_prefix(2, synchronize=False)
    assert [row["global_step"] for row in recorder._calculated_flop_rows] == [0, 1]
    assert recorder._calculated_flop_rows[0]["training_flops"] == 3
    reasons: list[str] = []
    summary, rows = recorder._flop_summary({}, reasons)
    assert [row["global_step"] for row in rows] == [0, 1]
    if fail_immediate:
        assert "invalid immediate" in recorder._flop_measurement_errors[0]["message"]
        assert summary["training_flops"] is None
        _assert_unknown_flop_row(rows[1], 1)
        _assert_flop_error(recorder._flop_measurement_errors[0], "lowrank", 1)
        assert reasons == ["incomplete_flop_evidence"]
    else:
        assert recorder._lowrank_flop_error is None
        assert recorder._calculated_flop_rows[1]["training_flops"] == 6
        assert summary["training_flops"] == 6


def test_unknown_provider_physical_fact_validation(tmp_path: Path) -> None:
    """Publish a provider-owned physical zero alongside an unknown logical total."""
    import json
    from cat.flops import TemporalFlopFactError
    from experiments import outputs
    from tests.experiments.test_outputs import _finalized_recorder, _public_workload

    root = tmp_path / "result"
    root.mkdir()
    workload = _public_workload(1)

    def provider(**kwargs: Any) -> Any:
        raise TemporalFlopFactError("temporal count unavailable")

    provider.independent_physical_norm_flops = 0
    workload.step_flops = provider
    _finalized_recorder(root, {"validation_accuracy": 0.5}, workload=workload, record_flops=True,
                        protocol_id="mnist_linear")
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    steps = [json.loads(line) for line in (root / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert outputs.load_ordinary_status(root).state == "completed"
    assert steps[0]["step_flops"] is None
    assert steps[0]["physical_norm_flops"] == 0
    assert summary["flops"]["physical_norm_flops"] == 0


def test_host_lre_prefix_device_transfer_error_is_not_flop_error(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = _host_retry_recorder(1)
    recorder._last_flushed_completed_step = 0
    recorder._step_outcomes = {0: "completed"}
    recorder._pending_completed_work = {0: (0, 0)}
    recorder._slot_steps = {0: 0}
    recorder._step_recorder = None
    recorder._device_step_activity = {}
    recorder._lowrank_flop_error = None
    recorder._lre_observe_fact_steps = {0}
    recorder._lre_observe_fact_slots = {0: 0}
    recorder._lre_query_rank_by_step = {0: 1}
    recorder._deferred_calculated_step_flops = []
    class BrokenSnapshot:
        def __getitem__(self, key: Any) -> Any:
            return self
        def detach(self) -> Any:
            return self
        def cpu(self) -> Any:
            raise RuntimeError("device transfer failed")
    recorder._lre_observe_i64_snapshots = BrokenSnapshot()
    monkeypatch.setattr(recorder, "_materialize_deferred_selected_energy_rows", lambda steps: None)
    with pytest.raises(RuntimeError, match="device transfer failed"):
        recorder._flush_completed_prefix(1, synchronize=False)
    assert recorder._lowrank_flop_error is None
    assert recorder._step_slots == {0: 0}


def test_host_lre_prefix_projection_bad_count_is_fact_error() -> None:
    from cat.flops import LowRankFlopFactError, lowrank_observation_projection_flops

    with pytest.raises(LowRankFlopFactError, match="diagonal_projection_count"):
        lowrank_observation_projection_flops(active=1, dimension=3, rank=1,
            diagonal_projection_counts=(4,))
    with pytest.raises(LowRankFlopFactError):
        lowrank_observation_projection_flops(active=1, dimension=3, rank=1,
            diagonal_projection_counts=(-1,))


@pytest.mark.cuda
def test_lre_prefix_cuda_snapshot_order_across_ring_slots() -> None:
    assert torch.cuda.is_available()
    recorder = _host_retry_recorder(2)
    recorder._moe_route_fact_snapshots = torch.empty((2, 2, 4), device="cuda", dtype=torch.int64)
    source = torch.ones((2, 4), device="cuda", dtype=torch.int64)
    from functools import partial
    model = SimpleNamespace(moe_route_count_device_facts_for_step=lambda step: tuple(source))
    provider = partial(lambda **kwargs: None, model=model)
    first = recorder._snapshot_moe_route_facts(provider, 0)
    source.fill_(2)
    second = recorder._snapshot_moe_route_facts(provider, 1)
    torch.cuda.synchronize()
    assert first[0].cpu().tolist() == [1, 1, 1, 1]
    assert second[0].cpu().tolist() == [2, 2, 2, 2]


@pytest.mark.parametrize("layer", [0, 1])
def test_host_wikitext_activity_failure_preserves_prefix(
    monkeypatch: pytest.MonkeyPatch, layer: int
) -> None:
    recorder = _host_retry_recorder(2)
    recorder._last_flushed_completed_step = 0
    recorder._step_outcomes = {0: "completed", 1: "completed"}
    recorder._pending_completed_work = {0: (0, 0), 1: (0, 0)}
    recorder._slot_steps = {0: 0, 1: 1}
    recorder._step_recorder = None
    recorder._device_step_activity = {}
    recorder._lowrank_flop_error = None
    recorder._deferred_calculated_step_flops = []
    recorder._flushed_step_rows = {}
    statuses = torch.zeros((2, 2), dtype=torch.int32)
    statuses[1, layer] = 105
    recorder._language_activity_rows = [
        {"global_step": step, "materialised_activity": {"global_step": step},
         "routing_status": statuses[step]}
        for step in (0, 1)
    ]
    monkeypatch.setattr(recorder, "_materialize_deferred_selected_energy_rows", lambda steps: None)
    monkeypatch.setattr(recorder, "_materialize_lre_observe_facts", lambda steps: None)
    monkeypatch.setattr(recorder, "_materialize_deferred_calculated_step_flops", lambda steps: None)
    monkeypatch.setattr(recorder, "_store_flushed_step", lambda step: None)
    monkeypatch.setattr(recorder, "_publish_confirmed_step_rows", lambda step: None)
    with pytest.raises(RuntimeError, match=rf"step 1.*layer {layer}.*105"):
        recorder._flush_completed_prefix(2, synchronize=False)
    assert recorder._last_flushed_completed_step == 1
    assert recorder._step_slots == {1: 1}
    assert recorder._language_activity_rows[0]["materialised_activity"] == {"global_step": 0}


@pytest.mark.parametrize(
    ("failure_step", "runtime_error", "expected"),
    [(0, 201, "CAT trajectory failed at step 0"),
     (1, 201, "CAT trajectory failed at step 1"),
     (1, 105, "MoE routing failed at step 1, layer 1, code 105")],
)
def test_host_wikitext_activity_preserves_cat_error_precedence(
    failure_step: int, runtime_error: int, expected: str
) -> None:
    recorder = _host_retry_recorder(2)
    recorder._last_flushed_completed_step = 1
    recorder._language_activity_rows = [
        {"global_step": 1, "routing_status": torch.tensor([0, 105])}
    ]
    recorder.execution_report_reader = lambda: {
        "first_failed_step": failure_step,
        "runtime_error": runtime_error,
        "estimator_error": None,
        "completed_global_step": failure_step,
    }
    with pytest.raises(RuntimeError, match=expected):
        recorder._check_route_statuses(2)


def test_host_lre_prefix_failed_cleanup_discards_suffix(monkeypatch: pytest.MonkeyPatch) -> None:
    from experiments.metrics.timing import _DeferredStepFlops

    recorder = _host_retry_recorder(2)
    recorder._diagnostic_sealed = False
    recorder.diagnostic_only = False
    recorder._started = True
    recorder._trajectory_start_ns = 1
    recorder._active_steps = set()
    recorder._active_sections = set()
    recorder._active_estimates = set()
    recorder._active_observes = set()
    recorder._ended = False
    recorder._last_flushed_completed_step = 0
    recorder._step_outcomes = {0: "completed", 1: "failed"}
    recorder._step_slots = {0: 0, 1: 1}
    recorder._slot_steps = {0: 0, 1: 1}
    recorder._temporal_fact_slots = {0: 0, 1: 1}
    recorder._step_recorder = SimpleNamespace(release_slot=lambda slot: released.append(slot))
    recorder._device_step_activity = {1: object()}
    recorder._deferred_diagnostic_metric_rows = [{"source_step": 1}]
    recorder._deferred_calculated_step_flops = [_DeferredStepFlops(step=1, examples=1,
        selection=None, estimate=None, step_flops_provider=None)]
    recorder._lre_observe_fact_steps = {1}
    recorder._lre_observe_fact_slots = {1: 1}
    recorder._lre_query_rank_by_step = {1: 1}
    recorder.execution_report_reader = None
    released: list[int] = []
    def flush(prefix: int, *, synchronize: bool) -> None:
        assert prefix == 1 and not synchronize
        recorder._step_slots.pop(0)
        recorder._slot_steps.pop(0)
        recorder._temporal_fact_slots.pop(0)
        recorder._last_flushed_completed_step = 1
        released.append(0)
    monkeypatch.setattr(recorder, "_synchronize", lambda: None)
    monkeypatch.setattr(recorder, "_flush_completed_prefix", flush)
    recorder.end_trajectory(outcome="failed")
    assert released == [0, 1]
    assert not recorder._step_slots and not recorder._slot_steps
    assert not recorder._temporal_fact_slots
    assert not recorder._device_step_activity and not recorder._deferred_calculated_step_flops
    assert not recorder._deferred_diagnostic_metric_rows and not recorder._lre_observe_fact_steps


@pytest.mark.cuda
def test_lre_prefix_cuda_confirmed_cutoff_and_ring_reuse(monkeypatch: pytest.MonkeyPatch) -> None:
    from functools import partial
    from cat.flops import LowRankFlopFactError, build_step_flops
    from experiments.metrics.timing import _DeferredStepFlops

    assert torch.cuda.is_available()
    recorder = _host_retry_recorder(1)
    recorder.event_capacity = 1
    recorder._step_slots = {0: 0}
    recorder._slot_steps = {0: 0}
    recorder._step_outcomes = {0: "completed"}
    recorder._last_flushed_completed_step = 0
    recorder._step_recorder = None
    recorder._device_step_activity = {}
    recorder._step_activity = {step: {"realised_active_coordinate_count": 4,
        "realised_dormant_coordinate_count": 0, "realised_forced_coordinate_count": 0}
        for step in (0, 1)}
    recorder._lowrank_flop_error = None
    recorder._calculated_flop_rows = []
    recorder._flushed_step_rows = {}
    recorder._training_flops = 0
    recorder._deferred_calculated_step_flops = []
    recorder._moe_route_fact_snapshots = torch.empty((1, 2, 4), device="cuda", dtype=torch.int64)
    source = torch.ones((2, 4), device="cuda", dtype=torch.int64)
    model = SimpleNamespace(moe_route_count_device_facts_for_step=lambda step: tuple(source))
    lookup = partial(lambda **kwargs: None, model=model)
    seen: list[Any] = []
    def provider(**kwargs: Any) -> Any:
        seen.append(kwargs["flop_facts"]["moe_route_facts"])
        if kwargs["step"] == 1:
            raise LowRankFlopFactError("invalid step 1")
        return build_step_flops(operation_flops={"forward": 3},
            operation_sections={"forward": "forward"}, physical_norm_flops=0)
    monkeypatch.setattr(recorder, "_materialize_deferred_selected_energy_rows", lambda steps: None)
    monkeypatch.setattr(recorder, "_store_flushed_step", lambda step: None)
    monkeypatch.setattr(recorder, "_publish_confirmed_step_rows", lambda step: None)
    monkeypatch.setattr(recorder, "_synchronize", torch.cuda.synchronize)
    for step in (0, 1):
        if step:
            assert recorder._assign_slot(step) == 0
            recorder._step_outcomes[step] = "completed"
            source.fill_(2)
        route = recorder._snapshot_moe_route_facts(lookup, step)
        recorder._deferred_calculated_step_flops.append(_DeferredStepFlops(step=step, examples=1,
            selection=None, estimate=None, step_flops_provider=provider, route_facts=route))
        recorder._pending_completed_work[step] = (0, 0)
        recorder._flush_completed_prefix(step + 1, synchronize=True)
    assert seen == [((1, 1, 1, 1), (1, 1, 1, 1)), ((2, 2, 2, 2), (2, 2, 2, 2))]
    assert [row["global_step"] for row in recorder._calculated_flop_rows] == [0, 1]
    assert recorder._calculated_flop_rows[1]["step_flops"] is None
    assert any("invalid step 1" in str(error) for error in recorder._flop_measurement_errors)


@pytest.mark.cuda
def test_lre_prefix_cuda_all_owned_facts_and_failed_suffix(tmp_path: Path) -> None:
    from functools import partial
    from cat.flops import LowRankFlopFactError, build_step_flops

    assert torch.cuda.is_available()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        recorder = UnifiedMeasurements(tmp_path, event_capacity=1, workload=_public_workload(8))
        recorder._moe_route_fact_snapshots = torch.empty((1, 2, 4), device="cuda", dtype=torch.int64)
        counts = torch.tensor(1, device="cuda", dtype=torch.int64)
        selected = torch.tensor([0, 1], device="cuda", dtype=torch.int64)
        dormant = torch.tensor(7, device="cuda", dtype=torch.int64)
        recorder._selected_index_snapshots = torch.empty((1, 2), device="cuda", dtype=torch.int64)
        clip = torch.tensor(False, device="cuda")
        route_source = torch.ones((2, 4), device="cuda", dtype=torch.int64)
        model = SimpleNamespace(moe_route_count_device_facts_for_step=lambda step: tuple(route_source))
        current = {"step": 0}
        def _capture_step_telemetry(**kwargs: Any) -> bool:
            assert torch.cuda.current_stream() == stream
            kwargs["observe_i64_destination"].zero_()
            kwargs["observe_i64_destination"][1].fill_(current["step"] + 1)
            kwargs["observe_i64_destination"][3].fill_(current["step"])
            kwargs["query_i64_destination"].zero_()
            kwargs["query_i64_destination"][2].fill_(current["step"])
            kwargs["query_f64_destination"].zero_()
            kwargs["factor_width_destination"].fill_(1)
            return True
        runtime = SimpleNamespace(estimator=SimpleNamespace(r_max=1, _capture_step_telemetry=_capture_step_telemetry))
        seen: list[Any] = []
        def provider(*, model: Any, **kwargs: Any) -> Any:
            seen.append((kwargs["selection"].diagnostics.lre_observe_facts,
                         kwargs["selection"].diagnostics.lre_query_facts, kwargs["flop_facts"]))
            if kwargs["step"] == 1:
                raise LowRankFlopFactError("invalid second step")
            return build_step_flops(operation_flops={"forward": 3},
                operation_sections={"forward": "forward"}, physical_norm_flops=0)
        bound_provider = partial(provider, model=model)
        capture_begin = torch.cuda.Event(enable_timing=True)
        capture_end = torch.cuda.Event(enable_timing=True)
        recorder.begin_trajectory()
        for step in range(3):
            current["step"] = step
            recorder.begin_step(step)
            for section in CANONICAL_SECTION_IDS[:-1]:
                recorder.begin_section(section, step)
                recorder.end_section(section, step, outcome="completed")
            recorder.begin_section("observe_active", step)
            capture_begin.record()
            assert torch.cuda.current_stream() == stream
            recorder.record_calculated_step_flops(step=step, examples=1, runtime=runtime,
                selection=SimpleNamespace(active_indices=selected, diagnostics=SimpleNamespace(
                    active_count_device=counts, dormant_count_device=dormant)),
                step_flops_provider=bound_provider,
                flop_facts={"dormant_clip_scale_non_unit": clip, "physical_norm_flops": counts})
            assert torch.cuda.current_stream() == stream
            capture_end.record()
            counts.add_(1)
            dormant.sub_(1)
            selected.add_(1)
            route_source.add_(1)
            recorder.end_section("observe_active", step, outcome="completed")
            recorder.end_step(step, outcome="failed" if step == 2 else "completed")
            if step < 2:
                recorder.record_completed_work(step=step, examples=1)
                recorder._flush_completed_prefix(step + 1, synchronize=True)
                boundaries = recorder._boundary_events[0]
                assert boundaries[-3].elapsed_time(capture_begin) >= 0.0
                assert capture_begin.elapsed_time(capture_end) >= 0.0
                assert capture_end.elapsed_time(boundaries[-1]) >= 0.0
                assert recorder._active_count_snapshots[0].item() == step + 1
                assert recorder._selected_index_snapshots[0].cpu().tolist() == [step, step + 1]
        recorder.end_trajectory(outcome="failed")
        assert [row["global_step"] for row in recorder._calculated_flop_rows] == [0, 1]
        assert recorder._calculated_flop_rows[1]["step_flops"] is None
        assert any("invalid second step" in str(error) for error in recorder._flop_measurement_errors)
        assert [row[2]["physical_norm_flops"] for row in seen] == [1, 2]
        assert [row[2]["moe_route_facts"][0] for row in seen] == [(1, 1, 1, 1), (2, 2, 2, 2)]
        assert not recorder._step_slots and not recorder._deferred_calculated_step_flops


def test_cat_capacity_includes_first_boundary_partial_row() -> None:
    """Selected-index staging includes the first row after the warmup boundary."""

    recorder = object.__new__(UnifiedMeasurements)
    recorder.event_capacity = 201
    recorder.config = SimpleNamespace(cat=SimpleNamespace(warmup_steps=200))
    recorder._started = False
    recorder._selected_index_snapshots = None
    recorder._cat_setup_report = {}
    recorder._require_unsealed_diagnostic = lambda: None

    recorder.bind_cat_capacity(3)

    assert recorder._selected_index_snapshots.shape == (201, 3)


def test_initial_cat_capacity_includes_first_boundary_partial_row() -> None:
    """Initial selected-index staging matches the later boundary-aware bind."""

    recorder = object.__new__(UnifiedMeasurements)
    recorder.event_capacity = 201
    recorder.config = SimpleNamespace(cat=SimpleNamespace(warmup_steps=200))

    assert recorder._partial_selected_index_row_capacity() == 201


def test_partial_activity_uses_its_event_count_slot_after_compaction() -> None:
    """Compact selected-index slots must retain the full event-ring count slot."""

    recorder = object.__new__(UnifiedMeasurements)
    recorder._active_count_snapshots = torch.tensor([111, 3], dtype=torch.int64)
    recorder._selected_index_snapshots = torch.tensor([[10, 11, 12]], dtype=torch.int64)

    activity = _DeviceStepActivity(
        active_count_slot=1,
        dormant_count_slot=None,
        selected_index_slot=0,
        selected_unit_mask_slot=None,
        whole_unit_overshoot_slot=None,
        unsupported_count_names=(),
        unsupported_aggregate_names=(),
        aggregate_selector_kind=None,
        aggregate_ids_selected=(),
        aggregate_unit_ids=(),
        aggregate_budget_overshoot_reason=None,
        aggregate_minimum_constraint_applied=False,
        forced_count=0,
        total_count=3,
        candidate_count=3,
        requested_active_ratio=0.1,
        requested_active_count=None,
        flat_indices_selected=None,
        unit_count=0,
        host_selected_unit_count=None,
        host_whole_unit_overshoot=None,
        warmup_step=False,
        full_active=False,
    )

    assert list(recorder._materialize_selected_indices(activity)) == [10, 11, 12]


@pytest.mark.cuda
def test_lre_prefix_cuda_baseline_route_facts_use_owned_slots(tmp_path: Path) -> None:
    """Retain baseline route facts through real recorder capture and slot reuse."""

    from functools import partial
    from cat.flops import build_step_flops

    assert torch.cuda.is_available()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        recorder = UnifiedMeasurements(tmp_path, event_capacity=1, workload=_public_workload(8))
        recorder._moe_route_fact_snapshots = torch.empty((1, 2, 4), device="cuda", dtype=torch.int64)
        source = torch.ones((2, 4), device="cuda", dtype=torch.int64)
        model = SimpleNamespace(moe_route_count_device_facts_for_step=lambda step: tuple(source))
        seen: list[Any] = []
        def provider(*, model: Any, **kwargs: Any) -> Any:
            assert kwargs["selection"] is None
            seen.append(kwargs["flop_facts"]["moe_route_facts"])
            return build_step_flops(operation_flops={"forward": 3},
                operation_sections={"forward": "forward"}, physical_norm_flops=0)
        recorder.begin_trajectory()
        for step in range(2):
            recorder.begin_step(step)
            for section in CANONICAL_SECTION_IDS:
                recorder.begin_section(section, step)
                if section == "observe_active":
                    assert torch.cuda.current_stream() == stream
                    recorder.record_calculated_step_flops(step=step, examples=1, runtime=None,
                        step_flops_provider=partial(provider, model=model))
                    source.add_(1)
                recorder.end_section(section, step, outcome="completed")
            recorder.end_step(step, outcome="completed")
            recorder.record_completed_work(step=step, examples=1)
            recorder._flush_completed_prefix(step + 1, synchronize=True)
        recorder.end_trajectory(outcome="completed")
        assert [row[0] for row in seen] == [(1, 1, 1, 1), (2, 2, 2, 2)]
        assert [row["global_step"] for row in recorder._calculated_flop_rows] == [0, 1]
        assert not recorder._step_slots and not recorder._deferred_calculated_step_flops


@pytest.mark.cuda
def test_wikitext_activity_cuda_capture_survives_workspace_and_ring_reuse(tmp_path: Path) -> None:
    """Current-stream snapshots preserve two distinct confirmed MoE activity rows."""

    from experiments.metrics.evidence import _materialise_language_activity

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        workload = _public_workload(8)
        workload.metadata = {
            "protocol_id": "moe_wikitext2",
            "route_id": "moe_wikitext2__cat",
            "eligible_expert_count": 8,
        }
        counts = torch.tensor([[2, 2, 0, 0], [2, 2, 0, 0]], device="cuda", dtype=torch.int64)
        route = torch.tensor([[2, 2, 0, 0, 0, 2], [2, 2, 0, 0, 0, 2]], device="cuda", dtype=torch.int64)
        workload.model.routing_counts = tuple(counts)
        workload.model.routing_activity = tuple(route)
        workload.model.routing_status = tuple(torch.tensor(0, device="cuda", dtype=torch.int64) for _ in range(2))
        workload.model.routing_diagnostics = None
        workload.moe_route_count_device_facts_for_step = lambda step: tuple(counts)
        recorder = UnifiedMeasurements(tmp_path, event_capacity=1, workload=workload, language_activity_required=True)
        mask = torch.tensor([1., 1., 0., 0., 1., 1., 0., 0.], device="cuda")
        unit_ids = tuple(f"layer:{layer}:expert:{expert}" for layer in (2, 5) for expert in range(4))
        selection = SimpleNamespace(diagnostics=SimpleNamespace(
            unit_ids=unit_ids, selected_unit_ids=(),
            selected_unit_mask_device=(1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0),
        ))
        recorder.begin_trajectory()
        for step in range(2):
            recorder.begin_step(step)
            for section in CANONICAL_SECTION_IDS:
                recorder.begin_section(section, step)
                if section == "observe_active":
                    if step == 1:
                        selection.diagnostics.selected_unit_mask_device = (1.0,) * 8
                    recorder._snapshot_selected_unit_mask(step=step, value=mask, unit_count=8)
                    recorder.record_language_activity(workload, (torch.zeros((1, 2), device="cuda"),),
                                                      selection=selection, global_step=step)
                    mask.fill_(1.)
                    counts.copy_(torch.tensor([[1, 1, 1, 1]] * 2, device="cuda"))
                    route[:, 4].fill_(2)
                recorder.end_section(section, step, outcome="completed")
            recorder.end_step(step, outcome="completed")
            recorder.record_completed_work(step=step, examples=1)
            recorder._flush_completed_prefix(step + 1, synchronize=True)
        recorder.end_trajectory(outcome="completed")
        rows = [_materialise_language_activity(row) for row in recorder._language_activity_rows]
        assert [row["active_expert_block_fraction"] for row in rows] == [0.5, 1.0]
        assert [row["moe_reroute_fraction"] for row in rows] == [0.0, 1.0]


def test_quality_error_preserves_independent_checks() -> None:
    """MOVIELENS-FIDELITY-001: estimator quality errors preserve independent checks."""
    recorder = object.__new__(UnifiedMeasurements)
    recorder._flop_measurement_errors = []
    error = {"code": "nonfinite_scores", "global_step": 5, "field": "auc",
             "expected": "finite scores", "observed": {"nan": 1, "checkpoint_id": "epoch_1"},
             "message": "MovieLens scores are non-finite"}
    details = {"flops": {"flops_applicable": True}, "protocol_resources": {"applicable": True},
               "sparse_conformance": {"applicable": False}}
    checks = recorder._measurement_checks(public_metrics={"auc": None}, product_reasons={},
                                          details=details, quality_errors=[error])
    assert checks["quality"] == {"state": "error", "errors": [error]}
    assert checks["wall_time"]["state"] == "ok"
    assert checks["resources"]["state"] == "ok"
    assert recorder._measurement_checks(public_metrics={}, product_reasons={}, details=details,
                                        quality_errors=[])["quality"]["state"] == "not_applicable"
    assert recorder._measurement_checks(public_metrics={"auc": 0.5}, product_reasons={}, details=details,
                                        quality_errors=[])["quality"]["state"] == "ok"


def test_flop_complete_applicable_measurement_is_accepted() -> None:
    """FLOP-COMPLETE-001: complete applicable evidence is accepted as complete."""

    recorder = object.__new__(UnifiedMeasurements)
    recorder._flop_measurement_errors = []
    checks = recorder._measurement_checks(
        public_metrics={"loss": 1.0},
        product_reasons={"flops": ()},
        details={
            "flops": {"flops_applicable": True},
            "protocol_resources": {"applicable": False},
            "sparse_conformance": {"applicable": False},
        },
    )

    assert checks["flops"] == {"state": "ok", "errors": []}


def test_flop_missing_applicable_component_is_not_coerced_to_success() -> None:
    """FLOP-COMPLETE-001: a missing applicable component remains an error."""

    recorder = object.__new__(UnifiedMeasurements)
    recorder._flop_measurement_errors = []
    checks = recorder._measurement_checks(
        public_metrics={"loss": 1.0},
        product_reasons={"flops": ("missing_flop_component:exact_values",)},
        details={
            "flops": {"flops_applicable": True},
            "protocol_resources": {"applicable": False},
            "sparse_conformance": {"applicable": False},
        },
    )

    assert checks["flops"]["state"] == "error"
    assert checks["flops"]["errors"][0]["code"] == "missing_flop_component:exact_values"


def test_flop_inapplicable_measurement_is_explicitly_not_applicable() -> None:
    """FLOP-COMPLETE-001: inapplicable work is not presented as missing evidence."""

    recorder = object.__new__(UnifiedMeasurements)
    recorder._flop_measurement_errors = []
    checks = recorder._measurement_checks(
        public_metrics={"loss": 1.0},
        product_reasons={"flops": ()},
        details={
            "flops": {"flops_applicable": False},
            "protocol_resources": {"applicable": False},
            "sparse_conformance": {"applicable": False},
        },
    )

    assert checks["flops"] == {"state": "not_applicable", "errors": []}


def test_quality_error_finalisation_writes_independent_evidence(tmp_path: Path) -> None:
    """The actual recorder writes null quality with its structured error and timing."""
    import json
    from experiments.outputs import OrdinaryTerminalMetadata, initial_ordinary_status, sha256_file
    (tmp_path / "resolved.toml").write_text(
        '[use_case]\nprotocol_id = "movielens_dlrm"\nseed = 0\n', encoding="utf-8"
    )
    class Event:
        def record(self) -> None:
            pass
    model = SimpleNamespace(parameters=lambda: iter((torch.nn.Parameter(torch.ones(1)),)))
    recorder = UnifiedMeasurements(tmp_path, event_capacity=1, workload=SimpleNamespace(model=model),
                                   event_factory=Event, synchronizer=lambda: None,
                                   elapsed_ms=lambda start, end: 1.0)
    recorder.begin_trajectory()
    recorder.begin_step(0)
    for section in CANONICAL_SECTION_IDS:
        recorder.begin_section(section, 0)
        recorder.end_section(section, 0, outcome="completed")
    recorder.end_step(0, outcome="completed")
    recorder.record_completed_work(step=0, examples=1)
    recorder.record_diagnostic_metric_row(
        {
            "row_type": "step_diagnostic",
            "completed_global_step": 1,
            "checkpoint_id": "epoch_1",
            "auc": None,
            "cumulative_training_wall_time_seconds_at_checkpoint": 0.5,
        }
    )
    recorder.end_trajectory(outcome="completed")
    metadata = OrdinaryTerminalMetadata(status=initial_ordinary_status(), seed=0, device="cuda", provenance={
        "format_version": "cat_provenance_v1",
        "resolved_toml_sha256": sha256_file(tmp_path / "resolved.toml"),
        "source_config": "configs/test-suite/linear_mnist/baseline_torch/experiment.toml",
        "execution_identity": {"test": "quality_error"}})
    from experiments.workloads.movielens import _movielens_quality_payload
    error = {"code": "nonfinite_scores", "global_step": None, "field": "auc",
             "expected": "finite scores", "observed": {"nan": 1},
             "message": "MovieLens scores are non-finite"}
    _, errors = _movielens_quality_payload(
        {"epoch_1": {"_quality_errors": [error]}},
        [{"checkpoint_id": "epoch_1", "completed_global_step": 1}], [], 1)
    assert errors[0]["global_step"] == 0
    summary = recorder.finalize(terminal_metadata=metadata, terminal_metrics={"auc": None, "_quality_errors": errors})
    assert json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))["state"] == "completed"
    assert summary["checks"]["quality"] == {"state": "error", "errors": errors}
    assert summary["checks"]["wall_time"]["state"] == "ok"
    rows = [json.loads(line, parse_constant=lambda value: pytest.fail(value)) for line in
            (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len([row for row in rows if "auc" in row and row["auc"] is None]) == 1
    stored = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"),
                        parse_constant=lambda value: pytest.fail(value))
    assert stored["checks"]["quality"]["errors"] == errors


def test_quality_error_bounded_movielens_finalisation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Persist terminal and snapshot errors from actual bounded host evaluation."""
    import json
    import math
    from experiments.outputs import OrdinaryTerminalMetadata, initial_ordinary_status, sha256_file
    from experiments.workloads import movielens
    (tmp_path / "resolved.toml").write_text(
        '[use_case]\nprotocol_id = "movielens_dlrm"\nseed = 0\n', encoding="utf-8"
    )

    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scores = torch.nn.Parameter(torch.tensor([2.0, 0.0]))

        def forward(self, users, items, *, global_step):
            return self.scores

    class Event:
        def record(self) -> None:
            pass

    class Loader:
        def __iter__(self):
            yield (torch.tensor([1, 1]), torch.tensor([7, 8]), torch.tensor([1., 1.]))
            raise AssertionError("Evaluation exceeded its batch bound")

    model = Model().train()
    original_to = torch.Tensor.to
    monkeypatch.setattr(torch.Tensor, "to", lambda tensor, *args, **kwargs:
                        tensor if kwargs.get("device") == "cuda" else original_to(tensor, *args, **kwargs))
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs:
                        {"format_version": "cat_scientific_snapshot_v1",
                         "model_state": {"scores": torch.tensor([1., 0.])}})
    terminal = movielens._evaluate_movielens(model, Loader(), 1)
    completion = ({"checkpoint_id": "epoch_1", "completed_global_step": 1, "path": "snap.pt"},)
    snapshot = movielens._movielens_checkpoint_quality_rows(
        model=model, evaluation_loader=Loader(), result_dir=tmp_path, completion_rows=completion,
        byte_rows=[{"checkpoint_id": "epoch_1"}], validation_max_batches=1)
    rows, errors = movielens._movielens_quality_payload(snapshot, completion, terminal.pop("_quality_errors"), 1)
    assert model.training and torch.equal(model.scores, torch.tensor([2., 0.]))
    assert {(error["field"], error["global_step"], error["observed"]["checkpoint_id"]) for error in errors} == {
        ("auc", 0, "terminal"), ("auc", 0, "epoch_1")}
    assert all(set(error) == {"code", "global_step", "field", "expected", "observed", "message"}
               for error in errors)
    for quality in (terminal, rows["epoch_1"]):
        assert quality["auc"] is None
        assert math.isfinite(quality["validation_bce"]) and math.isfinite(quality["ndcg_at_10"])

    recorder = UnifiedMeasurements(tmp_path, event_capacity=1, workload=SimpleNamespace(model=model),
                                   event_factory=Event, synchronizer=lambda: None,
                                   elapsed_ms=lambda start, end: 1.0)
    recorder.begin_trajectory()
    recorder.begin_step(0)
    for section in CANONICAL_SECTION_IDS:
        recorder.begin_section(section, 0)
        recorder.end_section(section, 0, outcome="completed")
    recorder.end_step(0, outcome="completed")
    recorder.record_completed_work(step=0, examples=2)
    recorder.record_diagnostic_metric_row(
        {
            "row_type": "step_diagnostic",
            **rows["epoch_1"],
            "completed_global_step": 1,
            "checkpoint_id": "epoch_1",
            "cumulative_training_wall_time_seconds_at_checkpoint": 0.5,
        }
    )
    recorder.end_trajectory(outcome="completed")
    metadata = OrdinaryTerminalMetadata(status=initial_ordinary_status(), seed=0, device="cuda", provenance={
        "format_version": "cat_provenance_v1",
        "resolved_toml_sha256": sha256_file(tmp_path / "resolved.toml"),
        "source_config": "configs/test-suite/linear_mnist/baseline_torch/experiment.toml",
        "execution_identity": {"test": "quality_error"}})
    summary = recorder.finalize(terminal_metadata=metadata, terminal_metrics={**terminal, "_quality_errors": errors})
    assert json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))["state"] == "completed"
    assert summary["checks"]["quality"] == {"state": "error", "errors": errors}
    assert summary["checks"]["wall_time"]["state"] == "ok"
    stored = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"),
                        parse_constant=lambda value: pytest.fail(value))
    metrics = [json.loads(line, parse_constant=lambda value: pytest.fail(value)) for line in
               (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert stored["checks"]["quality"]["errors"] == errors
    assert len([row for row in metrics if row.get("auc", 1) is None]) == 1
    assert stored["checks"]["wall_time"]["state"] == "ok"
    assert stored["checks"]["resources"]["state"] == summary["checks"]["resources"]["state"]
