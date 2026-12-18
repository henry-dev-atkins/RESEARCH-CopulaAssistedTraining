"""CPU checks for CIFAR partial FLOP publication."""

import copy
import json
import shutil
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from cat.flops import build_partial_step_flops
from cat.recording import CANONICAL_SECTION_IDS
from experiments import outputs
from experiments.outputs import _ordinary_flop_evidence_errors


@pytest.mark.parametrize("sampling,physical_missing,cat,deferred,corrupt", [
    (False, False, False, False, False), (True, False, False, False, False),
    (True, True, False, False, False), (False, False, True, False, False),
    (False, False, True, True, True), (False, False, True, True, False),
])
def test_cifar_partial_publication_and_reuse(
        tmp_path: Path, sampling: bool, physical_missing: bool, cat: bool, deferred: bool, corrupt: bool,
        monkeypatch: pytest.MonkeyPatch,
        ) -> None:
    """Publish and reuse real CIFAR-provider rows with host event timing."""
    from experiments.config import load_and_validate_config, serialize_resolved_toml_utf8, validate_resolved_config
    from experiments.measurements import UnifiedMeasurements
    from experiments.workloads import cifar10
    from cat.selectors.base import resolve_coordinate_budget
    from tests.experiments.test_outputs import _HostEvent, _elapsed_ms, _public_workload
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 0)

    source = (Path("configs/paper-suite/cifar10_loss_sampling/loss_prioritised_sampler_baseline_torch/seed0/experiment.toml")
              if sampling else Path("configs/paper-suite/cifar10_resnet18/lr_1_cat_ar0p1_zero_random_gradient_cpp/seed0/experiment.toml")
              if cat else Path("configs/test-suite/cifar10_resnet18/baseline_torch/experiment.toml"))
    config = load_and_validate_config(source)
    if deferred:
        document = copy.deepcopy(config.raw)
        document["CAT"]["warmup_steps"] = 0
        config = validate_resolved_config(document, source_config=source)
    root = tmp_path / "result"
    root.mkdir()
    outputs.write_atomic(root / "resolved.toml", serialize_resolved_toml_utf8(config.raw))
    digest = outputs.sha256_file(root / "resolved.toml")
    identity = {"test": "host-cifar-provider"}
    metadata = outputs.OrdinaryTerminalMetadata(
        status=outputs.initial_ordinary_status(), seed=0, device="cuda",
        provenance={"format_version": "cat_provenance_v1p8", "source_config": source.as_posix(),
                    "resolved_toml_sha256": digest, "execution_identity": identity})
    if sampling:
        setup = {"policy": "loss_prioritised", "boundary": "host work and completed device operations",
                 "image_label": {"image_bytes": 50_000 * 3072, "label_bytes": 50_000 * 8,
                                 "bytes": 50_000 * 3080, "transfer_occurred": True, "elapsed_seconds": 0.0},
                 "stable_ids": {"bytes": 50_000 * 8, "transfer_occurred": True, "elapsed_seconds": 0.0},
                 "augmentation_plan": {"bytes": 100 * 50_000 * 3, "transfer_occurred": False,
                                       "elapsed_seconds": 0.0},
                 "seed_table": {"status": "measured", "epochs": 100, "draws_per_epoch": 50_000,
                                "bytes": 100 * 50_000 * 8, "transfer_occurred": True, "elapsed_seconds": 0.0},
                 "measurement_errors": []}
        metadata.provenance["cifar_sampling_setup"] = setup
    workload = _public_workload(1)
    geometry = None
    selected_unit = None
    if cat:
        workload.model = cifar10.CIFAR10ResNet18()
        geometry = cifar10._build_cifar_geometry(workload.model, config)
        selected_unit = next(unit for unit in geometry.units if unit.unit_id == "basic_block:stage3:1")
        assert selected_unit.coordinate_cost >= resolve_coordinate_budget(
            geometry, config.cat.active_ratio, config.cat.active_count)
    coordinate_count = geometry.total_coordinates if geometry is not None else 100
    facts = {"coupled_active_coordinates": 0, "coupled_dormant_coordinates": 0,
             "decoupled_coordinates": coordinate_count}
    if not physical_missing:
        facts["physical_norm_flops"] = 202
    workload.step_flops = partial(
        cifar10._cifar_resnet_flop_provider, config=config, coordinate_count=coordinate_count,
        unit_ids=tuple(unit.unit_id for unit in geometry.units) if geometry is not None else (),
        extension="loss_sampling" if sampling else None,
        sampling_schedule=(50_000, 128, 50_000) if sampling else None,
        flop_facts=facts,
    )
    steps = 392 if sampling else 1
    _HostEvent.counter = 0
    recorder = UnifiedMeasurements(root, event_capacity=steps, workload=workload, config=config,
                                   event_factory=_HostEvent, synchronizer=lambda: None,
                                   elapsed_ms=_elapsed_ms, hardware_name="host test")
    recorder.begin_trajectory()
    for step in range(steps):
        batch = 80 if sampling and step == 390 else (128 if sampling else 1)
        recorder.begin_step(step)
        for section in CANONICAL_SECTION_IDS:
            recorder.begin_section(section, step)
            recorder.end_section(section, step, outcome="completed")
        recorder.end_step(step, outcome="completed")
        recorder.record_completed_work(step=step, examples=batch)
        if cat:
            assert geometry is not None and selected_unit is not None
            forced = len(geometry.forced_indices)
            candidate = len(geometry.candidate_indices)
            selected = selected_unit.coordinate_cost if deferred else candidate - forced
            active = forced + selected
            activity = dict(recorder._default_activity_row(None))
            activity.update(
                cat_warmup_step=not deferred,
                realised_active_coordinate_count=active,
                realised_dormant_coordinate_count=candidate - selected,
                realised_forced_coordinate_count=forced,
                realised_candidate_coordinate_count=candidate,
                realised_selected_candidate_coordinate_count=selected + int(corrupt),
                functional_active_ratio=active / (candidate + forced),
            )
            if deferred:
                activity["aggregate_ids_selected"] = (selected_unit.unit_id,)
            recorder._step_activity[step] = activity
        if deferred:
            selection = SimpleNamespace(diagnostics=SimpleNamespace())
        else:
            selection = None
        recorder.record_calculated_step_flops(step=step, examples=batch, runtime=None, selection=selection)
        if deferred:
            assert not recorder._deferred_calculated_step_flops[-1].is_immediate
        if sampling and step == 390:
            snapshot = outputs.write_scientific_snapshot(
                root, name="epoch_1", step=391, epoch=1, producer_result=root.as_posix(),
                producer_config=source.as_posix(), producer_resolved_toml_sha256=digest,
                scientific_state={"model_state": workload.model.state_dict()}, evaluation_role="validation")
            outputs.write_snapshot_index(root, (snapshot,))
            recorder.record_snapshot_completion(
                    {"producer_result": root.as_posix(), "resolved_toml_sha256": digest,
                     "name": "epoch_1", "checkpoint_id": "epoch_1", "evaluation_role": "validation",
                     "epoch": 1, "step": 391,
                 "snapshot_epoch": 1, "completed_optimizer_steps": 391, "path": snapshot.path,
                 "byte_length": snapshot.byte_length, "sha256": snapshot.sha256,
                 "model_state_sha256": snapshot.model_state_sha256},
                completed_global_step=391, checkpoint_id="epoch_1",
                cumulative_training_wall_time_seconds=0.1,
                checkpoint_artifact_completion_elapsed_seconds=0.0, runtime=None)
            recorder.record_diagnostic_metric_row({"completed_global_step": 391, "checkpoint_id": "epoch_1",
                    "path": snapshot.path, "sha256": snapshot.sha256,
                    "cumulative_training_wall_time_seconds_at_checkpoint": 0.1,
                    "checkpoint_validation_accuracy": 0.5, "checkpoint_validation_cross_entropy": 0.25})
    recorder.end_trajectory(outcome="completed")
    recorder.finalize(terminal_metadata=metadata, terminal_metrics={"validation_accuracy": 0.5,
                      "validation_cross_entropy": 0.25,
                      "model_state_sha256": outputs._state_digest(workload.model.state_dict())})
    status = outputs.load_ordinary_status(root)
    if corrupt:
        assert status.state == "failed" and status.failure_stage == "output"
        assert "vision candidate evidence is inconsistent" in status.exception_message
        return
    assert status.state == "completed"
    rows = [json.loads(line) for line in (root / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    summary_path = root / "summary.json"
    original = summary_path.read_bytes()
    summary = json.loads(original)
    complete_dense_row = not sampling and not cat and not physical_missing
    if complete_dense_row:
        assert summary["flops"]["training_flops"] > 0
    else:
        assert summary["flops"]["training_flops"] is None
    assert summary["checks"]["quality"]["state"] == "ok"
    if complete_dense_row:
        assert all(row["step_flops"] > 0 for row in rows)
    else:
        assert all(row["step_flops"] is None for row in rows)
    assert rows[0]["operation_flops"]["cifar_stem_weight_gradient"] > 0
    if cat and not deferred:
        assert "cifar_resnet_selected_gradient" not in rows[0]["operation_flops"]
        assert "cifar_resnet_exact_unscale_and_packing" not in rows[0]["operation_flops"]
        assert rows[0]["section_flops"]["prepare_exact_values"] is None
        assert all(rows[0]["section_flops"][section] is None for section in
                   ("estimate_dormant", "observe_active", "optimizer_state", "apply_update"))
        fields = {error["field"] for error in summary["checks"]["flops"]["errors"]}
        assert {"cifar_active_count", "cifar_selection_membership", "cifar_estimator_query_facts",
                "cifar_estimator_observe_facts"} <= fields
    if deferred:
        expected = cifar10._cifar_selected_gradient_flops(
            (selected_unit.unit_id,),
            SimpleNamespace(diagnostics=SimpleNamespace(selected_unit_ids=(selected_unit.unit_id,))),
            None,
            step=0,
            batch=1,
            saved_statistics=True,
        )
        assert rows[0]["operation_flops"]["cifar_resnet_selected_gradient"] == expected
        assert rows[0]["aggregate_ids_selected"] == ["basic_block:stage3:1"]
        assert rows[0]["realised_selected_candidate_coordinate_count"] == selected_unit.coordinate_cost
        assert rows[0]["realised_active_coordinate_count"] + rows[0]["realised_dormant_coordinate_count"] == coordinate_count
        fields = {error["field"] for error in summary["checks"]["flops"]["errors"]}
        assert "cifar_active_count" not in fields
        assert "cifar_selection_membership" not in fields
    if sampling:
        assert [rows[i]["operation_flops"]["cifar_sampling_epoch_known_arithmetic"]
                for i in (0, 390, 391)] == [200_000, 0, 200_000]
        assert rows[390]["operation_flops"]["cifar_sampling_image_arithmetic"] == 3 * 80 * 3 * 32 * 32
        checkpoints = [json.loads(line) for line in (root / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
        assert any(row.get("checkpoint_id") == "epoch_1" and row.get("cumulative_training_flops_at_checkpoint") is None
                   for row in checkpoints)
    required = outputs.ordinary_required_artifacts(snapshots=sampling)
    kwargs = {"expected_digest": digest, "expected_execution_identity": identity, "required_artifacts": required}
    assert outputs.verify_ordinary_reusable_or_block(root, **kwargs) == root
    if physical_missing:
        assert rows[0]["physical_norm_flops"] is None
        assert summary["flops"]["physical_norm_flops"] is None
        assert sum(error["code"] == "missing_physical_norm_flops"
                   for error in summary["checks"]["flops"]["errors"]) == steps
        try:
            document = json.loads(original)
            document["checks"]["flops"]["errors"] = [error for error in document["checks"]["flops"]["errors"]
                                                       if error["code"] != "missing_physical_norm_flops"]
            outputs.write_json_atomic(summary_path, document)
            with pytest.raises(outputs.ExistingResultError, match="FLOP"):
                outputs.verify_ordinary_reusable_or_block(root, **kwargs)
        finally:
            summary_path.write_bytes(original)
    exact_errors = [error for error in summary["checks"]["flops"]["errors"]
                    if error["message"].startswith("exact_values: ")]
    if exact_errors:
        try:
            document = json.loads(original)
            document["checks"]["flops"]["errors"] = [
                error for error in document["checks"]["flops"]["errors"]
                if not error["message"].startswith("exact_values: ")
            ]
            outputs.write_json_atomic(summary_path, document)
            with pytest.raises(outputs.ExistingResultError, match="FLOP"):
                outputs.verify_ordinary_reusable_or_block(root, **kwargs)
        finally:
            summary_path.write_bytes(original)
    steps_path = root / "steps.jsonl"
    original_steps = steps_path.read_bytes()
    try:
        rows[0]["section_flops"]["exact_values"] = 1
        outputs.write_atomic(steps_path, "".join(json.dumps(row) + "\n" for row in rows).encode())
        with pytest.raises(outputs.ExistingResultError, match="FLOP"):
            outputs.verify_ordinary_reusable_or_block(root, **kwargs)
    finally:
        steps_path.write_bytes(original_steps)


@pytest.mark.parametrize("removed", ["forward", "exact_values"])
def test_partial_flop_reuse_requires_error_for_each_unknown_section(removed: str) -> None:
    """Removing one component error must not leave an unexplained null section."""
    sections = {name: 0 for name in CANONICAL_SECTION_IDS}
    sections["forward"] = None
    sections["exact_values"] = None
    row = {
        "operation_flops": {}, "operation_sections": {}, "section_flops": sections,
        "step_flops": None, "model_training_flops": None, "optimizer_flops": 0,
        "cat_estimator_flops": 0, "physical_norm_flops": 0,
    }
    def component(name: str, section: str) -> dict[str, object]:
        return {
            "code": "missing_flop_component", "global_step": 0, "field": name,
            "expected": "complete FLOP component", "observed": None,
            "message": f"{section}: unavailable",
        }
    summary = {
        "flops": {"flops_applicable": True, "training_flops": None,
                  "model_training_flops": None, "optimizer_flops": 0,
                  "cat_estimator_flops": 0, "physical_norm_flops": 0},
        "checks": {"flops": {"state": "error", "errors": [
            component("unknown_forward", "forward"),
            component("unknown_backward", "exact_values"),
        ]}},
    }
    assert _ordinary_flop_evidence_errors(summary, [row], []) == []
    summary["checks"]["flops"]["errors"].append(component("other_backward", "exact_values"))
    assert _ordinary_flop_evidence_errors(summary, [row], []) == []
    summary["checks"]["flops"]["errors"] = [
        error for error in summary["checks"]["flops"]["errors"]
        if not error["message"].startswith(f"{removed}: ")
    ]
    assert _ordinary_flop_evidence_errors(summary, [row], [])


@pytest.mark.parametrize("section", ["forward", "exact_values"])
def test_partial_section_error_removal_at_public_boundaries(tmp_path: Path, section: str) -> None:
    """Real publication and reuse reject a section whose sole explanation was removed."""
    from experiments.config import load_and_validate_config
    from experiments.runner import _ordinary_required_artifacts_for_config
    from tests.experiments.test_outputs import (
        _finalized_recorder, _public_workload, _terminal_metadata, _write_ordinary_test_provenance,
    )

    config = load_and_validate_config(Path("configs/test-suite/linear_mnist/baseline_torch/experiment.toml"))
    root = tmp_path / "result"
    root.mkdir()
    workload = _public_workload(1)

    def provider(**kwargs: Any) -> Any:
        """Return two independently explained unknown sections."""
        return build_partial_step_flops(
            operation_flops={"known_loss": 1}, operation_sections={"known_loss": "loss"},
            complete_sections=tuple(name for name in CANONICAL_SECTION_IDS
                                    if name not in {"forward", "exact_values"}),
            missing_components=(("forward_one", "forward", "unavailable"),
                                ("backward_one", "exact_values", "unavailable")),
            physical_norm_flops=0,
        )

    workload.step_flops = provider
    _finalized_recorder(root, {"validation_accuracy": 0.5}, workload=workload,
                        record_flops=True, config=config, protocol_id="mnist_linear")
    assert outputs.load_ordinary_status(root).state == "completed"
    identity = {"python_sources_sha256": "a" * 64}
    _write_ordinary_test_provenance(root, identity=identity)
    digest = outputs.sha256_file(root / "resolved.toml")
    required = _ordinary_required_artifacts_for_config(config)
    kwargs = {"expected_digest": digest, "expected_execution_identity": identity,
              "required_artifacts": required}
    assert outputs.verify_ordinary_reusable_or_block(root, **kwargs) == root
    summary_path = root / "summary.json"
    original = summary_path.read_bytes()
    document = json.loads(original)
    document["checks"]["flops"]["errors"] = [
        error for error in document["checks"]["flops"]["errors"]
        if not error["message"].startswith(f"{section}: ")
    ]
    try:
        outputs.write_json_atomic(summary_path, document)
        with pytest.raises(outputs.ExistingResultError, match="FLOP"):
            outputs.verify_ordinary_reusable_or_block(root, **kwargs)
        completion_root = tmp_path / "completion"
        shutil.copytree(root, completion_root)
        status = outputs.finalize_ordinary_completed_result(
            completion_root, metadata=_terminal_metadata(digest),
            required_artifacts=required, completed_global_step=0,
        )
        assert status.state == "failed" and status.failure_stage == "output"
        assert "FLOP" in status.exception_message
    finally:
        summary_path.write_bytes(original)
