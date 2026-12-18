"""Host checks for MNIST digest publication and configured candidate budgets."""

import json
import shutil
import sys
import copy
import dataclasses
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cat.selectors.base import resolve_coordinate_budget
from experiments.config import load_and_validate_config, validate_resolved_config
from experiments.measurements import UnifiedMeasurements
import experiments.measurements as measurements
from experiments.metrics.timing import _DeviceStepActivity
from experiments.outputs import ExistingResultError, finalize_ordinary_completed_result, load_ordinary_status, ordinary_required_artifacts, sha256_file, verify_ordinary_reusable_or_block, write_atomic
from experiments.workloads import mnist
from tests.experiments.test_outputs import _finalized_recorder, _terminal_metadata, _write_ordinary_test_provenance


def _oversize_rows(root: Path) -> None:
    """Write consistent oversized candidate facts into emitted step rows."""
    path = root / "steps.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        row["realised_candidate_coordinate_count"] = sys.maxsize + 1
        row["realised_forced_coordinate_count"] = 0
        row["realised_active_coordinate_count"] = 1
        row["realised_dormant_coordinate_count"] = sys.maxsize
        row["realised_selected_candidate_coordinate_count"] = 1
    write_atomic(path, "".join(json.dumps(row) + "\n" for row in rows).encode())


def _oversize_result(root: Path) -> None:
    """Write a valid host result with CAT budget evidence."""
    model, geometry = _linear_geometry()
    activity = _host_activity(geometry, active=1)
    config = load_and_validate_config("configs/test-suite/linear_mnist/cat_ar0p1_lre_random_gradient_cpp/experiment.toml")
    _finalized_recorder(root, {"validation_accuracy": 0.5},
                        workload=SimpleNamespace(model=model, step_flops=lambda **kwargs: None),
                        protocol_id="mnist_linear", record_flops=True, config=config,
                        activity_rows=(activity,))


def test_oversize_candidate_fresh_publication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A fresh result rejects an oversized but consistent candidate domain."""
    original = measurements.finalize_ordinary_completed_result

    def corrupt_before_completion(result_dir: Path, **kwargs: Any) -> Any:
        _oversize_rows(result_dir)
        return original(result_dir, **kwargs)

    monkeypatch.setattr(measurements, "finalize_ordinary_completed_result", corrupt_before_completion)
    _oversize_result(tmp_path)
    status = load_ordinary_status(tmp_path)
    assert status.state == "failed"
    assert "MNIST candidate evidence is invalid" in status.exception_message


def test_oversize_candidate_reuse(tmp_path: Path) -> None:
    """Reuse rejects oversized evidence without changing result bytes."""
    _oversize_result(tmp_path)
    identity = {"test": "oversize"}
    _write_ordinary_test_provenance(tmp_path, identity=identity)
    _oversize_rows(tmp_path)
    before = {path.relative_to(tmp_path): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    with pytest.raises(ExistingResultError, match="MNIST candidate evidence is invalid"):
        verify_ordinary_reusable_or_block(tmp_path, expected_digest=sha256_file(tmp_path / "resolved.toml"),
                                         expected_execution_identity=identity,
                                         required_artifacts=ordinary_required_artifacts())
    assert before == {path.relative_to(tmp_path): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}


def _linear_geometry() -> tuple[Any, Any]:
    """Build the actual linear model and its CPU coordinate domain."""
    config = load_and_validate_config("configs/test-suite/linear_mnist/baseline_torch/experiment.toml")
    model = mnist.MNISTLinear()
    return model, mnist._build_linear_geometry(model, config)


@pytest.mark.parametrize("case", ["full_count", "full_ratio", "sparse_count", "linear_ratio", "linear_overshoot", "linear_warmup", "conv_forced"])
def test_real_recorder_captures_host_geometry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    """Capture and publish geometry-derived host selections through the real recorder."""
    from experiments.outputs import _state_digest

    path = ("configs/test-suite/mnist_convnet/conv_out_channel_reference_condition/experiment.toml"
            if case == "conv_forced" else
            "configs/test-suite/linear_mnist/cat_ar0p1_lre_random_gradient_cpp/experiment.toml")
    original = load_and_validate_config(path)
    raw = copy.deepcopy(original.raw)
    model = mnist.MNISTConvNet() if case == "conv_forced" else mnist.MNISTLinear()
    geometry = (mnist._build_vision_geometry(model, original) if case == "conv_forced"
                else mnist._build_linear_geometry(model, original))
    candidate = len(geometry.candidate_indices)
    if case != "conv_forced":
        assert candidate == 7850
    if case in {"full_count", "sparse_count", "linear_overshoot"}:
        raw["CAT"].pop("active_ratio")
        raw["CAT"]["active_count"] = {"full_count": candidate, "sparse_count": 785,
                                      "linear_overshoot": candidate - 1}[case]
    elif case == "full_ratio":
        raw["CAT"]["active_ratio"] = 0.9999
    config = validate_resolved_config(raw, source_config=path)
    budget = resolve_coordinate_budget(geometry, config.cat.active_ratio, config.cat.active_count)
    assert (budget == candidate) is (case in {"full_count", "full_ratio"})
    selected_units = []
    selected_candidates = []
    for unit in geometry.units:
        if len(selected_candidates) >= budget:
            break
        selected_units.append(unit)
        selected_candidates.extend(unit.flat_indices)
    forced = list(geometry.forced_indices)
    selected = sorted(set(forced + selected_candidates))
    if case == "linear_overshoot":
        assert budget < len(geometry.candidate_indices) == len(selected_candidates)
        assert len(selected_candidates) - budget == sum(unit.coordinate_cost for unit in selected_units) - budget
    if case == "conv_forced":
        assert forced and set(forced).issubset(selected)
    selector = SimpleNamespace(selection_is_full_active=lambda step: step < config.cat.warmup_steps or budget == candidate)
    runtime = SimpleNamespace(_geometry=geometry, options=config.cat, selector=selector)
    workload = SimpleNamespace(model=model, step_flops=lambda **kwargs: None)

    def setup(recorder: UnifiedMeasurements) -> None:
        report = recorder._runtime_selection_report(runtime)
        assert report["candidate_coordinate_count"] == candidate
        assert report["forced_active_coordinate_count"] == len(forced)
        capacity = recorder._selected_index_capacity(runtime)
        recorder._active_count_snapshots = torch.empty(recorder.event_capacity, dtype=torch.int64)
        recorder._dormant_count_snapshots = torch.empty(recorder.event_capacity, dtype=torch.int64)
        recorder._selected_index_snapshots = torch.empty((recorder.event_capacity, capacity), dtype=torch.int64)

        def unsupported(active: torch.Tensor, dormant: torch.Tensor) -> tuple[str, ...]:
            assert all(value.device.type == "cpu" and value.is_contiguous() and value.numel() == 1
                       for value in (active, dormant))
            return ()

        def count(*, step: int, value: torch.Tensor, name: str, buffer_name: str, **kwargs: Any) -> None:
            getattr(recorder, buffer_name)[recorder._slot_for_step(step)].copy_(value.reshape(()))

        def indices(*, step: int, value: torch.Tensor) -> int:
            assert value.device.type == "cpu" and value.dtype == torch.int64 and value.ndim == 1 and value.is_contiguous()
            slot = recorder._slot_for_step(step)
            assert value.numel() >= capacity
            recorder._selected_index_snapshots[slot].copy_(value[:capacity])
            return slot

        monkeypatch.setattr(recorder, "_unsupported_selector_count_names", unsupported)
        monkeypatch.setattr(recorder, "_snapshot_selector_count", count)
        monkeypatch.setattr(recorder, "_snapshot_selected_indices", indices)

    def capture(recorder: UnifiedMeasurements, step: int) -> None:
        capacity = recorder._selected_index_capacity(runtime)
        current = list(range(geometry.total_coordinates)) if step < config.cat.warmup_steps else selected
        selected_set = set(current)
        rest = [value for value in range(geometry.total_coordinates) if value not in selected_set]
        buffer = torch.tensor((current + rest)[:max(capacity, len(current))], dtype=torch.int64)
        ids = tuple(unit.unit_id for unit in (geometry.units if step < config.cat.warmup_steps else selected_units))
        diagnostics = SimpleNamespace(active_count_device=torch.tensor(len(current)),
                                      dormant_count_device=torch.tensor(geometry.total_coordinates - len(current)),
                                      forced_active_count=len(forced), unit_ids=tuple(unit.unit_id for unit in geometry.units) if ids else (),
                                      aggregate_ids_selected=ids, whole_unit_overshoot_count=max(0, len(selected_candidates) - budget),
                                      whole_unit_overshoot_reason="whole_final_unit")
        recorder.capture_cat_step(step=step, runtime=runtime,
                                  selection=SimpleNamespace(diagnostics=diagnostics, active_indices=buffer))

    _finalized_recorder(tmp_path, {"validation_accuracy": 0.5, "model_state_sha256": _state_digest(model.state_dict())},
                        workload=workload, config=config, protocol_id=config.use_case.protocol_id,
                        record_flops=True, recorder_setup=setup, capture_step=capture,
                        steps=config.cat.warmup_steps + 1)
    assert load_ordinary_status(tmp_path).state == "completed"
    rows = [json.loads(line) for line in (tmp_path / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(row["cat_warmup_step"] for row in rows[:-1])
    row = rows[-1]
    expected_indices = None if budget == candidate else selected
    assert row["flat_indices_selected"] == expected_indices
    assert row["realised_candidate_coordinate_count"] == len(geometry.candidate_indices)
    assert row["realised_forced_coordinate_count"] == len(forced)
    assert row["cat_warmup_step"] is False


def _host_activity(geometry: Any, *, active: int, warmup: bool = False, overshoot: bool = False) -> dict[str, Any]:
    """Use the recorder's activity conversion with setup geometry facts."""
    recorder = object.__new__(UnifiedMeasurements)
    runtime = SimpleNamespace(_geometry=geometry)
    report = recorder._runtime_selection_report(runtime)
    candidate = report["candidate_coordinate_count"]
    forced = report["forced_active_coordinate_count"]
    total = report["total_coordinate_count"]
    ids = tuple(unit.unit_id for unit in geometry.units) if overshoot else ()
    activity = _DeviceStepActivity(None, None, None, None, None, (), (), "linear_row" if overshoot else None,
                                   ids, ids, "whole_final_unit" if overshoot else None, False,
                                   forced, total, candidate, None, candidate - 1 if overshoot else None,
                                   None, len(ids), len(ids) if overshoot else None, 1 if overshoot else None,
                                   warmup, False)
    return recorder._activity_row_from_counts(active=active, dormant=total-active, activity=activity)


@pytest.mark.parametrize("surface", ["linear", "mlp", "conv_natural", "conv_channel"])
def test_setup_candidate_geometry_and_recorder(surface: str) -> None:
    """The recorded denominator follows the model's CPU setup geometry."""
    if surface == "linear":
        model, geometry = _linear_geometry()
    else:
        name = "mnist_mlp" if surface == "mlp" else "mnist_convnet"
        config = load_and_validate_config(f"configs/test-suite/{name}/baseline_torch/experiment.toml")
        model = mnist.MNISTMLP() if surface == "mlp" else mnist.MNISTConvNet()
        if surface == "conv_channel":
            config = SimpleNamespace(use_case=config.use_case, data=config.data, model=config.model,
                                     training=config.training, optimizer=config.optimizer,
                                     cat=SimpleNamespace(selector={"unit": "conv_out_channel"}))
        geometry = mnist._build_vision_geometry(model, config)
    candidate = len(geometry.candidate_indices)
    forced = len(geometry.forced_indices)
    row = _host_activity(geometry, active=geometry.total_coordinates)
    assert candidate > 0 and row["realised_candidate_coordinate_count"] == candidate
    assert row["realised_forced_coordinate_count"] == forced
    assert candidate + forced == geometry.total_coordinates == sum(p.numel() for p in model.parameters())
    assert resolve_coordinate_budget(geometry, None, candidate) == candidate
    assert resolve_coordinate_budget(geometry, 1 - 0.5 / candidate, None) == candidate
    if surface == "conv_channel":
        assert forced > 0


@pytest.mark.parametrize("boundary", ["fresh", "reuse"])
@pytest.mark.parametrize("route", ["full_count", "full_ratio", "sparse_count", "sparse_ratio", "overshoot", "warmup", "dense", "disabled", "other", "unrelated"])
@pytest.mark.parametrize("damage", ["valid", "missing", "null", "type", "length", "upper", "nonhex", "candidate_missing", "candidate_inconsistent", "invalid_count", "invalid_ratio", "contradictory"])
def test_digest_completion_and_reuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str, route: str, damage: str) -> None:
    """Validate fresh publication and separate byte-preserving reuse for each route."""
    from experiments.outputs import _state_digest

    model, geometry = _linear_geometry()
    candidate = len(geometry.candidate_indices)
    full = route in {"full_count", "full_ratio", "dense", "disabled", "other"}
    enabled = route in {"full_count", "full_ratio", "sparse_count", "sparse_ratio", "overshoot", "warmup"}
    path = ("configs/test-suite/linear_mnist/cat_ar0p1_lre_random_gradient_cpp/experiment.toml" if enabled else
            "configs/test-suite/fashion_linear/baseline_torch/experiment.toml" if route == "other" else
            "configs/test-suite/synthetic_gradient/reference_condition/experiment.toml" if route == "unrelated" else
            "configs/test-suite/linear_mnist/baseline_torch/experiment.toml")
    base = load_and_validate_config(path)
    raw = copy.deepcopy(base.raw)
    if route in {"full_count", "sparse_count", "overshoot", "warmup"}:
        raw["CAT"].pop("active_ratio")
        raw["CAT"]["active_count"] = candidate if route == "full_count" else candidate - 1
    elif route == "full_ratio":
        raw["CAT"]["active_ratio"] = 0.9999
    if route == "disabled":
        raw["CAT"] = {"enabled": False}
    config = validate_resolved_config(raw, source_config=path)
    if enabled:
        assert (resolve_coordinate_budget(geometry, config.cat.active_ratio, config.cat.active_count) == candidate) is full
    active = candidate if route in {"full_count", "full_ratio", "overshoot", "warmup", "dense", "disabled", "other"} else candidate // 2
    activity = _host_activity(geometry, active=active, warmup=route == "warmup", overshoot=route == "overshoot")
    invalid_route = damage in {"candidate_missing", "candidate_inconsistent", "invalid_count", "invalid_ratio", "contradictory"}
    if invalid_route and not enabled:
        return
    error = ("MNIST candidate evidence is invalid" if damage == "candidate_missing" else
             "MNIST candidate evidence is inconsistent" if damage == "candidate_inconsistent" else
             "MNIST candidate budget is invalid" if damage in {"invalid_count", "invalid_ratio"} else
             "MNIST route identity is invalid" if damage == "contradictory" else
             "vision final model digest is missing or invalid" if route == "other" else
             "MNIST final model digest is missing or invalid")
    must_reject = damage != "valid" and (invalid_route or full)
    identity = {"test": "mnist_digest"}

    def corrupt(root: Path) -> str:
        """Mutate emitted evidence while maintaining its config digest references."""
        if damage == "valid":
            return sha256_file(root / "resolved.toml")
        if not invalid_route:
            target = root / "summary.json"
            summary = json.loads(target.read_text(encoding="utf-8"))
            terminal = summary["final_quality"]
            if damage == "missing":
                terminal.pop("model_state_sha256", None)
            else:
                terminal["model_state_sha256"] = {"null": None, "type": 5, "length": "a", "upper": "A" * 64, "nonhex": "g" * 64}[damage]
            write_atomic(target, json.dumps(summary).encode())
        elif damage in {"candidate_missing", "candidate_inconsistent"}:
            target = root / "steps.jsonl"
            rows = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines()]
            if damage == "candidate_missing":
                rows[0].pop("realised_candidate_coordinate_count")
            else:
                rows[-1]["realised_candidate_coordinate_count"] -= 1
            write_atomic(target, "".join(json.dumps(row) + "\n" for row in rows).encode())
        else:
            target = root / "resolved.toml"
            text = target.read_text(encoding="utf-8")
            if damage in {"invalid_count", "invalid_ratio"}:
                replacement = f"active_count = {candidate + 1}" if damage == "invalid_count" else "active_ratio = 2.0"
                text, replacements = re.subn(r"(?m)^active_(?:ratio|count)\s*=.*$", replacement, text)
                assert replacements == 1
            else:
                text += '\n[control]\nkind = "baseline_torch"\n'
            write_atomic(target, text.encode())
            digest = sha256_file(target)
            metrics = root / "metrics.jsonl"
            rows = [json.loads(line) for line in metrics.read_text(encoding="utf-8").splitlines()]
            for row in rows:
                row["resolved_toml_sha256"] = digest
            write_atomic(metrics, "".join(json.dumps(row) + "\n" for row in rows).encode())
        return sha256_file(root / "resolved.toml")

    root = tmp_path / "result"
    root.mkdir()
    original = measurements.finalize_ordinary_completed_result
    if boundary == "fresh":
        def before_completion(result_dir: Path, **kwargs: Any) -> Any:
            """Corrupt first publication after the writer emits its evidence."""
            assert not (result_dir / "status.json").exists() or load_ordinary_status(result_dir).state == "running"
            digest = corrupt(result_dir)
            metadata = kwargs["metadata"]
            kwargs["metadata"] = dataclasses.replace(metadata, provenance={**metadata.provenance, "resolved_toml_sha256": digest})
            return original(result_dir, **kwargs)
        monkeypatch.setattr(measurements, "finalize_ordinary_completed_result", before_completion)
    _finalized_recorder(root, {"validation_accuracy": 0.5, "model_state_sha256": _state_digest(model.state_dict())},
                        workload=SimpleNamespace(model=model, step_flops=lambda **kwargs: None), config=config,
                        protocol_id=config.use_case.protocol_id, record_flops=True,
                        activity_rows=(activity, activity), steps=2)
    if boundary == "fresh":
        status = load_ordinary_status(root)
        assert status.state == ("failed" if must_reject else "completed")
        if must_reject:
            assert status.failure_stage == "output" and error in status.exception_message
        return
    assert load_ordinary_status(root).state == "completed"
    if route == "overshoot":
        saved = json.loads((root / "steps.jsonl").read_text(encoding="utf-8").splitlines()[0])
        assert saved["aggregate_whole_unit_overshoot_count"] == 1
    _write_ordinary_test_provenance(root, identity=identity)
    kwargs = {"expected_digest": sha256_file(root / "resolved.toml"), "expected_execution_identity": identity,
              "required_artifacts": ordinary_required_artifacts()}
    before = {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    assert verify_ordinary_reusable_or_block(root, **kwargs) == root
    assert before == {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    staged = tmp_path / "damaged"
    shutil.copytree(root, staged)
    digest = corrupt(staged)
    _write_ordinary_test_provenance(staged, identity=identity)
    kwargs["expected_digest"] = digest
    before = {path.relative_to(staged): path.read_bytes() for path in staged.rglob("*") if path.is_file()}
    if must_reject:
        with pytest.raises(ExistingResultError, match=error):
            verify_ordinary_reusable_or_block(staged, **kwargs)
    else:
        assert verify_ordinary_reusable_or_block(staged, **kwargs) == staged
    assert before == {path.relative_to(staged): path.read_bytes() for path in staged.rglob("*") if path.is_file()}
