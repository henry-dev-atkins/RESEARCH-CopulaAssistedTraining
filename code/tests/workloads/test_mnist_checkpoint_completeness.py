"""MNIST checkpoint evaluation requires the confirmed snapshot prefix."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from experiments.workloads import mnist


SCHEDULE = {2: "epoch_1", 4: "epoch_2", 5: "epoch_3"}
SOURCE = Path("configs/test-suite/linear_mnist/reference_condition/experiment.toml")
METADATA = SimpleNamespace(provenance={"resolved_toml_sha256": "a" * 64})


def _evidence(root: Path) -> list[dict]:
    """Write three independently identifiable snapshot records."""
    directory = root / "snapshots"
    directory.mkdir()
    rows = []
    for step, label in SCHEDULE.items():
        path = directory / f"{label}.pt"
        name, role = f"model_{label}", f"quality_{label}"
        torch.save({"format_version": "cat_scientific_snapshot_v1", "name": name,
                    "step": step, "evaluation_role": role,
                    "model_state": {"weight": torch.tensor([[float(step)]])}}, path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        relative = path.relative_to(root).as_posix()
        rows.append({"name": name, "step": step, "epoch": int(label[-1]),
                     "producer_result": root.as_posix(), "producer_config": SOURCE.as_posix(),
                     "producer_resolved_toml_sha256": "a" * 64,
                     "model_state_sha256": "b" * 64,
                     "estimator_state_sha256": None,
                     "evaluation_role": role, "path": relative, "byte_length": path.stat().st_size,
                     "sha256": digest, "checkpoint_id": label, "completed_global_step": step,
                     "completed_optimizer_steps": step, "snapshot_epoch": int(label[-1]),
                     "path": relative, "sha256": digest,
                     "cumulative_training_wall_time_seconds_at_checkpoint": float(step)})
    _index(root, rows)
    return rows


def _index(root: Path, rows: list) -> None:
    """Write the snapshot index."""
    (root / "snapshots" / "index.json").write_text(
        json.dumps({"format": "cat_snapshot_index", "snapshots": rows}), encoding="utf-8")


def _evaluate(root: Path, model: torch.nn.Module, completed: int = 5) -> dict:
    """Evaluate the confirmed prefix using a small in-process model."""
    config = SimpleNamespace(source_config=SOURCE, training=SimpleNamespace(validation_max_batches=1))
    workload = SimpleNamespace(model=model, evaluation_loader=None)
    evaluator = mnist._mnist_checkpoint_evaluator(config=config, workload=workload, schedule=SCHEDULE)
    return evaluator(result_dir=root, terminal_metadata=METADATA, completed_steps=completed)


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> torch.nn.Module:
    """Return a model with deterministic in-process quality metrics."""
    monkeypatch.setattr(mnist, "_evaluate", lambda model, loader, limit: {
        "validation_cross_entropy": float(model.weight.detach().item()), "validation_accuracy": 0.5})
    return torch.nn.Linear(1, 1, bias=False)


@pytest.mark.parametrize("damage", ["missing", "malformed", "duplicate", "step", "epoch",
                                    "identity", "path", "size", "digest", "order", "missing_id",
                                    "missing_file", "escape", "snapshot_epoch", "global_step"])
def test_rejects_invalid_evidence(tmp_path: Path, model: torch.nn.Module, damage: str) -> None:
    """Incomplete or contradictory checkpoint records cannot produce quality rows."""
    rows = _evidence(tmp_path)
    if damage == "missing":
        rows.pop(1)
    elif damage == "malformed":
        rows[1] = None
    elif damage == "duplicate":
        rows.append(rows[1].copy())
    elif damage == "step":
            rows[1]["step"] = 3
    elif damage == "epoch":
            rows[1]["epoch"] = 9
    elif damage == "identity":
        rows[1]["name"] = "different"
    elif damage == "path":
        rows[1]["path"] = rows[1]["path"] = rows[0]["path"]
    elif damage == "size":
        rows[1]["byte_length"] += 1
    elif damage == "digest":
        rows[1]["sha256"] = rows[1]["sha256"] = "0" * 64
    elif damage == "order":
        rows.reverse()
    elif damage == "missing_id":
        del rows[1]["checkpoint_id"]
    elif damage == "missing_file":
        rows[1]["path"] = rows[1]["path"] = "snapshots/missing.pt"
    elif damage == "escape":
        rows[1]["path"] = rows[1]["path"] = "../outside.pt"
    elif damage == "snapshot_epoch":
            rows[1]["epoch"] = 3
    elif damage == "global_step":
        rows[1]["completed_global_step"] = 3
    _index(tmp_path, rows)
    with pytest.raises((ValueError, OSError)):
        _evaluate(tmp_path, model)


def test_missing_index_and_empty_prefix(tmp_path: Path, model: torch.nn.Module) -> None:
    """Only prefixes containing a checkpoint require an index."""
    assert _evaluate(tmp_path, model, 1) == {}
    with pytest.raises((ValueError, OSError)):
        _evaluate(tmp_path, model, 2)


def test_prefix_order_and_restoration(tmp_path: Path, model: torch.nn.Module) -> None:
    """Evaluate each confirmed snapshot once and restore the original model."""
    rows = _evidence(tmp_path)
    _index(tmp_path, rows[:2])
    original = model.weight.detach().clone()
    model.train()
    rows = _evaluate(tmp_path, model, 4)["_checkpoint_metric_rows"]
    assert [(row["checkpoint_id"], row["checkpoint_validation_cross_entropy"]) for row in rows] == [
        ("epoch_1", 2.0), ("epoch_2", 4.0)]
    assert model.training and torch.equal(model.weight, original)


@pytest.mark.parametrize("field", ["name", "path", "path"])
@pytest.mark.parametrize("checkpoint_id", [None, "different"])
def test_extra_record_cannot_claim_scheduled_identity(
    tmp_path: Path, model: torch.nn.Module, field: str, checkpoint_id: str | None
) -> None:
    """An extra row cannot reuse a scheduled name or path with a different ID."""
    rows = _evidence(tmp_path)
    extra = rows[1].copy()
    extra.update({"step": 2, "name": "other", "path": "snapshots/other.pt"})
    extra[field] = rows[1][field]
    if checkpoint_id is not None:
        extra["checkpoint_id"] = checkpoint_id
    rows.append(extra)
    _index(tmp_path, rows)
    message = "duplicate scheduled identities|duplicate paths|duplicate name"
    with pytest.raises(ValueError, match=message):
        _evaluate(tmp_path, model)


@pytest.mark.parametrize("field", ["checkpoint_id", "name", "path", "path"])
@pytest.mark.parametrize("completed", [4, 5])
def test_duplicate_scheduled_claim_after_confirmed_prefix(
    tmp_path: Path, model: torch.nn.Module, field: str, completed: int
) -> None:
    """Reject duplicate scheduled claims within the confirmed prefix."""
    rows = _evidence(tmp_path)
    rows = [row for row in rows if row["step"] <= completed]
    extra = rows[-1].copy()
    extra.update({"step": 2, "checkpoint_id": "other", "name": "other", "path": "snapshots/other.pt"})
    extra[field] = rows[-1][field]
    rows.append(extra)
    _index(tmp_path, rows)
    message = {"checkpoint_id": "duplicate scheduled identities", "name": "duplicate name",
               "path": "duplicate path", "path": "duplicate path"}[field]
    with pytest.raises(ValueError, match=message):
        _evaluate(tmp_path, model, completed=completed)


@pytest.mark.parametrize("field", ["path", "path"])
@pytest.mark.parametrize("alias", ["snapshots/./epoch_2.pt", "snapshots/../snapshots/epoch_2.pt"])
def test_unconfirmed_checkpoint_rejects_equivalent_path_claim(
    tmp_path: Path, model: torch.nn.Module, field: str, alias: str
) -> None:
    """A differently written path cannot claim a confirmed checkpoint file."""
    rows = _evidence(tmp_path)
    rows = rows[:2]
    extra = rows[1].copy()
    extra.update({"step": 2, "name": "other", "path": "snapshots/other.pt"})
    extra[field] = alias
    rows.append(extra)
    _index(tmp_path, rows)
    with pytest.raises(ValueError, match="duplicate scheduled identities|duplicate path|escapes snapshots"):
        _evaluate(tmp_path, model, completed=4)


@pytest.mark.parametrize("value", [None, 42, "", "../outside.pt"])
def test_unrelated_invalid_path_is_rejected(
    tmp_path: Path, model: torch.nn.Module, value: object
) -> None:
    """Every present indexed path must be a confined nonempty string."""
    rows = _evidence(tmp_path)
    extra = rows[1].copy()
    extra.update({"step": 2, "name": "other", "path": value})
    rows.append(extra)
    _index(tmp_path, rows)
    with pytest.raises(ValueError, match="invalid path|path is invalid|escapes snapshots"):
        _evaluate(tmp_path, model, completed=5)


def test_unconfirmed_snapshot_is_rejected(tmp_path: Path, model: torch.nn.Module) -> None:
    """Later indexed snapshots are rejected before their files are accessed."""
    rows = _evidence(tmp_path)
    rows[2]["path"] = rows[2]["path"] = "snapshots/later.pt"
    _index(tmp_path, rows)
    with pytest.raises(ValueError, match="prefix"):
        _evaluate(tmp_path, model, completed=2)


def test_unconfirmed_checkpoint_rejects_unequal_same_file_paths(
    tmp_path: Path, model: torch.nn.Module
) -> None:
    """A later completion must retain identical indexed path strings."""
    rows = _evidence(tmp_path)
    rows[2]["path"] = "snapshots/./epoch_3.pt"
    _index(tmp_path, rows)
    with pytest.raises(ValueError, match="inconsistent paths|invalid|duplicate"):
        _evaluate(tmp_path, model, completed=5)


@pytest.mark.parametrize("field", ["name", "evaluation_role"])
@pytest.mark.parametrize("value", [None, "", 42])
def test_invalid_matching_index_and_payload_identity_fails(
    tmp_path: Path, model: torch.nn.Module, field: str, value: object
) -> None:
    """Matching absent or invalid identity values do not identify a snapshot."""
    rows = _evidence(tmp_path)
    path = tmp_path / rows[0]["path"]
    payload = torch.load(path, map_location="cpu", weights_only=False)
    rows[0][field] = payload[field] = value
    torch.save(payload, path)
    rows[0]["byte_length"] = path.stat().st_size
    rows[0]["sha256"] = rows[0]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    _index(tmp_path, rows)
    with pytest.raises(ValueError):
        _evaluate(tmp_path, model)


def test_unrelated_snapshot_at_same_step_is_ignored(tmp_path: Path, model: torch.nn.Module) -> None:
    """A distinct snapshot may share the scheduled step and epoch."""
    rows = _evidence(tmp_path)
    path = tmp_path / "snapshots" / "other.pt"
    torch.save({"format_version": "cat_scientific_snapshot_v1", "name": "other_model",
                "step": 2, "evaluation_role": "other_quality",
                "model_state": {"weight": torch.tensor([[99.0]])}}, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    unrelated = dict(rows[0], name="other_model", evaluation_role="other_quality",
                     path="snapshots/other.pt",
                     byte_length=path.stat().st_size, sha256=digest,
                     checkpoint_id="other")
    rows.insert(1, unrelated)
    _index(tmp_path, rows)
    result = _evaluate(tmp_path, model)["_checkpoint_metric_rows"]
    assert [row["checkpoint_id"] for row in result] == list(SCHEDULE.values())
    assert [row["checkpoint_validation_cross_entropy"] for row in result] == [2.0, 4.0, 5.0]


def test_model_restored_when_evaluation_fails(
    tmp_path: Path, model: torch.nn.Module, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Restore model parameters and mode after evaluation raises."""
    _evidence(tmp_path)
    original = model.weight.detach().clone()
    model.train()
    def fail(*args: object) -> None:
        """Change mode and raise during evaluation."""
        model.eval()
        raise ValueError("quality failed")
    monkeypatch.setattr(mnist, "_evaluate", fail)
    with pytest.raises(ValueError, match="quality failed"):
        _evaluate(tmp_path, model)
    assert model.training and torch.equal(model.weight, original)


@pytest.mark.parametrize("field", ["name", "step", "evaluation_role"])
def test_changed_payload_identity_fails_and_restores_model(
    tmp_path: Path, model: torch.nn.Module, field: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A changed later payload cannot leave an earlier checkpoint loaded."""
    rows = _evidence(tmp_path)
    path = tmp_path / rows[1]["path"]
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload[field] = 5 if field == "step" else "changed"
    torch.save(payload, path)
    rows[1]["byte_length"] = path.stat().st_size
    rows[1]["sha256"] = rows[1]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    _index(tmp_path, rows)
    original = model.weight.detach().clone()
    model.train()
    def evaluate_and_change_mode(*args: object) -> dict[str, float]:
        """Change mode after the first snapshot has been loaded."""
        model.eval()
        return {"validation_cross_entropy": 0.5, "validation_accuracy": 0.5}
    monkeypatch.setattr(mnist, "_evaluate", evaluate_and_change_mode)
    with pytest.raises(ValueError, match="payload identity"):
        _evaluate(tmp_path, model)
    assert model.training and torch.equal(model.weight, original)


def test_bounded_terminal_checkpoint_schedule(tmp_path: Path, model: torch.nn.Module) -> None:
    """A bounded final partial epoch has no completed checkpoint."""
    config = SimpleNamespace(training=SimpleNamespace(epochs=4, max_steps=5))
    assert mnist._mnist_checkpoint_schedule_for_steps(config, 2) == {2: "epoch_1", 4: "epoch_2"}
    _evidence(tmp_path)
    rows = _evaluate(tmp_path, model)["_checkpoint_metric_rows"]
    assert [row["checkpoint_id"] for row in rows] == list(SCHEDULE.values())


@pytest.mark.parametrize("prefix", ["round", "completed_step"])
def test_non_epoch_checkpoint_labels(tmp_path: Path, model: torch.nn.Module, prefix: str) -> None:
    """Non-epoch labels use the completed step as the writer's epoch value."""
    rows = _evidence(tmp_path)
    schedule = {}
    for row in rows:
        step = row["step"]
        label = f"{prefix}_{step}"
        schedule[step] = label
        row["checkpoint_id"] = label
        row["epoch"] = row["snapshot_epoch"] = step
    _index(tmp_path, rows)
    config = SimpleNamespace(source_config=SOURCE, training=SimpleNamespace(validation_max_batches=1))
    workload = SimpleNamespace(model=model, evaluation_loader=None)
    evaluator = mnist._mnist_checkpoint_evaluator(config=config, workload=workload, schedule=schedule)
    result = evaluator(result_dir=tmp_path, terminal_metadata=METADATA, completed_steps=5)
    assert [row["checkpoint_id"] for row in result["_checkpoint_metric_rows"]] == list(schedule.values())


def test_checkpoint_failure_propagates_to_failed_status(
    tmp_path: Path, model: torch.nn.Module, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The in-process worker boundary records checkpoint evaluation failures."""
    from experiments import runner, training
    from experiments.outputs import initial_ordinary_status, load_ordinary_status
    from experiments.workloads import _reference
    from experiments.config import DataSubsetConfig
    from dataclasses import replace
    from tests.experiments.test_vision_loaded_data_identity import _config, _prepared

    rows = _evidence(tmp_path)
    status = initial_ordinary_status()
    data_root = tmp_path / "prepared"
    data_root.mkdir()
    identity = _prepared(data_root, "MNIST")
    data_config = _config(data_root, "MNIST")
    data_config.data = replace(data_config.data, batch_size=1,
                               subset=DataSubsetConfig(1, 1, "first_after_seeded_shuffle"))
    train_loader, _ = mnist.build_linear_image_data(data_config, dataset_name="MNIST")
    config = SimpleNamespace(source_config=SOURCE, training=SimpleNamespace(validation_max_batches=1),
                             use_case=SimpleNamespace(protocol_id="mnist_linear"),
                             data=data_config.data)
    workload = SimpleNamespace(model=model, evaluation_loader=None, train_loader=train_loader,
                               metadata={"vision_raw_data_identity": train_loader.vision_raw_data_identity},
                               cat_step=SimpleNamespace(recorder=SimpleNamespace()),
                               _model_provenance={"class": type(model).__qualname__,
                                                  "parameters": ["weight"], "groups": ["model"]})
    schedule = {2: "epoch_1", 4: "epoch_2"}
    workload.evaluate_after_training_range = mnist._mnist_checkpoint_evaluator(
        config=config, workload=workload, schedule=schedule)
    valid = workload.evaluate_after_training_range(
        result_dir=tmp_path, terminal_metadata=METADATA, completed_steps=5)
    assert [row["checkpoint_id"] for row in valid["_checkpoint_metric_rows"]] == list(schedule.values())
    rows.append({"step": 2, "name": rows[0]["name"], "path": "snapshots/extra.pt"})
    _index(tmp_path, rows)
    metadata = SimpleNamespace(status=status, seed=0, device="cuda",
                               provenance={"resolved_toml_sha256": "a" * 64,
                                           "execution_identity": {"prepared_data_manifest_sha256": identity["manifest_sha256"]}})
    monkeypatch.setattr(runner, "_verify_worker_resolved_input", lambda *args: status)
    monkeypatch.setattr(runner, "load_toml", lambda *args: {})
    monkeypatch.setattr(runner, "validate_resolved_config", lambda *args, **kwargs: config)
    monkeypatch.setattr(runner, "_is_heldout_gradient", lambda *args: False)
    monkeypatch.setattr(runner, "_load_bindings", lambda *args: {})
    monkeypatch.setattr(runner, "_ordinary_terminal_metadata", lambda *args: metadata)
    monkeypatch.setattr(_reference, "seed_process", lambda *args: None)
    monkeypatch.setattr(runner, "_preflight_lowrank_memory_fit", lambda *args: None)
    monkeypatch.setattr(runner, "_preflight_native_cuda_runtime", lambda *args: None)
    monkeypatch.setattr(runner, "_ordinary_recorder_factory", lambda *args: None)
    monkeypatch.setattr(runner, "_build_workload", lambda *args, **kwargs: workload)
    monkeypatch.setattr(runner, "_ordinary_rng_record", lambda *args: {})
    monkeypatch.setattr(runner, "_ordinary_protocol_byte_requirements", lambda *args: {})
    monkeypatch.setattr(runner, "_training_batches", lambda *args: ())
    monkeypatch.setattr(runner, "_close_workload_data_loaders", lambda *args: None)
    monkeypatch.setattr(training, "_planned_optimizer_steps", lambda *args: 5)
    entered = []
    def evaluate(**kwargs: object) -> None:
        """Enter the real checkpoint evaluator from the in-process training boundary."""
        entered.append(True)
        workload.evaluate_after_training_range(result_dir=tmp_path, terminal_metadata=kwargs["terminal_metadata"], completed_steps=5)
    monkeypatch.setattr(training, "run_training", evaluate)
    with pytest.raises(ValueError, match="MNIST checkpoint has a duplicate name|invalid schema"):
        runner.run_worker(resolved_toml=tmp_path / "resolved.toml", result_dir=tmp_path,
                          evidence_mode="canonical")
    persisted = load_ordinary_status(tmp_path)
    assert entered == [True]
    assert persisted.state == "failed"
    assert persisted.exception_type == "ValueError"
