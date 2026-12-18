"""Fashion-MNIST models, units, evaluation, and exact-acquisition bodies."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import stat
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from cat.common import CATConfigurationError
from experiments.outputs import ExistingResultError, os_path, path_is_file, read_snapshot_index

from . import (
    Workload,
    checkpoint_metric_rows_from_snapshot_evidence,
    epoch_checkpoint_schedule,
    vision_planned_steps,
    lowrank_memory_metadata_record,
    nn,
    scientific_snapshot_writer,
    torch,
)
from .mnist import (
    LINEAR_MNIST_COORDINATES,
    MNISTConvNet,
    MNISTLinear,
    MNISTMLP,
    build_linear_image_data,
    build_linear_image_workload,
    _build_linear_geometry,
    build_vision_image_workload,
    _build_vision_geometry,
    _evaluate,
    _require_vision_image_data_config,
)


def lowrank_memory_metadata(config: Any) -> Any:
    """Return the lowrank memory metadata result for the supplied inputs."""
    protocol_id = config.use_case.protocol_id
    if protocol_id == "fashion_linear":
        count = LINEAR_MNIST_COORDINATES
    elif protocol_id == "fashion_mlp":
        count = (784 * 128 + 128) + (128 * 64 + 64) + (64 * 10 + 10)
    elif protocol_id == "fashion_convnet":
        count = (16 * 1 * 3 * 3 + 16) + (32 * 16 * 3 * 3 + 32) + (1568 * 64 + 64) + (64 * 10 + 10)
    else:
        raise CATConfigurationError("LowRank memory preflight requires workload memory metadata")
    return lowrank_memory_metadata_record(
        config,
        parameter_count=count,
        metadata_source="experiments.workloads.fashion_mnist.lowrank_memory_metadata",
    )


class FashionMNISTLinear(MNISTLinear):
    """Fashion-MNIST instance of the fixed linear graph."""


class FashionMNISTMLP(MNISTMLP):
    """Fashion-MNIST instance of the fixed MLP graph."""


class FashionMNISTConvNet(MNISTConvNet):
    """Fashion-MNIST instance of the fixed convolutional graph."""


def build_fashion_mnist_data(config: Any) -> tuple[Any, Any]:
    """Build complete canonical Fashion-MNIST train and test loaders."""

    _require_vision_image_data_config(
        config,
        allowed_use_cases={"fashion_linear", "fashion_mlp", "fashion_convnet"},
    )
    return build_linear_image_data(config, dataset_name="FashionMNIST")


def _build_fashion_geometry(model: nn.Module, config: Any) -> Any:
    """Emit the requested disjoint Fashion-MNIST natural units."""

    if isinstance(model, (FashionMNISTMLP, FashionMNISTConvNet)):
        return _build_vision_geometry(model, config)
    if isinstance(model, FashionMNISTLinear):
        return _build_linear_geometry(model, config)
    raise CATConfigurationError(
        f"Fashion-MNIST geometry has no implementation for model type {type(model).__name__}."
    )


def build_fashion_mnist_workload(
    config: Any,
    *,
    recorder_factory: Any | None = None,
) -> Workload:
    """Build one validated Fashion-MNIST protocol workload."""

    if config.use_case.name == "fashion_mlp":
        workload = build_vision_image_workload(
            config,
            dataset_name="FashionMNIST",
            model_factory=FashionMNISTMLP,
            data_builder=build_fashion_mnist_data,
            allowed_use_cases={"fashion_mlp"},
            recorder_factory=recorder_factory,
        )
        return _with_fashion_mnist_checkpoints(config, workload, name_prefix="fashion_mlp")
    if config.use_case.name == "fashion_convnet":
        workload = build_vision_image_workload(
            config,
            dataset_name="FashionMNIST",
            model_factory=FashionMNISTConvNet,
            data_builder=build_fashion_mnist_data,
            allowed_use_cases={"fashion_convnet"},
            recorder_factory=recorder_factory,
        )
        return _with_fashion_mnist_checkpoints(config, workload, name_prefix="fashion_convnet")
    if config.use_case.name != "fashion_linear":
        raise CATConfigurationError(
            "Fashion-MNIST workload has no implementation for use_case.name="
            f"{config.use_case.name!r}."
        )
    workload = build_linear_image_workload(
        config,
        dataset_name="FashionMNIST",
        model_factory=FashionMNISTLinear,
        data_builder=build_fashion_mnist_data,
        allowed_use_cases={"fashion_linear"},
        recorder_factory=recorder_factory,
    )
    return _with_fashion_mnist_checkpoints(config, workload, name_prefix="fashion_linear")


def _with_fashion_mnist_checkpoints(
    config: Any,
    workload: Workload,
    *,
    name_prefix: str,
) -> Workload:
    """Attach Fashion-MNIST checkpoint evidence to a built workload."""

    evaluator = workload.evaluator
    if evaluator is not None:
        def evaluate_with_model_digest() -> dict[str, Any]:
            """Attach the current model state to the terminal quality result."""
            from experiments.outputs import state_digest

            metrics = dict(evaluator())
            metrics["model_state_sha256"] = state_digest(workload.model.state_dict())
            return metrics

        workload.evaluator = evaluate_with_model_digest

    schedule = _fashion_mnist_checkpoint_schedule(config, workload)
    workload.snapshot_after_steps = schedule
    workload.snapshot_writer = scientific_snapshot_writer(
        config=config,
        model=workload.model,
        runtime_getter=lambda: workload.metadata.get("cat_runtime"),
        planned_optimizer_steps=vision_planned_steps(config, len(workload.train_loader)),
        name_prefix=name_prefix,
        evaluation_role_prefix=f"{name_prefix}_checkpoint",
    )
    workload.evaluate_after_training_range = _fashion_mnist_checkpoint_evaluator(
        config=config,
        workload=workload,
        schedule=schedule,
    )
    return workload


def _fashion_mnist_checkpoint_schedule(config: Any, workload: Workload) -> dict[int, str]:
    """Return stable completed-step epoch checkpoints for Fashion-MNIST."""

    steps_per_epoch = len(workload.train_loader)
    full_schedule = epoch_checkpoint_schedule(
        steps_per_epoch=steps_per_epoch,
        epochs=int(config.training.epochs),
    )
    max_steps = int(config.training.max_steps)
    if max_steps <= 0:
        return full_schedule
    schedule = {
        step: checkpoint_id
        for step, checkpoint_id in full_schedule.items()
        if step <= max_steps
    }
    return dict(sorted(schedule.items()))


def _fashion_mnist_checkpoint_evaluator(
    *,
    config: Any,
    workload: Workload,
    schedule: Mapping[int, str],
) -> Any:
    """Return a post-range evaluator that loads saved Fashion-MNIST snapshots."""

    def _evaluate_checkpoints(
        *,
        result_dir: Path,
        terminal_metadata: Any,
        completed_steps: int,
    ) -> Mapping[str, Any]:
        """Implement the evaluate checkpoints operation for the supplied inputs."""
        if type(completed_steps) is not int or completed_steps < 0:
            raise ValueError("Fashion-MNIST completed step count must be a nonnegative integer")
        expected = [(step, checkpoint_id) for step, checkpoint_id in schedule.items()
                    if step <= completed_steps]
        root = Path(result_dir).resolve()
        snapshot_entry = os.path.join(os_path(root), "snapshots")
        index_entry = os.path.join(snapshot_entry, "index.json")
        try:
            os.lstat(snapshot_entry)
        except FileNotFoundError:
            if not expected:
                return {}
            raise
        if not stat.S_ISDIR(os.stat(snapshot_entry).st_mode):
            raise ValueError("Fashion-MNIST snapshot directory is not a directory")
        snapshot_root = (root / "snapshots").resolve()
        if not snapshot_root.is_relative_to(root):
            raise ValueError("Fashion-MNIST snapshot directory is outside result")
        try:
            os.lstat(index_entry)
        except FileNotFoundError:
            if not expected:
                return {}
            raise
        index_path = (root / "snapshots" / "index.json").resolve()
        if not index_path.is_relative_to(snapshot_root):
            raise ValueError("Fashion-MNIST snapshot index is outside snapshots")
        snapshot_index = _read_snapshot_index(Path(result_dir))
        rows = snapshot_index.get("snapshots")
        if snapshot_index.get("format") != "cat_snapshot_index" or not isinstance(rows, list):
            raise ValueError("Fashion-MNIST snapshot index has invalid format or rows")
        for row in rows:
            if not isinstance(row, Mapping) or type(row.get("step")) is not int or row["step"] <= 0:
                raise ValueError("Fashion-MNIST snapshot index has invalid step")
            if row["step"] > completed_steps:
                raise ValueError("Fashion-MNIST snapshot index exceeds confirmed prefix")
        completion_rows = _read_snapshot_completion_rows(
            Path(result_dir), snapshot_index, expected, config.use_case.name,
            epochs=int(config.training.epochs),
        )
        if not expected:
            return {}
        provenance = getattr(terminal_metadata, "provenance", None)
        digest = provenance.get("resolved_toml_sha256") if isinstance(provenance, Mapping) else None
        source_config = getattr(config, "source_config", None)
        if (not isinstance(source_config, (str, Path)) or not str(source_config)
                or not isinstance(digest, str) or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)):
            raise ValueError("Fashion-MNIST checkpoint producer metadata is invalid")
        producer = {"producer_result": root.as_posix(),
                    "producer_config": Path(source_config).as_posix(),
                    "producer_resolved_toml_sha256": digest}
        for row in completion_rows:
            if any(row.get(field) != value for field, value in producer.items()):
                raise ValueError("Fashion-MNIST checkpoint producer does not match the current run")
        quality_rows = _fashion_mnist_checkpoint_quality_rows(
            workload=workload,
            result_dir=Path(result_dir),
            completion_rows=completion_rows,
            completed_steps=int(completed_steps),
            validation_max_batches=int(config.training.validation_max_batches),
        )
        return {
            "_checkpoint_metric_rows": checkpoint_metric_rows_from_snapshot_evidence(
                completion_rows=completion_rows,
                snapshot_index=snapshot_index,
                quality_rows=quality_rows,
            )
        }

    return _evaluate_checkpoints


def _fashion_mnist_checkpoint_quality_rows(
    *,
    workload: Workload,
    result_dir: Path,
    completion_rows: tuple[Mapping[str, Any], ...],
    completed_steps: int,
    validation_max_batches: int,
) -> dict[str, Mapping[str, Any]]:
    """Evaluate each immutable Fashion-MNIST snapshot after training."""

    del completed_steps
    model = workload.model
    original_training = model.training
    original_state = {
        name: value.detach().clone()
        for name, value in model.state_dict().items()
    }
    try:
        rows: dict[str, Mapping[str, Any]] = {}
        for completion in completion_rows:
            checkpoint_id = str(completion["checkpoint_id"])
            path = Path(result_dir) / str(completion["path"])
            with open(os_path(path), "rb") as stream:
                snapshot_bytes = stream.read()
            if (len(snapshot_bytes) != completion["byte_length"]
                    or hashlib.sha256(snapshot_bytes).hexdigest() != completion["sha256"]):
                raise ValueError(f"Fashion-MNIST checkpoint {checkpoint_id} has invalid file evidence")
            snapshot = torch.load(io.BytesIO(snapshot_bytes), map_location="cpu", weights_only=True)
            if not isinstance(snapshot, Mapping):
                raise CATConfigurationError("Fashion-MNIST snapshot payload must be a mapping.")
            if snapshot.get("format_version") != "cat_scientific_snapshot_v1":
                raise CATConfigurationError("Fashion-MNIST snapshot format is unsupported.")
            if (snapshot.get("name") != completion["name"]
                    or type(snapshot.get("step")) is not int
                    or snapshot["step"] != completion["step"]
                    or snapshot.get("evaluation_role") != completion["evaluation_role"]):
                raise ValueError(f"Fashion-MNIST checkpoint {checkpoint_id} has invalid payload identity")
            model_state = snapshot.get("model_state")
            if not isinstance(model_state, Mapping):
                raise CATConfigurationError("Fashion-MNIST snapshot lacks model_state.")
            model.load_state_dict(model_state, strict=True)
            metrics = _evaluate(
                model,
                workload.evaluation_loader,
                validation_max_batches,
            )
            rows[checkpoint_id] = {
                "checkpoint_validation_cross_entropy": float(metrics["validation_cross_entropy"]),
                "checkpoint_validation_accuracy": float(metrics["validation_accuracy"]),
            }
        return rows
    finally:
        model.load_state_dict(original_state, strict=True)
        model.train(original_training)


def _read_snapshot_completion_rows(
    result_dir: Path,
    snapshot_index: Mapping[str, Any],
    expected: list[tuple[int, str]],
    name_prefix: str,
    *,
    epochs: int,
) -> tuple[Mapping[str, Any], ...]:
    """Validate scheduled completion identities and snapshot files before evaluation."""

    rows = snapshot_index.get("snapshots")
    if snapshot_index.get("format") != "cat_snapshot_index" or not isinstance(rows, list):
        raise ValueError("Fashion-MNIST snapshot index has invalid format or rows")
    completions: list[Mapping[str, Any]] = []
    expected_names = {f"{name_prefix}_epoch_{epoch}" for epoch in range(1, epochs + 1)}
    expected_roles = {f"{name_prefix}_checkpoint_epoch_{epoch}" for epoch in range(1, epochs + 1)}
    paths: set[Path] = set()
    root = result_dir.resolve()
    snapshot_root = (root / "snapshots").resolve()
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("Fashion-MNIST snapshot index contains a malformed row")
        epoch = row.get("epoch")
        if not ((type(epoch) is int and epoch > 0) or (isinstance(epoch, str) and epoch)):
            raise ValueError("Fashion-MNIST snapshot index has invalid epoch")
        for field in ("name", "evaluation_role", "producer_result", "producer_config"):
            if not isinstance(row.get(field), str) or not row[field]:
                raise ValueError(f"Fashion-MNIST snapshot index has invalid {field}")
        for field in ("producer_resolved_toml_sha256", "sha256"):
            digest = row.get(field)
            if (not isinstance(digest, str) or len(digest) != 64
                    or any(character not in "0123456789abcdef" for character in digest)):
                raise ValueError(f"Fashion-MNIST snapshot index has invalid {field}")
        path = row.get("path")
        if not isinstance(path, str) or not path:
            raise ValueError("Fashion-MNIST snapshot index has an invalid or duplicate path")
        relative = Path(path)
        if (relative.is_absolute() or relative.drive or ".." in relative.parts
                or not relative.parts or relative.parts[0] != "snapshots"):
            raise ValueError("Fashion-MNIST snapshot index has an invalid path")
        target = (root / relative).resolve()
        if target == snapshot_root or not target.is_relative_to(snapshot_root) or target in paths:
            raise ValueError("Fashion-MNIST snapshot index has an invalid or duplicate path")
        paths.add(target)
        for field in ("completed_global_step", "completed_optimizer_steps"):
            if field in row and (type(row[field]) is not int or row[field] != row["step"]):
                raise ValueError("Fashion-MNIST snapshot index has inconsistent completion step")
        if "checkpoint_id" not in row:
            if row.get("name") in expected_names or row.get("evaluation_role") in expected_roles:
                raise ValueError("Fashion-MNIST scheduled snapshot lacks a checkpoint ID")
            if len(relative.parts) < 3 and not path_is_file(target):
                raise ValueError("Fashion-MNIST unrelated snapshot path is not isolated")
            continue
        completions.append(row)

    identities = [(row.get("completed_global_step"), row.get("checkpoint_id"))
                  for row in completions]
    if identities != expected:
        raise ValueError("Fashion-MNIST checkpoint completions do not match the confirmed schedule")

    for row, (step, checkpoint_id) in zip(completions, expected):
        if (row.get("name") != f"{name_prefix}_{checkpoint_id}"
                or row.get("evaluation_role") != f"{name_prefix}_checkpoint_{checkpoint_id}"):
            raise ValueError(f"Fashion-MNIST checkpoint {checkpoint_id} has invalid index identity")
        relative = row.get("path")
        if not isinstance(relative, str) or not relative:
            raise ValueError(f"Fashion-MNIST checkpoint {checkpoint_id} has an invalid path")
        path = Path(relative)
        if (path.is_absolute() or path.drive or ".." in path.parts
                or not path.parts or path.parts[0] != "snapshots"):
            raise ValueError(f"Fashion-MNIST checkpoint {checkpoint_id} has an invalid path")
        target = (root / path).resolve()
        if not target.is_relative_to(root / "snapshots") or not path_is_file(target):
            raise ValueError(f"Fashion-MNIST checkpoint {checkpoint_id} file is missing or outside snapshots")
        expected_epoch = int(checkpoint_id.removeprefix("epoch_"))
        epoch = row.get("epoch")
        snapshot_epoch = row.get("snapshot_epoch")
        if (type(row.get("step")) is not int or row["step"] != step
                or type(row.get("completed_global_step")) is not int
                or type(row.get("completed_optimizer_steps")) is not int
                or row["completed_optimizer_steps"] != step
                or type(epoch) is not int or epoch != expected_epoch
                or type(snapshot_epoch) is not int or snapshot_epoch != expected_epoch):
            raise ValueError(f"Fashion-MNIST checkpoint {checkpoint_id} has inconsistent step or epoch")
        length = row.get("byte_length")
        digest = row.get("sha256")
        if (type(length) is not int or length < 0
                or not isinstance(digest, str) or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)):
            raise ValueError(f"Fashion-MNIST checkpoint {checkpoint_id} has invalid file evidence")
        wall = row.get("cumulative_training_wall_time_seconds_at_checkpoint")
        if type(wall) not in (int, float) or not math.isfinite(wall) or wall < 0:
            raise ValueError(f"Fashion-MNIST checkpoint {checkpoint_id} has invalid wall time")
    return tuple(completions)


def _read_snapshot_index(result_dir: Path) -> Mapping[str, Any]:
    """Read the explicit Fashion-MNIST snapshot index."""

    try:
        return read_snapshot_index(result_dir, verify_files=False)
    except ExistingResultError as exc:
        raise ValueError(str(exc)) from exc
