"""Full BERT GLUE routes from the project spec."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
from collections.abc import Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

from cat.common import CATConfigurationError, derive_seed
from cat.coordinates import validate_parameter_bindings
from cat.flops import (
    PartialStepFlops,
    StepFlops,
    attention_flops,
    build_partial_step_flops,
    build_step_flops,
    FLOP_SECTION_IDS,
    cross_entropy_forward_flops,
    cross_entropy_logit_backward_flops,
    embedding_lookup_flops,
    elementwise_scale_flops,
    ffn_block_flops,
    gelu_backward_flops,
    gelu_forward_flops,
    layer_norm_forward_flops,
    layer_norm_input_backward_flops,
    layer_norm_gamma_gradient_flops,
    layer_norm_beta_gradient_flops,
    linear_forward_flops,
    matrix_multiply_flops,
    lowrank_conditional_query_flops,
    lowrank_observation_projection_flops,
    require_lowrank_flop_facts,
    LowRankFlopFactError,
    optimiser_section_flops,
    realised_conditional_variance_scale_coordinates,
    residual_add_flops,
    selected_linear_row_gradient_flops,
)
from cat.kernels.build import ensure_lowrank_extension_loaded
from cat.kernels import require_registered_ops
from cat.optimisers.schedule import resolve_learning_rate
from experiments.metrics.base import binary_f1, matthews_correlation
from experiments.outputs import ExistingResultError, os_path, read_snapshot_index
from experiments.protocols import GLUE_BERT_CHECKPOINT, GLUE_BERT_REVISION, GLUE_DATASET, GLUE_REVISION

from . import (
    _StepResult,
    StepSeededDropout,
    Workload,
    checkpoint_metric_rows_from_snapshot_evidence,
    epoch_checkpoint_schedule,
    lowrank_memory_metadata_record,
    nn,
    scientific_snapshot_writer,
    torch,
)
from ._reference import (
    _model_applier_provenance,
    _model_pinned_provenance,
    autocast_context,
    _baseline_geometry,
    build_dense_optimiser,
    build_public_cat_step,
    decay_parameter_projection,
    loss_scale,
    optimizer_options,
    planned_steps,
    require_cuda_config,
    resolve_ordinary_event_capacity,
    seed_process,
)
from ._subset import subset_indices, subset_sequence

GLUE_DATASET_NAME = "GLUE"
GLUE_TASKS = frozenset({"sst2", "mrpc", "cola", "rte"})
GLUE_PRIMARY_METRICS = {
    "sst2": "validation_accuracy",
    "rte": "validation_accuracy",
    "mrpc": "mrpc_f1",
    "cola": "matthews_correlation",
}
GLUE_PREPARED_REQUIRED_FILES = (
    "glue/dataset_info.json",
    "glue/bert-base-uncased-tokenizer.json",
    "glue/bert-base-uncased/config.json",
    "glue/bert-base-uncased/model.safetensors",
    "glue/bert-base-uncased/tokenizer.json",
    "glue/bert-base-uncased/tokenizer_config.json",
    "glue/bert-base-uncased/special_tokens_map.json",
    "glue/bert-base-uncased/vocab.txt",
    *(f"glue/{task}/{split}.jsonl" for task in sorted(GLUE_TASKS) for split in ("train", "validation")),
    *(f"glue/{task}/{split}.pt" for task in sorted(GLUE_TASKS) for split in ("train", "validation")),
)
BERT_SEQUENCE_LENGTH = 128
BERT_VOCABULARY_SIZE = 30_522
BERT_WIDTH = 768
BERT_LAYER_COUNT = 12
BERT_HEAD_COUNT = 12
BERT_HEAD_WIDTH = 64
BERT_FFN_WIDTH = 3_072
BERT_CLASS_COUNT = 2
HOULSBY_ADAPTER_COUNT = 24
HOULSBY_ADAPTER_BOTTLENECK = 64
HOULSBY_ADAPTER_BLOCK = 16
BERT_GLUE_FULL_PARAMETER_COUNT = 109_483_778
BERT_GLUE_HOULSBY_PEFT_PARAMETER_COUNT = 2_380_802
GLUE_TASK_HEAD_DROPOUT = 0.1


def _glue_active_coordinates(coordinate_count: int, selection: Any | None, runtime: Any | None, step: int) -> int:
    """Return realised active coordinates from selector diagnostics."""

    diagnostics = getattr(selection, "diagnostics", None)
    selector = None if runtime is None else getattr(runtime, "_selector", getattr(runtime, "selector", None))
    full_active = runtime is None or (
        selector is not None and (
            selector._selection_is_full_active(step)
            if hasattr(selector, "_selection_is_full_active")
            else selector.selection_is_full_active(step)
        )
    )
    if diagnostics is None or full_active:
        return int(coordinate_count)
    active_count = getattr(diagnostics, "active_count_device", None)
    if type(active_count) is int:
        return int(active_count)
    raise CATConfigurationError("GLUE FLOP accounting requires realised active selector counts.")


def _glue_rank(config: Any) -> int:
    """Return the configured LowRankDiagonal rank for FLOP ledgers."""

    cat_config = getattr(config, "cat", None)
    if cat_config is None:
        return 0
    estimator = getattr(cat_config, "estimator", {})
    if not isinstance(estimator, Mapping):
        raise CATConfigurationError("CAT estimator configuration must be a table.")
    if estimator.get("name") != "lowrank_diagonal":
        return 0
    lowrank = estimator.get("lowrank", {})
    if not isinstance(lowrank, Mapping):
        raise CATConfigurationError("LowRankDiagonal estimator configuration must be a table.")
    if "r_max" not in lowrank:
        raise CATConfigurationError("LowRankDiagonal estimator configuration requires r_max.")
    return int(lowrank["r_max"])


def _glue_lre_observe_facts(
        estimate: Any | None,
        diagnostics: Any | None,
        ) -> dict[str, int]:
    """Return realised LowRankDiagonal observe facts for formula accounting."""

    facts: dict[str, object] = {"diagonal_projection_counts": None}
    for name in (
        "retained_rank",
        "signed_core_input_width",
        "projection_count",
        "rank_truncation_step_count",
        "diagonal_projection_counts",
    ):
        for source in (estimate, diagnostics):
            if source is None:
                continue
            value = source.get(name) if isinstance(source, Mapping) else getattr(source, name, None)
            if value is None:
                continue
            if name == "diagonal_projection_counts":
                if not isinstance(value, (tuple, list)) or any(type(item) is not int for item in value):
                    raise LowRankFlopFactError("GLUE diagonal projection counts must be host integers.")
                facts[name] = tuple(value)  # type: ignore[assignment]
                break
            if type(value) is not int:
                raise LowRankFlopFactError(f"GLUE LRE observe fact {name!r} must be a realised integer.")
            facts[name] = int(value)
            break
    return facts


def _glue_estimator_name(runtime: Any | None, config: Any | None = None) -> str:
    """Return the current public estimator name or the explicit baseline name."""

    if runtime is None:
        cat_config = getattr(config, "cat", None)
        estimator = getattr(cat_config, "estimator", None)
        if isinstance(estimator, Mapping):
            return str(estimator.get("name", "zero"))
        return str(getattr(estimator, "name", "zero"))
    estimator_owner = getattr(runtime, "estimator", getattr(runtime, "_estimator", None))
    estimator_options = getattr(estimator_owner, "options", None)
    estimator_name = getattr(estimator_options, "name", None)
    if estimator_name is None:
        raise CATConfigurationError("GLUE FLOP accounting requires the runtime estimator name.")
    return str(estimator_name)


def _glue_estimator_sections(
        config: Any,
        coordinate_count: int,
        active_coordinates: int,
        runtime: Any | None,
        estimate: Any | None,
        diagnostics: Any | None,
        query_facts: Mapping[str, int | float | None] | None = None,
        component: str | None = None,
    ) -> tuple[int, int]:
    """Return estimate and observation FLOPs for a realised GLUE CAT step."""

    estimator = _glue_estimator_name(runtime, config)
    if estimator != "lowrank_diagonal":
        return 0, 0
    dormant = max(int(coordinate_count) - int(active_coordinates), 0)
    rank = _glue_rank(config)
    if component == "observe" and active_coordinates == 0:
        return 0, 0
    estimator_runtime = getattr(getattr(runtime, "estimator", None), "runtime", None)
    psd_options = getattr(getattr(getattr(runtime, "estimator", None), "options", None), "psd", None)
    lowrank_options = getattr(getattr(runtime, "estimator", None), "options", None)
    lowrank_options = getattr(lowrank_options, "lowrank", None)
    observe_facts = _glue_lre_observe_facts(estimate, diagnostics) if component != "query" else {}
    require_lowrank_flop_facts(active=0 if component == "query" else active_coordinates,
                               dormant=0 if component == "observe" else dormant, rank=rank,
                               observe=observe_facts, query=query_facts)
    return (
        0 if component == "observe" else lowrank_conditional_query_flops(
            active=active_coordinates,
            dormant=dormant,
            rank=rank,
            request_mean=True,
            request_conditional_variance=(
                dormant > 0
                and (
                    bool(getattr(estimator_runtime, "write_conditional_variance", False))
                    or str(config.training.update_rule) == "conditional_adam"
                )
            ),
            request_conditional_trace=bool(getattr(estimator_runtime, "write_conditional_trace", False)),
            request_unconditional_norm=bool(getattr(estimator_runtime, "write_unconditional_variance", False)),
            request_unconditional_trace=bool(getattr(estimator_runtime, "write_unconditional_trace", False)),
            request_gain=bool(getattr(estimator_runtime, "write_rb_gain", False)),
            projection_ridge=float(getattr(lowrank_options, "projection_ridge", 1.0e-6)) != 0.0,
            rescue_count=int((query_facts or {}).get("rescue_count", 0) or 0),
            eigen_floor_rescue_count=int((query_facts or {}).get("eigen_floor_rescue_count", 0) or 0),
            jitter_retry_count=int((query_facts or {}).get("jitter_retry_count", 0) or 0),
            rescue_arithmetic_flops=(query_facts or {}).get("rescue_arithmetic_flops"),
            psd_jitter_used_last=(query_facts or {}).get("psd_jitter_used_last"),
            jitter_initial=getattr(psd_options, "jitter_initial", None),
            jitter_multiplier=getattr(psd_options, "jitter_multiplier", None),
            jitter_max=getattr(psd_options, "jitter_max", None),
            active_diagonal_clamp_count=int((query_facts or {}).get("active_diagonal_clamp_count", 0) or 0),
            conditional_variance_roundoff_clamp_count=int(
                (query_facts or {}).get("conditional_variance_roundoff_clamp_count", 0) or 0
            ),
        ),
        0 if component == "query" else lowrank_observation_projection_flops(
            active=active_coordinates,
            dimension=int(coordinate_count),
            rank=rank,
            retained_rank=observe_facts["retained_rank"],
            projection_count=int(observe_facts["projection_count"]),
            rank_truncation_step_count=int(observe_facts["rank_truncation_step_count"] or 0),
            diagonal_projection_counts=observe_facts.get("diagonal_projection_counts"),
        ),
    )


def _glue_lre_query_facts(
        estimate: Any | None,
        diagnostics: Any | None,
        ) -> dict[str, int | float | None]:
    """Return realised LowRankDiagonal query rescue facts."""

    facts: dict[str, int | float | None] = {
        "rescue_count": None,
        "eigen_floor_rescue_count": None,
        "jitter_retry_count": None,
        "rescue_arithmetic_flops": None,
        "active_diagonal_clamp_count": None,
        "conditional_variance_roundoff_clamp_count": None,
        "psd_jitter_used_last": None,
        "psd_eigen_floor_last": None,
    }
    for source in (estimate, diagnostics):
        payload = getattr(source, "lre_query_facts", None) if source is not None else None
        if payload is None and source is not None:
            payload = getattr(source, "lowrank_query_facts", None)
        if isinstance(payload, Mapping):
            for name in tuple(facts):
                if payload.get(name) is not None:
                    facts[name] = payload[name]
    return facts


def _glue_checkpoint_schedule(config: Any, *, steps_per_epoch: int, planned_step_count: int) -> dict[int, str]:
    """Return stable completed-step epoch checkpoints for GLUE."""

    full_schedule = epoch_checkpoint_schedule(
        steps_per_epoch=int(steps_per_epoch),
        epochs=int(config.training.epochs),
    )
    schedule = {
        step: checkpoint_id
        for step, checkpoint_id in full_schedule.items()
        if step <= int(planned_step_count)
    }
    if int(planned_step_count) not in schedule:
        schedule[int(planned_step_count)] = f"epoch_{len(schedule) + 1}"
    return dict(sorted(schedule.items()))


def _glue_checkpoint_evaluator(
    *,
    config: Any,
    model: nn.Module,
    evaluation_loader: Any,
    schedule: Mapping[int, str],
) -> Any:
    """Return a post-range evaluator that loads saved GLUE snapshots."""

    def _evaluate_checkpoints(
        *,
        result_dir: Path,
        terminal_metadata: Any,
        completed_steps: int,
    ) -> Mapping[str, Any]:
        """Implement the evaluate checkpoints operation for the supplied inputs."""
        if type(completed_steps) is not int or completed_steps < 0:
            raise CATConfigurationError("GLUE checkpoint completed_steps must be a nonnegative integer.")
        if any(type(step) is not int or step <= 0 or not isinstance(name, str)
               or not name.startswith("epoch_") or not name[6:].isdecimal()
               or int(name[6:]) <= 0 or name != f"epoch_{int(name[6:])}"
               for step, name in schedule.items()) or len(set(schedule.values())) != len(schedule):
            raise CATConfigurationError("GLUE checkpoint schedule has invalid or duplicate identities.")
        expected = {step: schedule[step] for step in sorted(schedule) if step <= completed_steps}
        root = Path(result_dir).resolve()
        snapshot_root = (root / "snapshots").resolve()
        index_path = root / "snapshots" / "index.json"
        if not snapshot_root.is_relative_to(root) or not index_path.resolve().is_relative_to(snapshot_root):
            raise CATConfigurationError("GLUE checkpoint index escapes the result directory.")
        if not expected and not index_path.exists():
            return {}
        snapshot_index = _read_snapshot_index(Path(result_dir))
        rows = snapshot_index.get("snapshots")
        if snapshot_index.get("format") != "cat_snapshot_index" or not isinstance(rows, list):
            raise CATConfigurationError("GLUE checkpoint index has an invalid format.")
        for row in rows:
            if not isinstance(row, Mapping) or type(row.get("step")) is not int or row["step"] <= 0:
                raise CATConfigurationError("GLUE checkpoint index has an invalid step.")
            if row["step"] > completed_steps:
                raise CATConfigurationError("GLUE snapshot exceeds the confirmed prefix.")
        if not expected:
            return {}
        source_config = getattr(config, "source_config", None)
        model_name = getattr(getattr(config, "use_case", None), "name", None)
        provenance = getattr(terminal_metadata, "provenance", None)
        resolved_digest = provenance.get("resolved_toml_sha256") if isinstance(provenance, Mapping) else None
        if (not isinstance(source_config, (str, os.PathLike)) or not str(source_config)
                or not isinstance(model_name, str) or not model_name
                or not isinstance(resolved_digest, str) or len(resolved_digest) != 64
                or any(character not in "0123456789abcdef" for character in resolved_digest)):
            raise CATConfigurationError("GLUE checkpoint producer metadata is missing or invalid.")
        producer = {"producer_result": Path(result_dir).as_posix(),
                    "producer_config": Path(source_config).as_posix(),
                    "producer_resolved_toml_sha256": resolved_digest}
        completion_rows = _read_snapshot_completion_rows(
            Path(result_dir), snapshot_index, expected, completed_steps, producer, model_name)
        quality_rows = _glue_checkpoint_quality_rows(
            model=model,
            evaluation_loader=evaluation_loader,
            result_dir=Path(result_dir),
            completion_rows=completion_rows,
            validation_max_batches=int(config.training.validation_max_batches),
            task=str(config.protocol.values["task"]),
        )
        result = {
            "_checkpoint_metric_rows": checkpoint_metric_rows_from_snapshot_evidence(
                completion_rows=completion_rows,
                snapshot_index=snapshot_index,
                quality_rows=quality_rows,
            )
        }
        return result

    return _evaluate_checkpoints


def _glue_checkpoint_quality_rows(
    *,
    model: nn.Module,
    evaluation_loader: Any,
    result_dir: Path,
    completion_rows: tuple[Mapping[str, Any], ...],
    validation_max_batches: int,
    task: str,
) -> dict[str, Mapping[str, Any]]:
    """Evaluate each immutable GLUE snapshot after training."""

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
            if len(snapshot_bytes) != completion["byte_length"]:
                raise CATConfigurationError(f"GLUE checkpoint {checkpoint_id} has inconsistent snapshot size.")
            if hashlib.sha256(snapshot_bytes).hexdigest() != completion["sha256"]:
                raise ExistingResultError(f"scientific snapshot digest mismatch: {path}")
            snapshot = torch.load(io.BytesIO(snapshot_bytes), map_location="cpu", weights_only=True)
            del snapshot_bytes
            if not isinstance(snapshot, Mapping):
                raise CATConfigurationError("GLUE snapshot payload must be a mapping.")
            if snapshot.get("format_version") != "cat_scientific_snapshot_v1":
                raise CATConfigurationError("GLUE snapshot format is unsupported.")
            if (snapshot.get("step") != completion["completed_global_step"]
                    or snapshot.get("name") != completion.get("name")
                    or snapshot.get("evaluation_role") != completion.get("evaluation_role")):
                raise CATConfigurationError("GLUE snapshot payload identity does not match its checkpoint index.")
            model_state = snapshot.get("model_state")
            if not isinstance(model_state, Mapping):
                raise CATConfigurationError("GLUE snapshot lacks model_state.")
            model.load_state_dict(model_state, strict=True)
            metrics = _evaluate(
                model,
                evaluation_loader,
                validation_max_batches,
                task=task,
            )
            required = {"validation_cross_entropy", "validation_exp_cross_entropy", "validation_accuracy",
                        GLUE_PRIMARY_METRICS[task]}
            if any(name not in metrics or type(metrics[name]) not in (int, float)
                   or not math.isfinite(metrics[name]) for name in required):
                raise CATConfigurationError(f"GLUE checkpoint {checkpoint_id} has missing or nonfinite quality metrics.")
            rows[checkpoint_id] = {f"checkpoint_{name}": float(metrics[name]) for name in required}
        return rows
    finally:
        model.load_state_dict(original_state, strict=True)
        model.train(original_training)


def _read_snapshot_completion_rows(
        result_dir: Path, snapshot_index: Mapping[str, Any], expected: Mapping[int, str], completed_steps: int,
        producer: Mapping[str, str], model_name: str,
        ) -> tuple[Mapping[str, Any], ...]:
    """Reconcile the index with the confirmed checkpoint schedule."""

    rows = snapshot_index.get("snapshots")
    if snapshot_index.get("format") != "cat_snapshot_index" or not isinstance(rows, list):
        raise CATConfigurationError("GLUE checkpoint index has an invalid format.")
    root = result_dir.resolve()
    snapshot_root = (root / "snapshots").resolve()
    if not snapshot_root.is_relative_to(root):
        raise CATConfigurationError("GLUE checkpoint snapshot directory escapes the result directory.")
    by_step: dict[int, Mapping[str, Any]] = {}
    paths: set[str] = set()
    ids: set[str] = set()
    for row in rows:
        if not isinstance(row, Mapping):
            raise CATConfigurationError("GLUE checkpoint index entries must be mappings.")
        step, path = row.get("step"), row.get("path")
        if type(step) is not int or step <= 0 or step in by_step or not isinstance(path, str) or not path:
            raise CATConfigurationError("GLUE checkpoint index has invalid or duplicate steps or paths.")
        relative = Path(path)
        if (relative.is_absolute() or ".." in relative.parts or relative.as_posix() != path
                or len(relative.parts) < 2 or relative.parts[0] != "snapshots"
                or not (root / relative).resolve().is_relative_to(snapshot_root) or path in paths):
            raise CATConfigurationError("GLUE checkpoint index has an invalid or duplicate snapshot path.")
        paths.add(path)
        checkpoint_id = row.get("checkpoint_id")
        if checkpoint_id is not None:
            if not isinstance(checkpoint_id, str) or not checkpoint_id or checkpoint_id in ids:
                raise CATConfigurationError("GLUE checkpoint index has invalid or duplicate IDs.")
            ids.add(checkpoint_id)
        by_step[step] = row
    completed = []
    for step, checkpoint_id in expected.items():
        row = by_step.get(step)
        if row is None:
            raise CATConfigurationError(f"GLUE checkpoint {checkpoint_id} is missing at completed step {step}.")
        digest = row.get("sha256")
        timing = row.get("cumulative_training_wall_time_seconds_at_checkpoint")
        expected_epoch = int(checkpoint_id.removeprefix("epoch_"))
        if (row.get("checkpoint_id") != checkpoint_id or type(row.get("completed_global_step")) is not int
                or row.get("completed_global_step") != step or type(row.get("completed_optimizer_steps")) is not int
                or row.get("completed_optimizer_steps") != step or "path" not in row or "sha256" not in row
                or row.get("snapshot_epoch") != row.get("epoch")
                or type(row.get("epoch")) is not int or row["epoch"] != expected_epoch
                or type(row.get("snapshot_epoch")) is not int or type(row.get("byte_length")) is not int
                or row["byte_length"] < 0 or not isinstance(digest, str) or len(digest) != 64
                or row.get("name") != f"{model_name}_{checkpoint_id}"
                or row.get("evaluation_role") != f"{model_name}_checkpoint_{checkpoint_id}"
                or any(row.get(field) != value for field, value in producer.items())
                or any(character not in "0123456789abcdef" for character in digest)
                or type(timing) not in (int, float) or not math.isfinite(timing) or timing < 0):
            raise CATConfigurationError(f"GLUE checkpoint {checkpoint_id} has inconsistent index identity.")
        target = root / str(row["path"])
        if target.stat().st_size != row["byte_length"]:
            raise CATConfigurationError(f"GLUE checkpoint {checkpoint_id} has inconsistent snapshot size.")
        completed.append(row)
    if any(step <= completed_steps and step not in expected for step in by_step):
        raise CATConfigurationError("GLUE checkpoint index contains an unexpected confirmed-prefix step.")
    return tuple(completed)


def _read_snapshot_index(result_dir: Path) -> Mapping[str, Any]:
    """Read the explicit GLUE snapshot index."""

    try:
        return read_snapshot_index(result_dir, verify_files=False)
    except ExistingResultError as exc:
        index_path = result_dir / "snapshots" / "index.json"
        try:
            with index_path.open("r", encoding="utf-8") as stream:
                index = json.load(stream)
        except (OSError, UnicodeError, json.JSONDecodeError) as load_exc:
            raise CATConfigurationError(f"GLUE checkpoint index is invalid: {exc}") from load_exc
        if not isinstance(index, Mapping) or index.get("format") != "cat_snapshot_index":
            raise CATConfigurationError(f"GLUE checkpoint index is invalid: {exc}") from exc
        return index


def _bert_forward_flops(*, batch: int, peft: bool) -> int:
    """Return direct forward FLOPs for the full GLUE BERT graph."""

    tokens = batch * BERT_SEQUENCE_LENGTH
    activations = tokens * BERT_WIDTH
    total = embedding_lookup_flops(tokens, BERT_WIDTH)
    total += embedding_lookup_flops(tokens, BERT_WIDTH)
    total += embedding_lookup_flops(tokens, BERT_WIDTH)
    total += 2 * residual_add_flops(activations)
    total += 2 * elementwise_scale_flops(tokens)
    total += layer_norm_forward_flops(tokens, BERT_WIDTH, affine=True)
    total += elementwise_scale_flops(activations)
    for _ in range(BERT_LAYER_COUNT):
        total += 4 * linear_forward_flops(tokens, BERT_WIDTH, BERT_WIDTH, bias=True)
        total += attention_flops(
            batch=batch,
            query_length=BERT_SEQUENCE_LENGTH,
            key_length=BERT_SEQUENCE_LENGTH,
            heads=BERT_HEAD_COUNT,
            head_width=BERT_HEAD_WIDTH,
        )
        total += residual_add_flops(batch * BERT_HEAD_COUNT * BERT_SEQUENCE_LENGTH * BERT_SEQUENCE_LENGTH)
        total += elementwise_scale_flops(batch * BERT_HEAD_COUNT * BERT_SEQUENCE_LENGTH * BERT_SEQUENCE_LENGTH)
        total += elementwise_scale_flops(activations)
        total += residual_add_flops(activations)
        total += layer_norm_forward_flops(tokens, BERT_WIDTH, affine=True)
        total += ffn_block_flops(
            batch=batch,
            sequence_length=BERT_SEQUENCE_LENGTH,
            hidden=BERT_WIDTH,
            active_width=BERT_FFN_WIDTH,
        )
        total += elementwise_scale_flops(activations)
        total += residual_add_flops(activations)
        total += layer_norm_forward_flops(tokens, BERT_WIDTH, affine=True)
        if peft:
            total += 2 * (
                linear_forward_flops(tokens, BERT_WIDTH, HOULSBY_ADAPTER_BOTTLENECK, bias=True)
                + elementwise_scale_flops(tokens * HOULSBY_ADAPTER_BOTTLENECK)
                + linear_forward_flops(tokens, HOULSBY_ADAPTER_BOTTLENECK, BERT_WIDTH, bias=True)
                + residual_add_flops(activations)
            )
    total += linear_forward_flops(batch, BERT_WIDTH, BERT_WIDTH, bias=True)
    total += elementwise_scale_flops(batch * BERT_WIDTH)
    total += elementwise_scale_flops(batch * BERT_WIDTH)
    total += linear_forward_flops(batch, BERT_WIDTH, BERT_CLASS_COUNT, bias=True)
    return total


def _bert_backward_flops(*, batch: int, peft: bool) -> int:
    """Return the direct full BERT/GLUE backward composition.

    The count follows the executed dense graph. Every linear projection counts
    its input adjoint, full weight gradient, and full bias gradient. Attention
    score and value products count their two reverse matrix products.
    """

    tokens = batch * BERT_SEQUENCE_LENGTH
    activations = tokens * BERT_WIDTH
    def linear_count(rows: int, input_width: int, output_width: int) -> int:
        """Count one full Linear backward path."""

        return (
            2 * rows * output_width * input_width
            + 2 * rows * input_width * output_width
            + output_width * max(rows - 1, 0)
        )
    total = cross_entropy_logit_backward_flops(batch, BERT_CLASS_COUNT)
    total += linear_count(batch, BERT_WIDTH, BERT_CLASS_COUNT)
    total += 2 * elementwise_scale_flops(batch * BERT_WIDTH)
    for _ in range(BERT_LAYER_COUNT):
        total += layer_norm_input_backward_flops(tokens, BERT_WIDTH, affine=True)
        total += layer_norm_gamma_gradient_flops(rows=tokens, width=BERT_WIDTH)
        total += layer_norm_beta_gradient_flops(rows=tokens, width=BERT_WIDTH)
        total += linear_count(tokens, BERT_WIDTH, BERT_WIDTH)
        total += 2 * attention_flops(
            batch=batch,
            query_length=BERT_SEQUENCE_LENGTH,
            key_length=BERT_SEQUENCE_LENGTH,
            heads=BERT_HEAD_COUNT,
            head_width=BERT_HEAD_WIDTH,
        )
        total += BERT_HEAD_COUNT * BERT_SEQUENCE_LENGTH * BERT_SEQUENCE_LENGTH * 4
        total += 2 * activations
        total += layer_norm_input_backward_flops(tokens, BERT_WIDTH, affine=True)
        total += layer_norm_gamma_gradient_flops(rows=tokens, width=BERT_WIDTH)
        total += layer_norm_beta_gradient_flops(rows=tokens, width=BERT_WIDTH)
        total += 2 * linear_count(tokens, BERT_WIDTH, BERT_FFN_WIDTH)
        total += gelu_backward_flops(tokens * BERT_FFN_WIDTH)
        total += layer_norm_input_backward_flops(tokens, BERT_WIDTH, affine=True)
        total += layer_norm_gamma_gradient_flops(rows=tokens, width=BERT_WIDTH)
        total += layer_norm_beta_gradient_flops(rows=tokens, width=BERT_WIDTH)
        if peft:
            total += 2 * (
                linear_count(tokens, BERT_WIDTH, HOULSBY_ADAPTER_BOTTLENECK)
                + linear_count(tokens, HOULSBY_ADAPTER_BOTTLENECK, BERT_WIDTH)
            )
    return total


def _bert_frozen_backbone_adjoint_flops(*, batch: int) -> int:
    """Return PEFT activation-adjoint work through the frozen BERT graph."""

    tokens = batch * BERT_SEQUENCE_LENGTH
    activations = tokens * BERT_WIDTH

    def linear_input(rows: int, input_width: int, output_width: int) -> int:
        """Count the input adjoint of one frozen Linear operation."""

        return matrix_multiply_flops(rows, output_width, input_width)

    total = cross_entropy_logit_backward_flops(batch, BERT_CLASS_COUNT)
    total += linear_input(batch, BERT_WIDTH, BERT_CLASS_COUNT)
    total += 2 * elementwise_scale_flops(batch * BERT_WIDTH)
    for _ in range(BERT_LAYER_COUNT):
        total += layer_norm_input_backward_flops(tokens, BERT_WIDTH, affine=True)
        total += 4 * linear_input(tokens, BERT_WIDTH, BERT_WIDTH)
        total += 2 * attention_flops(
            batch=batch,
            query_length=BERT_SEQUENCE_LENGTH,
            key_length=BERT_SEQUENCE_LENGTH,
            heads=BERT_HEAD_COUNT,
            head_width=BERT_HEAD_WIDTH,
        )
        total += BERT_HEAD_COUNT * BERT_SEQUENCE_LENGTH * BERT_SEQUENCE_LENGTH * 4
        total += 2 * activations
        total += layer_norm_input_backward_flops(tokens, BERT_WIDTH, affine=True)
        total += 2 * linear_input(tokens, BERT_WIDTH, BERT_FFN_WIDTH)
        total += gelu_backward_flops(tokens * BERT_FFN_WIDTH)
        total += layer_norm_input_backward_flops(tokens, BERT_WIDTH, affine=True)
        for _ in range(2):
            total += linear_input(tokens, BERT_WIDTH, HOULSBY_ADAPTER_BOTTLENECK)
            total += gelu_backward_flops(tokens * HOULSBY_ADAPTER_BOTTLENECK)
            total += linear_input(tokens, HOULSBY_ADAPTER_BOTTLENECK, BERT_WIDTH)
            total += residual_add_flops(activations)
    return total


def _glue_schedule_flops(config: Any, *, step: int, planned_steps: int) -> int:
    """Count the configured GLUE learning-rate branch."""

    schedule = config.optimizer.lr_schedule
    kind = str(schedule.kind)
    if kind == "constant":
        return 0
    if kind == "linear_warmup_fraction_linear_decay":
        warmup = min(planned_steps, math.ceil(float(schedule.warmup_fraction) * planned_steps))
        if not 0 <= step < planned_steps:
            raise CATConfigurationError("GLUE schedule step is outside the planned horizon.")
        return 0 if planned_steps <= 1 or (step < warmup and warmup <= 1) else 2
    raise CATConfigurationError(f"Unsupported GLUE learning-rate schedule: {kind!r}.")


def _glue_selected_gradient_flops(
        component_ids: tuple[str, ...],
        selection: Any | None,
        runtime: Any | None,
        *,
        step: int,
        batch: int,
        peft: bool,
        ) -> int:
    """Return direct selected-unit gradient FLOPs for one GLUE step."""

    units = component_ids
    if not units:
        if peft:
            adapter = HOULSBY_ADAPTER_COUNT * (HOULSBY_ADAPTER_BOTTLENECK // HOULSBY_ADAPTER_BLOCK) * (
                selected_linear_row_gradient_flops(
                    batch=int(batch) * BERT_SEQUENCE_LENGTH,
                    input_width=BERT_WIDTH,
                    active_rows=HOULSBY_ADAPTER_BLOCK,
                    bias=True,
                )
                + selected_linear_row_gradient_flops(
                    batch=int(batch) * BERT_SEQUENCE_LENGTH,
                    input_width=HOULSBY_ADAPTER_BLOCK,
                    active_rows=BERT_WIDTH,
                    bias=False,
                )
                + elementwise_scale_flops(int(batch) * BERT_SEQUENCE_LENGTH * HOULSBY_ADAPTER_BLOCK)
            )
            classifier = BERT_CLASS_COUNT * selected_linear_row_gradient_flops(
                batch=batch,
                input_width=BERT_WIDTH,
                active_rows=1,
                bias=True,
            )
            return adapter + classifier
        attention = BERT_LAYER_COUNT * BERT_HEAD_COUNT * (
            4 * selected_linear_row_gradient_flops(
                batch=int(batch) * BERT_SEQUENCE_LENGTH,
                input_width=BERT_WIDTH,
                active_rows=BERT_HEAD_WIDTH,
                bias=True,
            )
            + attention_flops(
                batch=batch,
                query_length=BERT_SEQUENCE_LENGTH,
                key_length=BERT_SEQUENCE_LENGTH,
                heads=1,
                head_width=BERT_HEAD_WIDTH,
            )
        )
        ffn = BERT_LAYER_COUNT * (BERT_FFN_WIDTH // 64) * (
            selected_linear_row_gradient_flops(
                batch=int(batch) * BERT_SEQUENCE_LENGTH,
                input_width=BERT_WIDTH,
                active_rows=64,
                bias=True,
            )
            + selected_linear_row_gradient_flops(
                batch=int(batch) * BERT_SEQUENCE_LENGTH,
                input_width=64,
                active_rows=BERT_WIDTH,
                bias=False,
            )
            + elementwise_scale_flops(int(batch) * BERT_SEQUENCE_LENGTH * 64)
            + matrix_multiply_flops(int(batch) * BERT_SEQUENCE_LENGTH, BERT_WIDTH, 64)
            + gelu_backward_flops(int(batch) * BERT_SEQUENCE_LENGTH * 64)
            + matrix_multiply_flops(int(batch) * BERT_SEQUENCE_LENGTH, 64, BERT_WIDTH)
        )
        return attention + ffn
    selector = None if runtime is None else getattr(runtime, "_selector", getattr(runtime, "selector", None))
    full_active = runtime is None or (
        selector is not None and (
            selector._selection_is_full_active(step)
            if hasattr(selector, "_selection_is_full_active")
            else selector.selection_is_full_active(step)
        )
    )
    if selection is None or full_active:
        selected_ids = units
    else:
        selected_ids = tuple(getattr(selection.diagnostics, "selected_unit_ids", ()) or ())
        if not selected_ids:
            raise CATConfigurationError("GLUE FLOP accounting requires selected unit IDs.")
    tokens = int(batch) * BERT_SEQUENCE_LENGTH
    total = 0
    for unit_id in selected_ids:
        parts = str(unit_id).split(":")
        if "attention_head" in parts:
            total += 4 * selected_linear_row_gradient_flops(
                batch=tokens,
                input_width=BERT_WIDTH,
                active_rows=BERT_HEAD_WIDTH,
                bias=True,
            )
            total += attention_flops(
                batch=batch,
                query_length=BERT_SEQUENCE_LENGTH,
                key_length=BERT_SEQUENCE_LENGTH,
                heads=1,
                head_width=BERT_HEAD_WIDTH,
            )
        elif "ffn_block" in parts:
            total += selected_linear_row_gradient_flops(
                batch=tokens,
                input_width=BERT_WIDTH,
                active_rows=64,
                bias=True,
            )
            total += selected_linear_row_gradient_flops(
                batch=tokens,
                input_width=64,
                active_rows=BERT_WIDTH,
                bias=False,
            )
            total += elementwise_scale_flops(tokens * 64)
            total += matrix_multiply_flops(tokens, BERT_WIDTH, 64)
            total += gelu_backward_flops(tokens * 64)
            total += matrix_multiply_flops(tokens, 64, BERT_WIDTH)
        elif "rank16" in parts:
            total += selected_linear_row_gradient_flops(
                batch=tokens,
                input_width=BERT_WIDTH,
                active_rows=HOULSBY_ADAPTER_BLOCK,
                bias=True,
            )
            total += selected_linear_row_gradient_flops(
                batch=tokens,
                input_width=HOULSBY_ADAPTER_BLOCK,
                active_rows=BERT_WIDTH,
                bias=False,
            )
            total += elementwise_scale_flops(tokens * HOULSBY_ADAPTER_BLOCK)
        elif "classifier" in parts:
            total += selected_linear_row_gradient_flops(
                batch=batch,
                input_width=BERT_WIDTH,
                active_rows=1,
                bias=True,
            )
        else:
            raise CATConfigurationError(f"Unsupported GLUE selected unit for FLOPs: {unit_id!r}.")
    del peft
    return total


def _glue_flop_provider(
        *,
        config: Any,
        coordinate_count: int,
        trainable_count: int,
        component_ids: tuple[str, ...],
        peft: bool,
        step: int,
        examples: int,
        runtime: Any | None,
        selection: Any | None,
        estimate: Any | None,
        flop_facts: Mapping[str, Any] | None = None,
        planned_optimizer_steps: int | None = None,
    ) -> StepFlops | PartialStepFlops:
    """Return calculated FLOPs for one full GLUE step."""

    if config.cat is None:
        forward = _bert_forward_flops(batch=int(examples), peft=peft)
        gelu = BERT_LAYER_COUNT * gelu_forward_flops(
            int(examples) * BERT_SEQUENCE_LENGTH * BERT_FFN_WIDTH
        )
        loss = cross_entropy_forward_flops(int(examples), BERT_CLASS_COUNT)
        backward = _bert_backward_flops(batch=int(examples), peft=peft)
        schedule = _glue_schedule_flops(
            config,
            step=int(step),
            planned_steps=max(
                int(step) + 1,
                int(planned_optimizer_steps or 0),
                int(config.training.max_steps or 0),
            ),
        )
        optimiser = optimiser_section_flops(
            active_coordinates=int(trainable_count),
            dormant_coordinates=0,
            dormant_semantics="none",
            update_rule="adamw",
            schedule_flops=schedule,
            adam_group_count=2 if str(config.optimizer.weight_decay_scope) == "declared_parameter_group" else 1,
            decoupled_decay_coordinates=(
                int(flop_facts["decoupled_coordinates"])
                if flop_facts is not None and flop_facts.get("decoupled_coordinates") is not None
                else 0
            ),
            decoupled_decay_group_count=1,
            logical_norm_coordinates=int(trainable_count) if float(config.training.grad_clip_norm) > 0 else 0,
            materialised_norm_value_coordinates=int(trainable_count) if float(config.training.grad_clip_norm) > 0 else 0,
            value_scale_coordinates=int(trainable_count) if float(config.training.grad_clip_norm) > 0 else 0,
        )
        operations = {
            "glue_forward_non_gelu": forward - gelu,
            "glue_exact_gelu_forward": gelu,
            "glue_loss": loss,
            "glue_bert_backward": backward,
            "glue_optimiser_state": optimiser["optimizer_state"],
            "glue_adamw_update": optimiser["apply_update"],
        }
        owners = {
            "glue_forward_non_gelu": "forward", "glue_exact_gelu_forward": "forward",
            "glue_loss": "loss", "glue_bert_backward": "exact_values",
            "glue_optimiser_state": "optimizer_state", "glue_adamw_update": "apply_update",
        }
        complete = list(FLOP_SECTION_IDS)
        physical_norm = 0 if float(config.training.grad_clip_norm) <= 0 else (
            None if flop_facts is None or flop_facts.get("physical_norm_flops") is None
            else int(flop_facts["physical_norm_flops"])
        )
        if physical_norm is None:
            return build_partial_step_flops(
                operation_flops=operations,
                operation_sections=owners,
                complete_sections=tuple(section for section in FLOP_SECTION_IDS if section != "prepare_exact_values"),
                missing_components=(("glue_physical_norm", "prepare_exact_values", "physical norm facts are unavailable"),),
                physical_norm_flops=None,
            )
        return build_step_flops(
            operation_flops=operations,
            operation_sections=owners,
            physical_norm_flops=physical_norm,
        )

    diagnostics = getattr(selection, "diagnostics", None)
    activity_unknown = runtime is not None and (
        getattr(diagnostics, "active_count_device", None) is None
        or getattr(diagnostics, "dormant_count_device", None) is None
    )
    if activity_unknown:
        forward = _bert_forward_flops(batch=int(examples), peft=peft)
        forward -= BERT_LAYER_COUNT * gelu_forward_flops(
            int(examples) * BERT_SEQUENCE_LENGTH * BERT_FFN_WIDTH
        )
        gelu = BERT_LAYER_COUNT * gelu_forward_flops(
            int(examples) * BERT_SEQUENCE_LENGTH * BERT_FFN_WIDTH
        )
        loss = cross_entropy_forward_flops(int(examples), BERT_CLASS_COUNT)
        operations = {"glue_forward_non_gelu": forward, "glue_exact_gelu_forward": gelu, "glue_loss": loss}
        owners = {"glue_forward_non_gelu": "forward", "glue_exact_gelu_forward": "forward", "glue_loss": "loss"}
        missing = [
            ("glue_selector_arithmetic", "select_active", "selection activity is unavailable"),
            ("glue_selected_gradient", "exact_values", "selected membership is unavailable"),
            ("glue_exact_preparation", "prepare_exact_values", "active-count facts are unavailable"),
            ("glue_optimiser_state_facts", "optimizer_state", "active-count facts are unavailable"),
            ("glue_optimiser_apply_facts", "apply_update", "active-count facts are unavailable"),
        ]
        if peft:
            operations["glue_peft_frozen_backbone_adjoint"] = _bert_frozen_backbone_adjoint_flops(
                batch=int(examples)
            )
            owners["glue_peft_frozen_backbone_adjoint"] = "exact_values"
        if _glue_estimator_name(runtime, config) == "zero":
            operations.update(glue_estimator_query=0, glue_estimator_observe=0)
            owners.update(glue_estimator_query="estimate_dormant", glue_estimator_observe="observe_active")
        else:
            missing.extend((
                ("glue_estimator_query", "estimate_dormant", "active-count facts are unavailable"),
                ("glue_estimator_observe", "observe_active", "active-count facts are unavailable"),
            ))
        physical = 0 if float(config.training.grad_clip_norm) <= 0 else None
        if physical is None and flop_facts is not None and flop_facts.get("physical_norm_flops") is not None:
            physical = int(flop_facts["physical_norm_flops"])
        return build_partial_step_flops(
            operation_flops=operations,
            operation_sections=owners,
            complete_sections=tuple(
                section for section in FLOP_SECTION_IDS
                if section not in {item[1] for item in missing}
            ),
            missing_components=tuple(missing),
            physical_norm_flops=physical,
        )
    active_coordinates = _glue_active_coordinates(trainable_count, selection, runtime, step)
    query_facts = _glue_lre_query_facts(estimate, getattr(selection, "diagnostics", None))
    forward = _bert_forward_flops(batch=int(examples), peft=peft)
    forward -= BERT_LAYER_COUNT * gelu_forward_flops(int(examples) * BERT_SEQUENCE_LENGTH * BERT_FFN_WIDTH)
    loss = cross_entropy_forward_flops(int(examples), BERT_CLASS_COUNT)
    dormant_coordinates = max(int(coordinate_count) - int(active_coordinates), 0)
    estimator_name = _glue_estimator_name(runtime, config)
    estimator_supported = estimator_name in {"zero", "lowrank_diagonal"}
    estimator_components = {}
    estimator_errors = {}
    if estimator_supported:
        diagnostics = getattr(selection, "diagnostics", None)
        for index, component in enumerate(("query", "observe")):
            try:
                reason = getattr(diagnostics, f"lre_{component}_error", None)
                applicable = (
                    active_coordinates > 0 if component == "observe"
                    else dormant_coordinates > 0 and _glue_rank(config) > 0
                )
                if reason and applicable:
                    raise LowRankFlopFactError(str(reason))
                estimator_components[component] = _glue_estimator_sections(
                    config, coordinate_count, active_coordinates, runtime, estimate,
                    diagnostics, query_facts, component=component,
                )[index]
            except LowRankFlopFactError as error:
                reason = getattr(diagnostics, f"lre_{component}_error", None)
                estimator_errors[component] = str(reason or error)
    dormant_semantics = "none" if dormant_coordinates == 0 else (
        "logical_zero" if estimator_name == "zero" else "estimated"
    )
    update_rule = str(config.training.update_rule)
    weight_decay = float(config.training.weight_decay)
    decay_scope = str(config.optimizer.weight_decay_scope)
    clip_enabled = float(config.training.grad_clip_norm) > 0.0
    clip_scope = str(config.optimizer.grad_clip_scope)
    clip_dormant = dormant_coordinates if clip_enabled and clip_scope == "exact_plus_estimated_stream" else 0
    clip_active = active_coordinates if clip_enabled else 0
    requires_realised = weight_decay > 0.0 or (
        clip_enabled and clip_scope == "exact_plus_estimated_stream" and dormant_coordinates > 0
    )
    required = ("coupled_active_coordinates", "coupled_dormant_coordinates", "decoupled_coordinates")
    missing_update = requires_realised and (flop_facts is None or any(flop_facts.get(name) is None for name in required))
    missing_scale = (update_rule == "conditional_adam" and dormant_semantics == "estimated" and clip_dormant > 0
                     and (flop_facts is None or flop_facts.get("dormant_clip_scale_non_unit") is None))
    coupled_active = int(flop_facts["coupled_active_coordinates"]) if requires_realised and not missing_update else 0
    coupled_dormant = int(flop_facts["coupled_dormant_coordinates"]) if requires_realised and not missing_update else 0
    decoupled_coordinates = int(flop_facts["decoupled_coordinates"]) if requires_realised and not missing_update else 0
    zero_dormant = max(clip_dormant - coupled_dormant, 0) if dormant_semantics == "logical_zero" else 0
    materialised = clip_active + clip_dormant - zero_dormant
    variance_scaled = 0 if missing_scale else realised_conditional_variance_scale_coordinates(
        dormant_coordinates=dormant_coordinates,
        dormant_semantics=dormant_semantics,  # type: ignore[arg-type]
        update_rule=update_rule,
        candidate_coordinates=clip_dormant,
        dormant_clip_scale_non_unit=(
            None if flop_facts is None else flop_facts.get("dormant_clip_scale_non_unit")
        ),
    )
    optimiser = None if missing_update or missing_scale else optimiser_section_flops(
        active_coordinates=active_coordinates,
        dormant_coordinates=dormant_coordinates,
        dormant_semantics=dormant_semantics,  # type: ignore[arg-type]
        update_rule=update_rule,  # type: ignore[arg-type]
        schedule_flops=_glue_schedule_flops(
            config,
            step=int(step),
            planned_steps=max(
                int(step) + 1,
                int(planned_optimizer_steps or 0),
                int(config.training.max_steps or 0),
            ),
        ),
        adam_group_count=(2 if decay_scope == "declared_parameter_group" else 1) if update_rule in {"adamw", "conditional_adam"} else 0,
         coupled_decay_active_coordinates=coupled_active,
        coupled_decay_dormant_coordinates=coupled_dormant,
         decoupled_decay_coordinates=decoupled_coordinates,
         decoupled_decay_group_count=1 if decoupled_coordinates else 0,
        logical_norm_coordinates=clip_active + clip_dormant,
        materialised_norm_value_coordinates=materialised,
        zero_dormant_no_decay_coordinates=zero_dormant,
        value_scale_coordinates=materialised,
        conditional_variance_scale_coordinates=variance_scaled,
    )
    if clip_enabled:
        physical_norm_flops = (None if flop_facts is None or flop_facts.get("physical_norm_flops") is None
                               else int(flop_facts["physical_norm_flops"]))
    else:
        physical_norm_flops = 0
    operations = {
        "glue_forward_non_gelu": forward,
        "glue_exact_gelu_forward": BERT_LAYER_COUNT * gelu_forward_flops(
            int(examples) * BERT_SEQUENCE_LENGTH * BERT_FFN_WIDTH
        ),
        "glue_loss": loss,
    }
    operation_sections = {
        "glue_forward_non_gelu": "forward",
        "glue_exact_gelu_forward": "forward",
        "glue_loss": "loss",
    }
    missing = []
    operations["glue_selector_arithmetic"] = 0
    operation_sections["glue_selector_arithmetic"] = "select_active"
    complete = ["data_to_device", "loss", "forward", "prepare_exact_values", "select_active"]
    if peft:
        operations["glue_peft_frozen_backbone_adjoint"] = _bert_frozen_backbone_adjoint_flops(
            batch=int(examples)
        )
        operation_sections["glue_peft_frozen_backbone_adjoint"] = "exact_values"
    selected_gradient = _glue_selected_gradient_flops(
        component_ids,
        selection,
        runtime,
        step=int(step),
        batch=int(examples),
        peft=peft,
    )
    operations["glue_selected_gradient"] = selected_gradient
    operation_sections["glue_selected_gradient"] = "exact_values"
    complete.append("exact_values")
    if optimiser is None:
        reason = "completed optimiser coordinates or dormant scale are unavailable"
        missing.extend((("glue_optimiser_state_facts", "optimizer_state", reason),
                        ("glue_optimiser_apply_facts", "apply_update", reason)))
    else:
        operations.update(glue_optimiser_prepare=optimiser["optimizer_state"], glue_apply_update=optimiser["apply_update"])
        operation_sections.update(glue_optimiser_prepare="optimizer_state", glue_apply_update="apply_update")
        complete.extend(("optimizer_state", "apply_update"))
    if estimator_supported:
        for component, section in (("query", "estimate_dormant"), ("observe", "observe_active")):
            name = f"glue_estimator_{component}"
            if component in estimator_errors:
                missing.append((name, section, estimator_errors[component]))
            else:
                operations[name] = estimator_components[component]
                operation_sections[name] = section
                complete.append(section)
    else:
        missing.extend((
            ("glue_estimator_query", "estimate_dormant", "estimator query arithmetic is not established"),
            ("glue_estimator_observe", "observe_active", "estimator observation arithmetic is not established"),
        ))
    if not missing and physical_norm_flops is not None:
        return build_step_flops(
            operation_flops=operations,
            operation_sections=operation_sections,
            physical_norm_flops=physical_norm_flops,
        )
    return build_partial_step_flops(
        operation_flops=operations,
        operation_sections=operation_sections,
        complete_sections=complete,
        missing_components=missing,
        physical_norm_flops=physical_norm_flops,
    )


def lowrank_memory_metadata(config: Any) -> Any:
    """Return the lowrank memory metadata result for the supplied inputs."""
    protocol_id = config.use_case.protocol_id
    if protocol_id == "bert_glue_full":
        count = BERT_GLUE_FULL_PARAMETER_COUNT
    elif protocol_id == "bert_glue_houlsby_peft":
        count = BERT_GLUE_HOULSBY_PEFT_PARAMETER_COUNT
    else:
        raise CATConfigurationError("LowRank memory preflight requires workload memory metadata")
    return lowrank_memory_metadata_record(
        config,
        parameter_count=count,
        metadata_source="experiments.workloads.glue.lowrank_memory_metadata",
    )


def _bert_config() -> Any:
    """Return the pinned full BERT base config without network access."""

    from transformers import BertConfig

    return BertConfig(
        vocab_size=BERT_VOCABULARY_SIZE,
        hidden_size=BERT_WIDTH,
        num_hidden_layers=BERT_LAYER_COUNT,
        num_attention_heads=BERT_HEAD_COUNT,
        intermediate_size=BERT_FFN_WIDTH,
        max_position_embeddings=512,
        type_vocab_size=2,
        hidden_dropout_prob=0.1,
        attention_probs_dropout_prob=0.1,
        layer_norm_eps=1e-12,
        pad_token_id=0,
    )


def _build_bert_backbone(*, checkpoint_dir: Path | None, root_seed: int) -> nn.Module:
    """Build full BERT base from local prepared assets or a deterministic local config."""

    from transformers import BertModel

    if checkpoint_dir is not None:
        try:
            return BertModel.from_pretrained(str(checkpoint_dir), local_files_only=True)
        except Exception as exc:
            raise CATConfigurationError(
                f"Prepared local BERT checkpoint could not be loaded from {checkpoint_dir.as_posix()}."
            ) from exc
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(derive_seed(int(root_seed), "model_initialisation"))
        return BertModel(_bert_config())


def _bind_bert_dropout(bert: nn.Module, root_seed: int, maximum_batch_size: int) -> int:
    """Replace the BERT dropout sites and return the classifier site ID."""

    config = bert.config
    if (config.is_decoder or config.add_cross_attention
            or config.hidden_act != "gelu" or config.chunk_size_feed_forward != 0
            or config.hidden_size != BERT_WIDTH or config.num_attention_heads != BERT_HEAD_COUNT
            or len(bert.encoder.layer) != BERT_LAYER_COUNT or bert.pooler is None):
        raise CATConfigurationError("Unsupported BERT checkpoint architecture for explicit-step dropout.")
    paths = ["bert.embeddings.dropout", "classifier_dropout"]
    for index in range(BERT_LAYER_COUNT):
        paths.extend((f"bert.encoder.layer.{index}.attention.self.dropout",
                      f"bert.encoder.layer.{index}.attention.output.dropout",
                      f"bert.encoder.layer.{index}.output.dropout"))
    ids = {name: index for index, name in enumerate(sorted(paths))}
    hidden_shape = (int(maximum_batch_size), BERT_SEQUENCE_LENGTH, BERT_WIDTH)
    probability_shape = (int(maximum_batch_size), BERT_HEAD_COUNT, BERT_SEQUENCE_LENGTH, BERT_SEQUENCE_LENGTH)
    bert.embeddings.dropout = StepSeededDropout(
        float(config.hidden_dropout_prob), root_seed, ids["bert.embeddings.dropout"], hidden_shape)
    for index, layer in enumerate(bert.encoder.layer):
        attention = layer.attention
        if (attention.self.num_attention_heads != BERT_HEAD_COUNT
                or attention.self.attention_head_size != BERT_HEAD_WIDTH):
            raise CATConfigurationError("Unsupported BERT attention head geometry.")
        prefix = f"bert.encoder.layer.{index}"
        attention.self.dropout = StepSeededDropout(
            float(config.attention_probs_dropout_prob), root_seed,
            ids[f"{prefix}.attention.self.dropout"], probability_shape)
        attention.output.dropout = StepSeededDropout(
            float(config.hidden_dropout_prob), root_seed, ids[f"{prefix}.attention.output.dropout"], hidden_shape)
        layer.output.dropout = StepSeededDropout(
            float(config.hidden_dropout_prob), root_seed, ids[f"{prefix}.output.dropout"], hidden_shape)
    return ids["classifier_dropout"]


def _bert_explicit_forward(
        bert: nn.Module, batch: Mapping[str, torch.Tensor], step: int,
        adapters: nn.ModuleList | None, state: dict[str, Any] | None,
        ) -> torch.Tensor:
    """Run pretrained BERT operations with an explicit step at each dropout site."""

    embeddings = bert.embeddings
    input_ids = batch["input_ids"]
    positions = embeddings.position_ids[:, :input_ids.shape[1]]
    hidden = embeddings.word_embeddings(input_ids) + embeddings.token_type_embeddings(batch["token_type_ids"])
    hidden = embeddings.LayerNorm(hidden + embeddings.position_embeddings(positions))
    hidden = embeddings.dropout(hidden, global_step=step)
    attention_mask = _extended_attention_mask(batch["attention_mask"], hidden)
    for index, layer in enumerate(bert.encoder.layer):
        attention = layer.attention.self
        shape = (*hidden.shape[:-1], attention.num_attention_heads, attention.attention_head_size)
        query = attention.query(hidden).view(shape).transpose(1, 2)
        key = attention.key(hidden).view(shape).transpose(1, 2)
        value = attention.value(hidden).view(shape).transpose(1, 2)
        weights = torch.matmul(query, key.transpose(2, 3)) * attention.scaling
        weights = nn.functional.softmax(weights + attention_mask, dim=-1)
        weights = attention.dropout(weights, global_step=step)
        context = torch.matmul(weights, value).transpose(1, 2).contiguous().view_as(hidden)
        attention_output = layer.attention.output
        projected = attention_output.dense(context)
        projected = attention_output.dropout(projected, global_step=step)
        hidden = attention_output.LayerNorm(projected + hidden)
        if adapters is not None:
            hidden = adapters[2 * index](hidden, state, f"adapters.{2 * index}")
        intermediate = layer.intermediate(hidden)
        projected = layer.output.dense(intermediate)
        projected = layer.output.dropout(projected, global_step=step)
        hidden = layer.output.LayerNorm(projected + hidden)
        if adapters is not None:
            hidden = adapters[2 * index + 1](hidden, state, f"adapters.{2 * index + 1}")
    return bert.pooler(hidden)


class HoulsbyAdapter(nn.Module):
    """One residual full-BERT Houlsby adapter with bottleneck 64."""

    def __init__(self, *, stream_seed: int = 0) -> None:
        """Initialise the HoulsbyAdapter from the supplied arguments."""
        super().__init__()
        self.down = nn.Linear(BERT_WIDTH, HOULSBY_ADAPTER_BOTTLENECK)
        self.up = nn.Linear(HOULSBY_ADAPTER_BOTTLENECK, BERT_WIDTH)
        _initialise_adapter(self, int(stream_seed))

    def forward(self, hidden: torch.Tensor, state: dict[str, Any] | None = None, name: str = "") -> torch.Tensor:
        """Run the HoulsbyAdapter forward operation for the supplied inputs."""
        down = self.down(hidden)
        activated = nn.functional.gelu(down, approximate="none")
        up = self.up(activated)
        if state is not None:
            wanted = state.get("selected_adapter_sources")
            if not isinstance(wanted, frozenset) or f"{name}.down" in wanted:
                state["adapter_sources"][f"{name}.down"] = (hidden.detach().contiguous(), down)
            if not isinstance(wanted, frozenset) or f"{name}.up" in wanted:
                state["adapter_sources"][f"{name}.up"] = (activated.detach().contiguous(), up)
        return hidden + up


class BERTGlueModel(nn.Module):
    """Full BERT base all-trainable GLUE classifier."""

    def __init__(
        self,
        *,
        task: str = "sst2",
        checkpoint_dir: Path | None = None,
        root_seed: int = 0,
        maximum_batch_size: int = 1,
    ) -> None:
        """Initialise the BERTGlueModel from the supplied arguments."""
        super().__init__()
        _require_glue_task(task)
        self.task = task
        self.bert = _build_bert_backbone(
            checkpoint_dir=checkpoint_dir,
            root_seed=int(root_seed),
        )
        classifier_id = _bind_bert_dropout(self.bert, int(root_seed), int(maximum_batch_size))
        self.classifier_dropout = StepSeededDropout(
            GLUE_TASK_HEAD_DROPOUT,
            int(root_seed),
            classifier_id,
            (int(maximum_batch_size), BERT_WIDTH),
        )
        self.classifier = nn.Linear(BERT_WIDTH, BERT_CLASS_COUNT)
        self._native_state: dict[str, Any] | None = None
        self._capture_linear_sources()
        _initialise_linear(
            self.classifier,
            derive_seed(int(root_seed), "classifier_initialisation"),
        )

    def _capture_linear_sources(self) -> None:
        """Attach state-gated hooks that keep selected-gradient sources on device."""

        def capture(name: str) -> Any:
            """Return the capture result for the supplied inputs."""
            def hook(_module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
                """Return the hook result for the supplied inputs."""
                if self._native_state is not None:
                    wanted = self._native_state.get("selected_linear_sources")
                    if isinstance(wanted, frozenset) and name not in wanted:
                        return
                    self._native_state.setdefault("linear_sources", {})[name] = (
                        inputs[0].detach().contiguous(),
                        output,
                    )

            return hook

        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                module.register_forward_hook(capture(name))

    def forward(self, batch: Mapping[str, torch.Tensor], *, global_step: int | None = None) -> torch.Tensor:
        """Run the BERTGlueModel forward operation for the supplied inputs."""
        if self.training and global_step is None:
            raise CATConfigurationError("BERT training requires an explicit global_step.")
        step = 0 if global_step is None else int(global_step)
        pooled = _bert_explicit_forward(self.bert, batch, step, None, self._native_state)
        classifier_input = self.classifier_dropout(
            pooled,
            global_step=step,
        )
        if self._native_state is not None:
            self._native_state["classifier_input"] = classifier_input.detach().contiguous()
            self._native_state["classifier_output"] = self.classifier(classifier_input)
            return self._native_state["classifier_output"].contiguous()
        return self.classifier(classifier_input).contiguous()


class BERTGlueHoulsbyPEFT(nn.Module):
    """Frozen full BERT base with 24 trainable Houlsby adapters and classifier."""

    def __init__(
        self,
        *,
        task: str = "sst2",
        checkpoint_dir: Path | None = None,
        root_seed: int = 0,
        maximum_batch_size: int = 1,
    ) -> None:
        """Initialise the BERTGlueHoulsbyPEFT from the supplied arguments."""
        super().__init__()
        _require_glue_task(task)
        self.task = task
        self.bert = _build_bert_backbone(
            checkpoint_dir=checkpoint_dir,
            root_seed=int(root_seed),
        )
        for parameter in self.bert.parameters():
            parameter.requires_grad_(False)
        self.adapters = nn.ModuleList(
            HoulsbyAdapter(
                stream_seed=derive_seed(int(root_seed), "adapter_initialisation", index)
            )
            for index in range(HOULSBY_ADAPTER_COUNT)
        )
        classifier_id = _bind_bert_dropout(self.bert, int(root_seed), int(maximum_batch_size))
        self.classifier_dropout = StepSeededDropout(
            GLUE_TASK_HEAD_DROPOUT,
            int(root_seed),
            classifier_id,
            (int(maximum_batch_size), BERT_WIDTH),
        )
        self.classifier = nn.Linear(BERT_WIDTH, BERT_CLASS_COUNT)
        self._native_state: dict[str, Any] | None = None
        _initialise_linear(
            self.classifier,
            derive_seed(int(root_seed), "classifier_initialisation"),
        )

    def forward(self, batch: Mapping[str, torch.Tensor], *, global_step: int | None = None) -> torch.Tensor:
        """Run the BERTGlueHoulsbyPEFT forward operation for the supplied inputs."""
        if self.training and global_step is None:
            raise CATConfigurationError("BERT training requires an explicit global_step.")
        step = 0 if global_step is None else int(global_step)
        state = self._native_state
        if state is not None:
            state["adapter_sources"] = {}
        pooled = _bert_explicit_forward(self.bert, batch, step, self.adapters, state)
        classifier_input = self.classifier_dropout(
            pooled,
            global_step=step,
        )
        if state is not None:
            state["classifier_input"] = classifier_input.detach().contiguous()
            state["classifier_output"] = self.classifier(classifier_input)
            return state["classifier_output"].contiguous()
        return self.classifier(classifier_input).contiguous()


def _extended_attention_mask(attention_mask: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
    """Return the additive BERT attention mask for local encoder calls."""

    mask = attention_mask[:, None, None, :].to(dtype=hidden.dtype, device=hidden.device)
    return (1.0 - mask) * torch.finfo(hidden.dtype).min


def _initialise_adapter(adapter: HoulsbyAdapter, stream_seed: int) -> None:
    """Initialise one adapter with zero up projection and seeded down projection."""

    generator = torch.Generator(device=adapter.down.weight.device)
    generator.manual_seed(int(stream_seed))
    with torch.no_grad():
        torch.nn.init.xavier_uniform_(adapter.down.weight, generator=generator)
        adapter.down.bias.zero_()
        adapter.up.weight.zero_()
        adapter.up.bias.zero_()


def _initialise_linear(layer: nn.Linear, stream_seed: int) -> None:
    """Initialise one trainable GLUE linear layer deterministically."""

    generator = torch.Generator()
    generator.manual_seed(int(stream_seed))
    with torch.no_grad():
        values = torch.rand(
            layer.weight.shape,
            dtype=torch.float32,
            device=layer.weight.device,
            generator=generator,
        )
        layer.weight.copy_(((2.0 * values) - 1.0) / math.sqrt(float(layer.in_features)))
        layer.bias.zero_()


def build_glue_data(config: Any) -> tuple[Any, Any]:
    """Load verified local GLUE JSONL for the configured task."""

    _require_glue_config(config)
    task = str(config.protocol.values["task"])
    root = Path(config.data.root)
    dataset_info = _verify_prepared_glue(root, Path(config.data.prepared_manifest), task=task)
    train_rows = _read_glue_rows(root / f"glue/{task}/train.jsonl")
    validation_rows = _read_glue_rows(root / f"glue/{task}/validation.jsonl")
    for split, rows in (("train", train_rows), ("validation", validation_rows)):
        expected_count = dataset_info["split_counts"][task][split]
        if len(rows) != expected_count:
            raise CATConfigurationError(
                f"Prepared GLUE {task}/{split} has {len(rows)} rows but metadata records {expected_count}."
            )
    train_rows = subset_sequence(
        train_rows,
        subset_indices(
            config.data,
            "train_examples",
            len(train_rows),
            root_seed=int(config.experiment.seed),
            domain=f"glue_{task}_train",
        ),
    )
    validation_rows = subset_sequence(
        validation_rows,
        subset_indices(
            config.data,
            "val_examples",
            len(validation_rows),
            root_seed=int(config.experiment.seed),
            domain=f"glue_{task}_validation",
        ),
    )
    try:
        from torch.utils.data import DataLoader
    except ModuleNotFoundError as exc:
        raise CATConfigurationError("PyTorch DataLoader is required for GLUE.") from exc
    generator = torch.Generator()
    generator.manual_seed(derive_seed(int(config.experiment.seed), "dataloader_order", 0))
    common = {
        "num_workers": config.data.num_workers,
        "pin_memory": config.data.pin_memory,
        "collate_fn": _collate_glue,
    }
    train_loader = _EpochSeededLoader(
        DataLoader(
            _GLUERows(train_rows),
            batch_size=config.data.batch_size,
            shuffle=True,
            drop_last=False,
            generator=generator,
            **common,
        ),
        root_seed=int(config.experiment.seed),
        domain="dataloader_order",
    )
    validation_loader = DataLoader(
        _GLUERows(validation_rows),
        batch_size=config.data.eval_batch_size,
        shuffle=False,
        drop_last=False,
        **common,
    )
    return train_loader, validation_loader




def bert_tensor_selected_backward_values(
    model: nn.Module,
    loss_value: torch.Tensor,
    parameter_pairs: tuple,
    parameter_offsets: tuple,
    *,
    component_ids: tuple = (),
    component_runs: tuple = (),
    forced_runs: tuple = (),
    configured_loss_scale: float = 1.0,
    selection: Any | None = None,
    full_active: bool = False,
    exact_out: torch.Tensor,
    active_indices: torch.Tensor,
    active_count: torch.Tensor,
) -> None:
    """Return the bert tensor selected backward values result for the supplied inputs."""
    parameter_names = _selected_exact_parameter_names(parameter_pairs, parameter_offsets, component_ids, component_runs, forced_runs, selection)
    selected_ids = _selected_unit_ids(selection)
    manual_candidate_names = _bert_manual_candidate_names(selected_ids)
    parameter_names = parameter_names - manual_candidate_names
    parameters = tuple(
        (name, parameter)
        for name, parameter in parameter_pairs
        if parameter.requires_grad and (not parameter_names or name in parameter_names)
    )
    entries = {name: offset for (name, _), offset in zip(parameter_pairs, parameter_offsets, strict=True)}
    first_parameter = next((parameter for _, parameter in parameter_pairs if parameter.requires_grad), None)
    if first_parameter is None:
        raise CATConfigurationError("BERT/GLUE exact acquisition requires trainable parameters.")
    output = exact_out
    positions = torch.arange(active_indices.numel(), device=active_indices.device)
    reciprocal_scale = 1.0 / float(configured_loss_scale)
    gradients_by_name: dict[str, torch.Tensor] = {}
    if selection is not None and (selected_ids or parameters):
        requested_names = tuple(name for name, _ in parameters)
        requested_tensors = [parameter for _, parameter in parameters]
        manual_names = tuple(sorted(_bert_module_names_for_units(selected_ids)))
        if manual_names:
            sources = _linear_sources(model)
            requested_tensors.extend(sources[name][1] for name in manual_names)
        requested_gradients = torch.autograd.grad(
            loss_value * float(configured_loss_scale),
            tuple(requested_tensors),
            retain_graph=False,
            create_graph=False,
            allow_unused=True,
        )
        parameter_count = len(parameters)
        gradients = requested_gradients[:parameter_count]
        gradients_by_name.update(
            {
                name: gradient
                for name, gradient in zip(requested_names, gradients, strict=True)
                if gradient is not None
            }
        )
        if manual_names:
            manual_gradients = requested_gradients[parameter_count:]
            for name, gradient in zip(manual_names, manual_gradients, strict=True):
                if gradient is None:
                    raise RuntimeError(
                        f"BERT/GLUE exact acquisition produced no gradient for captured source {name}."
                    )
                gradients_by_name[name] = gradient
            _write_bert_selected_unit_gradients(
                model,
                entries,
                selected_ids,
                output,
                gradients_by_name=gradients_by_name,
                reciprocal_scale=reciprocal_scale,
            )
    if parameters and selection is None:
        for _, parameter in parameters:
            parameter.grad = None
        (loss_value * float(configured_loss_scale)).backward()
        gradients = tuple(parameter.grad for _, parameter in parameters)
        gradients_by_name.update(
            {
                name: gradient
                for (name, _), gradient in zip(parameters, gradients, strict=True)
                if gradient is not None
            }
        )
    for name, parameter in parameters:
        gradient = gradients_by_name.get(name)
        del parameter
        if gradient is None:
            continue
        entry = entries[name]
        values = gradient.detach().reshape(-1).to(dtype=torch.float32)
        if reciprocal_scale != 1.0:
            values = values * reciprocal_scale
        _require_finite_gradient(values)
        if full_active:
            output[int(entry[0]):int(entry[1])].copy_(values)
            continue
        mask = (
            (positions < active_count)
            & (active_indices >= int(entry[0]))
            & (active_indices < int(entry[1]))
        )
        output.masked_scatter_(mask, values.index_select(0, (active_indices[mask] - int(entry[0])).to(torch.int64)))


def houlsby_rank16_selected_backward_values(
    model: nn.Module,
    loss_value: torch.Tensor,
    parameter_pairs: tuple,
    parameter_offsets: tuple,
    *,
    component_ids: tuple = (),
    component_runs: tuple = (),
    forced_runs: tuple = (),
    configured_loss_scale: float = 1.0,
    selection: Any | None = None,
    full_active: bool = False,
    exact_out: torch.Tensor,
    active_indices: torch.Tensor,
    active_count: torch.Tensor,
) -> None:
    """Return the houlsby rank16 selected backward values result for the supplied inputs."""
    if not isinstance(model, BERTGlueHoulsbyPEFT):
        raise CATConfigurationError("Houlsby selected-gradient acquisition requires PEFT model.")
    selected_ids = _selected_unit_ids(selection)
    parameter_names = _selected_exact_parameter_names(parameter_pairs, parameter_offsets, component_ids, component_runs, forced_runs, selection)
    manual_candidate_names = _houlsby_manual_candidate_names(selected_ids)
    parameter_names = parameter_names - manual_candidate_names
    parameters = tuple(
        (name, parameter)
        for name, parameter in parameter_pairs
        if parameter.requires_grad and (not parameter_names or name in parameter_names)
    )
    first_parameter = next((parameter for _, parameter in parameter_pairs if parameter.requires_grad), None)
    if first_parameter is None:
        raise CATConfigurationError("Houlsby exact acquisition requires trainable parameters.")
    entries = {name: offset for (name, _), offset in zip(parameter_pairs, parameter_offsets, strict=True)}
    output = exact_out
    positions = torch.arange(active_indices.numel(), device=active_indices.device)
    reciprocal_scale = 1.0 / float(configured_loss_scale)
    if selected_ids:
        _write_houlsby_selected_unit_gradients(
            model,
            loss_value,
            entries,
            selected_ids,
            output,
            reciprocal_scale=reciprocal_scale,
        )
    if parameters:
        if selection is None:
            for _, parameter in parameters:
                parameter.grad = None
            (loss_value * float(configured_loss_scale)).backward()
            gradients = tuple(parameter.grad for _, parameter in parameters)
        else:
            gradients = torch.autograd.grad(
                loss_value * float(configured_loss_scale),
                tuple(parameter for _, parameter in parameters),
                retain_graph=bool(selected_ids),
                create_graph=False,
                allow_unused=True,
            )
        for (name, parameter), gradient in zip(parameters, gradients, strict=True):
            del parameter
            if gradient is None:
                continue
            entry = entries[name]
            values = gradient.detach().reshape(-1).to(dtype=torch.float32)
            if reciprocal_scale != 1.0:
                values = values * reciprocal_scale
            _require_finite_gradient(values)
            if full_active:
                entry = entries[name]
                output[int(entry[0]):int(entry[1])].copy_(values)
                continue
            mask = (
                (positions < active_count)
                & (active_indices >= int(entry[0]))
                & (active_indices < int(entry[1]))
            )
            output.masked_scatter_(mask, values.index_select(0, (active_indices[mask] - int(entry[0])).to(torch.int64)))


def _selected_unit_ids(selection: Any | None) -> frozenset[str]:
    """Return selected aggregate IDs from a CAT selection."""

    if selection is None:
        return frozenset()
    diagnostics = getattr(selection, "diagnostics", None)
    return frozenset(getattr(diagnostics, "selected_unit_ids", ()) or ())


def _bert_manual_candidate_names(selected_ids: frozenset[str]) -> frozenset[str]:
    """Return full BERT parameter names computed by selected-unit formulas."""

    names: set[str] = set()
    for unit_id in selected_ids:
        parts = unit_id.split(":")
        if len(parts) != 4 or parts[0] != "layer":
            continue
        layer = int(parts[1])
        if parts[2] == "attention_head":
            prefix = f"bert.encoder.layer.{layer}.attention"
            for name in ("query", "key", "value"):
                names.add(f"{prefix}.self.{name}.weight")
                names.add(f"{prefix}.self.{name}.bias")
            names.add(f"{prefix}.output.dense.weight")
        elif parts[2] == "ffn_block":
            prefix = f"bert.encoder.layer.{layer}"
            names.add(f"{prefix}.intermediate.dense.weight")
            names.add(f"{prefix}.intermediate.dense.bias")
            names.add(f"{prefix}.output.dense.weight")
    return frozenset(names)


def _houlsby_manual_candidate_names(selected_ids: frozenset[str]) -> frozenset[str]:
    """Return Houlsby parameter names computed by selected-unit formulas."""

    names: set[str] = set()
    for unit_id in selected_ids:
        parts = unit_id.split(":")
        if len(parts) != 4 or parts[0] != "adapter":
            continue
        prefix = f"adapters.{int(parts[1])}"
        names.add(f"{prefix}.down.weight")
        names.add(f"{prefix}.down.bias")
        names.add(f"{prefix}.up.weight")
    return frozenset(names)


def _require_finite_gradient(values: torch.Tensor) -> None:
    """Fail loudly when selected exact-gradient acquisition produces invalid values."""

    if not bool(torch.isfinite(values).all()):
        raise FloatingPointError("BERT/GLUE exact-gradient acquisition produced non-finite values.")


def _linear_sources(model: nn.Module) -> Mapping[str, tuple[torch.Tensor, torch.Tensor]]:
    """Return captured linear inputs and outputs for selected-gradient formulas."""

    state = getattr(model, "_native_state", None)
    if not isinstance(state, Mapping):
        raise CATConfigurationError("BERT/GLUE selected-gradient acquisition requires captured forward state.")
    sources = state.get("linear_sources", {})
    if not isinstance(sources, Mapping):
        raise CATConfigurationError("BERT/GLUE selected-gradient acquisition lacks linear sources.")
    return sources


def _write_linear_rows(
    output: torch.Tensor,
    entries: Mapping[str, Any],
    name: str,
    source_input: torch.Tensor,
    source_output_gradient: torch.Tensor,
    row_start: int,
    row_stop: int,
) -> None:
    """Write selected output-row weight and bias gradients for one Linear module."""

    input_2d = source_input.reshape(-1, source_input.shape[-1]).to(dtype=torch.float32)
    gradient_2d = source_output_gradient.reshape(-1, source_output_gradient.shape[-1]).to(dtype=torch.float32)
    selected = gradient_2d[:, row_start:row_stop]
    weight_values = selected.transpose(0, 1).matmul(input_2d).reshape(-1)
    bias_values = selected.sum(dim=0).reshape(-1)
    _require_finite_gradient(weight_values)
    _require_finite_gradient(bias_values)
    weight = entries[f"{name}.weight"]
    bias = entries[f"{name}.bias"]
    output[
        int(weight[0]) + row_start * source_input.shape[-1]:
        int(weight[0]) + row_stop * source_input.shape[-1]
    ].copy_(weight_values)
    output[int(bias[0]) + row_start: int(bias[0]) + row_stop].copy_(bias_values)


def _write_linear_columns(
    output: torch.Tensor,
    entries: Mapping[str, Any],
    name: str,
    source_input: torch.Tensor,
    source_output_gradient: torch.Tensor,
    column_start: int,
    column_stop: int,
) -> None:
    """Write selected input-column weight gradients for one Linear module."""

    input_2d = source_input.reshape(-1, source_input.shape[-1]).to(dtype=torch.float32)
    gradient_2d = source_output_gradient.reshape(-1, source_output_gradient.shape[-1]).to(dtype=torch.float32)
    selected_input = input_2d[:, column_start:column_stop]
    values = gradient_2d.transpose(0, 1).matmul(selected_input)
    _require_finite_gradient(values.reshape(-1))
    weight = entries[f"{name}.weight"]
    width = int(source_input.shape[-1])
    for row in range(values.shape[0]):
        start = int(weight[0]) + row * width + column_start
        output[start: start + column_stop - column_start].copy_(values[row])


def _write_bert_selected_unit_gradients(
    model: nn.Module,
    entries: Mapping[str, Any],
    selected_ids: frozenset[str],
    output: torch.Tensor,
    *,
    gradients_by_name: Mapping[str, torch.Tensor],
    reciprocal_scale: float,
) -> None:
    """Write selected full-BERT attention-head and FFN-block gradients."""

    sources = _linear_sources(model)
    gradient_by_name = {
        name: gradients_by_name[name].detach() * float(reciprocal_scale)
        for name in sorted(_bert_module_names_for_units(selected_ids))
    }
    for unit_id in sorted(selected_ids):
        parts = unit_id.split(":")
        if len(parts) != 4 or parts[0] != "layer":
            continue
        layer = int(parts[1])
        ordinal = int(parts[3])
        if parts[2] == "attention_head":
            start = ordinal * BERT_HEAD_WIDTH
            stop = start + BERT_HEAD_WIDTH
            prefix = f"bert.encoder.layer.{layer}.attention"
            for suffix in ("query", "key", "value"):
                name = f"{prefix}.self.{suffix}"
                source_input, _ = sources[name]
                _write_linear_rows(output, entries, name, source_input, gradient_by_name[name], start, stop)
            name = f"{prefix}.output.dense"
            source_input, _ = sources[name]
            _write_linear_columns(output, entries, name, source_input, gradient_by_name[name], start, stop)
        elif parts[2] == "ffn_block":
            start = ordinal * 64
            stop = start + 64
            prefix = f"bert.encoder.layer.{layer}"
            name = f"{prefix}.intermediate.dense"
            source_input, _ = sources[name]
            _write_linear_rows(output, entries, name, source_input, gradient_by_name[name], start, stop)
            name = f"{prefix}.output.dense"
            source_input, _ = sources[name]
            _write_linear_columns(output, entries, name, source_input, gradient_by_name[name], start, stop)


def _bert_module_names_for_units(selected_ids: frozenset[str]) -> frozenset[str]:
    """Return BERT Linear module names needed for selected unit gradients."""

    names: set[str] = set()
    for unit_id in selected_ids:
        parts = unit_id.split(":")
        if len(parts) != 4 or parts[0] != "layer":
            continue
        layer = int(parts[1])
        if parts[2] == "attention_head":
            prefix = f"bert.encoder.layer.{layer}.attention"
            names.update(
                {
                    f"{prefix}.self.query",
                    f"{prefix}.self.key",
                    f"{prefix}.self.value",
                    f"{prefix}.output.dense",
                }
            )
        elif parts[2] == "ffn_block":
            prefix = f"bert.encoder.layer.{layer}"
            names.update({f"{prefix}.intermediate.dense", f"{prefix}.output.dense"})
    return frozenset(names)


def _write_houlsby_selected_unit_gradients(
    model: BERTGlueHoulsbyPEFT,
    loss_value: torch.Tensor,
    entries: Mapping[str, Any],
    selected_ids: frozenset[str],
    output: torch.Tensor,
    *,
    reciprocal_scale: float,
) -> None:
    """Write selected Houlsby rank-block gradients from adapter sources."""

    state = model._native_state
    if state is None or not isinstance(state.get("adapter_sources"), Mapping):
        raise CATConfigurationError("Houlsby selected-gradient acquisition requires adapter sources.")
    sources = state["adapter_sources"]
    needed = sorted(_houlsby_module_names_for_units(selected_ids))
    source_pairs = tuple(sources[name] for name in needed)
    gradients = torch.autograd.grad(
        loss_value,
        tuple(pair[1] for pair in source_pairs),
        retain_graph=True,
        create_graph=False,
        allow_unused=False,
    )
    gradient_by_name = {
        name: gradient.detach() * float(reciprocal_scale)
        for name, gradient in zip(needed, gradients, strict=True)
    }
    for unit_id in sorted(selected_ids):
        parts = unit_id.split(":")
        if len(parts) != 4 or parts[0] != "adapter":
            continue
        adapter = int(parts[1])
        block = int(parts[3])
        start = block * HOULSBY_ADAPTER_BLOCK
        stop = start + HOULSBY_ADAPTER_BLOCK
        name = f"adapters.{adapter}.down"
        source_input, _ = sources[name]
        _write_linear_rows(output, entries, name, source_input, gradient_by_name[name], start, stop)
        name = f"adapters.{adapter}.up"
        source_input, _ = sources[name]
        _write_linear_columns(output, entries, name, source_input, gradient_by_name[name], start, stop)


def _houlsby_module_names_for_units(selected_ids: frozenset[str]) -> frozenset[str]:
    """Return Houlsby Linear module names needed for selected rank blocks."""

    names: set[str] = set()
    for unit_id in selected_ids:
        parts = unit_id.split(":")
        if len(parts) == 4 and parts[0] == "adapter":
            prefix = f"adapters.{int(parts[1])}"
            names.update({f"{prefix}.down", f"{prefix}.up"})
    return frozenset(names)


def _selected_exact_parameter_names(parameter_pairs: tuple, parameter_offsets: tuple,
                                    component_ids: tuple, component_runs: tuple,
                                    forced_runs: tuple, selection: Any | None) -> frozenset[str]:
    """Find selected parameter owners using the constructor's retained ranges."""
    if selection is None:
        return frozenset()
    selected_ids = _selected_unit_ids(selection)
    selected_runs = list(forced_runs)
    for unit_id, runs in zip(component_ids, component_runs, strict=True):
        if unit_id in selected_ids:
            selected_runs.extend(runs)
    if not selected_runs:
        raise CATConfigurationError("BERT/GLUE exact acquisition has no selected component ranges")
    names = frozenset(name for (name, _), (low, high) in zip(parameter_pairs, parameter_offsets, strict=True)
                      if any(start < high and low < stop for start, stop, _ in selected_runs))
    if not names:
        raise CATConfigurationError("BERT/GLUE exact acquisition has no selected trainable parameters")
    return names


def _poison_counted_dormant_exact_source(exact_sources: torch.Tensor, selection: Any) -> torch.Tensor:
    """Replace counted dormant exact-source slots with NaN without reading CUDA counts."""

    dormant_indices = getattr(selection, "dormant_indices", None)
    diagnostics = getattr(selection, "diagnostics", None)
    dormant_count = getattr(diagnostics, "dormant_count_device", None)
    if not isinstance(dormant_indices, torch.Tensor) or not isinstance(dormant_count, torch.Tensor):
        raise CATConfigurationError("GLUE CAT exact source poisoning requires selector device buffers.")
    positions = torch.arange(
        dormant_indices.numel(),
        dtype=dormant_count.dtype,
        device=dormant_indices.device,
    )
    dormant_prefix = dormant_indices.masked_select(positions < dormant_count)
    exact_sources.index_fill_(0, dormant_prefix, float("nan"))
    return exact_sources


def adapter_native_selected_backward_values(
    *,
    model: BERTGlueHoulsbyPEFT,
    loss_value: torch.Tensor,
    parameter_pairs: tuple,
    parameter_offsets: tuple,
    active_indices: torch.Tensor,
    active_count: torch.Tensor,
    fatal_selector_status: torch.Tensor,
    fatal_estimator_status: torch.Tensor,
    values: torch.Tensor,
    configured_loss_scale: float = 1.0,
) -> torch.Tensor:
    """Populate selected adapter and classifier gradients with registered linear ops."""

    state = model._native_state
    if state is None:
        raise CATConfigurationError("Adapter native exact acquisition requires captured forward state.")
    values.fill_(float("nan"))
    sources: dict[str, tuple[torch.Tensor, torch.Tensor]] = {
        "classifier": (state["classifier_input"], state["classifier_output"]),
        **state["adapter_sources"],
    }
    gradients = torch.autograd.grad(
        loss_value * float(configured_loss_scale),
        tuple(output for _, output in sources.values()),
        retain_graph=False,
        create_graph=False,
        allow_unused=False,
    )
    reciprocal_scale = 1.0 / float(configured_loss_scale)
    span_by_name = {name: offset for (name, _), offset in zip(parameter_pairs, parameter_offsets, strict=True)}
    module_by_name: dict[str, nn.Linear] = {"classifier": model.classifier}
    for adapter_index, adapter in enumerate(model.adapters):
        module_by_name[f"adapters.{adapter_index}.down"] = adapter.down
        module_by_name[f"adapters.{adapter_index}.up"] = adapter.up
    for (name, (source_input, _)), gradient in zip(sources.items(), gradients, strict=True):
        layer = module_by_name[name]
        weight = span_by_name[f"{name}.weight"]
        bias = span_by_name[f"{name}.bias"]
        input_2d = source_input.reshape(-1, layer.in_features).contiguous()
        gradient_2d = (gradient * reciprocal_scale).reshape(-1, layer.out_features).contiguous()
        torch.ops.CAT.linear_selected_backward_values(
            input_2d,
            gradient_2d,
            active_indices,
            active_count,
            int(values.numel()),
            int(weight[0]),
            int(bias[0]),
            layer.out_features,
            layer.in_features,
            True,
            fatal_selector_status,
            fatal_estimator_status,
            values,
        )
    return values


def build_bert_glue_workload(config: Any, *, recorder_factory: Any | None = None) -> Workload:
    """Build bert glue workload from the supplied configuration."""
    _require_glue_config(config, expected_protocol="bert_glue_full")
    maximum_batch_size = max(config.data.batch_size, config.data.eval_batch_size)
    return _build_workload(
        config,
        lambda: BERTGlueModel(
            task=str(config.protocol.values["task"]),
            checkpoint_dir=_glue_checkpoint_dir(config),
            root_seed=int(config.experiment.seed),
            maximum_batch_size=maximum_batch_size,
        ),
        recorder_factory=recorder_factory,
    )


def build_houlsby_peft_workload(config: Any, *, recorder_factory: Any | None = None) -> Workload:
    """Build houlsby peft workload from the supplied configuration."""
    _require_glue_config(config, expected_protocol="bert_glue_houlsby_peft")
    maximum_batch_size = max(config.data.batch_size, config.data.eval_batch_size)
    return _build_workload(
        config,
        lambda: BERTGlueHoulsbyPEFT(
            task=str(config.protocol.values["task"]),
            checkpoint_dir=_glue_checkpoint_dir(config),
            root_seed=int(config.experiment.seed),
            maximum_batch_size=maximum_batch_size,
        ),
        recorder_factory=recorder_factory,
    )


def _build_workload(
        config: Any,
        model_factory: Any,
        *,
        recorder_factory: Any | None = None,
        ) -> Workload:
    """Implement the build workload operation for the supplied inputs."""
    require_cuda_config(config, "BERT/GLUE")
    seed_process(config)
    train_loader, evaluation_loader = build_glue_data(config)
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        model = model_factory().cuda()
    model.train()
    geometry = (
        None
        if config.cat is not None
        else _baseline_geometry(model, config, model_name=model.__class__.__name__)
    )
    parameter_pairs = tuple((name, parameter) for name, parameter in model.named_parameters()
                            if parameter.requires_grad) if geometry is not None else ()
    parameter_offsets = tuple((entry.offset_start, entry.offset_end) for entry in geometry.entries
                              if entry.requires_grad) if geometry is not None else ()
    component_ids, component_runs, forced_runs = (), (), ()

    def bind_coordinates(pairs: tuple, offsets: tuple, ids: tuple, families: tuple,
                         runs: tuple, forced: tuple) -> None:
        """Retain constructor-owned acquisition coordinates without a second map."""
        nonlocal parameter_pairs, parameter_offsets, component_ids, component_runs, forced_runs
        parameter_pairs, parameter_offsets = pairs, offsets
        component_ids, component_runs, forced_runs = ids, runs, forced

    route_id = f"{config.use_case.protocol_id}__{'cat' if config.cat is not None else config.control.kind}"
    total_steps = planned_steps(config, train_loader)
    schedule = _glue_checkpoint_schedule(
        config,
        steps_per_epoch=len(train_loader),
        planned_step_count=total_steps,
    )
    _event_capacity = resolve_ordinary_event_capacity(config, total_steps, schedule)
    ensure_lowrank_extension_loaded()
    require_registered_ops(("seeded_dropout_backward_out", "seeded_dropout_out"))
    cat_enabled = config.cat is not None
    native_cat = config.cat is not None and config.cat.compute_level == "cpp_kernel"
    if cat_enabled:
        if config.cat.closure != "gradient":
            raise CATConfigurationError("BERT/GLUE CAT supports closure='gradient' only.")
        if native_cat:
            raise CATConfigurationError("BERT/GLUE supports tensor CAT routes only.")
    optimizer = None
    options = None
    optimizer_spans = ()
    membership = ()
    if not cat_enabled:
        options = optimizer_options(config)
        optimizer, _, optimizer_spans = build_dense_optimiser(model, geometry, config, options)
        membership, _ = decay_parameter_projection(geometry, str(options.weight_decay_scope))
    name_prefix = config.use_case.name

    def data_to_device(batch: Mapping[str, torch.Tensor], *, step: int) -> dict[str, torch.Tensor]:
        """Return the data to device result for the supplied inputs."""
        del step
        return {
            key: value.to(device="cuda", dtype=torch.int64, non_blocking=True)
            for key, value in batch.items()
        }

    def forward(selection: Any, batch: Mapping[str, torch.Tensor], *, step: int) -> torch.Tensor:
        """Run the module forward operation for the supplied inputs."""
        if not cat_enabled:
            if optimizer is None:
                raise CATConfigurationError("GLUE non-CAT forward requires an optimiser.")
            validate_parameter_bindings(optimizer.cat_parameter_bindings)
        model._native_state = None
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=False)
        with autocast_context(config):
            return model(batch, global_step=step)

    def loss(prediction: torch.Tensor, batch: Mapping[str, torch.Tensor], *, step: int) -> torch.Tensor:
        """Return the loss result for the supplied inputs."""
        del step
        return nn.functional.cross_entropy(prediction.float(), batch["labels"])

    def acquire_exact(
        selection: Any,
        loss_value: torch.Tensor,
        *,
        exact_out: torch.Tensor | None = None,
        step: int,
    ) -> Any:
        """Return the acquire exact result for the supplied inputs."""
        del step
        if not cat_enabled:
            if optimizer is None:
                raise CATConfigurationError("GLUE non-CAT acquisition requires an optimiser.")
            validate_parameter_bindings(optimizer.cat_parameter_bindings)
            loss_value.backward()
            return tuple(span.parameter.grad for span in optimizer_spans)
        if exact_out is None:
            raise CATConfigurationError("GLUE CAT acquisition requires its compact exact output.")
        if native_cat:
            raise CATConfigurationError("BERT/GLUE native CAT routes are unsupported.")
        active_indices = (
            selection.active_indices
            if cat_enabled and selection is not None
            else torch.arange(parameter_offsets[-1][1], dtype=torch.int64, device=loss_value.device)
        )
        active_count = (
            selection.diagnostics.active_count_device
            if cat_enabled and selection is not None
            else torch.tensor(parameter_offsets[-1][1], dtype=torch.int64, device=loss_value.device)
        )
        if isinstance(model, BERTGlueHoulsbyPEFT):
            houlsby_rank16_selected_backward_values(
                model,
                loss_value,
                parameter_pairs,
                parameter_offsets,
                component_ids=component_ids,
                component_runs=component_runs,
                forced_runs=forced_runs,
                configured_loss_scale=loss_scale(config),
                selection=selection if cat_enabled else None,
                exact_out=exact_out,
                active_indices=active_indices,
                active_count=active_count,
            )
        else:
            bert_tensor_selected_backward_values(
                model,
                loss_value,
                parameter_pairs,
                parameter_offsets,
                component_ids=component_ids,
                component_runs=component_runs,
                forced_runs=forced_runs,
                configured_loss_scale=loss_scale(config),
                selection=selection if cat_enabled else None,
                exact_out=exact_out,
                active_indices=active_indices,
                active_count=active_count,
            )

    def cat_forward(
        batch: Mapping[str, torch.Tensor],
        *,
        active_indices: torch.Tensor,
        active_count: torch.Tensor,
        step: int,
    ) -> None:
        """Run the GLUE forward callback with CAT-owned selection inputs."""

        del active_indices, active_count
        model._native_state = None
        with autocast_context(config):
            return model(batch, global_step=step)

    def cat_exact(
        loss_value: torch.Tensor,
        *,
        active_indices: torch.Tensor,
        active_count: torch.Tensor,
        exact_out: torch.Tensor,
        step: int,
    ) -> None:
        """Write GLUE exact values into the setup-owned compact output."""

        if native_cat:
            raise CATConfigurationError("BERT/GLUE native CAT routes are unsupported.")
        selector = cat_setup.get("cat_selector")
        if selector is None:
            raise CATConfigurationError("BERT/GLUE CAT selector was not bound during setup.")
        full_active = selector.selection_is_full_active(step)
        if type(full_active) is not bool:
            raise CATConfigurationError("BERT/GLUE CAT full-active decision must be boolean.")
        if isinstance(model, BERTGlueHoulsbyPEFT):
            houlsby_rank16_selected_backward_values(
                model,
                loss_value,
                parameter_pairs,
                parameter_offsets,
                component_ids=component_ids,
                component_runs=component_runs,
                forced_runs=forced_runs,
                configured_loss_scale=loss_scale(config),
                full_active=full_active,
                exact_out=exact_out,
                active_indices=active_indices,
                active_count=active_count,
            )
        else:
            bert_tensor_selected_backward_values(
                model,
                loss_value,
                parameter_pairs,
                parameter_offsets,
                component_ids=component_ids,
                component_runs=component_runs,
                forced_runs=forced_runs,
                configured_loss_scale=loss_scale(config),
                full_active=full_active,
                exact_out=exact_out,
                active_indices=active_indices,
                active_count=active_count,
            )

    def prepare_optimizer_state(selection: Any, exact_active: torch.Tensor, estimate: Any, *, step: int) -> None:
        """Return the prepare optimizer state result for the supplied inputs."""
        del selection, exact_active, estimate
        if cat_enabled:
            raise CATConfigurationError("GLUE CAT optimiser preparation is owned by CATStep.")
        if optimizer is None or options is None:
            raise CATConfigurationError("GLUE non-CAT optimiser preparation requires setup state.")
        validate_parameter_bindings(optimizer.cat_parameter_bindings)
        if float(options.grad_clip_norm) > 0.0:
            partial_norms = optimizer.cat_partial_norms
            total_norm = optimizer.cat_total_norm
            clip_scale = optimizer.cat_clip_scale
            finite_flag = optimizer.cat_finite_flag
            for index, span in enumerate(optimizer_spans):
                torch.linalg.vector_norm(span.parameter.grad, ord=2, dtype=torch.float64, out=partial_norms[index])
            torch.linalg.vector_norm(partial_norms, ord=2, dtype=torch.float64, out=total_norm)
            torch.lt(total_norm, float("inf"), out=finite_flag)
            torch._assert_async(finite_flag)
            total_norm.add_(1.0e-12)
            torch.reciprocal(total_norm, out=clip_scale)
            clip_scale.mul_(float(options.grad_clip_norm))
            clip_scale.clamp_(max=1.0)
            torch.lt(clip_scale, float("inf"), out=finite_flag)
            torch._assert_async(finite_flag)
            for span in optimizer_spans:
                span.parameter.grad.mul_(clip_scale.to(dtype=span.parameter.grad.dtype))
        rate = resolve_learning_rate(options, completed_optimizer_steps=int(step), planned_optimizer_steps=total_steps)
        for group in optimizer.param_groups:
            group["lr"] = rate

    def apply_update(selection: Any, exact_active: torch.Tensor, estimate: Any, *, step: int) -> _StepResult:
        """Apply update to the supplied state."""
        if not cat_enabled:
            assert optimizer is not None and options is not None
            validate_parameter_bindings(optimizer.cat_parameter_bindings)
            optimizer.step()
            active_count = sum(span.count for span in optimizer_spans)
            decayed = sum(span.count for span, member in zip(optimizer_spans, membership, strict=True) if member)
            clipping = float(options.grad_clip_norm) > 0.0
            return _StepResult(successful_commit=True, flop_facts={
                "coupled_active_coordinates": decayed if options.weight_decay_mode == "coupled" else 0,
                "coupled_dormant_coordinates": 0,
                "decoupled_coordinates": decayed if options.weight_decay_mode == "decoupled" else 0,
                "physical_norm_flops": 2 * active_count + 2 * len(optimizer_spans) if clipping else 0,
            })
        raise CATConfigurationError("GLUE CAT updates are owned by CATStep.")

    def evaluator() -> Mapping[str, float]:
        """Return the evaluator result for the supplied inputs."""
        return _evaluate(
            model,
            evaluation_loader,
            int(config.training.validation_max_batches),
            task=str(config.protocol.values["task"]),
        )

    cat_setup: dict[str, Any] = {}
    cat_step = (
        build_public_cat_step(
            config=config,
            model=model,
            forward_fn=cat_forward,
            loss_fn=loss,
            exact_fn=cat_exact,
            planned_steps=total_steps,
            bind_coordinate_data=bind_coordinates,
            recorder_factory=recorder_factory,
            setup_bindings=cat_setup,
        )
        if cat_enabled
        else None
    )
    return Workload(
        model=model,
        train_loader=train_loader,
        evaluation_loader=evaluation_loader,
        data_to_device=data_to_device,
        forward=forward,
        loss=loss,
        acquire_exact=acquire_exact,
        prepare_optimizer_state=prepare_optimizer_state,
        apply_update=apply_update,
        evaluator=evaluator,
        evaluate_after_training_range=_glue_checkpoint_evaluator(
            config=config,
            model=model,
            evaluation_loader=evaluation_loader,
            schedule=schedule,
        ),
        step_flops=partial(
            _glue_flop_provider,
            config=config,
            runtime=(cat_step if cat_enabled else None),
            coordinate_count=parameter_offsets[-1][1],
            trainable_count=sum(parameter.numel() for _, parameter in parameter_pairs),
            component_ids=component_ids,
            peft=(isinstance(model, BERTGlueHoulsbyPEFT) if cat_enabled
                  else config.use_case.protocol_id == "bert_glue_houlsby_peft"),
            planned_optimizer_steps=total_steps,
        ),
        snapshot_after_steps=schedule,
        cat_step=cat_step,
        cat_recorder=cat_setup.get("cat_recorder"),
        optimiser=optimizer,
        _model_provenance=(
            _model_applier_provenance(
                model,
                cat_setup.get("cat_optimiser"))
            if cat_step is not None
            else _model_pinned_provenance(model, optimizer, optimizer_spans, options, membership)
        ),
        snapshot_writer=scientific_snapshot_writer(
            config=config,
            model=model,
            runtime_getter=lambda: cat_step,
            planned_optimizer_steps=total_steps,
            name_prefix=name_prefix,
            evaluation_role_prefix=f"{name_prefix}_checkpoint",
        ),
        metadata={
            "route_id": route_id,
            "reference_compute": (
                "torch_selected_autograd_pack" if cat_enabled else "torch_dense_autograd"
            ),
            "dataset_id": GLUE_DATASET,
            "dataset_revision": GLUE_REVISION,
            "task": config.protocol.values["task"],
        },
    )


def _glue_checkpoint_dir(config: Any) -> Path:
    """Return the local prepared BERT checkpoint directory for real GLUE runs."""

    return Path(config.data.root) / "glue" / "bert-base-uncased"


class _EpochSeededLoader:
    """Represent EpochSeededLoader state and behaviour."""
    def __init__(self, loader: Any, *, root_seed: int, domain: str) -> None:
        """Initialise the _EpochSeededLoader from the supplied arguments."""
        self.loader = loader
        self.root_seed = int(root_seed)
        self.domain = str(domain)
        self.epoch = 0

    def __iter__(self) -> Any:
        """Implement the iter   operation for the supplied inputs."""
        generator = getattr(self.loader, "generator", None)
        if generator is None:
            raise CATConfigurationError("Epoch-seeded loader requires a DataLoader generator.")
        generator.manual_seed(derive_seed(self.root_seed, self.domain, self.epoch))
        self.epoch += 1
        return iter(self.loader)

    def __len__(self) -> int:
        """Implement the len   operation for the supplied inputs."""
        return len(self.loader)

    def __getattr__(self, name: str) -> Any:
        """Implement the getattr   operation for the supplied inputs."""
        return getattr(self.loader, name)


class _GLUERows(Sequence[dict[str, Any]]):
    """Represent GLUERows state and behaviour."""
    def __init__(self, rows: Sequence[dict[str, Any]]) -> None:
        """Initialise the _GLUERows from the supplied arguments."""
        self.rows = tuple(rows)

    def __len__(self) -> int:
        """Implement the len   operation for the supplied inputs."""
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Implement the getitem   operation for the supplied inputs."""
        return self.rows[index]


def _collate_glue(rows: Sequence[Mapping[str, Any]]) -> dict[str, torch.Tensor]:
    """Implement the collate glue operation for the supplied inputs."""
    return {
        key: torch.tensor([row[key] for row in rows], dtype=torch.int64)
        for key in ("input_ids", "token_type_ids", "attention_mask", "labels", "example_ids")
    }


def _read_glue_rows(path: Path) -> list[dict[str, Any]]:
    """Implement the read glue rows operation for the supplied inputs."""
    if not path.is_file():
        raise FileNotFoundError(f"Prepared GLUE split is missing: {path.as_posix()}.")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise CATConfigurationError(f"Invalid GLUE JSONL at {path}:{line_number}.") from exc
            if not isinstance(raw, Mapping):
                raise CATConfigurationError(f"Prepared GLUE row must be a mapping at {path}:{line_number}.")
            for field, maximum in (("input_ids", BERT_VOCABULARY_SIZE - 1),
                                   ("token_type_ids", 1), ("attention_mask", 1)):
                if field not in raw:
                    raise CATConfigurationError(
                        f"Prepared GLUE row is missing tokenised field {field!r} at {path}:{line_number}."
                    )
                values = raw[field]
                if (not isinstance(values, list) or len(values) != BERT_SEQUENCE_LENGTH
                        or any(type(value) is not int or value < 0 or value > maximum for value in values)):
                    raise CATConfigurationError(f"Invalid prepared GLUE {field} at {path}:{line_number}.")
            for field, maximum in (("label", 1), ("idx", 2**63 - 1)):
                value = raw.get(field)
                if type(value) is not int or value < 0 or value > maximum:
                    raise CATConfigurationError(f"Invalid prepared GLUE {field} at {path}:{line_number}.")
            rows.append(
                {
                    "input_ids": raw["input_ids"],
                    "token_type_ids": raw["token_type_ids"],
                    "attention_mask": raw["attention_mask"],
                    "labels": raw["label"],
                    "example_ids": raw["idx"],
                }
            )
    return rows


def _verify_prepared_glue(root: Path, manifest: Path, *, task: str) -> Mapping[str, Any]:
    """Implement the verify prepared glue operation for the supplied inputs."""
    if not manifest.is_file():
        raise FileNotFoundError(f"Prepared-data manifest is required at {manifest.as_posix()}.")
    _require_glue_task(task)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    entries = payload.get("datasets")
    if payload.get("format_version") != "cat_prepared_data_v1" or not isinstance(entries, list):
        raise CATConfigurationError("Prepared-data manifest has an invalid format.")
    entry = next((item for item in entries if item.get("name") == "glue"), None)
    if not isinstance(entry, Mapping):
        raise CATConfigurationError("Prepared-data manifest does not contain GLUE.")
    required = set(GLUE_PREPARED_REQUIRED_FILES)
    hashes = entry.get("sha256")
    if not isinstance(hashes, Mapping) or not required <= set(hashes):
        raise CATConfigurationError("GLUE manifest entry is missing required file digests.")
    for relative in sorted(required):
        path = root / relative
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != hashes[relative]:
            raise CATConfigurationError(f"Prepared GLUE file failed SHA-256 verification: {relative}.")
    dataset_info = json.loads((root / "glue/dataset_info.json").read_text(encoding="utf-8"))
    if (not isinstance(dataset_info, Mapping) or dataset_info.get("dataset") != GLUE_DATASET
            or dataset_info.get("dataset_revision") != GLUE_REVISION):
        raise CATConfigurationError("Prepared GLUE metadata does not match the pinned dataset revision.")
    tasks = dataset_info.get("tasks")
    if not isinstance(tasks, list) or task not in tasks:
        raise CATConfigurationError(f"Prepared GLUE metadata does not contain task {task!r}.")
    counts = dataset_info.get("split_counts")
    task_counts = counts.get(task) if isinstance(counts, Mapping) else None
    if not isinstance(task_counts, Mapping) or any(
            type(task_counts.get(split)) is not int or task_counts[split] <= 0 for split in ("train", "validation")):
        raise CATConfigurationError(f"Prepared GLUE metadata has invalid split counts for {task}.")
    tokenizer_info = json.loads((root / "glue/bert-base-uncased-tokenizer.json").read_text(encoding="utf-8"))
    expected = {"checkpoint": GLUE_BERT_CHECKPOINT, "tokenizer": GLUE_BERT_CHECKPOINT,
                "checkpoint_revision": GLUE_BERT_REVISION, "vocab_size": BERT_VOCABULARY_SIZE}
    if not isinstance(tokenizer_info, Mapping):
        raise CATConfigurationError("Prepared GLUE tokenizer metadata must be a mapping.")
    for field, value in expected.items():
        if type(tokenizer_info.get(field)) is not type(value) or tokenizer_info[field] != value:
            raise CATConfigurationError(f"Prepared GLUE tokenizer metadata has invalid {field}.")
    return dataset_info


def _evaluate(model: nn.Module, loader: Any, max_batches: int, *, task: str) -> dict[str, float]:
    """Implement the evaluate operation for the supplied inputs."""
    if max_batches < 0:
        raise CATConfigurationError("training.validation_max_batches must be non-negative.")
    was_training = model.training
    model.eval()
    labels_all: list[torch.Tensor] = []
    predictions_all: list[torch.Tensor] = []
    total = 0
    loss_sum = 0.0
    with torch.no_grad():
        for batch_index, host_batch in enumerate(loader):
            if max_batches > 0 and batch_index >= max_batches:
                break
            batch = {
                key: value.to(device="cuda", dtype=torch.int64, non_blocking=True)
                for key, value in host_batch.items()
            }
            logits = model(batch).float()
            labels = batch["labels"]
            per_example = nn.functional.cross_entropy(logits, labels, reduction="none")
            predictions = logits.argmax(dim=1)
            labels_all.append(labels.detach().cpu())
            predictions_all.append(predictions.detach().cpu())
            total += int(labels.numel())
            loss_sum += float(per_example.sum().detach().cpu())
    if was_training:
        model.train()
    if total == 0:
        raise CATConfigurationError("GLUE evaluation loader produced no examples.")
    labels = torch.cat(labels_all).to(torch.int64)
    predictions = torch.cat(predictions_all).to(torch.int64)
    return _glue_metrics(task, labels, predictions, loss_sum / total)


def _glue_metrics(
    task: str,
    labels: torch.Tensor,
    predictions: torch.Tensor,
    cross_entropy: float,
) -> dict[str, float]:
    """Implement the glue metrics operation for the supplied inputs."""
    _require_glue_task(task)
    labels = labels.detach().cpu().to(torch.int64).reshape(-1)
    predictions = predictions.detach().cpu().to(torch.int64).reshape(-1)
    if labels.numel() == 0 or labels.shape != predictions.shape:
        raise CATConfigurationError("GLUE metrics require equal nonempty label/prediction vectors.")
    cross_entropy = float(cross_entropy)
    if not math.isfinite(cross_entropy) or cross_entropy < 0.0:
        raise CATConfigurationError("GLUE cross-entropy must be finite and non-negative.")
    true_positive = int(((predictions == 1) & (labels == 1)).sum())
    true_negative = int(((predictions == 0) & (labels == 0)).sum())
    false_positive = int(((predictions == 1) & (labels == 0)).sum())
    false_negative = int(((predictions == 0) & (labels == 1)).sum())
    metrics = {
        "validation_cross_entropy": cross_entropy,
        "validation_exp_cross_entropy": math.exp(min(cross_entropy, 100.0)),
        "validation_accuracy": float((predictions == labels).double().mean()),
    }
    if task == "mrpc":
        metrics["mrpc_f1"] = binary_f1(
            true_positive=true_positive,
            false_positive=false_positive,
            false_negative=false_negative,
        )
    elif task == "cola":
        metrics["matthews_correlation"] = matthews_correlation(
            true_positive=true_positive,
            true_negative=true_negative,
            false_positive=false_positive,
            false_negative=false_negative,
        )
    return metrics


def _require_glue_config(config: Any, *, expected_protocol: str | None = None) -> None:
    """Implement the require glue config operation for the supplied inputs."""
    protocol_id = config.use_case.protocol_id
    if expected_protocol is not None and protocol_id != expected_protocol:
        raise CATConfigurationError(f"Expected protocol_id={expected_protocol!r}, got {protocol_id!r}.")
    if protocol_id not in {"bert_glue_full", "bert_glue_houlsby_peft"}:
        raise CATConfigurationError("BERT/GLUE workload received the wrong protocol.")
    if config.data.dataset != GLUE_DATASET_NAME:
        raise CATConfigurationError("BERT/GLUE requires data.dataset='GLUE'.")
    if config.protocol is None:
        raise CATConfigurationError("BERT/GLUE requires the validated protocol card.")
    _require_glue_task(str(config.protocol.values["task"]))
    if config.protocol.values["dataset_revision"] != GLUE_REVISION:
        raise CATConfigurationError("BERT/GLUE dataset revision mismatch.")
    if config.training.precision.policy != "fp32":
        raise CATConfigurationError("BERT/GLUE requires FP32 precision.")
    exact = {
        "checkpoint": "google-bert/bert-base-uncased",
        "checkpoint_revision": GLUE_BERT_REVISION,
        "max_sequence_length": BERT_SEQUENCE_LENGTH,
        "class_count": BERT_CLASS_COUNT,
    }
    for key, expected in exact.items():
        if config.protocol.values[key] != expected:
            raise CATConfigurationError(f"BERT/GLUE protocol.{key} must equal {expected!r}.")
    expected_model = {
        "bert_glue_full": {
            "name": "bert_base_uncased",
            "hidden_dims": (BERT_FFN_WIDTH,),
        },
        "bert_glue_houlsby_peft": {
            "name": "bert_base_uncased_houlsby",
            "hidden_dims": (HOULSBY_ADAPTER_BOTTLENECK,),
        },
    }[protocol_id]
    expected_model.update(
        input_dim=BERT_WIDTH,
        activation="gelu",
        output_dim=BERT_CLASS_COUNT,
        bias=True,
    )
    for key, expected in expected_model.items():
        if getattr(config.model, key) != expected:
            raise CATConfigurationError(f"BERT/GLUE model.{key} must equal {expected!r}.")
    if protocol_id == "bert_glue_houlsby_peft":
        for key, expected in {
            "adapter_count": HOULSBY_ADAPTER_COUNT,
            "adapter_bottleneck": HOULSBY_ADAPTER_BOTTLENECK,
            "adapter_block_size": HOULSBY_ADAPTER_BLOCK,
        }.items():
            if config.protocol.values[key] != expected:
                raise CATConfigurationError(f"BERT/GLUE protocol.{key} must equal {expected!r}.")


def _require_glue_task(task: str) -> None:
    """Implement the require glue task operation for the supplied inputs."""
    if task not in GLUE_TASKS:
        raise CATConfigurationError("BERT/GLUE supports tasks {'sst2', 'mrpc', 'cola', 'rte'} only.")


__all__ = [
    "BERTGlueHoulsbyPEFT",
    "BERTGlueModel",
    "BERT_CLASS_COUNT",
    "BERT_FFN_WIDTH",
    "BERT_GLUE_FULL_PARAMETER_COUNT",
    "BERT_GLUE_HOULSBY_PEFT_PARAMETER_COUNT",
    "BERT_HEAD_COUNT",
    "BERT_HEAD_WIDTH",
    "BERT_LAYER_COUNT",
    "BERT_SEQUENCE_LENGTH",
    "BERT_VOCABULARY_SIZE",
    "BERT_WIDTH",
    "GLUE_DATASET_NAME",
    "GLUE_PRIMARY_METRICS",
    "GLUE_TASKS",
    "HOULSBY_ADAPTER_BLOCK",
    "HOULSBY_ADAPTER_BOTTLENECK",
    "HOULSBY_ADAPTER_COUNT",
    "HoulsbyAdapter",
    "adapter_native_selected_backward_values",
    "bert_tensor_selected_backward_values",
    "build_bert_glue_workload",
    "build_glue_data",
    "build_houlsby_peft_workload",
    "houlsby_rank16_selected_backward_values",
]
