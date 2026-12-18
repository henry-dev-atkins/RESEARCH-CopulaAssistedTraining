"""MNIST models, natural units, held-out diagnostics, and route bodies."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import pickle
import stat
import struct
import tempfile
import zipfile
from functools import partial
from itertools import islice
from pathlib import Path
from typing import Any, Mapping

from cat.common import CATConfigurationError, CATSetupError, derive_seed
from cat.flops import (
    FLOP_SECTION_IDS,
    PartialStepFlops,
    StepFlops,
    TemporalFlopFactError,
    build_partial_step_flops,
    build_step_flops,
    complete_linear_step_flops,
    checked_int64,
    conv2d_forward_flops,
    conv2d_selected_output_channel_gradient_flops,
    cross_entropy_forward_flops,
    cross_entropy_logit_backward_flops,
    linear_forward_flops,
    lowrank_conditional_query_flops,
    lowrank_observation_projection_flops,
    require_lowrank_flop_facts,
    LowRankFlopFactError,
    matrix_multiply_flops,
    optimiser_section_flops,
    realised_conditional_variance_scale_coordinates,
    relu_backward_flops,
    selected_linear_row_gradient_flops,
    softmax_forward_flops,
)
from experiments.errors import DataError, EvidenceIntegrityError
from cat import build_estimator
from cat.options import DistributionOptions, EstimatorOptions, HistoryOptions, LowRankOptions, PSDOptions
from cat.kernels.build import ensure_lowrank_extension_loaded
from cat.kernels import require_registered_ops
from cat.coordinates import capture_parameter_bindings

from ..outputs import (
    os_path,
    path_is_file,
    read_snapshot_index,
    sha256_bytes,
    sha256_file,
    write_json_atomic,
)
from . import (
    _empty_update_result,
    _StepResult,
    Workload,
    checkpoint_metric_rows_from_snapshot_evidence,
    epoch_checkpoint_schedule,
    vision_planned_steps,
    lowrank_memory_metadata_record,
    nn,
    scientific_snapshot_writer,
    torch,
)
from ._reference import (
    _CATUnit,
    _ParameterEntry,
    _Geometry,
    _model_applier_provenance,
    _model_pinned_provenance,
    _sgd_geometry_provenance,
    build_dense_optimiser,
    decay_parameter_projection,
    optimizer_options,
    estimator_options,
    apply_native_full_control,
    build_native_full_control_state,
    explicit_parameter_group_membership,
    build_public_cat_step,
    resolve_ordinary_event_capacity,
    seed_process as _seed_process,
)
from ._subset import subset_indices


LINEAR_MNIST_INPUT_DIM = 784
LINEAR_MNIST_OUTPUT_DIM = 10
LINEAR_MNIST_COORDINATES = LINEAR_MNIST_INPUT_DIM * LINEAR_MNIST_OUTPUT_DIM + LINEAR_MNIST_OUTPUT_DIM
STUDENT_MNIST49_INPUT_DIM = 49
STUDENT_MNIST49_OUTPUT_DIM = 10
STUDENT_MNIST49_COORDINATES = (
    STUDENT_MNIST49_INPUT_DIM * STUDENT_MNIST49_OUTPUT_DIM + STUDENT_MNIST49_OUTPUT_DIM
)
VISION_LINEAR_ROW_CAT_ROUTE_ID = "static_support/mnist_mlp/linear_row/gradient/cpp_kernel"
VISION_MLP_GRADIENT_RECIPE = "dense_adjoint_sparse_param_update"
VISION_CONVNET_NATURAL_CAT_ROUTE_ID = (
    "static_support/mnist_convnet/convnet_natural_component/gradient/cpp_kernel"
)
VISION_CAT_ROUTE_IDS = {
    ("mnist_mlp", "linear_row"): VISION_LINEAR_ROW_CAT_ROUTE_ID,
    (
        "fashion_mlp",
        "linear_row",
    ): "static_support/fashion_mlp/linear_row/gradient/cpp_kernel",
    ("mnist_convnet", "convnet_natural_component"): VISION_CONVNET_NATURAL_CAT_ROUTE_ID,
    ("mnist_convnet", "conv_out_channel"): (
        "static_support/mnist_convnet/conv_out_channel/gradient/cpp_kernel"
    ),
    (
        "fashion_convnet",
        "convnet_natural_component",
    ): "static_support/fashion_convnet/convnet_natural_component/gradient/cpp_kernel",
    (
        "fashion_convnet",
        "conv_out_channel",
    ): "static_support/fashion_convnet/conv_out_channel/gradient/cpp_kernel",
}
VISION_IMAGE_DATASETS = {
    "linear_mnist": "MNIST",
    "heldout_linear_mnist": "MNIST",
    "mnist_mlp": "MNIST",
    "mnist_convnet": "MNIST",
    "fashion_linear": "FashionMNIST",
    "fashion_mlp": "FashionMNIST",
    "fashion_convnet": "FashionMNIST",
}
VISION_PROTOCOLS = {
    "linear_mnist": "mnist_linear",
    "heldout_linear_mnist": "heldout_linear_mnist",
    "mnist_mlp": "mnist_mlp",
    "mnist_convnet": "mnist_convnet",
    "fashion_linear": "fashion_linear",
    "fashion_mlp": "fashion_mlp",
    "fashion_convnet": "fashion_convnet",
}


def lowrank_memory_metadata(config: Any) -> Any:
    """Return the lowrank memory metadata result for the supplied inputs."""
    protocol_id = config.use_case.protocol_id
    if protocol_id in {"mnist_linear", "heldout_linear_mnist"}:
        count = LINEAR_MNIST_COORDINATES
    elif protocol_id == "student_mnist49":
        count = STUDENT_MNIST49_COORDINATES
    elif protocol_id == "mnist_mlp":
        count = (784 * 128 + 128) + (128 * 64 + 64) + (64 * 10 + 10)
    elif protocol_id == "mnist_convnet":
        count = (16 * 1 * 3 * 3 + 16) + (32 * 16 * 3 * 3 + 32) + (1568 * 64 + 64) + (64 * 10 + 10)
    else:
        raise CATConfigurationError("LowRank memory preflight requires workload memory metadata")
    return lowrank_memory_metadata_record(
        config,
        parameter_count=count,
        metadata_source="experiments.workloads.mnist.lowrank_memory_metadata",
    )


class _EpochSeededLinearImageLoader:
    """Reseed the wrapped training DataLoader once for each epoch."""

    def __init__(
        self,
        loader: Any,
        *,
        generator: torch.Generator,
        root_seed: int,
        domain: str = "dataloader_order",
    ) -> None:
        """Initialise the _EpochSeededLinearImageLoader from the supplied arguments."""
        self.loader = loader
        self.generator = generator
        self.root_seed = int(root_seed)
        self.domain = domain
        self.epoch = 0

    def __iter__(self) -> Any:
        """Implement the iter   operation for the supplied inputs."""
        self.generator.manual_seed(_derive_linear_image_seed(self.root_seed, self.domain, self.epoch))
        self.epoch += 1
        return iter(self.loader)

    def __len__(self) -> int:
        """Implement the len   operation for the supplied inputs."""
        return len(self.loader)

    def __getattr__(self, name: str) -> Any:
        """Implement the getattr   operation for the supplied inputs."""
        return getattr(self.loader, name)


def _derive_linear_image_seed(root_seed: int, domain: str, *counters: int) -> int:
    """Implement the derive linear image seed operation for the supplied inputs."""
    return derive_seed(int(root_seed), domain, *map(int, counters))


class MNISTLinear(nn.Module):
    """Flattened 784-to-10 linear classifier."""

    def __init__(self) -> None:
        """Initialise the MNISTLinear from the supplied arguments."""
        super().__init__()
        self.linear = nn.Linear(784, 10, bias=True)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return ten class logits."""

        return self.linear(inputs.flatten(1))


class MNISTMLP(nn.Module):
    """The fixed 784-128-64-10 ReLU classifier."""

    def __init__(self) -> None:
        """Initialise the MNISTMLP from the supplied arguments."""
        super().__init__()
        self.flatten = nn.Flatten(start_dim=1)
        self.fc1 = nn.Linear(784, 128, bias=True)
        self.fc2 = nn.Linear(128, 64, bias=True)
        self.fc3 = nn.Linear(64, 10, bias=True)
        self.relu = nn.ReLU()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return ten class logits."""

        outputs = self.flatten(inputs)
        outputs = self.relu(self.fc1(outputs))
        outputs = self.relu(self.fc2(outputs))
        return self.fc3(outputs)


class MNISTConvNet(nn.Module):
    """The fixed two-convolution MNIST/Fashion-MNIST graph."""

    def __init__(self) -> None:
        """Initialise the MNISTConvNet from the supplied arguments."""
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, stride=1, padding=1, bias=True)
        self.conv2 = nn.Conv2d(16, 32, 3, stride=1, padding=1, bias=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2, padding=0, ceil_mode=False)
        self.flatten = nn.Flatten(start_dim=1)
        self.fc1 = nn.Linear(1568, 64, bias=True)
        self.fc2 = nn.Linear(64, 10, bias=True)
        self.relu = nn.ReLU()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return ten class logits from the fixed convolutional graph."""

        outputs = self.pool(self.relu(self.conv1(inputs)))
        outputs = self.pool(self.relu(self.conv2(outputs)))
        outputs = self.flatten(outputs)
        outputs = self.relu(self.fc1(outputs))
        return self.fc2(outputs)


class StudentMNIST49Linear(nn.Module):
    """The exact measured 7x7 pooled-and-lifted MNIST49 classifier."""

    def __init__(self) -> None:
        """Initialise the StudentMNIST49Linear from the supplied arguments."""
        super().__init__()
        self.linear = nn.Linear(STUDENT_MNIST49_INPUT_DIM, STUDENT_MNIST49_OUTPUT_DIM, bias=True)

    @staticmethod
    def pool_and_lift(inputs: torch.Tensor) -> torch.Tensor:
        """Apply the protocol's non-overlapping 4x4 means and image-mean lift."""

        if inputs.ndim != 4 or tuple(inputs.shape[1:]) != (1, 28, 28):
            raise CATConfigurationError(
                "student_mnist49 expects FP32 image batches with shape [B,1,28,28]."
            )
        pooled = nn.functional.avg_pool2d(inputs, kernel_size=4, stride=4)
        if tuple(pooled.shape[1:]) != (1, 7, 7):
            raise CATConfigurationError("MNIST49 pooling must produce exactly one 7x7 plane.")
        image_mean = inputs.mean(dim=(1, 2, 3), keepdim=False).unsqueeze(1)
        return pooled.flatten(1).add(image_mean, alpha=2.0**-10).contiguous()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return ten class logits from the exact measured transform."""

        return self.linear(self.pool_and_lift(inputs))


def _cat_rank(config: Any) -> int:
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


def _estimator_name(runtime: Any | None, config: Any | None = None) -> str:
    """Return the runtime estimator name without constructing a fallback path."""

    if runtime is None:
        if config is None or getattr(config, "cat", None) is None:
            return "zero"
        return str(estimator_options(config).name)
    runtime_estimator = getattr(runtime, "estimator", None)
    if runtime_estimator is None:
        runtime_estimator = getattr(runtime, "_estimator", None)
    runtime_estimator_options = getattr(runtime_estimator, "options", None)
    estimator_name = getattr(runtime_estimator_options, "name", None)
    if estimator_name is None:
        raise CATConfigurationError("Vision FLOP accounting requires the runtime estimator name.")
    return str(estimator_name)


def _uses_mixed_precision_unscale(config: Any) -> bool:
    """Return whether the configured precision branch executes exact unscale."""

    precision = config.training.precision
    policy = precision.get("policy") if isinstance(precision, Mapping) else getattr(precision, "policy", None)
    if policy == "fp32":
        return False
    if policy == "fp16_mixed_static":
        return True
    raise CATConfigurationError(f"unsupported training.precision.policy for FLOP accounting: {policy!r}")


def _diagnostic_active_coordinates(
        geometry: _Geometry | None,
        selection: Any | None,
        *,
        dense: bool,
        coordinate_count: int | None = None,
        ) -> int:
    """Return realised active coordinates from selector diagnostics."""

    if dense:
        if coordinate_count is not None:
            return int(coordinate_count)
        return int(geometry.total_coordinates)
    diagnostics = getattr(selection, "diagnostics", None)
    if diagnostics is None:
        if coordinate_count is not None:
            return int(coordinate_count)
        return int(geometry.total_coordinates)
    active_count = getattr(diagnostics, "active_count_device", None)
    if type(active_count) is int:
        return int(active_count)
    return 0


def _selected_unit_ids(
        geometry: _Geometry | None,
        selection: Any | None,
        *,
        dense: bool,
        unit_ids: tuple[str, ...] = (),
        ) -> tuple[str, ...]:
    """Return selected unit IDs already published by the selector."""

    if dense:
        if unit_ids:
            return unit_ids
        return tuple(unit.unit_id for unit in geometry.units)
    diagnostics = getattr(selection, "diagnostics", None)
    if diagnostics is None:
        if unit_ids:
            return unit_ids
        return tuple(unit.unit_id for unit in geometry.units)
    return tuple(str(value) for value in (getattr(diagnostics, "selected_unit_ids", ()) or ()))


def _selected_rows_by_layer(
        geometry: _Geometry | None,
        selection: Any | None,
        *,
        dense: bool,
        unit_ids: tuple[str, ...] = (),
        ) -> dict[str, int]:
    """Count realised selected Linear row units by layer name."""

    selected = _selected_unit_ids(geometry, selection, dense=dense, unit_ids=unit_ids)
    counts: dict[str, int] = {}
    catalog = unit_ids or tuple(unit.unit_id for unit in geometry.units)
    for unit_id in catalog:
        if "linear_row:" not in unit_id or unit_id not in selected:
            continue
        layer = unit_id.rsplit(":linear_row:", 1)[0]
        counts[layer] = counts.get(layer, 0) + 1
    return counts


def _selected_channels_by_layer(
        geometry: _Geometry | None,
        selection: Any | None,
        *,
        dense: bool,
        unit_ids: tuple[str, ...] = (),
        component_families: tuple[str, ...] = (),
        ) -> dict[str, int]:
    """Count realised selected Conv2d output-channel units by layer name."""

    selected = _selected_unit_ids(geometry, selection, dense=dense, unit_ids=unit_ids)
    counts: dict[str, int] = {}
    catalog = unit_ids or tuple(unit.unit_id for unit in geometry.units)
    families = component_families or tuple(unit.family for unit in geometry.units)
    for unit_id, family in zip(catalog, families, strict=True):
        if family != "conv_out_channel" or unit_id not in selected:
            continue
        layer = unit_id.rsplit(":conv_out_channel:", 1)[0]
        counts[layer] = counts.get(layer, 0) + 1
    return counts


def _linear_active_rows(
        *,
        geometry: _Geometry | None,
        selection: Any | None,
        row_width: int,
        output_width: int,
        dense: bool,
        unit_ids: tuple[str, ...] = (),
        coordinate_count: int | None = None,
        ) -> int:
    """Return realised active Linear rows for flat or row selectors."""

    selected = _selected_rows_by_layer(geometry, selection, dense=dense, unit_ids=unit_ids)
    if selected:
        return min(output_width, sum(selected.values()))
    if geometry is not None:
        active_coordinates = _diagnostic_active_coordinates(geometry, selection, dense=dense)
    elif coordinate_count is not None:
        diagnostics = getattr(selection, "diagnostics", None)
        if dense or diagnostics is None:
            active_coordinates = coordinate_count
        else:
            active_coordinates = getattr(diagnostics, "active_count_device", None)
            if type(active_coordinates) is not int:
                raise CATConfigurationError(
                    "MNIST linear FLOP accounting requires a boundary-materialised active count."
                )
    else:
        raise CATConfigurationError("MNIST linear FLOP accounting requires coordinate count.")
    if active_coordinates <= 0:
        return 0
    return min(output_width, math.ceil(active_coordinates / row_width))


def _cat_estimator_sections(
        *,
        config: Any | None = None,
        geometry: _Geometry | None = None,
        coordinate_count: int | None = None,
        active_coordinates: int,
        estimator: str,
        rank: int,
        runtime: Any | None,
        observe_facts: Mapping[str, int | None],
        query_facts: Mapping[str, int | float | None] | None = None,
        update_rule: str | None = None,
        only: str | None = None,
        ) -> tuple[int, int]:
    """Return estimate and observation FLOPs for a realised CAT step."""

    if estimator != "lowrank_diagonal":
        return 0, 0
    total_coordinates = coordinate_count if coordinate_count is not None else geometry.total_coordinates
    dormant = max(int(total_coordinates) - int(active_coordinates), 0)
    require_lowrank_flop_facts(active=0 if only == "query" else int(active_coordinates),
                               dormant=0 if only == "observe" else dormant, rank=rank,
                               observe=observe_facts, query=query_facts)
    if runtime is None:
        if config is None:
            raise CATConfigurationError("Runtime-free CAT FLOP accounting requires validated config.")
        configured_options = estimator_options(config)
        psd_options = configured_options.psd
        estimator_runtime = None
        runtime_settings = {}
        lowrank_options = configured_options.lowrank
    else:
        estimator = getattr(runtime, "estimator", None)
        if estimator is None:
            estimator = getattr(runtime, "_estimator", None)
        psd_options = getattr(getattr(estimator, "options", None), "psd", None)
        estimator_runtime = getattr(estimator, "runtime", None)
        runtime_settings = getattr(estimator, "settings", {})
        lowrank_options = getattr(estimator, "options", None)
        lowrank_options = getattr(lowrank_options, "lowrank", None)
        if estimator_runtime is None and not isinstance(runtime_settings, Mapping):
            raise CATConfigurationError("LowRank FLOP accounting requires typed estimator options.")
        if estimator_runtime is None and not runtime_settings:
            raise CATConfigurationError("LowRank FLOP accounting requires estimator settings.")

    if only == "observe":
        return 0, lowrank_observation_projection_flops(
            active=int(active_coordinates), dimension=int(total_coordinates), rank=rank,
            retained_rank=observe_facts["retained_rank"], projection_count=int(observe_facts["projection_count"]),
            rank_truncation_step_count=int(observe_facts["rank_truncation_step_count"]),
            diagonal_projection_counts=observe_facts.get("diagonal_projection_counts"))

    def setting(name: str, default: bool = False) -> bool:
        """Return the setting result for the supplied inputs."""
        if estimator_runtime is not None and hasattr(estimator_runtime, name):
            return bool(getattr(estimator_runtime, name))
        if lowrank_options is not None and hasattr(lowrank_options, name):
            return bool(getattr(lowrank_options, name))
        return bool(runtime_settings.get(name, default))
    estimate = lowrank_conditional_query_flops(
        active=int(active_coordinates),
        dormant=dormant,
        rank=rank,
        request_mean=True,
        request_conditional_variance=(
            dormant > 0
            and (
                setting("write_conditional_variance")
                or update_rule == "conditional_adam"
            )
        ),
        request_conditional_trace=setting("write_conditional_trace"),
        request_unconditional_norm=setting("write_unconditional_variance"),
        request_unconditional_trace=setting("write_unconditional_trace"),
        request_gain=setting("write_rb_gain"),
        projection_ridge=(
            float(getattr(lowrank_options, "projection_ridge", runtime_settings.get("projection_ridge", 1.0e-6)))
            != 0.0
        ),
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
    )
    if only == "query":
        return estimate, 0
    projection_count = observe_facts["projection_count"]
    rank_truncation_step_count = observe_facts["rank_truncation_step_count"]
    observe = lowrank_observation_projection_flops(
        active=int(active_coordinates),
        dimension=int(total_coordinates),
        rank=rank,
        retained_rank=observe_facts["retained_rank"],
        projection_count=int(projection_count),
        rank_truncation_step_count=int(rank_truncation_step_count),
        diagonal_projection_counts=observe_facts.get("diagonal_projection_counts"),
    )
    return estimate, observe


def _lre_observe_facts(
        *,
        estimate: Any | None,
        selection: Any | None,
        ) -> dict[str, int | None]:
    """Return realised LowRankDiagonal observe facts from estimate or diagnostics."""

    facts: dict[str, int | None] = {
        "retained_rank": None,
        "signed_core_input_width": None,
        "projection_count": None,
        "rank_truncation_step_count": None,
        "diagonal_projection_counts": None,
    }
    diagnostics = getattr(selection, "diagnostics", None)
    for source in (estimate, diagnostics):
        if source is None:
            continue
        payload = getattr(source, "lre_observe_facts", None)
        if payload is None:
            payload = getattr(source, "lowrank_observe_facts", None)
        for name in tuple(facts):
            value = payload.get(name) if isinstance(payload, Mapping) else getattr(source, name, None)
            if value is None:
                continue
            if name == "diagonal_projection_counts":
                if not isinstance(value, (tuple, list)) or any(type(item) is not int for item in value):
                    raise LowRankFlopFactError("LRE diagonal projection counts must be host integers.")
                facts[name] = tuple(value)
                continue
            if type(value) is not int:
                raise LowRankFlopFactError("LRE observe FLOP facts must be realised host integers.")
            facts[name] = value
    return facts


def _lre_query_facts(*, estimate: Any | None, selection: Any | None) -> dict[str, int | float | None]:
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
    diagnostics = getattr(selection, "diagnostics", None)
    for source in (estimate, diagnostics):
        if source is None:
            continue
        payload = getattr(source, "lre_query_facts", None)
        if payload is None:
            payload = getattr(source, "lowrank_query_facts", None)
        if isinstance(payload, Mapping):
            for name in tuple(facts):
                if payload.get(name) is not None:
                    facts[name] = payload[name]
    return facts


def _compose_step_flops(
        *,
        forward: int,
        loss: int,
        backward: int,
        exact_update: int,
        estimate: int,
        optimizer_state: int | None,
        apply_update: int | None,
        observe: int,
        operation_prefix: str,
        physical_norm_flops: int | None,
        ) -> StepFlops | PartialStepFlops:
    """Return one reconciled ordinary step ledger."""

    operations = {
        f"{operation_prefix}_forward": forward,
        f"{operation_prefix}_loss": loss,
        f"{operation_prefix}_selected_gradient": backward,
        f"{operation_prefix}_exact_unscale_and_packing": exact_update,
        f"{operation_prefix}_estimator_query": estimate,
        f"{operation_prefix}_optimiser_prepare": optimizer_state,
        f"{operation_prefix}_apply_update": apply_update,
        f"{operation_prefix}_estimator_observe": observe,
    }
    operation_sections = {
        f"{operation_prefix}_forward": "forward",
        f"{operation_prefix}_loss": "loss",
        f"{operation_prefix}_selected_gradient": "exact_values",
        f"{operation_prefix}_exact_unscale_and_packing": "prepare_exact_values",
        f"{operation_prefix}_estimator_query": "estimate_dormant",
        f"{operation_prefix}_optimiser_prepare": "optimizer_state",
        f"{operation_prefix}_apply_update": "apply_update",
        f"{operation_prefix}_estimator_observe": "observe_active",
    }
    sections = {
        "data_to_device": 0,
        "select_active": 0,
        "forward": forward,
        "loss": loss,
        "exact_values": backward,
        "prepare_exact_values": exact_update,
        "estimate_dormant": estimate,
        "optimizer_state": optimizer_state,
        "apply_update": apply_update,
        "observe_active": observe,
    }
    if optimizer_state is None or apply_update is None or physical_norm_flops is None:
        missing = []
        for section, name, value in (("optimizer_state", f"{operation_prefix}_optimiser_prepare", optimizer_state),
                                     ("apply_update", f"{operation_prefix}_apply_update", apply_update)):
            if value is None:
                del operations[name]
                del operation_sections[name]
                missing.append((name, section, "completed optimiser facts are unavailable"))
        return build_partial_step_flops(
            operation_flops=operations, operation_sections=operation_sections,
            complete_sections=tuple(section for section in FLOP_SECTION_IDS if sections[section] is not None),
            missing_components=missing, physical_norm_flops=physical_norm_flops)
    return build_step_flops(
        operation_flops=operations,
        operation_sections=operation_sections,
        section_flops=sections,
        physical_norm_flops=physical_norm_flops,
    )


def _linear_image_flop_provider(
        *,
        config: Any,
        model: nn.Module,
        geometry: _Geometry | None = None,
        coordinate_count: int | None = None,
        unit_ids: tuple[str, ...] = (),
        pinned_optimizer: bool = False,
        step: int,
        examples: int,
        runtime: Any | None,
        selection: Any | None,
        estimate: Any | None,
        flop_facts: Mapping[str, Any] | None = None,
        ) -> StepFlops | PartialStepFlops:
    """Return calculated FLOPs for one Linear image-classification step."""

    layer = model.linear
    estimator_name = _estimator_name(runtime, config)
    activity_unknown = False
    if runtime is None:
        diagnostics = getattr(selection, "diagnostics", None)
        if diagnostics is None:
            activity_unknown = getattr(config, "cat", None) is not None
            dense = not activity_unknown
        else:
            active_count = getattr(diagnostics, "active_count_device", None)
            dormant_count = getattr(diagnostics, "dormant_count_device", None)
            activity_unknown = active_count is None or dormant_count is None
            total = coordinate_count if coordinate_count is not None else geometry.total_coordinates
            dense = not activity_unknown and type(active_count) is int and active_count == total
    else:
        selector = getattr(runtime, "_selector", None)
        if selector is None:
            selector = getattr(runtime, "selector", None)
        diagnostics = getattr(selection, "diagnostics", None)
        active_count = getattr(diagnostics, "active_count_device", None)
        dormant_count = getattr(diagnostics, "dormant_count_device", None)
        activity_unknown = active_count is None or dormant_count is None
        selection_is_full_active = getattr(selector, "_selection_is_full_active", None)
        if selection_is_full_active is None:
            selection_is_full_active = getattr(selector, "selection_is_full_active", None)
        if selector is not None and callable(selection_is_full_active):
            dense = bool(selection_is_full_active(step))
            if activity_unknown:
                dense = False
        else:
            total = coordinate_count if coordinate_count is not None else geometry.total_coordinates
            if active_count is None:
                dense = False
            elif type(active_count) is int:
                dense = active_count == total
            else:
                raise CATConfigurationError(
                    "MNIST linear FLOP accounting requires a boundary-materialised active count."
                )
    if isinstance(flop_facts, Mapping):
        for field in ("temporal_query_flops", "temporal_observe_flops"):
            if field not in flop_facts:
                continue
            try:
                checked_int64(flop_facts[field], field)
            except (TypeError, OverflowError, ValueError) as error:
                raise TemporalFlopFactError(f"invalid temporal FLOP facts: {error}") from error
    observe_facts = _lre_observe_facts(estimate=estimate, selection=selection)
    query_facts = _lre_query_facts(estimate=estimate, selection=selection)
    projection_count = observe_facts["projection_count"]
    if projection_count is None:
        projection_count = 1
    rank_truncation_step_count = observe_facts["rank_truncation_step_count"]
    if rank_truncation_step_count is None:
        rank_truncation_step_count = 0
    estimator_record = estimator_options(config) if config.cat is not None else EstimatorOptions(name="zero")
    lowrank_record = estimator_record.lowrank
    active_rows = _linear_active_rows(
        geometry=geometry,
        selection=selection,
        row_width=int(layer.in_features) + (1 if layer.bias is not None else 0),
        output_width=int(layer.out_features),
        dense=dense,
        unit_ids=unit_ids,
        coordinate_count=coordinate_count,
    )
    if activity_unknown:
        output_width = int(layer.out_features)
        operations = {
            "linear_forward": linear_forward_flops(
                int(examples), int(layer.in_features), output_width, bias=layer.bias is not None
            ),
            "cross_entropy_loss": cross_entropy_forward_flops(int(examples), output_width),
            "cross_entropy_logit_backward": cross_entropy_logit_backward_flops(int(examples), output_width),
        }
        owners = {
            "linear_forward": "forward",
            "cross_entropy_loss": "loss",
            "cross_entropy_logit_backward": "exact_values",
        }
        recomputes_softmax = config.cat is not None or (
            config.control is not None and config.control.kind == "baseline_cpp"
        )
        if recomputes_softmax:
            operations["linear_softmax_recomputation"] = softmax_forward_flops(int(examples), output_width)
            owners["linear_softmax_recomputation"] = "exact_values"
        missing = [
            ("selected_linear_gradient", "exact_values", "selected membership is unavailable"),
            ("linear_exact_unscale_and_packing", "prepare_exact_values", "active-count facts are unavailable"),
            ("linear_optimiser_prepare", "optimizer_state", "active-count facts are unavailable"),
            ("linear_apply_update", "apply_update", "active-count facts are unavailable"),
        ]
        if estimator_name == "lowrank_diagonal":
            missing.extend((
                ("estimator_query", "estimate_dormant", "active-count facts are unavailable"),
                ("estimator_observe", "observe_active", "active-count facts are unavailable"),
            ))
        else:
            operations["estimator_query"] = 0
            operations["estimator_observe"] = 0
            owners["estimator_query"] = "estimate_dormant"
            owners["estimator_observe"] = "observe_active"
        return build_partial_step_flops(
            operation_flops=operations,
            operation_sections=owners,
            complete_sections=tuple(
                section for section in FLOP_SECTION_IDS
                if section not in {item[1] for item in missing}
            ),
            missing_components=tuple(missing),
            physical_norm_flops=(0 if float(config.training.grad_clip_norm) <= 0 else None),
        )
    if estimator_name == "lowrank_diagonal":
        active_coordinates = active_rows * (int(layer.in_features) + int(layer.bias is not None))
        total_coordinates = int(layer.out_features) * (int(layer.in_features) + int(layer.bias is not None))
        require_lowrank_flop_facts(active=active_coordinates, dormant=total_coordinates - active_coordinates,
                                   rank=_cat_rank(config), observe=observe_facts, query=query_facts)
    ledger = complete_linear_step_flops(
        batch=int(examples),
        input_width=int(layer.in_features),
        output_width=int(layer.out_features),
        active_rows=active_rows,
        estimator=estimator_name,  # type: ignore[arg-type]
        dense=dense,
        bias=layer.bias is not None,
        update_rule=str(config.optimizer.rule),  # type: ignore[arg-type]
        mixed_precision_unscale=_uses_mixed_precision_unscale(config),
        lowrank_rank=_cat_rank(config) if estimator_name == "lowrank_diagonal" else 0,
        lowrank_retained_rank=observe_facts["retained_rank"],
        lowrank_projection_count=int(projection_count),
        lowrank_rank_truncation_step_count=int(rank_truncation_step_count),
        lowrank_diagonal_projection_counts=observe_facts["diagonal_projection_counts"],
        lowrank_query_facts=query_facts,
        lowrank_psd_options=estimator_record.psd,
        temporal_query_flops=None if flop_facts is None else flop_facts.get("temporal_query_flops"),
        temporal_observe_flops=None if flop_facts is None else flop_facts.get("temporal_observe_flops"),
        lowrank_query_requests={
            "conditional_variance": (
                bool(lowrank_record.write_conditional_variance if lowrank_record is not None else False)
                or str(config.optimizer.rule) == "conditional_adam"
            ),
            "conditional_trace": bool(lowrank_record.write_conditional_trace if lowrank_record is not None else False),
            "unconditional_norm": bool(lowrank_record.write_unconditional_variance if lowrank_record is not None else False),
            "unconditional_trace": bool(lowrank_record.write_unconditional_trace if lowrank_record is not None else False),
            "gain": bool(lowrank_record.write_rb_gain if lowrank_record is not None else False),
            "projection_ridge": bool(lowrank_record is not None and lowrank_record.projection_ridge != 0.0),
        },
    )
    recomputes_softmax = (
        config.cat is not None and config.cat.compute_level in {"tensor", "cpp_kernel"}
    ) or (
        config.cat is None and getattr(getattr(config, "control", None), "kind", None) == "baseline_cpp"
    )
    if recomputes_softmax:
        operations = dict(ledger.operation_flops)
        sections = dict(ledger.operation_sections)
        operations["linear_softmax_recomputation"] = softmax_forward_flops(int(examples), int(layer.out_features))
        sections["linear_softmax_recomputation"] = "exact_values"
        ledger = build_step_flops(operation_flops=operations, operation_sections=sections,
                                  physical_norm_flops=ledger.physical_norm_flops)
    if pinned_optimizer and str(config.optimizer.rule) == "momentum":
        operations = dict(ledger.operation_flops)
        operations["apply_update"] += operations["optimiser_prepare"]
        operations["optimiser_prepare"] = 0
        ledger = build_step_flops(operation_flops=operations, operation_sections=ledger.operation_sections,
                                  physical_norm_flops=ledger.physical_norm_flops)
    return ledger


def _bound_linear_image_flop_provider(**kwargs: Any) -> Any:
    """Bind linear FLOP inputs and their independently known physical norm."""
    provider = partial(_linear_image_flop_provider, **kwargs)
    provider.independent_physical_norm_flops = 0
    return provider


def _vision_closure_coordinate_owners(
        total: int,
        component_runs: tuple,
        forced_runs: tuple,
        ) -> torch.Tensor:
    """Validate setup geometry and return one CPU owner ordinal per coordinate."""

    if type(total) is not int or total <= 0 or not component_runs:
        raise ValueError("closure geometry requires a positive coordinate domain and units")
    owners = torch.full((total,), -2, dtype=torch.int64)
    for owner, runs in ((-1, forced_runs), *enumerate(component_runs)):
        for start, stop, step in runs:
            if step <= 0 or start < 0 or stop > total or start >= stop:
                raise ValueError("closure geometry contains an invalid coordinate run")
            segment = owners[start:stop:step]
            if bool(torch.any(segment != -2)):
                raise ValueError("closure geometry contains overlapping coordinate runs")
            segment.fill_(owner)
    if bool(torch.any(owners == -2)):
        raise ValueError("closure geometry does not cover the coordinate domain")
    return owners


def _vision_image_flop_provider(
        *,
        config: Any,
        model: nn.Module,
        geometry: _Geometry | None = None,
        coordinate_count: int | None = None,
        unit_ids: tuple[str, ...] = (),
        component_families: tuple[str, ...] = (),
        step: int,
        examples: int,
        runtime: Any | None,
        selection: Any | None,
        estimate: Any | None,
        flop_facts: Mapping[str, Any] | None = None,
        closure_state: dict[str, Any] | None = None,
        ) -> StepFlops | PartialStepFlops:
    """Return calculated FLOPs for one MLP or ConvNet image step."""

    diagnostics = getattr(selection, "diagnostics", None)
    activity_unknown = getattr(config, "cat", None) is not None and (
        diagnostics is None
        or getattr(diagnostics, "active_count_device", None) is None
        or getattr(diagnostics, "dormant_count_device", None) is None
    )
    selector = None if runtime is None else getattr(runtime, "_selector", getattr(runtime, "selector", None))
    if selector is None:
        recorded_full_active = getattr(diagnostics, "full_active", None)
        if recorded_full_active is not None:
            full_active = bool(recorded_full_active)
        else:
            recorded_dormant = getattr(diagnostics, "dormant_count_device", None)
            full_active = recorded_dormant == 0 if type(recorded_dormant) is int else True
    else:
        full_active = (
            selector._selection_is_full_active(step)
            if hasattr(selector, "_selection_is_full_active")
            else selector.selection_is_full_active(step)
        )
    dense = full_active
    if activity_unknown:
        dense = False
    active_coordinates = _diagnostic_active_coordinates(
        geometry,
        selection,
        dense=dense,
        coordinate_count=coordinate_count,
    )
    parameter_closure = (isinstance(model, MNISTConvNet) and config.cat is not None
                         and config.cat.closure == "parameter"
                         and config.cat.selector["unit"] == "conv_out_channel")
    observe_error = None
    try:
        observe_facts = _lre_observe_facts(estimate=estimate, selection=selection)
    except LowRankFlopFactError as error:
        if not parameter_closure:
            raise
        observe_facts = {}
        observe_error = str(error)
    query_facts = _lre_query_facts(estimate=estimate, selection=selection)
    closure_channels = None
    if parameter_closure:
        catalog = unit_ids if unit_ids else tuple(unit.unit_id for unit in geometry.units) if geometry is not None else ()
        families = component_families if component_families else tuple(unit.family for unit in geometry.units) if geometry is not None else ()
        expected = {f"conv2:conv_out_channel:{index}" for index in range(model.conv2.out_channels)}
        if (len(catalog) == len(expected) and all(isinstance(value, str) for value in catalog)
                and set(catalog) == expected and len(families) == len(catalog)
                and all(family == "conv_out_channel" for family in families)):
            if dense:
                closure_channels = len(catalog)
            else:
                diagnostics = getattr(selection, "diagnostics", None)
                selected = getattr(diagnostics, "selected_unit_ids", ())
                if (isinstance(selected, (tuple, list)) and selected
                        and all(isinstance(value, str) for value in selected)
                        and len(set(selected)) == len(selected) and set(selected).issubset(expected)):
                    closure_channels = len(selected)
        rows, channels = {}, {}
    else:
        rows = _selected_rows_by_layer(geometry, selection, dense=dense, unit_ids=unit_ids)
        channels = _selected_channels_by_layer(
            geometry,
            selection,
            dense=dense,
            unit_ids=unit_ids,
            component_families=component_families,
        )
    if isinstance(model, MNISTMLP):
        forward = (
            linear_forward_flops(int(examples), model.fc1.in_features, model.fc1.out_features, bias=True)
            + linear_forward_flops(int(examples), model.fc2.in_features, model.fc2.out_features, bias=True)
            + linear_forward_flops(int(examples), model.fc3.in_features, model.fc3.out_features, bias=True)
        )
        selected_parameter_gradients = (
            selected_linear_row_gradient_flops(
                batch=int(examples),
                input_width=model.fc1.in_features,
                active_rows=rows.get("fc1", model.fc1.out_features if dense else 0),
                bias=True,
            )
            + selected_linear_row_gradient_flops(
                batch=int(examples),
                input_width=model.fc2.in_features,
                active_rows=rows.get("fc2", model.fc2.out_features if dense else 0),
                bias=True,
            )
            + selected_linear_row_gradient_flops(
                batch=int(examples),
                input_width=model.fc3.in_features,
                active_rows=rows.get("fc3", model.fc3.out_features if dense else 0),
                bias=True,
            )
        )
        activation_adjoint = (
            matrix_multiply_flops(
                int(examples), model.fc3.out_features, model.fc3.in_features
            )
            + relu_backward_flops(int(examples) * model.fc2.out_features)
            + matrix_multiply_flops(
                int(examples), model.fc2.out_features, model.fc2.in_features
            )
            + relu_backward_flops(int(examples) * model.fc1.out_features)
        )
        backward = activation_adjoint + selected_parameter_gradients
        prefix = "vision_mlp"
        output_width = model.fc3.out_features
    elif isinstance(model, MNISTConvNet):
        forward = (
            conv2d_forward_flops(
                batch=int(examples),
                input_channels=model.conv1.in_channels,
                output_channels=model.conv1.out_channels,
                output_height=28,
                output_width=28,
                kernel_height=3,
                kernel_width=3,
                groups=model.conv1.groups,
                bias=True,
            )
            + conv2d_forward_flops(
                batch=int(examples),
                input_channels=model.conv2.in_channels,
                output_channels=model.conv2.out_channels,
                output_height=14,
                output_width=14,
                kernel_height=3,
                kernel_width=3,
                groups=model.conv2.groups,
                bias=True,
            )
            + linear_forward_flops(int(examples), model.fc1.in_features, model.fc1.out_features, bias=True)
            + linear_forward_flops(int(examples), model.fc2.in_features, model.fc2.out_features, bias=True)
        )
        selected_parameter_gradients = (
            conv2d_selected_output_channel_gradient_flops(
                batch=int(examples),
                input_channels=model.conv1.in_channels,
                height=28,
                width=28,
                kernel_height=3,
                kernel_width=3,
                active_channels=channels.get("conv1", model.conv1.out_channels if dense else 0),
                bias=True,
            )
            + conv2d_selected_output_channel_gradient_flops(
                batch=int(examples),
                input_channels=model.conv2.in_channels,
                height=14,
                width=14,
                kernel_height=3,
                kernel_width=3,
                active_channels=channels.get("conv2", model.conv2.out_channels if dense else 0),
                bias=True,
            )
            + selected_linear_row_gradient_flops(
                batch=int(examples),
                input_width=model.fc1.in_features,
                active_rows=rows.get("fc1", model.fc1.out_features if dense else 0),
                bias=True,
            )
            + selected_linear_row_gradient_flops(
                batch=int(examples),
                input_width=model.fc2.in_features,
                active_rows=rows.get("fc2", model.fc2.out_features if dense else 0),
                bias=True,
            )
        )
        activation_adjoint = (
            matrix_multiply_flops(int(examples), model.fc2.out_features, model.fc2.in_features)
            + relu_backward_flops(int(examples) * model.fc1.out_features)
            + matrix_multiply_flops(int(examples), model.fc1.out_features, 32 * 7 * 7)
            + conv2d_forward_flops(
                batch=int(examples),
                input_channels=model.conv2.in_channels,
                output_channels=model.conv2.out_channels,
                output_height=14,
                output_width=14,
                kernel_height=3,
                kernel_width=3,
                groups=model.conv2.groups,
                bias=False,
            )
            + relu_backward_flops(int(examples) * model.conv2.out_channels * 14 * 14)
            + relu_backward_flops(int(examples) * model.conv1.out_channels * 28 * 28)
        )
        backward = activation_adjoint + selected_parameter_gradients
        prefix = "vision_convnet"
        output_width = model.fc2.out_features
    else:
        raise CATConfigurationError("vision FLOP provider requires MNISTMLP or MNISTConvNet.")
    if activity_unknown:
        loss_flops = cross_entropy_forward_flops(int(examples), int(output_width))
        logit_backward = cross_entropy_logit_backward_flops(int(examples), int(output_width))
        recomputes_softmax = config.cat is not None or (
            config.control is not None and config.control.kind == "baseline_cpp"
        )
        operations = {
            f"{prefix}_forward": forward,
            f"{prefix}_loss": loss_flops,
            f"{prefix}_logit_backward": logit_backward,
        }
        owners = {
            f"{prefix}_forward": "forward",
            f"{prefix}_loss": "loss",
            f"{prefix}_logit_backward": "exact_values",
        }
        if recomputes_softmax:
            operations[f"{prefix}_softmax_recomputation"] = softmax_forward_flops(
                int(examples), int(output_width)
            )
            owners[f"{prefix}_softmax_recomputation"] = "exact_values"
        missing = [
            (f"{prefix}_selected_gradient", "exact_values", "selected membership is unavailable"),
            (f"{prefix}_exact_unscale_and_packing", "prepare_exact_values", "active-count facts are unavailable"),
            (f"{prefix}_optimiser_prepare", "optimizer_state", "active-count facts are unavailable"),
            (f"{prefix}_apply_update", "apply_update", "active-count facts are unavailable"),
        ]
        if _estimator_name(runtime, config) == "lowrank_diagonal":
            missing.extend((
                (f"{prefix}_estimator_query", "estimate_dormant", "active-count facts are unavailable"),
                (f"{prefix}_estimator_observe", "observe_active", "active-count facts are unavailable"),
            ))
        else:
            operations[f"{prefix}_estimator_query"] = 0
            operations[f"{prefix}_estimator_observe"] = 0
            owners[f"{prefix}_estimator_query"] = "estimate_dormant"
            owners[f"{prefix}_estimator_observe"] = "observe_active"
        return build_partial_step_flops(
            operation_flops=operations,
            operation_sections=owners,
            complete_sections=tuple(
                section for section in FLOP_SECTION_IDS
                if section not in {item[1] for item in missing}
            ),
            missing_components=tuple(missing),
            physical_norm_flops=(0 if float(config.training.grad_clip_norm) <= 0 else None),
        )
    estimator_args = dict(geometry=geometry, coordinate_count=coordinate_count,
        active_coordinates=active_coordinates, estimator=_estimator_name(runtime, config), rank=_cat_rank(config),
        config=config, runtime=runtime, observe_facts=observe_facts, query_facts=query_facts,
        update_rule=str(config.optimizer.rule))
    lowrank_missing = []
    if parameter_closure:
        diagnostics = getattr(selection, "diagnostics", None)
        estimator_flops = observe = None
        for part, section in (("query", "estimate_dormant"), ("observe", "observe_active")):
            reason = getattr(diagnostics, f"lre_{part}_error", None)
            if part == "observe" and observe_error is not None:
                reason = observe_error
            total = coordinate_count if coordinate_count is not None else geometry.total_coordinates
            applicable = (_estimator_name(runtime, config) == "lowrank_diagonal" and
                          (active_coordinates > 0 if part == "observe" else
                           total > active_coordinates and _cat_rank(config) > 0))
            try:
                if reason is not None and applicable:
                    raise LowRankFlopFactError(reason)
                query_value, observe_value = _cat_estimator_sections(**estimator_args, only=part)
            except LowRankFlopFactError as error:
                lowrank_missing.append((f"section_flops.{section}", section, str(error)))
            else:
                if part == "query":
                    estimator_flops = query_value
                else:
                    observe = observe_value
    else:
        estimator_flops, observe = _cat_estimator_sections(**estimator_args)
    total_coordinates = coordinate_count if coordinate_count is not None else geometry.total_coordinates
    dormant_coordinates = max(int(total_coordinates) - int(active_coordinates), 0)
    dormant_semantics = "none" if dormant_coordinates == 0 else (
        "logical_zero" if _estimator_name(runtime, config) == "zero" else "estimated"
    )
    update_rule = str(config.optimizer.rule)
    weight_decay = float(config.optimizer.weight_decay)
    decay_scope = str(config.optimizer.weight_decay_scope)
    clip_enabled = float(config.optimizer.grad_clip_norm) > 0.0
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
    logit_backward = cross_entropy_logit_backward_flops(int(examples), int(output_width))
    recomputes_softmax = config.cat is not None or (
        config.control is not None and config.control.kind == "baseline_cpp"
    )
    softmax_recomputation = softmax_forward_flops(int(examples), int(output_width)) if recomputes_softmax else 0
    if parameter_closure:
        operations = {
            "vision_convnet_conv1_forward": conv2d_forward_flops(
                batch=int(examples), input_channels=model.conv1.in_channels,
                output_channels=model.conv1.out_channels, output_height=28, output_width=28,
                kernel_height=3, kernel_width=3, groups=model.conv1.groups, bias=True),
            "vision_convnet_fc2_forward": linear_forward_flops(
                int(examples), model.fc2.in_features, model.fc2.out_features, bias=True),
            "vision_convnet_loss": cross_entropy_forward_flops(int(examples), int(output_width)),
            "vision_convnet_logit_backward": logit_backward,
            "vision_convnet_softmax_recomputation": softmax_recomputation,
            "vision_convnet_exact_unscale_and_packing": 0,
        }
        owners = {
            "vision_convnet_conv1_forward": "forward",
            "vision_convnet_fc2_forward": "forward",
            "vision_convnet_loss": "loss",
            "vision_convnet_logit_backward": "exact_values",
            "vision_convnet_softmax_recomputation": "exact_values",
            "vision_convnet_exact_unscale_and_packing": "prepare_exact_values",
        }
        if estimator_flops is not None:
            operations["vision_convnet_estimator_query"] = estimator_flops
            owners["vision_convnet_estimator_query"] = "estimate_dormant"
        if observe is not None:
            operations["vision_convnet_estimator_observe"] = observe
            owners["vision_convnet_estimator_observe"] = "observe_active"
        proved_channels = None if flop_facts is None else flop_facts.get("vision_closure_channels")
        realised_count = getattr(getattr(selection, "diagnostics", None), "active_count_device", None)
        expected_count = None
        if geometry is not None and closure_channels is not None:
            selected_ids = set(catalog if dense else getattr(selection.diagnostics, "selected_unit_ids", ()))
            expected_count = len(geometry.forced_indices) + sum(
                unit.coordinate_cost for unit in geometry.units if unit.unit_id in selected_ids)
        elif closure_state is not None and closure_channels is not None:
            selected_ids = set(catalog if dense else getattr(selection.diagnostics, "selected_unit_ids", ()))
            expected_count = closure_state["closure_forced"] + sum(
                size for unit_id, size in zip(catalog, closure_state["closure_sizes_host"], strict=True)
                if unit_id in selected_ids)
        closure_proved = (
            flop_facts is not None and flop_facts.get("vision_closure_valid") is True
            and type(proved_channels) is int and closure_channels is not None
            and 1 <= proved_channels <= model.conv2.out_channels
            and proved_channels == closure_channels
            and type(realised_count) is int and realised_count == expected_count
        )
        missing = list(lowrank_missing)
        if not closure_proved:
            missing.extend([
            ("vision_parameter_closure_forward", "forward",
             "selected coordinate and forward channel membership is unavailable or invalid"),
            ("vision_parameter_closure_exact_values", "exact_values",
             "selected coordinate and forward channel membership is unavailable or invalid")])
        if closure_proved:
            batch = int(examples)
            k = proved_channels
            exact_operations = {
                "vision_closure_fc2_input_adjoint": matrix_multiply_flops(batch, model.fc2.out_features, model.fc2.in_features),
                "vision_closure_fc1_relu_adjoint": relu_backward_flops(batch * model.fc1.out_features),
                "vision_closure_fc1_input_adjoint": matrix_multiply_flops(batch, model.fc1.out_features, 49 * k),
                "vision_closure_pool2_scatter": relu_backward_flops(batch * k * 49),
                "vision_closure_conv2_relu_adjoint": relu_backward_flops(batch * k * 14 * 14),
                "vision_closure_conv2_input_adjoint": conv2d_forward_flops(
                    batch=batch, input_channels=model.conv2.in_channels, output_channels=k,
                    output_height=14, output_width=14, kernel_height=3, kernel_width=3,
                    groups=model.conv2.groups, bias=False),
                "vision_closure_pool1_scatter": relu_backward_flops(batch * model.conv1.out_channels * 14 * 14),
                "vision_closure_conv1_relu_adjoint": relu_backward_flops(batch * model.conv1.out_channels * 28 * 28),
                "vision_closure_conv1_gradient": conv2d_selected_output_channel_gradient_flops(
                    batch=batch, input_channels=model.conv1.in_channels, height=28, width=28,
                    kernel_height=3, kernel_width=3, active_channels=model.conv1.out_channels, bias=True),
                "vision_closure_conv2_gradient": conv2d_selected_output_channel_gradient_flops(
                    batch=batch, input_channels=model.conv2.in_channels, height=14, width=14,
                    kernel_height=3, kernel_width=3, active_channels=k, bias=True),
                "vision_closure_fc1_gradient": selected_linear_row_gradient_flops(
                    batch=batch, input_width=49 * k, active_rows=model.fc1.out_features, bias=True),
                "vision_closure_fc2_gradient": selected_linear_row_gradient_flops(
                    batch=batch, input_width=model.fc2.in_features, active_rows=model.fc2.out_features, bias=True),
            }
            operations.update(exact_operations)
            owners.update({name: "exact_values" for name in exact_operations})
        if optimiser is None:
            missing.extend((("vision_optimiser_state_facts", "optimizer_state", "completed optimiser facts are unavailable"),
                            ("vision_optimiser_apply_facts", "apply_update", "completed optimiser facts are unavailable")))
        else:
            operations.update(vision_convnet_optimiser_prepare=optimiser["optimizer_state"],
                              vision_convnet_apply_update=optimiser["apply_update"])
            owners.update(vision_convnet_optimiser_prepare="optimizer_state", vision_convnet_apply_update="apply_update")
        if closure_proved:
            operations["vision_convnet_conv2_forward"] = conv2d_forward_flops(
                batch=int(examples), input_channels=model.conv2.in_channels,
                output_channels=closure_channels, output_height=14, output_width=14,
                kernel_height=3, kernel_width=3, groups=model.conv2.groups, bias=True)
            operations["vision_convnet_fc1_forward"] = linear_forward_flops(
                int(examples), 49 * closure_channels, model.fc1.out_features, bias=True)
            owners["vision_convnet_conv2_forward"] = "forward"
            owners["vision_convnet_fc1_forward"] = "forward"
        if not missing and physical_norm_flops is not None:
            return build_step_flops(operation_flops=operations, operation_sections=owners,
                                    physical_norm_flops=physical_norm_flops)
        return build_partial_step_flops(
            operation_flops=operations, operation_sections=owners,
            complete_sections=tuple(section for section in FLOP_SECTION_IDS if section not in {item[1] for item in missing}),
            missing_components=tuple(missing), physical_norm_flops=physical_norm_flops)
    return _compose_step_flops(
        forward=forward,
        loss=cross_entropy_forward_flops(int(examples), int(output_width)),
        backward=backward + logit_backward + softmax_recomputation,
        exact_update=0,
        estimate=estimator_flops,
        optimizer_state=None if optimiser is None else optimiser["optimizer_state"],
        apply_update=None if optimiser is None else optimiser["apply_update"],
        observe=observe,
        operation_prefix=prefix,
        physical_norm_flops=physical_norm_flops,
    )


def build_mnist_data(config: Any) -> tuple[Any, Any]:
    """Build the canonical complete train and test loaders."""

    _require_vision_image_data_config(
        config,
        allowed_use_cases={"linear_mnist", "heldout_linear_mnist", "mnist_mlp", "mnist_convnet"},
    )
    return build_linear_image_data(config, dataset_name="MNIST")


def build_student_mnist49_data(config: Any) -> tuple[Any, Any]:
    """Build canonical MNIST loaders while retaining the final short training batch."""

    _require_student_mnist49_config(config)
    return build_linear_image_data(
        config,
        dataset_name="MNIST",
        drop_last_train=False,
    )


def _vision_data_path(value: str | Path) -> Path:
    """Resolve configured vision inputs relative to the repository root."""
    path = Path(value)
    return path if path.is_absolute() else Path(__file__).resolve().parents[3] / path


def _verify_vision_raw_data(config: Any, dataset_name: str, *, manifest_sha256: str | None = None,
                            require_raw_order: bool = False) -> dict[str, Any]:
    """Capture and verify canonical prepared files for one vision dataset."""

    names = ("train-images-idx3-ubyte", "train-labels-idx1-ubyte",
             "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte")
    raw_paths = tuple(f"{dataset_name}/raw/{name}" for name in names)
    provenance_path = f"{dataset_name}/provenance.json"
    paths = (*raw_paths, provenance_path)
    manifest_name = {"MNIST": "mnist", "FashionMNIST": "fashion_mnist"}[dataset_name]
    revision_prefix = {"MNIST": "torchvision-mnist-", "FashionMNIST": "torchvision-fashion-mnist-"}[dataset_name]
    try:
        manifest_bytes = _vision_data_path(config.data.prepared_manifest).read_bytes()
        digest = sha256_file(_vision_data_path(config.data.prepared_manifest))
        if manifest_sha256 is not None and digest != manifest_sha256:
            raise ValueError("manifest digest mismatch")
        manifest = json.loads(manifest_bytes)
        entries = manifest["datasets"]
        if manifest["format_version"] != "cat_prepared_data_v1" or not isinstance(entries, list):
            raise ValueError("invalid manifest")
        matches = [entry for entry in entries if isinstance(entry, Mapping) and entry.get("name") == manifest_name]
        if len(matches) != 1:
            raise ValueError("invalid dataset entry")
        entry = matches[0]
        hashes = entry["sha256"]
        relative_paths = entry.get("relative_paths")
        if (not isinstance(entry.get("revision"), str)
                or not entry["revision"].startswith(revision_prefix)
                or not isinstance(relative_paths, list) or len(relative_paths) != len(paths)
                or not all(isinstance(path, str) for path in relative_paths)
                or set(relative_paths) != set(paths) or relative_paths[-1] != provenance_path
                or (require_raw_order and relative_paths != list(paths))
                or not isinstance(hashes, Mapping) or set(hashes) != set(paths)
                or any(not isinstance(value, str) or len(value) != 64
                       or any(char not in "0123456789abcdef" for char in value)
                       for value in hashes.values())):
            raise ValueError("invalid manifest dataset paths or digests")
        root = _vision_data_path(config.data.root)
        provenance_bytes = (root / provenance_path).read_bytes()
        if sha256_file(root / provenance_path) != hashes[provenance_path]:
            raise ValueError("prepared provenance digest mismatch")
        prepared = json.loads(provenance_bytes)
        raw = {path: sha256_file(root / path) for path in raw_paths}
        if (any(raw[path] != hashes[path] for path in raw_paths)
                or prepared.get("dataset") != manifest_name
                or prepared.get("downloaded_file_digests") != raw):
            raise ValueError("prepared data digest mismatch")
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        raise CATConfigurationError(f"{dataset_name} prepared-data identity is invalid.") from exc
    return {"dataset": dataset_name, "manifest_sha256": digest, "raw_sha256": raw}


def _verify_vision_tensors(dataset: Any, *, dataset_name: str, split: str,
                           identity: Mapping[str, Any], count: int) -> None:
    """Compare loaded CPU tensors with the captured IDX byte digests."""

    images = getattr(dataset, "data", None)
    labels = getattr(dataset, "targets", None)
    if (not isinstance(images, torch.Tensor) or images.device.type != "cpu"
            or images.dtype != torch.uint8 or tuple(images.shape) != (count, 28, 28)
            or not images.is_contiguous() or not isinstance(labels, torch.Tensor)
            or labels.device.type != "cpu" or labels.dtype != torch.int64
            or tuple(labels.shape) != (count,) or not labels.is_contiguous()):
        raise CATConfigurationError(f"{dataset_name} {split} loaded tensors are invalid.")
    if int(labels.min().item()) < 0 or int(labels.max().item()) > 9:
        raise CATConfigurationError(f"{dataset_name} {split} labels are invalid.")
    prefix = "train" if split == "train" else "t10k"
    image_hash = hashlib.sha256(struct.pack(">IIII", 2051, count, 28, 28))
    image_bytes = memoryview(images.numpy()).cast("B")
    for offset in range(0, len(image_bytes), 1024 * 1024):
        image_hash.update(image_bytes[offset:offset + 1024 * 1024])
    label_hash = hashlib.sha256(struct.pack(">II", 2049, count))
    for offset in range(0, count, 65536):
        label_hash.update(memoryview(labels[offset:offset + 65536].to(torch.uint8).numpy()))
    raw = identity["raw_sha256"]
    if (identity.get("dataset") != dataset_name
            or image_hash.hexdigest() != raw[f"{dataset_name}/raw/{prefix}-images-idx3-ubyte"]
            or label_hash.hexdigest() != raw[f"{dataset_name}/raw/{prefix}-labels-idx1-ubyte"]):
        raise CATConfigurationError(f"{dataset_name} {split} loaded tensors do not match prepared data.")


def build_linear_image_data(
    config: Any,
    *,
    dataset_name: str,
    drop_last_train: bool = False,
) -> tuple[Any, Any]:
    """Build complete canonical train/test loaders for the linear image protocols."""

    manifest = _vision_data_path(config.data.prepared_manifest)
    if not path_is_file(manifest):
        raise FileNotFoundError(
            f"Prepared real {dataset_name} manifest is required at {manifest.as_posix()}; "
            "silent download and synthetic data are unsupported."
        )
    vision_raw_data_identity = _verify_vision_raw_data(config, dataset_name)
    try:
        from torch.utils.data import DataLoader, RandomSampler, Subset
        from torchvision import datasets, transforms
    except ModuleNotFoundError as exc:
        raise CATConfigurationError("torchvision is required for real MNIST loading.") from exc

    seed = int(config.experiment.seed)
    train_generator = torch.Generator()
    train_generator.manual_seed(_derive_linear_image_seed(seed, "dataloader_order", 0))
    eval_generator = torch.Generator()
    eval_generator.manual_seed(_derive_linear_image_seed(seed, "dataloader_order", 0))

    root = str(_vision_data_path(config.data.root))
    transform = transforms.ToTensor()
    try:
        dataset_type = getattr(datasets, dataset_name)
        train = dataset_type(root=root, train=True, transform=transform, download=False)
        test = dataset_type(root=root, train=False, transform=transform, download=False)
    except RuntimeError as exc:
        raise FileNotFoundError(
            f"Prepared real {dataset_name} files are required under {root!r}; "
            "download=False is enforced for validation."
        ) from exc

    for split, dataset, expected in (("train", train, 60000), ("test", test, 10000)):
        actual = len(dataset)
        if actual != expected:
            raise CATConfigurationError(
                f"{dataset_name} {split} split requires {expected} examples, got {actual}."
            )
        _verify_vision_tensors(dataset, dataset_name=dataset_name, split=split,
                               identity=vision_raw_data_identity, count=expected)

    if config.data.subset is not None:
        domain = "fashion_mnist" if dataset_name == "FashionMNIST" else "mnist"
        train = Subset(train, subset_indices(config.data, "train_examples", len(train),
                                             root_seed=seed, domain=f"{domain}_train"))
        test = Subset(test, subset_indices(config.data, "val_examples", len(test),
                                           root_seed=seed, domain=f"{domain}_validation"))

    loader_kwargs = {
        "num_workers": config.data.num_workers,
        "pin_memory": config.data.pin_memory,
        "persistent_workers": config.data.num_workers > 0,
    }
    train_loader = _EpochSeededLinearImageLoader(
        DataLoader(
            train,
            batch_size=config.data.batch_size,
            sampler=RandomSampler(train, generator=train_generator),
            drop_last=bool(drop_last_train),
            **loader_kwargs,
        ),
        generator=train_generator,
        root_seed=seed,
    )
    train_loader.vision_raw_data_identity = vision_raw_data_identity
    eval_loader = DataLoader(
        test,
        batch_size=config.data.eval_batch_size,
        shuffle=False,
        drop_last=False,
        generator=eval_generator,
        **loader_kwargs,
    )
    return train_loader, eval_loader


def _build_linear_geometry(model: nn.Module, config: Any) -> _Geometry:
    """Emit deterministic linear-row natural-component units."""

    _require_linear_image_config(
        config,
        allowed_use_cases={"linear_mnist", "fashion_linear", "heldout_linear_mnist"},
    )
    if not isinstance(model, MNISTLinear):
        raise CATConfigurationError("WS005/P038 supports only MNISTLinear parameter maps.")
    weight = model.linear.weight
    bias = model.linear.bias
    if weight.shape != (LINEAR_MNIST_OUTPUT_DIM, LINEAR_MNIST_INPUT_DIM) or bias is None:
        raise CATConfigurationError("MNISTLinear must be a 784-to-10 biased linear classifier.")
    if tuple(bias.shape) != (LINEAR_MNIST_OUTPUT_DIM,):
        raise CATConfigurationError("MNISTLinear bias must contain ten coordinates.")
    entries = (
        _ParameterEntry(
            name="linear.weight",
            param_id=0,
            storage_id="storage_0",
            offset_start=0,
            offset_end=7840,
            shape=(10, 784),
            dtype=weight.dtype,
            device=weight.device,
            requires_grad=bool(weight.requires_grad),
            frozen=not bool(weight.requires_grad),
            cat_managed=True,
            forced_active=False,
            family=config.use_case.name,
            parameter_group="decay",
            aliases=(),
        ),
        _ParameterEntry(
            name="linear.bias",
            param_id=1,
            storage_id="storage_1",
            offset_start=7840,
            offset_end=7850,
            shape=(10,),
            dtype=bias.dtype,
            device=bias.device,
            requires_grad=bool(bias.requires_grad),
            frozen=not bool(bias.requires_grad),
            cat_managed=True,
            forced_active=False,
            family=config.use_case.name,
            parameter_group="no_decay",
            aliases=(),
        ),
    )
    units = tuple(
        _CATUnit(
            unit_id=f"linear_row:{row}",
            family="linear_row",
            flat_start=None,
            flat_stop=None,
            flat_indices=tuple((*range(row * 784, (row + 1) * 784), 7840 + row)),
            coordinate_cost=785,
            closure_dependencies=("logits", "target", "input_flat"),
            forced_active=False,
            sparsify_enabled=True,
            native_capabilities=(
                "linear_full_row_backward_values",
                "linear_selected_row_backward_values",
            ),
        )
        for row in range(10)
    )
    _digest_payload = {
            "protocol_id": config.use_case.protocol_id,
            "use_case": config.use_case.name,
            "model": "MNISTLinear",
        "units": [
            {
                "unit_id": unit.unit_id,
                "family": unit.family,
                "flat_indices": unit.flat_indices,
                "native_capabilities": unit.native_capabilities,
            }
            for unit in units
        ],
    }
    trainable = tuple(range(LINEAR_MNIST_COORDINATES))
    registrations = tuple(model.named_parameters(remove_duplicate=False))
    return _Geometry(
        gradient_model=model,
        parameter_bindings=capture_parameter_bindings(model, registrations),
        entries=entries,
        units=units,
        total_coordinates=LINEAR_MNIST_COORDINATES,
        trainable_indices=trainable,
        forced_indices=(),
        candidate_indices=trainable,
        metadata={
            "protocol_id": config.use_case.protocol_id,
            "use_case": config.use_case.name,
            "row_unit_count": 10,
            "row_unit_size": 785,
            "coordinate_order": "linear.weight row-major then linear.bias",
        },
    )


def _build_student_mnist49_geometry(
    model: StudentMNIST49Linear,
    config: Any,
) -> _Geometry:
    """Emit ten complete 49-weight-plus-bias output-row units."""

    _require_student_mnist49_config(config)
    if not isinstance(model, StudentMNIST49Linear):
        raise CATConfigurationError("student_mnist49 requires StudentMNIST49Linear.")
    weight = model.linear.weight
    bias = model.linear.bias
    if tuple(weight.shape) != (STUDENT_MNIST49_OUTPUT_DIM, STUDENT_MNIST49_INPUT_DIM):
        raise CATConfigurationError("MNIST49 linear weight must have shape [10,49].")
    if bias is None or tuple(bias.shape) != (STUDENT_MNIST49_OUTPUT_DIM,):
        raise CATConfigurationError("MNIST49 linear bias must contain ten coordinates.")
    bias_start = STUDENT_MNIST49_OUTPUT_DIM * STUDENT_MNIST49_INPUT_DIM
    entries = (
        _ParameterEntry(
            name="linear.weight",
            param_id=0,
            storage_id="storage_0",
            offset_start=0,
            offset_end=bias_start,
            shape=(STUDENT_MNIST49_OUTPUT_DIM, STUDENT_MNIST49_INPUT_DIM),
            dtype=weight.dtype,
            device=weight.device,
            requires_grad=bool(weight.requires_grad),
            frozen=not bool(weight.requires_grad),
            cat_managed=True,
            forced_active=False,
            family=config.use_case.name,
            parameter_group="decay",
            aliases=(),
        ),
        _ParameterEntry(
            name="linear.bias",
            param_id=1,
            storage_id="storage_1",
            offset_start=bias_start,
            offset_end=STUDENT_MNIST49_COORDINATES,
            shape=(STUDENT_MNIST49_OUTPUT_DIM,),
            dtype=bias.dtype,
            device=bias.device,
            requires_grad=bool(bias.requires_grad),
            frozen=not bool(bias.requires_grad),
            cat_managed=True,
            forced_active=False,
            family=config.use_case.name,
            parameter_group="no_decay",
            aliases=(),
        ),
    )
    units = tuple(
        _CATUnit(
            unit_id=f"linear_row:{row}",
            family="linear_row",
            flat_start=None,
            flat_stop=None,
            flat_indices=tuple(
                (*range(row * STUDENT_MNIST49_INPUT_DIM, (row + 1) * STUDENT_MNIST49_INPUT_DIM), bias_start + row)
            ),
            coordinate_cost=STUDENT_MNIST49_INPUT_DIM + 1,
            closure_dependencies=("logits", "target", "pooled_lifted_input"),
            forced_active=False,
            sparsify_enabled=True,
            native_capabilities=(
                "linear_full_row_backward_values",
                "linear_selected_row_backward_values",
            ),
        )
        for row in range(STUDENT_MNIST49_OUTPUT_DIM)
    )
    _digest_payload = {
        "protocol_id": config.use_case.protocol_id,
        "use_case": config.use_case.name,
        "model": "StudentMNIST49Linear",
        "units": [
            {
                "unit_id": unit.unit_id,
                "flat_indices": unit.flat_indices,
                "coordinate_cost": unit.coordinate_cost,
            }
            for unit in units
        ],
    }
    trainable = tuple(range(STUDENT_MNIST49_COORDINATES))
    registrations = tuple(model.named_parameters(remove_duplicate=False))
    return _Geometry(
        gradient_model=model,
        parameter_bindings=capture_parameter_bindings(model, registrations),
        entries=entries,
        units=units,
        total_coordinates=STUDENT_MNIST49_COORDINATES,
        trainable_indices=trainable,
        forced_indices=(),
        candidate_indices=trainable,
        metadata={
            "protocol_id": config.use_case.protocol_id,
            "use_case": config.use_case.name,
            "row_unit_count": STUDENT_MNIST49_OUTPUT_DIM,
            "row_unit_size": STUDENT_MNIST49_INPUT_DIM + 1,
            "coordinate_order": "linear.weight row-major then linear.bias",
            "measured_transform": "avg_pool_4x4_stride4_plus_2^-10_image_mean",
        },
    )


def _build_vision_geometry(model: nn.Module, config: Any) -> _Geometry:
    """Emit deterministic MLP/ConvNet natural units for inactive support entries."""

    _require_vision_image_model_config(
        config,
        allowed_use_cases={"mnist_mlp", "fashion_mlp", "mnist_convnet", "fashion_convnet"},
    )
    registrations = tuple(model.named_parameters(remove_duplicate=False))
    entries, spans_by_name, total = _parameter_entries(model, config.use_case.name, registrations)
    trainable = tuple(range(total))
    if isinstance(model, MNISTMLP):
        surface = _selector_unit(config, default="linear_row")
        if surface != "linear_row":
            raise CATConfigurationError("MNIST/Fashion MLP supports selector.unit='linear_row' only.")
        units = _mlp_linear_row_units(model, spans_by_name)
        model_id = "MNISTMLP"
        forced_indices: tuple[int, ...] = ()
    elif isinstance(model, MNISTConvNet):
        surface = _selector_unit(config, default="convnet_natural_component")
        if surface == "convnet_natural_component":
            units = _convnet_natural_component_units(model, spans_by_name)
            forced_indices = ()
        elif surface == "conv_out_channel":
            units = _convnet_final_channel_units(model, spans_by_name)
            unit_indices = {index for unit in units for index in unit.flat_indices}
            forced_indices = tuple(index for index in trainable if index not in unit_indices)
        else:
            raise CATConfigurationError(
                "MNIST/Fashion ConvNet supports selector.unit in "
                "{'convnet_natural_component', 'conv_out_channel'}."
            )
        model_id = "MNISTConvNet"
    else:
        raise CATConfigurationError("Vision image parameter mapping requires MNISTMLP or MNISTConvNet.")

    unit_indices = tuple(index for unit in units for index in unit.flat_indices)
    candidate_indices = tuple(sorted(unit_indices))
    if any(left == right for left, right in zip(candidate_indices, candidate_indices[1:], strict=False)):
        raise CATConfigurationError("Vision image natural units overlap.")
    if any(index in forced_indices for index in candidate_indices):
        raise CATConfigurationError("Vision image forced and candidate coordinates overlap.")
    if tuple(sorted((*candidate_indices, *forced_indices))) != tuple(sorted(trainable)):
        raise CATConfigurationError("Vision image natural units do not cover trainable coordinates.")
    _digest_payload = {
        "protocol_id": config.use_case.protocol_id,
        "use_case": config.use_case.name,
        "model": model_id,
        "surface": surface,
        "units": [
            {
                "unit_id": unit.unit_id,
                "family": unit.family,
                "flat_indices": unit.flat_indices,
                "forced_active": unit.forced_active,
            }
            for unit in units
        ],
        "forced_indices": forced_indices,
    }
    return _Geometry(
        gradient_model=model,
        parameter_bindings=capture_parameter_bindings(model, registrations),
        entries=entries,
        units=tuple(units),
        total_coordinates=total,
        trainable_indices=trainable,
        forced_indices=forced_indices,
        candidate_indices=candidate_indices,
        metadata={
            "protocol_id": config.use_case.protocol_id,
            "use_case": config.use_case.name,
            "model": model_id,
            "surface": surface,
            "unit_count": len(units),
            "forced_coordinate_count": len(forced_indices),
            "coordinate_order": "named_parameters row-major",
        },
    )


def linear_row_selected_gradient_reference(*args: Any, **kwargs: Any) -> Any:
    """Compute selected softmax-linear values for any closed row-shaped protocol."""

    input_flat, logits, target, active_indices, active_count, values_out = args
    del kwargs
    if input_flat.ndim != 2 or logits.ndim != 2 or input_flat.shape[0] != logits.shape[0]:
        raise CATConfigurationError("linear-row reference requires aligned rank-two inputs/logits.")
    input_dim = int(input_flat.shape[1])
    output_dim = int(logits.shape[1])
    coordinate_count = output_dim * input_dim + output_dim
    bias_start = output_dim * input_dim
    if values_out.numel() < active_indices.numel():
        raise CATConfigurationError("linear-row reference output capacity is insufficient.")
    if not isinstance(active_count, torch.Tensor) or active_count.numel() != 1:
        raise CATConfigurationError("active_count must be a scalar device tensor.")
    if active_count.device != active_indices.device:
        raise CATConfigurationError("active_count and active_indices must use the same device.")
    positions = torch.arange(active_indices.numel(), device=active_indices.device)
    valid = positions < active_count.reshape(())
    safe_indices = torch.where(valid, active_indices, torch.zeros_like(active_indices))
    valid_values = safe_indices[valid]
    valid_bounds = (valid_values >= 0) & (valid_values < coordinate_count)
    if active_count.device.type == "cuda":
        torch._assert_async(torch.ge(active_count.reshape(()), 0))
        torch._assert_async(torch.le(active_count.reshape(()), coordinate_count))
        torch._assert_async(torch.all(valid_bounds))
    elif not bool(torch.all(valid_bounds)) or not bool(
        torch.logical_and(active_count >= 0, active_count <= coordinate_count)
    ):
        raise CATConfigurationError("active_count or active_indices is outside the linear-row coordinate domain.")
    probabilities = logits.softmax(dim=1)
    one_hot = nn.functional.one_hot(target, num_classes=output_dim).to(
        dtype=probabilities.dtype
    )
    dy = (probabilities - one_hot) / float(target.numel())
    flat = safe_indices.clamp(min=0, max=coordinate_count - 1)
    is_bias = flat >= bias_start
    bias_values = dy[:, (flat - bias_start).clamp(min=0)].sum(dim=0)
    row = (flat // input_dim).clamp(max=output_dim - 1)
    feature = (flat % input_dim).clamp(max=input_dim - 1)
    weight_values = (dy[:, row] * input_flat[:, feature]).sum(dim=0)
    values_out[: active_indices.numel()].masked_scatter_(
        valid,
        torch.where(is_bias, bias_values, weight_values)[valid],
    )
    return values_out


def build_mnist_workload(config: Any, *, recorder_factory: Any | None = None) -> Workload:
    """Build one validated MNIST protocol workload."""

    if config.use_case.name == "student_mnist49":
        workload = build_student_mnist49_workload(config, recorder_factory=recorder_factory)
        return _with_mnist_checkpoints(config, workload, name_prefix="student_mnist49")
    if config.use_case.name == "mnist_mlp":
        workload = build_vision_image_workload(
            config,
            dataset_name="MNIST",
            model_factory=MNISTMLP,
            data_builder=build_mnist_data,
            allowed_use_cases={"mnist_mlp"},
            recorder_factory=recorder_factory,
        )
        return _with_mnist_checkpoints(config, workload, name_prefix="mnist_mlp")
    if config.use_case.name == "mnist_convnet":
        workload = build_vision_image_workload(
            config,
            dataset_name="MNIST",
            model_factory=MNISTConvNet,
            data_builder=build_mnist_data,
            allowed_use_cases={"mnist_convnet"},
            recorder_factory=recorder_factory,
        )
        return _with_mnist_checkpoints(config, workload, name_prefix="mnist_convnet")
    if config.use_case.name not in {"linear_mnist", "heldout_linear_mnist"}:
        raise CATConfigurationError(
            "MNIST workload has no implementation for use_case.name="
            f"{config.use_case.name!r}."
        )
    workload = build_linear_image_workload(
        config,
        dataset_name="MNIST",
        model_factory=MNISTLinear,
        data_builder=build_mnist_data,
        allowed_use_cases={"linear_mnist", "heldout_linear_mnist"},
        recorder_factory=recorder_factory,
    )
    if config.use_case.name == "heldout_linear_mnist":
        return workload
    return _with_mnist_checkpoints(config, workload, name_prefix="mnist_linear")


def _with_mnist_checkpoints(
    config: Any,
    workload: Workload,
    *,
    name_prefix: str,
) -> Workload:
    """Attach MNIST checkpoint schedule, writer, and post-range metric rows."""

    evaluator = workload.evaluator
    if evaluator is not None:
        def evaluate_with_model_digest() -> dict[str, Any]:
            """Attach the current confirmed model state to terminal evaluation."""
            from experiments.outputs import state_digest

            metrics = dict(evaluator())
            metrics["model_state_sha256"] = state_digest(workload.model.state_dict())
            return metrics

        workload.evaluator = evaluate_with_model_digest

    schedule = _mnist_checkpoint_schedule(config, workload)
    workload.snapshot_after_steps = schedule
    workload.snapshot_writer = scientific_snapshot_writer(
        config=config,
        model=workload.model,
        runtime_getter=lambda: workload.metadata.get("cat_runtime"),
        planned_optimizer_steps=vision_planned_steps(config, len(workload.train_loader)),
        name_prefix=name_prefix,
        evaluation_role_prefix=f"{name_prefix}_checkpoint",
    )
    workload.evaluate_after_training_range = _mnist_checkpoint_evaluator(
        config=config,
        workload=workload,
        schedule=schedule,
    )
    return workload


def _mnist_checkpoint_schedule(config: Any, workload: Workload) -> dict[int, str]:
    """Return stable completed-step epoch checkpoints for MNIST."""

    return _mnist_checkpoint_schedule_for_steps(config, len(workload.train_loader))


def _mnist_checkpoint_schedule_for_steps(config: Any, steps_per_epoch: int) -> dict[int, str]:
    """Return the MNIST checkpoint schedule from loader size and config alone."""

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


def _mnist_checkpoint_evaluator(
    *,
    config: Any,
    workload: Workload,
    schedule: Mapping[int, str],
) -> Any:
    """Return a post-range evaluator that loads saved MNIST snapshots."""

    def _evaluate_checkpoints(
        *,
        result_dir: Path,
        terminal_metadata: Any,
        completed_steps: int,
    ) -> Mapping[str, Any]:
        """Implement the evaluate checkpoints operation for the supplied inputs."""
        if type(completed_steps) is not int or completed_steps < 0:
            raise ValueError("MNIST completed step count must be a nonnegative integer")
        expected = [(step, label) for step, label in sorted(schedule.items()) if step <= completed_steps]
        root = Path(result_dir).resolve()
        snapshot_root = (Path(result_dir) / "snapshots").resolve()
        index_path = (Path(result_dir) / "snapshots" / "index.json").resolve()
        if not snapshot_root.is_relative_to(root) or not index_path.is_relative_to(snapshot_root):
            raise ValueError("MNIST snapshot index is outside the result directory")
        parent_path = os.path.join(os_path(root), "snapshots")
        try:
            os.lstat(parent_path)
        except FileNotFoundError:
            if not expected:
                return {}
            raise
        if not stat.S_ISDIR(os.stat(parent_path).st_mode):
            raise ValueError("MNIST snapshot directory is not a directory")
        index_name = os.path.join(os_path(snapshot_root), "index.json")
        try:
            os.lstat(index_name)
        except FileNotFoundError:
            if not expected:
                return {}
            raise
        snapshot_index = _read_snapshot_index(Path(result_dir))
        if not isinstance(snapshot_index, Mapping) or snapshot_index.get("format") != "cat_snapshot_index":
            raise ValueError("MNIST snapshot index has an invalid format")
        indexed_rows = snapshot_index.get("snapshots")
        if not isinstance(indexed_rows, list) or any(not isinstance(row, Mapping) for row in indexed_rows):
            raise ValueError("MNIST snapshot index has malformed rows")
        for row in indexed_rows:
            step = row.get("step")
            if type(step) is not int or step <= 0:
                raise ValueError("MNIST snapshot index has invalid step")
            if step > completed_steps:
                raise ValueError("MNIST snapshot index exceeds confirmed prefix")
        scheduled_ids = set(schedule.values())
        if len(scheduled_ids) != len(schedule):
            raise ValueError("MNIST checkpoint schedule has duplicate identities")
        scheduled_rows = tuple(row for row in indexed_rows if row.get("checkpoint_id") in scheduled_ids)
        ids = [row["checkpoint_id"] for row in scheduled_rows]
        if len(ids) != len(set(ids)):
            raise ValueError("MNIST checkpoint index has duplicate scheduled identities")
        snapshot_dir = (Path(result_dir) / "snapshots").resolve()
        indexed_paths: list[dict[str, Path]] = []
        for row in indexed_rows:
            row_paths: dict[str, Path] = {}
            for field in ("path",):
                if field not in row:
                    continue
                value = row[field]
                if not isinstance(value, str) or not value or Path(value).is_absolute():
                    raise ValueError(f"MNIST snapshot index has invalid {field}")
                resolved = (Path(result_dir) / value).resolve()
                if not resolved.is_relative_to(snapshot_dir):
                    raise ValueError(f"MNIST snapshot index has invalid {field}")
                row_paths[field] = resolved
            indexed_paths.append(row_paths)
        for index, completion in enumerate(indexed_rows):
            if completion.get("checkpoint_id") not in scheduled_ids:
                continue
            for field in ("name", "evaluation_role"):
                value = completion.get(field)
                if not isinstance(value, str) or not value:
                    raise ValueError(f"MNIST checkpoint has invalid {field}")
            row_paths = indexed_paths[index]
            if set(row_paths) != {"path"}:
                raise ValueError("MNIST checkpoint has inconsistent paths")
            for other_index, row in enumerate(indexed_rows):
                if other_index == index:
                    continue
                if row.get("name") == completion["name"]:
                    raise ValueError("MNIST checkpoint has a duplicate name")
                if set(row_paths.values()) & set(indexed_paths[other_index].values()):
                    raise ValueError("MNIST checkpoint has a duplicate path")
        expected_ids = {label for _, label in expected}
        completion_rows = tuple(row for row in scheduled_rows if row["checkpoint_id"] in expected_ids)
        if [row["checkpoint_id"] for row in completion_rows] != [label for _, label in expected]:
            raise ValueError("MNIST checkpoint completions do not match the confirmed schedule")
        if not expected:
            return {}
        provenance = getattr(terminal_metadata, "provenance", None)
        digest = provenance.get("resolved_toml_sha256") if isinstance(provenance, Mapping) else None
        if (not isinstance(digest, str) or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)):
            raise ValueError("MNIST checkpoint producer has invalid terminal digest")
        source = getattr(config, "source_config", None)
        if not isinstance(source, (str, Path)) or not str(source):
            raise ValueError("MNIST checkpoint producer has invalid source config")
        producer = {"producer_result": Path(result_dir).as_posix(),
                    "producer_config": Path(source).as_posix(),
                    "producer_resolved_toml_sha256": digest}
        for row in scheduled_rows:
            for field, value in producer.items():
                if row.get(field) != value:
                    raise ValueError(f"MNIST checkpoint producer mismatch for {field}")
        paths: set[Path] = set()
        for (step, label), row in zip(expected, completion_rows):
            for field in ("step", "completed_global_step"):
                if type(row.get(field)) is not int or row[field] != step:
                    raise ValueError(f"MNIST checkpoint {label} has invalid {field}")
            epoch = int(label.removeprefix("epoch_")) if label.startswith("epoch_") else step
            for field in ("epoch",):
                if type(row.get(field)) is not int or row[field] != epoch:
                    raise ValueError(f"MNIST checkpoint {label} has invalid {field}")
            path = row.get("path")
            if not isinstance(path, str) or not path or "snapshot_path" in row:
                raise ValueError(f"MNIST checkpoint {label} has invalid path")
            relative = Path(path)
            snapshot_dir = (Path(result_dir) / "snapshots").resolve()
            resolved = (Path(result_dir) / relative).resolve()
            if (relative.is_absolute() or relative.as_posix() != path
                    or not resolved.is_relative_to(snapshot_dir) or resolved in paths):
                raise ValueError(f"MNIST checkpoint {label} has invalid or duplicate path")
            paths.add(resolved)
            if type(row.get("byte_length")) is not int:
                raise ValueError(f"MNIST checkpoint {label} is missing or has invalid length")
            if not isinstance(row.get("sha256"), str) or "snapshot_sha256" in row:
                raise ValueError(f"MNIST checkpoint {label} has invalid digest")
        for (_, label), row in zip(expected, completion_rows):
            resolved = (Path(result_dir) / row["path"]).resolve()
            if not path_is_file(resolved) or type(row.get("byte_length")) is not int:
                raise ValueError(f"MNIST checkpoint {label} is missing or has invalid length")
            if os.stat(os_path(resolved)).st_size != row["byte_length"] or "snapshot_sha256" in row:
                raise ValueError(f"MNIST checkpoint {label} has invalid file evidence")
            if not isinstance(row.get("sha256"), str) or sha256_file(resolved) != row["sha256"]:
                raise ValueError(f"MNIST checkpoint {label} has invalid digest")
        quality_rows = _mnist_checkpoint_quality_rows(
            workload=workload,
            result_dir=Path(result_dir),
            completion_rows=completion_rows,
            validation_max_batches=int(config.training.validation_max_batches),
            test_metrics=getattr(getattr(config, "use_case", None), "protocol_id", None) == "student_mnist49",
        )
        return {
            "_checkpoint_metric_rows": checkpoint_metric_rows_from_snapshot_evidence(
                completion_rows=completion_rows,
                snapshot_index=snapshot_index,
                quality_rows=quality_rows,
            )
        }

    return _evaluate_checkpoints


def _mnist_checkpoint_quality_rows(
    *,
    workload: Workload,
    result_dir: Path,
    completion_rows: tuple[Mapping[str, Any], ...],
    validation_max_batches: int,
    test_metrics: bool = False,
) -> dict[str, Mapping[str, Any]]:
    """Evaluate each immutable MNIST snapshot after training."""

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
            snapshot_path = Path(result_dir) / str(completion["path"])
            with open(os_path(snapshot_path), "rb") as stream:
                snapshot_bytes = stream.read()
            if (len(snapshot_bytes) != completion["byte_length"]
                    or hashlib.sha256(snapshot_bytes).hexdigest() != completion["sha256"]):
                raise ValueError(f"MNIST checkpoint {checkpoint_id} has invalid file evidence")
            snapshot = torch.load(io.BytesIO(snapshot_bytes), map_location="cpu", weights_only=True)
            del snapshot_bytes
            if not isinstance(snapshot, Mapping):
                raise CATConfigurationError("MNIST snapshot payload must be a mapping.")
            if snapshot.get("format_version") != "cat_scientific_snapshot_v1":
                raise CATConfigurationError("MNIST snapshot format is unsupported.")
            if any(snapshot.get(field) != completion.get(field) or field not in snapshot
                   for field in ("name", "step", "evaluation_role")):
                raise ValueError(f"MNIST checkpoint {checkpoint_id} payload identity mismatch")
            model_state = snapshot.get("model_state")
            if not isinstance(model_state, Mapping):
                raise CATConfigurationError("MNIST snapshot lacks model_state.")
            model.load_state_dict(model_state, strict=True)
            metrics = _evaluate(
                model,
                workload.evaluation_loader,
                validation_max_batches,
            )
            prefix = "test" if test_metrics else "validation"
            rows[checkpoint_id] = {
                f"checkpoint_{prefix}_cross_entropy": float(metrics["validation_cross_entropy"]),
                f"checkpoint_{prefix}_accuracy": float(metrics["validation_accuracy"]),
            }
        return rows
    finally:
        model.load_state_dict(original_state, strict=True)
        model.train(original_training)


def _read_snapshot_completion_rows(result_dir: Path) -> tuple[Mapping[str, Any], ...]:
    """Read MNIST snapshot facts without deriving schedule truth."""

    payload = read_snapshot_index(result_dir)
    rows = payload.get("snapshots")
    if not isinstance(rows, list):
        raise CATConfigurationError("MNIST snapshot index lacks snapshot rows.")
    return tuple(row for row in rows if isinstance(row, Mapping) and "checkpoint_id" in row)


def _read_snapshot_index(result_dir: Path) -> Mapping[str, Any]:
    """Read the explicit MNIST snapshot index."""

    return read_snapshot_index(result_dir, verify_files=False)


def build_student_mnist49_workload(config: Any, *, recorder_factory: Any | None = None) -> Workload:
    """Build the complete Student-copula MNIST49 timing protocol."""

    _require_student_mnist49_config(config)
    _seed_process(config)
    if not torch.cuda.is_available():
        raise CATConfigurationError(
            "student_mnist49 requires CUDA; CPU fallback is unsupported."
        )
    if torch.device(config.experiment.device).type != "cuda":
        raise CATConfigurationError("student_mnist49 requires experiment.device='cuda'.")

    train_loader, evaluation_loader = build_student_mnist49_data(config)
    planned_steps = vision_planned_steps(config, len(train_loader))
    snapshot_after_steps = _mnist_checkpoint_schedule_for_steps(config, len(train_loader))
    event_capacity = resolve_ordinary_event_capacity(config, planned_steps, snapshot_after_steps)
    model = _build_model_with_initialisation_stream(
        StudentMNIST49Linear,
        root_seed=int(config.experiment.seed),
    )
    model.train()
    geometry = _build_student_mnist49_geometry(model, config)
    cat_enabled = config.cat is not None
    runtime = None
    if cat_enabled:
        ensure_lowrank_extension_loaded()

    state: dict[str, Any] = {
        "route_id": f"{config.use_case.protocol_id}__cat",
        "residual_workspace": torch.empty(
            (config.data.batch_size, STUDENT_MNIST49_OUTPUT_DIM),
            dtype=torch.float32,
            device="cuda",
        ),
        "fatal_selector_status": torch.zeros((), dtype=torch.int32, device="cuda"),
    }
    if cat_enabled:
        state["warmup_minimum"] = torch.full((STUDENT_MNIST49_COORDINATES,), float("inf"), dtype=torch.float64, device="cuda")
        state["warmup_maximum"] = torch.full((STUDENT_MNIST49_COORDINATES,), float("-inf"), dtype=torch.float64, device="cuda")
    else:
        state.update(_student_dense_update_state(device="cuda"))

    def data_to_device(batch: Any, *, step: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the data to device result for the supplied inputs."""
        del step
        inputs, target = batch
        return (
            inputs.to(device="cuda", dtype=torch.float32, non_blocking=True),
            target.to(device="cuda", dtype=torch.int64, non_blocking=True),
        )

    def forward(
        selection: Any,
        batch: tuple[torch.Tensor, torch.Tensor],
        *,
        step: int,
    ) -> torch.Tensor:
        """Run the module forward operation for the supplied inputs."""
        del selection, step
        inputs, target = batch
        pooled_lifted = StudentMNIST49Linear.pool_and_lift(inputs).contiguous()
        if runtime is None:
            model.zero_grad(set_to_none=True)
            logits = model.linear(pooled_lifted).contiguous()
        else:
            with torch.no_grad():
                logits = model.linear(pooled_lifted).contiguous()
        state["pooled_lifted"] = pooled_lifted
        state["target"] = target
        state["logits"] = logits
        return logits

    def loss(
        prediction: torch.Tensor,
        batch: tuple[torch.Tensor, torch.Tensor],
        *,
        step: int,
    ) -> torch.Tensor:
        """Return the loss result for the supplied inputs."""
        del step
        return nn.functional.cross_entropy(prediction, batch[1], reduction="mean")

    def cat_forward(
        batch: tuple[torch.Tensor, torch.Tensor],
        *,
        active_indices: torch.Tensor,
        active_count: torch.Tensor,
        step: int,
    ) -> torch.Tensor:
        """Return the cat forward result for the supplied inputs."""
        del active_indices, active_count, step
        inputs, target = batch
        pooled_lifted = StudentMNIST49Linear.pool_and_lift(inputs).contiguous()
        with torch.no_grad():
            logits = model.linear(pooled_lifted).contiguous()
        state["pooled_lifted"] = pooled_lifted
        state["target"] = target
        state["logits"] = logits
        return logits

    def cat_exact(
        loss_value: torch.Tensor,
        *,
        active_indices: torch.Tensor,
        active_count: torch.Tensor,
        exact_out: torch.Tensor,
        step: int,
    ) -> None:
        """Return the cat exact result for the supplied inputs."""
        del loss_value
        batch_size = int(state["pooled_lifted"].shape[0])
        residual_workspace = state["residual_workspace"].narrow(0, 0, batch_size)
        if int(step) < int(config.cat.warmup_steps):
            torch.ops.CAT.linear_full_row_backward_values(
                state["pooled_lifted"],
                state["logits"],
                state["target"],
                residual_workspace,
                state["fatal_selector_status"],
                state["fatal_estimator_status"],
                exact_out,
            )
            torch.ops.CAT.warmup_range_update_out(
                exact_out, state["warmup_minimum"], state["warmup_maximum"],
                state["fatal_selector_status"], state["fatal_estimator_status"],
            )
        else:
            torch.ops.CAT.linear_selected_row_backward_values(
                state["pooled_lifted"],
                state["logits"],
                state["target"],
                residual_workspace,
                active_indices,
                active_count,
                state["fatal_selector_status"],
                state["fatal_estimator_status"],
                exact_out,
            )

    cat_step = None
    if cat_enabled:
        cat_step = build_public_cat_step(
            config=config,
            model=model,
            forward_fn=cat_forward,
            loss_fn=loss,
            exact_fn=cat_exact,
            planned_steps=planned_steps,
            recorder_factory=recorder_factory,
            event_capacity=event_capacity,
            setup_bindings=state,
        )
        runtime = cat_step

    def warmup_range_guard() -> tuple[torch.Tensor, torch.Tensor]:
        """Return the warmup range guard result for the supplied inputs."""
        torch.ops.CAT.warmup_range_check_out(
            state["warmup_minimum"], state["warmup_maximum"], state["fatal_selector_status"],
            state["fatal_estimator_status"]
        )
        return state["fatal_selector_status"], state["fatal_estimator_status"]

    def acquire_exact(selection: Any, loss_value: torch.Tensor, *, step: int) -> torch.Tensor:
        """Return the acquire exact result for the supplied inputs."""
        if runtime is None:
            loss_value.backward()
            return _flatten_current_grads(model, geometry)
        if selection is None:
            raise CATConfigurationError("student_mnist49 CAT acquisition requires a selection.")
        values = torch.empty(STUDENT_MNIST49_COORDINATES, dtype=torch.float32, device="cuda")
        values.fill_(float("nan"))
        if int(step) < 256:
            batch_size = int(state["pooled_lifted"].shape[0])
            torch.ops.CAT.linear_full_row_backward_values(
                state["pooled_lifted"],
                state["logits"],
                state["target"],
                state["residual_workspace"].narrow(0, 0, batch_size),
                state["fatal_selector_status"],
                state["fatal_estimator_status"],
                values,
            )
        else:
            torch.ops.CAT.linear_selected_row_backward_values(
                state["pooled_lifted"],
                state["logits"],
                state["target"],
                state["residual_workspace"].narrow(0, 0, batch_size),
                selection.active_indices,
                selection.diagnostics.active_count_device,
                state["fatal_selector_status"],
                state["fatal_estimator_status"],
                values,
            )
        return values

    def prepare_optimizer_state(
        selection: Any,
        exact_active: torch.Tensor,
        estimate: Any,
        *,
        step: int,
    ) -> None:
        """Return the prepare optimizer state result for the supplied inputs."""
        if runtime is not None:
            raise CATConfigurationError("MNIST49 CATStep owns optimiser preparation.")
        del selection, estimate, step
        state["pending_update"].copy_(exact_active)

    def apply_update(
        selection: Any,
        exact_active: torch.Tensor,
        estimate: Any,
        *,
        step: int,
    ) -> _StepResult:
        """Apply update to the supplied state."""
        if runtime is not None:
            raise CATConfigurationError("MNIST49 CATStep owns optimiser updates.")
        del selection, estimate, step
        _apply_flat_update(
            model,
            geometry,
            state["pending_update"],
            float(config.training.learning_rate),
        )
        return _empty_update_result()

    def evaluator() -> Mapping[str, float]:
        """Return the evaluator result for the supplied inputs."""
        metrics = _evaluate(
            model,
            evaluation_loader,
            int(config.training.validation_max_batches),
        )
        return {
            "test_cross_entropy": float(metrics["validation_cross_entropy"]),
            "test_accuracy": float(metrics["validation_accuracy"]),
        }

    if cat_step is not None:
        cat_optimiser = getattr(cat_step, "optimiser", None)
        if cat_optimiser is None:
            cat_optimiser = state["cat_optimiser"]
        model_provenance = _model_applier_provenance(model, cat_optimiser)
    else:
        model_provenance = _sgd_geometry_provenance(model, geometry, float(config.training.learning_rate))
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
        cat_step=cat_step,
        cat_recorder=state.get("cat_recorder"),
        _model_provenance=model_provenance,
        step_flops=_bound_linear_image_flop_provider(
            config=config,
            model=model,
            geometry=geometry,
        ),
        metadata={
            "route_id": f"{config.use_case.protocol_id}__cat",
            "flops_applicable": False,
            "vision_raw_data_identity": train_loader.vision_raw_data_identity,
            "cat_runtime": runtime,
            "student_warmup_range_guard": warmup_range_guard if cat_enabled else None,
            "config_path": config.source_config.as_posix(),
            "dataset_root": str(config.data.root),
            "prepared_manifest": str(config.data.prepared_manifest),
            "loss": config.training.loss,
            "update_rule": config.optimizer.rule,
        },
    )


def _student_dense_update_state(*, device: str) -> dict[str, torch.Tensor]:
    """Allocate the exact dense-control update buffer for the 500-coordinate model."""

    return {
        "pending_update": torch.zeros(
            STUDENT_MNIST49_COORDINATES,
            dtype=torch.float32,
            device=device,
        )
    }


def build_vision_image_workload(
    config: Any,
    *,
    dataset_name: str,
    model_factory: Any,
    data_builder: Any,
    allowed_use_cases: set[str],
    recorder_factory: Any | None = None,
) -> Workload:
    """Build one baseline or CAT MLP/ConvNet image-classification workload."""

    _require_vision_image_model_config(config, allowed_use_cases=allowed_use_cases)
    _seed_process(config)
    if not torch.cuda.is_available():
        raise CATConfigurationError(
            f"{dataset_name} vision workloads require CUDA; CPU fallback is unsupported."
        )
    if torch.device(config.experiment.device).type != "cuda":
        raise CATConfigurationError(f"{dataset_name} vision workloads require experiment.device='cuda'.")

    train_loader, evaluation_loader = data_builder(config)
    model = _build_model_with_initialisation_stream(
        model_factory,
        root_seed=int(config.experiment.seed),
    )
    model.train()
    cat_enabled = config.cat is not None
    geometry = None if cat_enabled else _build_vision_geometry(model, config)
    parameter_pairs = parameter_offsets = component_ids = component_families = component_runs = forced_runs = ()
    coordinate_count = 0
    parameter_spans = () if cat_enabled else tuple((entry.name, entry.offset_start, entry.offset_end) for entry in geometry.entries)

    def bind_coordinates(pairs: tuple, offsets: tuple, ids: tuple, families: tuple, runs: tuple, forced: tuple) -> None:
        """Retain canonical setup objects and derive scalar acquisition offsets."""
        nonlocal parameter_pairs, parameter_offsets, component_ids, component_families, component_runs, forced_runs, parameter_spans, coordinate_count
        parameter_pairs, parameter_offsets = pairs, offsets
        component_ids, component_families, component_runs, forced_runs = ids, families, runs, forced
        coordinate_count = offsets[-1][1] if offsets else 0
        state["coordinate_data"] = (pairs, offsets, ids, families, runs, forced)
        parameter_spans = tuple((name, start, stop) for (name, _), (start, stop) in zip(pairs, offsets, strict=True))
        if (isinstance(model, MNISTConvNet) and cat_enabled
                and config.cat.closure == "parameter" and config.cat.selector["unit"] == "conv_out_channel"):
            expected_ids = tuple(f"conv2:conv_out_channel:{i}" for i in range(model.conv2.out_channels))
            if ids != expected_ids or families != ("conv_out_channel",) * len(expected_ids):
                raise CATConfigurationError("ConvNet closure geometry has an invalid channel catalogue")
            owners = _vision_closure_coordinate_owners(coordinate_count, runs, forced)
            sizes = tuple(sum(len(range(*run)) for run in unit_runs) for unit_runs in runs)
            if any(size <= 0 for size in sizes):
                raise CATConfigurationError("ConvNet closure geometry has an empty channel")
            state["closure_owners"] = owners.to(device="cuda")
            state["closure_sizes"] = torch.tensor(sizes, dtype=torch.int64, device="cuda")
            state["closure_sizes_host"] = sizes
            state["closure_forced"] = sum(len(range(*run)) for run in forced)
        if cat_enabled and native_cat:
            forced_count = sum(len(range(*run)) for run in forced)
            candidate_count = coordinate_count - forced_count
            requested_count = (
                int(config.cat.active_count)
                if config.cat.active_count is not None
                else math.ceil(float(config.cat.active_ratio) * candidate_count)
            )
            state["native_all_active"] = requested_count + forced_count >= coordinate_count
        _require_vision_cat_route(config, model, sum(len(range(*run)) for run in forced), native_route,
                                  dataset_name, all_active=state.get("native_all_active", False))
    control_kind = None if config.control is None else str(config.control.kind)
    route_id = f"{config.use_case.protocol_id}__{'cat' if cat_enabled else control_kind}"
    native_cat = cat_enabled and config.cat.compute_level == "cpp_kernel"
    baseline_cpp = not cat_enabled and control_kind == "baseline_cpp"
    exact_execution = cat_enabled or baseline_cpp
    planned_step_count = vision_planned_steps(config, len(train_loader))
    snapshot_after_steps = _mnist_checkpoint_schedule_for_steps(config, len(train_loader))
    _event_capacity = resolve_ordinary_event_capacity(config, planned_step_count, snapshot_after_steps)
    runtime = None
    if cat_enabled:
        native_route = (
            _vision_expected_cat_route_id(
                config,
                str(config.cat.selector["unit"]),
            )
            if isinstance(model, MNISTConvNet)
            else _vision_expected_cat_route_id(config, "linear_row")
        )
        route_id = native_route
        runtime = None
    elif baseline_cpp:
        ensure_lowrank_extension_loaded()
        require_registered_ops(
            (
                "conv2d_input_adjoint_out",
                "conv2d_selected_output_channel_backward_values",
                "linear_selected_backward_values",
                "maxpool2d_adjoint_out",
            )
            if isinstance(model, MNISTConvNet)
            else ("linear_selected_backward_values",)
        )

    state: dict[str, Any] = {
        "route_id": route_id,
        "fatal_selector_status": torch.zeros((), dtype=torch.int32, device="cuda"),
        "fatal_estimator_status": torch.zeros((), dtype=torch.int32, device="cuda"),
    }
    optimiser = None
    if baseline_cpp:
        state["native_control"] = build_native_full_control_state(
            config, model, geometry, device="cuda"
        )
    elif not cat_enabled:
        options = optimizer_options(config)
        if options.lr_schedule.kind != "constant":
            raise CATConfigurationError("Vision image baseline requires a constant learning-rate schedule.")
        optimiser, _, optimiser_spans = build_dense_optimiser(model, geometry, config, options)

    def data_to_device(batch: Any, *, step: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the data to device result for the supplied inputs."""
        del step
        inputs, target = batch
        return (
            inputs.to(device="cuda", dtype=torch.float32, non_blocking=True),
            target.to(device="cuda", dtype=torch.int64, non_blocking=True),
        )

    def forward(selection: Any, batch: tuple[torch.Tensor, torch.Tensor], *, step: int,
                active_indices: torch.Tensor | None = None,
                active_count: torch.Tensor | None = None) -> torch.Tensor:
        """Run the module forward operation for the supplied inputs."""
        del step
        if optimiser is not None:
            optimiser.zero_grad(set_to_none=False)
        else:
            model.zero_grad(set_to_none=True)
        if not exact_execution:
            return model(batch[0]).contiguous()
        forward_requires_autograd = cat_enabled and config.cat.compute_level == "dense"
        context = torch.enable_grad() if forward_requires_autograd else torch.no_grad()
        with context:
            if isinstance(model, MNISTMLP):
                return _forward_mlp_with_exact_sources(model, batch[0], state)
            if isinstance(model, MNISTConvNet):
                if (
                    cat_enabled
                    and
                    str(config.cat.selector["unit"]) == "conv_out_channel"
                    and str(config.cat.closure) == "parameter"
                ):
                    return _forward_convnet_with_parameter_closure(
                        model,
                        batch[0],
                        state,
                        active_indices if active_indices is not None else selection.active_indices,
                        active_count if active_count is not None else selection.diagnostics.active_count_device,
                        parameter_spans,
                    )
                return _forward_convnet_with_exact_sources(model, batch[0], state)
        raise CATConfigurationError("Vision CAT route requires MNISTMLP or MNISTConvNet.")

    def loss(prediction: torch.Tensor, batch: tuple[torch.Tensor, torch.Tensor], *, step: int) -> torch.Tensor:
        """Return the loss result for the supplied inputs."""
        del step
        state["logits"] = prediction
        state["target"] = batch[1]
        return nn.functional.cross_entropy(prediction, batch[1])

    def cat_forward(
        batch: tuple[torch.Tensor, torch.Tensor],
        *,
        active_indices: torch.Tensor,
        active_count: torch.Tensor,
        step: int,
    ) -> None:
        """Return the cat forward result for the supplied inputs."""
        return forward(None, batch, step=step, active_indices=active_indices, active_count=active_count)

    def cat_exact(
        loss_value: torch.Tensor,
        *,
        active_indices: torch.Tensor,
        active_count: torch.Tensor,
        exact_out: torch.Tensor,
        step: int,
    ) -> None:
        """Return the cat exact result for the supplied inputs."""
        acquire_exact(None, loss_value, step=step, exact_out=exact_out,
                      active_indices=active_indices, active_count=active_count)

    def acquire_exact(selection: Any, loss_value: torch.Tensor, *, step: int,
                      exact_out: torch.Tensor | None = None,
                      active_indices: torch.Tensor | None = None,
                      active_count: torch.Tensor | None = None) -> torch.Tensor:
        """Return the acquire exact result for the supplied inputs."""
        if cat_enabled and exact_out is None:
            raise CATConfigurationError("CAT acquisition requires its setup-owned compact exact_out.")
        if optimiser is not None:
            loss_value.backward()
            return _flatten_current_grads(model, geometry)
        values = exact_out if exact_out is not None else torch.empty(
            geometry.total_coordinates, dtype=torch.float32, device="cuda"
        )
        if baseline_cpp:
            control = state["native_control"]
            return _acquire_vision_native_exact(
                state=state,
                model=model,
                parameter_spans=parameter_spans,
                active_indices=control.all_indices,
                active_count=control.all_count_device,
                fatal_selector_status=control.fatal_selector_status,
                fatal_estimator_status=control.fatal_estimator_status,
                loss_value=loss_value,
                values=values,
            )
        if not cat_enabled:
            del selection
            loss_value.backward()
            return _flatten_current_grads(model, geometry)
        if selection is None and (active_indices is None or active_count is None):
            raise CATConfigurationError("Vision CAT exact acquisition requires an active selection.")
        if active_indices is None:
            active_indices = selection.active_indices
        if active_count is None:
            active_count = selection.diagnostics.active_count_device
        fatal_selector_status = state["fatal_selector_status"]
        if native_cat:
            fatal_estimator_status = state["fatal_estimator_status"]
            if str(config.cat.closure) == "parameter":
                return _vision_parameter_closure_native_exact(
                    state=state,
                    model=model,
                    parameter_spans=parameter_spans,
                    active_indices=active_indices,
                    active_count=active_count,
                    fatal_selector_status=fatal_selector_status,
                    fatal_estimator_status=fatal_estimator_status,
                    values=values,
                )
            return _acquire_vision_native_exact(
                state=state,
                model=model,
                parameter_spans=parameter_spans,
                active_indices=active_indices,
                active_count=active_count,
                fatal_selector_status=fatal_selector_status,
                fatal_estimator_status=fatal_estimator_status,
                loss_value=loss_value,
                values=values,
            )
        if isinstance(model, MNISTMLP):
            return _vision_tensor_mlp_selected_values(
                state=state,
                model=model,
                parameter_spans=parameter_spans,
                active_indices=active_indices,
                active_count=active_count,
                values=values,
            )
        if isinstance(model, MNISTConvNet):
            if str(config.cat.closure) == "parameter":
                return _vision_parameter_closure_selected_values(
                    state=state,
                    model=model,
                    parameter_spans=parameter_spans,
                    active_indices=active_indices,
                    active_count=active_count,
                    values=values,
                )
            return _vision_tensor_selected_values(
                state=state,
                model=model,
                parameter_spans=parameter_spans,
                active_indices=active_indices,
                active_count=active_count,
                values=values,
            )
        raise CATConfigurationError("Tensor CAT acquisition requires MNISTMLP or MNISTConvNet.")

    cat_step = None
    if cat_enabled:
        cat_step = build_public_cat_step(
            config=config,
            model=model,
            forward_fn=cat_forward,
            loss_fn=loss,
            exact_fn=cat_exact,
            planned_steps=planned_step_count,
            bind_coordinate_data=bind_coordinates,
            recorder_factory=recorder_factory,
            event_capacity=_event_capacity,
            setup_bindings=state,
        )
        if "closure_owners" in state and getattr(torch.ops.CAT, "vision_closure_membership_out", None) is None:
            raise CATConfigurationError("ConvNet closure membership operation is not registered")
        selector_owner = getattr(cat_step, "_selector", None) or getattr(cat_step, "selector", None)
        estimator_owner = getattr(cat_step, "_estimator", None) or getattr(cat_step, "estimator", None)
        if selector_owner is not None:
            state["fatal_selector_status"] = selector_owner.fatal_selector_status
        if estimator_owner is not None:
            state["fatal_estimator_status"] = estimator_owner.fatal_estimator_status
        runtime = cat_step

    def prepare_optimizer_state(selection: Any, exact_active: torch.Tensor, estimate: Any, *, step: int) -> None:
        """Return the prepare optimizer state result for the supplied inputs."""
        if runtime is None:
            return
        raise CATConfigurationError("CATStep owns optimiser preparation for vision CAT execution.")

    def apply_update(selection: Any, exact_active: torch.Tensor, estimate: Any, *, step: int) -> _StepResult:
        """Apply update to the supplied state."""
        if baseline_cpp:
            del selection, estimate
            flop_facts = apply_native_full_control(
                state["native_control"],
                exact_active,
                completed_optimizer_steps=int(step),
                planned_optimizer_steps=planned_step_count,
            )
            model.zero_grad(set_to_none=True)
            result = _StepResult(successful_commit=True, flop_facts=flop_facts)
            return result
        if runtime is None:
            del selection, exact_active, estimate, step
            for group in optimiser.param_groups:
                group["lr"] = float(options.learning_rate)
            optimiser.step()
            return _empty_update_result()
        raise CATConfigurationError("CATStep owns optimiser updates for vision CAT execution.")

    def evaluator() -> Mapping[str, float]:
        """Return the evaluator result for the supplied inputs."""
        return dict(_evaluate(model, evaluation_loader, int(config.training.validation_max_batches)))

    if cat_step is not None:
        cat_optimiser = getattr(cat_step, "optimiser", None)
        if cat_optimiser is None:
            cat_optimiser = state["cat_optimiser"]
        model_provenance = _model_applier_provenance(model, cat_optimiser)
    elif baseline_cpp:
        model_provenance = _model_applier_provenance(model, state["native_control"].optimizer_applier)
    else:
        membership, _ = decay_parameter_projection(geometry, str(options.weight_decay_scope))
        model_provenance = _model_pinned_provenance(model, optimiser, optimiser_spans, options, membership)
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
        cat_step=cat_step,
        cat_recorder=state.get("cat_recorder"),
        _model_provenance=model_provenance,
        native_control=state.get("native_control"),
        optimiser=optimiser,
        snapshot_after_steps=snapshot_after_steps,
        snapshot_writer=_heldout_snapshot_writer(config, model),
        step_flops=partial(
            _vision_image_flop_provider,
            config=config,
            model=model,
            geometry=geometry,
            coordinate_count=(parameter_spans[-1][2] if parameter_spans else None),
            unit_ids=tuple(component_ids),
            component_families=tuple(component_families),
            closure_state=(state if isinstance(model, MNISTConvNet) and cat_enabled
                           and config.cat.closure == "parameter"
                           and config.cat.selector["unit"] == "conv_out_channel" else None),
        ),
        metadata={
            "route_id": route_id,
            "vision_raw_data_identity": train_loader.vision_raw_data_identity,
            "closure_recipe": (
                VISION_MLP_GRADIENT_RECIPE
                if isinstance(model, MNISTMLP) and cat_enabled
                else None
            ),
            "cat_runtime": runtime,
            "config_path": config.source_config.as_posix(),
            "dataset_root": str(config.data.root),
            "prepared_manifest": str(config.data.prepared_manifest),
            "loss": config.training.loss,
            "update_rule": config.optimizer.rule,
            "model": type(model).__name__,
            "unit_surface": str(config.cat.selector["unit"]) if cat_enabled else geometry.metadata["surface"],
            "natural_unit_count": len(component_ids) if cat_enabled else len(geometry.units),
        },
        _geometry=geometry,
    )


def _vision_expected_cat_route_id(config: Any, selector_unit: str) -> str:
    """Return the protocol-specific static route ID for a vision CAT route.

    Args:
        config: Resolved experiment config with a protocol ID.
        selector_unit: Expected selector unit for the current model family.

    Returns:
        Static support route ID for the protocol and selector unit.

    Assumptions:
        Only MLP and ConvNet vision routes call this helper.

    Operations:
        Look up the route path by protocol ID and selector unit.

    Use case:
        MNIST and Fashion-MNIST share code while keeping distinct route IDs.
    """

    key = (config.use_case.protocol_id, str(selector_unit))
    try:
        route = VISION_CAT_ROUTE_IDS[key]
    except KeyError as exc:
        raise CATConfigurationError(f"Unsupported vision CAT route key: {key!r}.") from exc
    compute_level = str(config.cat.compute_level)
    closure = str(config.cat.closure)
    return route.replace("/gradient/", f"/{closure}/").rsplit("/", 1)[0] + "/" + compute_level


def _require_vision_cat_route(
    config: Any,
    model: nn.Module,
    forced_count: int,
    route_id: str,
    dataset_name: str,
    *,
    all_active: bool = False,
) -> None:
    """Implement the require vision cat route operation for the supplied inputs."""
    cat = getattr(config, "cat", None)
    if cat is None:
        raise CATConfigurationError(f"{dataset_name} vision CAT routes require CAT configuration.")
    if cat.closure not in {"gradient", "parameter"}:
        raise CATConfigurationError(
            f"{dataset_name} vision CAT routes support closure in {{'gradient', 'parameter'}}."
        )
    if cat.compute_level not in {"tensor", "cpp_kernel"}:
        raise CATConfigurationError(f"{dataset_name} vision CAT routes support tensor or cpp_kernel compute.")
    selector_unit = str(cat.selector["unit"])
    if isinstance(model, MNISTMLP):
        if cat.closure != "gradient":
            raise CATConfigurationError(f"{dataset_name} MLP routes support closure='gradient' only.")
        expected_route = _vision_expected_cat_route_id(config, "linear_row")
        if route_id != expected_route or selector_unit != "linear_row":
            raise CATConfigurationError(
                "MNIST/Fashion MLP CAT supports only "
                f"{expected_route!r} with selector.unit='linear_row'."
            )
        required_ops = ("linear_selected_backward_values",)
    elif isinstance(model, MNISTConvNet):
        if selector_unit not in {"convnet_natural_component", "conv_out_channel"}:
            raise CATConfigurationError(
                "MNIST/Fashion ConvNet supports selector.unit in "
                "{'convnet_natural_component', 'conv_out_channel'}."
            )
        if cat.closure == "parameter" and selector_unit != "conv_out_channel":
            raise CATConfigurationError(
                f"{dataset_name} parameter closure requires selector.unit='conv_out_channel'."
            )
        expected_route = _vision_expected_cat_route_id(config, selector_unit)
        if route_id != expected_route:
            raise CATConfigurationError(
                "MNIST/Fashion ConvNet CAT route does not match selector.unit."
            )
        required_ops = (
            "conv2d_selected_output_channel_backward_values",
            "linear_selected_backward_values",
        )
    else:
        raise CATConfigurationError("Vision CAT route requires MNISTMLP or MNISTConvNet.")
    if forced_count and selector_unit != "conv_out_channel":
        raise CATConfigurationError(f"{dataset_name} vision CAT routes do not support forced/static coordinates.")

    if cat.compute_level == "cpp_kernel":
        if all_active or (cat.active_ratio is not None and float(cat.active_ratio) == 1.0):
            required_ops = (*required_ops, "linear_all_active_backward_values")
            if isinstance(model, MNISTConvNet):
                required_ops = (*required_ops, "conv2d_all_active_selected_backward_values")
        try:
            ensure_lowrank_extension_loaded()
            require_registered_ops(required_ops)
        except CATSetupError as exc:
            raise CATConfigurationError(
                f"{dataset_name} vision CAT route {route_id!r} requires exact acquisition ops {required_ops!r}."
            ) from exc



def _forward_mlp_with_exact_sources(
    model: MNISTMLP,
    inputs: torch.Tensor,
    state: dict[str, Any],
) -> torch.Tensor:
    """Implement the forward mlp with exact sources operation for the supplied inputs."""
    input_flat = inputs.flatten(1).contiguous()
    fc1 = model.fc1(input_flat)
    fc1_activation = model.relu(fc1)
    fc2 = model.fc2(fc1_activation)
    fc2_activation = model.relu(fc2)
    logits = model.fc3(fc2_activation)
    state["linear_sources"] = {
        "fc1": (input_flat.detach().contiguous(), fc1),
        "fc2": (fc1_activation.detach().contiguous(), fc2),
        "fc3": (fc2_activation.detach().contiguous(), logits),
    }
    state["conv_sources"] = {}
    return logits.contiguous()


def _forward_convnet_with_exact_sources(
    model: MNISTConvNet,
    inputs: torch.Tensor,
    state: dict[str, Any],
) -> torch.Tensor:
    """Implement the forward convnet with exact sources operation for the supplied inputs."""
    conv1 = model.conv1(inputs)
    conv1_relu = model.relu(conv1)
    conv1_pool, conv1_pool_indices = nn.functional.max_pool2d(
        conv1_relu,
        kernel_size=model.pool.kernel_size,
        stride=model.pool.stride,
        padding=model.pool.padding,
        dilation=model.pool.dilation,
        ceil_mode=model.pool.ceil_mode,
        return_indices=True,
    )
    conv2 = model.conv2(conv1_pool)
    conv2_relu = model.relu(conv2)
    conv2_pool, conv2_pool_indices = nn.functional.max_pool2d(
        conv2_relu,
        kernel_size=model.pool.kernel_size,
        stride=model.pool.stride,
        padding=model.pool.padding,
        dilation=model.pool.dilation,
        ceil_mode=model.pool.ceil_mode,
        return_indices=True,
    )
    flat = model.flatten(conv2_pool)
    fc1 = model.fc1(flat)
    fc1_activation = model.relu(fc1)
    logits = model.fc2(fc1_activation)
    state["convnet_tensors"] = {
        "conv1": conv1,
        "conv1_relu": conv1_relu,
        "conv1_pool": conv1_pool,
        "conv1_pool_indices": conv1_pool_indices.contiguous(),
        "conv2": conv2,
        "conv2_relu": conv2_relu,
        "conv2_pool": conv2_pool,
        "conv2_pool_indices": conv2_pool_indices.contiguous(),
        "flat": flat,
        "fc1": fc1,
        "fc1_activation": fc1_activation,
    }
    state["conv_sources"] = {
        "conv1": (inputs.detach().contiguous(), conv1),
        "conv2": (conv1_pool.detach().contiguous(), conv2),
    }
    state["linear_sources"] = {
        "fc1": (flat.detach().contiguous(), fc1),
        "fc2": (fc1_activation.detach().contiguous(), logits),
    }
    return logits.contiguous()


def _forward_convnet_with_parameter_closure(
    model: MNISTConvNet,
    inputs: torch.Tensor,
    state: dict[str, Any],
    active_indices: torch.Tensor,
    active_count: torch.Tensor,
    parameter_spans: tuple[tuple[str, int, int], ...],
) -> torch.Tensor:
    """Run the final-convolution closure using only selected channels."""

    valid_positions = torch.arange(active_indices.numel(), device=active_indices.device) < active_count
    active_indices = active_indices.masked_select(valid_positions)
    conv2_weight_start, conv2_bias_start = _weight_bias_starts(parameter_spans, "conv2")
    width = model.conv2.weight[0].numel()
    selected_channels = torch.zeros(model.conv2.out_channels, dtype=torch.bool, device=inputs.device)
    for channel in range(model.conv2.out_channels):
        start = conv2_weight_start + channel * width
        selected_channels[channel] = (((active_indices >= start) & (active_indices < start + width))
                                       | (active_indices == conv2_bias_start + channel)).any()
    channel_index = torch.nonzero(selected_channels, as_tuple=False).flatten()
    if channel_index.numel() == 0:
        raise CATConfigurationError("ConvNet parameter closure selected no final-convolution channels.")
    conv1 = model.conv1(inputs)
    conv1_relu = model.relu(conv1)
    conv1_pool, conv1_pool_indices = nn.functional.max_pool2d(
        conv1_relu,
        kernel_size=model.pool.kernel_size,
        stride=model.pool.stride,
        padding=model.pool.padding,
        dilation=model.pool.dilation,
        ceil_mode=model.pool.ceil_mode,
        return_indices=True,
    )
    conv2_weight = model.conv2.weight.index_select(0, channel_index)
    conv2_bias = model.conv2.bias.index_select(0, channel_index) if model.conv2.bias is not None else None
    conv2 = nn.functional.conv2d(
        conv1_pool,
        conv2_weight,
        conv2_bias,
        stride=model.conv2.stride,
        padding=model.conv2.padding,
        dilation=model.conv2.dilation,
        groups=model.conv2.groups,
    )
    conv2_relu = model.relu(conv2)
    conv2_pool, conv2_pool_indices = nn.functional.max_pool2d(
        conv2_relu,
        kernel_size=model.pool.kernel_size,
        stride=model.pool.stride,
        padding=model.pool.padding,
        dilation=model.pool.dilation,
        ceil_mode=model.pool.ceil_mode,
        return_indices=True,
    )
    flat = conv2_pool.flatten(1).contiguous()
    columns = (channel_index[:, None] * 49 + torch.arange(49, device=inputs.device)).reshape(-1)
    fc1_weight = model.fc1.weight.index_select(1, columns)
    fc1 = nn.functional.linear(flat, fc1_weight, model.fc1.bias)
    fc1_activation = model.relu(fc1)
    logits = model.fc2(fc1_activation)
    state["parameter_closure_channels"] = channel_index
    state["parameter_closure_columns"] = columns
    state["convnet_tensors"] = {
        "conv1": conv1,
        "conv1_relu": conv1_relu,
        "conv1_pool": conv1_pool,
        "conv1_pool_indices": conv1_pool_indices.contiguous(),
        "conv2": conv2,
        "conv2_relu": conv2_relu,
        "conv2_pool": conv2_pool,
        "conv2_pool_indices": conv2_pool_indices.contiguous(),
        "flat": flat,
        "fc1": fc1,
        "fc1_activation": fc1_activation,
    }
    state["conv_sources"] = {
        "conv1": (inputs.detach().contiguous(), conv1),
        "conv2": (conv1_pool.detach().contiguous(), conv2),
    }
    state["linear_sources"] = {
        "fc1": (flat.detach().contiguous(), fc1),
        "fc2": (fc1_activation.detach().contiguous(), logits),
    }
    return logits.contiguous()


def _vision_cross_entropy_adjoint(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Return d cross-entropy / d logits for a CUDA image batch.

    Inputs:
        logits: FP32 CUDA tensor with shape [batch, classes].
        target: INT64 CUDA tensor with shape [batch].
    Outputs:
        FP32 CUDA tensor with shape [batch, classes].
    Assumptions:
        The loss is mean cross entropy.
    Operations:
        Builds the exact softmax residual used by the native selected-gradient ops.
    Use case:
        Native sparse exact acquisition without autograd fallback.
    """

    if logits.ndim != 2 or target.ndim != 1:
        raise CATConfigurationError("vision native adjoint requires rank-two logits and rank-one targets.")
    if logits.shape[0] != target.shape[0]:
        raise CATConfigurationError("vision native adjoint batch size mismatch.")
    probabilities = logits.softmax(dim=1)
    labels = nn.functional.one_hot(target, num_classes=int(logits.shape[1])).to(
        dtype=probabilities.dtype,
        device=probabilities.device,
    )
    return (probabilities - labels) / float(target.numel())


def _linear_input_adjoint(grad_output: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Return the input adjoint for one Linear layer.

    Inputs:
        grad_output: FP32 CUDA tensor with shape [batch, out_features].
        weight: FP32 CUDA tensor with shape [out_features, in_features].
    Outputs:
        FP32 CUDA tensor with shape [batch, in_features].
    Assumptions:
        The layer uses PyTorch row-major Linear weights.
    Operations:
        Multiplies the output adjoint by the layer weight matrix.
    Use case:
        Feed native selected-gradient calls without autograd.
    """

    if grad_output.ndim != 2 or weight.ndim != 2:
        raise CATConfigurationError("linear input adjoint requires rank-two tensors.")
    if grad_output.shape[1] != weight.shape[0]:
        raise CATConfigurationError("linear input adjoint feature mismatch.")
    return grad_output.matmul(weight)


def _relu_input_adjoint(grad_output: torch.Tensor, pre_activation: torch.Tensor) -> torch.Tensor:
    """Return the input adjoint for a ReLU activation.

    Inputs:
        grad_output: FP32 CUDA tensor with the activation output shape.
        pre_activation: FP32 CUDA tensor with the activation input shape.
    Outputs:
        FP32 CUDA tensor with the same shape.
    Assumptions:
        ReLU uses the zero subgradient at zero.
    Operations:
        Applies the saved pre-activation sign mask.
    Use case:
        Keep the native image route off framework backward.
    """

    if grad_output.shape != pre_activation.shape:
        raise CATConfigurationError("ReLU adjoint shape mismatch.")
    return grad_output * (pre_activation > 0).to(dtype=grad_output.dtype)


def _linear_selected_values(
    *,
    state: dict[str, Any],
    parameter_spans: tuple[tuple[str, int, int], ...],
    model: nn.Module,
    name: str,
    grad_output: torch.Tensor,
    active_indices: torch.Tensor,
    active_count: torch.Tensor,
    fatal_selector_status: torch.Tensor,
    fatal_estimator_status: torch.Tensor,
    values: torch.Tensor,
) -> None:
    """Write selected Linear exact values into the capacity source tensor.

    Inputs:
        state: Workload state with saved Linear inputs.
        parameter_spans: Canonical named parameter offsets.
        model: Model that owns the named layer.
        name: Linear layer name.
        grad_output: FP32 CUDA tensor with shape [batch, out_features].
        active_indices: INT64 CUDA active-coordinate buffer.
        active_count: INT64 CUDA scalar count.
        fatal_selector_status: INT32 CUDA deferred status scalar.
        fatal_estimator_status: INT32 CUDA estimator status scalar.
        values: FP32 CUDA capacity tensor.
    Outputs:
        None.
    Assumptions:
        The named layer has a saved input in state["linear_sources"].
    Operations:
        Calls the registered selected Linear native operation.
    Use case:
        Write active exact values while dormant slots stay poisoned.
    """

    source_input, _ = state["linear_sources"][name]
    layer = getattr(model, name)
    if name == "fc1" and "parameter_closure_columns" in state:
        expanded = source_input.new_zeros((source_input.shape[0], layer.in_features))
        expanded.index_copy_(1, state["parameter_closure_columns"], source_input)
        source_input = expanded
    weight_start, bias_start = _weight_bias_starts(parameter_spans, name)
    torch.ops.CAT.linear_selected_backward_values(
        source_input,
        grad_output.contiguous(),
        active_indices,
        active_count,
        parameter_spans[-1][2],
        weight_start,
        bias_start,
        layer.out_features,
        layer.in_features,
        layer.bias is not None,
        fatal_selector_status,
        fatal_estimator_status,
        values,
    )


def _conv2d_selected_values(
    *,
    state: dict[str, Any],
    parameter_spans: tuple[tuple[str, int, int], ...],
    model: nn.Module,
    name: str,
    grad_output: torch.Tensor,
    active_indices: torch.Tensor,
    active_count: torch.Tensor,
    fatal_selector_status: torch.Tensor,
    fatal_estimator_status: torch.Tensor,
    values: torch.Tensor,
) -> None:
    """Write selected Conv2d exact values into the capacity source tensor.

    Inputs:
        state: Workload state with saved Conv2d inputs.
        parameter_spans: Canonical named parameter offsets.
        model: Model that owns the named layer.
        name: Conv2d layer name.
        grad_output: FP32 CUDA tensor with shape [batch, channels, height, width].
        active_indices: INT64 CUDA active-coordinate buffer.
        active_count: INT64 CUDA scalar count.
        fatal_selector_status: INT32 CUDA deferred status scalar.
        values: FP32 CUDA capacity tensor.
    Outputs:
        None.
    Assumptions:
        The named layer has a saved input in state["conv_sources"].
    Operations:
        Calls the registered selected Conv2d native operation.
    Use case:
        Write active exact values while dormant slots stay poisoned.
    """

    source_input, _ = state["conv_sources"][name]
    layer = getattr(model, name)
    if name == "conv2" and "parameter_closure_channels" in state:
        expanded = grad_output.new_zeros((grad_output.shape[0], layer.out_channels, *grad_output.shape[2:]))
        expanded.index_copy_(1, state["parameter_closure_channels"], grad_output)
        grad_output = expanded
    weight_start, bias_start = _weight_bias_starts(parameter_spans, name)
    torch.ops.CAT.conv2d_selected_output_channel_backward_values(
        source_input,
        grad_output.contiguous(),
        active_indices,
        active_count,
        parameter_spans[-1][2],
        weight_start,
        bias_start,
        layer.out_channels,
        layer.kernel_size[0],
        layer.kernel_size[1],
        layer.stride[0],
        layer.stride[1],
        layer.padding[0],
        layer.padding[1],
        layer.dilation[0],
        layer.dilation[1],
        layer.groups,
        layer.bias is not None,
        fatal_selector_status,
        fatal_estimator_status,
        values,
    )


def _conv2d_input_adjoint_out(
    *,
    grad_output: torch.Tensor,
    weight: torch.Tensor,
    output_shape: tuple[int, int, int, int],
    layer: nn.Conv2d,
    fatal_selector_status: torch.Tensor,
    fatal_estimator_status: torch.Tensor,
) -> torch.Tensor:
    """Return a Conv2d input adjoint through the registered native operation.

    Inputs:
        grad_output: FP32 CUDA tensor with Conv2d output shape.
        weight: FP32 CUDA tensor with Conv2d weight shape.
        output_shape: Input-adjoint shape [batch, channels, height, width].
        layer: Conv2d layer that defines stride, padding, dilation, and groups.
        fatal_selector_status: INT32 CUDA deferred status scalar.
    Outputs:
        FP32 CUDA tensor with output_shape.
    Assumptions:
        The native op owns descriptor validation.
    Operations:
        Allocates one CUDA output tensor and calls the native adjoint op.
    Use case:
        Feed earlier ConvNet layers without autograd.
    """

    output = torch.empty(output_shape, dtype=grad_output.dtype, device=grad_output.device)
    torch.ops.CAT.conv2d_input_adjoint_out(
        grad_output.contiguous(),
        weight.contiguous(),
        output_shape[0],
        output_shape[1],
        output_shape[2],
        output_shape[3],
        layer.stride[0],
        layer.stride[1],
        layer.padding[0],
        layer.padding[1],
        layer.dilation[0],
        layer.dilation[1],
        layer.groups,
        fatal_selector_status,
        fatal_estimator_status,
        output,
    )
    return output


def _maxpool2d_adjoint_out(
    *,
    grad_output: torch.Tensor,
    indices: torch.Tensor,
    output_shape: tuple[int, int, int, int],
    layer: nn.MaxPool2d,
    fatal_selector_status: torch.Tensor,
    fatal_estimator_status: torch.Tensor,
) -> torch.Tensor:
    """Return a MaxPool2d input adjoint through the registered native operation.

    Inputs:
        grad_output: FP32 CUDA tensor with pool output shape.
        indices: INT64 CUDA tensor returned by the matching forward max pool.
        output_shape: Input-adjoint shape [batch, channels, height, width].
        layer: MaxPool2d layer that defines kernel, stride, and padding.
        fatal_selector_status: INT32 CUDA deferred status scalar.
    Outputs:
        FP32 CUDA tensor with output_shape.
    Assumptions:
        The native op owns descriptor validation.
    Operations:
        Allocates one CUDA output tensor and calls the native adjoint op.
    Use case:
        Feed earlier ConvNet layers without autograd.
    """

    output = torch.empty(output_shape, dtype=grad_output.dtype, device=grad_output.device)
    torch.ops.CAT.maxpool2d_adjoint_out(
        grad_output.contiguous(),
        indices,
        output_shape[0],
        output_shape[1],
        output_shape[2],
        output_shape[3],
        layer.kernel_size,
        layer.kernel_size,
        layer.stride,
        layer.stride,
        layer.padding,
        layer.padding,
        fatal_selector_status,
        fatal_estimator_status,
        output,
    )
    return output


def _vision_native_activation_adjoints(
    *,
    state: dict[str, Any],
    model: nn.Module,
    logits: torch.Tensor,
    target: torch.Tensor,
    fatal_selector_status: torch.Tensor,
    fatal_estimator_status: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Return saved-layer output adjoints for MLP and ConvNet native routes.

    Inputs:
        state: Workload state with saved forward tensors.
        model: MNISTMLP or MNISTConvNet.
        logits: FP32 CUDA tensor with shape [batch, classes].
        target: INT64 CUDA tensor with shape [batch].
        fatal_selector_status: INT32 CUDA deferred status scalar.
    Outputs:
        Mapping from layer name to FP32 CUDA output adjoint.
    Assumptions:
        Forward stored the tensors for the matching model graph.
    Operations:
        Propagates cross-entropy adjoints with native Conv2d and MaxPool2d ops.
    Use case:
        Provide exact selected-gradient operands without framework backward.
    """

    logits_adjoint = _vision_cross_entropy_adjoint(logits, target)
    if isinstance(model, MNISTMLP):
        fc2_activation_adjoint = _linear_input_adjoint(logits_adjoint, model.fc3.weight)
        fc2_adjoint = _relu_input_adjoint(fc2_activation_adjoint, state["linear_sources"]["fc3"][0])
        fc1_activation_adjoint = _linear_input_adjoint(fc2_adjoint, model.fc2.weight)
        fc1_adjoint = _relu_input_adjoint(fc1_activation_adjoint, state["linear_sources"]["fc2"][0])
        return {"fc1": fc1_adjoint, "fc2": fc2_adjoint, "fc3": logits_adjoint}
    if isinstance(model, MNISTConvNet):
        saved = state["convnet_tensors"]
        fc1_activation_adjoint = _linear_input_adjoint(logits_adjoint, model.fc2.weight)
        fc1_adjoint = _relu_input_adjoint(fc1_activation_adjoint, saved["fc1"])
        fc1_weight = model.fc1.weight
        conv2_weight = model.conv2.weight
        if "parameter_closure_columns" in state:
            fc1_weight = fc1_weight.index_select(1, state["parameter_closure_columns"])
            conv2_weight = conv2_weight.index_select(0, state["parameter_closure_channels"])
        conv2_pool_adjoint = _linear_input_adjoint(fc1_adjoint, fc1_weight).reshape(
            saved["conv2_pool"].shape
        )
        conv2_relu_adjoint = _maxpool2d_adjoint_out(
            grad_output=conv2_pool_adjoint,
            indices=saved["conv2_pool_indices"],
            output_shape=tuple(saved["conv2_relu"].shape),
            layer=model.pool,
            fatal_selector_status=fatal_selector_status,
            fatal_estimator_status=fatal_estimator_status,
        )
        conv2_adjoint = _relu_input_adjoint(conv2_relu_adjoint, saved["conv2"])
        conv1_pool_adjoint = _conv2d_input_adjoint_out(
            grad_output=conv2_adjoint,
            weight=conv2_weight,
            output_shape=tuple(saved["conv1_pool"].shape),
            layer=model.conv2,
            fatal_selector_status=fatal_selector_status,
            fatal_estimator_status=fatal_estimator_status,
        )
        conv1_relu_adjoint = _maxpool2d_adjoint_out(
            grad_output=conv1_pool_adjoint,
            indices=saved["conv1_pool_indices"],
            output_shape=tuple(saved["conv1_relu"].shape),
            layer=model.pool,
            fatal_selector_status=fatal_selector_status,
            fatal_estimator_status=fatal_estimator_status,
        )
        conv1_adjoint = _relu_input_adjoint(conv1_relu_adjoint, saved["conv1"])
        return {
            "conv1": conv1_adjoint,
            "conv2": conv2_adjoint,
            "fc1": fc1_adjoint,
            "fc2": logits_adjoint,
        }
    raise CATConfigurationError("Vision native adjoint requires MNISTMLP or MNISTConvNet.")


def _convnet_native_activation_adjoints(
    *,
    state: dict[str, Any],
    model: MNISTConvNet,
    logits: torch.Tensor,
    target: torch.Tensor,
    fatal_selector_status: torch.Tensor,
    fatal_estimator_status: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Return ConvNet layer output adjoints for static fallback checks.

    Inputs:
        state: Workload state with saved ConvNet forward tensors.
        model: MNISTConvNet instance.
        logits: FP32 CUDA tensor with shape [batch, classes].
        target: INT64 CUDA tensor with shape [batch].
        fatal_selector_status: INT32 CUDA deferred status scalar.
    Outputs:
        Mapping from layer name to FP32 CUDA output adjoint.
    Assumptions:
        The caller already knows the model is the ConvNet route.
    Operations:
        Delegates to the shared native adjoint path.
    Use case:
        Keep the named ConvNet proof root stable.
    """

    return _vision_native_activation_adjoints(
        state=state,
        model=model,
        logits=logits,
        target=target,
        fatal_selector_status=fatal_selector_status,
        fatal_estimator_status=fatal_estimator_status,
    )


def _acquire_vision_native_exact(
    *,
    state: dict[str, Any],
    model: nn.Module,
    parameter_spans: tuple[tuple[str, int, int], ...],
    active_indices: torch.Tensor,
    active_count: torch.Tensor,
    fatal_selector_status: torch.Tensor,
    fatal_estimator_status: torch.Tensor,
    loss_value: torch.Tensor,
    values: torch.Tensor,
) -> None:
    """Implement the acquire vision native exact operation for the supplied inputs."""
    linear_sources = state.get("linear_sources", {})
    conv_sources = state.get("conv_sources", {})
    if not linear_sources and not conv_sources:
        raise CATConfigurationError("Vision CAT exact acquisition has no activation-gradient sources.")
    del loss_value
    with torch.no_grad():
        adjoints = _vision_native_activation_adjoints(
            state=state,
            model=model,
            logits=state["logits"],
            target=state["target"],
            fatal_selector_status=fatal_selector_status,
            fatal_estimator_status=fatal_estimator_status,
        )

    if state.get("native_all_active", False):
        coordinate_count = parameter_spans[-1][2]
        for name in conv_sources:
            source, _ = conv_sources[name]
            layer = getattr(model, name)
            weight_start, bias_start = _weight_bias_starts(parameter_spans, name)
            torch.ops.CAT.conv2d_all_active_selected_backward_values(
                source.detach().contiguous(),
                adjoints[name].detach().contiguous(),
                layer.weight.detach().contiguous(),
                coordinate_count,
                weight_start,
                bias_start,
                layer.stride[0],
                layer.stride[1],
                layer.padding[0],
                layer.padding[1],
                layer.dilation[0],
                layer.dilation[1],
                layer.groups,
                layer.bias is not None,
                fatal_selector_status,
                fatal_estimator_status,
                values,
            )
        for name in linear_sources:
            source, _ = linear_sources[name]
            layer = getattr(model, name)
            weight_start, bias_start = _weight_bias_starts(parameter_spans, name)
            torch.ops.CAT.linear_all_active_backward_values(
                source.detach().contiguous(),
                adjoints[name].detach().contiguous(),
                coordinate_count,
                weight_start,
                bias_start,
                layer.bias is not None,
                fatal_selector_status,
                fatal_estimator_status,
                values,
            )
        return values

    for name in conv_sources:
        _conv2d_selected_values(
            state=state,
            parameter_spans=parameter_spans,
            model=model,
            name=name,
            grad_output=adjoints[name],
            active_indices=active_indices,
            active_count=active_count,
            fatal_selector_status=fatal_selector_status,
            fatal_estimator_status=fatal_estimator_status,
            values=values,
        )
    for name in linear_sources:
        _linear_selected_values(
            state=state,
            parameter_spans=parameter_spans,
            model=model,
            name=name,
            grad_output=adjoints[name],
            active_indices=active_indices,
            active_count=active_count,
            fatal_selector_status=fatal_selector_status,
            fatal_estimator_status=fatal_estimator_status,
            values=values,
        )
    return values


@torch.no_grad()
def _vision_tensor_selected_values(
    *,
    state: dict[str, Any],
    model: MNISTConvNet,
    parameter_spans: tuple[tuple[str, int, int], ...],
    active_indices: torch.Tensor,
    active_count: torch.Tensor,
    values: torch.Tensor,
) -> torch.Tensor:
    """Write selected ConvNet gradients with tensor arithmetic only."""

    logits = state["logits"]
    target = state["target"]
    adjoints = _vision_tensor_activation_adjoints(state=state, model=model, logits=logits, target=target)
    modules = dict(model.named_modules())
    spans = {name: (start, stop) for name, start, stop in parameter_spans}
    positions = torch.arange(active_indices.numel(), device=active_indices.device)
    active = positions < active_count.to(device=positions.device)
    selected = active_indices.to(dtype=torch.int64)[active]
    for name, (source, _) in state["conv_sources"].items():
        layer = modules[name]
        entry = spans[f"{name}.weight"]
        bias = spans[f"{name}.bias"]
        layer_mask = (selected >= entry[0]) & (selected < bias[1])
        local = selected[layer_mask] - entry[0]
        output_positions = positions[active][layer_mask]
        if local.numel() == 0:
            continue
        patches = nn.functional.unfold(
            source,
            layer.kernel_size,
            dilation=layer.dilation,
            padding=layer.padding,
            stride=layer.stride,
        )
        grad = adjoints[name].reshape(adjoints[name].shape[0], layer.out_channels, -1)
        width = layer.in_channels * layer.kernel_size[0] * layer.kernel_size[1]
        weight_local = local[local < entry[1] - entry[0]]
        if weight_local.numel():
            channels = torch.div(weight_local, width, rounding_mode="floor")
            patch_local = weight_local.remainder(width)
            values[output_positions[local < entry[1] - entry[0]]] = torch.stack(
                [(grad[:, int(channel), :] * patches[:, int(column), :]).sum()
                 for channel, column in zip(channels.tolist(), patch_local.tolist())]
            )
        bias_local = local[local >= entry[1] - entry[0]] - (entry[1] - entry[0])
        if bias_local.numel():
            values[output_positions[local >= entry[1] - entry[0]]] = torch.stack(
                [adjoints[name][:, int(channel)].sum() for channel in bias_local.tolist()]
            )
    for name, (source, _) in state["linear_sources"].items():
        layer = modules[name]
        entry = spans[f"{name}.weight"]
        bias = spans[f"{name}.bias"]
        mask = (selected >= entry[0]) & (selected < bias[1])
        local = selected[mask] - entry[0]
        if local.numel() == 0:
            continue
        width = layer.in_features
        weight_mask = local < width * layer.out_features
        weight_local = local[weight_mask]
        if weight_local.numel():
            rows = torch.div(weight_local, width, rounding_mode="floor")
            columns = weight_local.remainder(width)
            values[positions[active][mask][weight_mask]] = torch.stack(
                [(adjoints[name][:, int(row)] * source[:, int(column)]).sum() for row, column in zip(rows.tolist(), columns.tolist())]
                )
        bias_local = local[~weight_mask] - width * layer.out_features
        if bias_local.numel():
            values[positions[active][mask][~weight_mask]] = torch.stack(
                [adjoints[name][:, int(row)].sum() for row in bias_local.tolist()]
            )
    return values


@torch.no_grad()
def _vision_tensor_mlp_selected_values(
    *,
    state: dict[str, Any],
    model: MNISTMLP,
    parameter_spans: tuple[tuple[str, int, int], ...],
    active_indices: torch.Tensor,
    active_count: torch.Tensor,
    values: torch.Tensor,
) -> torch.Tensor:
    """Write selected MLP Linear-row gradients using tensor arithmetic only."""

    expected_shape = (active_indices.numel(),)
    compact = values.numel() == active_indices.numel()
    if values.ndim != 1 or values.numel() not in {active_indices.numel(), parameter_spans[-1][2]}:
        raise CATConfigurationError(
            "MLP tensor acquisition source buffer must have exact parameter-map domain "
            f"shape {expected_shape}; received {tuple(values.shape)}."
        )

    adjoints = _vision_tensor_mlp_activation_adjoints(
        state=state,
        model=model,
        logits=state["logits"],
        target=state["target"],
    )
    positions = torch.arange(active_indices.numel(), device=active_indices.device)
    active = positions < active_count.to(device=positions.device)
    selected = active_indices[active]
    modules = dict(model.named_modules())
    spans = {name: (start, stop) for name, start, stop in parameter_spans}
    for name, (source, _) in state["linear_sources"].items():
        layer = modules[name]
        weight = spans[f"{name}.weight"]
        bias = spans[f"{name}.bias"]
        local_mask = (selected >= weight[0]) & (selected < bias[1])
        global_indices = selected[local_mask]
        if global_indices.numel() == 0:
            continue
        local = global_indices - weight[0]
        weight_size = layer.in_features * layer.out_features
        weight_mask = local < weight_size
        weight_local = local[weight_mask]
        rows = torch.div(weight_local, layer.in_features, rounding_mode="floor")
        columns = weight_local.remainder(layer.in_features)
        output_positions = positions[active][local_mask][weight_mask]
        if not compact:
            output_positions = global_indices[weight_mask]
        values[output_positions] = (
            adjoints[name][:, rows] * source[:, columns]
        ).sum(dim=0)
        bias_local = local[~weight_mask] - weight_size
        output_positions = positions[active][local_mask][~weight_mask]
        if not compact:
            output_positions = global_indices[~weight_mask]
        values[output_positions] = adjoints[name][:, bias_local].sum(dim=0)
    return values


def _vision_tensor_mlp_activation_adjoints(
    *, state: dict[str, Any], model: MNISTMLP, logits: torch.Tensor, target: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Propagate MLP activation adjoints with tensor operators only."""

    logits_adjoint = _vision_cross_entropy_adjoint(logits, target)
    fc2_activation_adjoint = _linear_input_adjoint(logits_adjoint, model.fc3.weight)
    fc2_adjoint = _relu_input_adjoint(
        fc2_activation_adjoint, state["linear_sources"]["fc3"][0]
    )
    fc1_activation_adjoint = _linear_input_adjoint(fc2_adjoint, model.fc2.weight)
    fc1_adjoint = _relu_input_adjoint(
        fc1_activation_adjoint, state["linear_sources"]["fc2"][0]
    )
    return {"fc1": fc1_adjoint, "fc2": fc2_adjoint, "fc3": logits_adjoint}


def _vision_tensor_activation_adjoints(
    *, state: dict[str, Any], model: MNISTMLP | MNISTConvNet, logits: torch.Tensor, target: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Propagate ConvNet adjoints with PyTorch tensor operators only."""

    logits_adjoint = _vision_cross_entropy_adjoint(logits, target)
    if isinstance(model, MNISTMLP):
        fc2_activation_adjoint = _linear_input_adjoint(logits_adjoint, model.fc3.weight)
        fc2_adjoint = _relu_input_adjoint(
            fc2_activation_adjoint, state["linear_sources"]["fc3"][0]
        )
        fc1_activation_adjoint = _linear_input_adjoint(fc2_adjoint, model.fc2.weight)
        fc1_adjoint = _relu_input_adjoint(
            fc1_activation_adjoint, state["linear_sources"]["fc2"][0]
        )
        return {"fc1": fc1_adjoint, "fc2": fc2_adjoint, "fc3": logits_adjoint}
    saved = state["convnet_tensors"]
    fc1_activation_adjoint = _linear_input_adjoint(logits_adjoint, model.fc2.weight)
    fc1_adjoint = _relu_input_adjoint(fc1_activation_adjoint, saved["fc1"])
    conv2_pool_adjoint = _linear_input_adjoint(fc1_adjoint, model.fc1.weight).reshape(saved["conv2_pool"].shape)

    def pool_adjoint(grad: torch.Tensor, indices: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
        """Return the pool adjoint result for the supplied inputs."""
        result = torch.zeros(shape, dtype=grad.dtype, device=grad.device)
        result.flatten(2).scatter_add_(2, indices.flatten(2), grad.flatten(2))
        return result

    conv2_relu_adjoint = pool_adjoint(conv2_pool_adjoint, saved["conv2_pool_indices"], tuple(saved["conv2_relu"].shape))
    conv2_adjoint = _relu_input_adjoint(conv2_relu_adjoint, saved["conv2"])
    conv1_pool_adjoint = torch.nn.grad.conv2d_input(
        tuple(saved["conv1_pool"].shape),
        model.conv2.weight.to(dtype=torch.float64),
        conv2_adjoint.to(dtype=torch.float64),
        stride=model.conv2.stride,
        padding=model.conv2.padding,
    ).to(dtype=conv2_adjoint.dtype)
    conv1_relu_adjoint = pool_adjoint(conv1_pool_adjoint, saved["conv1_pool_indices"], tuple(saved["conv1_relu"].shape))
    conv1_adjoint = _relu_input_adjoint(conv1_relu_adjoint, saved["conv1"])
    return {"conv1": conv1_adjoint, "conv2": conv2_adjoint, "fc1": fc1_adjoint, "fc2": logits_adjoint}


@torch.no_grad()
def _vision_parameter_closure_selected_values(
    *,
    state: dict[str, Any],
    model: MNISTConvNet,
    parameter_spans: tuple[tuple[str, int, int], ...],
    active_indices: torch.Tensor,
    active_count: torch.Tensor,
    values: torch.Tensor,
) -> torch.Tensor:
    """Write exact selected and forced values for the channel closure route."""

    tensors = state["convnet_tensors"]
    columns = state["parameter_closure_columns"]
    channels = state["parameter_closure_channels"]
    logits = state["logits"]
    target = state["target"]
    positions = torch.arange(active_indices.numel(), device=active_indices.device)
    positions = positions[positions < active_count]
    selected = active_indices[positions]
    spans = {name: (start, stop) for name, start, stop in parameter_spans}

    d_logits = _vision_cross_entropy_adjoint(logits, target)
    d_fc1 = _relu_input_adjoint(
        _linear_input_adjoint(d_logits, model.fc2.weight), tensors["fc1"]
    )
    d_flat = d_fc1.matmul(model.fc1.weight.index_select(1, columns))
    d_conv2_pool = d_flat.reshape(tensors["conv2_pool"].shape)

    def pool_adjoint(grad: torch.Tensor, indices: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
        """Return the pool adjoint result for the supplied inputs."""
        result = torch.zeros(shape, dtype=grad.dtype, device=grad.device)
        result.flatten(2).scatter_add_(2, indices.flatten(2), grad.flatten(2))
        return result

    d_conv2_relu = pool_adjoint(
        d_conv2_pool,
        tensors["conv2_pool_indices"],
        tuple(tensors["conv2_relu"].shape),
    )
    d_conv2 = _relu_input_adjoint(d_conv2_relu, tensors["conv2"])
    d_conv1_pool = nn.functional.conv_transpose2d(
        d_conv2,
        model.conv2.weight.index_select(0, channels.to(device=logits.device)),
        bias=None,
        stride=model.conv2.stride,
        padding=model.conv2.padding,
        output_padding=0,
        groups=model.conv2.groups,
        dilation=model.conv2.dilation,
    )
    d_conv1_relu = pool_adjoint(
        d_conv1_pool,
        tensors["conv1_pool_indices"],
        tuple(tensors["conv1_relu"].shape),
    )
    d_conv1 = _relu_input_adjoint(d_conv1_relu, tensors["conv1"])

    def active_for(entry_name: str) -> torch.Tensor:
        """Return compact output positions owned by the named parameter."""
        entry = spans[entry_name]
        return positions[(selected >= entry[0]) & (selected < entry[1])]

    def write_conv(
        name: str,
        source: torch.Tensor,
        grad_output: torch.Tensor,
        output_channels: tuple[int, ...],
    ) -> None:
        """Write conv to the configured output."""
        layer = getattr(model, name)
        weight = spans[f"{name}.weight"]
        bias = spans[f"{name}.bias"]
        requested = active_for(f"{name}.weight")
        requested_bias = active_for(f"{name}.bias")
        width = layer.in_channels * layer.kernel_size[0] * layer.kernel_size[1]
        grad_flat = grad_output.reshape(grad_output.shape[0], len(output_channels), -1)
        output_channels_tensor = torch.as_tensor(output_channels, device=grad_output.device)
        bias_channel = active_indices[requested_bias] - bias[0]
        if requested.numel():
            local = active_indices[requested] - weight[0]
            channel = torch.div(local, width, rounding_mode="floor")
            requested_channels = torch.unique(torch.cat((channel, bias_channel)))
            compact_requested_channels = torch.searchsorted(output_channels_tensor, requested_channels)
            selected_grad_output = grad_flat.index_select(1, compact_requested_channels)
            patches = nn.functional.unfold(
                source,
                layer.kernel_size,
                dilation=layer.dilation,
                padding=layer.padding,
                stride=layer.stride,
            )
            selected_weight = torch.einsum(
                "nkl,nwl->kw",
                selected_grad_output,
                patches,
            ).reshape(requested_channels.numel(), layer.in_channels, *layer.kernel_size)
            compact_channel = torch.searchsorted(requested_channels, channel)
            values[requested] = selected_weight.reshape(requested_channels.numel(), width)[
                compact_channel, local.remainder(width)
            ]
        if requested_bias.numel():
            values[requested_bias] = grad_flat[:, torch.searchsorted(output_channels_tensor, bias_channel)].sum(dim=(0, 2))
        del grad_flat, output_channels_tensor, bias_channel
        if requested.numel():
            del local, channel, requested_channels, compact_requested_channels, selected_grad_output, patches, selected_weight, compact_channel

    write_conv("conv1", state["conv_sources"]["conv1"][0], d_conv1, tuple(range(model.conv1.out_channels)))
    write_conv("conv2", state["conv_sources"]["conv2"][0], d_conv2, channels)

    for name, grad_output, source in (
        ("fc1", d_fc1, tensors["flat"]),
        ("fc2", d_logits, tensors["fc1_activation"]),
    ):
        layer = getattr(model, name)
        weight = spans[f"{name}.weight"]
        bias = spans[f"{name}.bias"]
        width = layer.in_features
        requested = active_for(f"{name}.weight")
        if requested.numel():
            local = active_indices[requested] - weight[0]
            rows = torch.div(local, width, rounding_mode="floor")
            source_columns = local.remainder(width)
            if name == "fc1":
                source_columns = torch.searchsorted(columns, source_columns)
            requested_columns = torch.unique(source_columns)
            selected_source = source.index_select(1, requested_columns)
            selected_weight = grad_output.transpose(0, 1).matmul(selected_source)
            values[requested] = selected_weight[
                rows, torch.searchsorted(requested_columns, source_columns)
            ]
            del local, rows, source_columns, requested_columns, selected_source, selected_weight
        requested_bias = active_for(f"{name}.bias")
        if requested_bias.numel():
            values[requested_bias] = grad_output[:, active_indices[requested_bias] - bias[0]].sum(dim=0)
    return values


def _vision_parameter_closure_native_exact(
    *,
    state: dict[str, Any],
    model: MNISTConvNet,
    parameter_spans: tuple[tuple[str, int, int], ...],
    active_indices: torch.Tensor,
    active_count: torch.Tensor,
    fatal_selector_status: torch.Tensor,
    fatal_estimator_status: torch.Tensor,
    values: torch.Tensor,
) -> torch.Tensor:
    """Write parameter-closure values through registered native operators."""

    return _acquire_vision_native_exact(
        state=state,
        model=model,
        parameter_spans=parameter_spans,
        active_indices=active_indices,
        active_count=active_count,
        fatal_selector_status=fatal_selector_status,
        fatal_estimator_status=fatal_estimator_status,
        loss_value=state["logits"],
        values=values,
    )


def _weight_bias_starts(parameter_spans: tuple[tuple[str, int, int], ...], layer_name: str) -> tuple[int, int]:
    """Implement the weight bias starts operation for the supplied inputs."""
    spans = {name: (start, stop) for name, start, stop in parameter_spans}
    weight = spans.get(f"{layer_name}.weight")
    bias = spans.get(f"{layer_name}.bias")
    if weight is None or bias is None:
        raise CATConfigurationError(f"Missing parameter-map spans for {layer_name}.")
    return int(weight[0]), int(bias[0])


def build_linear_image_workload(
    config: Any,
    *,
    dataset_name: str,
    model_factory: Any,
    data_builder: Any | None = None,
    allowed_use_cases: set[str],
    recorder_factory: Any | None = None,
) -> Workload:
    """Build one validated linear image-classification protocol workload."""

    _require_linear_image_config(config, allowed_use_cases=allowed_use_cases)
    _seed_process(config)
    if not torch.cuda.is_available():
        raise CATConfigurationError(
            f"{dataset_name} linear workloads require CUDA; CPU fallback is unsupported."
        )
    if torch.device(config.experiment.device).type != "cuda":
        raise CATConfigurationError(f"{dataset_name} linear workloads require experiment.device='cuda'.")
    if data_builder is None:
        train_loader, evaluation_loader = build_linear_image_data(config, dataset_name=dataset_name)
    else:
        train_loader, evaluation_loader = data_builder(config)
    model = _build_model_with_initialisation_stream(
        model_factory,
        root_seed=int(config.experiment.seed),
    )
    model.train()
    cat_enabled = config.cat is not None
    geometry = None if cat_enabled else _build_linear_geometry(model, config)
    parameter_pairs = parameter_offsets = component_ids = component_families = component_runs = forced_runs = ()
    parameter_spans = () if cat_enabled else tuple(
        (entry.name, entry.offset_start, entry.offset_end) for entry in geometry.entries
    )

    def bind_coordinates(pairs: tuple, offsets: tuple, ids: tuple, families: tuple, runs: tuple, forced: tuple) -> None:
        """Retain the canonical coordinate tuples for this linear workload lifetime."""
        nonlocal parameter_pairs, parameter_offsets, component_ids, component_families, component_runs, forced_runs, parameter_spans
        parameter_pairs, parameter_offsets = pairs, offsets
        component_ids, component_families, component_runs, forced_runs = ids, families, runs, forced
        parameter_spans = tuple(
            (name, start, stop)
            for (name, _), (start, stop) in zip(pairs, offsets, strict=True)
        )
        if dense_cat:
            coordinate_count = offsets[-1][1] if offsets else 0
            state["coordinate_count"] = torch.tensor(coordinate_count, dtype=torch.int64, device="cuda")
            state["dense_values"] = torch.empty(coordinate_count, dtype=torch.float32, device="cuda")
        state["coordinate_data"] = (pairs, offsets, ids, families, runs, forced)
    control_kind = None if config.control is None else str(config.control.kind)
    route_id = f"{config.use_case.protocol_id}__{'cat' if cat_enabled else control_kind}"
    dense_cat = cat_enabled and config.cat.compute_level == "dense"
    native_cat = cat_enabled and config.cat.compute_level == "cpp_kernel"
    baseline_cpp = not cat_enabled and control_kind == "baseline_cpp"
    runtime = None
    if config.use_case.protocol_id == "heldout_linear_mnist":
        planned_step_count = int(config.training.max_steps) or int(config.training.epochs) * len(train_loader)
        snapshot_after_steps = _heldout_snapshot_steps(config, train_loader)
    else:
        planned_step_count = vision_planned_steps(config, len(train_loader))
        snapshot_after_steps = _mnist_checkpoint_schedule_for_steps(config, len(train_loader))
    _event_capacity = resolve_ordinary_event_capacity(
        config,
        planned_step_count,
        snapshot_after_steps,
        temporal_fill_loader_length=len(train_loader),
    )
    if cat_enabled:
        runtime = None
    elif baseline_cpp:
        ensure_lowrank_extension_loaded()
        require_registered_ops(
            ("linear_full_row_backward_values",)
            if isinstance(model, (MNISTLinear,))
            else ("linear_selected_backward_values",)
        )

    state: dict[str, Any] = {
        "route_id": route_id,
        "cat_estimator": None,
        "linear_full_row_residual_workspace": torch.empty(
            (config.data.batch_size, LINEAR_MNIST_OUTPUT_DIM),
            dtype=torch.float32,
            device="cuda",
        ),
        "fatal_selector_status": torch.zeros((), dtype=torch.int32, device="cuda"),
        "fatal_estimator_status": torch.zeros((), dtype=torch.int32, device="cuda"),
    }
    if dense_cat:
        state["dense_copy_failed_step"] = torch.full((), -1, dtype=torch.int64, device="cuda")
    optimiser = None
    if baseline_cpp:
        state["native_control"] = build_native_full_control_state(
            config, model, geometry, device="cuda"
        )
        state["fatal_selector_status"] = state["native_control"].fatal_selector_status
        state["fatal_estimator_status"] = state["native_control"].fatal_estimator_status
    elif not cat_enabled:
        options = optimizer_options(config)
        if options.lr_schedule.kind != "constant":
            raise CATConfigurationError("Linear image baseline requires a constant learning-rate schedule.")
        optimiser, _, optimiser_spans = build_dense_optimiser(model, geometry, config, options)

    def data_to_device(batch: Any, *, step: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the data to device result for the supplied inputs."""
        del step
        inputs, target = batch
        return (
            inputs.to(device="cuda", dtype=torch.float32, non_blocking=True),
            target.to(device="cuda", dtype=torch.int64, non_blocking=True),
        )

    def forward(selection: Any, batch: tuple[torch.Tensor, torch.Tensor], *, step: int) -> torch.Tensor:
        """Run the module forward operation for the supplied inputs."""
        del step
        inputs, target = batch
        input_flat = inputs.flatten(1).contiguous()
        if dense_cat:
            model.zero_grad(set_to_none=True)
            logits = model(inputs).contiguous()
        elif optimiser is not None:
            optimiser.zero_grad(set_to_none=False)
            logits = model(inputs).contiguous()
        else:
            with torch.no_grad():
                logits = model(inputs).contiguous()
        state["input_flat"] = input_flat
        state["target"] = target
        state["logits"] = logits
        return logits

    def loss(prediction: torch.Tensor, batch: tuple[torch.Tensor, torch.Tensor], *, step: int) -> torch.Tensor:
        """Return the loss result for the supplied inputs."""
        del step
        return nn.functional.cross_entropy(prediction, batch[1])

    def cat_forward(
        batch: tuple[torch.Tensor, torch.Tensor],
        *,
        active_indices: torch.Tensor,
        active_count: torch.Tensor,
        step: int,
    ) -> None:
        """Return the cat forward result for the supplied inputs."""
        del active_indices, active_count
        return forward(None, batch, step=step)

    diagnostic = getattr(config, "diagnostic", None)
    temporal_dense_steps: list[int] | None = (
        [] if diagnostic is not None and diagnostic.kind == "linear_mnist_temporal_fill" else None
    )
    temporal_report: dict[str, Any] | None = None

    def cat_exact(
        loss_value: torch.Tensor,
        *,
        active_indices: torch.Tensor,
        active_count: torch.Tensor,
        exact_out: torch.Tensor,
        step: int,
    ) -> None:
        """Return the cat exact result for the supplied inputs."""
        values = exact_out
        if dense_cat and not loss_value.requires_grad:
            return None
        batch_size = int(state["input_flat"].shape[0])
        residual_workspace = state["linear_full_row_residual_workspace"].narrow(
            0, 0, batch_size
        )
        if dense_cat:
            dense_values = state["dense_values"]
            try:
                backward_seed = (active_count > 0).to(dtype=loss_value.dtype)
                loss_value.backward(gradient=backward_seed)
                named_parameters = dict(model.named_parameters())
                for name, start, stop in parameter_spans:
                    gradient = named_parameters[name].grad
                    if gradient is None:
                        raise CATConfigurationError(f"Missing dense CAT gradient for {name}.")
                    dense_values[start:stop].copy_(gradient.detach().reshape(-1))
                if temporal_dense_steps is not None:
                    temporal_dense_steps.append(step)
                torch.ops.CAT.compact_indexed_values_copy_out(
                    dense_values,
                    active_indices,
                    active_count,
                    state["coordinate_count"],
                    values,
                    state["fatal_selector_status"],
                    state["dense_copy_failed_step"],
                    int(step),
                )
            finally:
                dense_values.zero_()
                model.zero_grad(set_to_none=True)
        elif not native_cat:
            linear_row_selected_gradient_reference(
                state["input_flat"],
                state["logits"],
                state["target"],
                active_indices,
                active_count,
                values,
            )
        else:
            torch.ops.CAT.linear_selected_row_backward_values(
                state["input_flat"],
                state["logits"],
                state["target"],
                residual_workspace,
                active_indices,
                active_count,
                state["fatal_selector_status"],
                state["fatal_estimator_status"],
                values,
            )
        return None

    cat_step = None
    if cat_enabled:
        ensure_lowrank_extension_loaded()
        if dense_cat:
            require_registered_ops(("compact_indexed_values_copy_out",))
        cat_step = build_public_cat_step(
            config=config,
            model=model,
            forward_fn=cat_forward,
            loss_fn=loss,
            exact_fn=cat_exact,
            planned_steps=planned_step_count,
            bind_coordinate_data=bind_coordinates,
            recorder_factory=recorder_factory,
            event_capacity=_event_capacity,
            setup_bindings=state,
            report_metadata=lambda: {
                "temporal_fill_report": temporal_report,
                "temporal_fill_dense_gradient_steps": temporal_dense_steps,
            } if temporal_report is not None else {},
        )
        selector_owner = getattr(cat_step, "_selector", None) or getattr(cat_step, "selector", None)
        estimator_owner = getattr(cat_step, "_estimator", None) or getattr(cat_step, "estimator", None)
        if selector_owner is not None:
            state["fatal_selector_status"] = selector_owner.fatal_selector_status
        if estimator_owner is not None:
            state["fatal_estimator_status"] = estimator_owner.fatal_estimator_status
            state["cat_estimator"] = estimator_owner
        if diagnostic is not None and diagnostic.kind == "linear_mnist_temporal_fill":
            temporal_report = dict(cat_step.report()["estimator"])
            temporal_report.update(
                {
                    "estimator_name": str(config.cat.estimator["name"]),
                    "dormant_truth_exposed_to_cat_count": 0,
                    "dormant_truth_read_by_estimator_count": 0,
                    "dormant_truth_read_by_optimizer_count": 0,
                    "dormant_truth_written_to_output_count": 0,
                    "dense_exact_gradient_materialised_count": 0,
                    "temporal_fill_truth_firewall_passed": True,
                }
            )
        runtime = cat_step

    def acquire_exact(selection: Any, loss_value: torch.Tensor, *, step: int, exact_out: torch.Tensor | None = None) -> torch.Tensor | None:
        """Return the acquire exact result for the supplied inputs."""
        if cat_enabled:
            if selection is None or exact_out is None:
                raise CATConfigurationError("CAT acquisition requires counted selection and its supplied exact_out.")
            return cat_exact(loss_value, active_indices=selection.active_indices,
                             active_count=selection.diagnostics.active_count_device, exact_out=exact_out, step=step)
        if not cat_enabled and not baseline_cpp:
            loss_value.backward()
            return optimiser.cat_parameter_gradients
        if baseline_cpp:
            batch_size = int(state["input_flat"].shape[0])
            residual_workspace = state["linear_full_row_residual_workspace"].narrow(
                0, 0, batch_size
            )
            values = torch.empty(LINEAR_MNIST_COORDINATES, dtype=torch.float32, device="cuda")
            torch.ops.CAT.linear_full_row_backward_values(
                state["input_flat"],
                state["logits"],
                state["target"],
                residual_workspace,
                state["fatal_selector_status"],
                state["fatal_estimator_status"],
                values,
            )
            return values

    def prepare_optimizer_state(selection: Any, exact_active: torch.Tensor, estimate: Any, *, step: int) -> None:
        """Return the prepare optimizer state result for the supplied inputs."""
        if cat_enabled:
            raise CATConfigurationError("CATStep.step owns optimiser preparation for enabled CAT workloads.")

        if baseline_cpp:
            del selection, exact_active, estimate
            return

        del selection, exact_active, estimate, step

    def apply_update(selection: Any, exact_active: torch.Tensor, estimate: Any, *, step: int) -> _StepResult:
        """Apply update to the supplied state."""
        if cat_enabled:
            raise CATConfigurationError("CATStep.step owns optimiser updates for enabled CAT workloads.")
        if baseline_cpp:
            del selection, estimate
            flop_facts = apply_native_full_control(
                state["native_control"],
                exact_active,
                completed_optimizer_steps=int(step),
                planned_optimizer_steps=planned_step_count,
            )
            result = _StepResult(successful_commit=True, flop_facts=flop_facts)
            return result
        del exact_active, estimate
        for group in optimiser.param_groups:
            group["lr"] = float(options.learning_rate)
        optimiser.step()
        return _empty_update_result()

    def evaluator() -> Mapping[str, float]:
        """Return the evaluator result for the supplied inputs."""
        metrics: dict[str, Any] = dict(
            _evaluate(model, evaluation_loader, int(config.training.validation_max_batches))
        )
        if runtime is not None:
            estimator = state["cat_estimator"]
            metrics.update(estimator.report())
        return metrics

    if cat_step is not None:
        cat_optimiser = getattr(cat_step, "optimiser", None)
        if cat_optimiser is None:
            cat_optimiser = state["cat_optimiser"]
        model_provenance = _model_applier_provenance(model, cat_optimiser)
    elif baseline_cpp:
        model_provenance = _model_applier_provenance(model, state["native_control"].optimizer_applier)
    else:
        membership, _ = decay_parameter_projection(geometry, str(options.weight_decay_scope))
        model_provenance = _model_pinned_provenance(model, optimiser, optimiser_spans, options, membership)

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
        cat_step=cat_step,
        cat_recorder=state.get("cat_recorder"),
        snapshot_after_steps=snapshot_after_steps,
        native_control=state.get("native_control"),
        optimiser=optimiser,
        snapshot_writer=_heldout_snapshot_writer(config, model),
        _geometry=geometry,
        _model_provenance=model_provenance,
        step_flops=_bound_linear_image_flop_provider(
            config=config,
            model=model,
            geometry=geometry,
            coordinate_count=(parameter_spans[-1][2] if parameter_spans else None),
            unit_ids=tuple(component_ids),
            pinned_optimizer=optimiser is not None,
        ),
        metadata={
            "route_id": route_id,
            "vision_raw_data_identity": train_loader.vision_raw_data_identity,
            "cat_runtime": runtime,
            "config_path": config.source_config.as_posix(),
            "dataset_root": str(config.data.root),
            "prepared_manifest": str(config.data.prepared_manifest),
            "loss": config.training.loss,
            "update_rule": config.optimizer.rule,
        },
    )


def _heldout_error_summary(
    *,
    dormant_value_count: int,
    sse_total: float,
    abs_total: float,
    bias_total: float,
    zero_sse_total: float,
    zero_abs_total: float,
    zero_bias_total: float,
    mean_sse_total: float,
    mean_abs_total: float,
    mean_bias_total: float,
    sst_total: float,
    variance_sum: float,
    variance_count: int,
) -> dict[str, Any]:
    """Return held-out error and fill baselines from FP64 reductions."""

    if dormant_value_count:
        count = float(dormant_value_count)
        metrics: dict[str, Any] = {
            "conditional_mse": sse_total / count,
            "conditional_rmse": math.sqrt(sse_total / count),
            "conditional_mae": abs_total / count,
            "conditional_bias": bias_total / count,
            "zero_fill_mse": zero_sse_total / count,
            "zero_fill_rmse": math.sqrt(zero_sse_total / count),
            "zero_fill_mae": zero_abs_total / count,
            "zero_fill_bias": zero_bias_total / count,
            "mean_fill_mse": mean_sse_total / count,
            "mean_fill_rmse": math.sqrt(mean_sse_total / count),
            "mean_fill_mae": mean_abs_total / count,
            "mean_fill_bias": mean_bias_total / count,
        }
    else:
        metrics = {
            key: None
            for key in (
                "conditional_mse",
                "conditional_rmse",
                "conditional_mae",
                "conditional_bias",
                "zero_fill_mse",
                "zero_fill_rmse",
                "zero_fill_mae",
                "zero_fill_bias",
                "mean_fill_mse",
                "mean_fill_rmse",
                "mean_fill_mae",
                "mean_fill_bias",
            )
        }
    if variance_count and math.isfinite(variance_sum) and variance_sum > 0.0:
        metrics["conditional_variance_calibration_ratio"] = sse_total / variance_sum
    if dormant_value_count and math.isfinite(sst_total) and sst_total > 1.0e-12:
        metrics["r2_hold"] = 1.0 - (sse_total / sst_total)
        metrics["r2_applicability"] = "applicable"
        metrics["r2_reason"] = None
    else:
        metrics["r2_hold"] = None
        metrics["r2_applicability"] = "not_applicable"
        metrics["r2_reason"] = (
            "empty_dormant_set" if not dormant_value_count else "degenerate_mean_fill_denominator"
        )
    return metrics


def _heldout_numeric_policy(diagnostic: Any) -> dict[str, Any]:
    """Return the fixed numeric settings used by the held-out diagnostic."""

    psd = {
        "on_failure": "rescue",
        "jitter_initial": 1.0e-6,
        "jitter_multiplier": 10.0,
        "jitter_max": 1.0e-2,
        "d_min": 1.0e-8,
        "d_max": 1.0e6,
        "condition_warn": 1.0e8,
        "condition_fail": 1.0e12,
        "solve_clamp_fraction_warn": 0.05,
        "solve_clamp_fraction_fail": 0.50,
        "cond_var_abs_tol": 1.0e-10,
        "cond_var_rel_tol": 1.0e-6,
        "project_small_matrices": True,
    }
    policy: dict[str, Any] = {
        "psd": psd,
        "reduction_dtype": "float64",
        "r2_sst_threshold": 1.0e-12,
        "variance_calibration": "conditional_query_variance_only",
    }
    if diagnostic.estimator == "lowrank_diagonal":
        policy["lowrank"] = {
            "mean": "cumulative",
            "initial_state": "zero_no_prior",
            "lre_state_dtype": "float32",
            "lre_core_dtype": "float64",
            "lre_output_dtype": "float32",
            "covariance_normalization": "population",
            "covariance_update_policy": "cumulative_normalized_active_block",
            "covariance_projection_policy": "signed_core_qr_eigh_psd",
            "reducer": "signed_qr_eigh",
            "residual_abs_tol": 1.0e-12,
            "residual_rel_tol": 1.0e-3,
            "eig_tol": 1.0e-4,
            "eig_abs_tol": 1.0e-12,
            "projection_ridge": float(diagnostic.ridge),
            "reference_atol": 1.0e-6,
            "reference_rtol": 1.0e-5,
            "symmetry_atol": 1.0e-10,
            "rank": int(diagnostic.rank),
            "observation_history_capacity": 256,
        }
    elif diagnostic.estimator == "history_svd_ridge":
        policy["history_svd_ridge"] = {
            "rank": int(diagnostic.rank),
            "ridge": float(diagnostic.ridge),
            "history_length": int(diagnostic.history_length),
            "conditional_variance_semantics": "regularized_surrogate",
        }
    return policy


def _heldout_estimator_summary(estimator: Any | None, *, fit_observation_count: int) -> dict[str, Any]:
    """Return estimator telemetry allowed in the held-out diagnostic summary."""

    summary = {} if estimator is None else dict(estimator.report())
    for phase_field in (
        "warmup_steps_configured",
        "warmup_observation_count",
        "sparse_observation_count",
    ):
        summary.pop(phase_field, None)
    summary["diagnostic_fit_observation_count"] = int(fit_observation_count)
    return summary


def _check_heldout_estimator_status(estimator: Any, *, kind: str, phase: str, draw_id: int) -> None:
    """Reject a fatal estimator latch at an offline held-out operation boundary."""

    names = ("fatal_estimator_status",)
    if kind == "lowrank_diagonal":
        names += ("fatal_selector_status",)
    for name in names:
        code = int(getattr(estimator, name).detach().cpu().item())
        if code:
            raise RuntimeError(f"heldout {phase} draw {draw_id}: {name} code {code}")


def evaluate_heldout_linear_mnist(config: Any, snapshot_path: str, index_path: str, index_sha256: str) -> dict[str, Any]:
    """Evaluate exact held-out gradients from one verified producer snapshot."""

    if config.use_case.name != "heldout_linear_mnist":
        raise CATConfigurationError("held-out diagnostic requires heldout_linear_mnist use case")
    if config.use_case.protocol_id != "heldout_linear_mnist":
        raise CATConfigurationError("held-out diagnostic requires heldout_linear_mnist protocol")
    path = Path(snapshot_path)
    if not path_is_file(path):
        raise DataError("heldout snapshot missing")
    if not torch.cuda.is_available():
        raise CATConfigurationError("heldout_gradient requires CUDA; CPU fallback is unsupported.")
    producer = _load_and_verify_producer(config, path, Path(index_path), index_sha256)
    producer_config = producer["config"]
    snapshot = producer["snapshot"]

    _seed_process(producer_config)
    dataset = _mnist_train_dataset(producer_config, vision_raw_data_identity=producer["vision_raw_data_identity"])
    model = MNISTLinear().cuda()
    model.load_state_dict(snapshot["model_state_dict"])
    model.eval()
    geometry = _build_linear_geometry(model, producer_config)
    active_set = _heldout_active_set(geometry)
    estimator = _heldout_estimator(config, geometry.total_coordinates)
    D = torch.arange(geometry.total_coordinates, dtype=torch.int64, device="cuda")
    g_D = torch.empty(geometry.total_coordinates, dtype=torch.float32, device="cuda")
    n_D = torch.tensor(geometry.total_coordinates, dtype=torch.int64, device="cuda")
    (
        active_indices,
        active_count,
        dormant_indices,
        dormant_count,
        active_prefix,
        dormant_prefix,
    ) = _heldout_capacity_index_buffers(active_set, geometry.total_coordinates, device="cuda")

    diagnostic = config.diagnostic.heldout_gradient
    work_count = int(diagnostic.work_gradient_count)
    holdout_count = int(diagnostic.holdout_gradient_count)
    work_gradients = []
    draw_rows = []
    fit_observation_count = 0
    for draw_id in range(work_count):
        gradient = _heldout_full_gradient(
            model,
            geometry,
            dataset,
            batch_size=producer_config.data.batch_size,
            draw_seed=_derive_heldout_seed(int(config.experiment.seed), 0, draw_id),
        )
        work_gradients.append(gradient.detach().clone())
        if estimator is not None:
            g_D.copy_(gradient)
            estimator.observe(D, n_D, g_D, step=draw_id)
            _check_heldout_estimator_status(
                estimator, kind=diagnostic.estimator, phase="fit", draw_id=draw_id,
            )
            fit_observation_count += 1
        draw_rows.append({"stream_id": 0, "draw_id": draw_id})
    mean_work = torch.stack(work_gradients).double().mean(dim=0)

    truth_rows: list[dict[str, Any]] = []
    sse_total = 0.0
    sst_total = 0.0
    dormant_value_count = 0
    gamma_active_numerator = 0.0
    gamma_dormant_numerator = 0.0
    gamma_denominator = 0.0
    abs_total = 0.0
    bias_total = 0.0
    zero_sse_total = 0.0
    zero_abs_total = 0.0
    zero_bias_total = 0.0
    mean_sse_total = 0.0
    mean_abs_total = 0.0
    mean_bias_total = 0.0
    variance_sum = 0.0
    variance_count = 0
    for ordinal, draw_id in enumerate(range(work_count, work_count + holdout_count)):
        truth = _heldout_full_gradient(
            model,
            geometry,
            dataset,
            batch_size=producer_config.data.batch_size,
            draw_seed=_derive_heldout_seed(int(config.experiment.seed), 1, draw_id),
        )
        query = truth.index_select(0, active_prefix).contiguous()
        g_D[: active_prefix.numel()].copy_(query)
        estimated = (
            None
            if estimator is None
            else estimator.estimate(
                active_indices,
                active_count,
                dormant_indices,
                dormant_count,
                g_D,
                step=draw_id,
            )
        )
        if estimator is not None:
            _check_heldout_estimator_status(
                estimator, kind=diagnostic.estimator, phase="query", draw_id=draw_id,
            )
        prediction = torch.zeros_like(truth)
        if estimated is not None and estimated.values is not None:
            prediction.scatter_(
                0,
                dormant_prefix,
                estimated.values[: dormant_prefix.numel()],
            )
        truth_s = truth.index_select(0, dormant_prefix).double()
        predicted_s = prediction.index_select(0, dormant_prefix).double()
        residual = predicted_s - truth_s
        centred = mean_work.index_select(0, dormant_prefix) - truth_s
        zero_residual = -truth_s
        sse = float(residual.double().square().sum().detach().cpu())
        sst = float(centred.double().square().sum().detach().cpu())
        zero_sse = float(zero_residual.double().square().sum().detach().cpu())
        mean_sse = sst
        value_count = int(residual.numel())
        sse_total += sse
        sst_total += sst
        abs_total += float(residual.double().abs().sum().detach().cpu())
        bias_total += float(residual.double().sum().detach().cpu())
        zero_sse_total += zero_sse
        zero_abs_total += float(zero_residual.double().abs().sum().detach().cpu())
        zero_bias_total += float(zero_residual.double().sum().detach().cpu())
        mean_sse_total += mean_sse
        mean_abs_total += float(centred.double().abs().sum().detach().cpu())
        mean_bias_total += float(centred.double().sum().detach().cpu())
        dormant_value_count += int(residual.numel())
        gamma_active_numerator += float(truth.index_select(0, active_prefix).double().square().sum().detach().cpu())
        gamma_dormant_numerator += float((truth_s.double() * predicted_s.double()).sum().detach().cpu())
        gamma_denominator += float(truth.double().square().sum().detach().cpu())
        variance = None if estimated is None else estimated.conditional_variance_diag
        if variance is not None and residual.numel():
            variance_prefix = variance[: dormant_prefix.numel()]
            variance_sum += float(variance_prefix.double().sum().detach().cpu())
            variance_count += int(variance_prefix.numel())
        truth_rows.append(
            {
                "truth_row_id": ordinal,
                "draw_id": draw_id,
                "truth_digest": _tensor_sha256(truth),
                "prediction_digest": _tensor_sha256(prediction),
                "sse": sse,
                "sst": sst,
                "mse": sse / value_count if value_count else None,
                "mae": float(residual.double().abs().sum().detach().cpu()) / value_count if value_count else None,
                "bias": float(residual.double().sum().detach().cpu()) / value_count if value_count else None,
            }
        )
        draw_rows.append({"stream_id": 1, "draw_id": draw_id})

    gamma_active = gamma_active_numerator / gamma_denominator if gamma_denominator else 0.0
    gamma_dormant = gamma_dormant_numerator / gamma_denominator if gamma_denominator else 0.0
    error_summary = _heldout_error_summary(
        dormant_value_count=dormant_value_count,
        sse_total=sse_total,
        abs_total=abs_total,
        bias_total=bias_total,
        zero_sse_total=zero_sse_total,
        zero_abs_total=zero_abs_total,
        zero_bias_total=zero_bias_total,
        mean_sse_total=mean_sse_total,
        mean_abs_total=mean_abs_total,
        mean_bias_total=mean_bias_total,
        sst_total=sst_total,
        variance_sum=variance_sum,
        variance_count=variance_count,
    )
    estimator_report = _heldout_estimator_summary(estimator, fit_observation_count=fit_observation_count)
    summary = {
        "format_version": "cat_heldout_gradient_summary_v1",
        "producer_source_config": producer["provenance"]["source_config"],
        "producer_resolved_toml_sha256": producer["provenance"]["resolved_toml_sha256"],
        "snapshot_epoch": int(diagnostic.snapshot_epoch),
        "snapshot_model_state_sha256": snapshot["model_state_sha256"],
        "snapshot_sha256": producer["snapshot_entry"]["sha256"],
        "estimator": diagnostic.estimator,
        "selector": "fixed_linear_row",
        "requested_active_ratio": float(diagnostic.active_ratio),
        "functional_a_t": len(active_set["active_indices"]) / geometry.total_coordinates,
        "numeric_policy": _heldout_numeric_policy(diagnostic),
        "active_set_sha256": active_set["sha256"],
        "draw_plan_sha256": _json_sha256(draw_rows),
        "work_gradient_count": work_count,
        "holdout_gradient_count": holdout_count,
        **estimator_report,
        **error_summary,
        "gamma_active_contribution": gamma_active,
        "gamma_dormant_contribution": gamma_dormant,
        "gamma_alignment": gamma_active + gamma_dormant,
        "heldout_minibatch_derivation": "CAT_SEED",
        "heldout_minibatch_domain": "heldout_minibatch",
        "heldout_minibatch_root_seed": int(config.experiment.seed),
        "heldout_minibatch_streams": {
            "work": {"stream_id": 0, "draw_id_start": 0, "draw_id_stop_exclusive": work_count},
            "holdout": {
                "stream_id": 1,
                "draw_id_start": work_count,
                "draw_id_stop_exclusive": work_count + holdout_count,
            },
        },
    }
    draw_plan = {
        "format_version": "cat_heldout_draw_plan_v1",
        "rows": draw_rows,
        "sha256": summary["draw_plan_sha256"],
    }
    return {
        "summary": summary,
        "truth_rows": truth_rows,
        "draw_plan": draw_plan,
        "active_set": active_set,
    }


def _parameter_entries(
    model: nn.Module,
    owner_id: str,
    registrations: tuple[tuple[str, nn.Parameter], ...],
) -> tuple[tuple[_ParameterEntry, ...], dict[str, tuple[int, int]], int]:
    """Implement the parameter entries operation for the supplied inputs."""
    entries: list[_ParameterEntry] = []
    roles = dict(
        zip(
            (name for name, _ in registrations),
            explicit_parameter_group_membership(model, registrations),
            strict=True,
        )
    )
    spans_by_name: dict[str, tuple[int, int]] = {}
    offset = 0
    seen: set[int] = set()
    for name, parameter in registrations:
        if id(parameter) in seen:
            continue
        seen.add(id(parameter))
        ordinal = len(seen) - 1
        if not parameter.requires_grad:
            continue
        count = int(parameter.numel())
        entries.append(
            _ParameterEntry(
                name=name,
                param_id=ordinal,
                storage_id=f"storage_{ordinal}",
                offset_start=offset,
                offset_end=offset + count,
                shape=tuple(int(dimension) for dimension in parameter.shape),
                dtype=parameter.dtype,
                device=parameter.device,
                requires_grad=bool(parameter.requires_grad),
                frozen=not bool(parameter.requires_grad),
                cat_managed=True,
                forced_active=False,
                family=str(owner_id),
                parameter_group="decay" if roles[name] else "no_decay",
                aliases=(),
            )
        )
        spans_by_name[name] = (offset, offset + count)
        offset += count
    return tuple(entries), spans_by_name, offset


def _selector_unit(config: Any, *, default: str) -> str:
    """Implement the selector unit operation for the supplied inputs."""
    cat = getattr(config, "cat", None)
    if cat is None:
        return default
    return str(cat.selector["unit"])


def _mlp_linear_row_units(
    model: MNISTMLP,
    spans_by_name: dict[str, tuple[int, int]],
) -> tuple[_CATUnit, ...]:
    """Implement the mlp linear row units operation for the supplied inputs."""
    layers = (
        ("fc1", model.fc1.in_features, model.fc1.out_features, ("input_flat",)),
        ("fc2", model.fc2.in_features, model.fc2.out_features, ("fc1_activation",)),
        ("fc3", model.fc3.in_features, model.fc3.out_features, ("fc2_activation", "logits", "target")),
    )
    units: list[_CATUnit] = []
    for layer_name, in_features, out_features, dependencies in layers:
        weight_start, _ = spans_by_name[f"{layer_name}.weight"]
        bias_start, _ = spans_by_name[f"{layer_name}.bias"]
        for row in range(out_features):
            indices = tuple(
                (
                    *range(weight_start + row * in_features, weight_start + (row + 1) * in_features),
                    bias_start + row,
                )
            )
            units.append(
                _CATUnit(
                    unit_id=f"{layer_name}:linear_row:{row}",
                    family="linear_row",
                    flat_start=None,
                    flat_stop=None,
                    flat_indices=indices,
                    coordinate_cost=len(indices),
                    closure_dependencies=dependencies,
                    forced_active=False,
                    sparsify_enabled=True,
                    native_capabilities=("linear_selected_backward_values",),
                )
            )
    return tuple(units)


def _conv_output_channel_unit(
    *,
    unit_id: str,
    weight_start: int,
    bias_start: int,
    channel: int,
    channel_width: int,
    dependencies: tuple[str, ...],
) -> _CATUnit:
    """Implement the conv output channel unit operation for the supplied inputs."""
    indices = tuple(
        (
            *range(weight_start + channel * channel_width, weight_start + (channel + 1) * channel_width),
            bias_start + channel,
        )
    )
    return _CATUnit(
        unit_id=unit_id,
        family="conv_out_channel",
        flat_start=None,
        flat_stop=None,
        flat_indices=indices,
        coordinate_cost=len(indices),
        closure_dependencies=dependencies,
        forced_active=False,
        sparsify_enabled=True,
        native_capabilities=("conv2d_selected_output_channel_backward_values",),
    )


def _convnet_natural_component_units(
    model: MNISTConvNet,
    spans_by_name: dict[str, tuple[int, int]],
) -> tuple[_CATUnit, ...]:
    """Implement the convnet natural component units operation for the supplied inputs."""
    units: list[_CATUnit] = []
    conv_specs = (
        ("conv1", model.conv1.out_channels, model.conv1.in_channels * 3 * 3, ("input_image",)),
        ("conv2", model.conv2.out_channels, model.conv2.in_channels * 3 * 3, ("conv1_pool",)),
    )
    for layer_name, out_channels, channel_width, dependencies in conv_specs:
        weight_start, _ = spans_by_name[f"{layer_name}.weight"]
        bias_start, _ = spans_by_name[f"{layer_name}.bias"]
        for channel in range(out_channels):
            units.append(
                _conv_output_channel_unit(
                    unit_id=f"{layer_name}:conv_out_channel:{channel}",
                    weight_start=weight_start,
                    bias_start=bias_start,
                    channel=channel,
                    channel_width=channel_width,
                    dependencies=dependencies,
                )
            )

    linear_specs = (
        ("fc1", model.fc1.in_features, model.fc1.out_features, ("conv2_pool_flat",)),
        ("fc2", model.fc2.in_features, model.fc2.out_features, ("fc1_activation", "logits", "target")),
    )
    for layer_name, in_features, out_features, dependencies in linear_specs:
        weight_start, _ = spans_by_name[f"{layer_name}.weight"]
        bias_start, _ = spans_by_name[f"{layer_name}.bias"]
        for row in range(out_features):
            indices = tuple(
                (
                    *range(weight_start + row * in_features, weight_start + (row + 1) * in_features),
                    bias_start + row,
                )
            )
            units.append(
                _CATUnit(
                    unit_id=f"{layer_name}:linear_row:{row}",
                    family="linear_row",
                    flat_start=None,
                    flat_stop=None,
                    flat_indices=indices,
                    coordinate_cost=len(indices),
                    closure_dependencies=dependencies,
                    forced_active=False,
                    sparsify_enabled=True,
                    native_capabilities=("linear_selected_backward_values",),
                )
            )
    return tuple(units)


def _convnet_final_channel_units(
    model: MNISTConvNet,
    spans_by_name: dict[str, tuple[int, int]],
) -> tuple[_CATUnit, ...]:
    """Build final-convolution channel units from the live model dimensions."""

    conv_weight_start, conv_weight_stop = spans_by_name["conv2.weight"]
    conv_bias_start, conv_bias_stop = spans_by_name["conv2.bias"]
    fc1_weight_start, fc1_weight_stop = spans_by_name["fc1.weight"]
    out_channels, in_channels, kernel_height, kernel_width = model.conv2.weight.shape
    fc1_out_features, fc1_in_features = model.fc1.weight.shape
    if conv_weight_stop - conv_weight_start != out_channels * in_channels * kernel_height * kernel_width:
        raise CATConfigurationError("ConvNet conv2 weight span does not match the live model shape.")
    if conv_bias_stop - conv_bias_start != out_channels:
        raise CATConfigurationError("ConvNet conv2 bias span does not match the live model shape.")
    if fc1_weight_stop - fc1_weight_start != fc1_out_features * fc1_in_features:
        raise CATConfigurationError("ConvNet fc1 weight span does not match the live model shape.")
    if fc1_in_features % out_channels != 0:
        raise CATConfigurationError("ConvNet fc1 input width is not divisible by conv2 channels.")
    channel_weight_width = in_channels * kernel_height * kernel_width
    channel_spatial_width = fc1_in_features // out_channels
    units: list[_CATUnit] = []
    for channel in range(out_channels):
        conv_indices = tuple(
            (*range(
                conv_weight_start + channel * channel_weight_width,
                conv_weight_start + (channel + 1) * channel_weight_width,
            ), conv_bias_start + channel)
        )
        column_start = channel * channel_spatial_width
        classifier_indices = tuple(
            fc1_weight_start + row * fc1_in_features + column
            for row in range(fc1_out_features)
            for column in range(column_start, column_start + channel_spatial_width)
        )
        indices = (*conv_indices, *classifier_indices)
        units.append(
            _CATUnit(
                unit_id=f"conv2:conv_out_channel:{channel}",
                family="conv_out_channel",
                flat_start=None,
                flat_stop=None,
                flat_indices=indices,
                coordinate_cost=len(indices),
                closure_dependencies=("conv2_channel_activation", "fc1_input_columns"),
                forced_active=False,
                sparsify_enabled=True,
                native_capabilities=(),
            )
        )
    return tuple(units)


def _require_linear_mnist_config(config: Any) -> None:
    """Implement the require linear mnist config operation for the supplied inputs."""
    _require_linear_image_config(config, allowed_use_cases={"linear_mnist"})


def _require_student_mnist49_config(config: Any) -> None:
    """Require the exact closed Student-MNIST49 protocol card."""

    if config.use_case.name != "student_mnist49":
        raise CATConfigurationError(
            "student_mnist49 requires use_case.name='student_mnist49'."
        )
    if config.use_case.protocol_id != "student_mnist49":
        raise CATConfigurationError(
            "Student-MNIST49 requires protocol_id='student_mnist49'."
        )
    if config.data.dataset != "MNIST":
        raise CATConfigurationError(
            "student_mnist49 uses the complete canonical MNIST train/test members."
        )
    if config.data.batch_size != 256 or config.data.eval_batch_size != 256:
        raise CATConfigurationError("student_mnist49 requires batch_size=eval_batch_size=256.")
    if config.model.name != "student_mnist49_linear_7x7":
        raise CATConfigurationError(
            "student_mnist49 requires model.name='student_mnist49_linear_7x7'."
        )
    if (
        int(config.model.input_dim) != STUDENT_MNIST49_INPUT_DIM
        or int(config.model.output_dim) != STUDENT_MNIST49_OUTPUT_DIM
        or tuple(config.model.hidden_dims) != ()
        or config.model.activation != "identity"
        or not bool(config.model.bias)
    ):
        raise CATConfigurationError(
            "student_mnist49 requires exact Linear(49,10,bias=true) model metadata."
        )
    training = config.training
    source = getattr(config, "source_config", None)
    if not isinstance(source, (str, Path)) or Path(source).name not in {"experiment.toml", "resolved.toml"}:
        raise CATConfigurationError("student_mnist49 requires a valid source config path.")
    if (
        type(training.epochs) is not int
        or not 1 <= training.epochs <= 10
        or type(training.max_steps) is not int
        or training.max_steps < 0
        or (not config.allow_bounded_horizon and (training.epochs != 10 or training.max_steps != 0))
        or training.loss != "cross_entropy"
        or config.optimizer.rule != "sgd"
        or float(training.learning_rate) != 0.05
        or float(config.optimizer.weight_decay) != 0.0
        or float(config.optimizer.grad_clip_norm) != 0.0
        or bool(training.allow_tf32)
        or training.lr_schedule.kind != "constant"
        or training.precision.policy != "fp32"
    ):
        raise CATConfigurationError(
            "student_mnist49 training metadata does not match its closed protocol card."
        )
    if (
        config.optimizer.weight_decay_mode != "none"
        or config.optimizer.weight_decay_scope != "none"
        or config.optimizer.grad_clip_scope != "none"
    ):
        raise CATConfigurationError(
            "student_mnist49 requires zero momentum, decay, and clipping semantics."
        )
    if config.cat is None:
        return
    cat = config.cat
    if (
        cat.closure != "gradient"
        or cat.compute_level != "cpp_kernel"
        or int(cat.warmup_steps) != 256
        or cat.selector["unit"] != "linear_row"
        or cat.selector["name"] != "random_sparse_architectural"
        or float(cat.active_ratio) not in {0.10, 0.50}
    ):
        raise CATConfigurationError(
            "student_mnist49 CAT metadata must select one/five complete rows by ratio."
        )
    if cat.estimator["name"] not in {
        "zero",
        "lowrank_diagonal",
        "student_t_copula",
    }:
        raise CATConfigurationError("student_mnist49 has an unsupported estimator.")
    if cat.estimator["name"] == "student_t_copula":
        distribution = cat.distribution or {}
        student_distribution = distribution.get("student_t_copula")
        student_estimator = cat.estimator.get("student_t_copula")
        expected_student_distribution = {
            "conditional_samples": 64,
            "nu": 5,
            "uniform_clip": 1e-6,
        }
        expected_student_estimator = {
            "history_window": 256,
            "minimum_pair_support": 16,
            "refit_interval_steps": 1,
        }
        if not isinstance(student_distribution, Mapping) or any(
            student_distribution.get(key) != value
            for key, value in expected_student_distribution.items()
        ) or not isinstance(student_estimator, Mapping) or any(
            student_estimator.get(key) != value
            for key, value in expected_student_estimator.items()
        ):
            raise CATConfigurationError(
                "student_mnist49 requires the fixed Student-t copula card."
            )


def _require_linear_image_config(config: Any, *, allowed_use_cases: set[str]) -> None:
    """Implement the require linear image config operation for the supplied inputs."""
    expected_protocols = {
        "linear_mnist": "mnist_linear",
        "fashion_linear": "fashion_linear",
        "heldout_linear_mnist": "heldout_linear_mnist",
    }
    if config.use_case.name not in allowed_use_cases:
        raise CATConfigurationError(
            "linear image route supports only use_case.name in "
            f"{sorted(allowed_use_cases)!r}."
        )
    if config.use_case.protocol_id != expected_protocols[config.use_case.name]:
        raise CATConfigurationError(
            "linear image route got unsupported protocol_id "
            f"{config.use_case.protocol_id!r}."
        )
    expected_dataset = "FashionMNIST" if config.use_case.name == "fashion_linear" else "MNIST"
    if config.data.dataset != expected_dataset:
        raise CATConfigurationError(
        f"{config.use_case.name} requires data.dataset={expected_dataset!r}."
        )
    if config.model.name != "linear_classifier":
        raise CATConfigurationError("WS005/P038 supports only model.name='linear_classifier'.")
    if int(config.model.input_dim) != 784 or int(config.model.output_dim) != 10:
        raise CATConfigurationError("Linear-MNIST requires input_dim=784 and output_dim=10.")
    if tuple(config.model.hidden_dims) != () or config.model.activation != "none":
        raise CATConfigurationError("Linear-MNIST route does not support hidden layers.")
    if not bool(config.model.bias):
        raise CATConfigurationError("Linear-MNIST route requires bias=true.")
    if config.training.loss != "cross_entropy":
        raise CATConfigurationError("Linear-MNIST route requires cross_entropy loss.")
    if config.use_case.name == "fashion_linear":
        if config.optimizer.rule != "sgd":
            raise CATConfigurationError("fashion_linear requires optimizer.rule='sgd'.")
        if float(config.optimizer.learning_rate) != 1e-4:
            raise CATConfigurationError("fashion_linear requires optimizer.learning_rate=0.0001.")
    elif config.optimizer.rule not in {"momentum", "sgd"}:
        raise CATConfigurationError("Linear image route supports only SGD or momentum updates.")
    if float(config.optimizer.weight_decay) != 0.0 or float(config.optimizer.grad_clip_norm) != 0.0:
        raise CATConfigurationError("Linear-MNIST route supports no weight decay or gradient clipping.")
    if config.training.precision.policy != "fp32":
        raise CATConfigurationError("Linear-MNIST route supports only fp32 precision.")


def _require_vision_image_data_config(config: Any, *, allowed_use_cases: set[str]) -> None:
    """Implement the require vision image data config operation for the supplied inputs."""
    if config.use_case.name not in allowed_use_cases:
        raise CATConfigurationError(
            "vision image data route supports only use_case.name in "
            f"{sorted(allowed_use_cases)!r}."
        )
    if config.use_case.protocol_id != VISION_PROTOCOLS[config.use_case.name]:
        raise CATConfigurationError(
            "vision image route got unsupported protocol_id "
            f"{config.use_case.protocol_id!r}."
        )
    expected_dataset = VISION_IMAGE_DATASETS[config.use_case.name]
    if config.data.dataset != expected_dataset:
        raise CATConfigurationError(
        f"{config.use_case.name} requires data.dataset={expected_dataset!r}."
        )


def _require_vision_image_model_config(config: Any, *, allowed_use_cases: set[str]) -> None:
    """Implement the require vision image model config operation for the supplied inputs."""
    _require_vision_image_data_config(config, allowed_use_cases=allowed_use_cases)
    if config.use_case.name in {"mnist_mlp", "fashion_mlp"}:
        _require_mlp_model_config(config)
    elif config.use_case.name in {"mnist_convnet", "fashion_convnet"}:
        _require_convnet_model_config(config)
    else:
        raise CATConfigurationError("vision image model route received a non-MLP/ConvNet use case.")
    if config.training.loss != "cross_entropy":
        raise CATConfigurationError("vision image workloads require cross_entropy loss.")
    if config.optimizer.rule != "sgd":
        raise CATConfigurationError("vision image baseline supports only plain SGD.")
    expected_learning_rate = {
        "fashion_mlp": 1e-4,
        "fashion_convnet": 0.05,
    }.get(config.use_case.name)
    if expected_learning_rate is not None and float(config.optimizer.learning_rate) != expected_learning_rate:
        raise CATConfigurationError(
            f"{config.use_case.name} requires optimizer.learning_rate={expected_learning_rate}."
        )
    if config.use_case.name == "mnist_mlp" and config.optimizer.lr_schedule.kind != "constant":
        raise CATConfigurationError("mnist_mlp requires optimizer.lr_schedule.kind='constant'.")
    if float(config.optimizer.weight_decay) != 0.0 or float(config.optimizer.grad_clip_norm) != 0.0:
        raise CATConfigurationError("vision image baseline supports no weight decay or gradient clipping.")
    if config.training.precision.policy != "fp32":
        raise CATConfigurationError("vision image baseline supports only fp32 precision.")


def _require_mlp_model_config(config: Any) -> None:
    """Implement the require mlp model config operation for the supplied inputs."""
    if config.model.name != "mlp":
        raise CATConfigurationError("MNIST/Fashion MLP requires model.name='mlp'.")
    if int(config.model.input_dim) != 784 or int(config.model.output_dim) != 10:
        raise CATConfigurationError("MNIST/Fashion MLP requires input_dim=784 and output_dim=10.")
    if tuple(config.model.hidden_dims) != (128, 64):
        raise CATConfigurationError("MNIST/Fashion MLP requires hidden_dims=[128, 64].")
    if config.model.activation != "relu":
        raise CATConfigurationError("MNIST/Fashion MLP requires activation='relu'.")
    if not bool(config.model.bias):
        raise CATConfigurationError("MNIST/Fashion MLP requires bias=true.")


def _require_convnet_model_config(config: Any) -> None:
    """Implement the require convnet model config operation for the supplied inputs."""
    if config.model.name != "convnet_16_32_64":
        raise CATConfigurationError(
            "MNIST/Fashion ConvNet requires model.name='convnet_16_32_64'."
        )
    if int(config.model.input_dim) != 784 or int(config.model.output_dim) != 10:
        raise CATConfigurationError("MNIST/Fashion ConvNet requires input_dim=784 and output_dim=10.")
    if tuple(config.model.hidden_dims) != (16, 32, 64):
        raise CATConfigurationError(
            "MNIST/Fashion ConvNet requires hidden_dims=[16, 32, 64]."
        )
    if config.model.activation != "relu":
        raise CATConfigurationError("MNIST/Fashion ConvNet requires activation='relu'.")
    if not bool(config.model.bias):
        raise CATConfigurationError("MNIST/Fashion ConvNet requires bias=true.")


def _heldout_snapshot_steps(config: Any, train_loader: Any) -> dict[int, int]:
    """Implement the heldout snapshot steps operation for the supplied inputs."""
    if config.training.snapshot_role != "heldout_gradient_producer":
        return {}
    if int(config.training.max_steps) != 0:
        raise CATConfigurationError("heldout_gradient_producer snapshots require max_steps = 0")
    try:
        steps_per_epoch = len(train_loader)
    except TypeError as exc:
        raise CATConfigurationError("heldout_gradient_producer requires a sized train loader") from exc
    if steps_per_epoch <= 0:
        raise CATConfigurationError("heldout_gradient_producer train loader has no batches")
    return {int(epoch) * steps_per_epoch: int(epoch) for epoch in config.training.snapshot_epochs or ()}


def _heldout_snapshot_writer(config: Any, model: MNISTLinear) -> Any | None:
    """Return the non-resumable held-out producer snapshot writer."""

    if getattr(config.training, "snapshot_role", None) != "heldout_gradient_producer":
        return None
    entries: list[dict[str, Any]] = []
    bound_root: Path | None = None

    def _write(
        *,
        result_dir: Path,
        global_step: int,
        epoch: int,
        resolved_toml_sha256: str,
        cumulative_training_wall_time_seconds: float | None,
    ) -> Mapping[str, Any]:
        """Implement the write operation for the supplied inputs."""
        nonlocal bound_root
        result_root = Path(result_dir).resolve()
        if bound_root is not None and result_root != bound_root:
            raise ValueError("heldout snapshot writer cannot change result directory")
        if any(int(row["snapshot_epoch"]) == int(epoch) for row in entries):
            raise CATConfigurationError(f"duplicate heldout snapshot epoch {epoch}")
        snapshot_dir = result_root / "snapshots"
        if not snapshot_dir.resolve().is_relative_to(result_root):
            raise ValueError("heldout snapshot directory escapes result")
        os.makedirs(os_path(snapshot_dir), exist_ok=True)
        index_path = snapshot_dir / "index.json"
        index_name = os.path.join(os_path(snapshot_dir), index_path.name)
        if os.path.islink(index_name) or not index_path.resolve().is_relative_to(result_root):
            raise ValueError("heldout snapshot index escapes result")
        if entries:
            with open(os_path(index_path), encoding="utf-8") as stream:
                index = json.load(stream)
            if (not isinstance(index, dict) or index.get("format_version") != "cat_heldout_snapshot_index_v1"
                    or index.get("producer_seed") != int(config.experiment.seed)
                    or index.get("source_config") != config.source_config.as_posix()
                    or index.get("resolved_toml_sha256") != resolved_toml_sha256
                    or not isinstance(index.get("snapshots"), list)
                    or len(index["snapshots"]) != len(entries)):
                raise ValueError("heldout prior snapshot index mismatch")
            for row, previous in zip(index["snapshots"], entries, strict=True):
                if (not isinstance(row, dict) or not set(previous) <= set(row)
                        or any(row.get(key) != value for key, value in previous.items())
                        or type(row.get("completed_optimizer_steps")) is not int
                        or row["completed_optimizer_steps"] != previous["completed_optimizer_steps"]
                        or row.get("path") != previous["path"]
                        or row.get("sha256") != previous["sha256"]):
                    raise ValueError("heldout prior snapshot completion mismatch")
                prior = result_root / previous["path"]
                if (not prior.resolve().is_relative_to(result_root) or not path_is_file(prior)
                        or os.stat(os_path(prior)).st_size != previous["byte_length"]
                        or sha256_file(prior) != previous["sha256"]):
                    raise ValueError("heldout prior snapshot evidence mismatch")
        else:
            if os.path.lexists(os_path(index_path.parent) + os.sep + index_path.name):
                raise FileExistsError("heldout snapshot index already exists")
            index = {"format_version": "cat_heldout_snapshot_index_v1",
                     "producer_seed": int(config.experiment.seed),
                     "source_config": config.source_config.as_posix(),
                     "resolved_toml_sha256": resolved_toml_sha256, "snapshots": []}
        state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        model_digest = _model_state_sha256(state)
        relative = Path("snapshots") / f"epoch_{int(epoch):03d}.pt"
        payload = {
            "format": "cat_heldout_model_snapshot",
            "producer_resolved_toml_sha256": resolved_toml_sha256,
            "producer_seed": int(config.experiment.seed),
            "snapshot_epoch": int(epoch),
            "completed_optimizer_steps": int(global_step),
            "model_state_dict": state,
            "model_state_sha256": model_digest,
        }
        buffer = io.BytesIO()
        torch.save(payload, buffer)
        destination = result_root / relative
        parent = os_path(snapshot_dir)
        destination_name = os.path.join(parent, destination.name)
        fd, temporary = tempfile.mkstemp(prefix=".heldout-", dir=parent)
        primary_error: BaseException | None = None
        try:
            try:
                stream = os.fdopen(fd, "wb")
            except BaseException as exc:
                try:
                    os.close(fd)
                except OSError as close_error:
                    exc.add_note(f"Heldout snapshot descriptor close failed: {close_error!r}")
                raise
            with stream:
                stream.write(buffer.getvalue())
                stream.flush()
                os.fsync(stream.fileno())
            os.link(temporary, destination_name)
        except BaseException as exc:
            primary_error = exc
            raise
        finally:
            try:
                os.unlink(temporary)
            except OSError as exc:
                if primary_error is None:
                    raise
                primary_error.add_note(f"Heldout snapshot staging cleanup failed: {exc!r}")
        entry = {
            "name": f"epoch_{int(epoch):03d}",
            "producer_result": Path(result_dir).as_posix(),
            "producer_config": config.source_config.as_posix(),
            "resolved_toml_sha256": resolved_toml_sha256,
            "producer_resolved_toml_sha256": resolved_toml_sha256,
            "step": int(global_step),
            "epoch": int(epoch),
            "snapshot_epoch": int(epoch),
            "completed_global_step": int(global_step),
            "completed_optimizer_steps": int(global_step),
            "path": relative.as_posix(),
            "byte_length": os.stat(destination_name, follow_symlinks=False).st_size,
            "sha256": sha256_file(destination),
            "model_state_sha256": model_digest,
            "estimator_state_sha256": "0" * 64,
            "evaluation_role": "heldout_checkpoint",
        }
        index["snapshots"].append(entry)
        index["snapshots"].sort(key=lambda row: int(row["snapshot_epoch"]))
        write_json_atomic(index_path, index)
        entries.append(entry)
        entries.sort(key=lambda row: int(row["snapshot_epoch"]))
        bound_root = result_root
        return dict(entry)

    return _write


def _verify_heldout_data(config: Any, provenance: Mapping[str, Any]) -> dict[str, Any]:
    """Verify the prepared MNIST files against the bound producer's evidence."""

    try:
        digest = provenance["execution_identity"]["prepared_data_manifest_sha256"]
        if not isinstance(digest, str) or len(digest) != 64:
            raise ValueError("invalid producer manifest digest")
        identity = _verify_vision_raw_data(config, "MNIST", manifest_sha256=digest, require_raw_order=True)
        if provenance.get("downloaded_file_digests") != identity["raw_sha256"]:
            raise ValueError("producer raw digest mismatch")
        if provenance.get("vision_raw_data_identity") != identity:
            raise ValueError("producer loaded identity mismatch")
    except (CATConfigurationError, ValueError, TypeError, KeyError, AttributeError) as exc:
        raise EvidenceIntegrityError("heldout snapshot mismatch") from exc
    return identity


def _load_and_verify_producer(config: Any, snapshot_path: Path, index_path: Path, index_sha256: str) -> dict[str, Any]:
    """Verify the bound producer result and load exactly one scientific snapshot."""

    from ..outputs import (
        contained_heldout_snapshot,
        heldout_index_entry,
        heldout_producer_evidence,
        heldout_sha256,
    )

    producer_root = index_path.parent.parent
    status, provenance, producer_config, resolved_digest = heldout_producer_evidence(index_path, index_sha256)
    if provenance.get("resolved_toml_sha256") != resolved_digest:
        raise EvidenceIntegrityError("heldout snapshot mismatch")
    if not isinstance(provenance.get("source_config"), str):
        raise EvidenceIntegrityError("heldout snapshot mismatch")
    if producer_config.use_case.protocol_id != "heldout_linear_mnist":
        raise EvidenceIntegrityError("heldout snapshot mismatch")
    if producer_config.training.snapshot_role != "heldout_gradient_producer":
        raise EvidenceIntegrityError("heldout snapshot mismatch")
    model = producer_config.model
    if (
        producer_config.data.dataset != "MNIST"
        or model.name != "linear_classifier"
        or model.input_dim != 784
        or model.output_dim != 10
        or model.hidden_dims
        or model.activation != "none"
        or not model.bias
        or producer_config.training.loss != "cross_entropy"
    ):
        raise EvidenceIntegrityError("heldout snapshot mismatch")
    if int(producer_config.experiment.seed) != int(config.experiment.seed):
        raise EvidenceIntegrityError("heldout snapshot mismatch")
    epoch = int(config.diagnostic.heldout_gradient.snapshot_epoch)
    entry = heldout_index_entry(index_path, seed=int(config.experiment.seed), epoch=epoch,
                                 resolved_digest=resolved_digest, source_config=provenance["source_config"],
                                 index_sha256=index_sha256)
    expected_path = contained_heldout_snapshot(producer_root, entry.get("path"))
    try:
        matches_path = expected_path.resolve() == snapshot_path.resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        raise EvidenceIntegrityError("heldout snapshot mismatch") from exc
    if not matches_path:
        raise EvidenceIntegrityError("heldout snapshot mismatch")
    try:
        snapshot_bytes = snapshot_path.read_bytes()
    except FileNotFoundError as exc:
        raise DataError("heldout snapshot missing") from exc
    if len(snapshot_bytes) != entry["byte_length"] or hashlib.sha256(snapshot_bytes).hexdigest() != entry["sha256"]:
        raise EvidenceIntegrityError("heldout snapshot mismatch")
    vision_raw_data_identity = _verify_heldout_data(producer_config, provenance)
    subset = producer_config.data.subset
    train_examples = 60000 if subset is None else subset.train_examples
    batch_size = producer_config.data.batch_size
    if (type(train_examples) is not int or not 1 <= train_examples <= 60000
            or type(batch_size) is not int or batch_size <= 0
            or producer_config.training.max_steps != 0
            or epoch not in (producer_config.training.snapshot_epochs or ())):
        raise EvidenceIntegrityError("heldout snapshot mismatch")
    steps_per_epoch = (train_examples + batch_size - 1) // batch_size
    completed = entry.get("completed_optimizer_steps")
    if (type(completed) is not int or completed != epoch * steps_per_epoch
            or status.completed_global_step + 1 != producer_config.training.epochs * steps_per_epoch
            or completed > status.completed_global_step + 1):
        raise EvidenceIntegrityError("heldout snapshot mismatch")
    with io.BytesIO(snapshot_bytes) as stream:
        if stream.read(4) == b"PK\x03\x04":
            try:
                with zipfile.ZipFile(stream):
                    pass
            except (zipfile.BadZipFile, EOFError) as exc:
                raise EvidenceIntegrityError("heldout snapshot mismatch") from exc
    try:
        snapshot = torch.load(io.BytesIO(snapshot_bytes), map_location="cuda", weights_only=True)
    except pickle.UnpicklingError as exc:
        raise EvidenceIntegrityError("heldout snapshot mismatch") from exc
    fields = {"format", "producer_resolved_toml_sha256", "producer_seed", "snapshot_epoch",
              "completed_optimizer_steps", "model_state_dict", "model_state_sha256"}
    if not isinstance(snapshot, Mapping) or set(snapshot) != fields:
        raise EvidenceIntegrityError("heldout snapshot mismatch")
    if type(snapshot.get("format")) is not str or snapshot["format"] != "cat_heldout_model_snapshot":
        raise EvidenceIntegrityError("heldout snapshot mismatch")
    snapshot_seed = snapshot.get("producer_seed")
    if type(snapshot_seed) is not int or snapshot_seed != int(config.experiment.seed):
        raise EvidenceIntegrityError("heldout snapshot mismatch")
    if type(snapshot.get("snapshot_epoch")) is not int or snapshot["snapshot_epoch"] != epoch:
        raise EvidenceIntegrityError("heldout snapshot mismatch")
    snapshot_steps = snapshot.get("completed_optimizer_steps")
    if type(snapshot_steps) is not int or snapshot_steps != completed:
        raise EvidenceIntegrityError("heldout snapshot mismatch")
    if not heldout_sha256(snapshot.get("producer_resolved_toml_sha256")) or snapshot["producer_resolved_toml_sha256"] != resolved_digest:
        raise EvidenceIntegrityError("heldout snapshot mismatch")
    if not heldout_sha256(snapshot.get("model_state_sha256")) or snapshot["model_state_sha256"] != entry["model_state_sha256"]:
        raise EvidenceIntegrityError("heldout snapshot mismatch")
    state = snapshot.get("model_state_dict")
    shapes = {"linear.weight": (10, 784), "linear.bias": (10,)}
    if (not isinstance(state, Mapping) or set(state) != set(shapes)
            or any(not isinstance(state[name], torch.Tensor) or state[name].dtype != torch.float32
                   or state[name].layout != torch.strided or tuple(state[name].shape) != shape
                   for name, shape in shapes.items())):
        raise EvidenceIntegrityError("heldout snapshot mismatch")
    if snapshot.get("model_state_sha256") != _model_state_sha256(state):
        raise EvidenceIntegrityError("heldout snapshot mismatch")
    return {
        "config": producer_config,
        "vision_raw_data_identity": vision_raw_data_identity,
        "provenance": provenance,
        "status": status,
        "snapshot": snapshot,
        "snapshot_entry": entry,
    }


def _heldout_active_set(geometry: _Geometry) -> dict[str, Any]:
    """Validate the fixed classifier rows and return their active partition."""

    units = tuple(unit for unit in geometry.units if unit.family == "linear_row")
    entries = tuple((entry.name, entry.offset_start, entry.offset_end, tuple(entry.shape))
                    for entry in geometry.entries)
    if (geometry.total_coordinates != 7850
            or entries != (("linear.weight", 0, 7840, (10, 784)),
                           ("linear.bias", 7840, 7850, (10,)))
            or len(units) != 10 or len(geometry.units) != 10):
        raise CATConfigurationError("heldout fixed_linear_row requires the complete linear classifier geometry")
    for row, unit in enumerate(units):
        expected = (*range(row * 784, (row + 1) * 784), 7840 + row)
        if (unit.unit_id != f"linear_row:{row}" or unit.coordinate_cost != 785
                or tuple(sorted(unit.flat_indices)) != expected):
            raise CATConfigurationError("heldout fixed_linear_row has invalid row order or coordinates")
    active = tuple(sorted(int(index) for index in units[0].flat_indices))
    active_position = 0
    dormant_values: list[int] = []
    for index in range(geometry.total_coordinates):
        if active_position < len(active) and index == active[active_position]:
            active_position += 1
        else:
            dormant_values.append(index)
    if active_position != len(active):
        raise CATConfigurationError("heldout active coordinates are outside the geometry")
    dormant = tuple(dormant_values)
    payload = {
        "format_version": "cat_heldout_active_set_v1",
        "selector": "fixed_linear_row",
        "selected_unit_id": units[0].unit_id,
        "unit_ids": tuple(unit.unit_id for unit in units),
        "active_indices": active,
        "dormant_indices": dormant,
        "functional_a_t": len(active) / geometry.total_coordinates,
    }
    return {**payload, "sha256": _json_sha256(payload)}


def _heldout_capacity_index_buffers(
    active_set: Mapping[str, Any],
    dimension: int,
    *,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Implement the heldout capacity index buffers operation for the supplied inputs."""
    active_prefix = torch.tensor(active_set["active_indices"], dtype=torch.int64, device=device)
    dormant_prefix = torch.tensor(active_set["dormant_indices"], dtype=torch.int64, device=device)
    active_indices = torch.zeros(dimension, dtype=torch.int64, device=device)
    dormant_indices = torch.zeros(dimension, dtype=torch.int64, device=device)
    active_indices[: active_prefix.numel()].copy_(active_prefix)
    dormant_indices[: dormant_prefix.numel()].copy_(dormant_prefix)
    active_count = torch.tensor(active_prefix.numel(), dtype=torch.int64, device=device)
    dormant_count = torch.tensor(dormant_prefix.numel(), dtype=torch.int64, device=device)
    return active_indices, active_count, dormant_indices, dormant_count, active_prefix, dormant_prefix


def _heldout_estimator(config: Any, dimension: int) -> Any | None:
    """Implement the heldout estimator operation for the supplied inputs."""
    diagnostic = config.diagnostic.heldout_gradient
    name = diagnostic.estimator
    if name == "zero":
        return None
    if name == "history_svd_ridge":
        options = EstimatorOptions(
            name="history_svd_ridge",
            history=HistoryOptions(
                history_length=int(diagnostic.history_length),
                rank=int(diagnostic.rank),
                ridge=float(diagnostic.ridge),
            ),
            psd=PSDOptions(
                on_failure="rescue",
                jitter_initial=1.0e-6,
                jitter_multiplier=10.0,
                jitter_max=1.0e-2,
                d_min=1.0e-8,
                d_max=1.0e6,
                condition_warn=1.0e8,
                condition_fail=1.0e12,
                solve_clamp_fraction_warn=0.05,
                solve_clamp_fraction_fail=0.50,
                cond_var_abs_tol=1.0e-10,
                cond_var_rel_tol=1.0e-6,
                project_small_matrices=True,
            ),
        )
    elif name == "lowrank_diagonal":
        options = EstimatorOptions(
            name="lowrank_diagonal",
            lowrank=LowRankOptions(
                r_max=int(diagnostic.rank),
                projection_ridge=float(diagnostic.ridge),
                eig_tol=1e-4,
                eig_abs_tol=1e-12,
                residual_abs_tol=1e-12,
                residual_rel_tol=1e-3,
                write_conditional_variance=True,
                write_unconditional_variance=True,
                reference_atol=1.0e-6,
                reference_rtol=1.0e-5,
                symmetry_atol=1.0e-10,
                observation_history_capacity=256,
            ),
            psd=PSDOptions(
                on_failure="rescue",
                jitter_initial=1.0e-6,
                jitter_multiplier=10.0,
                jitter_max=1.0e-2,
                d_min=1.0e-8,
                d_max=1.0e6,
                condition_warn=1.0e8,
                condition_fail=1.0e12,
                solve_clamp_fraction_warn=0.05,
                solve_clamp_fraction_fail=0.50,
                cond_var_abs_tol=1.0e-10,
                cond_var_rel_tol=1.0e-6,
                project_small_matrices=True,
            ),
        )
    else:
        raise CATConfigurationError(f"unsupported heldout estimator: {name!r}")
    return build_estimator(
        options,
        distribution=DistributionOptions(),
        dimension=dimension,
        device=torch.device("cuda"),
        seed=int(getattr(getattr(config, "experiment", None), "seed", 0)),
        conditional_variance=True,
        unconditional_variance=name == "lowrank_diagonal",
    )


def _mnist_train_dataset(config: Any, *, vision_raw_data_identity: Mapping[str, Any]) -> Any:
    """Implement the mnist train dataset operation for the supplied inputs."""
    manifest = _vision_data_path(config.data.prepared_manifest)
    if not path_is_file(manifest):
        raise FileNotFoundError(f"Prepared real MNIST manifest is required at {manifest.as_posix()}")
    try:
        from torchvision import datasets, transforms
    except ModuleNotFoundError as exc:
        raise CATConfigurationError("torchvision is required for heldout MNIST loading.") from exc
    dataset = datasets.MNIST(
        root=str(_vision_data_path(config.data.root)),
        train=True,
        transform=transforms.ToTensor(),
        download=False,
    )
    actual = len(dataset)
    if actual != 60000:
        raise EvidenceIntegrityError("heldout snapshot mismatch") from CATConfigurationError(
            f"MNIST train split requires 60000 examples, got {actual}."
        )
    try:
        _verify_vision_tensors(dataset, dataset_name="MNIST", split="train",
                               identity=vision_raw_data_identity, count=60000)
    except (CATConfigurationError, KeyError, TypeError, AttributeError) as exc:
        raise EvidenceIntegrityError("heldout snapshot mismatch") from exc
    if config.data.subset is not None:
        from torch.utils.data import Subset

        dataset = Subset(dataset, subset_indices(config.data, "train_examples", len(dataset),
                                                 root_seed=int(config.experiment.seed),
                                                 domain="mnist_train"))
    return dataset


def _heldout_full_gradient(
    model: MNISTLinear,
    geometry: _Geometry,
    dataset: Any,
    *,
    batch_size: int,
    draw_seed: int,
) -> torch.Tensor:
    """Implement the heldout full gradient operation for the supplied inputs."""
    if len(dataset) < batch_size:
        raise CATConfigurationError("Held-out training dataset must contain at least one producer batch.")
    generator = torch.Generator()
    generator.manual_seed(draw_seed)
    indices = torch.randperm(len(dataset), generator=generator)[:batch_size].tolist()
    examples = [dataset[int(index)] for index in indices]
    inputs = torch.stack([example[0] for example in examples]).to(device="cuda", dtype=torch.float32)
    targets = torch.tensor([int(example[1]) for example in examples], dtype=torch.int64, device="cuda")
    model.zero_grad(set_to_none=True)
    logits = model(inputs)
    loss = nn.functional.cross_entropy(logits, targets)
    loss.backward()
    return _flatten_current_grads(model, geometry)


def _derive_heldout_seed(root_seed: int, stream_id: int, draw_id: int) -> int:
    """Implement the derive heldout seed operation for the supplied inputs."""
    return derive_seed(root_seed, "heldout_minibatch", stream_id, draw_id)


def _tensor_sha256(tensor: torch.Tensor) -> str:
    """Implement the tensor sha256 operation for the supplied inputs."""
    return sha256_bytes(tensor.detach().cpu().contiguous().numpy().tobytes(order="C"))


def _json_sha256(value: Any) -> str:
    """Implement the json sha256 operation for the supplied inputs."""
    from experiments.outputs import _strict_identity_value

    return sha256_bytes(
        json.dumps(_strict_identity_value(value), sort_keys=True, separators=(",", ":")).encode("utf-8")
    )


def _csv_cell(value: Any) -> Any:
    """Return one deterministic scalar or JSON cell for CSV evidence."""

    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (str, int, float)) or value is None:
        return value
    from experiments.outputs import _strict_identity_value

    return json.dumps(_strict_identity_value(value), sort_keys=True, separators=(",", ":"))


def _model_state_sha256(state: Mapping[str, torch.Tensor]) -> str:
    """Implement the model state sha256 operation for the supplied inputs."""
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        cpu = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(cpu.dtype).encode("utf-8"))
        digest.update(b"\0")
        for dimension in cpu.shape:
            digest.update(struct.pack("<Q", int(dimension)))
        digest.update(cpu.numpy().tobytes(order="C"))
    return digest.hexdigest()


def _build_model_with_initialisation_stream(model_factory: Any, *, root_seed: int) -> nn.Module:
    """Construct one CUDA model under the isolated model-initialisation child stream.

    Args:
        model_factory: Callable returning the unplaced PyTorch module.
        root_seed: Experiment root seed used to derive the child stream.

    Returns:
        The constructed module moved to CUDA.

    Assumptions:
        CUDA is available and the caller has already validated the configured CUDA device.

    Operations:
        Save the process RNG states, seed CPU and CUDA initialisers from the declared child
        stream, construct the model, move it to CUDA, then restore the process RNG states.
    """

    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        model_seed = derive_seed(int(root_seed), "model_initialisation")
        torch.manual_seed(model_seed)
        torch.cuda.manual_seed_all(model_seed)
        return model_factory().cuda()


def _flatten_current_grads(model: nn.Module, geometry: _Geometry) -> torch.Tensor:
    """Implement the flatten current grads operation for the supplied inputs."""
    values = torch.zeros(geometry.total_coordinates, dtype=torch.float32, device="cuda")
    named_parameters = dict(model.named_parameters())
    for entry in geometry.entries:
        parameter = named_parameters[entry.name]
        if parameter.grad is None:
            raise CATConfigurationError(f"Missing dense baseline gradient for {entry.name}.")
        values[entry.offset_start : entry.offset_end].copy_(parameter.grad.detach().reshape(-1))
    return values


def _apply_flat_update(
    model: nn.Module,
    geometry: _Geometry,
    update: torch.Tensor,
    learning_rate: float,
) -> None:
    """Apply flat update to the supplied state."""
    named_parameters = dict(model.named_parameters())
    with torch.no_grad():
        for entry in geometry.entries:
            parameter = named_parameters[entry.name]
            parameter.reshape(-1).add_(
                update[entry.offset_start : entry.offset_end],
                alpha=-learning_rate,
            )


def _evaluate(model: nn.Module, loader: Any, max_batches: int) -> Mapping[str, float]:
    """Implement the evaluate operation for the supplied inputs."""
    if max_batches < 0:
        raise CATConfigurationError("training.validation_max_batches must be non-negative.")
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    correct = 0
    total = 0
    loss_sum = 0.0
    with torch.no_grad():
        for inputs, target in islice(loader, max_batches if max_batches > 0 else None):
            inputs = inputs.to(device=device, dtype=torch.float32, non_blocking=device.type == "cuda")
            target = target.to(device=device, dtype=torch.int64, non_blocking=device.type == "cuda")
            logits = model(inputs)
            loss = nn.functional.cross_entropy(logits, target)
            loss_sum += float(loss.detach().cpu()) * int(target.numel())
            correct += int((logits.argmax(dim=1) == target).sum().detach().cpu())
            total += int(target.numel())
    if was_training:
        model.train()
    if total == 0:
        raise CATConfigurationError("Evaluation loader produced no MNIST samples.")
    return {"validation_cross_entropy": loss_sum / total, "validation_accuracy": correct / total}


verify_vision_raw_data = _verify_vision_raw_data
verify_heldout_data = _verify_heldout_data
