"""TwoMoons VQC252 workload, shot backend, and shift-gradient integration."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from cat.common import CATConfigurationError, derive_seed
from .quantum_vqc_120 import (
    VQC120Batch,
    VQC120Model,
    VQC120StatevectorShotBackend,
    VQC120_PARAMETER_COUNT,
    VQC120_TRAIN_ROWS,
    VQC120_VALIDATION_ROWS,
    build_vqc120_split,
    selected_vqc120_parameter_shift_gradient,
)
from experiments.metrics.quantum_shots import (
    QuantumShotCounter as _QuantumShotAccountant,
    ShotPurpose,
)
from ._subset import subset_indices

from . import (
    _empty_update_result,
    _StepResult,
    Workload,
    lowrank_memory_metadata_record,
    nn,
    scientific_snapshot_writer,
    torch,
)


def _selected_quantum_coordinates(indices: torch.Tensor, count: torch.Tensor) -> tuple[int, ...]:
    """Materialise the CAT-selected prefix for the host-side shift backend."""

    return tuple(indices[: int(count.detach().cpu())].detach().cpu().tolist())
from ._reference import (
    _CATUnit,
    _ParameterEntry,
    _Geometry,
    ReferenceOptimiser,
    _model_applier_provenance,
    _model_reference_provenance,
    _baseline_geometry,
    build_public_cat_step,
    _runtime_segment_descriptor,
    planned_steps,
)
from cat import EstimateResult

QuantumShotCounter = _QuantumShotAccountant

VQC252_QUBITS = 6
VQC252_ENCODING_PARAMETERS = VQC252_QUBITS * 2
VQC252_LAYERS = 20
VQC252_LAYER_PARAMETERS = VQC252_LAYERS * VQC252_QUBITS * 2
VQC252_PARAMETER_COUNT = VQC252_ENCODING_PARAMETERS + VQC252_LAYER_PARAMETERS
VQC252_STATE_SIZE = 1 << VQC252_QUBITS

_PURPOSE_CODE: dict[str, int] = {
    "base_loss": 0,
    "gradient_acquisition": 1,
    "validation": 2,
}


def _selected_index_tuple(selected_indices: Any) -> tuple[int, ...]:
    """Resolve selected VQC252 parameters at the workload boundary."""

    if selected_indices is None:
        return tuple(range(VQC252_PARAMETER_COUNT))
    if hasattr(selected_indices, "active_indices") and hasattr(selected_indices, "diagnostics"):
        raise CATConfigurationError("VQC252 selected indices must be a host integer sequence.")
    if isinstance(selected_indices, torch.Tensor):
        if selected_indices.ndim != 1 or selected_indices.dtype != torch.int64:
            raise CATConfigurationError("VQC252 selected indices must be an int64 vector.")
        return tuple(int(value) for value in selected_indices)
    try:
        selected = tuple(selected_indices)
    except TypeError as exc:
        raise CATConfigurationError(
            "VQC252 selected indices must be a host integer sequence."
        ) from exc
    if any(type(value) is not int for value in selected):
        raise CATConfigurationError("VQC252 selected indices must contain only host integers.")
    return selected


def _zero_bit_indices(qubit: int) -> tuple[int, ...]:
    """Return basis indices whose selected qubit bit is zero."""

    return tuple(index for index in range(VQC252_STATE_SIZE) if ((index >> qubit) & 1) == 0)


def _uint64_le(value: int) -> bytes:
    """Return one unsigned 64-bit little-endian digest component."""

    if value < 0:
        raise CATConfigurationError("VQC252 digest values must be non-negative.")
    return int(value).to_bytes(8, "little", signed=False)


def _apply_quantum_cat_update(
    applier: Any,
    runtime: Any,
    exact_active: Any,
    estimate: EstimateResult,
    *,
    step: int,
    planned_steps: int,
) -> None:
    """Apply exact and dormant quantum streams through the setup applier."""

    if not isinstance(estimate, EstimateResult):
        raise CATConfigurationError("Quantum CAT update requires an EstimateResult.")
    try:
        for segment_id in range(len(applier.parameter_records)):
            applier.apply_global_native_indexed(
                exact_active.global_indices,
                exact_active.count_device,
                exact_active.values,
                source="exact", semantics=None,
                segment_descriptor=_runtime_segment_descriptor(runtime, "active"),
                segment_id=segment_id,
            )
            applier.apply_global_native_indexed(
                runtime.dormant_indices, runtime.dormant_count_device, estimate.values,
                source="estimated", semantics=estimate.semantics,
                segment_descriptor=_runtime_segment_descriptor(runtime, "dormant"),
                segment_id=segment_id,
            )
    finally:
        applier._finish_logical_step()


def lowrank_memory_metadata(config: Any) -> Any:
    """Return the lowrank memory metadata result for the supplied inputs."""
    protocol_id = config.use_case.protocol_id
    if protocol_id == "synthetic_binary_vqc120":
        count = VQC120_PARAMETER_COUNT
    elif protocol_id in {"twomoons_vqc252", "quantum_vqc_vine_252"}:
        count = VQC252_PARAMETER_COUNT
    else:
        raise CATConfigurationError("LowRank memory preflight requires workload memory metadata")
    return lowrank_memory_metadata_record(
        config,
        parameter_count=count,
        metadata_source="experiments.workloads.quantum.lowrank_memory_metadata",
    )

TWOMOONS_VQC252_TRAIN_ROWS = 800
TWOMOONS_VQC252_VALIDATION_ROWS = 200
TWOMOONS_VQC252_TOTAL_ROWS = 1_000
TWOMOONS_VQC252_NOISE_STD = 0.1
VQC252_VINE_WINDOW_STARTS = (0, 26, 52, 78, 104, 130, 156, 182, 208, 226)


@dataclass(frozen=True)
class _TwoMoonsSplit:
    """Represent TwoMoonsSplit state and behaviour."""
    train_inputs: torch.Tensor
    train_targets: torch.Tensor
    validation_inputs: torch.Tensor
    validation_targets: torch.Tensor
    train_source_ids: tuple[int, ...]
    validation_source_ids: tuple[int, ...]
    data_sha256: str


class _VQCEpochLoader:
    """Yield deterministic epoch shuffles with packet-defined draw IDs."""

    def __init__(
        self,
        *,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        batch_size: int,
        root_seed: int,
        epochs: int,
    ) -> None:
        """Initialise the _VQCEpochLoader from the supplied arguments."""
        if batch_size <= 0 or epochs <= 0:
            raise CATConfigurationError("TwoMoonsVQC252 batch_size and epochs must be positive.")
        self.inputs = inputs
        self.targets = targets
        self.batch_size = int(batch_size)
        self.root_seed = int(root_seed)
        self.epochs = int(epochs)
        self._next_epoch = 0

    def __iter__(self) -> Iterator[VQC252Batch]:
        """Implement the iter   operation for the supplied inputs."""
        row_count = int(self.inputs.shape[0])
        epoch = self._next_epoch
        if epoch >= self.epochs:
            raise CATConfigurationError("TwoMoonsVQC252 epochs are exhausted.")
        self._next_epoch += 1
        generator = torch.Generator(device="cpu")
        generator.manual_seed(derive_seed(self.root_seed, "dataloader_order", epoch))
        order = torch.randperm(row_count, generator=generator).tolist()
        for offset in range(0, row_count, self.batch_size):
            positions = tuple(int(value) for value in order[offset : offset + self.batch_size])
            yield VQC252Batch(
                inputs=self.inputs[list(positions)],
                targets=self.targets[list(positions)],
                example_draw_ids=tuple(32 * (epoch * math.ceil(row_count / self.batch_size) + offset // self.batch_size) + i for i in range(len(positions))),
            )

    def __len__(self) -> int:
        """Implement the len   operation for the supplied inputs."""
        return math.ceil(int(self.inputs.shape[0]) / self.batch_size)


class _VQCFixedLoader:
    """Yield fixed-order validation batches."""

    def __init__(self, *, inputs: torch.Tensor, targets: torch.Tensor, batch_size: int) -> None:
        """Initialise the _VQCFixedLoader from the supplied arguments."""
        if batch_size <= 0:
            raise CATConfigurationError("TwoMoonsVQC252 eval_batch_size must be positive.")
        self.inputs = inputs
        self.targets = targets
        self.batch_size = int(batch_size)

    def __iter__(self) -> Iterator[VQC252Batch]:
        """Implement the iter   operation for the supplied inputs."""
        row_count = int(self.inputs.shape[0])
        for offset in range(0, row_count, self.batch_size):
            positions = tuple(range(offset, min(row_count, offset + self.batch_size)))
            yield VQC252Batch(
                inputs=self.inputs[list(positions)],
                targets=self.targets[list(positions)],
                example_draw_ids=positions,
            )

    def __len__(self) -> int:
        """Implement the len   operation for the supplied inputs."""
        return math.ceil(int(self.inputs.shape[0]) / self.batch_size)


class _VQC120EpochLoader:
    """Yield one epoch with stable source IDs and a private shuffle."""

    def __init__(
        self,
        *,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        source_ids: Sequence[int],
        batch_size: int,
        root_seed: int,
        epochs: int,
    ) -> None:
        """Initialise the _VQC120EpochLoader from the supplied arguments."""
        if batch_size <= 0 or epochs <= 0:
            raise CATConfigurationError("VQC120 batch size and epochs must be positive")
        if len(source_ids) != int(inputs.shape[0]) or targets.shape[0] != inputs.shape[0]:
            raise CATConfigurationError("VQC120 loader arrays and stable IDs disagree")
        self.inputs = inputs
        self.targets = targets
        self.source_ids = tuple(int(value) for value in source_ids)
        self.batch_size = int(batch_size)
        self.root_seed = int(root_seed)
        self.epochs = int(epochs)
        self._next_epoch = 0

    def __iter__(self) -> Iterator[VQC120Batch]:
        """Implement the iter   operation for the supplied inputs."""
        row_count = int(self.inputs.shape[0])
        epoch = self._next_epoch
        if epoch >= self.epochs:
            raise CATConfigurationError("VQC120 epochs are exhausted")
        self._next_epoch += 1
        generator = torch.Generator(device="cpu")
        generator.manual_seed(derive_seed(self.root_seed, "dataloader_order", epoch))
        order = tuple(int(value) for value in torch.randperm(row_count, generator=generator))
        for offset in range(0, row_count, self.batch_size):
            positions = order[offset : offset + self.batch_size]
            yield VQC120Batch(
                inputs=self.inputs[list(positions)],
                targets=self.targets[list(positions)],
                stable_example_ids=tuple(self.source_ids[position] for position in positions),
            )

    def __len__(self) -> int:
        """Implement the len   operation for the supplied inputs."""
        return math.ceil(int(self.inputs.shape[0]) / self.batch_size)


class _VQC120FixedLoader:
    """Yield validation examples in the fixed split order."""

    def __init__(
        self,
        *,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        source_ids: Sequence[int],
        batch_size: int,
    ) -> None:
        """Initialise the _VQC120FixedLoader from the supplied arguments."""
        self.inputs = inputs
        self.targets = targets
        self.source_ids = tuple(int(value) for value in source_ids)
        self.batch_size = int(batch_size)
        if self.batch_size <= 0 or len(self.source_ids) != int(inputs.shape[0]):
            raise CATConfigurationError("VQC120 validation loader is malformed")

    def __iter__(self) -> Iterator[VQC120Batch]:
        """Implement the iter   operation for the supplied inputs."""
        row_count = int(self.inputs.shape[0])
        for offset in range(0, row_count, self.batch_size):
            positions = tuple(range(offset, min(row_count, offset + self.batch_size)))
            yield VQC120Batch(
                inputs=self.inputs[list(positions)],
                targets=self.targets[list(positions)],
                stable_example_ids=tuple(self.source_ids[position] for position in positions),
            )

    def __len__(self) -> int:
        """Implement the len   operation for the supplied inputs."""
        return math.ceil(int(self.inputs.shape[0]) / self.batch_size)


def build_twomoons_vqc252(root_seed: int) -> tuple[Any, Any]:
    """Build the exact 1,000-row TwoMoonsVQC252 split."""

    split = _build_twomoons_split(root_seed=int(root_seed))
    return (
        (split.train_inputs, split.train_targets, split.train_source_ids),
        (split.validation_inputs, split.validation_targets, split.validation_source_ids),
    )


def build_synthetic_binary_vqc120(root_seed: int) -> tuple[Any, Any]:
    """Build the exact fixed two-Gaussian VQC120 train/validation split."""

    split = build_vqc120_split(int(root_seed))
    return (
        (split.train_inputs, split.train_targets, split.train_source_ids),
        (split.validation_inputs, split.validation_targets, split.validation_source_ids),
    )


def _quantum_parameter_units(model: Any, config: Any) -> tuple[_CATUnit, ...]:
    """Emit flat quantum parameters and optional fixed VQC vine windows."""

    parameter_count = (
        VQC120_PARAMETER_COUNT if isinstance(model, VQC120Model) else VQC252_PARAMETER_COUNT
    )
    if config.cat is None:
        unit = "quantum_parameter"
    else:
        cat = config.cat
        selector = cat["selector"] if isinstance(cat, Mapping) else cat.selector
        if not isinstance(selector, Mapping) or "unit" not in selector:
            raise CATConfigurationError("quantum CAT selector must define a unit")
        unit = str(selector["unit"])
    if unit == "quantum_parameter":
        return tuple(
            _CATUnit(
                unit_id=f"quantum_parameter:{index}",
                family="quantum_parameter",
                flat_start=index,
                flat_stop=index + 1,
                flat_indices=(index,),
                coordinate_cost=1,
                closure_dependencies=("parameter_shift",),
                forced_active=False,
                sparsify_enabled=True,
                native_capabilities=(),
            )
            for index in range(parameter_count)
        )
    if (
        unit == "vqc_vine_window"
        and config.use_case.protocol_id == "quantum_vqc_vine_252"
    ):
        return tuple(
            _CATUnit(
                unit_id=f"vqc_vine_window:{start}",
                family="vqc_vine_window",
                flat_start=start,
                flat_stop=min(start + 26, VQC252_PARAMETER_COUNT),
                flat_indices=tuple(range(start, min(start + 26, VQC252_PARAMETER_COUNT))),
                coordinate_cost=min(start + 26, VQC252_PARAMETER_COUNT) - start,
                closure_dependencies=("parameter_shift",),
                forced_active=False,
                sparsify_enabled=True,
                native_capabilities=(),
            )
            for start in VQC252_VINE_WINDOW_STARTS
        )
    raise CATConfigurationError(f"unsupported VQC selector unit: {unit!r}")


def _build_quantum_geometry(model: Any, config: Any) -> _Geometry:
    """Build the canonical registered VQC coordinate map."""

    if isinstance(model, VQC120Model):
        return _build_vqc120_geometry(model, config)
    if not isinstance(model, VQC252Model):
        raise CATConfigurationError("VQC parameter map requires VQC120Model or VQC252Model.")
    entries = (
        _ParameterEntry(
            name="encoding_weight",
            param_id=0,
            storage_id="storage_0",
            offset_start=0,
            offset_end=12,
            shape=(6, 2),
            dtype=model.encoding_weight.dtype,
            device=model.encoding_weight.device,
            requires_grad=True,
            frozen=False,
            cat_managed=True,
            forced_active=False,
            family="twomoons_vqc252",
            parameter_group="quantum_angle",
        ),
        _ParameterEntry(
            name="layer_angle",
            param_id=1,
            storage_id="storage_1",
            offset_start=12,
            offset_end=VQC252_PARAMETER_COUNT,
            shape=(20, 6, 2),
            dtype=model.layer_angle.dtype,
            device=model.layer_angle.device,
            requires_grad=True,
            frozen=False,
            cat_managed=True,
            forced_active=False,
            family="twomoons_vqc252",
            parameter_group="quantum_angle",
        ),
    )
    units = _quantum_parameter_units(model, config)
    return _Geometry(
        entries=entries,
        units=units,
        total_coordinates=VQC252_PARAMETER_COUNT,
        trainable_indices=tuple(range(VQC252_PARAMETER_COUNT)),
        forced_indices=(),
        candidate_indices=tuple(range(VQC252_PARAMETER_COUNT)),
        metadata={
            "protocol_id": config.use_case.protocol_id,
            "use_case": config.use_case.name,
            "model": "VQC252Model",
            "surface": "quantum_parameter",
            "coordinate_order": "encoding_weight[q,feature] then layer_angle[layer,qubit,Ry_before_Rz]",
            "unit_count": len(units),
        },
    )



def _build_vqc120_geometry(model: VQC120Model, config: Any) -> _Geometry:
    """Implement the build vqc120 geometry operation for the supplied inputs."""
    entries = (
        _ParameterEntry(
            name="w",
            param_id=0,
            storage_id="storage_0",
            offset_start=0,
            offset_end=VQC120_PARAMETER_COUNT,
            shape=(10, 6, 2),
            dtype=model.w.dtype,
            device=model.w.device,
            requires_grad=True,
            frozen=False,
            cat_managed=True,
            forced_active=False,
            family="synthetic_binary_vqc120",
            parameter_group="quantum_angle",
        ),
    )
    units = _quantum_parameter_units(model, config)
    domain = tuple(range(VQC120_PARAMETER_COUNT))
    return _Geometry(
        entries=entries,
        units=units,
        total_coordinates=VQC120_PARAMETER_COUNT,
        trainable_indices=domain,
        forced_indices=(),
        candidate_indices=domain,
        metadata={
            "protocol_id": config.use_case.protocol_id,
            "use_case": config.use_case.name,
            "model": "VQC120Model",
            "surface": "quantum_parameter",
            "coordinate_order": "w[layer,qubit,Ry_before_Rz]",
            "unit_count": len(units),
        },
    )

def _record_vqc252_shot_segments(
    shot_counter: _QuantumShotAccountant,
    *,
    active_counts: Sequence[int],
    warmup_steps: int,
    initial_segment: bool = False,
) -> None:
    """Record VQC252 workbook shot segments from realised completed steps.

    ``initial_segment`` labels a CAT-disabled control prefix without creating
    CAT warmup state. The remaining control steps retain their own segment.
    """

    completed_steps = len(active_counts)
    if completed_steps <= 0:
        return
    if completed_steps != shot_counter.workbook_gradient_acquisition_completed_steps:
        raise CATConfigurationError(
            "VQC252 shot segments require completed step and gradient counts to agree."
        )
    if int(warmup_steps) < 0:
        raise CATConfigurationError("VQC252 shot segment boundary must be non-negative.")
    warmup_completed = min(max(int(warmup_steps), 0), completed_steps)
    warmup_counts = tuple(int(value) for value in active_counts[:warmup_completed])
    sparse_counts = tuple(int(value) for value in active_counts[warmup_completed:])
    if warmup_counts and len(set(warmup_counts)) != 1:
        raise CATConfigurationError("VQC252 warmup shot segment requires a fixed selected count.")
    if sparse_counts and len(set(sparse_counts)) != 1:
        raise CATConfigurationError("VQC252 sparse shot segment requires a fixed selected count.")
    shot_counter.clear_segments()
    cumulative = 0
    if warmup_counts:
        cumulative += 2 * sum(warmup_counts) * int(shot_counter.shots_per_expectation)
        shot_counter.record_segment(
            segment="initial" if initial_segment else "cat_warmup",
            first_step=0,
            last_step=warmup_completed - 1,
            selected_count=warmup_counts[0],
            completed_steps=warmup_completed,
            cumulative_gradient_acquisition_shots_at_segment_end=cumulative,
        )
    if sparse_counts:
        cumulative += 2 * sum(sparse_counts) * int(shot_counter.shots_per_expectation)
        shot_counter.record_segment(
            segment="full_control" if initial_segment else "sparse",
            first_step=warmup_completed,
            last_step=completed_steps - 1,
            selected_count=sparse_counts[0],
            completed_steps=completed_steps - warmup_completed,
            cumulative_gradient_acquisition_shots_at_segment_end=cumulative,
        )


def _planned_vqc252_optimizer_steps(config: Any, *, steps_per_epoch: int) -> int:
    """Resolve the VQC252 optimiser horizon from the current training contract."""

    from . import vision_planned_steps

    return vision_planned_steps(config, steps_per_epoch)


def build_quantum_workload(config: Any, *, recorder_factory: Any | None = None) -> Workload:
    """Build one validated VQC trajectory through the shared transaction."""

    if config.use_case.protocol_id == "synthetic_binary_vqc120":
        return _build_synthetic_vqc120_workload(
            config,
            recorder_factory=recorder_factory,
        )
    _require_vqc252_config(config)
    split = _build_twomoons_split(root_seed=int(config.experiment.seed))
    train_indices = subset_indices(
        config.data,
        "train_examples",
        TWOMOONS_VQC252_TRAIN_ROWS,
        root_seed=int(config.experiment.seed),
        domain="twomoons_vqc252_train",
    )
    validation_indices = subset_indices(
        config.data,
        "val_examples",
        TWOMOONS_VQC252_VALIDATION_ROWS,
        root_seed=int(config.experiment.seed),
        domain="twomoons_vqc252_validation",
    )
    train_inputs = split.train_inputs[list(train_indices)]
    train_targets = split.train_targets[list(train_indices)]
    validation_inputs = split.validation_inputs[list(validation_indices)]
    validation_targets = split.validation_targets[list(validation_indices)]
    model = VQC252Model(root_seed=int(config.experiment.seed), device="cuda")
    model.train()
    if config.cat is None:
        geometry = _baseline_geometry(
            model,
            config,
            model_name="VQC252Model",
            parameter_group_membership=(False, False),
        )
    else:
        geometry = _build_quantum_geometry(model, config)
    if config.cat is None:
        optimiser = ReferenceOptimiser(
            model,
            geometry,
            config,
            steps_per_epoch=math.ceil(len(train_indices) / config.data.batch_size),
        )
    else:
        optimiser = None
    shots_per_expectation = int(config.quantum.shots_per_expectation)
    shot_counter = _QuantumShotAccountant(shots_per_expectation=shots_per_expectation)
    backend = VQC252StatevectorShotBackend(
        root_seed=int(config.experiment.seed),
        counter=shot_counter,
        shots=shots_per_expectation,
        device="cuda",
    )
    train_loader = _VQCEpochLoader(
        inputs=train_inputs,
        targets=train_targets,
        batch_size=config.data.batch_size,
        root_seed=int(config.experiment.seed),
        epochs=int(config.training.epochs),
    )
    steps_per_epoch = math.ceil(len(train_indices) / config.data.batch_size)
    evaluation_loader = _VQCFixedLoader(
        inputs=validation_inputs,
        targets=validation_targets,
        batch_size=config.data.eval_batch_size,
    )
    selected_count = _configured_selected_count(config)
    planned_optimizer_steps = _planned_vqc252_optimizer_steps(
        config,
        steps_per_epoch=steps_per_epoch,
    )
    state: dict[str, Any] = {
        "selection_steps": [],
        "packed_update_steps": [],
        "dormant_estimation_steps": [],
        "update_application_steps": [],
        "active_counts": [],
    }

    def data_to_device(batch: VQC252Batch, *, step: int) -> VQC252Batch:
        """Return the data to device result for the supplied inputs."""
        del step
        return VQC252Batch(
            inputs=batch.inputs.to(device="cuda", dtype=torch.float32, non_blocking=False),
            targets=batch.targets.to(device="cuda", dtype=torch.float32, non_blocking=False),
            example_draw_ids=batch.example_draw_ids,
        )

    def forward(selection: Any, batch: VQC252Batch, *, step: int) -> torch.Tensor:
        """Run the module forward operation for the supplied inputs."""
        model.train()
        tensor = _sample_unshifted_batch(
            model,
            backend,
            batch,
            global_step=step,
            purpose="base_loss",
        )
        state["last_probabilities"] = tensor
        state["last_batch"] = batch
        return tensor

    def loss(prediction: torch.Tensor, batch: VQC252Batch, *, step: int) -> torch.Tensor:
        """Return the loss result for the supplied inputs."""
        del step
        labels = batch.targets.to(device=prediction.device, dtype=torch.float32)
        return -(labels * prediction.log() + (1.0 - labels) * (1.0 - prediction).log()).mean()

    def acquire_exact(selection: Any, loss_value: torch.Tensor, *, step: int) -> torch.Tensor:
        """Return the acquire exact result for the supplied inputs."""
        del loss_value
        if config.cat is None:
            selected = tuple(range(VQC252_PARAMETER_COUNT))
            state["active_counts"].append(len(selected))
        else:
            selected = _selected_quantum_coordinates(selection.active_indices, selection.active_count)
            state["selection_steps"].append(int(step))
            state["last_selected_count"] = len(selected)
            state["active_counts"].append(len(selected))
        exact_source = selected_parameter_shift_gradient(
            model,
            backend,
            state["last_batch"],
            state["last_probabilities"],
            selected,
            global_step=step,
        )
        if config.cat is None:
            return exact_source
        selected_tensor = torch.as_tensor(selected, dtype=torch.int64, device=exact_source.device)
        return exact_source.index_select(0, selected_tensor)

    def cat_forward(
        batch: VQC252Batch,
        *,
        active_indices: torch.Tensor,
        active_count: torch.Tensor,
        step: int,
    ) -> None:
        """Run the VQC252 forward callback with CAT-owned selection inputs."""

        del active_indices, active_count
        model.train()
        tensor = _sample_unshifted_batch(
            model,
            backend,
            batch,
            global_step=step,
            purpose="base_loss",
        )
        state["last_probabilities"] = tensor
        state["last_batch"] = batch
        return tensor

    def cat_exact(
        loss_value: torch.Tensor,
        *,
        active_indices: torch.Tensor,
        active_count: torch.Tensor,
        exact_out: torch.Tensor,
        step: int,
    ) -> None:
        """Acquire VQC252 exact values with direct CAT-owned selection inputs."""

        del loss_value
        if config.cat is None:
            selected = tuple(range(VQC252_PARAMETER_COUNT))
        else:
            selected = _selected_quantum_coordinates(active_indices, active_count)
            state["selection_steps"].append(int(step))
            state["last_selected_count"] = len(selected)
        state["active_counts"].append(len(selected))
        selected_parameter_shift_gradient(
            model,
            backend,
            state["last_batch"],
            state["last_probabilities"],
            selected,
            global_step=step,
            exact_out=exact_out,
        )

    def prepare_optimizer_state(selection: Any, exact_active: Any, estimate: Any, *, step: int) -> None:
        """Return the prepare optimizer state result for the supplied inputs."""
        del selection, exact_active, estimate, step

    def apply_update(selection: Any, exact_active: torch.Tensor, estimate: Any, *, step: int) -> _StepResult:
        """Apply update to the supplied state."""
        if config.cat is None:
            if optimiser is None:
                raise CATConfigurationError("Quantum non-CAT execution requires an optimiser.")
            optimiser._apply_full(exact_active, step=step, planned_steps=planned_optimizer_steps)
            state["update_application_steps"].append(int(step))
            state["last_completed_step"] = int(step)
            return _empty_update_result()
        raise CATConfigurationError("VQC252 CAT updates are owned by CATStep.")

    def _record_periodic_vqc252_metrics(*, step: int, recorder: Any) -> None:
        """Implement the record periodic vqc252 metrics operation for the supplied inputs."""
        completed_steps = int(step) + 1
        if config.use_case.protocol_id != "quantum_vqc_vine_252":
            return
        if completed_steps <= int(config.cat.warmup_steps if config.cat is not None else 0):
            return
        if completed_steps % steps_per_epoch != 0:
            return
        if int(config.training.validation_max_batches) <= 0:
            raise CATConfigurationError(
                "VQC252 vine checkpoint evidence requires validation_max_batches > 0."
            )
        record = getattr(recorder, "record_diagnostic_metric_row", None)
        if not callable(record):
            return
        metrics = _evaluate(
            model,
            backend,
            evaluation_loader,
            max_batches=int(config.training.validation_max_batches),
            completed_steps=completed_steps,
        )
        if shot_counter.workbook_gradient_acquisition_completed_steps:
            _record_vqc252_shot_segments(
                shot_counter,
                active_counts=tuple(int(value) for value in state["active_counts"]),
                warmup_steps=(
                    int(config.cat.warmup_steps)
                    if config.cat is not None
                    else (256 if config.use_case.protocol_id == "quantum_vqc_vine_252" else 10)
                ),
                initial_segment=config.cat is None,
            )
        checkpoint_id = f"epoch_{completed_steps // steps_per_epoch}"
        checkpoint = shot_counter.checkpoint(
            checkpoint_id=checkpoint_id,
            completed_steps=completed_steps,
            selected_count=(
                state["active_counts"][0]
                if state["active_counts"] and len(set(state["active_counts"])) == 1
                else None
            ),
        )
        workbook = int(checkpoint["workbook_cumulative_gradient_acquisition_shots"])
        physical = int(checkpoint["quantum_total_shots"])
        record(
            {
                "completed_global_step": completed_steps,
                "completed_epoch": completed_steps // steps_per_epoch,
                "checkpoint_id": checkpoint_id,
                **dict(metrics),
                "workbook_cumulative_gradient_acquisition_shots": workbook,
                "quantum_total_shots": physical,
                "quantum_total_circuit_evaluations": checkpoint[
                    "quantum_total_circuit_evaluations"
                ],
            }
        )

    def evaluator() -> Mapping[str, Any]:
        """Return the evaluator result for the supplied inputs."""
        completed_steps = (
            int(cat_step.report()["completed_global_step"]) + 1
            if cat_step is not None
            else int(state.get("last_completed_step", -1)) + 1
        )
        metrics = _evaluate(
            model,
            backend,
            evaluation_loader,
            max_batches=int(config.training.validation_max_batches),
            completed_steps=completed_steps,
        )
        if shot_counter.workbook_gradient_acquisition_completed_steps:
            _record_vqc252_shot_segments(
                shot_counter,
                active_counts=tuple(int(value) for value in state["active_counts"]),
                warmup_steps=(
                    int(config.cat.warmup_steps)
                    if config.cat is not None
                    else (256 if config.use_case.protocol_id == "quantum_vqc_vine_252" else 10)
                ),
                initial_segment=config.cat is None,
            )
        checkpoint = shot_counter.checkpoint(
            checkpoint_id=f"completed_step_{completed_steps}",
            completed_steps=completed_steps,
            selected_count=(
                state["active_counts"][0]
                if state["active_counts"] and len(set(state["active_counts"])) == 1
                else None
            ),
        )
        workbook = int(checkpoint["workbook_cumulative_gradient_acquisition_shots"])
        physical = int(checkpoint["quantum_total_shots"])
        output: dict[str, Any] = {
            **metrics,
            "workbook_cumulative_gradient_acquisition_shots": workbook,
            "quantum_total_shots": physical,
            "quantum_total_circuit_evaluations": checkpoint["quantum_total_circuit_evaluations"],
            "_quantum_shots_summary": shot_counter.finalise(),
        }
        return output

    cat_setup: dict[str, Any] = {}
    cat_step = (
        build_public_cat_step(
            config=config,
            model=model,
            forward_fn=cat_forward,
            loss_fn=loss,
            exact_fn=cat_exact,
            planned_steps=planned_optimizer_steps,
            recorder_factory=recorder_factory,
            setup_bindings=cat_setup,
        )
        if config.cat is not None
        else None
    )
    snapshot_after_steps = {planned_optimizer_steps: f"step_{planned_optimizer_steps:012d}"}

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
        record_completed_cat_step=_record_periodic_vqc252_metrics,
        _model_provenance=(
            _model_applier_provenance(model, cat_setup["cat_optimiser"]) if cat_step is not None
            else _model_reference_provenance(model, optimiser)
        ),
        snapshot_after_steps=snapshot_after_steps,
        snapshot_writer=scientific_snapshot_writer(
            config=config,
            model=model,
            planned_optimizer_steps=planned_optimizer_steps,
            name_prefix="vqc252",
            evaluation_role_prefix="vqc252",
        ),
        metadata={
            "route_id": f"{config.use_case.protocol_id}__{'cat' if config.cat is not None else config.control.kind}",
            "config_path": config.source_config.as_posix(),
            "flops_applicable": False,
            "shots_per_expectation": shots_per_expectation,
            "selected_count": selected_count,
            "planned_optimizer_steps": planned_optimizer_steps,
            "dataset": "TwoMoonsVQC252",
            "data_sha256": split.data_sha256,
            "flat_order": geometry.metadata.get(
                "coordinate_order",
                "encoding_weight[q,feature] then layer_angle[layer,qubit,Ry_before_Rz]",
            ),
        },
        cat_step=cat_step,
        cat_recorder=cat_setup.get("cat_recorder"),
    )


def _build_synthetic_vqc120_workload(
    config: Any,
    *,
    recorder_factory: Any | None = None,
) -> Workload:
    """Build the exact synthetic-binary VQC120 shot trajectory."""

    _require_vqc120_config(config)
    split = build_vqc120_split(int(config.experiment.seed))
    train_indices = subset_indices(
        config.data,
        "train_examples",
        VQC120_TRAIN_ROWS,
        root_seed=int(config.experiment.seed),
        domain="synthetic_binary_vqc120_train",
    )
    validation_indices = subset_indices(
        config.data,
        "val_examples",
        VQC120_VALIDATION_ROWS,
        root_seed=int(config.experiment.seed),
        domain="synthetic_binary_vqc120_validation",
    )
    model = VQC120Model(root_seed=int(config.experiment.seed), device="cuda")
    model.train()
    if config.cat is None:
        geometry = _baseline_geometry(
            model,
            config,
            model_name="VQC120Model",
            parameter_group_membership=(False,),
        )
    else:
        geometry = _build_quantum_geometry(model, config)

    train_loader = _VQC120EpochLoader(
        inputs=split.train_inputs[list(train_indices)],
        targets=split.train_targets[list(train_indices)],
        source_ids=tuple(split.train_source_ids[index] for index in train_indices),
        batch_size=config.data.batch_size,
        root_seed=int(config.experiment.seed),
        epochs=int(config.training.epochs),
    )
    evaluation_loader = _VQC120FixedLoader(
        inputs=split.validation_inputs[list(validation_indices)],
        targets=split.validation_targets[list(validation_indices)],
        source_ids=tuple(
            split.validation_source_ids[index] for index in validation_indices
        ),
        batch_size=config.data.eval_batch_size,
    )
    optimiser = ReferenceOptimiser(
        model,
        geometry,
        config,
        steps_per_epoch=math.ceil(len(train_indices) / config.data.batch_size),
    ) if config.cat is None else None
    planned = planned_steps(config, train_loader)
    shots_per_expectation = int(config.quantum.shots_per_expectation)
    shot_counter = _QuantumShotAccountant(shots_per_expectation=shots_per_expectation)
    backend = VQC120StatevectorShotBackend(
        root_seed=int(config.experiment.seed),
        counter=shot_counter,
        shots=shots_per_expectation,
        device="cuda",
    )
    state: dict[str, Any] = {
        "selection_steps": [],
        "packed_update_steps": [],
        "dormant_estimation_steps": [],
        "update_application_steps": [],
        "active_counts": [],
    }

    def data_to_device(batch: VQC120Batch, *, step: int) -> VQC120Batch:
        """Return the data to device result for the supplied inputs."""
        del step
        return VQC120Batch(
            inputs=batch.inputs.to(device="cuda", dtype=torch.float32, non_blocking=False),
            targets=batch.targets.to(device="cuda", dtype=torch.float32, non_blocking=False),
            stable_example_ids=batch.stable_example_ids,
        )

    def forward(selection: Any, batch: VQC120Batch, *, step: int) -> torch.Tensor:
        """Run the module forward operation for the supplied inputs."""
        del selection
        probabilities = [
            backend.sampled_probability(
                model,
                batch.inputs[row],
                phase_code=0,
                checkpoint_or_step=step,
                stable_example_id=stable_id,
                purpose="base_loss",
            )
            for row, stable_id in enumerate(batch.stable_example_ids)
        ]
        state["last_batch"] = batch
        state["last_probabilities"] = torch.tensor(
            probabilities, dtype=torch.float32, device="cuda"
        )
        return state["last_probabilities"]

    def loss(prediction: torch.Tensor, batch: VQC120Batch, *, step: int) -> torch.Tensor:
        """Return the loss result for the supplied inputs."""
        del step
        labels = batch.targets.to(device=prediction.device, dtype=torch.float32)
        return -(
            labels * prediction.log()
            + (1.0 - labels) * (1.0 - prediction).log()
        ).mean()

    def acquire_exact(selection: Any, loss_value: torch.Tensor, *, step: int) -> torch.Tensor:
        """Return the acquire exact result for the supplied inputs."""
        del loss_value
        if config.cat is None:
            selected = tuple(range(VQC120_PARAMETER_COUNT))
            state["active_counts"].append(len(selected))
        else:
            selected = _selected_quantum_coordinates(selection.active_indices, selection.active_count)
            state["selection_steps"].append(int(step))
            state["active_counts"].append(len(selected))
        exact_source = selected_vqc120_parameter_shift_gradient(
            model,
            backend,
            state["last_batch"],
            state["last_probabilities"],
            selected,
            global_step=step,
        )
        if config.cat is None:
            return exact_source
        selected_tensor = torch.as_tensor(selected, dtype=torch.int64, device=exact_source.device)
        return exact_source.index_select(0, selected_tensor)

    def cat_forward(
        batch: VQC120Batch,
        *,
        active_indices: torch.Tensor,
        active_count: torch.Tensor,
        step: int,
    ) -> None:
        """Run the VQC120 forward callback with CAT-owned selection inputs."""

        del active_indices, active_count
        probabilities = [
            backend.sampled_probability(
                model,
                batch.inputs[row],
                phase_code=0,
                checkpoint_or_step=step,
                stable_example_id=stable_id,
                purpose="base_loss",
            )
            for row, stable_id in enumerate(batch.stable_example_ids)
        ]
        state["last_batch"] = batch
        state["last_probabilities"] = torch.tensor(
            probabilities, dtype=torch.float32, device="cuda"
        )
        return state["last_probabilities"]

    def cat_exact(
        loss_value: torch.Tensor,
        *,
        active_indices: torch.Tensor,
        active_count: torch.Tensor,
        exact_out: torch.Tensor,
        step: int,
    ) -> None:
        """Acquire VQC120 exact values with direct CAT-owned selection inputs."""

        del loss_value
        if config.cat is None:
            selected = tuple(range(VQC120_PARAMETER_COUNT))
        else:
            selected = _selected_quantum_coordinates(active_indices, active_count)
            state["selection_steps"].append(int(step))
        state["active_counts"].append(len(selected))
        selected_vqc120_parameter_shift_gradient(
            model,
            backend,
            state["last_batch"],
            state["last_probabilities"],
            selected,
            global_step=step,
            exact_out=exact_out,
        )

    def prepare_optimizer_state(
        selection: Any, exact_active: Any, estimate: Any, *, step: int
    ) -> None:
        """Return the prepare optimizer state result for the supplied inputs."""
        del selection, exact_active, estimate, step

    def apply_update(
        selection: Any, exact_active: torch.Tensor, estimate: Any, *, step: int
    ) -> _StepResult:
        """Apply update to the supplied state."""
        if config.cat is None:
            optimiser._apply_full(exact_active, step=step, planned_steps=planned)
        else:
            raise CATConfigurationError("VQC120 CAT updates are owned by CATStep.")
        state["update_application_steps"].append(int(step))
        state["last_completed_step"] = int(step)
        return _empty_update_result()

    def evaluator() -> Mapping[str, Any]:
        """Return the evaluator result for the supplied inputs."""
        completed_steps = (
            int(cat_step.report()["completed_global_step"]) + 1
            if cat_step is not None
            else int(state.get("last_completed_step", -1)) + 1
        )
        if shot_counter.workbook_gradient_acquisition_completed_steps != completed_steps:
            raise RuntimeError(
                "VQC120 acquisition and completion counts disagree: "
                f"acquired={shot_counter.workbook_gradient_acquisition_completed_steps}, "
                f"completed={completed_steps}"
            )
        metrics = _evaluate_vqc120(
            model,
            backend,
            evaluation_loader,
            max_batches=int(config.training.validation_max_batches),
            checkpoint=completed_steps,
        )
        active_counts = tuple(int(value) for value in state["active_counts"])
        selected_count = (
            active_counts[-1]
            if active_counts and len(set(active_counts)) == 1
            else None
        )
        checkpoint = shot_counter.checkpoint(
            checkpoint_id=f"completed_step_{completed_steps}",
            completed_steps=completed_steps,
            selected_count=selected_count,
        )
        workbook = int(checkpoint["workbook_cumulative_gradient_acquisition_shots"])
        physical = int(checkpoint["quantum_total_shots"])
        accuracy = float(metrics["validation_accuracy"])
        shot_summary = shot_counter.finalise()
        shot_evidence = backend.evidence()
        digest_fields = ("seed_digest_sha256", "outcome_count_digest_sha256")
        if (not isinstance(shot_evidence, Mapping)
                or set(shot_evidence) != {"format_version", "evaluation_count", *digest_fields}
                or shot_evidence.get("format_version") != "cat_vqc120_shot_evidence_v1"
                or type(shot_evidence.get("evaluation_count")) is not int
                or shot_evidence["evaluation_count"] < 0
                or shot_evidence["evaluation_count"] != shot_summary["quantum_total_circuit_evaluations"]
                or any(not isinstance(shot_evidence.get(key), str)
                       or len(shot_evidence[key]) != 64
                       or any(char not in "0123456789abcdef" for char in shot_evidence[key])
                       for key in digest_fields)):
            raise CATConfigurationError("VQC120 shot evidence is missing or invalid")
        shot_summary["vqc120_shot_evidence"] = dict(shot_evidence)
        output: dict[str, Any] = {
            **metrics,
            "val_acc_per_workbook_gradient_shot": accuracy / workbook if workbook else None,
            "val_acc_per_physical_total_shot": accuracy / physical if physical else None,
            "workbook_cumulative_gradient_acquisition_shots": workbook,
            "quantum_total_shots": physical,
            "quantum_total_circuit_evaluations": checkpoint["quantum_total_circuit_evaluations"],
            "_quantum_shots_summary": shot_summary,
        }
        return output

    cat_setup: dict[str, Any] = {}
    cat_step = (
        build_public_cat_step(
            config=config,
            model=model,
            forward_fn=cat_forward,
            loss_fn=loss,
            exact_fn=cat_exact,
            planned_steps=planned,
            recorder_factory=recorder_factory,
            setup_bindings=cat_setup,
        )
        if config.cat is not None
        else None
    )
    snapshot_after_steps = {planned: f"step_{planned:012d}"}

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
        snapshot_after_steps=snapshot_after_steps,
        snapshot_writer=scientific_snapshot_writer(
            config=config,
            model=model,
            planned_optimizer_steps=planned,
            name_prefix="vqc120",
            evaluation_role_prefix="vqc120",
        ),
        _model_provenance=(
            _model_applier_provenance(model, cat_setup["cat_optimiser"]) if cat_step is not None
            else _model_reference_provenance(model, optimiser)
        ),
        metadata={
            "route_id": f"{config.use_case.protocol_id}__{'cat' if config.cat is not None else config.control.kind}",
            "flops_applicable": False,
            "shots_per_expectation": shots_per_expectation,
            "dataset": "synthetic_binary",
            "data_provenance": {
                "data_protocol_id": config.use_case.protocol_id,
                "vqc120_data": {
                    "train_min": split.train_min,
                    "train_max": split.train_max,
                    "permutation_sha256": split.permutation_sha256,
                    "train_transformed_sha256": split.train_transformed_sha256,
                    "validation_transformed_sha256": split.validation_transformed_sha256,
                },
            },
            "flat_order": "w[layer,qubit,Ry_before_Rz]",
        },
        cat_step=cat_step,
        cat_recorder=cat_setup.get("cat_recorder"),
    )


def _evaluate_vqc120(
    model: VQC120Model,
    backend: VQC120StatevectorShotBackend,
    loader: _VQC120FixedLoader,
    *,
    max_batches: int,
    checkpoint: int,
) -> Mapping[str, float]:
    """Implement the evaluate vqc120 operation for the supplied inputs."""
    if max_batches < 0:
        raise CATConfigurationError("training.validation_max_batches must be non-negative")
    probabilities: list[float] = []
    labels: list[float] = []
    was_training = model.training
    model.eval()
    for batch_index, batch in enumerate(loader):
        if max_batches > 0 and batch_index >= max_batches:
            break
        device_batch = VQC120Batch(
            inputs=batch.inputs.to(device="cuda", dtype=torch.float32),
            targets=batch.targets.to(device="cuda", dtype=torch.float32),
            stable_example_ids=batch.stable_example_ids,
        )
        for row, stable_id in enumerate(device_batch.stable_example_ids):
            probabilities.append(
                backend.sampled_probability(
                    model,
                    device_batch.inputs[row],
                    phase_code=1,
                    checkpoint_or_step=checkpoint,
                    stable_example_id=stable_id,
                    purpose="validation",
                )
            )
            labels.append(float(device_batch.targets[row].detach().cpu().item()))
    if was_training:
        model.train()
    if not probabilities:
        raise CATConfigurationError("VQC120 validation produced no examples")
    correct = sum(
        (probability >= 0.5) == (label == 1.0)
        for probability, label in zip(probabilities, labels, strict=True)
    )
    bce = sum(
        -(label * math.log(probability) + (1.0 - label) * math.log(1.0 - probability))
        for probability, label in zip(probabilities, labels, strict=True)
    ) / len(probabilities)
    return {
        "validation_accuracy": correct / len(probabilities),
        "validation_bce": bce,
    }


def _require_vqc120_config(config: Any) -> None:
    """Implement the require vqc120 config operation for the supplied inputs."""
    if (
        config.use_case.name != "synthetic_binary_vqc120"
        or config.use_case.protocol_id != "synthetic_binary_vqc120"
    ):
        raise CATConfigurationError("synthetic VQC120 use_case/protocol mismatch")
    if config.data.dataset != "synthetic_binary":
        raise CATConfigurationError("VQC120 requires data.dataset='synthetic_binary'")
    if config.data.batch_size != 32 or config.data.eval_batch_size != 32:
        raise CATConfigurationError("VQC120 requires train/eval batch size 32")
    expected_model_card = {
        "name": "vqc120",
        "input_dim": 2,
        "hidden_dims": (6, 10),
        "activation": "quantum_ry_rz",
        "output_dim": 1,
        "bias": False,
    }
    actual_model_card = {
        "name": config.model.name,
        "input_dim": config.model.input_dim,
        "hidden_dims": config.model.hidden_dims,
        "activation": config.model.activation,
        "output_dim": config.model.output_dim,
        "bias": config.model.bias,
    }
    if actual_model_card != expected_model_card:
        raise CATConfigurationError("VQC120 requires the fixed model card.")
    if int(config.quantum.shots_per_expectation) != 1_000:
        raise CATConfigurationError("VQC120 requires model.name='vqc120' and 1,000 shots")
    if config.training.loss != "binary_cross_entropy" or config.training.update_rule != "sgd":
        raise CATConfigurationError("VQC120 requires BCE and plain SGD")
    if float(config.training.learning_rate) != 0.01:
        raise CATConfigurationError("VQC120 requires learning_rate=0.01")
    if float(config.training.weight_decay) != 0.0 or float(config.training.grad_clip_norm) != 0.0:
        raise CATConfigurationError("VQC120 forbids decay and clipping")
    if config.training.lr_schedule.kind != "constant":
        raise CATConfigurationError("VQC120 requires a constant learning rate")
    if config.training.precision.policy != "fp32" or bool(config.training.allow_tf32):
        raise CATConfigurationError("VQC120 requires FP32 with TF32 disabled")
    if (
        config.optimizer.grad_clip_scope != "none"
        or config.optimizer.weight_decay_mode != "none"
        or config.optimizer.weight_decay_scope != "none"
    ):
        raise CATConfigurationError("VQC120 requires zero-metadata SGD")
    if config.cat is not None:
        if config.cat.selector["unit"] != "quantum_parameter":
            raise CATConfigurationError("VQC120 requires quantum_parameter units")
        if config.cat.closure != "gradient" or config.cat.compute_level != "dense":
            raise CATConfigurationError("VQC120 requires gradient closure and dense compute")
        active_count = int(config.cat.active_count or 0)
        active_ratio = float(config.cat.active_ratio or 0.0)
        if active_count <= 0 and not 0.0 < active_ratio <= 1.0:
            raise CATConfigurationError("VQC120 requires a valid quantum parameter selection")


def _build_twomoons_split(root_seed: int) -> _TwoMoonsSplit:
    """Implement the build twomoons split operation for the supplied inputs."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(derive_seed(root_seed, "vqc_data"))
    theta0 = torch.rand(500, generator=generator, dtype=torch.float32) * math.pi
    theta1 = torch.rand(500, generator=generator, dtype=torch.float32) * math.pi
    class0 = torch.stack((torch.cos(theta0), torch.sin(theta0)), dim=1)
    class1 = torch.stack((1.0 - torch.cos(theta1), 0.5 - torch.sin(theta1)), dim=1)
    inputs = torch.cat((class0, class1), dim=0)
    targets = torch.cat((torch.zeros(500), torch.ones(500))).to(dtype=torch.float32)
    inputs = inputs + torch.randn(inputs.shape, generator=generator, dtype=torch.float32) * TWOMOONS_VQC252_NOISE_STD
    source_ids = torch.arange(TWOMOONS_VQC252_TOTAL_ROWS, dtype=torch.int64)
    order = torch.randperm(TWOMOONS_VQC252_TOTAL_ROWS, generator=generator)
    inputs = inputs.index_select(0, order)
    targets = targets.index_select(0, order)
    source_ids = source_ids.index_select(0, order)
    payload = torch.cat((inputs.reshape(-1), targets.reshape(-1), source_ids.to(dtype=torch.float32))).numpy().tobytes()
    return _TwoMoonsSplit(
        train_inputs=inputs[:TWOMOONS_VQC252_TRAIN_ROWS],
        train_targets=targets[:TWOMOONS_VQC252_TRAIN_ROWS],
        validation_inputs=inputs[TWOMOONS_VQC252_TRAIN_ROWS:],
        validation_targets=targets[TWOMOONS_VQC252_TRAIN_ROWS:],
        train_source_ids=tuple(int(value) for value in source_ids[:TWOMOONS_VQC252_TRAIN_ROWS].tolist()),
        validation_source_ids=tuple(int(value) for value in source_ids[TWOMOONS_VQC252_TRAIN_ROWS:].tolist()),
        data_sha256=hashlib.sha256(payload).hexdigest(),
    )


def _evaluate(
    model: VQC252Model,
    backend: VQC252StatevectorShotBackend,
    loader: _VQCFixedLoader,
    *,
    max_batches: int,
    completed_steps: int,
) -> Mapping[str, float]:
    """Implement the evaluate operation for the supplied inputs."""
    if max_batches < 0:
        raise CATConfigurationError("training.validation_max_batches must be non-negative.")
    if max_batches == 0:
        return {}
    was_training = model.training
    model.eval()
    probabilities: list[float] = []
    labels: list[float] = []
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            if max_batches > 0 and batch_index >= max_batches:
                break
            device_batch = VQC252Batch(
                inputs=batch.inputs.to(device="cuda", dtype=torch.float32, non_blocking=False),
                targets=batch.targets.to(device="cuda", dtype=torch.float32, non_blocking=False),
                example_draw_ids=batch.example_draw_ids,
            )
            for row, example_draw_id in enumerate(device_batch.example_draw_ids):
                probabilities.append(
                    backend.sampled_probability(
                        model,
                        device_batch.inputs[row],
                        global_step=completed_steps,
                        example_draw_id=example_draw_id,
                        purpose="validation",
                    )
                )
                labels.append(float(device_batch.targets[row].detach().cpu().item()))
    if was_training:
        model.train()
    if not probabilities:
        raise CATConfigurationError("VQC validation produced no sampled probabilities.")
    correct = sum((probability >= 0.5) == (label == 1.0) for probability, label in zip(probabilities, labels, strict=True))
    bce = sum(
        -(label * math.log(probability) + (1.0 - label) * math.log(1.0 - probability))
        for probability, label in zip(probabilities, labels, strict=True)
    ) / len(probabilities)
    return {
        "validation_accuracy": correct / len(probabilities),
        "validation_bce": bce,
    }


def _configured_selected_count(config: Any) -> int:
    """Implement the configured selected count operation for the supplied inputs."""
    if config.cat is None:
        return VQC252_PARAMETER_COUNT
    active_count = int(config.cat.active_count or 0)
    if active_count > 0:
        return min(active_count, VQC252_PARAMETER_COUNT)
    return min(
        max(1, math.ceil(float(config.cat.active_ratio) * VQC252_PARAMETER_COUNT)),
        VQC252_PARAMETER_COUNT,
    )


def _selection_for_quantum_helper(
    selection: Any,
    *,
    geometry: _Geometry,
    step: int,
) -> tuple[int, ...]:
    """Return selected quantum parameters from selector unit ID diagnostics."""

    if selection is None or not hasattr(selection, "active_indices"):
        raise CATConfigurationError(
            f"CAT-enabled VQC step {step} requires runtime-owned ActiveSelection."
        )
    diagnostics = getattr(selection, "diagnostics", None)
    if diagnostics is None:
        raise CATConfigurationError(
            f"CAT-enabled VQC step {step} requires selector diagnostics."
        )
    if bool(getattr(diagnostics, "is_full_active", False)) or (
        getattr(diagnostics, "selector_bypassed_reason", None) == "cat_warmup"
    ):
        return tuple(int(index) for index in geometry.trainable_indices)
    unit_ids = tuple(str(unit_id) for unit_id in getattr(diagnostics, "unit_ids", ()))
    selected_unit_ids = tuple(
        str(unit_id)
        for unit_id in getattr(diagnostics, "selected_unit_ids", ())
    )
    if not selected_unit_ids:
        raise CATConfigurationError(
            f"CAT-enabled VQC step {step} requires selected quantum unit ID diagnostics."
        )
    if len(unit_ids) != len(geometry.units):
        raise CATConfigurationError(
            f"CAT-enabled VQC step {step} has mismatched quantum unit diagnostics."
        )
    units_by_id = {str(unit.unit_id): unit for unit in geometry.units}
    selected: list[int] = []
    for unit_id in selected_unit_ids:
        unit = units_by_id.get(unit_id)
        if unit is None:
            raise CATConfigurationError(
                f"CAT-enabled VQC step {step} has unknown selected unit ID {unit_id!r}."
            )
        if not unit.flat_indices:
            raise CATConfigurationError(
                f"CAT-enabled VQC step {step} has empty selected unit ID {unit_id!r}."
            )
        for index in unit.flat_indices:
            parameter_index = int(index)
            if parameter_index in selected:
                raise CATConfigurationError(
                    f"CAT-enabled VQC step {step} has duplicate selected parameter {parameter_index}."
                )
            selected.append(parameter_index)
    return tuple(selected)


def _poison_dormant_quantum_source(
    values: torch.Tensor,
    selected_indices: Sequence[int],
) -> torch.Tensor:
    """Return a diagnostic copy with unselected VQC coordinates poisoned."""

    if values.ndim != 1 or values.dtype != torch.float32:
        raise CATConfigurationError("VQC exact source must be a one-dimensional FP32 tensor.")
    selected = torch.as_tensor(tuple(selected_indices), dtype=torch.int64, device=values.device)
    mask = torch.ones(values.numel(), dtype=torch.bool, device=values.device)
    mask.index_fill_(0, selected, False)
    result = values.clone()
    result.masked_fill_(mask, float("nan"))
    return result


def _device_scalar(value: Any) -> int | None:
    """Implement the device scalar operation for the supplied inputs."""
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return int(value.detach().cpu().item())
    return int(value)

def _require_vqc252_config(config: Any) -> None:
    """Implement the require vqc252 config operation for the supplied inputs."""
    protocol_id = config.use_case.protocol_id
    if protocol_id not in {"twomoons_vqc252", "quantum_vqc_vine_252"}:
        raise CATConfigurationError("TwoMoonsVQC252 requires a VQC252 protocol id.")
    expected_use_case = (
        "quantum_vqc" if protocol_id == "twomoons_vqc252" else "quantum_vqc_vine_252"
    )
    if config.use_case.name != expected_use_case:
        raise CATConfigurationError(
            f"TwoMoonsVQC252 requires use_case.name={expected_use_case!r}."
        )
    if config.quantum is None:
        raise CATConfigurationError("TwoMoonsVQC252 requires a validated [quantum] table.")
    if config.quantum.backend != "vqc252_statevector_shots":
        raise CATConfigurationError("TwoMoonsVQC252 requires backend='vqc252_statevector_shots'.")
    shots_per_expectation = config.quantum.shots_per_expectation
    if type(shots_per_expectation) is not int or shots_per_expectation != 1_000:
        raise CATConfigurationError("TwoMoonsVQC252 requires shots_per_expectation=1000.")
    if config.quantum.parameter_shift is not True:
        raise CATConfigurationError("TwoMoonsVQC252 requires parameter_shift=true.")
    if config.data.dataset != "TwoMoonsVQC252":
        raise CATConfigurationError("TwoMoonsVQC252 requires data.dataset='TwoMoonsVQC252'.")
    expected_model_card = {
        "name": "vqc_252",
        "hidden_dims": (),
        "activation": "quantum_circuit",
        "bias": False,
    }
    actual_model_card = {
        "name": config.model.name,
        "hidden_dims": config.model.hidden_dims,
        "activation": config.model.activation,
        "bias": config.model.bias,
    }
    if actual_model_card != expected_model_card:
        raise CATConfigurationError("TwoMoonsVQC252 requires the fixed model card.")
    expected_output_dim = 2 if protocol_id == "quantum_vqc_vine_252" else 1
    if int(config.model.input_dim) != 2 or int(config.model.output_dim) != expected_output_dim:
        raise CATConfigurationError(
            f"TwoMoonsVQC252 requires input_dim=2 and output_dim={expected_output_dim}."
        )
    if config.training.loss != "sampled_binary_cross_entropy":
        raise CATConfigurationError("TwoMoonsVQC252 requires loss='sampled_binary_cross_entropy'.")
    if config.training.update_rule != "sgd":
        raise CATConfigurationError("TwoMoonsVQC252 requires SGD.")
    if float(config.training.learning_rate) != 0.01:
        raise CATConfigurationError("TwoMoonsVQC252 requires learning_rate=0.01.")
    if float(config.training.weight_decay) != 0.0 or float(config.training.grad_clip_norm) != 0.0:
        raise CATConfigurationError("TwoMoonsVQC252 forbids decay and gradient clipping.")
    if config.training.precision.policy != "fp32" or bool(config.training.allow_tf32):
        raise CATConfigurationError("TwoMoonsVQC252 requires FP32 with TF32 disabled.")
    optimiser_metadata = {
        name: getattr(config.optimizer, name)
        for name in ("grad_clip_scope", "weight_decay_mode", "weight_decay_scope")
    }
    if optimiser_metadata != {
        "grad_clip_scope": "none",
        "weight_decay_mode": "none",
        "weight_decay_scope": "none",
    }:
        raise CATConfigurationError("TwoMoonsVQC252 requires zero-metadata SGD optimiser.")
    if config.cat is None:
        if config.control is None or config.control.kind != "full_exact":
            raise CATConfigurationError("TwoMoonsVQC252 CAT-disabled route requires control.kind='full_exact'.")
        return
    expected_unit = (
        "vqc_vine_window"
        if protocol_id == "quantum_vqc_vine_252"
        else "quantum_parameter"
    )
    if config.cat.selector["unit"] != expected_unit:
        raise CATConfigurationError(f"TwoMoonsVQC252 requires selector.unit={expected_unit!r}.")
    selected_count = _configured_selected_count(config)
    if selected_count <= 0:
        raise CATConfigurationError("TwoMoonsVQC252 requires sparse quantum parameters.")


__all__ = [
    'VQCModel',
    'VQC252Model',
    'VQC252StatevectorShotBackend',
    'build_twomoons_vqc252',
    'build_synthetic_binary_vqc120',
    'vqc252_sampled_bce_and_selected_parameter_shift',
    'build_quantum_workload',
    'selected_parameter_shift_gradient',
]



class VQCModel(nn.Module):
    """Three-parameter CPU analytic diagnostic fixture.

    This deliberately small model exists only for deterministic diagnostic and
    gradient tests.  It is not a statevector simulator, has no shot semantics,
    and cannot satisfy either paper VQC protocol card.
    """

    def __init__(
        self,
        *,
        root_seed: int = 0,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        """Initialise the VQCModel from the supplied arguments."""
        super().__init__()
        if dtype not in {torch.float32, torch.float64}:
            raise CATConfigurationError("analytic VQC dtype must be float32 or float64")
        generator = torch.Generator(device="cpu")
        generator.manual_seed(derive_seed(int(root_seed), "analytic_vqc_initialisation", 0))
        self.parameters_flat = nn.Parameter(
            torch.empty(3, device="cpu", dtype=dtype).uniform_(
                -math.pi,
                math.pi,
                generator=generator,
            )
        )
        self._backend = _AnalyticVQCCircuitBackend()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Evaluate the diagnostic circuit fixture."""

        return self._backend.probability(inputs, self.parameters_flat)

    def flat_parameters(self) -> torch.Tensor:
        """Return the exact three-value diagnostic parameter order."""

        return self.parameters_flat

class _AnalyticVQCCircuitBackend:
    """Analytic test backend that cannot satisfy a paper VQC TOML."""

    def probability(self, inputs: torch.Tensor, parameters: torch.Tensor) -> torch.Tensor:
        """Return ``sin²((theta0 + theta1*x0 + theta2*x1)/2)``.

        The operation is intentionally ordinary differentiable PyTorch algebra.
        It accepts one feature pair or a batch whose final dimension is two.
        """

        if not isinstance(inputs, torch.Tensor) or not isinstance(parameters, torch.Tensor):
            raise CATConfigurationError("analytic VQC inputs and parameters must be tensors")
        if inputs.device.type != "cpu" or parameters.device.type != "cpu":
            raise CATConfigurationError("analytic VQC is a CPU-only diagnostic fixture")
        if not inputs.dtype.is_floating_point or not parameters.dtype.is_floating_point:
            raise CATConfigurationError("analytic VQC inputs and parameters must be floating point")
        if inputs.ndim < 1 or inputs.shape[-1] != 2:
            raise CATConfigurationError("analytic VQC inputs must have final shape dimension 2")
        if tuple(parameters.shape) != (3,):
            raise CATConfigurationError("analytic VQC parameter vector must have shape (3,)")
        if inputs.dtype != parameters.dtype:
            raise CATConfigurationError("analytic VQC input and parameter dtypes must match")
        phase = parameters[0] + parameters[1] * inputs[..., 0] + parameters[2] * inputs[..., 1]
        return torch.sin(phase * 0.5).square()

class VQC252Model(nn.Module):
    """Six-qubit model with 12 encoding weights and 240 layer angles."""

    def __init__(self, *, root_seed: int, device: str | torch.device = "cuda") -> None:
        """Initialise the VQC252Model from the supplied arguments."""
        super().__init__()
        self.root_seed = int(root_seed)
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise CATConfigurationError("VQC252Model requires CUDA; CPU fallback is unsupported.")
        if not torch.cuda.is_available():
            raise CATConfigurationError("VQC252Model requires CUDA; CPU fallback is unsupported.")
        encoding_generator = torch.Generator(device=self.device)
        layer_generator = torch.Generator(device=self.device)
        encoding_generator.manual_seed(derive_seed(self.root_seed, "vqc_initialisation", 0))
        layer_generator.manual_seed(derive_seed(self.root_seed, "vqc_initialisation", 1))
        self.encoding_weight = nn.Parameter(
            torch.empty((VQC252_QUBITS, 2), device=self.device, dtype=torch.float32).uniform_(
                -math.pi,
                math.pi,
                generator=encoding_generator,
            )
        )
        self.layer_angle = nn.Parameter(
            torch.empty(
                (VQC252_LAYERS, VQC252_QUBITS, 2),
                device=self.device,
                dtype=torch.float32,
            ).uniform_(-math.pi, math.pi, generator=layer_generator)
        )

    def flat_parameters(self) -> torch.Tensor:
        """Return the canonical 252-value flat order."""

        return torch.cat(
            (
                self.encoding_weight.reshape(-1),
                self.layer_angle.reshape(-1),
            )
        )

    def forward(
        self,
        inputs: torch.Tensor,
        *,
        backend: "VQC252StatevectorShotBackend",
        global_step: int,
        example_draw_id: int,
        purpose: ShotPurpose = "base_loss",
    ) -> torch.Tensor:
        """Delegate sampled evaluation to the bound statevector backend."""

        return torch.tensor(
            backend.sampled_probability(
                self,
                inputs,
                global_step=global_step,
                example_draw_id=example_draw_id,
                purpose=purpose,
            ),
            device=self.device,
            dtype=torch.float32,
        )

class VQC252StatevectorShotBackend:
    """Genuine 64-amplitude CUDA statevector with explicit host binomial shots."""

    def __init__(
        self,
        *,
        root_seed: int,
        counter: QuantumShotCounter,
        shots: int = 1_000,
        device: str | torch.device = "cuda",
    ) -> None:
        """Initialise the VQC252StatevectorShotBackend from the supplied arguments."""
        if int(shots) <= 0:
            raise CATConfigurationError("VQC252 shots_per_expectation must be positive.")
        self.root_seed = int(root_seed)
        self.shots = int(shots)
        self.counter = counter
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise CATConfigurationError(
                "VQC252StatevectorShotBackend requires CUDA; CPU fallback is unsupported."
            )
        if not torch.cuda.is_available():
            raise CATConfigurationError(
                "VQC252StatevectorShotBackend requires CUDA; CPU fallback is unsupported."
            )
        self._basis_indices = torch.arange(VQC252_STATE_SIZE, device=self.device)
        self._readout_indices = torch.arange(1, VQC252_STATE_SIZE, 2, device=self.device)
        self._zero_indices = tuple(
            torch.tensor(_zero_bit_indices(qubit), device=self.device)
            for qubit in range(VQC252_QUBITS)
        )
        self._one_indices = tuple(
            indices | (1 << qubit) for qubit, indices in enumerate(self._zero_indices)
        )
        self._pair_indices = tuple(
            torch.cat((zero_indices, one_indices))
            for zero_indices, one_indices in zip(self._zero_indices, self._one_indices)
        )
        self._state = torch.zeros(VQC252_STATE_SIZE, dtype=torch.complex64, device=self.device)
        self._batch_state = torch.empty(
            (0, VQC252_STATE_SIZE),
            dtype=torch.complex64,
            device=self.device,
        )
        self._example_batch_state = torch.empty(
            (0, 0, VQC252_STATE_SIZE),
            dtype=torch.complex64,
            device=self.device,
        )
        self._cnot_permutations = {
            (control, target): self._build_cnot_permutation(control, target)
            for control in range(VQC252_QUBITS)
            for target in range(VQC252_QUBITS)
            if control != target
        }

    def _build_cnot_permutation(self, control: int, target: int) -> torch.Tensor:
        """Build the output-to-input basis permutation for one CNOT pair."""

        basis = torch.arange(VQC252_STATE_SIZE, device=self.device, dtype=torch.int64)
        control_set = ((basis >> control) & 1) == 1
        partner = basis ^ (1 << target)
        return torch.where(control_set, partner, basis)

    def sampled_probability(
        self,
        model: VQC252Model,
        inputs: torch.Tensor,
        *,
        global_step: int,
        example_draw_id: int,
        purpose: ShotPurpose,
        parameter_slot: int = 0,
        shift_code: int = 0,
    ) -> float:
        """Return one clipped sampled probability and account actual shots."""

        return self.sampled_shifted_probabilities(
            model,
            inputs,
            global_step=global_step,
            example_draw_id=example_draw_id,
            purpose=purpose,
            parameter_slots=(parameter_slot,),
            shift_codes=(shift_code,),
        )[0]

    def sampled_shifted_probabilities(
        self,
        model: VQC252Model,
        inputs: torch.Tensor,
        *,
        global_step: int,
        example_draw_id: int,
        purpose: ShotPurpose,
        parameter_slots: Sequence[int],
        shift_codes: Sequence[int],
    ) -> tuple[float, ...]:
        """Return sampled probabilities for one input and many shifted slots.

        Args:
            model: CUDA VQC252 model that owns the circuit parameters.
            inputs: One CUDA FP32 feature pair with shape ``(2,)``.
            global_step: Training step used by the shot seed ABI.
            example_draw_id: Immutable draw identity used by the shot seed ABI.
            purpose: Shot accounting purpose for every requested probability.
            parameter_slots: One-based shifted parameter slots, or zero unshifted.
            shift_codes: Shift code per slot, with 1 minus and 2 plus.

        Returns:
            Tuple of clipped sampled class-one probabilities.
        """

        if purpose not in _PURPOSE_CODE:
            raise CATConfigurationError(f"unknown VQC shot purpose: {purpose!r}")
        slots = tuple(int(value) for value in parameter_slots)
        codes = tuple(int(value) for value in shift_codes)
        if len(slots) != len(codes):
            raise CATConfigurationError("VQC252 slots and shift_codes must have the same length.")
        if not slots:
            return ()
        for parameter_slot, shift_code in zip(slots, codes):
            if parameter_slot < 0 or parameter_slot > VQC252_PARAMETER_COUNT:
                raise CATConfigurationError("VQC252 parameter_slot is outside [0, 252].")
            if shift_code not in (0, 1, 2):
                raise CATConfigurationError("VQC252 shift_code must be 0, 1, or 2.")
            if parameter_slot == 0 and shift_code != 0:
                raise CATConfigurationError("unshifted VQC evaluations require shift_code=0.")
            if parameter_slot > 0 and shift_code == 0:
                raise CATConfigurationError("shifted VQC evaluations require non-zero shift_code.")

        with torch.no_grad():
            raw_tensor = self._shifted_probabilities(
                model,
                inputs,
                parameter_slots=slots,
                shift_codes=codes,
            )
        torch.cuda.current_stream(device=raw_tensor.device).synchronize()
        raw_values = raw_tensor.detach().to(dtype=torch.float64).cpu().tolist()
        self.counter.record_host_probability_transfer(
            scalar_count=len(raw_values),
            byte_count=8 * len(raw_values),
        )

        sampled_values: list[float] = []
        clamp_count = 0
        for p1_raw, parameter_slot, shift_code in zip(raw_values, slots, codes):
            p1_value = float(p1_raw)
            if not math.isfinite(p1_value):
                raise CATConfigurationError("VQC statevector probability was non-finite.")
            p1_host = min(1.0, max(0.0, p1_value))
            if p1_host != p1_value:
                clamp_count += 1
            shot_seed = derive_seed(
                self.root_seed,
                "vqc_shots",
                int(global_step),
                int(example_draw_id),
                _PURPOSE_CODE[purpose],
                int(parameter_slot),
                int(shift_code),
            )
            rng = np.random.Generator(np.random.PCG64(shot_seed))
            sampled = int(rng.binomial(n=self.shots, p=p1_host))
            sampled_probability = sampled / self.shots
            sampled_values.append(min(1.0 - 1.0e-6, max(1.0e-6, sampled_probability)))
        if clamp_count:
            self.counter.record_probability_clamp(count=clamp_count)
        self.counter.record(purpose=purpose, example_count=len(sampled_values))
        return tuple(sampled_values)

    def sampled_shifted_probabilities_batch(
        self,
        model: VQC252Model,
        inputs: torch.Tensor,
        *,
        global_step: int,
        example_draw_ids: Sequence[int],
        purpose: ShotPurpose,
        parameter_slots: Sequence[int],
        shift_codes: Sequence[int],
    ) -> tuple[tuple[float, ...], ...]:
        """Return sampled shifted probabilities for several examples in one CUDA launch."""

        if inputs.device.type != "cuda" or inputs.dtype != torch.float32:
            raise CATConfigurationError("VQC252 batch inputs must be CUDA FP32 tensors.")
        if inputs.ndim != 2 or inputs.shape[1] != 2:
            raise CATConfigurationError("VQC252 batch inputs must have shape (batch, 2).")
        draw_ids = tuple(int(value) for value in example_draw_ids)
        if len(draw_ids) != int(inputs.shape[0]):
            raise CATConfigurationError("VQC252 batch draw IDs must match the input batch.")
        slots = tuple(int(value) for value in parameter_slots)
        codes = tuple(int(value) for value in shift_codes)
        if len(slots) != len(codes):
            raise CATConfigurationError("VQC252 slots and shift_codes must have the same length.")
        if purpose not in _PURPOSE_CODE:
            raise CATConfigurationError(f"unknown VQC shot purpose: {purpose!r}")
        for parameter_slot, shift_code in zip(slots, codes):
            if parameter_slot < 0 or parameter_slot > VQC252_PARAMETER_COUNT:
                raise CATConfigurationError("VQC252 parameter_slot is outside [0, 252].")
            if shift_code not in (0, 1, 2):
                raise CATConfigurationError("VQC252 shift_code must be 0, 1, or 2.")
            if parameter_slot == 0 and shift_code != 0:
                raise CATConfigurationError("unshifted VQC evaluations require shift_code=0.")
            if parameter_slot > 0 and shift_code == 0:
                raise CATConfigurationError("shifted VQC evaluations require non-zero shift_code.")
        if not slots:
            return tuple(() for _ in draw_ids)

        with torch.no_grad():
            raw_tensor = self._shifted_probabilities_batch(
                model,
                inputs,
                parameter_slots=slots,
                shift_codes=codes,
            )
        torch.cuda.current_stream(device=raw_tensor.device).synchronize()
        raw_values = raw_tensor.detach().to(dtype=torch.float64).cpu().tolist()
        scalar_count = len(draw_ids) * len(slots)
        self.counter.record_host_probability_transfer(
            scalar_count=scalar_count,
            byte_count=8 * scalar_count,
        )

        sampled_rows: list[tuple[float, ...]] = []
        clamp_count = 0
        for draw_id, row in zip(draw_ids, raw_values):
            sampled_row: list[float] = []
            for p1_raw, parameter_slot, shift_code in zip(row, slots, codes):
                p1_value = float(p1_raw)
                if not math.isfinite(p1_value):
                    raise CATConfigurationError("VQC statevector probability was non-finite.")
                p1_host = min(1.0, max(0.0, p1_value))
                if p1_host != p1_value:
                    clamp_count += 1
                shot_seed = derive_seed(
                    self.root_seed,
                    "vqc_shots",
                    int(global_step),
                    int(draw_id),
                    _PURPOSE_CODE[purpose],
                    int(parameter_slot),
                    int(shift_code),
                )
                rng = np.random.Generator(np.random.PCG64(shot_seed))
                sampled = int(rng.binomial(n=self.shots, p=p1_host))
                sampled_probability = sampled / self.shots
                sampled_row.append(min(1.0 - 1.0e-6, max(1.0e-6, sampled_probability)))
            sampled_rows.append(tuple(sampled_row))
        if clamp_count:
            self.counter.record_probability_clamp(count=clamp_count)
        self.counter.record(purpose=purpose, example_count=scalar_count)
        return tuple(sampled_rows)

    def probability(
        self,
        model: VQC252Model,
        inputs: torch.Tensor,
        *,
        shifted_parameter: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        """Return exact CUDA statevector class-one probability for qubit 0."""

        if not isinstance(model, VQC252Model):
            raise CATConfigurationError("VQC252 backend requires VQC252Model.")
        if inputs.device.type != "cuda":
            raise CATConfigurationError("VQC252 inputs must be CUDA tensors.")
        if inputs.dtype != torch.float32 or tuple(inputs.shape) != (2,):
            raise CATConfigurationError("VQC252 inputs must be one FP32 feature pair.")
        self._state.zero_()
        self._state[0] = 1.0 + 0.0j
        shifted_index, sign = shifted_parameter if shifted_parameter is not None else (-1, 0)

        for qubit in range(VQC252_QUBITS):
            for feature in range(2):
                flat = qubit * 2 + feature
                angle = model.encoding_weight[qubit, feature] * inputs[feature]
                if flat == shifted_index:
                    angle = angle + sign * (math.pi / 2.0)
                self._apply_ry(qubit, angle)

        for layer in range(VQC252_LAYERS):
            for qubit in range(VQC252_QUBITS):
                ry_flat = VQC252_ENCODING_PARAMETERS + layer * VQC252_QUBITS * 2 + qubit * 2
                rz_flat = ry_flat + 1
                ry_angle = model.layer_angle[layer, qubit, 0]
                rz_angle = model.layer_angle[layer, qubit, 1]
                if ry_flat == shifted_index:
                    ry_angle = ry_angle + sign * (math.pi / 2.0)
                if rz_flat == shifted_index:
                    rz_angle = rz_angle + sign * (math.pi / 2.0)
                self._apply_ry(qubit, ry_angle)
                self._apply_rz(qubit, rz_angle)
            if layer % 2 == 0:
                for control in range(VQC252_QUBITS - 1):
                    self._apply_cnot(control, control + 1)
            else:
                for control in range(VQC252_QUBITS - 1, 0, -1):
                    self._apply_cnot(control, control - 1)

        probabilities = self._state.abs().square()
        return probabilities.index_select(0, self._readout_indices).sum()

    def _shifted_probabilities(
        self,
        model: VQC252Model,
        inputs: torch.Tensor,
        *,
        parameter_slots: Sequence[int],
        shift_codes: Sequence[int],
    ) -> torch.Tensor:
        """Return exact probabilities for one input over shifted requests.

        Args:
            model: CUDA VQC252 model.
            inputs: One CUDA FP32 feature pair with shape ``(2,)``.
            parameter_slots: One-based shifted parameter slots, or zero unshifted.
            shift_codes: Shift code per slot.

        Returns:
            CUDA FP32 probability tensor with shape ``(request_count,)``.
        """

        if not isinstance(model, VQC252Model):
            raise CATConfigurationError("VQC252 backend requires VQC252Model.")
        if inputs.device.type != "cuda":
            raise CATConfigurationError("VQC252 inputs must be CUDA tensors.")
        if inputs.dtype != torch.float32 or tuple(inputs.shape) != (2,):
            raise CATConfigurationError("VQC252 inputs must be one FP32 feature pair.")
        request_count = len(parameter_slots)
        if request_count <= 0:
            raise CATConfigurationError("VQC252 shifted probability batch must be non-empty.")
        state = self._batch_state
        if state.shape[0] < request_count:
            self._batch_state = torch.empty(
                (request_count, VQC252_STATE_SIZE),
                dtype=torch.complex64,
                device=self.device,
            )
            state = self._batch_state
        state = state[:request_count]
        state.zero_()
        state[:, 0] = 1.0 + 0.0j
        slots = torch.tensor(parameter_slots, dtype=torch.int64, device=self.device) - 1
        signs = torch.tensor(
            [0 if code == 0 else -1 if code == 1 else 1 for code in shift_codes],
            dtype=torch.float32,
            device=self.device,
        )

        for qubit in range(VQC252_QUBITS):
            for feature in range(2):
                flat = qubit * 2 + feature
                angle = (model.encoding_weight[qubit, feature] * inputs[feature]).expand(
                    request_count
                )
                angle = angle + (slots == flat).to(torch.float32) * signs * (math.pi / 2.0)
                self._apply_ry_batch(state, qubit, angle)

        for layer in range(VQC252_LAYERS):
            for qubit in range(VQC252_QUBITS):
                ry_flat = VQC252_ENCODING_PARAMETERS + layer * VQC252_QUBITS * 2 + qubit * 2
                rz_flat = ry_flat + 1
                ry_angle = model.layer_angle[layer, qubit, 0].expand(request_count)
                rz_angle = model.layer_angle[layer, qubit, 1].expand(request_count)
                ry_angle = ry_angle + (slots == ry_flat).to(torch.float32) * signs * (
                    math.pi / 2.0
                )
                rz_angle = rz_angle + (slots == rz_flat).to(torch.float32) * signs * (
                    math.pi / 2.0
                )
                self._apply_ry_batch(state, qubit, ry_angle)
                self._apply_rz_batch(state, qubit, rz_angle)
            if layer % 2 == 0:
                for control in range(VQC252_QUBITS - 1):
                    self._apply_cnot_batch(state, control, control + 1)
            else:
                for control in range(VQC252_QUBITS - 1, 0, -1):
                    self._apply_cnot_batch(state, control, control - 1)

        probabilities = state.abs().square()
        return probabilities.index_select(1, self._readout_indices).sum(dim=1)

    def _shifted_probabilities_batch(
        self,
        model: VQC252Model,
        inputs: torch.Tensor,
        *,
        parameter_slots: Sequence[int],
        shift_codes: Sequence[int],
    ) -> torch.Tensor:
        """Return exact probabilities for many inputs and shifted requests."""

        if not isinstance(model, VQC252Model):
            raise CATConfigurationError("VQC252 backend requires VQC252Model.")
        if inputs.device.type != "cuda":
            raise CATConfigurationError("VQC252 inputs must be CUDA tensors.")
        if inputs.dtype != torch.float32 or inputs.ndim != 2 or inputs.shape[1] != 2:
            raise CATConfigurationError("VQC252 inputs must be a CUDA FP32 matrix with two features.")
        row_count = int(inputs.shape[0])
        request_count = len(parameter_slots)
        if row_count <= 0 or request_count <= 0:
            raise CATConfigurationError("VQC252 shifted probability batch must be non-empty.")
        state = self._example_batch_state
        if state.shape[0] < row_count or state.shape[1] < request_count:
            self._example_batch_state = torch.empty(
                (row_count, request_count, VQC252_STATE_SIZE),
                dtype=torch.complex64,
                device=self.device,
            )
            state = self._example_batch_state
        state = state[:row_count, :request_count]
        state.zero_()
        state[:, :, 0] = 1.0 + 0.0j
        slots = torch.tensor(parameter_slots, dtype=torch.int64, device=self.device) - 1
        signs = torch.tensor(
            [0 if code == 0 else -1 if code == 1 else 1 for code in shift_codes],
            dtype=torch.float32,
            device=self.device,
        )
        for qubit in range(VQC252_QUBITS):
            for feature in range(2):
                flat = qubit * 2 + feature
                angle = (model.encoding_weight[qubit, feature] * inputs[:, feature]).unsqueeze(1)
                angle = angle.expand(row_count, request_count)
                angle = angle + (slots == flat).to(torch.float32).unsqueeze(0) * signs * (
                    math.pi / 2.0
                )
                self._apply_ry_batch(state, qubit, angle)

        for layer in range(VQC252_LAYERS):
            for qubit in range(VQC252_QUBITS):
                ry_flat = VQC252_ENCODING_PARAMETERS + layer * VQC252_QUBITS * 2 + qubit * 2
                rz_flat = ry_flat + 1
                ry_angle = model.layer_angle[layer, qubit, 0].expand(row_count, request_count)
                rz_angle = model.layer_angle[layer, qubit, 1].expand(row_count, request_count)
                ry_angle = ry_angle + (slots == ry_flat).to(torch.float32).unsqueeze(0) * signs * (
                    math.pi / 2.0
                )
                rz_angle = rz_angle + (slots == rz_flat).to(torch.float32).unsqueeze(0) * signs * (
                    math.pi / 2.0
                )
                self._apply_ry_batch(state, qubit, ry_angle)
                self._apply_rz_batch(state, qubit, rz_angle)
            if layer % 2 == 0:
                for control in range(VQC252_QUBITS - 1):
                    self._apply_cnot_batch(state, control, control + 1)
            else:
                for control in range(VQC252_QUBITS - 1, 0, -1):
                    self._apply_cnot_batch(state, control, control - 1)

        probabilities = state.abs().square()
        return probabilities.index_select(2, self._readout_indices).sum(dim=2)

    def _apply_ry(self, qubit: int, angle: torch.Tensor) -> None:
        """Apply ry to the supplied state."""
        c = torch.cos(angle * 0.5).to(dtype=torch.complex64)
        s = torch.sin(angle * 0.5).to(dtype=torch.complex64)
        for zero_index in _zero_bit_indices(qubit):
            one_index = zero_index | (1 << qubit)
            a0 = self._state[zero_index].clone()
            a1 = self._state[one_index].clone()
            self._state[zero_index] = c * a0 - s * a1
            self._state[one_index] = s * a0 + c * a1

    def _apply_rz(self, qubit: int, angle: torch.Tensor) -> None:
        """Apply rz to the supplied state."""
        phase0 = torch.exp((-0.5j * angle).to(dtype=torch.complex64))
        phase1 = torch.exp((0.5j * angle).to(dtype=torch.complex64))
        zero_indices = self._zero_indices[qubit]
        one_indices = self._one_indices[qubit]
        self._state.index_copy_(0, zero_indices, self._state.index_select(0, zero_indices) * phase0)
        self._state.index_copy_(0, one_indices, self._state.index_select(0, one_indices) * phase1)

    def _apply_cnot(self, control: int, target: int) -> None:
        """Apply cnot to the supplied state."""
        permutation = self._cnot_permutations[(control, target)]
        self._state.copy_(self._state.index_select(0, permutation))

    def _apply_ry_batch(self, state: torch.Tensor, qubit: int, angle: torch.Tensor) -> None:
        """Apply one RY gate to every row of a batched statevector.

        Args:
            state: Complex CUDA state tensor with shape ``(batch, 64)`` or
                ``(examples, requests, 64)``.
            qubit: Target qubit in least-significant-bit order.
            angle: FP32 CUDA angles with the matching leading dimensions.

        Returns:
            None. The state tensor is updated in-place.
        """

        c = torch.cos(angle * 0.5).to(dtype=torch.complex64).unsqueeze(-1)
        s = torch.sin(angle * 0.5).to(dtype=torch.complex64).unsqueeze(-1)
        pair_indices = self._pair_indices[qubit]
        pairs = state.index_select(-1, pair_indices).reshape(*state.shape[:-1], -1, 2)
        a0 = pairs[..., 0]
        a1 = pairs[..., 1]
        updated = torch.stack((c * a0 - s * a1, s * a0 + c * a1), dim=-1)
        state.index_copy_(-1, pair_indices, updated.reshape(*state.shape[:-1], -1))

    def _apply_rz_batch(self, state: torch.Tensor, qubit: int, angle: torch.Tensor) -> None:
        """Apply one RZ gate to every row of a batched statevector.

        Args:
            state: Complex CUDA state tensor with shape ``(batch, 64)`` or
                ``(examples, requests, 64)``.
            qubit: Target qubit in least-significant-bit order.
            angle: FP32 CUDA angles with the matching leading dimensions.

        Returns:
            None. The state tensor is updated in-place.
        """

        phase0 = torch.exp((-0.5j * angle).to(dtype=torch.complex64)).unsqueeze(-1)
        phase1 = torch.exp((0.5j * angle).to(dtype=torch.complex64)).unsqueeze(-1)
        pair_indices = self._pair_indices[qubit]
        pairs = state.index_select(-1, pair_indices).reshape(*state.shape[:-1], -1, 2)
        phases = torch.stack((phase0, phase1), dim=-1)
        state.index_copy_(-1, pair_indices, (pairs * phases).reshape(*state.shape[:-1], -1))

    def _apply_cnot_batch(self, state: torch.Tensor, control: int, target: int) -> None:
        """Apply one CNOT gate to every row of a batched statevector.

        Args:
            state: Complex CUDA state tensor with shape ``(batch, 64)`` or
                ``(examples, requests, 64)``.
            control: Control qubit in least-significant-bit order.
            target: Target qubit in least-significant-bit order.

        Returns:
            None. The state tensor is updated in-place.
        """

        permutation = self._cnot_permutations[(control, target)]
        state.copy_(state.index_select(-1, permutation))

@dataclass(frozen=True)
class VQC252Batch:
    """One VQC batch with immutable training/validation draw identities."""

    inputs: torch.Tensor
    targets: torch.Tensor
    example_draw_ids: tuple[int, ...]


def _sample_unshifted_batch(
    model: VQC252Model,
    backend: VQC252StatevectorShotBackend,
    batch: VQC252Batch,
    *,
    global_step: int,
    purpose: ShotPurpose,
) -> torch.Tensor:
    """Acquire one sampled base probability for each example in a batch."""

    rows = backend.sampled_shifted_probabilities_batch(
        model,
        batch.inputs.to(device=model.device, dtype=torch.float32, non_blocking=False),
        global_step=global_step,
        example_draw_ids=batch.example_draw_ids,
        purpose=purpose,
        parameter_slots=(0,),
        shift_codes=(0,),
    )
    return torch.tensor(
        [row[0] for row in rows],
        dtype=torch.float32,
        device=model.device,
    )


def _sampled_bce(probabilities: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Return sampled binary cross-entropy on the probability tensor device."""

    if probabilities.ndim != 1 or targets.numel() != probabilities.numel():
        raise CATConfigurationError("sampled BCE requires one target per probability")
    values = probabilities.clamp(min=1.0e-6, max=1.0 - 1.0e-6)
    labels = targets.to(device=values.device, dtype=torch.float32).reshape(-1)
    return -(labels * values.log() + (1.0 - labels) * (1.0 - values).log()).mean()

def vqc252_sampled_bce_and_selected_parameter_shift(
    model: VQC252Model,
    backend: VQC252StatevectorShotBackend,
    batch: VQC252Batch,
    selected_indices: Any,
    *,
    global_step: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return sampled BCE and exact selected parameter-shift values."""

    indices = _selected_index_tuple(selected_indices)
    probabilities = _sample_unshifted_batch(
        model,
        backend,
        batch,
        global_step=global_step,
        purpose="base_loss",
    )
    loss = _sampled_bce(probabilities, batch.targets)
    gradient = selected_parameter_shift_gradient(
        model,
        backend,
        batch,
        probabilities,
        indices,
        global_step=global_step,
    )
    return loss, gradient

def selected_parameter_shift_gradient(
    model: VQC252Model,
    backend: VQC252StatevectorShotBackend,
    batch: VQC252Batch,
    base_probabilities: torch.Tensor,
    selected_indices: Sequence[int] | Any,
    *,
    global_step: int,
    exact_out: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Acquire selected sampled parameter-shift gradient values on CUDA."""

    if base_probabilities.device.type != "cuda":
        raise CATConfigurationError("VQC252 base probabilities must be CUDA tensors.")
    selected = _selected_index_tuple(selected_indices)
    gradient = (
        exact_out
        if exact_out is not None
        else torch.zeros(VQC252_PARAMETER_COUNT, dtype=torch.float32, device=model.device)
    )
    if not selected:
        return None if exact_out is not None else gradient
    labels = batch.targets.to(device=model.device, dtype=torch.float32)
    coefficients = (base_probabilities - labels) / (
        base_probabilities * (1.0 - base_probabilities)
    )
    for parameter_index in selected:
        if parameter_index < 0 or parameter_index >= VQC252_PARAMETER_COUNT:
            raise CATConfigurationError("selected VQC parameter index is outside [0, 252).")
    parameter_slots = tuple(
        parameter_index + 1
        for parameter_index in selected
        for _ in range(2)
    )
    shift_codes = tuple(
        shift_code
        for _ in selected
        for shift_code in (1, 2)
    )
    selected_features = tuple(parameter_index % 2 for parameter_index in selected)
    selected_is_encoding = tuple(
        parameter_index < VQC252_ENCODING_PARAMETERS for parameter_index in selected
    )
    totals = torch.zeros(len(selected), dtype=torch.float32, device=model.device)
    shifted_rows = backend.sampled_shifted_probabilities_batch(
        model,
        batch.inputs.to(device=model.device, dtype=torch.float32, non_blocking=False),
        global_step=global_step,
        example_draw_ids=batch.example_draw_ids,
        purpose="gradient_acquisition",
        parameter_slots=parameter_slots,
        shift_codes=shift_codes,
    )
    for row, shifted in enumerate(shifted_rows):
        inputs = batch.inputs[row].to(device=model.device, dtype=torch.float32, non_blocking=False)
        derivatives = torch.tensor(
            [
                0.5 * (shifted[offset + 1] - shifted[offset])
                for offset in range(0, len(shifted), 2)
            ],
            dtype=torch.float32,
            device=model.device,
        )
        if any(selected_is_encoding):
            chain = torch.ones(len(selected), dtype=torch.float32, device=model.device)
            encoding_offsets = [
                offset for offset, is_encoding in enumerate(selected_is_encoding) if is_encoding
            ]
            encoding_features = torch.tensor(
                [selected_features[offset] for offset in encoding_offsets],
                dtype=torch.int64,
                device=model.device,
            )
            chain[encoding_offsets] = inputs.index_select(0, encoding_features)
            derivatives = derivatives * chain
        totals = totals + coefficients[row] * derivatives
    for offset, parameter_index in enumerate(selected):
        gradient[offset if exact_out is not None else parameter_index] = totals[offset] / len(batch.example_draw_ids)
    backend.counter.record_workbook_gradient(
        selected_count=len(selected),
        steps=1,
    )
    return None if exact_out is not None else gradient
