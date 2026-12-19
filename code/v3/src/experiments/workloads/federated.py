"""Deterministic single-process federated CIFAR-10 payload trajectory.

The public workload still uses the sole :mod:`experiments.training` step
transaction.  A training step is one successful client-local minibatch.  The
workload switches one CAT runtime between immutable pre-round client copies,
replays every retained update stream from the live transaction output, and
maintains server estimator state in lexicographic
``(client_id, local_successful_step)`` order.  No client parameter vector is
uploaded or counted.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import struct
from time import perf_counter

import numpy as np
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

from cat.common import CATConfigurationError, derive_seed
from cat import build_estimator
from cat.kernels.build import ensure_lowrank_extension_loaded
from cat.state import (
    copy_estimator_state,
    replay_exact_updates,
)
from experiments.protocols import validate_protocol_table
from experiments.metrics.federated_bytes import FederatedByteCounter
from experiments.outputs import read_snapshot_index

from . import (
    _completed_update_result,
    _empty_update_result,
    _StepResult,
    Workload,
    checkpoint_metric_rows_from_snapshot_evidence,
    lowrank_memory_metadata_record,
    nn,
    scientific_snapshot_writer,
    torch,
)
from ._reference import (
    _Geometry,
    ReferenceOptimiser,
    _model_applier_provenance,
    _model_reference_provenance,
    _baseline_geometry,
    build_public_cat_step,
    _runtime_segment_descriptor,
    estimator_options,
    public_cat_options,
    dense_exact_gradients,
    planned_steps,
    require_cuda_config,
    resolve_ordinary_event_capacity,
)
from ._subset import subset_indices
from .cifar10 import (
    CIFAR10_MEAN,
    CIFAR10_STD,
    CIFAR10_RESNET18_PARAMETER_COUNT,
    CIFAR10ResNet18,
    _SeededCIFAR10TrainTransform,
    _cifar_data_path,
    _verify_cifar_raw_data,
    _require_cifar_split_size,
    _allocate_cifar10_cudnn_workspace,
    _acquire_cifar10_native_exact,
    _forward_resnet18_with_exact_sources,
    _build_cifar_geometry,
)


def lowrank_memory_metadata(config: Any) -> Any:
    """Return the lowrank memory metadata result for the supplied inputs."""
    if config.use_case.protocol_id != "federated_cifar10_resnet18":
        raise CATConfigurationError("LowRank memory preflight requires workload memory metadata")
    return lowrank_memory_metadata_record(
        config,
        parameter_count=CIFAR10_RESNET18_PARAMETER_COUNT,
        metadata_source="experiments.workloads.federated.lowrank_memory_metadata",
    )

FEDERATED_CLIENT_COUNT = 4
FEDERATED_TRAIN_ROWS = 50_000
FEDERATED_EXAMPLES_PER_CLIENT = 12_500
FEDERATED_LOCAL_BATCH_SIZE = 128
FEDERATED_LOCAL_STEPS_PER_EPOCH = 98
FEDERATED_BARRIER_STEPS = (32, 64, 96, 98)
FEDERATED_MESSAGE_HEADER_BYTES = 32
FEDERATED_MAGIC = b"CATF"
FEDERATED_VERSION = 1
FEDERATED_PAYLOAD_DENSE = 0
FEDERATED_PAYLOAD_CAT = 1
FEDERATED_PAYLOAD_BN = 2
FEDERATED_DTYPE_FP32 = 1
FEDERATED_DTYPE_UINT32 = 1
FEDERATED_STATE_MODEL = 1
FEDERATED_STATE_BN_STATS = 2
FEDERATED_STATE_BN_COUNTERS = 3
FEDERATED_STATE_MU = 2
FEDERATED_STATE_DIAGONAL = 3
FEDERATED_STATE_FACTOR = 4
FEDERATED_STATE_OBSERVATION_COUNT = 5
FEDERATED_STATE_DTYPE_FP32 = 1
FEDERATED_STATE_DTYPE_UINT64 = 2


def _tensor_sha256(tensor: torch.Tensor) -> str:
    """Return the digest of a tensor's exact stored values and dtype."""

    contiguous = tensor.detach().to(device="cpu").contiguous()
    digest = hashlib.sha256()
    digest.update(str(contiguous.dtype).encode("ascii"))
    digest.update(str(tuple(contiguous.shape)).encode("ascii"))
    digest.update(contiguous.numpy().tobytes(order="C"))
    return digest.hexdigest()


@dataclass(frozen=True)
class FederatedClientPartition:
    """One deterministic client shard and its stable example identities."""

    client_id: int
    example_ids: tuple[int, ...]


@dataclass(frozen=True)
class FederatedBarrier:
    """A mandatory model/update/estimator payload exchange point."""

    name: str
    round_index: int
    epoch_end: bool


@dataclass(frozen=True)
class FederatedUpdatePayload:
    """One byte-exact client update message before component accounting."""

    client_id: int
    round_id: int
    local_successful_step: int
    values: Any
    indices: Any | None
    dense: bool = False
    count: Any | None = None
    capture: Any | None = None


@dataclass(frozen=True)
class FederatedStateTensor:
    """One downlink tensor/scalar with the fixed 16-byte state header."""

    state_kind: int
    values: Any
    dtype: Literal["float32", "uint64"]
    aux: int = 0


@dataclass(frozen=True)
class FederatedReplayMessage:
    """One reconstructed client update stream used by the pure FedAvg helper."""

    active_indices: Any
    active_values: Any
    dormant_indices: Any | None = None
    dormant_values: Any | None = None


@dataclass(frozen=True)
class FederatedBatch:
    """One client-local minibatch and its barrier/selector identities."""

    inputs: torch.Tensor
    targets: torch.Tensor
    example_ids: tuple[int, ...]
    client_id: int
    round_id: int
    local_successful_step: int
    epoch: int
    client_start: bool
    client_end: bool
    barrier_after: bool
    epoch_end_barrier: bool


class _FederatedRecorderBinding:
    """Route one client's local transaction to the shared physical recorder."""

    def __init__(self, recorder: Any, *, client_id: int) -> None:
        """Initialise the _FederatedRecorderBinding from the supplied arguments."""
        if type(client_id) is not int or not 0 <= client_id < FEDERATED_CLIENT_COUNT:
            raise ValueError("federated recorder client is invalid")
        self.recorder = recorder
        self.client_id = client_id
        self._prepared: tuple[int, int] | None = None
        self._open = False

    @property
    def exact_capture_available(self) -> bool:
        """Return the exact capture available result for the supplied inputs."""
        return self.recorder.exact_capture_available

    def prepare(self, *, physical_step: int, client_id: int, local_step: int) -> None:
        """Return the prepare result for the supplied inputs."""
        if type(client_id) is not int or client_id != self.client_id:
            raise ValueError("federated recorder client mismatch")
        if self._prepared is not None or self._open:
            raise RuntimeError("federated recorder already has a scheduled step")
        if any(type(value) is not int or value < 0 for value in (physical_step, local_step)):
            raise ValueError("federated recorder step must be a non-negative integer")
        self._prepared = (physical_step, local_step)

    def _physical(self, local_step: int) -> int:
        """Implement the physical operation for the supplied inputs."""
        if type(local_step) is not int or self._prepared is None or local_step != self._prepared[1]:
            raise ValueError("federated recorder local step mismatch")
        return self._prepared[0]

    def begin_step(self, step: int) -> int:
        """Return the begin step result for the supplied inputs."""
        physical = self._physical(step)
        if self._open:
            raise RuntimeError("federated recorder step is already open")
        slot = self.recorder.begin_step(physical)
        self._open = True
        return slot

    def begin_section(self, section: str, step: int) -> None:
        """Return the begin section result for the supplied inputs."""
        self.recorder.begin_section(section, self._physical(step))

    def end_section(self, section: str, step: int, *, outcome: str) -> None:
        """Return the end section result for the supplied inputs."""
        self.recorder.end_section(section, self._physical(step), outcome=outcome)

    def end_step(self, step: int, *, outcome: str) -> None:
        """Return the end step result for the supplied inputs."""
        physical = self._physical(step)
        if not self._open:
            raise RuntimeError("federated recorder step is not open")
        self.recorder.end_step(physical, outcome=outcome)
        self._open = False
        self._prepared = None

    def write_value(self, field: str, value: Any) -> None:
        """Write value to the configured output."""
        if not self._open:
            raise RuntimeError("federated recorder step is not open")
        self.recorder.write_value(field, value)

    def capture_exact(self, indices: torch.Tensor, count: torch.Tensor,
                      values: torch.Tensor, local_step: int) -> None:
        """Return the capture exact result for the supplied inputs."""
        self._physical(local_step)
        if not self._open:
            raise RuntimeError("federated recorder step is not open")
        self.recorder.capture_exact(indices, count, values, local_step)

    def record_estimate_operation_succeeded(self, step: int) -> None:
        """Return the record estimate operation succeeded result for the supplied inputs."""
        self.recorder.record_estimate_operation_succeeded(self._physical(step))

    def record_observe_operation_succeeded(self, step: int) -> None:
        """Return the record observe operation succeeded result for the supplied inputs."""
        self.recorder.record_observe_operation_succeeded(self._physical(step))

    def capture_cat_step(
        self,
        *,
        step: int,
        runtime: Any,
        selection: Any,
        estimate: Any | None = None,
        flop_facts: Any | None = None,
    ) -> None:
        """Return the capture cat step result for the supplied inputs."""
        self.recorder.capture_cat_step(
            step=self._physical(step),
            runtime=runtime,
            selection=selection,
            estimate=estimate,
            flop_facts=flop_facts,
        )


@dataclass(frozen=True)
class _EstimatorSnapshot:
    """Represent EstimatorSnapshot state and behaviour."""
    tensors: Mapping[str, torch.Tensor]
    observation_count: int


class _FederatedEpochLoader:
    """Yield one deterministic federated epoch per iterator invocation."""

    def __init__(
        self,
        *,
        dataset: Any,
        transform: _SeededCIFAR10TrainTransform,
        example_ids: Sequence[int],
        batch_size: int,
        root_seed: int,
        epochs: int,
    ) -> None:
        """Initialise the _FederatedEpochLoader from the supplied arguments."""
        if not example_ids or len(example_ids) > len(dataset):
            raise CATConfigurationError("federated example_count is outside the prepared dataset")
        if any(type(value) is not int or value < 0 or value >= len(dataset) for value in example_ids):
            raise CATConfigurationError("federated example IDs must be integers in the dataset range")
        if len(set(example_ids)) != len(example_ids):
            raise CATConfigurationError("federated example IDs must be unique")
        if batch_size != FEDERATED_LOCAL_BATCH_SIZE:
            raise CATConfigurationError("federated client batch size must be 128")
        self.dataset = dataset
        self.transform = transform
        self.example_ids = tuple(int(example_id) for example_id in example_ids)
        self.example_count = len(self.example_ids)
        self.batch_size = int(batch_size)
        self.root_seed = int(root_seed)
        self.epochs = int(epochs)
        if self.epochs <= 0:
            raise CATConfigurationError("federated epochs must be positive")
        self._next_epoch = 0
        self._epoch_active = False
        self._epoch_incomplete = False
        self.client_ids = tuple(tuple(value for value in self.example_ids if value % FEDERATED_CLIENT_COUNT == client)
                                for client in range(FEDERATED_CLIENT_COUNT))
        self.client_steps = tuple(math.ceil(len(ids) / self.batch_size) for ids in self.client_ids)
        self._steps_per_client = max(self.client_steps)
        self._barrier_steps = tuple(range(32, self._steps_per_client, 32)) + (self._steps_per_client,)
        self.physical_barriers = tuple(sum(min(step, count) for count in self.client_steps)
                                       for step in self._barrier_steps)

    @property
    def steps_per_client(self) -> int:
        """Return the steps per client result for the supplied inputs."""
        return self._steps_per_client

    @property
    def barrier_steps(self) -> tuple[int, ...]:
        """Return the barrier steps result for the supplied inputs."""
        return self._barrier_steps

    def __len__(self) -> int:
        """Implement the len   operation for the supplied inputs."""
        return sum(self.client_steps)

    @property
    def steps_per_epoch(self) -> int:
        """Return the steps per epoch result for the supplied inputs."""
        return len(self)

    def __iter__(self) -> Iterator[FederatedBatch]:
        """Implement the iter   operation for the supplied inputs."""
        if self._epoch_active or self._epoch_incomplete:
            raise CATConfigurationError("federated epoch is active or incomplete")
        if self._next_epoch >= self.epochs:
            raise CATConfigurationError("federated epochs are exhausted")
        self._epoch_active = True
        completed = False
        try:
            yield from self._iter_epoch(self._next_epoch)
            completed = True
            self._next_epoch += 1
        finally:
            self._epoch_active = False
            self._epoch_incomplete = not completed

    def _iter_epoch(self, epoch: int) -> Iterator[FederatedBatch]:
        """Implement the iter epoch operation for the supplied inputs."""
        client_orders: dict[int, tuple[int, ...]] = {}
        for client_id in range(FEDERATED_CLIENT_COUNT):
            ids = torch.tensor(
                self.client_ids[client_id],
                dtype=torch.int64,
            )
            generator = torch.Generator(device="cpu")
            generator.manual_seed(
                derive_seed(
                    self.root_seed,
                    "federated_client_order",
                    client_id,
                    epoch,
                )
            )
            order = torch.randperm(ids.numel(), generator=generator)
            client_orders[client_id] = tuple(
                int(value) for value in ids.index_select(0, order).tolist()
            )

        previous = 0
        for round_offset, barrier_step in enumerate(self._barrier_steps):
            round_id = epoch * len(self._barrier_steps) + round_offset
            last_client = max(client for client, count in enumerate(self.client_steps) if count > previous)
            for client_id in range(FEDERATED_CLIENT_COUNT):
                ordered_ids = client_orders[client_id]
                client_boundary = min(barrier_step, self.client_steps[client_id])
                for local_step in range(previous, client_boundary):
                    start = local_step * self.batch_size
                    ids = ordered_ids[start : start + self.batch_size]
                    images: list[torch.Tensor] = []
                    targets: list[int] = []
                    for example_id in ids:
                        image, target = self.dataset[example_id]
                        images.append(
                            self.transform(
                                image,
                                example_id=example_id,
                                epoch=epoch,
                            )
                        )
                        targets.append(int(target))
                    client_end = local_step + 1 == client_boundary
                    barrier_after = client_id == last_client and client_end
                    yield FederatedBatch(
                        inputs=torch.stack(images, dim=0),
                        targets=torch.tensor(targets, dtype=torch.int64),
                        example_ids=ids,
                        client_id=client_id,
                        round_id=round_id,
                        local_successful_step=epoch * self.client_steps[client_id] + local_step,
                        epoch=epoch,
                        client_start=local_step == previous,
                        client_end=client_end,
                        barrier_after=barrier_after,
                        epoch_end_barrier=barrier_after
                        and barrier_step == self._steps_per_client,
                    )
            previous = barrier_step


def build_federated_partitions(config: Any) -> tuple[FederatedClientPartition, ...]:
    """Construct the exact deterministic CIFAR-10 client partition."""

    protocol = config.protocol.values
    client_count = int(config.federated.client_count)
    examples_per_client = int(protocol["examples_per_client"])
    if client_count != FEDERATED_CLIENT_COUNT:
        raise CATConfigurationError("federated protocol requires exactly four clients")
    partitions = tuple(
        FederatedClientPartition(
            client_id=client_id,
            example_ids=tuple(range(client_id, FEDERATED_TRAIN_ROWS, client_count)),
        )
        for client_id in range(client_count)
    )
    if any(len(partition.example_ids) != examples_per_client for partition in partitions):
        raise CATConfigurationError("federated partitions do not contain 12,500 examples")
    if sorted(index for partition in partitions for index in partition.example_ids) != list(
        range(FEDERATED_TRAIN_ROWS)
    ):
        raise CATConfigurationError("federated partitions do not cover stable IDs exactly once")
    return partitions


def federated_barriers(local_steps_per_epoch: int) -> tuple[FederatedBarrier, ...]:
    """Return the closed barrier sequence, shortened only at a test horizon."""

    if local_steps_per_epoch <= 0 or local_steps_per_epoch > FEDERATED_LOCAL_STEPS_PER_EPOCH:
        raise CATConfigurationError("federated local step count must be in [1, 98]")
    steps = tuple(
        sorted(
            {
                *(min(step, local_steps_per_epoch) for step in FEDERATED_BARRIER_STEPS),
                local_steps_per_epoch,
            }
        )
    )
    return tuple(
        FederatedBarrier(
            name=f"local_step_{step}",
            round_index=index,
            epoch_end=step == local_steps_per_epoch,
        )
        for index, step in enumerate(steps)
    )


def _federated_snapshot_schedule(config: Any, loader: _FederatedEpochLoader) -> dict[int, str]:
    """Return saved-checkpoint steps keyed to mandatory federated barriers."""

    planned = planned_steps(config, loader)
    schedule: dict[int, str] = {}
    for epoch in range(int(config.training.epochs)):
        epoch_base = epoch * loader.steps_per_epoch
        for round_offset, barrier_step in enumerate(loader.physical_barriers):
            completed_step = epoch_base + int(barrier_step)
            if completed_step > planned:
                continue
            round_id = epoch * len(loader.barrier_steps) + round_offset
            schedule[completed_step] = f"round_{round_id}"
    if not schedule or max(schedule) != planned:
        raise CATConfigurationError("federated snapshots must end on a declared barrier")
    return schedule


def _snapshot_completion_rows(result_dir: Path) -> tuple[dict[str, Any], ...]:
    """Read saved snapshot facts from the current result index."""

    payload = _snapshot_index(result_dir)
    rows = payload.get("snapshots")
    if not isinstance(rows, list):
        raise CATConfigurationError("Federated snapshot index lacks snapshot rows.")
    return tuple(row for row in rows if isinstance(row, dict) and "checkpoint_id" in row)


def _snapshot_index(result_dir: Path) -> Mapping[str, Any]:
    """Read the explicit snapshot index for the current result."""

    return read_snapshot_index(result_dir)


def _federated_checkpoint_quality_rows(
    *,
    model: nn.Module,
    evaluation_loader: Iterable[Any],
    result_dir: Path,
    completion_rows: tuple[Mapping[str, Any], ...],
    byte_rows: Iterable[Mapping[str, Any]],
    validation_max_batches: int,
) -> dict[str, Mapping[str, Any]]:
    """Evaluate each immutable federated snapshot and join payload bytes."""

    byte_by_checkpoint = {
        str(row["checkpoint_id"]): row
        for row in byte_rows
    }
    original_training = model.training
    original_state = {
        name: value.detach().clone()
        for name, value in model.state_dict().items()
    }
    try:
        rows: dict[str, Mapping[str, Any]] = {}
        for completion in completion_rows:
            checkpoint_id = str(completion["checkpoint_id"])
            byte_row = byte_by_checkpoint.get(checkpoint_id)
            if byte_row is None:
                raise CATConfigurationError(f"federated checkpoint bytes missing for {checkpoint_id}.")
            snapshot_path = Path(result_dir) / str(completion["path"])
            snapshot = torch.load(snapshot_path, map_location="cpu", weights_only=True)
            if not isinstance(snapshot, Mapping):
                raise CATConfigurationError("federated snapshot payload must be a mapping.")
            if snapshot.get("format_version") != "cat_scientific_snapshot_v1":
                raise CATConfigurationError("federated snapshot format is unsupported.")
            model_state = snapshot.get("model_state")
            if not isinstance(model_state, Mapping):
                raise CATConfigurationError("federated snapshot lacks model_state.")
            model.load_state_dict(model_state, strict=True)
            metrics = _evaluate_global_model(
                model,
                evaluation_loader,
                max_batches=validation_max_batches,
            )
            rows[checkpoint_id] = {
                **dict(byte_row),
                "validation_accuracy": float(metrics["validation_accuracy"]),
                "validation_cross_entropy": float(metrics["validation_cross_entropy"]),
            }
        return rows
    finally:
        model.load_state_dict(original_state, strict=True)
        model.train(original_training)


def serialize_update_components(
    payload: FederatedUpdatePayload,
    *,
    index_bytes_override: bytes | None = None,
) -> tuple[bytes, bytes, bytes]:
    """Return ``(metadata, values, indices)`` for one CATF v1 message."""

    client_id = _uint(payload.client_id, 32, "client_id")
    round_id = _uint(payload.round_id, 32, "round_id")
    local_step = _uint(payload.local_successful_step, 64, "local_successful_step")
    values = _as_float32_cpu(payload.values)
    if payload.indices is None:
        indices = None
    elif index_bytes_override is None:
        indices = _as_uint32_index_cpu(payload.indices)
    else:
        indices = torch.as_tensor(payload.indices).detach().reshape(-1)
    if payload.dense:
        if indices is not None and indices.numel():
            raise CATConfigurationError("dense federated messages use implicit indices")
        payload_kind = FEDERATED_PAYLOAD_DENSE
        active_count = int(values.numel())
    else:
        payload_kind = FEDERATED_PAYLOAD_CAT
        active_count = int(values.numel())
        if indices is None or int(indices.numel()) != active_count:
            raise CATConfigurationError("CAT federated values and indices must have equal length")
        if (
            index_bytes_override is None
            and indices.numel() > 1
            and not bool((indices[1:] > indices[:-1]).all())
        ):
            raise CATConfigurationError("CAT federated indices must be strictly increasing")
    metadata = struct.pack(
        "<4sHHIIQIBBH",
        FEDERATED_MAGIC,
        FEDERATED_VERSION,
        payload_kind,
        client_id,
        round_id,
        local_step,
        active_count,
        FEDERATED_DTYPE_FP32,
        FEDERATED_DTYPE_UINT32,
        0,
    )
    if len(metadata) != FEDERATED_MESSAGE_HEADER_BYTES:
        raise AssertionError("CATF v1 metadata header is not 32 bytes")
    value_bytes = np.asarray(values.numpy(), dtype="<f4").tobytes(order="C")
    if index_bytes_override is not None:
        if indices is None or len(index_bytes_override) != active_count * 4:
            raise CATConfigurationError("cached CAT index bytes do not match the payload")
        index_bytes = index_bytes_override
    else:
        index_bytes = (
            b""
            if indices is None
            else np.asarray(indices.numpy(), dtype="<u4").tobytes(order="C")
        )
    return metadata, value_bytes, index_bytes


def serialize_payload(value: Any) -> bytes:
    """Serialize one payload with the protocol's exact little-endian representation."""

    if isinstance(value, FederatedUpdatePayload):
        metadata, values, indices = serialize_update_components(value)
        return metadata + values + indices
    if isinstance(value, FederatedStateTensor):
        return _serialize_state_tensor(value)
    raise TypeError(f"unsupported federated payload type: {type(value).__name__}")


def reconstruct_global_update(
    pre_round_parameters: Any,
    client_messages: Mapping[int, Sequence[FederatedReplayMessage]],
    *,
    learning_rate: float,
    examples_consumed: Mapping[int, int],
) -> torch.Tensor:
    """Replay client streams and FedAvg them in client-ID FP64 order.

    This dependency-safe helper operates on complete recorded exact/estimated
    streams.  The workload's live path independently re-queries its replay
    estimator before using the same arithmetic.
    """

    start = torch.as_tensor(pre_round_parameters, dtype=torch.float32).reshape(-1)
    if not client_messages:
        raise CATConfigurationError("federated reconstruction requires client messages")
    total_examples = sum(int(examples_consumed.get(client_id, 0)) for client_id in client_messages)
    if total_examples <= 0:
        raise CATConfigurationError("federated reconstruction requires positive example weights")
    accumulator = torch.zeros(start.numel(), dtype=torch.float64)
    for client_id in sorted(client_messages):
        weight = int(examples_consumed.get(client_id, 0))
        if weight <= 0:
            raise CATConfigurationError("every reconstructed client requires positive weight")
        parameters = start.clone()
        for message in client_messages[client_id]:
            _apply_flat_stream(
                parameters,
                message.active_indices,
                message.active_values,
                learning_rate=learning_rate,
            )
            if message.dormant_indices is not None and message.dormant_values is not None:
                _apply_flat_stream(
                    parameters,
                    message.dormant_indices,
                    message.dormant_values,
                    learning_rate=learning_rate,
                )
        accumulator.add_(parameters.to(torch.float64), alpha=float(weight))
    return (accumulator / float(total_examples)).to(torch.float32)


def build_federated_workload(config: Any, *, recorder_factory: Any | None = None) -> Workload:
    """Build the single-process federated CIFAR-10 payload trajectory."""

    _require_federated_config(config)
    require_cuda_config(config, "federated CIFAR-10")
    build_federated_partitions(config)
    train_loader, evaluation_loader = _build_federated_data(config)
    if config.cat is not None and float(config.cat.active_ratio) < 1.0:
        if any(len(ids) < 3969 for ids in train_loader.client_ids):
            raise CATConfigurationError("federated partial CAT warmup requires at least 3969 examples per client")
    _validate_shortened_federated_horizon(config, train_loader)
    planned_step_count = planned_steps(config, train_loader)
    snapshot_after_steps = _federated_snapshot_schedule(config, train_loader)
    event_capacity = resolve_ordinary_event_capacity(
        config, planned_step_count, snapshot_after_steps
    )
    device = torch.device("cuda")
    with torch.random.fork_rng(devices=[device]):
        torch.manual_seed(derive_seed(int(config.experiment.seed), "model_initialisation"))
        torch.cuda.manual_seed_all(
            derive_seed(int(config.experiment.seed), "model_initialisation")
        )
        model = CIFAR10ResNet18().to(device=device)
    model.train()

    if config.cat is None:
        geometry = _baseline_geometry(model, config, model_name="CIFAR10ResNet18")
    else:
        geometry = _build_cifar_geometry(model, config)
    shadow_models: dict[int, CIFAR10ResNet18] = {}
    for client_id in range(FEDERATED_CLIENT_COUNT):
        shadow_models[client_id] = CIFAR10ResNet18().to(device=device)
        shadow_models[client_id].load_state_dict(model.state_dict())
    shadow_model = shadow_models[0]
    cat_enabled = config.cat is not None
    cat_step = None
    runtime = None
    cat_setup: dict[str, Any] = {}
    server_estimator = None
    if cat_enabled:
        estimator_options(config, observation_history_capacity=max(1, event_capacity))
        ensure_lowrank_extension_loaded()

    if geometry.total_coordinates >= 2**32:
        raise CATConfigurationError("federated parameter dimension exceeds uint32 wire indices")

    federated_summary_cache: dict[str, Any] = {}

    def federated_summary() -> dict[str, Any]:
        """Return cached federated payload summary with barrier byte joins."""

        if not federated_summary_cache:
            federated_summary_cache.update(coordinator.finalise())
        return dict(federated_summary_cache)

    selected_state: dict[str, Any] = {}
    cudnn_filter_workspace: torch.Tensor | None = None
    cudnn_filter_algorithms: dict[tuple[str, int], int] = {}

    def data_to_device(batch: FederatedBatch, *, step: int) -> FederatedBatch:
        """Return the data to device result for the supplied inputs."""
        coordinator.before_message(batch, global_step=step)
        inputs = batch.inputs if batch.inputs.is_pinned() else batch.inputs.pin_memory()
        targets = batch.targets if batch.targets.is_pinned() else batch.targets.pin_memory()
        return FederatedBatch(
            inputs=inputs.to(device=device, dtype=torch.float32, non_blocking=True),
            targets=targets.to(device=device, dtype=torch.int64, non_blocking=True),
            example_ids=batch.example_ids,
            client_id=batch.client_id,
            round_id=batch.round_id,
            local_successful_step=batch.local_successful_step,
            epoch=batch.epoch,
            client_start=batch.client_start,
            client_end=batch.client_end,
            barrier_after=batch.barrier_after,
            epoch_end_barrier=batch.epoch_end_barrier,
        )

    def forward(selection: Any, batch: FederatedBatch, *, step: int) -> torch.Tensor:
        """Run the module forward operation for the supplied inputs."""
        del step
        model.train()
        model.zero_grad(set_to_none=True)
        coordinator.current_batch = batch
        if runtime is not None:
            if selection is None:
                raise CATConfigurationError("federated CAT forward requires an active selection")
            selected_state["use_explicit_activation_adjoint"] = True
            selected_state["all_active_backend"] = runtime._selection_is_full_active(
                batch.local_successful_step
            )
            selected_state["cudnn_filter_workspace"] = cudnn_filter_workspace
            selected_state["cudnn_filter_algorithms"] = cudnn_filter_algorithms
            return _forward_resnet18_with_exact_sources(
                model,
                batch.inputs,
                selected_state,
                retain_batchnorm_normalized=False,
                retain_block_state=True,
            )
        return model(batch.inputs)

    def loss(prediction: torch.Tensor, batch: FederatedBatch, *, step: int) -> torch.Tensor:
        """Return the loss result for the supplied inputs."""
        del step
        if runtime is not None:
            selected_state["target"] = batch.targets.detach()
        return nn.functional.cross_entropy(prediction.float(), batch.targets, reduction="mean")

    def acquire_exact(
        selection: Any,
        loss_value: torch.Tensor,
        *,
        step: int,
        exact_out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Return the acquire exact result for the supplied inputs."""
        if runtime is None:
            exact_values = dense_exact_gradients(model, loss_value, geometry)
            if exact_out is not None:
                exact_out.copy_(exact_values)
                return exact_out
            return exact_values
        if selection is None:
            raise CATConfigurationError("federated CAT exact acquisition requires an active selection")
        if exact_out is None:
            raise CATConfigurationError("federated CAT exact acquisition requires exact_out")
        _acquire_federated_selected_exact(
            state=selected_state,
            model=model,
            geometry=geometry,
            active_indices=selection.active_indices,
            active_count=selection.diagnostics.active_count_device,
            fatal_selector_status=cat_setup["cat_fatal_selector_status"],
            fatal_estimator_status=cat_setup["cat_fatal_estimator_status"],
            loss_value=loss_value,
            exact_out=exact_out,
            all_active_backend=bool(selected_state.get("all_active_backend", False)),
        )
        return exact_out

    def cat_forward(
        batch: FederatedBatch,
        *,
        active_indices: torch.Tensor,
        active_count: torch.Tensor,
        step: int,
    ) -> torch.Tensor:
        """Run the federated forward callback with a CAT selection view."""

        selection = SimpleNamespace(
            active_indices=active_indices,
            diagnostics=SimpleNamespace(active_count_device=active_count),
        )
        return forward(selection, batch, step=step)

    def cat_exact(
        loss_value: torch.Tensor,
        *,
        active_indices: torch.Tensor,
        active_count: torch.Tensor,
        exact_out: torch.Tensor,
        step: int,
    ) -> None:
        """Write federated exact values into the CAT-owned output buffer."""
        _acquire_federated_selected_exact(
            state=selected_state,
            model=model,
            geometry=geometry,
            active_indices=active_indices,
            active_count=active_count,
            fatal_selector_status=cat_setup["cat_fatal_selector_status"],
            fatal_estimator_status=cat_setup["cat_fatal_estimator_status"],
            loss_value=loss_value,
            exact_out=exact_out,
            all_active_backend=bool(selected_state.get("all_active_backend", False)),
        )
        selected_state.clear()
        cat_transaction["exact_out"] = exact_out

    live_models: dict[int, nn.Module] = {}
    live_steps: dict[int, Any] = {}
    live_optimisers: dict[int, Any] = {}
    live_bindings: dict[int, _FederatedRecorderBinding] = {}
    shared_recorder: Any | None = None
    if cat_enabled:
        candidate_count = len(geometry.candidate_indices)
        if config.cat.active_ratio is not None:
            candidate_budget = math.ceil(
                float(config.cat.active_ratio) * candidate_count
            )
        else:
            candidate_budget = int(config.cat.active_count)
        if candidate_budget == candidate_count:
            exact_index_capacity = 1
        else:
            candidate_unit_cost = max(
                int(unit.coordinate_cost)
                for unit in geometry.units
                if bool(unit.sparsify_enabled)
            )
            exact_index_capacity = min(
                geometry.total_coordinates,
                len(geometry.forced_indices) + candidate_budget + candidate_unit_cost,
            )
        exact_full_indices = torch.arange(
            geometry.total_coordinates,
            dtype=torch.int64,
            device=device,
        ).to(dtype=torch.uint32)
        def build_live_owner(client_id: int) -> Any:
            """Build one model, CAT step and callbacks for the same client."""
            nonlocal shared_recorder
            owner_model = CIFAR10ResNet18().to(device=device)
            owner_model.load_state_dict(model.state_dict())
            owner_geometry = _build_cifar_geometry(owner_model, config)
            workspace, algorithms = _allocate_cifar10_cudnn_workspace(
                owner_model, (FEDERATED_LOCAL_BATCH_SIZE,)
            )
            state: dict[str, Any] = {}
            owner_ref: dict[str, Any] = {}
            owner_bindings: dict[str, Any] = {}

            def owner_forward(batch: FederatedBatch, *, active_indices: torch.Tensor,
                              active_count: torch.Tensor, step: int) -> torch.Tensor:
                """Return the owner forward result for the supplied inputs."""
                owner_model.train()
                owner_model.zero_grad(set_to_none=True)
                state["use_explicit_activation_adjoint"] = True
                state["all_active_backend"] = owner_ref["step"]._selection_is_full_active(step)
                state["cudnn_filter_workspace"] = workspace
                state["cudnn_filter_algorithms"] = algorithms
                return _forward_resnet18_with_exact_sources(
                    owner_model, batch.inputs, state,
                    retain_batchnorm_normalized=False,
                    retain_block_state=True,
                )

            def owner_loss(prediction: torch.Tensor, batch: FederatedBatch, *, step: int) -> torch.Tensor:
                """Return the owner loss result for the supplied inputs."""
                state["target"] = batch.targets.detach()
                return nn.functional.cross_entropy(prediction.float(), batch.targets, reduction="mean")

            def owner_exact(loss_value: torch.Tensor, *, active_indices: torch.Tensor,
                            active_count: torch.Tensor, exact_out: torch.Tensor, step: int) -> None:
                """Return the owner exact result for the supplied inputs."""
                _acquire_federated_selected_exact(
                    state=state, model=owner_model, geometry=owner_geometry,
                    active_indices=active_indices, active_count=active_count,
                    fatal_selector_status=owner_bindings["cat_fatal_selector_status"],
                    fatal_estimator_status=owner_bindings["cat_fatal_estimator_status"],
                    loss_value=loss_value, exact_out=exact_out,
                    all_active_backend=bool(state.get("all_active_backend", False)),
                )
                state.clear()

            def owner_recorder_factory(wrapped: nn.Module) -> Any:
                """Return the owner recorder factory result for the supplied inputs."""
                nonlocal shared_recorder
                if shared_recorder is None:
                    shared_recorder = recorder_factory(wrapped)
                binding = _FederatedRecorderBinding(shared_recorder, client_id=client_id)
                live_bindings[client_id] = binding
                return binding

            owner = build_public_cat_step(
                config=config, model=owner_model, forward_fn=owner_forward,
                loss_fn=owner_loss, exact_fn=owner_exact, planned_steps=planned_step_count,
                event_capacity=event_capacity,
                recorder_factory=owner_recorder_factory if recorder_factory is not None else None,
                exact_capture_index_capacity=exact_index_capacity,
                exact_capture_full_indices=exact_full_indices,
                setup_bindings=owner_bindings,
            )
            owner_ref["step"] = owner
            owner._prepare_batch_fn = data_to_device
            if client_id == 0:
                cat_setup.update(owner_bindings)
            live_optimisers[client_id] = owner_bindings["cat_optimiser"]
            live_models[client_id] = owner_model
            return owner

        for client_id in range(FEDERATED_CLIENT_COUNT):
            live_steps[client_id] = build_live_owner(client_id)
        cat_step = live_steps[0]
        runtime = cat_step

    cat_transaction: dict[str, Any] = {}
    shadow_step = None
    shadow_steps: dict[int, Any] = {}
    optimiser = None
    shadow_optimiser = None
    shadow_optimisers: dict[int, Any] = {}
    if runtime is not None:
        _, _, _, server_distribution = public_cat_options(config)
        server_options = estimator_options(
            config,
            observation_history_capacity=max(1, event_capacity),
        )
        if server_options.name != "zero":
            server_estimator = build_estimator(
                server_options,
                distribution=server_distribution,
                dimension=geometry.total_coordinates,
                device=device,
                seed=int(config.experiment.seed),
                conditional_variance=bool(getattr(server_options, "write_conditional_variance", False)),
                conditional_trace=False,
                unconditional_variance=False,
                unconditional_trace=False,
                gain=False,
            )
            if server_options.name == "lowrank_diagonal":
                runtime._borrow_estimator_observation_workspace(server_estimator)

        for client_id, client_shadow_model in shadow_models.items():
            shadow_bindings: dict[str, Any] = {}
            shadow_steps[client_id] = build_public_cat_step(
                config=config,
                model=client_shadow_model,
                forward_fn=cat_forward,
                loss_fn=loss,
                exact_fn=cat_exact,
                planned_steps=planned_step_count,
                recorder_factory=None,
                setup_bindings=shadow_bindings,
            )
            shadow_optimisers[client_id] = shadow_bindings["cat_optimiser"]
            shadow_steps[client_id]._federated_replay_wire_indices = True
            shadow_steps[client_id]._federated_replay_captures_validated = True
        shadow_step = shadow_steps[0]
    else:
        optimiser = ReferenceOptimiser(
            model,
            geometry,
            config,
            steps_per_epoch=train_loader.steps_per_epoch,
        )
        shadow_optimiser = ReferenceOptimiser(
            shadow_model,
            geometry,
            config,
            steps_per_epoch=train_loader.steps_per_epoch,
        )
        shadow_optimisers = {
            client_id: ReferenceOptimiser(
                client_shadow_model,
                geometry,
                config,
                steps_per_epoch=train_loader.steps_per_epoch,
            )
            for client_id, client_shadow_model in shadow_models.items()
        }
    coordinator = _FederatedCoordinator(
        config=config,
        model=model,
        shadow_model=shadow_model,
        runtime=runtime,
        server_estimator=server_estimator,
        optimiser=optimiser,
        shadow_optimiser=shadow_optimiser,
        live_applier=None,
        shadow_step=shadow_step,
        shadow_steps=shadow_steps,
        shadow_models=shadow_models,
        shadow_optimisers=shadow_optimisers,
        planned_optimizer_steps=planned_step_count,
    )
    coordinator.server_model = model
    coordinator.live_models = live_models
    coordinator.live_steps = live_steps

    def cat_step_for_batch(batch: FederatedBatch) -> Any:
        """Select the concrete CAT owner for the scheduled client."""
        try:
            client_id = int(batch.client_id)
            owner = live_steps[client_id]
            owner._recorder = live_bindings[client_id]
            coordinator.model = live_models[int(batch.client_id)]
            coordinator.runtime = owner
            return owner
        except KeyError as exc:
            raise CATConfigurationError("federated client CAT owner is missing") from exc

    def federated_execution_report() -> Mapping[str, Any]:
        """Map joined client-local reports to the physical confirmed prefix."""
        return coordinator.joined_client_report()

    def bind_recorder(recorder: Any) -> None:
        """Bind runner-allocated protocol events before the first trajectory step."""

        coordinator.bind_protocol_events(recorder)

    def prepare_optimizer_state(selection: Any, exact_active: Any, estimate: Any, *, step: int) -> None:
        """Return the prepare optimizer state result for the supplied inputs."""
        del selection, exact_active, estimate, step
        if runtime is not None:
            raise CATConfigurationError("federated CAT optimiser preparation is owned by CATStep.")

    def apply_update(selection: Any, exact_active: torch.Tensor, estimate: Any, *, step: int) -> _StepResult:
        """Apply update to the supplied state."""
        if runtime is None:
            assert optimiser is not None
            coordinator.record_application(
                selection=selection,
                exact_active=exact_active,
                estimate=estimate,
                global_step=step,
            )
            optimiser.apply_full(exact_active, step=step, planned_steps=coordinator.planned_steps)
            coordinator.record_completed_update(
                selection=selection,
                exact_active=exact_active,
                estimate=estimate,
                global_step=step,
            )
            return _empty_update_result()
        else:
            del selection, exact_active, estimate, step
            raise CATConfigurationError("federated CAT updates are owned by CATStep.")

    def record_completed_cat_step(*, step: int, recorder: Any) -> None:
        """Complete federated replay after the public CAT step has committed."""

        owner = coordinator.runtime
        if owner is None:
            raise CATConfigurationError("federated CAT completion requires a CAT runtime")
        capture = getattr(recorder, "exact_capture_for_step", None)
        if not callable(capture):
            raise CATConfigurationError("federated CAT completion requires the public exact recorder")
        captured = capture(int(step))
        if captured.local_step != coordinator.current_batch.local_successful_step:
            raise CATConfigurationError("federated exact capture local step mismatch")
        selection, estimate = owner._submitted_state()
        if selection is None:
            raise CATConfigurationError("federated CAT completion has no selection")
        coordinator.record_application(
            selection=selection,
            exact_active=SimpleNamespace(
                global_indices=captured.indices,
                count_device=captured.count,
                values=captured.values,
                capture=captured,
            ),
            estimate=estimate,
            global_step=int(step),
        )
        coordinator.record_live_observation_committed(global_step=int(step))

    def evaluator() -> Mapping[str, Any]:
        """Return the evaluator result for the supplied inputs."""
        metrics = _evaluate_global_model(
            model,
            evaluation_loader,
            max_batches=int(config.training.validation_max_batches),
        )
        summary = federated_summary()
        result = {
            **metrics,
            "_federated_bytes_summary": summary,
            "_federated_protocol_work_rows": summary.get("protocol_work", ()),
            "_federated_training_step_rows": tuple(coordinator.training_step_rows),
            "federated_payload_bytes": summary["federated_payload_bytes"],
            "federated_completed_rounds": coordinator.completed_rounds,
            "federated_completed_local_steps": coordinator.completed_messages,
        }
        if server_estimator is not None:
            result.update(
                _federated_phase_observation_counts(
                    int(server_estimator.observation_count_device.item()),
                    FEDERATED_CLIENT_COUNT * int(config.cat.warmup_steps),
                    becomes_partially_active=float(config.cat.active_ratio) < 1.0,
                )
            )
        return result

    def evaluate_after_training_range(
        *,
        result_dir: Path,
        terminal_metadata: Any,
        completed_steps: int,
    ) -> Mapping[str, Any]:
        """Return same-prefix checkpoint rows for saved federated barriers."""

        del terminal_metadata, completed_steps
        completion_rows = _snapshot_completion_rows(result_dir)
        quality_rows = _federated_checkpoint_quality_rows(
            model=model,
            evaluation_loader=evaluation_loader,
            result_dir=Path(result_dir),
            completion_rows=completion_rows,
            byte_rows=federated_summary().get("checkpoints", ()),
            validation_max_batches=int(config.training.validation_max_batches),
        )
        return {
            "_checkpoint_metric_rows": checkpoint_metric_rows_from_snapshot_evidence(
                completion_rows=completion_rows,
                snapshot_index=_snapshot_index(result_dir),
                quality_rows=quality_rows,
            )
        }

    if cat_step is not None:
        model_provenance = _model_applier_provenance(
            live_models[0], live_optimisers[0])
        model_provenance["live_client_owners"] = {
            str(client_id): _model_applier_provenance(
                live_models[client_id], live_optimisers[client_id])
            for client_id, step in live_steps.items()
        }
        model_provenance["client_owners"] = {
            str(client_id): _model_applier_provenance(
                shadow_models[client_id], shadow_optimisers[client_id])
            for client_id, step in shadow_steps.items()
        }
    else:
        model_provenance = _model_reference_provenance(model, optimiser)
        model_provenance["shadow_owner"] = _model_reference_provenance(shadow_model, shadow_optimiser)
        model_provenance["client_owners"] = {
            str(client_id): _model_reference_provenance(shadow_models[client_id], client_owner)
            for client_id, client_owner in shadow_optimisers.items()
        }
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
        cat_step_for_batch=(cat_step_for_batch if cat_enabled else None),
        cat_recorder_for_batch=(
            (lambda batch: live_bindings[batch.client_id]) if cat_enabled else None
        ),
        _model_provenance=model_provenance,
        record_completed_cat_step=(record_completed_cat_step if runtime is not None else None),
        bind_recorder=bind_recorder,
        federated_evidence=coordinator.evidence,
        federated_execution_report=(federated_execution_report if cat_enabled else None),
        federated_snapshot_confirm=coordinator.confirm_snapshot,
        federated_snapshot_rollback=coordinator.rollback_snapshot,
        evaluate_after_training_range=evaluate_after_training_range,
        snapshot_after_steps=snapshot_after_steps,
        snapshot_writer=scientific_snapshot_writer(
            config=config,
            model=model,
            runtime_getter=lambda: runtime,
            planned_optimizer_steps=planned_step_count,
            name_prefix="federated",
            evaluation_role_prefix="federated_barrier",
        ),
        metadata={
            "cat_runtime": cat_step,
            "vision_raw_data_identity": train_loader.vision_raw_data_identity,
            "flops_applicable": False,
            "steps_per_epoch": train_loader.steps_per_epoch,
            "route_id": f"{config.use_case.protocol_id}__{'cat' if config.cat is not None else config.control.kind}",
            "federated_serialization": config.federated.serialization,
            "federated_barrier_steps": train_loader.barrier_steps,
        },
    )


class _FederatedCoordinator:
    """Own client switching, independent replay, FedAvg, and byte counters."""

    _PROTOCOL_PHASES = (
        "replay_models",
        "aggregate_models",
        "observe_server",
        "serialize_transfer",
    )

    def __init__(
        self,
        *,
        config: Any,
        model: nn.Module,
        shadow_model: nn.Module,
        runtime: Any | None,
        server_estimator: Any | None,
        optimiser: ReferenceOptimiser | None,
        shadow_optimiser: ReferenceOptimiser | None,
        live_applier: Any | None,
        shadow_step: Any | None,
        shadow_steps: Mapping[int, Any] | None = None,
        shadow_models: Mapping[int, nn.Module] | None = None,
        shadow_optimisers: Mapping[int, Any] | None = None,
        planned_optimizer_steps: int,
    ) -> None:
        """Initialise the _FederatedCoordinator from the supplied arguments."""
        self.config = config
        self.model = model
        self.shadow_model = shadow_model
        self.runtime = runtime
        self._server_estimator = server_estimator
        self.optimiser = optimiser
        self.shadow_optimiser = shadow_optimiser
        self.cat_applier = live_applier
        self.shadow_step = shadow_step
        self.shadow_steps = dict(shadow_steps or ({0: shadow_step} if shadow_step is not None else {}))
        self.shadow_models = dict(shadow_models or ({0: shadow_model} if shadow_model is not None else {}))
        self.shadow_optimisers = dict(
            shadow_optimisers
            or ({0: shadow_optimiser} if shadow_optimiser is not None else {})
        )
        if self.shadow_steps and self.shadow_step is None:
            self.shadow_step = self.shadow_steps[min(self.shadow_steps)]
        if self.shadow_models and self.shadow_model is None:
            self.shadow_model = self.shadow_models[min(self.shadow_models)]
        self.planned_steps = int(planned_optimizer_steps)
        self.counter = FederatedByteCounter()
        self.current_batch: FederatedBatch | None = None
        self.current_client: int | None = None
        self.current_round: int | None = None
        self.completed_messages = 0
        self.completed_rounds = 0
        self.client_local_prefix = {client_id: 0 for client_id in range(FEDERATED_CLIENT_COUNT)}
        self.record_ordinal = 0
        self.training_step_rows: list[dict[str, object]] = []
        self.replay_parameter_digests: list[dict[str, object]] = []
        self._finalised_summary: Mapping[str, Any] | None = None
        self._pre_round_parameters = _flat_parameters(model)
        self._pre_round_buffers = _buffer_snapshot(model)
        self._pre_round_estimator = _snapshot_estimator(server_estimator)
        self._live_model_matches_pre_round = True
        self._live_runtime_matches_server_estimator = False
        self._client_parameters: dict[int, torch.Tensor] = {}
        self._client_buffers: dict[int, Mapping[str, torch.Tensor]] = {}
        self._client_examples: dict[int, int] = {}
        self._pending_step: int | None = None
        self._pending_selection: Any | None = None
        self._pending_exact_active: Any | None = None
        self._pending_estimate: Any | None = None
        self._pending_shadow_messages: dict[int, list[dict[str, Any]]] = {}
        self._pending_server_observations: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]] = []
        server_dimension = getattr(server_estimator, "dimension", None)
        self._server_active_indices = (
            torch.arange(
                int(server_dimension),
                dtype=torch.int64,
                device=self._pre_round_parameters.device,
            )
            if server_dimension is not None
            else None
        )
        self._pending_payloads: list[tuple[str, FederatedUpdatePayload]] = []
        self._full_active_index_wire_cache: tuple[torch.Tensor, bytes] | None = None
        self._protocol_round_start: float | None = None
        self._protocol_phase_wall_ms: dict[str, float] = {}
        self._protocol_phase_events: dict[str, list[tuple[Any, Any]]] = {}
        self._protocol_events: tuple[tuple[Any, Any], ...] = ()
        self._recorder: Any | None = None
        self._round_counter_start: dict[str, Any] | None = None
        self._pending_snapshot_state: tuple[Any, ...] | None = None

    def bind_protocol_events(self, recorder: Any) -> None:
        """Bind four setup-owned event pairs supplied by the ordinary recorder."""

        self._recorder = recorder
        supplied = tuple(recorder.protocol_events())
        if len(supplied) != len(self._PROTOCOL_PHASES) or any(len(pair) != 2 for pair in supplied):
            raise CATConfigurationError("federated protocol timing requires four event pairs")
        self._protocol_events = supplied

    def _shadow_owner(self, client_id: int) -> tuple[nn.Module, Any]:
        """Return the setup-created replay model and CAT owner for one client."""

        shadow_model = getattr(self, "shadow_model", None)
        shadow_step = getattr(self, "shadow_step", None)
        shadow_models = getattr(self, "shadow_models", {0: shadow_model})
        shadow_steps = getattr(self, "shadow_steps", {0: shadow_step})
        if int(client_id) not in shadow_models and len(shadow_models) == 1:
            return shadow_model, shadow_step
        try:
            shadow = shadow_models[int(client_id)]
            owner = shadow_steps.get(int(client_id)) if getattr(self, "runtime", None) is None else shadow_steps[int(client_id)]
            return shadow, owner
        except KeyError as exc:
            raise CATConfigurationError(
                f"federated replay owner is missing for client {client_id}"
            ) from exc

    def before_message(self, batch: FederatedBatch, *, global_step: int) -> None:
        """Return the before message result for the supplied inputs."""
        if self._finalised_summary is not None:
            raise CATConfigurationError("federated trajectory cannot continue after finalisation")
        if self.current_round is None:
            self._joined_client_report = None
            self.current_round = batch.round_id
            self._round_counter_start = copy.deepcopy(vars(self.counter))
            self._start_protocol_timing()
            self._client_examples = {client: 0 for client in range(FEDERATED_CLIENT_COUNT)}
            self._client_parameters = {client: self._pre_round_parameters for client in range(FEDERATED_CLIENT_COUNT)}
            self._client_buffers = {client: self._pre_round_buffers for client in range(FEDERATED_CLIENT_COUNT)}
            for shadow in self.shadow_models.values():
                _load_flat_parameters(shadow, self._pre_round_parameters)
                _restore_buffers(shadow, self._pre_round_buffers)
        if batch.round_id != self.current_round:
            raise CATConfigurationError("federated batch crossed an uncommitted barrier")
        if batch.client_start:
            self._start_client(batch.client_id)
        if self.current_client != batch.client_id:
            raise CATConfigurationError("federated client messages are not client-major within a round")
        if self.runtime is not None:
            self.runtime._set_selection_context(
                seed_counters=(batch.client_id, batch.local_successful_step),
                warmup_step=int(batch.local_successful_step),
            )
        self.current_batch = batch

    def _start_client(self, client_id: int) -> None:
        """Implement the start client operation for the supplied inputs."""
        if self.current_client is not None:
            raise CATConfigurationError("federated client switched before its round segment ended")
        if self.runtime is not None or not getattr(self, "_live_model_matches_pre_round", False):
            _load_flat_parameters(self.model, self._pre_round_parameters)
            _restore_buffers(self.model, self._pre_round_buffers)
        shadow_model, shadow_step = self._shadow_owner(client_id)
        _load_flat_parameters(shadow_model, self._pre_round_parameters)
        _restore_buffers(shadow_model, self._pre_round_buffers)
        self.shadow_model = shadow_model
        self.shadow_step = shadow_step
        if self.runtime is not None and self._server_estimator is not None:
            if self.runtime is not None:
                copy_estimator_state(
                    self.runtime,
                    self._server_estimator,
                    expected_warmup_observations=int(self.config.cat.warmup_steps),
                )
            if shadow_step is None:
                raise CATConfigurationError("federated shadow CAT owner is uninitialised")
            copy_estimator_state(
                shadow_step,
                self._server_estimator,
                expected_warmup_observations=int(self.config.cat.warmup_steps),
            )
        self.current_client = int(client_id)
        self._live_model_matches_pre_round = False
        self._live_runtime_matches_server_estimator = False
        self._client_examples[self.current_client] = 0
        pending_messages = getattr(self, "_pending_shadow_messages", None)
        if not isinstance(pending_messages, dict):
            self._pending_shadow_messages = {}
        else:
            pending_messages.setdefault(self.current_client, [])

    def record_application(
        self,
        *,
        selection: Any,
        exact_active: Any,
        estimate: Any,
        global_step: int,
    ) -> None:
        """Return the record application result for the supplied inputs."""
        self._require_batch()
        if self._pending_step is not None:
            raise CATConfigurationError("federated application recorded twice before observation")
        self._pending_step = int(global_step)
        self._pending_selection = selection
        self._pending_exact_active = exact_active
        self._pending_estimate = estimate

    def record_live_observation_committed(self, *, global_step: int) -> None:
        """Complete federated replay after the live CAT observation commits."""

        if self._pending_step is None:
            raise CATConfigurationError("federated live observation has no pending application")
        self.record_completed_update(
            selection=self._pending_selection,
            exact_active=self._pending_exact_active,
            estimate=self._pending_estimate,
            global_step=global_step,
        )

    def record_completed_update(
        self,
        *,
        selection: Any,
        exact_active: Any,
        estimate: Any,
        global_step: int,
    ) -> None:
        """Return the record completed update result for the supplied inputs."""
        batch = self._require_batch()
        if self._pending_step is None or self._pending_step != int(global_step):
            raise CATConfigurationError("federated application/observation identity mismatch")
        self._record_observed_payload(selection=selection, exact_active=exact_active)
        if self.runtime is None:
            self._replay_shadow(
                selection,
                exact_active,
                estimate,
                global_step=global_step,
            )
        else:
            self._replay_shadow(
                selection,
                exact_active,
                estimate,
                global_step=global_step,
            )
        self._replay_server_observation(
            selection,
            exact_active,
            global_step=global_step,
        )
        self._client_examples[batch.client_id] += len(batch.example_ids)
        self.completed_messages += 1
        self._pending_step = None

        if batch.client_end:
            self._client_parameters[batch.client_id] = _flat_parameters(self.model)
            self._client_buffers[batch.client_id] = _buffer_snapshot(self.model)
            self.current_client = None

        self.training_step_rows.append(
            {
                "row_type": "training_step",
                "record_ordinal": int(self.record_ordinal),
                "physical_step": int(global_step),
                "global_step": int(batch.local_successful_step),
                "client_id": int(batch.client_id),
                "round_id": int(batch.round_id),
                "local_step": int(batch.local_successful_step),
            }
        )
        self.record_ordinal += 1

        if batch.barrier_after:
            self._commit_barrier(batch)
        if self.runtime is not None:
            clear_context = getattr(self.runtime, "_clear_selection_context", None)
            if callable(clear_context):
                clear_context()
        self.current_batch = None
        self._pending_selection = None
        self._pending_exact_active = None
        self._pending_estimate = None

    def evidence(self) -> Mapping[str, Any]:
        """Return committed barrier identity and actual submitted client rows."""
        protocol = self.counter.protocol_work
        result = {
            "completed_global_step": int(protocol[-1]["record_ordinal"]) if protocol else -1,
            "completed_round": self.completed_rounds - 1,
            "client_local_prefix": {str(client): count for client, count in self.client_local_prefix.items()},
            "training_rows": tuple(self.training_step_rows),
            "protocol_rows": tuple(protocol),
        }
        joined = getattr(self, "_joined_client_report", None)
        if joined is not None:
            result["federated_client_reports"] = joined["federated_client_reports"]
        return result

    def joined_client_report(self) -> Mapping[str, Any]:
        """Read joined client reports and map their confirmed physical updates."""
        cached = getattr(self, "_joined_client_report", None)
        if cached is not None:
            return cached
        owners = getattr(self, "live_steps", {})
        reports = []
        fields = ("completed_global_step", "first_failed_step", "runtime_error", "estimator_error")
        for client in range(FEDERATED_CLIENT_COUNT):
            try:
                report = owners[client].report()
                if not isinstance(report, Mapping) or not all(field in report for field in fields):
                    raise ValueError("missing client report fields")
                values = {field: report[field] for field in fields}
                if any(type(values[field]) is not int or values[field] < -1 for field in fields[:2]):
                    raise ValueError("invalid client report step")
                if any(value is not None and (type(value) is not int or value == 0)
                       for value in (values["runtime_error"], values["estimator_error"])):
                    raise ValueError("invalid client report error code")
                error = None
            except Exception as exc:
                values = dict.fromkeys(fields)
                error = f"{type(exc).__name__}: {exc}"
            reports.append({"client_id": client, **values, "report_error": error})
        selected = []
        physical_seen = set()
        ordinal_seen = set()
        local_seen = set()
        for row in self.training_step_rows:
            client, local, physical, ordinal = (row.get(field) for field in
                                                 ("client_id", "local_step", "physical_step", "record_ordinal"))
            if (any(type(value) is not int or value < 0 for value in (client, local, physical, ordinal))
                    or client >= FEDERATED_CLIENT_COUNT or row.get("global_step") != local
                    or physical in physical_seen or ordinal in ordinal_seen or (client, local) in local_seen):
                raise CATConfigurationError("federated client row mapping is invalid or duplicated")
            physical_seen.add(physical)
            ordinal_seen.add(ordinal)
            local_seen.add((client, local))
            report = reports[client]
            if report["report_error"] is not None:
                continue
            failure = report["first_failed_step"]
            unknown_failure = failure < 0 and (
                report["runtime_error"] is not None or report["estimator_error"] is not None
            )
            if (local <= report["completed_global_step"]
                    and (failure < 0 or local < failure)
                    and (not unknown_failure or local < self.client_local_prefix[client])):
                selected.append(physical)
        confirmed = 0
        while confirmed in selected:
            confirmed += 1
        result = {"completed_global_step": confirmed, "confirmed_physical_steps": tuple(selected),
                  "federated_client_reports": reports}
        self._joined_client_report = result
        return result

    def confirm_snapshot(self) -> None:
        """Release rollback state after the barrier snapshot is recorded."""
        self._pending_snapshot_state = None

    def rollback_snapshot(self) -> None:
        """Restore the last committed barrier after a snapshot failure."""
        state = self._pending_snapshot_state
        if state is None:
            return
        parameters, buffers, estimator, counter, rounds, prefixes, digest_count = state
        server = getattr(self, "server_model", self.model)
        _load_flat_parameters(server, parameters)
        _restore_buffers(server, buffers)
        for owner in getattr(self, "live_models", {}).values():
            _load_flat_parameters(owner, parameters)
            _restore_buffers(owner, buffers)
        _restore_estimator(self._server_estimator, estimator)
        for owner in getattr(self, "live_steps", {}).values():
            _restore_estimator(owner, estimator)
        vars(self.counter).clear()
        vars(self.counter).update(counter)
        self.completed_rounds = rounds
        self.client_local_prefix = prefixes
        self.replay_parameter_digests = self.replay_parameter_digests[:digest_count]
        self._pre_round_parameters = parameters
        self._pre_round_buffers = buffers
        self._pre_round_estimator = estimator
        self._pending_snapshot_state = None

    def _record_observed_payload(self, *, selection: Any, exact_active: Any) -> None:
        """Capture one client message and serialise it at the round boundary."""
        batch = self._require_batch()
        count = None
        if self.runtime is None:
            values = exact_active if isinstance(exact_active, torch.Tensor) else exact_active.values
            indices = None
            dense = True
        else:
            if isinstance(exact_active, torch.Tensor) or not hasattr(exact_active, "values"):
                raise CATConfigurationError("federated CAT payload requires compact active values")
            capture = getattr(exact_active, "capture", None)
            if capture is None:
                raise CATConfigurationError("federated CAT payload requires borrowed exact capture")
            indices = exact_active.global_indices
            values = exact_active.values
            count = exact_active.count_device
            dense = False
            payload = FederatedUpdatePayload(
                client_id=batch.client_id, round_id=batch.round_id,
                local_successful_step=batch.local_successful_step, values=values,
                indices=indices, dense=False, count=count, capture=capture,
            )
            self._pending_payloads.append(
                (f"round{batch.round_id}/client{batch.client_id}/step{batch.local_successful_step}", payload)
            )
            return
        if values.device.type != "cuda":
            if not isinstance(exact_active, torch.Tensor):
                indices = _compact_payload_prefix(indices, count) if indices is not None else None
                values = _compact_payload_prefix(values, count)
            count = None
        payload = FederatedUpdatePayload(
            client_id=batch.client_id,
            round_id=batch.round_id,
            local_successful_step=batch.local_successful_step,
            values=values,
            indices=indices,
            dense=dense,
            count=count,
        )
        if values.device.type == "cuda":
            self._pending_payloads.append(
                (f"round{batch.round_id}/client{batch.client_id}/step{batch.local_successful_step}", payload)
            )
            return
        metadata, value_bytes, index_bytes = serialize_update_components(payload)
        barrier = f"round{batch.round_id}/client{batch.client_id}/step{batch.local_successful_step}"
        self.counter.record_payload(barrier=barrier, kind="client_metadata", payload=metadata)
        self.counter.record_payload(barrier=barrier, kind="client_values", payload=value_bytes)
        if index_bytes:
            self.counter.record_payload(barrier=barrier, kind="client_indices", payload=index_bytes)

    def _flush_pending_payloads(self) -> None:
        """Serialise CUDA-resident client messages after the round reaches its barrier."""

        pending = getattr(self, "_pending_payloads", [])
        self._pending_payloads = []
        for barrier, payload in pending:
            if payload.capture is not None:
                message = self._materialise_shadow_replay_message(
                    {"local_step": payload.local_successful_step, "capture": payload.capture}
                )
                payload = FederatedUpdatePayload(
                    client_id=payload.client_id, round_id=payload.round_id,
                    local_successful_step=payload.local_successful_step,
                    values=message["exact_values"], indices=message["active_indices"], dense=False,
                )
            if payload.count is not None:
                if isinstance(payload.count, torch.Tensor):
                    if payload.count.numel() != 1 or payload.count.dtype != torch.int64:
                        raise CATConfigurationError("federated payload count must be one int64 value")
                    count = int(payload.count.detach().cpu().item())
                else:
                    count = int(payload.count)
                if count < 0 or count > payload.values.numel():
                    raise CATConfigurationError("federated payload count is outside its captured capacity")
                payload = FederatedUpdatePayload(
                    client_id=payload.client_id,
                    round_id=payload.round_id,
                    local_successful_step=payload.local_successful_step,
                    values=payload.values[:count],
                    indices=None if payload.indices is None else payload.indices[:count],
                    dense=payload.dense,
                )
            cache_source = None
            cached_index_bytes = None
            if not payload.dense and payload.count is None and payload.indices is not None:
                indices = payload.indices
                cache_source = indices
                cached = getattr(self, "_full_active_index_wire_cache", None)
                if cached is not None and cached[0] is cache_source:
                    cached_index_bytes = cached[1]
            metadata, value_bytes, index_bytes = serialize_update_components(
                payload,
                index_bytes_override=cached_index_bytes,
            )
            if cache_source is not None and cached_index_bytes is None:
                self._full_active_index_wire_cache = (cache_source, index_bytes)
            self.counter.record_payload(barrier=barrier, kind="client_metadata", payload=metadata)
            self.counter.record_payload(barrier=barrier, kind="client_values", payload=value_bytes)
            if index_bytes:
                self.counter.record_payload(barrier=barrier, kind="client_indices", payload=index_bytes)

    def _measure_protocol_phase(self, phase: str, function: Any, *args: Any, **kwargs: Any) -> Any:
        """Measure one protocol phase without synchronising its CUDA stream."""

        if phase not in self._PROTOCOL_PHASES:
            raise CATConfigurationError(f"unknown federated protocol phase: {phase}")
        host_start = perf_counter()
        cuda_start = cuda_end = None
        if torch.cuda.is_available():
            if len(getattr(self, "_protocol_events", ())) != len(self._PROTOCOL_PHASES):
                raise CATConfigurationError(
                    "federated protocol timing has no setup-owned event pairs"
                )
            cuda_start, cuda_end = self._protocol_events[self._PROTOCOL_PHASES.index(phase)]
        if cuda_start is not None:
            cuda_start.record()
        try:
            return function(*args, **kwargs)
        finally:
            if cuda_end is not None:
                cuda_end.record()
                self._protocol_phase_events[phase].append((cuda_start, cuda_end))
            self._protocol_phase_wall_ms[phase] += (perf_counter() - host_start) * 1000.0

    def _start_protocol_timing(self) -> None:
        """Start one round's host and deferred CUDA phase accounting."""

        self._protocol_round_start = perf_counter()
        self._protocol_phase_wall_ms = {
            phase: 0.0 for phase in self._PROTOCOL_PHASES
        }
        self._protocol_phase_events = {
            phase: [] for phase in self._PROTOCOL_PHASES
        }

    def _replay_shadow(
        self,
        selection: Any,
        exact_active: Any,
        estimate: Any,
        *,
        global_step: int,
    ) -> None:
        """Implement the replay shadow operation for the supplied inputs."""
        if self.runtime is None:
            shadow_optimisers = getattr(self, "shadow_optimisers", {})
            current_batch = getattr(self, "current_batch", None)
            shadow_optimiser = (
                shadow_optimisers.get(int(current_batch.client_id))
                if current_batch is not None
                else self.shadow_optimiser
            )
            if shadow_optimiser is None:
                raise CATConfigurationError("federated reference replay owner is uninitialised")
            shadow_optimiser.apply_full(
                exact_active,
                step=global_step,
                planned_steps=self.planned_steps,
            )
            return
        del estimate
        if isinstance(exact_active, torch.Tensor) or not hasattr(exact_active, "values"):
            raise CATConfigurationError("federated CAT replay requires compact exact values")
        current_batch = getattr(self, "current_batch", None)
        shadow_steps = getattr(self, "shadow_steps", {})
        shadow_step = (
            shadow_steps.get(int(current_batch.client_id), self.shadow_step)
            if current_batch is not None
            else self.shadow_step
        )
        if shadow_step is None:
            raise CATConfigurationError("federated shadow CAT owner is uninitialised")
        if current_batch is None:
            raise CATConfigurationError("federated CAT replay requires the current client batch")
        captured = self._recorder.exact_capture_for_step(global_step)
        local_step = int(current_batch.local_successful_step)
        if captured.local_step != local_step:
            raise CATConfigurationError("federated exact capture local step mismatch")
        pending_message = {"local_step": local_step, "capture": captured}
        pending_by_client = getattr(self, "_pending_shadow_messages", None)
        if not isinstance(pending_by_client, dict):
            pending_by_client = {}
            self._pending_shadow_messages = pending_by_client
        pending_messages = pending_by_client.setdefault(int(current_batch.client_id), [])
        pending_messages.append(pending_message)

    @staticmethod
    def _materialise_shadow_replay_message(message: Mapping[str, Any]) -> Mapping[str, Any]:
        """Materialise one borrowed recorder row at the round barrier."""

        if set(message) != {"local_step", "capture"}:
            raise CATConfigurationError("federated replay message has invalid captured storage")
        capture = message["capture"]
        captured_count = capture.count
        captured_values = capture.values
        if (
            not isinstance(capture.indices, torch.Tensor)
            or not isinstance(capture.full_indices, torch.Tensor)
            or not isinstance(capture.full_flag, torch.Tensor)
            or not isinstance(captured_count, torch.Tensor)
            or not isinstance(captured_values, torch.Tensor)
            or captured_count.numel() != 1
        ):
            raise CATConfigurationError("federated replay captured storage has invalid tensors")
        count = int(captured_count.detach().cpu().item())
        full = int(capture.full_flag.detach().cpu().item())
        if full not in (0, 1):
            raise CATConfigurationError("federated replay full flag is invalid")
        captured_indices = capture.full_indices if full and capture.full_indices.numel() >= count else capture.indices
        if full and count != captured_values.numel():
            raise CATConfigurationError("federated replay full capture count is invalid")
        if count <= 0 or count > captured_indices.numel() or count > captured_values.numel():
            raise CATConfigurationError("federated replay captured count is outside its capacity")
        return {
            "local_step": int(message["local_step"]),
            "active_indices": captured_indices if count == captured_indices.numel() else captured_indices[:count],
            "exact_values": (captured_values if count == captured_values.numel() else captured_values[:count]).detach(),
        }

    def _replay_pending_shadow_messages(self) -> None:
        """Replay every client message from the immutable pre-round state at the barrier."""

        pending_by_client = getattr(self, "_pending_shadow_messages", {})
        if not hasattr(self, "_pending_shadow_messages"):
            return
        if not isinstance(pending_by_client, dict):
            raise CATConfigurationError("federated pending replay messages have invalid storage")
        client_ids = tuple(range(FEDERATED_CLIENT_COUNT))
        client_messages: dict[int, tuple[Mapping[str, Any], ...]] = {}
        shadow_steps: dict[int, Any] = {}
        for client_id in client_ids:
            messages = pending_by_client.get(client_id, ())
            _, shadow_steps[client_id] = self._shadow_owner(client_id)
            client_messages[client_id] = tuple(messages)
        device = self._client_parameters[0].device
        current_stream = torch.cuda.current_stream(device=device)
        current_stream.synchronize()
        joined = self.joined_client_report()
        if any(row["report_error"] is not None or row["first_failed_step"] >= 0
               or row["runtime_error"] is not None or row["estimator_error"] is not None
               for row in joined["federated_client_reports"]):
            raise CATConfigurationError("federated client execution failed before replay")
        materialised_messages: dict[int, tuple[Mapping[str, Any], ...]] = {}
        for client_id in client_ids:
            materialised_messages[client_id] = tuple(
                self._materialise_shadow_replay_message(message)
                for message in client_messages[client_id]
            )
        for client_id in client_ids:
            messages = materialised_messages[client_id]
            if not messages:
                continue
            try:
                replay_exact_updates(
                    shadow_steps[client_id],
                    messages,
                    synchronization_stream=current_stream,
                    defer_synchronization=True,
                    return_result=False,
                    selection_seed_prefix=(int(client_id),),
                    selection_warmup_from_local_step=True,
                )
            except BaseException as exc:
                first_step = messages[0]["local_step"]
                last_step = messages[-1]["local_step"]
                raise RuntimeError(
                    "federated replay owner failed "
                    f"(client_id={client_id}, local_steps={first_step}..{last_step})"
                ) from exc
        self._finish_pending_shadow_replay(client_ids, client_messages, shadow_steps)

    def _finish_pending_shadow_replay(
        self,
        client_ids: tuple[int, ...],
        client_messages: Mapping[int, tuple[Mapping[str, Any], ...]],
        shadow_steps: Mapping[int, Any],
    ) -> None:
        """Join the current stream and verify each replayed client state."""

        current_stream = torch.cuda.current_stream(
            device=self._client_parameters[0].device
        )
        current_stream.synchronize()
        replay_failure: BaseException | None = None
        live_steps = getattr(self, "live_steps", {})
        for client_id in client_ids:
            messages = client_messages[client_id]
            if messages and client_id in live_steps:
                    live_steps[client_id]._check_replay_device_failure(messages[-1]["local_step"])
        for client_id in client_ids:
            messages = client_messages[client_id]
            if not messages:
                continue
            try:
                    shadow_steps[client_id]._check_replay_device_failure(messages[-1]["local_step"])
            except BaseException as exc:
                if replay_failure is None:
                    replay_failure = exc
        if replay_failure is not None:
            raise replay_failure
        for client_id in client_ids:
            actual = self._client_parameters[client_id]
            replay = _flat_parameters(self.shadow_models[client_id])
            if replay.shape != actual.shape:
                raise CATConfigurationError(
                    "federated client replay parameter length mismatch"
                )
            if not torch.equal(actual, replay):
                max_error = float((actual - replay).abs().max().detach().cpu().item())
                raise CATConfigurationError(
                    "federated client replay parameter mismatch "
                    f"(client_id={client_id}, max_abs={max_error})"
                )
            self.replay_parameter_digests.append(
                {
                    "round_id": int(self.current_batch.round_id),
                    "client_id": int(client_id),
                    "local_step": int(client_messages[client_id][-1]["local_step"]) if client_messages[client_id] else None,
                    "client_local_prefix": (int(client_messages[client_id][-1]["local_step"]) + 1
                                            if client_messages[client_id] else self.client_local_prefix[client_id]),
                    "client_parameter_sha256": _tensor_sha256(actual),
                    "replay_parameter_sha256": _tensor_sha256(replay),
                    "equal": True,
                }
            )

    def _synchronise_protocol_work_for_rollback(self) -> None:
        """Join current-stream protocol work before barrier state is restored."""

        device = self._pre_round_parameters.device
        if device.type == "cuda":
            torch.cuda.current_stream(device=device).synchronize()

    def _observe_pending_server_messages(self) -> None:
        """Apply the ordered exact server observation stream at the round barrier."""

        if self._server_estimator is None:
            return
        pending = getattr(self, "_pending_server_observations", ())
        count_before = int(self._server_estimator.observation_count_device.item())
        for capture, step in pending:
            message = self._materialise_shadow_replay_message(
                {"local_step": capture.local_step, "capture": capture}
            )
            active_indices = message["active_indices"]
            active_count = capture.count
            active_values = message["exact_values"]
            full = int(capture.full_flag.detach().cpu().item()) == 1
            server_indices = getattr(self, "_server_active_indices", None)
            dimension = getattr(self._server_estimator, "dimension", None)
            if server_indices is None and dimension is not None:
                server_indices = torch.arange(
                    int(dimension),
                    dtype=torch.int64,
                    device=active_indices.device,
                )
                self._server_active_indices = server_indices
            if server_indices is not None:
                if active_indices.numel() > server_indices.numel():
                    raise CATConfigurationError(
                        "federated server active-index capacity is too small"
                    )
                if full and active_indices.numel() == server_indices.numel():
                    observed_indices = server_indices
                elif active_indices.dtype == torch.int64 and active_indices.is_contiguous():
                    observed_indices = active_indices
                else:
                    server_indices[:active_indices.numel()].copy_(active_indices)
                    observed_indices = server_indices
            else:
                observed_indices = active_indices
            self._server_estimator.observe(
                observed_indices,
                active_count,
                active_values,
                step=step,
            )
        if pending:
            reset_history = getattr(
                self._server_estimator,
                "_reset_observation_history",
                getattr(self._server_estimator, "reset_observation_history", None),
            )
            if not callable(reset_history):
                raise CATConfigurationError("server estimator cannot reset observation history")
            reset_history()
        count_after = int(self._server_estimator.observation_count_device.item())
        expected_count = count_before + len(pending)
        if count_after != expected_count:
            fatal_status = int(
                self._server_estimator.fatal_estimator_status.detach().cpu().item()
            )
            raise CATConfigurationError(
                "federated server observation count does not match replay messages "
                f"(before={count_before}, after={count_after}, messages={len(pending)}, "
                f"fatal_estimator_status={fatal_status})"
            )

    def _replay_server_observation(
        self,
        selection: Any,
        exact_active: Any,
        *,
        global_step: int,
    ) -> None:
        """Implement the replay server observation operation for the supplied inputs."""
        if self._server_estimator is None:
            return
        if isinstance(exact_active, torch.Tensor) or not hasattr(exact_active, "values"):
            raise CATConfigurationError("federated server replay requires compact active values")
        capture = getattr(exact_active, "capture", None)
        if capture is None:
            raise CATConfigurationError("federated server replay requires borrowed exact capture")
        pending = getattr(self, "_pending_server_observations", None)
        if not isinstance(pending, list):
            pending = []
            self._pending_server_observations = pending
        pending.append((capture, int(global_step)))

    def _record_dense_replay_digests(self, round_id: int) -> None:
        """Compare each dense replay owner and retain its true local prefix."""
        for client in range(FEDERATED_CLIENT_COUNT):
            actual = self._client_parameters[client]
            replay = _flat_parameters(self.shadow_models[client])
            if actual.shape != replay.shape or not torch.equal(actual, replay):
                raise CATConfigurationError(f"federated client replay parameter mismatch (client_id={client})")
            steps = [int(row["local_step"]) for row in self.training_step_rows
                     if row["round_id"] == round_id and row["client_id"] == client]
            prefix = self.client_local_prefix[client]
            if steps != list(range(prefix, prefix + len(steps))):
                raise CATConfigurationError("federated dense client local steps are not contiguous")
            self.replay_parameter_digests.append({
                "round_id": round_id, "client_id": client,
                "local_step": steps[-1] if steps else None,
                "client_local_prefix": prefix + len(steps),
                "client_parameter_sha256": _tensor_sha256(actual),
                "replay_parameter_sha256": _tensor_sha256(replay), "equal": True,
            })

    def _commit_barrier(self, batch: FederatedBatch) -> None:
        """Implement the commit barrier operation for the supplied inputs."""
        if not hasattr(self, "record_ordinal"):
            self.record_ordinal = 0
        if not hasattr(self, "training_step_rows"):
            self.training_step_rows = []
        expected_clients = set(range(FEDERATED_CLIENT_COUNT))
        if (
            set(self._client_parameters) != expected_clients
            or set(self._client_buffers) != expected_clients
            or set(self._client_examples) != expected_clients
        ):
            raise CATConfigurationError("federated barrier client keys do not match")
        model_parameters = _flat_parameters(self.model)
        model_buffers = _buffer_snapshot(self.model)
        server_model = getattr(self, "server_model", self.model)
        server_parameters = _flat_parameters(server_model)
        server_buffers = _buffer_snapshot(server_model)
        live_models = getattr(self, "live_models", {})
        live_parameters = {client: _flat_parameters(owner) for client, owner in live_models.items()}
        live_buffers = {client: _buffer_snapshot(owner) for client, owner in live_models.items()}
        live_estimators = {client: _snapshot_estimator(owner)
                           for client, owner in getattr(self, "live_steps", {}).items()}
        shadow_models = getattr(self, "shadow_models", {0: self.shadow_model})
        if self.runtime is not None:
            # CAT replay stores each client's exact stream until this barrier.
            # It has not mutated the setup-created shadow models yet, so every
            # shadow has the immutable pre-round model state. Reuse that
            # existing tensor for rollback instead of flattening every shadow.
            shadow_parameters = {
                client_id: self._pre_round_parameters
                for client_id in shadow_models
            }
        else:
            shadow_parameters = {
                client_id: _flat_parameters(shadow_model)
                for client_id, shadow_model in shadow_models.items()
            }
        shadow_buffers = {
            client_id: _buffer_snapshot(shadow_model)
            for client_id, shadow_model in shadow_models.items()
        }
        live_estimator = _snapshot_estimator(self.runtime)
        estimator = _snapshot_estimator(self._server_estimator)
        payload_start = len(self.counter.barriers)
        if getattr(self, "_protocol_round_start", None) is None:
            self._start_protocol_timing()
        protocol_start = self._protocol_round_start
        counter_state = copy.deepcopy(vars(self.counter))
        snapshot_state = (
            self._pre_round_parameters, self._pre_round_buffers, self._pre_round_estimator,
            self._round_counter_start, self.completed_rounds, dict(self.client_local_prefix),
            len(self.replay_parameter_digests),
        ) if self._round_counter_start is not None else None
        # These objects are barrier inputs.  The commit path reads them and
        # replaces or clears the owning attributes only after a successful
        # commit.  Snapshot the containers without duplicating their CUDA
        # tensor payloads so rollback does not allocate another model-sized
        # copy for every client.
        coordinator_state = (
            self._pre_round_parameters,
            self._pre_round_buffers,
            self._pre_round_estimator,
            dict(self._client_parameters),
            dict(self._client_buffers),
            dict(self._client_examples),
            self.completed_rounds,
            dict(self.client_local_prefix),
            self.record_ordinal,
            list(self.training_step_rows),
            list(getattr(self, "replay_parameter_digests", ())),
            self.current_round,
            self.completed_messages,
            self.current_client,
            self.current_batch,
            self._pending_step,
            self._pending_selection,
            self._pending_exact_active,
            self._pending_estimate,
            self._finalised_summary,
            getattr(self, "_live_model_matches_pre_round", False),
            getattr(self, "_live_runtime_matches_server_estimator", False),
            self._protocol_round_start,
            dict(self._protocol_phase_wall_ms),
            {
                phase: list(events)
                for phase, events in self._protocol_phase_events.items()
            },
            # Replay consumes message values without mutating them.  Copy
            # only the per-client lists to preserve rollback state.
            {
                client_id: list(messages)
                for client_id, messages in getattr(self, "_pending_shadow_messages", {}).items()
            },
            list(getattr(self, "_pending_server_observations", ())),
            list(getattr(self, "_pending_payloads", ())),
        )
        try:
            for weight in self._client_examples.values():
                if isinstance(weight, bool) or not isinstance(weight, int):
                    raise CATConfigurationError("federated example weights must be integers")
                if weight < 0 or weight > 2**63 - 1:
                    raise CATConfigurationError("federated example weights are outside INT64 bounds")
            total_examples = sum(self._client_examples.values())
            if total_examples > 2**63 - 1:
                raise CATConfigurationError(
                    "federated total example weight exceeds INT64 bounds"
                )
            if total_examples <= 0:
                raise CATConfigurationError("federated barrier consumed no examples")

            if self.runtime is not None:
                self._measure_protocol_phase("replay_models", self._replay_pending_shadow_messages)
            else:
                self._measure_protocol_phase("replay_models", self._record_dense_replay_digests, int(batch.round_id))
            self._measure_protocol_phase("observe_server", self._observe_pending_server_messages)

            def aggregate_models() -> tuple[torch.Tensor, Mapping[str, torch.Tensor]]:
                """Return the aggregate models result for the supplied inputs."""
                accumulator = torch.zeros_like(self._pre_round_parameters, dtype=torch.float64)
                for client_id in range(FEDERATED_CLIENT_COUNT):
                    accumulator.add_(
                        self._client_parameters[client_id].to(torch.float64)
                        * self._client_examples[client_id]
                    )
                averaged_parameters = (accumulator / total_examples).to(torch.float32)
                averaged_buffers = _average_buffers(
                    self._client_buffers,
                    self._client_examples,
                )
                return averaged_parameters, averaged_buffers

            averaged, averaged_buffers = self._measure_protocol_phase(
                "aggregate_models",
                aggregate_models,
            )
            def serialize_transfer() -> None:
                """Return the serialize transfer result for the supplied inputs."""
                self._flush_pending_payloads()
                client_bn_frames = {
                    client_id: _serialize_batchnorm_frame(
                        self._client_buffers[client_id],
                        client_id=client_id,
                        round_id=batch.round_id,
                    )
                    for client_id in range(FEDERATED_CLIENT_COUNT)
                }
                server_bn_frame = _serialize_batchnorm_frame(
                    averaged_buffers,
                    client_id=0,
                    round_id=batch.round_id,
                )
                model_payload = serialize_payload(
                    FederatedStateTensor(
                        state_kind=FEDERATED_STATE_MODEL,
                        values=averaged,
                        dtype="float32",
                    )
                )
                estimator_payloads = tuple(_estimator_downlink_payloads(self._server_estimator))
                barrier_name = f"round{batch.round_id}/server"
                _load_flat_parameters(server_model, averaged)
                _restore_buffers(server_model, averaged_buffers)
                for owner in live_models.values():
                    _load_flat_parameters(owner, averaged)
                    _restore_buffers(owner, averaged_buffers)
                if not live_models:
                    _load_flat_parameters(self.model, averaged)
                    _restore_buffers(self.model, averaged_buffers)
                if (
                    getattr(self, "shadow_step", None) is not None
                    and self.runtime is not None
                    and self._server_estimator is not None
                ):
                    for owner in getattr(self, "live_steps", {}).values():
                        copy_estimator_state(owner, self._server_estimator)
                for client_id in range(FEDERATED_CLIENT_COUNT):
                    client_barrier = f"{barrier_name}/client{client_id}"
                    self.counter.record_payload(
                        barrier=client_barrier,
                        kind="server_model",
                        payload=model_payload,
                    )
                    self.counter.record_payload(
                        barrier=client_barrier,
                        kind="server_bn",
                        payload=server_bn_frame,
                    )
                    for estimator_payload in estimator_payloads:
                        self.counter.record_payload(
                            barrier=client_barrier,
                            kind="server_estimator",
                            payload=estimator_payload,
                        )
                for client_id, payload in client_bn_frames.items():
                    self.counter.record_payload(
                        barrier=f"{barrier_name}/client{client_id}/bn",
                        kind="client_bn",
                        payload=payload,
                    )

            self._measure_protocol_phase("serialize_transfer", serialize_transfer)
            phase_gpu_ms: dict[str, float] = {}
            if torch.cuda.is_available():
                for phase, events in self._protocol_phase_events.items():
                    total_phase_ms = 0.0
                    for _start_event, end_event in events:
                        end_event.synchronize()
                        total_phase_ms += float(
                            _start_event.elapsed_time(end_event)
                        )
                    phase_gpu_ms[phase] = total_phase_ms
                protocol_gpu_time_ms = sum(phase_gpu_ms.values())
                protocol_gpu_error = None
            else:
                phase_gpu_ms = {}
                protocol_gpu_time_ms = None
                protocol_gpu_error = "cuda_events_unavailable"
            barrier_payload_rows = self.counter.barriers[payload_start:]
            self.counter.record_protocol_work(
                round_id=int(batch.round_id),
                completed_steps=int(self.completed_messages),
                record_ordinal=int(self.record_ordinal),
                payload_bytes=sum(int(row["payload_bytes"]) for row in barrier_payload_rows),
                replay_message_count=sum(
                    row.get("kind") == "client_metadata" for row in barrier_payload_rows
                ),
                wall_time_ms=float((perf_counter() - protocol_start) * 1000.0),
                gpu_time_ms=protocol_gpu_time_ms,
                gpu_time_error=protocol_gpu_error,
                phase_wall_time_ms=dict(self._protocol_phase_wall_ms),
                phase_gpu_ms=phase_gpu_ms,
            )
            self.record_ordinal += 1
            self.completed_rounds += 1
            self.counter.checkpoint(
                checkpoint_id=f"round_{batch.round_id}",
                completed_rounds=self.completed_rounds,
                completed_steps=self.completed_messages,
            )
            self.client_local_prefix = {
                int(row["client_id"]): int(row["client_local_prefix"])
                for row in self.replay_parameter_digests[-FEDERATED_CLIENT_COUNT:]
            }
            self._pre_round_parameters = averaged
            self._pre_round_buffers = averaged_buffers
            self._pre_round_estimator = _snapshot_estimator(self._server_estimator)
            self._live_model_matches_pre_round = True
            self._live_runtime_matches_server_estimator = (
                self.runtime is not None and self._server_estimator is not None
            )
            self._client_parameters.clear()
            self._client_buffers.clear()
            self._client_examples.clear()
            self._pending_shadow_messages = {}
            self._pending_server_observations = []
            self.current_round = None
            self._protocol_round_start = None
            self._protocol_phase_wall_ms = {}
            self._protocol_phase_events = {}
            self._pending_snapshot_state = snapshot_state
            self._round_counter_start = None
        except Exception as error:
            rollback_errors: list[Exception] = []
            try:
                self._synchronise_protocol_work_for_rollback()
            except Exception as stream_error:
                rollback_errors.append(stream_error)
            for restore in (
                lambda: _load_flat_parameters(self.model, model_parameters),
                lambda: _restore_buffers(self.model, model_buffers),
                lambda: _load_flat_parameters(server_model, server_parameters),
                lambda: _restore_buffers(server_model, server_buffers),
                lambda: [_load_flat_parameters(owner, live_parameters[client])
                         for client, owner in live_models.items()],
                lambda: [_restore_buffers(owner, live_buffers[client])
                         for client, owner in live_models.items()],
                lambda: [_restore_estimator(owner, live_estimators[client])
                         for client, owner in getattr(self, "live_steps", {}).items()],
                lambda: [
                    _load_flat_parameters(shadow_models[client_id], parameters)
                    for client_id, parameters in shadow_parameters.items()
                ],
                lambda: [
                    _restore_buffers(shadow_models[client_id], buffers)
                    for client_id, buffers in shadow_buffers.items()
                ],
                lambda: _restore_estimator(self.runtime, live_estimator),
                lambda: _restore_estimator(self._server_estimator, estimator),
                lambda: (vars(self.counter).clear(), vars(self.counter).update(counter_state)),
            ):
                try:
                    restore()
                except Exception as rollback_error:
                    rollback_errors.append(rollback_error)
            (
                self._pre_round_parameters,
                self._pre_round_buffers,
                self._pre_round_estimator,
                client_parameters,
                client_buffers,
                client_examples,
                self.completed_rounds,
                self.client_local_prefix,
                self.record_ordinal,
                self.training_step_rows,
                self.replay_parameter_digests,
                self.current_round,
                self.completed_messages,
                self.current_client,
                self.current_batch,
                self._pending_step,
                self._pending_selection,
                self._pending_exact_active,
            self._pending_estimate,
            self._finalised_summary,
            self._live_model_matches_pre_round,
            self._live_runtime_matches_server_estimator,
            self._protocol_round_start,
            self._protocol_phase_wall_ms,
            self._protocol_phase_events,
            self._pending_shadow_messages,
            self._pending_server_observations,
            self._pending_payloads,
        ) = coordinator_state
            self._client_parameters = client_parameters
            self._client_buffers = client_buffers
            self._client_examples = client_examples
            for rollback_error in rollback_errors:
                error.add_note(f"federated barrier rollback failed: {rollback_error}")
            raise

    def finalise(self) -> Mapping[str, Any]:
        """Return the finalise result for the supplied inputs."""
        if self._finalised_summary is None:
            if self._pending_step is not None:
                raise CATConfigurationError("federated finalisation found an unapplied message")
            if self.current_round is not None or self._client_parameters:
                raise CATConfigurationError("federated trajectory ended before a mandatory barrier")
            summary = dict(self.counter.finalise())
            digest_rows = tuple(
                dict(row) for row in self.replay_parameter_digests
            )
            summary["replay_parameter_digests"] = digest_rows
            summary["replay_parameter_digest_count"] = len(digest_rows)
            summary["replay_parameter_digests_equal"] = (
                None
                if not digest_rows
                else all(bool(row["equal"]) for row in digest_rows)
            )
            self._finalised_summary = summary
        return self._finalised_summary

    def _require_batch(self) -> FederatedBatch:
        """Implement the require batch operation for the supplied inputs."""
        if self.current_batch is None:
            raise CATConfigurationError("federated coordinator has no current client batch")
        return self.current_batch


def _build_federated_data(config: Any) -> tuple[_FederatedEpochLoader, Any]:
    """Implement the build federated data operation for the supplied inputs."""
    manifest = _cifar_data_path(config.data.prepared_manifest)
    if not manifest.is_file():
        raise FileNotFoundError(
            f"Prepared real CIFAR10 manifest is required at {manifest.as_posix()}; "
            "silent download and synthetic data are unsupported."
        )
    try:
        from torch.utils.data import DataLoader, Subset
        from torchvision import datasets, transforms
    except ModuleNotFoundError as exc:
        raise CATConfigurationError("torchvision is required for federated CIFAR-10") from exc
    root = str(_cifar_data_path(config.data.root))
    try:
        raw_train = datasets.CIFAR10(root=root, train=True, transform=None, download=False)
        validation = datasets.CIFAR10(
            root=root,
            train=False,
            transform=transforms.Compose(
                (
                    transforms.ToTensor(),
                    transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
                )
            ),
            download=False,
        )
    except CATConfigurationError:
        raise
    except RuntimeError as exc:
        raise FileNotFoundError(
            f"Prepared real CIFAR10 files are required under {root!r}; download=False is enforced."
        ) from exc
    _require_cifar_split_size(raw_train, "train", 50_000)
    _require_cifar_split_size(validation, "test", 10_000)
    identity = _verify_cifar_raw_data(config, train=raw_train, test=validation)
    train_indices = subset_indices(
        config.data,
        "train_examples",
        FEDERATED_TRAIN_ROWS,
        root_seed=int(config.experiment.seed),
        domain="federated_cifar10_train",
    )
    validation_indices = subset_indices(
        config.data,
        "val_examples",
        len(validation),
        root_seed=int(config.experiment.seed),
        domain="federated_cifar10_validation",
    )
    if len(train_indices) != FEDERATED_TRAIN_ROWS and int(config.training.max_steps) <= 0:
        raise CATConfigurationError("shortened federated data is permitted only with max_steps > 0")
    if len(validation_indices) < len(validation):
        validation = Subset(validation, validation_indices)
    train_loader = _FederatedEpochLoader(
        dataset=raw_train,
        transform=_SeededCIFAR10TrainTransform(int(config.experiment.seed)),
        example_ids=train_indices,
        batch_size=config.data.batch_size,
        root_seed=int(config.experiment.seed),
        epochs=int(config.training.epochs),
    )
    train_loader.vision_raw_data_identity = identity
    evaluation_loader = DataLoader(
        validation,
        batch_size=config.data.eval_batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=config.data.num_workers,
        pin_memory=config.data.pin_memory,
    )
    return train_loader, evaluation_loader


def _validate_shortened_federated_horizon(
    config: Any, loader: _FederatedEpochLoader
) -> None:
    """Implement the validate shortened federated horizon operation for the supplied inputs."""
    max_steps = int(config.training.max_steps)
    if max_steps <= 0:
        return
    configured_epochs = int(getattr(config.training, "epochs", 1))
    if configured_epochs <= 0:
        raise CATConfigurationError("federated epochs must be positive")
    max_steps = min(max_steps, configured_epochs * len(loader))
    within_epoch = ((max_steps - 1) % loader.steps_per_epoch) + 1
    barrier_boundaries = {
        epoch * loader.steps_per_epoch + boundary
        for epoch in range(configured_epochs)
        for boundary in loader.physical_barriers
    }
    if within_epoch not in barrier_boundaries:
        raise CATConfigurationError(
            "federated max_steps must stop after a complete four-client barrier"
        )


def _require_federated_config(config: Any) -> None:
    """Implement the require federated config operation for the supplied inputs."""
    if (
        config.use_case.name != "federated_cifar10_resnet18"
        or config.use_case.protocol_id != "federated_cifar10_resnet18"
    ):
        raise CATConfigurationError("federated CIFAR-10 use_case/protocol_id mismatch")
    validate_protocol_table(
        config.use_case.protocol_id,
        config.protocol.values,
    )
    if config.data.dataset != "CIFAR10":
        raise CATConfigurationError("federated CIFAR-10 requires data.dataset='CIFAR10'")
    if config.data.batch_size != FEDERATED_LOCAL_BATCH_SIZE:
        raise CATConfigurationError("federated CIFAR-10 requires client batch size 128")
    expected_model_card = {
        "name": "cifar_resnet18",
        "input_dim": 3072,
        "hidden_dims": (64, 128, 256, 512),
        "activation": "relu",
        "output_dim": 10,
        "bias": True,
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
        raise CATConfigurationError(
            "federated CIFAR-10 requires the exact CIFAR ResNet-18 model card"
        )
    if config.training.update_rule != "sgd":
        raise CATConfigurationError("federated CIFAR-10 requires plain SGD")
    if int(config.training.epochs) != 100:
        raise CATConfigurationError("federated CIFAR-10 requires epochs=100")
    if float(config.training.learning_rate) != 0.1:
        raise CATConfigurationError("federated CIFAR-10 requires learning_rate=0.1")
    if float(config.training.weight_decay) != 0.0 or float(config.training.grad_clip_norm) != 0.0:
        raise CATConfigurationError("federated CIFAR-10 forbids decay and clipping")
    if config.training.precision.policy != "fp32" or bool(config.training.allow_tf32):
        raise CATConfigurationError("federated CIFAR-10 requires FP32 with TF32 disabled")
    if config.training.lr_schedule.kind != "constant":
        raise CATConfigurationError("federated CIFAR-10 requires a constant learning rate")
    if any(
        getattr(config.optimizer, key) != "none"
        for key in ("grad_clip_scope", "weight_decay_mode", "weight_decay_scope")
    ):
        raise CATConfigurationError("federated CIFAR-10 requires zero-metadata SGD")
    if config.cat is not None:
        active_ratio = float(config.cat.active_ratio)
        warmup_steps = int(config.cat.warmup_steps)
        if active_ratio == 1.0 and warmup_steps != 0:
            raise CATConfigurationError(
                "federated all-active CAT requires warmup_steps=0"
            )
        if active_ratio < 1.0 and warmup_steps != 32:
            raise CATConfigurationError(
                "federated partial CAT requires warmup_steps=32"
            )
        if config.cat.selector["name"] != "random_sparse_architectural":
            raise CATConfigurationError("federated CAT requires random_sparse_architectural")
        if config.cat.selector["unit"] != "resnet_natural_component":
            raise CATConfigurationError("federated CAT requires ResNet natural units")
        if config.cat.closure != "None" or config.cat.compute_level != "dense":
            raise CATConfigurationError("federated CAT requires closure None and dense compute")


def _serialize_state_tensor(value: FederatedStateTensor) -> bytes:
    """Implement the serialize state tensor operation for the supplied inputs."""
    state_kind = _uint(value.state_kind, 32, "state_kind")
    aux = _uint(value.aux, 16, "aux")
    if value.dtype == "float32":
        values = _as_float32_cpu(value.values)
        count = int(values.numel())
        dtype_code = FEDERATED_STATE_DTYPE_FP32
        body = np.asarray(values.numpy(), dtype="<f4").tobytes(order="C")
    elif value.dtype == "uint64":
        values = _as_uint64_cpu(value.values)
        count = int(values.numel())
        dtype_code = FEDERATED_STATE_DTYPE_UINT64
        body = np.asarray(values.numpy(), dtype="<u8").tobytes(order="C")
    else:
        raise CATConfigurationError(f"unsupported federated state dtype: {value.dtype!r}")
    header = struct.pack("<IQHH", state_kind, count, dtype_code, aux)
    if len(header) != 16:
        raise AssertionError("federated state header is not 16 bytes")
    return header + body


def _serialize_batchnorm_frame(
    buffers: Mapping[str, torch.Tensor],
    *,
    client_id: int,
    round_id: int,
) -> bytes:
    """Serialise one complete ordered BatchNorm state frame.

    The frame keeps the existing 32-byte CATF header and appends one 16-byte
    record for every model buffer. Running means and variances use wire kind
    2 with FP32 values. Batch counters use wire kind 3 with uint64 values.
    """

    if not buffers:
        raise CATConfigurationError("federated BatchNorm frame cannot be empty")
    records: list[bytes] = []
    for name, value in buffers.items():
        if not isinstance(name, str) or not isinstance(value, torch.Tensor):
            raise CATConfigurationError("federated BatchNorm frame has invalid buffer records")
        if name.endswith("running_mean") or name.endswith("running_var"):
            if value.dtype != torch.float32:
                raise CATConfigurationError("federated BatchNorm statistics must be FP32")
            record = FederatedStateTensor(FEDERATED_STATE_BN_STATS, value, "float32")
        elif name.endswith("num_batches_tracked"):
            if value.dtype != torch.int64:
                raise CATConfigurationError("federated BatchNorm counters must be INT64")
            record = FederatedStateTensor(FEDERATED_STATE_BN_COUNTERS, value, "uint64")
        else:
            raise CATConfigurationError(f"unsupported federated BatchNorm buffer: {name!r}")
        records.append(_serialize_state_tensor(record))
    header = struct.pack(
        "<4sHHIIQIBBH",
        FEDERATED_MAGIC,
        FEDERATED_VERSION,
        FEDERATED_PAYLOAD_BN,
        _uint(client_id, 32, "client_id"),
        _uint(round_id, 32, "round_id"),
        0,
        len(records),
        FEDERATED_DTYPE_FP32,
        FEDERATED_DTYPE_UINT32,
        0,
    )
    if len(header) != FEDERATED_MESSAGE_HEADER_BYTES:
        raise AssertionError("federated BatchNorm header is not 32 bytes")
    frame = header + b"".join(records)
    if len(buffers) == 60 and len(frame) != 39_552:
        raise CATConfigurationError(
            f"federated CIFAR BatchNorm frame must be 39552 bytes, got {len(frame)}"
        )
    return frame


def _estimator_downlink_payloads(runtime: Any | None) -> tuple[bytes, ...]:
    """Implement the estimator downlink payloads operation for the supplied inputs."""
    estimator = _estimator_from(runtime)
    if estimator is None or not hasattr(estimator, "mu"):
        return ()
    factor_width = int(estimator.factor_width.detach().cpu().item())
    r_max = int(estimator.U_storage.shape[1])
    if not 0 <= factor_width <= r_max:
        raise CATConfigurationError("federated estimator factor_width is invalid")
    if factor_width < r_max and not bool(
        (estimator.U_storage[:, factor_width:] == 0).all().detach().cpu()
    ):
        raise CATConfigurationError("federated estimator inactive factor columns are nonzero")
    observation_count = int(estimator.observation_count_device.detach().cpu().item())
    if not 0 <= observation_count <= 2**63 - 1:
        raise CATConfigurationError("federated estimator observation_count exceeds int64")
    return (
        serialize_payload(
            FederatedStateTensor(FEDERATED_STATE_MU, estimator.mu, "float32")
        ),
        serialize_payload(
            FederatedStateTensor(FEDERATED_STATE_DIAGONAL, estimator.D, "float32")
        ),
        serialize_payload(
            FederatedStateTensor(
                FEDERATED_STATE_FACTOR,
                estimator.U_storage,
                "float32",
                aux=factor_width,
            )
        ),
        serialize_payload(
            FederatedStateTensor(
                FEDERATED_STATE_OBSERVATION_COUNT,
                (observation_count,),
                "uint64",
            )
        ),
    )


def _snapshot_estimator(runtime: Any | None) -> _EstimatorSnapshot | None:
    """Implement the snapshot estimator operation for the supplied inputs."""
    estimator = _estimator_from(runtime)
    if estimator is None or not hasattr(estimator, "mu"):
        return None
    names = ("mu", "D", "U_storage", "factor_width", "observation_count_device")
    return _EstimatorSnapshot(
        tensors={name: getattr(estimator, name).detach().clone() for name in names},
        observation_count=int(estimator.observation_count_device.detach().cpu().item()),
    )


def _federated_phase_observation_counts(
    observation_count: int,
    expected_warmup_observations: int,
    *,
    becomes_partially_active: bool,
) -> dict[str, int]:
    """Derive diagnostic phase counts from authoritative server observations."""

    if (
        type(observation_count) is not int
        or type(expected_warmup_observations) is not int
    ):
        raise CATConfigurationError("federated observation counts must be integers")
    if observation_count < 0 or expected_warmup_observations < 0:
        raise CATConfigurationError("federated observation counts must be non-negative")
    warmup_count = min(observation_count, expected_warmup_observations)
    sparse_count = (
        max(observation_count - expected_warmup_observations, 0)
        if becomes_partially_active
        else 0
    )
    return {
        "warmup_observation_count": warmup_count,
        "sparse_observation_count": sparse_count,
    }


def _restore_estimator(runtime: Any | None, snapshot: _EstimatorSnapshot | None) -> None:
    """Implement the restore estimator operation for the supplied inputs."""
    if runtime is None:
        if snapshot is not None:
            raise CATConfigurationError("cannot restore estimator state without a runtime")
        return
    if snapshot is None:
        return
    estimator = _estimator_from(runtime)
    with torch.no_grad():
        for name, value in snapshot.tensors.items():
            getattr(estimator, name).copy_(value)
    estimator.observation_count = estimator.observation_count_device


def _estimator_from(value: Any | None) -> Any | None:
    """Return an estimator from either a runtime owner or estimator state."""

    if value is None:
        return None
    if hasattr(value, "estimator"):
        return value.estimator
    return value


def _compact_payload_prefix(values: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    """Return the compact payload prefix without reading count on the host."""

    if values.ndim != 1:
        raise CATConfigurationError("federated compact payload values must be one-dimensional")
    if count.numel() != 1:
        raise CATConfigurationError("federated compact payload count must be scalar")
    count_on_values = count.to(device=values.device)
    positions = torch.arange(values.numel(), dtype=count_on_values.dtype, device=values.device)
    mask = positions < count_on_values
    if values.dtype == torch.uint32:
        return values.view(torch.int32).masked_select(mask).view(torch.uint32)
    return values.masked_select(mask)


def _acquire_federated_selected_exact(
    *,
    state: dict[str, Any],
    model: nn.Module,
    geometry: _Geometry,
    active_indices: torch.Tensor,
    active_count: torch.Tensor,
    fatal_selector_status: torch.Tensor,
    fatal_estimator_status: torch.Tensor,
    loss_value: torch.Tensor,
    exact_out: torch.Tensor,
    all_active_backend: bool = False,
) -> None:
    """Write selected ResNet natural-component values into ``exact_out``.

    Inputs:
        state: forward source tensors and the reusable FP32 capacity buffer.
        model: CIFAR10ResNet18 model that produced loss_value.
        geometry: federated CAT parameter map.
        selection: CAT ActiveSelection with canonical indices.
        runtime: CAT runtime that owns selector fatal status.
        loss_value: scalar CUDA loss for the current minibatch.
    Outputs:
        ``None`` after writing the caller-owned FP32 CUDA output buffer.
    Assumptions:
        The helper does not call dense autograd or materialise dormant truth.
    """

    if loss_value.device.type != "cuda":
        raise CATConfigurationError("federated selected acquisition requires a CUDA loss")
    if not isinstance(model, CIFAR10ResNet18):
        raise CATConfigurationError("federated selected acquisition requires CIFAR10ResNet18")
    if exact_out.ndim != 1 or exact_out.dtype != torch.float32:
        raise CATConfigurationError("federated exact_out must be a one-dimensional FP32 tensor")
    state["native_values"] = exact_out
    _acquire_cifar10_native_exact(
        state=state,
        model=model,
        parameter_spans=tuple(
            (entry.name, entry.offset_start, entry.offset_end)
            for entry in geometry.entries
        ),
        active_indices=active_indices,
        active_count=active_count,
        fatal_selector_status=fatal_selector_status,
        fatal_estimator_status=fatal_estimator_status,
        loss_value=loss_value,
        exact_out=exact_out,
        all_active_backend=all_active_backend,
    )


def _apply_federated_cat_update(
    applier: Any,
    runtime: Any,
    selection: Any,
    exact_active: torch.Tensor,
    estimate: Any,
    *,
    step: int,
    planned_steps: int,
) -> Any:
    """Legacy direct application helper retained for isolated kernel tests."""

    if estimate is None:
        raise CATConfigurationError("federated CAT update requires a dormant EstimateResult")
    dormant = getattr(estimate, "dormant", None)
    selector = getattr(runtime, "_selector", getattr(runtime, "selector", None))
    if selector is None:
        raise CATConfigurationError("federated CAT runtime lacks its selector")
    dormant_indices = getattr(runtime, "dormant_indices", None)
    if dormant_indices is None:
        dormant_indices = selector.dormant_indices_buffer
    dormant_count = getattr(runtime, "dormant_count_device", None)
    if dormant_count is None:
        dormant_count = selector.dormant_count_device
    dormant_values = estimate.values if dormant is None else dormant.values
    dormant_semantics = estimate.semantics if dormant is None else dormant.semantics
    del step, planned_steps
    try:
        for segment_id in range(len(applier.parameter_records)):
            applier.apply_global_native_indexed(
                selection.active_indices,
                selection.diagnostics.active_count_device,
                exact_active,
                source="exact",
                semantics=None,
                segment_descriptor=_runtime_segment_descriptor(runtime, "active"),
                segment_id=segment_id,
            )
            applier.apply_global_native_indexed(
                dormant_indices,
                dormant_count,
                dormant_values,
                source="estimated",
                semantics=dormant_semantics,
                segment_descriptor=_runtime_segment_descriptor(runtime, "dormant"),
                segment_id=segment_id,
            )
    finally:
        applier._finish_logical_step()
    return _completed_update_result(applier)


def _flat_parameters(model: nn.Module) -> torch.Tensor:
    """Implement the flat parameters operation for the supplied inputs."""
    parameters = tuple(parameter.detach().reshape(-1) for parameter in model.parameters() if parameter.requires_grad)
    if not parameters:
        raise CATConfigurationError("federated model has no trainable parameters")
    return torch.cat(parameters).to(torch.float32)


def _load_flat_parameters(model: nn.Module, values: torch.Tensor) -> None:
    """Implement the load flat parameters operation for the supplied inputs."""
    flat = values.reshape(-1)
    offset = 0
    with torch.no_grad():
        for parameter in model.parameters():
            if not parameter.requires_grad:
                continue
            count = parameter.numel()
            parameter.copy_(flat[offset : offset + count].reshape_as(parameter).to(parameter.dtype))
            offset += count
    if offset != flat.numel():
        raise CATConfigurationError("federated flat parameter vector has the wrong length")


def _buffer_snapshot(model: nn.Module) -> Mapping[str, torch.Tensor]:
    """Implement the buffer snapshot operation for the supplied inputs."""
    return {name: value.detach().clone() for name, value in model.named_buffers()}


def _restore_buffers(model: nn.Module, snapshot: Mapping[str, torch.Tensor]) -> None:
    """Implement the restore buffers operation for the supplied inputs."""
    buffers = dict(model.named_buffers())
    if set(buffers) != set(snapshot):
        raise CATConfigurationError("federated model buffer structure changed")
    with torch.no_grad():
        for name, value in snapshot.items():
            buffers[name].copy_(value)


def _average_buffers(
    client_buffers: Mapping[int, Mapping[str, torch.Tensor]],
    examples: Mapping[int, int],
) -> Mapping[str, torch.Tensor]:
    """Aggregate federated BatchNorm buffers under the current type contract.

    Inputs are non-empty client-to-buffer mappings and integer example weights.
    Floating FP32 buffers use weighted FP64 accumulation and one FP32 cast.
    INT64 buffers use exact unweighted elementwise sums bounded by INT64_MAX.
    All client names, shapes, dtypes, and devices must match.
    """

    if not client_buffers:
        raise CATConfigurationError("federated buffers must be non-empty")
    client_ids = tuple(sorted(client_buffers))
    if set(client_ids) != set(examples):
        raise CATConfigurationError("federated buffer and weight client keys must match")
    weights: dict[int, int] = {}
    for client_id in client_ids:
        weight = examples[client_id]
        if isinstance(weight, bool) or not isinstance(weight, int):
            raise CATConfigurationError("federated buffer weights must be integers")
        if weight < 0 or weight > 2**63 - 1:
            raise CATConfigurationError("federated buffer weights are outside INT64 bounds")
        weights[client_id] = weight
    total = sum(weights.values())
    if total > 2**63 - 1:
        raise CATConfigurationError(
            "federated total buffer weight exceeds INT64 bounds"
        )
    if total <= 0:
        raise CATConfigurationError("federated buffer weights must have a positive total")

    names = tuple(client_buffers[client_ids[0]])
    if not names:
        raise CATConfigurationError("federated buffers must contain at least one named tensor")
    output: dict[str, torch.Tensor] = {}
    for name in names:
        first = client_buffers[client_ids[0]].get(name)
        if not isinstance(first, torch.Tensor):
            raise CATConfigurationError("federated buffers must contain tensors")
        if first.dtype not in (torch.float32, torch.int64):
            raise CATConfigurationError(f"unsupported federated buffer dtype: {first.dtype}")
        for client_id in client_ids:
            buffers = client_buffers[client_id]
            if set(buffers) != set(names):
                raise CATConfigurationError("federated buffer names must match")
            value = buffers[name]
            if not isinstance(value, torch.Tensor):
                raise CATConfigurationError("federated buffers must contain tensors")
            if value.shape != first.shape or value.dtype != first.dtype or value.device != first.device:
                raise CATConfigurationError("federated buffer shape, dtype, and device must match")
            if value.dtype == torch.float32 and not bool(torch.isfinite(value).all()):
                raise CATConfigurationError("federated floating buffers must be finite")
        if first.dtype == torch.float32:
            accumulator = torch.zeros_like(first, dtype=torch.float64)
            for client_id in client_ids:
                accumulator.add_(client_buffers[client_id][name].to(torch.float64) * weights[client_id])
            output[name] = (accumulator / total).to(torch.float32)
        else:
            accumulator = torch.zeros_like(first, dtype=torch.int64)
            for client_id in client_ids:
                value = client_buffers[client_id][name]
                positive = value >= 0
                if positive.any() and bool(
                    (accumulator[positive] > 2**63 - 1 - value[positive]).any()
                ):
                    raise CATConfigurationError("federated INT64 buffer sum exceeds INT64 bounds")
                negative = ~positive
                if negative.any() and bool(
                    (accumulator[negative] < -2**63 - value[negative]).any()
                ):
                    raise CATConfigurationError("federated INT64 buffer sum exceeds INT64 bounds")
                accumulator.add_(value)
            output[name] = accumulator
    return output


def _evaluate_global_model(model: nn.Module, loader: Iterable[Any], *, max_batches: int) -> Mapping[str, float]:
    """Implement the evaluate global model operation for the supplied inputs."""
    model.eval()
    correct = 0
    count = 0
    loss_sum = 0.0
    with torch.no_grad():
        for batch_index, (inputs, targets) in enumerate(loader):
            if max_batches > 0 and batch_index >= max_batches:
                break
            inputs = inputs.to(device="cuda", dtype=torch.float32, non_blocking=True)
            targets = targets.to(device="cuda", dtype=torch.int64, non_blocking=True)
            logits = model(inputs)
            loss_sum += float(nn.functional.cross_entropy(logits, targets, reduction="sum").cpu())
            correct += int((logits.argmax(dim=1) == targets).sum().cpu())
            count += int(targets.numel())
    model.train()
    if count == 0:
        raise CATConfigurationError("federated validation produced no examples")
    return {
        "validation_accuracy": correct / count,
        "validation_cross_entropy": loss_sum / count,
    }


def _as_float32_cpu(value: Any) -> torch.Tensor:
    """Implement the as float32 cpu operation for the supplied inputs."""
    tensor = torch.as_tensor(value, dtype=torch.float32).detach().reshape(-1).cpu().contiguous()
    if not bool(torch.isfinite(tensor).all()):
        raise CATConfigurationError("federated payload contains non-finite FP32 values")
    return tensor


def _as_uint32_index_cpu(value: Any) -> torch.Tensor:
    """Implement the as uint32 index cpu operation for the supplied inputs."""
    tensor = torch.as_tensor(value, dtype=torch.int64).detach().reshape(-1).cpu().contiguous()
    if tensor.numel() and (int(tensor.min()) < 0 or int(tensor.max()) >= 2**32):
        raise CATConfigurationError("federated index is outside uint32")
    return tensor


def _as_uint64_cpu(value: Any) -> torch.Tensor:
    # PyTorch has no complete uint64 arithmetic surface.  Validate through
    # Python integers, then create a NumPy-backed little-endian byte view.
    """Implement the as uint64 cpu operation for the supplied inputs."""
    if isinstance(value, torch.Tensor):
        raw = value.detach().reshape(-1).cpu().tolist()
    elif isinstance(value, int):
        raw = [value]
    else:
        raw = list(value)
    validated = [_uint(item, 64, "state uint64") for item in raw]
    return torch.from_numpy(np.asarray(validated, dtype=np.uint64).copy())


def _uint(value: int, width: int, field: str) -> int:
    """Implement the uint operation for the supplied inputs."""
    if type(value) is not int:
        raise CATConfigurationError(f"{field} must be an integer")
    integer = int(value)
    if integer < 0 or integer >= 2**width:
        raise CATConfigurationError(f"{field} is outside uint{width}")
    return integer


def _apply_flat_stream(parameters: torch.Tensor, indices: Any, values: Any, *, learning_rate: float) -> None:
    """Apply flat stream to the supplied state."""
    index = torch.as_tensor(indices, dtype=torch.int64).reshape(-1)
    update = torch.as_tensor(values, dtype=torch.float32).reshape(-1)
    if index.numel() != update.numel():
        raise CATConfigurationError("federated replay stream length mismatch")
    if index.numel() and (
        int(index.min()) < 0 or int(index.max()) >= parameters.numel()
    ):
        raise CATConfigurationError("federated replay index is outside the parameter vector")
    parameters.index_add_(0, index, update, alpha=-float(learning_rate))


__all__ = [
    "FEDERATED_BARRIER_STEPS",
    "FEDERATED_MESSAGE_HEADER_BYTES",
    "FederatedBarrier",
    "FederatedBatch",
    "FederatedClientPartition",
    "FederatedReplayMessage",
    "FederatedStateTensor",
    "FederatedUpdatePayload",
    "build_federated_partitions",
    "build_federated_workload",
    "federated_barriers",
    "reconstruct_global_update",
    "serialize_payload",
    "serialize_update_components",
]
