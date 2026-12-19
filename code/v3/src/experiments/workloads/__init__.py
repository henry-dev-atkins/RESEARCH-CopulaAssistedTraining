"""Family-owned models, data, exact acquisition, and evaluation bodies."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any

from cat.common import derive_seed
from ..outputs import (
    checkpoint_metric_rows_from_snapshot_evidence,
    scientific_snapshot_writer,
)

import torch
from torch import nn


def seed_process(config: Any) -> None:
    """Seed a validation worker through the workload package boundary."""

    from ._reference import seed_process as _seed_process

    _seed_process(config)


def optimizer_options(config: Any) -> Any:
    """Resolve workload-owned optimiser options through the workload boundary."""

    from ._reference import optimizer_options as _optimizer_options

    return _optimizer_options(config)


def planned_steps(config: Any, train_loader: Any) -> int:
    """Resolve the workload-owned planned horizon through its package boundary."""

    from ._reference import planned_steps as _planned_steps

    return _planned_steps(config, train_loader)


def _empty_after_training_range(**_: Any) -> Mapping[str, Any]:
    """Return no post-range workload metrics by default."""

    return {}


VISION_EPOCH_PROTOCOLS = frozenset({
    "mnist_linear", "mnist_mlp", "mnist_convnet", "fashion_linear",
    "fashion_mlp", "fashion_convnet", "cifar10_resnet18",
    "cifar10_kd", "cifar10_loss_sampling", "student_mnist49",
})


def is_vision_epoch_config(config: Any) -> bool:
    """Identify vision trajectories with per-epoch checkpoints."""
    protocol = getattr(getattr(config, "use_case", None), "protocol_id", None)
    return protocol in VISION_EPOCH_PROTOCOLS


def vision_planned_steps(config: Any, steps_per_epoch: int) -> int:
    """Resolve the configured horizon from a positive epoch length."""

    epochs = int(config.training.epochs)
    maximum = int(config.training.max_steps)
    if steps_per_epoch <= 0 or epochs <= 0 or maximum < 0:
        raise ValueError("vision epoch length and epochs must be positive and max_steps non-negative")
    horizon = steps_per_epoch * epochs
    return min(maximum, horizon) if maximum > 0 else horizon


def vision_config_steps_per_epoch(config: Any) -> int:
    """Calculate the epoch length from the resolved vision data contract."""

    protocol = config.use_case.protocol_id
    if not is_vision_epoch_config(config):
        raise ValueError("vision epoch length requires an ordinary vision protocol")
    canonical = 50000 if protocol in {"cifar10_resnet18", "cifar10_kd", "cifar10_loss_sampling"} else 60000
    subset = config.data.subset
    examples = canonical if subset is None else subset.train_examples
    batch_size = config.data.batch_size
    if type(examples) is not int or not 1 <= examples <= canonical:
        raise ValueError("vision train example count is invalid")
    if protocol == "cifar10_loss_sampling" and config.protocol.values["sampler"] == "loss_prioritised":
        examples = config.protocol.values["draws_per_epoch"]
        if type(examples) is not int or examples <= 0:
            raise ValueError("vision draws per epoch must be positive")
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("vision batch size must be positive")
    return (examples + batch_size - 1) // batch_size


def epoch_checkpoint_schedule(
    *,
    steps_per_epoch: int,
    epochs: int,
) -> dict[int, str]:
    """Build strict epoch checkpoint steps for a full ordinary trajectory.

    Args:
        steps_per_epoch: Positive optimiser-step count in one epoch.
        epochs: Positive epoch count in the full trajectory.

    Returns:
        Mapping from completed global step to stable epoch checkpoint ID.
    """

    steps = int(steps_per_epoch)
    epoch_count = int(epochs)
    if steps <= 0:
        raise ValueError("steps_per_epoch must be positive")
    if epoch_count <= 0:
        raise ValueError("epochs must be positive")
    return {
        steps * epoch: f"epoch_{epoch}"
        for epoch in range(1, epoch_count + 1)
    }




@dataclass(frozen=True)
class LowRankMemoryMetadata:
    """Represent LowRankMemoryMetadata state and behaviour."""
    protocol_id: str
    model_id: str
    parameter_count: int
    dtype_bytes: int
    metadata_source: str


def lowrank_memory_metadata_record(
    config: Any,
    *,
    parameter_count: int,
    metadata_source: str,
) -> LowRankMemoryMetadata:
    """Return the lowrank memory metadata record result for the supplied inputs."""
    model = getattr(config, "model", None)
    return LowRankMemoryMetadata(
        protocol_id=config.use_case.protocol_id,
        model_id=str(model.name if model is not None else config.use_case.name),
        parameter_count=int(parameter_count),
        dtype_bytes=4,
        metadata_source=metadata_source,
    )


def lowrank_memory_metadata_for_config(config: Any) -> LowRankMemoryMetadata:
    """Return the lowrank memory metadata for config result for the supplied inputs."""
    protocol_id = config.use_case.protocol_id
    if protocol_id in {
        "mnist_linear",
        "heldout_linear_mnist",
        "student_mnist49",
        "mnist_mlp",
        "mnist_convnet",
    }:
        from .mnist import lowrank_memory_metadata

        return lowrank_memory_metadata(config)
    if protocol_id in {"fashion_linear", "fashion_mlp", "fashion_convnet"}:
        from .fashion_mnist import lowrank_memory_metadata

        return lowrank_memory_metadata(config)
    if protocol_id in {"cifar10_resnet18", "cifar10_kd", "cifar10_loss_sampling"}:
        from .cifar10 import lowrank_memory_metadata

        return lowrank_memory_metadata(config)
    if protocol_id == "movielens_dlrm":
        from .movielens import lowrank_memory_metadata

        return lowrank_memory_metadata(config)
    if protocol_id in {"transformer_wikitext2", "moe_wikitext2"}:
        from .wikitext2 import lowrank_memory_metadata

        return lowrank_memory_metadata(config)
    if protocol_id in {"bert_glue_full", "bert_glue_houlsby_peft"}:
        from .glue import lowrank_memory_metadata

        return lowrank_memory_metadata(config)
    if protocol_id == "federated_cifar10_resnet18":
        from .federated import lowrank_memory_metadata

        return lowrank_memory_metadata(config)
    if protocol_id in {
        "twomoons_vqc252",
        "synthetic_binary_vqc120",
        "quantum_vqc_vine_252",
    }:
        from .quantum import lowrank_memory_metadata

        return lowrank_memory_metadata(config)
    if protocol_id in {
        "synthetic_gradient_variance",
        "synthetic_gradient_quadratic",
        "synthetic_gradient_toeplitz",
        "synthetic_heavy_tail_copula",
        "vine_d8_synthetic",
        "graph_closed_16expert",
    }:
        from .synthetic import lowrank_memory_metadata

        return lowrank_memory_metadata(config)
    from cat.common import CATConfigurationError

    raise CATConfigurationError("LowRank memory preflight requires workload memory metadata")


def _noop_completed_cat_step(*, step: int, recorder: Any) -> None:
    """Provide the fixed no-op CAT evidence operation for non-protocol workloads."""

    del step, recorder


@dataclass
class Workload:
    """Setup-bound bodies and metadata consumed by the sole training loop."""

    model: nn.Module
    train_loader: Iterable[Any]
    evaluation_loader: Iterable[Any] | None
    data_to_device: Callable[..., Any]
    forward: Callable[..., Any]
    loss: Callable[..., Any]
    acquire_exact: Callable[..., Any]
    prepare_optimizer_state: Callable[..., None]
    apply_update: Callable[..., _StepResult]
    evaluator: Callable[..., Mapping[str, float]] | None
    completed_work_counts: Callable[[Any], tuple[int, int]] | None = None
    record_completed_cat_step: Callable[..., None] | None = _noop_completed_cat_step
    bind_recorder: Callable[[Any], None] | None = None
    cat_step_for_batch: Callable[[Any], Any] | None = None
    cat_recorder_for_batch: Callable[[Any], Any] | None = None
    federated_evidence: Callable[[], Mapping[str, Any]] | None = None
    federated_execution_report: Callable[[], Mapping[str, Any]] | None = None
    federated_snapshot_confirm: Callable[[], None] | None = None
    federated_snapshot_rollback: Callable[[], None] | None = None
    cat_step: Any | None = None
    cat_recorder: Any | None = None
    native_control: Any | None = None
    optimiser: Any | None = None
    evaluate_after_training_range: Callable[..., Mapping[str, Any]] = _empty_after_training_range
    additional_artifacts: tuple[str, ...] = ()
    step_flops: Callable[..., Any] | None = None
    snapshot_after_steps: Mapping[int, Any] = field(default_factory=dict)
    snapshot_writer: Callable[..., Any] | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    _geometry: Any | None = None
    _model_provenance: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        """Resolve the optional construction input to one callable loop contract."""

        if self.record_completed_cat_step is None:
            self.record_completed_cat_step = _noop_completed_cat_step


@dataclass(frozen=True)
class _StepResult:
    """Private completed-update result passed to deferred measurement."""

    successful_commit: bool
    flop_facts: Mapping[str, Any] | None = None


def _completed_update_result(applier: Any) -> _StepResult:
    """Build one result after a sparse update has committed successfully."""

    facts = getattr(applier, "_completed_operation_facts", None)
    if not callable(facts):
        raise RuntimeError("completed CAT update does not expose private operation facts")
    return _StepResult(
        successful_commit=True,
        flop_facts=facts(),
    )


def _empty_update_result() -> _StepResult:
    """Build a result for a dense or CAT-disabled completed update."""

    return _StepResult(successful_commit=True)


class _NativeStepSeededDropout(torch.autograd.Function):
    """Autograd bridge for setup-owned native dropout buffers.

    Args:
        input_value: CUDA activation tensor for one dropout site.
        probability: Drop probability in the half-open interval [0, 1).
        seed: Derived per-step Philox seed.
        element_count_device: INT64 CUDA scalar with the active element count.
        fatal_status_device: INT32 CUDA scalar shared with the route status latch.
        mask_buffer: Setup-owned byte mask view with input shape.
        output_out: Setup-owned forward output view with input shape.
        backward_buffer: Setup-owned backward output view with input shape.

    Returns:
        The native dropout output alias in ``output_out``.
    """

    @staticmethod
    def forward(
        ctx: Any,
        input_value: torch.Tensor,
        probability: float,
        seed: int,
        element_count_device: torch.Tensor,
        fatal_status_device: torch.Tensor,
        mask_buffer: torch.Tensor,
        output_out: torch.Tensor,
        backward_buffer: torch.Tensor,
    ) -> torch.Tensor:
        """Write the forward mask and output with the registered CAT operation."""

        with torch.autocast(device_type="cuda", enabled=False):
            torch.ops.CAT.seeded_dropout_out(
                input_value,
                float(probability),
                int(seed),
                element_count_device,
                fatal_status_device,
                mask_buffer,
                output_out,
            )
        ctx.probability = float(probability)
        ctx.save_for_backward(mask_buffer, backward_buffer, element_count_device, fatal_status_device)
        return output_out

    @staticmethod
    def backward(
        ctx: Any,
        gradient: torch.Tensor,
    ) -> tuple[torch.Tensor, None, None, None, None, None, None, None]:
        """Write the input gradient with the saved mask and native backward op."""

        saved_mask, backward_out, element_count_device, fatal_status_device = ctx.saved_tensors
        gradient = gradient.contiguous()
        with torch.autocast(device_type="cuda", enabled=False):
            torch.ops.CAT.seeded_dropout_backward_out(
                gradient,
                saved_mask,
                float(ctx.probability),
                element_count_device,
                fatal_status_device,
                backward_out,
            )
        return backward_out, None, None, None, None, None, None, None


class StepSeededDropout(nn.Module):
    """One counter-seeded dropout site with explicit call-time inputs."""

    def __init__(
        self,
        probability: float,
        root_seed: int,
        stable_module_id: int,
        maximum_shape: tuple[int, ...],
    ) -> None:
        """Initialise the StepSeededDropout from the supplied arguments."""
        super().__init__()
        self.probability = probability
        self.root_seed = root_seed
        self.stable_module_id = stable_module_id
        self.maximum_shape = maximum_shape
        maximum_elements = 1
        for dimension in maximum_shape:
            maximum_elements *= int(dimension)
        if maximum_elements <= 0:
            raise ValueError("dropout maximum_shape must contain at least one element")
        self.register_buffer(
            "mask_buffer",
            torch.empty(maximum_elements, dtype=torch.uint8),
            persistent=False,
        )
        self.register_buffer(
            "output_buffer",
            torch.empty(maximum_elements, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "backward_buffer",
            torch.empty(maximum_elements, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "output_buffer_fp16",
            torch.empty(maximum_elements, dtype=torch.float16),
            persistent=False,
        )
        self.register_buffer(
            "backward_buffer_fp16",
            torch.empty(maximum_elements, dtype=torch.float16),
            persistent=False,
        )
        self.register_buffer(
            "element_count_device",
            torch.zeros((), dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "fatal_status_device",
            torch.zeros((), dtype=torch.int32),
            persistent=False,
        )
        self._saved_mask: torch.Tensor | None = None

    def _apply(self, fn: Any) -> Any:
        """Apply module moves while preserving fixed dropout buffer dtypes."""

        result = super()._apply(fn)
        self.output_buffer = self.output_buffer.to(dtype=torch.float32)
        self.backward_buffer = self.backward_buffer.to(dtype=torch.float32)
        self.output_buffer_fp16 = self.output_buffer_fp16.to(dtype=torch.float16)
        self.backward_buffer_fp16 = self.backward_buffer_fp16.to(dtype=torch.float16)
        return result

    def forward(self, value: torch.Tensor, *, global_step: int) -> torch.Tensor:
        """Apply one setup-owned mask using the explicit training step and count."""

        if not self.training or self.probability == 0.0:
            return value
        if not value.is_cuda:
            self._mark_fatal()
            raise RuntimeError("step-seeded dropout requires CUDA input")
        native_forward = self._native_op("seeded_dropout_out")
        native_backward = self._native_op("seeded_dropout_backward_out")
        if native_forward is None or native_backward is None:
            self._mark_fatal()
            raise RuntimeError("step-seeded dropout requires native CAT dropout support")
        if value.dtype not in {torch.float16, torch.float32}:
            self._mark_fatal()
            raise RuntimeError("dropout input dtype must be float16 or float32")
        if value.device != self.mask_buffer.device:
            self._mark_fatal()
            raise RuntimeError("dropout input device must match setup-owned buffers")
        value_shape = tuple(int(dimension) for dimension in value.shape)
        if len(value_shape) > len(self.maximum_shape) or any(
            actual > maximum
            for actual, maximum in zip(value_shape, self.maximum_shape, strict=False)
        ):
            self._mark_fatal()
            raise RuntimeError("dropout input shape exceeds declared maximum_shape")
        elements = int(value.numel())
        self.element_count_device.fill_(elements)
        step_seed = self._step_seed(int(global_step))
        mask = self.mask_buffer.narrow(0, 0, elements).view(value_shape)
        output_store = self.output_buffer_fp16 if value.dtype == torch.float16 else self.output_buffer
        backward_store = self.backward_buffer_fp16 if value.dtype == torch.float16 else self.backward_buffer
        output_buffer = output_store.narrow(0, 0, elements).view(value_shape)
        backward = backward_store.narrow(0, 0, elements).view(value_shape)
        output = _NativeStepSeededDropout.apply(
            value,
            float(self.probability),
            int(step_seed),
            self.element_count_device,
            self.fatal_status_device,
            mask,
            output_buffer,
            backward,
        )
        self._saved_mask = mask
        return output

    def backward_out(self, gradient: torch.Tensor) -> torch.Tensor:
        """Reuse the saved mask in an explicit native-style backward call.

        Dense/tensor autograd records consumption through the output hook installed
        by :meth:`forward`; native selected-gradient bodies may call this method
        directly instead. A logical draw may be consumed by exactly one path.
        """

        if self._saved_mask is None:
            raise RuntimeError("dropout backward_out called without a saved forward mask")
        native_op = self._native_op("seeded_dropout_backward_out")
        if not gradient.is_cuda or native_op is None:
            self._mark_fatal()
            raise RuntimeError("step-seeded dropout requires native CAT dropout support")
        if gradient.dtype not in {torch.float16, torch.float32}:
            self._mark_fatal()
            raise RuntimeError("dropout gradient dtype must be float16 or float32")
        if gradient.device != self.mask_buffer.device:
            self._mark_fatal()
            raise RuntimeError("dropout gradient device must match setup-owned buffers")
        if not gradient.is_contiguous():
            self._mark_fatal()
            raise RuntimeError("dropout gradient must be contiguous")
        backward_store = self.backward_buffer_fp16 if gradient.dtype == torch.float16 else self.backward_buffer
        result = backward_store.narrow(0, 0, int(gradient.numel())).view(tuple(gradient.shape))
        native_op(
            gradient,
            self._saved_mask,
            float(self.probability),
            self.element_count_device,
            self.fatal_status_device,
            result,
        )
        return result

    def _step_seed(self, global_step: int) -> int:
        """Implement the step seed operation for the supplied inputs."""
        return derive_seed(
            int(self.root_seed),
            "dropout",
            int(global_step),
            int(self.stable_module_id),
            0,
        )

    def _mark_fatal(self) -> None:
        """Implement the mark fatal operation for the supplied inputs."""
        if self.fatal_status_device is not None:
            one = torch.ones_like(self.fatal_status_device)
            self.fatal_status_device.copy_(
                torch.where(self.fatal_status_device == 0, one, self.fatal_status_device)
            )

    def _native_op(self, name: str) -> Any | None:
        """Return a registered CAT dropout operation when it is callable."""

        namespace = getattr(torch.ops, "CAT", None)
        operation = getattr(namespace, name, None) if namespace is not None else None
        return operation if callable(operation) else None


__all__ = [
    "LowRankMemoryMetadata",
    "StepSeededDropout",
    "Workload",
    "checkpoint_metric_rows_from_snapshot_evidence",
    "epoch_checkpoint_schedule",
    "lowrank_memory_metadata_for_config",
    "lowrank_memory_metadata_record",
    "scientific_snapshot_writer",
]
