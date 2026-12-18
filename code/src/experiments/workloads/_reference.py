"""Shared, explicitly diagnostic Torch reference mechanics for workload families.

These helpers are deliberately not native sparse-system implementations.  They
provide one truthful tensor reference route: ordinary autograd produces an FP32
capacity-d exact source, CAT packs the selected values, and a parameter-local
indexed optimiser applies exact and estimated streams without concatenating a
completed dense update vector.  Static support must label users of this module
``diagnostic`` rather than claim-bearing.
"""

from __future__ import annotations

import math
import os
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any

from cat import (
    CATOptions,
    DistributionOptions,
    EstimatorOptions,
    SelectorOptions,
    StepRecorder,
    build_cat_step,
)
from cat.options import (
    ConstantSchedule,
    CosineSchedule,
    EpochWarmupCosineSchedule,
    FractionWarmupLinearSchedule,
    HistoryOptions,
    LowRankOptions,
    OptimizerOptions,
    PSDOptions,
    StudentDistributionOptions,
    StudentEstimatorOptions,
    VineDistributionOptions,
    VineEstimatorOptions,
)
from cat.common import (
    CATConfigurationError,
    derive_seed,
)
from cat import coordinates as _coordinates
from cat.coordinates import capture_parameter_bindings, validate_parameter_bindings

_overlap = _coordinates._overlap
_physical_intervals = _coordinates._physical_intervals
_same_physical_view = _coordinates._same_physical_view
_same_view = _coordinates._same_view
from cat.index_domain import compact_domain, domains_partition
from cat.optimisers.adamw import AdamWOptimiser
from cat.optimisers.base import SparseUpdateApplier
from experiments.training import build_optimiser
from cat.optimisers.schedule import resolve_learning_rate

from cat.optimisers.conditional_adam import ConditionalAdamOptimiser
from cat.optimisers.sgd import SGDOptimiser

from . import nn, torch


def _model_dimensions(model: nn.Module) -> list[dict[str, Any]]:
    """Describe dimensions exposed by registered model components."""
    fields = ("in_features", "out_features", "in_channels", "out_channels",
              "num_embeddings", "embedding_dim")
    dimensions = []
    for name, module in model.named_modules():
        values = {field: int(getattr(module, field)) for field in fields if hasattr(module, field)}
        parameter_shapes = {
            parameter_name: list(parameter.shape)
            for parameter_name, parameter in module.named_parameters(recurse=False)
        }
        if parameter_shapes:
            values["parameter_shapes"] = parameter_shapes
        if values:
            dimensions.append({"name": name, "class": type(module).__qualname__, **values})
    return dimensions


def _model_parameter_provenance(
    model: nn.Module,
    owned_parameters: Sequence[tuple[str, torch.nn.Parameter]],
) -> list[dict[str, Any]]:
    """Describe registered trainable views in the executing owner's order."""
    if not isinstance(model, nn.Module):
        raise ValueError("model provenance requires a model")
    views: list[tuple[str, torch.nn.Parameter, list[tuple[int, int]]]] = []
    records: list[dict[str, Any]] = []
    retained: list[tuple[str, torch.nn.Parameter]] = []
    cursor = 0
    for name, parameter in model.named_parameters(remove_duplicate=False):
        storage, intervals = _physical_intervals(parameter)
        alias_index = None
        for index, (_, previous, previous_intervals) in enumerate(views):
            if previous.device != parameter.device or previous.untyped_storage().data_ptr() != storage:
                continue
            if _same_physical_view(parameter, previous):
                if not _same_view(parameter, previous):
                    raise ValueError("model provenance aliases have conflicting frozen state")
                alias_index = index
                break
            if _overlap(intervals, previous_intervals):
                raise ValueError("model provenance contains overlapping parameter views")
        if alias_index is not None:
            canonical, previous, _ = views[alias_index]
            if previous.requires_grad:
                next(record for record in records if record["name"] == canonical)["aliases"].append(name)
            continue
        views.append((name, parameter, intervals))
        if not parameter.requires_grad:
            continue
        end = cursor + parameter.numel()
        records.append({
            "name": name,
            "shape": list(parameter.shape),
            "dtype": str(parameter.dtype),
            "offset_start": cursor,
            "offset_end": end,
            "aliases": [],
        })
        retained.append((name, parameter))
        cursor = end
    if not retained or len(retained) != len(owned_parameters):
        raise ValueError("model provenance owner has missing or duplicate parameters")
    for (name, parameter), (owned_name, owned_parameter) in zip(retained, owned_parameters, strict=True):
        if name != owned_name or not _same_view(parameter, owned_parameter):
            raise ValueError("model provenance owner parameter order or view disagrees")
    return records


def _model_policy_groups(
    policies: Sequence[tuple[str, bool, float, float]], common: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Group ordered parameters by their actual update policy."""
    groups: list[dict[str, Any]] = []
    by_policy: dict[tuple[bool, float, float], dict[str, Any]] = {}
    for name, member, exact, estimated in policies:
        key = (member, exact, estimated)
        group = by_policy.get(key)
        if group is None:
            group = {**common, "members": [], "decay_member": member,
                     "exact_decay": exact, "estimated_decay": estimated}
            by_policy[key] = group
            groups.append(group)
        group["members"].append(name)
    return groups


def _model_applier_provenance(model: nn.Module, owner: SparseUpdateApplier) -> dict[str, Any]:
    """Describe the ordered parameters and effective policies of an applier."""
    if not isinstance(owner, SparseUpdateApplier):
        raise ValueError("model provenance requires an executing applier")
    spans = owner.parameter_records
    parameters = _model_parameter_provenance(
        model, tuple((span.name, span.parameter) for span in spans)
    )
    membership = owner.decay_parameter_membership
    if len(membership) != len(spans):
        raise ValueError("model provenance owner membership disagrees with parameters")
    policies = []
    scope = str(owner.optimizer_cfg["weight_decay_scope"])
    rule = str(owner._typed_optimizer_options.rule)
    mode = str(owner.optimizer_cfg["weight_decay_mode"])
    for index, (span, parameter, member) in enumerate(zip(spans, parameters, membership, strict=True)):
        if span.flat_start != parameter["offset_start"] or span.flat_stop != parameter["offset_end"]:
            raise ValueError("model provenance owner offsets disagree with parameters")
        if type(member) is not bool:
            raise ValueError("model provenance owner membership must be boolean")
        exact = float(owner._decay_coefficient(index, "exact"))
        estimated = float(owner._decay_coefficient(index, "estimated"))
        policies.append((span.name, member, exact, estimated))
    groups = _model_policy_groups(policies, {
        "rule": rule, "scope": scope, "mode": mode,
        "learning_rate": float(owner._typed_optimizer_options.learning_rate),
        "momentum": owner._typed_optimizer_options.momentum,
        "beta1": owner._typed_optimizer_options.beta1,
        "beta2": owner._typed_optimizer_options.beta2,
        "eps": owner._typed_optimizer_options.eps,
    })
    return {"class": type(model).__qualname__, "dimensions": _model_dimensions(model),
            "parameters": parameters, "groups": groups}


def _model_reference_provenance(model: nn.Module, owner: Any) -> dict[str, Any]:
    """Describe the executing reference optimiser and its actual spans."""
    if not isinstance(owner, ReferenceOptimiser) or owner.model is not model:
        raise ValueError("model provenance requires the model's reference owner")
    spans = owner.spans
    parameters = _model_parameter_provenance(
        model, tuple((span.name, span.parameter) for span in spans)
    )
    if len(owner.decay_membership) != len(spans):
        raise ValueError("model provenance owner membership disagrees with parameters")
    policies = []
    for index, (span, parameter, member) in enumerate(
        zip(spans, parameters, owner.decay_membership, strict=True)
    ):
        if span.start != parameter["offset_start"] or span.stop != parameter["offset_end"]:
            raise ValueError("model provenance owner offsets disagree with parameters")
        if type(member) is not bool:
            raise ValueError("model provenance owner membership must be boolean")
        exact = float(owner._decay_coefficient(index, "exact"))
        estimated = float(owner._decay_coefficient(index, "estimated"))
        policies.append((span.name, member, exact, estimated))
    groups = _model_policy_groups(policies, {
        "rule": owner.rule, "scope": str(owner.optimizer.weight_decay_scope),
        "mode": str(owner.optimizer.weight_decay_mode),
        "learning_rate": float(owner.optimizer_options.learning_rate),
        "momentum": owner.momentum_coefficient if owner.rule == "momentum" else None,
        "beta1": owner.beta1 if owner.rule in {"adamw", "conditional_adam"} else None,
        "beta2": owner.beta2 if owner.rule in {"adamw", "conditional_adam"} else None,
        "eps": owner.eps if owner.rule in {"adamw", "conditional_adam"} else None,
    })
    return {"class": type(model).__qualname__, "dimensions": _model_dimensions(model),
            "parameters": parameters, "groups": groups}


def _sgd_closure_provenance(
    model: nn.Module, owned_parameters: Sequence[tuple[str, torch.nn.Parameter]],
    learning_rate: float, geometry: Any | None = None,
) -> dict[str, Any]:
    """Describe a direct SGD closure bound to its ordered parameter views."""
    parameters = _model_parameter_provenance(model, owned_parameters)
    if geometry is not None:
        entries = tuple(entry for entry in geometry.entries if entry.requires_grad)
        if len(entries) != len(parameters):
            raise ValueError("model provenance closure geometry disagrees with parameters")
        for entry, parameter in zip(entries, parameters, strict=True):
            if (entry.name != parameter["name"] or entry.offset_start != parameter["offset_start"]
                    or entry.offset_end != parameter["offset_end"]):
                raise ValueError("model provenance closure geometry order or offsets disagree")
    group = {"members": [parameter["name"] for parameter in parameters],
             "rule": "sgd", "scope": "none", "mode": "none",
             "learning_rate": float(learning_rate), "exact_decay": 0.0, "estimated_decay": 0.0}
    return {"class": type(model).__qualname__, "dimensions": _model_dimensions(model),
            "parameters": parameters, "groups": [group]}


def _sgd_geometry_provenance(model: nn.Module, geometry: Any, learning_rate: float) -> dict[str, Any]:
    """Describe direct SGD using the geometry bound by its update closure."""
    named = dict(model.named_parameters(remove_duplicate=False))
    parameters = tuple((entry.name, named[entry.name]) for entry in geometry.entries if entry.requires_grad)
    return _sgd_closure_provenance(model, parameters, learning_rate, geometry)


def _model_pinned_provenance(
    model: nn.Module, owner: torch.optim.Optimizer, spans: Sequence[Any],
    options: OptimizerOptions, membership: Sequence[bool],
) -> dict[str, Any]:
    """Describe the actual pinned optimiser and its bound update operands."""
    if not isinstance(owner, torch.optim.Optimizer):
        raise ValueError("model provenance requires the pinned optimiser")
    parameters = _model_parameter_provenance(model, tuple((span.name, span.parameter) for span in spans))
    if len(membership) != len(spans) or tuple(owner.cat_parameter_names) != tuple(span.name for span in spans):
        raise ValueError("model provenance pinned owner order or membership disagrees")
    by_identity = {id(span.parameter): (span, parameter, member)
                   for span, parameter, member in zip(spans, parameters, membership, strict=True)}
    groups = []
    seen: set[int] = set()
    for actual in owner.param_groups:
        members = []
        actual_membership = []
        for tensor in actual["params"]:
            identity = id(tensor)
            if identity not in by_identity or identity in seen:
                raise ValueError("model provenance pinned owner has unknown or duplicate parameters")
            seen.add(identity)
            span, parameter, member = by_identity[identity]
            if span.start != parameter["offset_start"] or span.stop != parameter["offset_end"]:
                raise ValueError("model provenance pinned owner offsets disagree")
            members.append(span.name)
            actual_membership.append(bool(member))
        expected_decay = float(options.weight_decay) if any(actual_membership) else 0.0
        actual_decay = float(actual["weight_decay"])
        if options.weight_decay_mode == "decoupled" and actual_decay != expected_decay:
            raise ValueError("model provenance pinned owner decay disagrees")
        if options.weight_decay_mode != "decoupled" and actual_decay != 0.0:
            raise ValueError("model provenance pinned owner has unexpected optimiser decay")
        groups.append({"members": members, "membership": actual_membership,
                       "rule": str(options.rule), "scope": str(options.weight_decay_scope),
                       "mode": str(options.weight_decay_mode), "learning_rate": float(actual["lr"]),
                       "exact_decay": expected_decay,
                       "estimated_decay": 0.0 if options.weight_decay_scope == "active_only" else expected_decay,
                       "momentum": actual.get("momentum"), "betas": actual.get("betas"),
                       "eps": actual.get("eps")})
    if len(seen) != len(spans):
        raise ValueError("model provenance pinned owner is missing parameters")
    return {"class": type(model).__qualname__, "dimensions": _model_dimensions(model),
            "parameters": parameters, "groups": groups}


@dataclass(frozen=True, slots=True)
class _NaturalUnit:
    """Diagnostic reference description of one natural coordinate unit."""

    unit_id: str
    family: str
    flat_start: int
    flat_stop: int
    flat_indices: Sequence[int]
    coordinate_cost: int
    closure_dependencies: tuple[str, ...] = ()
    forced_active: bool = False
    sparsify_enabled: bool = True
    native_capabilities: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class _Geometry:
    """Diagnostic reference geometry without a dependency on CAT internals."""

    parameters: tuple[tuple[str, torch.nn.Parameter], ...] = ()
    entries: tuple[Any, ...] = ()
    units: tuple[Any, ...] = ()
    offsets: tuple[tuple[int, int], ...] = ()
    total: int = 0
    total_coordinates: int = 0
    trainable_indices: Sequence[int] = ()
    forced_indices: Sequence[int] = ()
    candidate_indices: Sequence[int] = ()
    active_indices: torch.Tensor | None = None
    active_count: torch.Tensor | None = None
    dormant_indices: torch.Tensor | None = None
    dormant_count: torch.Tensor | None = None
    exact_values: torch.Tensor | None = None
    metadata: Mapping[str, Any] | None = None
    component_ids: tuple[str, ...] = ()
    component_families: tuple[str, ...] = ()
    component_runs: tuple[tuple[tuple[int, int, int], ...], ...] = ()
    forced_runs: tuple[tuple[int, int, int], ...] = ()
    gradient_model: nn.Module | None = None
    gradient_parameters: tuple[torch.nn.Parameter, ...] = ()
    gradient_offsets: tuple[tuple[int, int], ...] = ()
    parameter_bindings: tuple = ()


@dataclass(frozen=True)
class _ParameterEntry:
    """Stable flat-coordinate metadata for one workload parameter."""

    name: str
    param_id: int
    storage_id: str
    offset_start: int
    offset_end: int
    shape: tuple[int, ...]
    dtype: torch.dtype
    device: torch.device
    requires_grad: bool
    frozen: bool
    cat_managed: bool
    forced_active: bool
    family: str
    parameter_group: str
    aliases: tuple[str, ...] = ()

    @property
    def flat_start(self) -> int:
        """Return the inclusive flat-coordinate start."""

        return self.offset_start

    @property
    def flat_stop(self) -> int:
        """Return the exclusive flat-coordinate stop."""

        return self.offset_end

    @property
    def canonical_name(self) -> str:
        """Return the storage-owner parameter name."""

        return self.name

    @property
    def owner_id(self) -> str:
        """Return the deterministic storage owner ID."""

        return self.storage_id

    @property
    def pack_source_ordinal(self) -> int:
        """Return the stable parameter ordinal."""

        return self.param_id

    @property
    def coordinate_count(self) -> int:
        """Return the parameter's flat coordinate count."""

        return self.offset_end - self.offset_start


_CATUnit = _NaturalUnit


@dataclass(frozen=True)
class NativeFullControlState:
    """Persistent all-active buffers for one CAT-disabled native control.

    This record is intentionally not a CAT lifecycle object.  It owns only the
    counted complete coordinate domain, fatal latches, per-parameter segment
    descriptors and the native guarded optimiser used by ``baseline_cpp``.
    """

    all_indices: torch.Tensor
    all_count_device: torch.Tensor
    fatal_selector_status: torch.Tensor
    fatal_estimator_status: torch.Tensor
    completed_step_device: torch.Tensor
    first_failed_step_device: torch.Tensor
    active_segment_descriptor: torch.Tensor
    dormant_segment_descriptor: torch.Tensor
    optimizer_applier: SparseUpdateApplier
    parameter_bindings: tuple = ()

    def commit(self, step: int) -> None:
        """Enqueue the guarded completion marker on the current stream."""

        torch.ops.CAT.commit_cat_step_out(
            self.fatal_selector_status, self.fatal_estimator_status,
            self.completed_step_device, self.first_failed_step_device, step,
        )

    def report(self) -> dict[str, int | None]:
        """Read device evidence after the caller joins the stream."""

        runtime_error = int(self.fatal_selector_status.item())
        estimator_error = int(self.fatal_estimator_status.item())
        return {
            "completed_global_step": int(self.completed_step_device.item()) + 1,
            "first_failed_step": int(self.first_failed_step_device.item()),
            "runtime_error": runtime_error or None,
            "estimator_error": estimator_error or None,
        }


def _resolve_parameter_bindings(
    model: nn.Module,
    geometry: _Geometry,
    named_parameters: tuple[tuple[str, torch.nn.Parameter], ...] | None = None,
) -> tuple[tuple[str, torch.nn.Parameter], ...]:
    """Resolve map metadata to live model parameters in map order."""

    if named_parameters is None:
        named_parameters = tuple(model.named_parameters(remove_duplicate=False))
    by_name: dict[str, torch.nn.Parameter] = {}
    for name, parameter in named_parameters:
        if name in by_name:
            raise CATConfigurationError(f"Model exposes duplicate parameter name {name!r}.")
        by_name[name] = parameter

    bindings: list[tuple[str, torch.nn.Parameter]] = []
    seen_entries: set[str] = set()
    for entry in geometry.entries:
        if not entry.requires_grad or not entry.cat_managed:
            continue
        if entry.name in seen_entries:
            raise CATConfigurationError(f"Parameter map contains duplicate name {entry.name!r}.")
        seen_entries.add(entry.name)
        parameter = by_name.get(entry.name)
        if parameter is None:
            raise CATConfigurationError(
                f"Parameter map entry {entry.name!r} is missing from the model."
            )
        if tuple(parameter.shape) != tuple(entry.shape):
            raise CATConfigurationError(
                f"Parameter {entry.name!r} shape disagrees with the parameter map."
            )
        if parameter.dtype != entry.dtype:
            raise CATConfigurationError(
                f"Parameter {entry.name!r} dtype disagrees with the parameter map."
            )
        if bool(parameter.requires_grad) != bool(entry.requires_grad):
            raise CATConfigurationError(
                f"Parameter {entry.name!r} requires_grad disagrees with the parameter map."
            )
        bindings.append((entry.name, parameter))
    return tuple(bindings)


def explicit_parameter_group_membership(
    model: nn.Module, named_parameters: tuple[tuple[str, torch.nn.Parameter], ...] | None = None,
) -> tuple[bool, ...]:
    """Return workload-owned decay roles in registration order.

    Roles come from the module that owns each parameter.  Parameter names and
    tensor ranks are deliberately not used to infer optimiser policy.
    """

    roles: dict[int, bool] = {}
    for module in model.modules():
        for local_name, parameter in module._parameters.items():
            if parameter is None or not parameter.requires_grad:
                continue
            if isinstance(module, (nn.Linear, nn.Embedding, nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                if local_name == "weight":
                    role = True
                elif local_name == "bias" and not isinstance(module, nn.Embedding):
                    role = False
                else:
                    raise CATConfigurationError(
                        f"Unknown trainable {type(module).__name__} parameter role {local_name!r}."
                    )
            elif isinstance(module, (nn.LayerNorm, nn.modules.batchnorm._BatchNorm)):
                if local_name not in {"weight", "bias"}:
                    raise CATConfigurationError(
                        f"Unknown trainable LayerNorm parameter role {local_name!r}."
                    )
                role = False
            else:
                raise CATConfigurationError(
                    f"Unknown trainable parameter owner {type(module).__name__!r}."
                )
            key = id(parameter)
            previous = roles.get(key)
            if previous is not None and previous != role:
                raise CATConfigurationError("Tied parameter aliases have conflicting decay roles.")
            roles[key] = role
    membership: list[bool] = []
    if named_parameters is None:
        named_parameters = tuple(model.named_parameters(remove_duplicate=False))
    for _, parameter in named_parameters:
        if parameter.requires_grad and id(parameter) not in roles:
            raise CATConfigurationError("Unknown trainable parameter role.")
        membership.append(bool(roles.get(id(parameter), False)))
    return tuple(membership)


def decay_parameter_projection(
    geometry: _Geometry,
    scope: str,
) -> tuple[tuple[bool, ...], tuple[tuple[str, float], ...]]:
    """Return positional decay flags and ordered parameter-group records."""

    membership = project_decay_parameter_membership(geometry, scope)
    entries = tuple(entry for entry in geometry.entries if entry.requires_grad and entry.cat_managed)
    return membership, tuple(
        (str(getattr(entry, "name", index)), 1.0 if value else 0.0)
        for index, (entry, value) in enumerate(zip(entries, membership, strict=True))
    )


def project_decay_parameter_membership(
    geometry: _Geometry,
    scope: str,
) -> tuple[bool, ...]:
    """Project explicit map groups into the optimiser's positional order."""

    entries = tuple(entry for entry in geometry.entries if entry.requires_grad and entry.cat_managed)
    if scope == "none":
        return tuple(False for _ in entries)
    if scope == "all_trainable":
        if not entries:
            raise CATConfigurationError("all_trainable requires at least one managed parameter.")
        return tuple(True for _ in entries)
    if scope in {"active_only", "exact_plus_estimated_stream"}:
        return tuple(True for _ in entries)
    if scope == "declared_parameter_group":
        membership: list[bool] = []
        for entry in entries:
            if entry.parameter_group not in {"decay", "no_decay"}:
                raise CATConfigurationError(
                    "declared_parameter_group requires an explicit parameter_group for every managed parameter."
                )
            membership.append(entry.parameter_group == "decay")
        if not any(membership):
            raise CATConfigurationError(
                "declared_parameter_group is empty. Declare at least one decay parameter."
            )
        if all(membership):
            raise CATConfigurationError(
                "declared_parameter_group covers every managed parameter. Use all_trainable."
            )
        return tuple(membership)
    raise CATConfigurationError(f"Unsupported weight_decay_scope={scope!r}.")


def full_active_segment_descriptor(
    geometry: _Geometry, *, device: str | torch.device
) -> torch.Tensor:
    """Return the exact counted [offset,count] row for every parameter span."""

    rows: list[tuple[int, int]] = []
    offset = 0
    for entry in geometry.entries:
        start = int(entry.offset_start)
        stop = int(entry.offset_end)
        if start != offset or stop < start:
            raise CATConfigurationError(
                "Native full-control parameter spans must be contiguous and ordered."
            )
        rows.append((offset, stop - start))
        offset = stop
    if offset != int(geometry.total_coordinates):
        raise CATConfigurationError(
            "Native full-control descriptor must cover the complete parameter domain."
        )
    return torch.tensor(rows, dtype=torch.int64, device=device)


def build_native_optimizer_applier(
    config: Any,
    model: nn.Module,
    geometry: _Geometry,
    *,
    fatal_selector_status: torch.Tensor,
    fatal_estimator_status: torch.Tensor,
) -> SparseUpdateApplier:
    """Construct the one guarded optimiser family declared by the protocol."""

    named_parameters = _resolve_parameter_bindings(model, geometry)
    if not named_parameters:
        raise CATConfigurationError("Native optimiser requires trainable parameters.")
    rule = str(config.training.update_rule)
    applier_type: type[SparseUpdateApplier]
    if rule in {"sgd", "momentum"}:
        applier_type = SGDOptimiser
    elif rule == "adamw":
        applier_type = AdamWOptimiser
    elif rule == "conditional_adam":
        applier_type = ConditionalAdamOptimiser
    else:
        raise CATConfigurationError(f"Unsupported native update_rule={rule!r}.")
    decay_membership, parameter_group_records = decay_parameter_projection(
        geometry, config.optimizer.weight_decay_scope
    )
    applier = applier_type(
        named_parameters,
        config.training,
        optimizer_options(config),
        geometry,
        decay_parameter_membership=decay_membership,
        parameter_group_records=parameter_group_records,
        fatal_selector_status=fatal_selector_status,
        fatal_estimator_status=fatal_estimator_status,
    )
    return applier


def build_native_full_control_state(
    config: Any,
    model: nn.Module,
    geometry: _Geometry,
    *,
    device: str | torch.device = "cuda",
) -> NativeFullControlState:
    """Allocate one CAT-disabled all-active native optimiser transaction state."""

    if geometry.gradient_model is not model:
        raise CATConfigurationError("Native full-control parameter binding belongs to a different model.")
    validate_parameter_bindings(geometry.parameter_bindings)
    fatal_selector = torch.zeros((), dtype=torch.int32, device=device)
    fatal_estimator = torch.zeros((), dtype=torch.int32, device=device)
    applier = build_native_optimizer_applier(
        config,
        model,
        geometry,
        fatal_selector_status=fatal_selector,
        fatal_estimator_status=fatal_estimator,
    )
    all_indices = torch.arange(
        int(geometry.total_coordinates), dtype=torch.int64, device=device
    )
    return NativeFullControlState(
        all_indices=all_indices,
        all_count_device=torch.tensor(
            int(geometry.total_coordinates), dtype=torch.int64, device=device
        ),
        fatal_selector_status=fatal_selector,
        fatal_estimator_status=fatal_estimator,
        completed_step_device=torch.full((), -1, dtype=torch.int64, device=device),
        first_failed_step_device=torch.full((), -1, dtype=torch.int64, device=device),
        active_segment_descriptor=full_active_segment_descriptor(
            geometry, device=device
        ),
        dormant_segment_descriptor=torch.zeros(
            (len(geometry.entries), 2), dtype=torch.int64, device=device
        ),
        optimizer_applier=applier,
        parameter_bindings=geometry.parameter_bindings,
    )


def apply_native_full_control(
    state: NativeFullControlState,
    exact_values: torch.Tensor,
    *,
    completed_optimizer_steps: int,
    planned_optimizer_steps: int,
    ) -> dict[str, torch.Tensor]:
    """Apply one complete exact gradient through the guarded native family."""

    validate_parameter_bindings(state.parameter_bindings)
    if exact_values.dtype != torch.float32 or exact_values.ndim != 1:
        raise CATConfigurationError(
            "Native full-control exact values must be one-dimensional FP32."
        )
    if exact_values.numel() != state.all_indices.numel():
        raise CATConfigurationError(
            "Native full-control exact values must cover every managed coordinate."
        )
    applier = state.optimizer_applier
    applier._prepare_logical_step(
        int(completed_optimizer_steps),
        int(planned_optimizer_steps),
        None,
        active_indices=state.all_indices,
        active_values=exact_values,
        active_segment_descriptor=state.active_segment_descriptor,
    )
    try:
        for segment_id in range(len(applier.parameter_records)):
            applier.apply_global_native_indexed(
                state.all_indices,
                state.all_count_device,
                exact_values,
                source="exact",
                semantics=None,
                segment_descriptor=state.active_segment_descriptor,
                segment_id=segment_id,
            )
    finally:
        applier._finish_logical_step()
    return applier._completed_operation_facts()


@dataclass(frozen=True)
class _ParameterSpan:
    """One named trainable parameter's global flat-coordinate span."""

    name: str
    parameter: torch.Tensor
    start: int
    stop: int

    @property
    def count(self) -> int:
        """Return the count result for the supplied inputs."""
        return self.stop - self.start


def require_cuda_config(config: Any, family: str) -> None:
    """Reject an unavailable or non-CUDA execution without a silent fallback."""

    if not torch.cuda.is_available():
        raise CATConfigurationError(f"{family} requires CUDA; CPU fallback is unsupported.")
    if torch.device(config.experiment.device).type != "cuda":
        raise CATConfigurationError(f"{family} requires experiment.device='cuda'.")


def set_backend_precision_policy(allow_tf32: bool) -> None:
    """Set the CUDA and current cuDNN convolution precision policies.

    Args:
        allow_tf32: Whether the configured route may use TensorFloat-32 math.

    Assumptions:
        The installed PyTorch cuDNN API exposes the current convolution
        ``fp32_precision`` policy.

    Operations:
        Set the legacy CUDA flags and the cuDNN convolution policy together so
        the backend plan cannot retain its default TF32 setting.
    """

    torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
    torch.backends.cudnn.allow_tf32 = bool(allow_tf32)
    torch.backends.cudnn.fp32_precision = "tf32" if bool(allow_tf32) else "ieee"
    torch.backends.cudnn.conv.fp32_precision = "tf32" if bool(allow_tf32) else "ieee"


def seed_process(config: Any) -> None:
    """Seed each process domain and resolve backend precision flags."""

    root_seed = int(config.experiment.seed)
    if bool(config.training.deterministic_algorithms):
        workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        if workspace is None:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        elif workspace != ":4096:8":
            raise CATConfigurationError(
                "CUBLAS_WORKSPACE_CONFIG conflicts with deterministic CUDA execution"
            )
    random.seed(derive_seed(root_seed, "python"))
    torch.manual_seed(derive_seed(root_seed, "torch_cpu"))
    torch.cuda.manual_seed_all(derive_seed(root_seed, "torch_cuda"))
    set_backend_precision_policy(bool(config.training.allow_tf32))
    torch.use_deterministic_algorithms(bool(config.training.deterministic_algorithms))


def trainable_spans(
    model: nn.Module,
    owner_id: str,
    parameter_group_membership: tuple[bool, ...] | None = None,
    *, named_parameters: tuple[tuple[str, torch.nn.Parameter], ...] | None = None,
) -> tuple[tuple[_ParameterEntry, ...], tuple[_ParameterSpan, ...], dict[str, _ParameterSpan], int]:
    """Return stable parameter spans in PyTorch registration order."""

    entries: list[_ParameterEntry] = []
    spans: list[_ParameterSpan] = []
    by_name: dict[str, _ParameterSpan] = {}
    offset = 0
    views: list[tuple[int, torch.nn.Parameter, int, Any, str | None]] = []
    aliases_by_storage: dict[str, list[str]] = {}
    if named_parameters is None:
        named_parameters = tuple(model.named_parameters(remove_duplicate=False))
    if parameter_group_membership is not None and len(parameter_group_membership) != len(named_parameters):
        raise CATConfigurationError("Parameter group membership must match named parameters.")
    for named_index, (name, parameter) in enumerate(named_parameters):
        if parameter.requires_grad and not parameter.is_contiguous():
            raise CATConfigurationError("_Geometry requires contiguous parameters.")
        storage, intervals = _physical_intervals(parameter)
        alias = None
        for owner_index, previous, previous_storage, previous_intervals, storage_id in views:
            if previous.device != parameter.device or previous_storage != storage:
                continue
            if _same_physical_view(parameter, previous):
                if not _same_view(parameter, previous):
                    raise CATConfigurationError("Tied parameter aliases have conflicting frozen state.")
                if (
                    parameter_group_membership is not None
                    and parameter_group_membership[named_index]
                    != parameter_group_membership[owner_index]
                ):
                    raise CATConfigurationError("Tied parameter aliases have conflicting decay roles.")
                alias = (storage_id,)
                break
            if _overlap(intervals, previous_intervals):
                raise CATConfigurationError("Parameter views overlap.")
        if alias is not None:
            storage_id = alias[0]
            if storage_id is not None:
                aliases_by_storage.setdefault(storage_id, []).append(name)
            continue
        if not parameter.requires_grad:
            views.append((named_index, parameter, storage, intervals, None))
            continue
        storage_id = f"storage_{len(entries)}"
        views.append((named_index, parameter, storage, intervals, storage_id))
        count = int(parameter.numel())
        entry = _ParameterEntry(
            name=name,
            param_id=len(entries),
            storage_id=storage_id,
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
            parameter_group=(
                "decay" if parameter_group_membership is not None and parameter_group_membership[named_index] else "no_decay"
            ),
            aliases=(),
        )
        span = _ParameterSpan(name, parameter, offset, offset + count)
        entries.append(entry)
        by_name[name] = span
        spans.append(span)
        offset += count
    if aliases_by_storage:
        entries = [
            replace(
                entry,
                aliases=tuple(sorted(aliases_by_storage.get(entry.storage_id, ()))),
            )
            for entry in entries
        ]
    if offset <= 0:
        raise CATConfigurationError("A workload parameter map must own coordinates.")
    return tuple(entries), tuple(spans), by_name, offset


def _gradient_bindings(
    entries: tuple[_ParameterEntry, ...], named_parameters: tuple[tuple[str, torch.nn.Parameter], ...],
) -> tuple[tuple[torch.nn.Parameter, ...], tuple[tuple[int, int], ...]]:
    """Bind distinct autograd leaves to their retained setup-time coordinate spans."""

    by_name = dict(named_parameters)
    parameters: list[torch.nn.Parameter] = []
    offsets: list[tuple[int, int]] = []
    seen: set[int] = set()
    for entry in entries:
        owner = by_name[entry.name]
        for name in (entry.name, *entry.aliases):
            parameter = by_name[name]
            if not _same_view(parameter, owner):
                raise CATConfigurationError(f"Parameter alias {name!r} disagrees with the parameter map.")
            if id(parameter) not in seen:
                seen.add(id(parameter))
                parameters.append(parameter)
                offsets.append((entry.offset_start, entry.offset_end))
    return tuple(parameters), tuple(offsets)


def _baseline_geometry(
    model: nn.Module,
    config: Any,
    *,
    model_name: str = "CIFAR10ResNet18",
    parameter_group_membership: tuple[bool, ...] | None = None,
) -> _Geometry:
    """Build an entries-only map for a CAT-disabled dense reference."""

    named_parameters = tuple(model.named_parameters(remove_duplicate=False))
    membership = (
        parameter_group_membership
        if parameter_group_membership is not None
        else explicit_parameter_group_membership(model, named_parameters)
    )
    entries, spans, _, total = trainable_spans(
        model,
        config.use_case.name,
        membership,
        named_parameters=named_parameters,
    )
    gradient_parameters, gradient_offsets = _gradient_bindings(entries, named_parameters)
    trainable = compact_domain((span.start, span.stop) for span in spans)
    payload = {
        "protocol_id": config.use_case.protocol_id,
        "use_case": config.use_case.name,
        "model": model_name,
        "surface": "baseline_dense_entries_only",
    }
    return _Geometry(
        gradient_model=model,
        gradient_parameters=gradient_parameters,
        gradient_offsets=gradient_offsets,
        parameter_bindings=capture_parameter_bindings(model, named_parameters),
        parameters=tuple((span.name, span.parameter) for span in spans),
        offsets=tuple((span.start, span.stop) for span in spans),
        entries=entries,
        units=(),
        total_coordinates=total,
        trainable_indices=trainable,
        forced_indices=(),
        candidate_indices=(),
        metadata={
            "protocol_id": config.use_case.protocol_id,
            "use_case": config.use_case.name,
            "model": model_name,
            "surface": "baseline_dense_entries_only",
            "reference_compute": "torch_dense_autograd",
        },
    )


def _finalise_geometry(
    *,
    model: nn.Module,
    config: Any,
    model_name: str,
    surface: str,
    units: Sequence[_CATUnit],
    forced_indices: Sequence[int],
    metadata: Mapping[str, Any] | None = None,
    parameter_group_membership: tuple[bool, ...] | None = None,
    prepared: tuple[Any, Any, Any, int, tuple[tuple[str, torch.nn.Parameter], ...]] | None = None,
) -> _Geometry:
    """Validate a disjoint closed natural-unit partition and derive its digest."""

    if prepared is None:
        named_parameters = tuple(model.named_parameters(remove_duplicate=False))
        entries, trainable_spans_tuple, _, total = trainable_spans(
            model, config.use_case.name, parameter_group_membership, named_parameters=named_parameters,
        )
    else:
        entries, trainable_spans_tuple, _, total, named_parameters = prepared
    gradient_parameters, gradient_offsets = _gradient_bindings(entries, named_parameters)
    trainable = compact_domain(
        (span.start, span.stop) for span in trainable_spans_tuple
    )
    try:
        forced = compact_domain(forced_indices)
        candidate = compact_domain(
            run
            for unit in units
            for run in compact_domain(unit.flat_indices).runs
        )
    except ValueError as exc:
        raise CATConfigurationError("Natural parameter-map units overlap or are unsorted.") from exc
    if not domains_partition(trainable, forced, candidate):
        raise CATConfigurationError(
            "Forced and natural-unit coordinate domains do not partition trainable parameters."
        )
    _payload = {
        "protocol_id": config.use_case.protocol_id,
        "use_case": config.use_case.name,
        "model": model_name,
        "surface": surface,
        "units": [
            {
                "unit_id": unit.unit_id,
                "family": unit.family,
                "flat_indices": _index_descriptor(unit.flat_indices),
                "coordinate_cost": unit.coordinate_cost,
                "closure_dependencies": unit.closure_dependencies,
                "forced_active": unit.forced_active,
                "sparsify_enabled": unit.sparsify_enabled,
                "native_capabilities": unit.native_capabilities,
            }
            for unit in units
        ],
        "forced_indices": _index_descriptor(forced),
    }
    descriptor = {
        "protocol_id": config.use_case.protocol_id,
        "use_case": config.use_case.name,
        "model": model_name,
        "surface": surface,
        "unit_count": len(units),
        "forced_coordinate_count": len(forced),
        "reference_compute": "torch_dense_autograd_selected_pack",
        **dict(metadata or {}),
    }
    return _Geometry(
        gradient_model=model,
        gradient_parameters=gradient_parameters,
        gradient_offsets=gradient_offsets,
        parameter_bindings=capture_parameter_bindings(model, named_parameters),
        parameters=tuple((span.name, span.parameter) for span in trainable_spans_tuple),
        offsets=tuple((span.start, span.stop) for span in trainable_spans_tuple),
        entries=entries,
        units=tuple(units),
        total_coordinates=total,
        trainable_indices=trainable,
        forced_indices=forced,
        candidate_indices=candidate,
        metadata=descriptor,
    )


def indices_for_parameter(span: _ParameterSpan) -> tuple[int, ...]:
    """Return the indices for parameter result for the supplied inputs."""
    return tuple(range(span.start, span.stop))


def dense_exact_gradients(
    model: nn.Module,
    loss: torch.Tensor,
    geometry: _Geometry,
    *,
    loss_scale: float = 1.0,
    finite_check_indices: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return a capacity-d FP32 exact source in stable parameter order."""

    if geometry.gradient_model is not model:
        raise CATConfigurationError("Exact acquisition geometry belongs to a different model.")
    validate_parameter_bindings(geometry.parameter_bindings)
    parameters = geometry.gradient_parameters
    slices = geometry.gradient_offsets
    if not parameters:
        raise CATConfigurationError("Exact acquisition requires trainable parameters.")
    scaled_loss = loss * float(loss_scale)
    gradients = torch.autograd.grad(
        scaled_loss,
        parameters,
        retain_graph=False,
        create_graph=False,
        allow_unused=True,
    )
    output = out if out is not None else torch.empty(
        geometry.total_coordinates,
        dtype=torch.float32,
        device=parameters[0].device,
    )
    if output.shape != (geometry.total_coordinates,) or output.dtype != torch.float32:
        raise CATConfigurationError("Dense exact output has the wrong setup capacity")
    output.zero_()
    reciprocal_scale = 1.0 / float(loss_scale)
    for (start, stop), gradient in zip(slices, gradients, strict=True):
        if gradient is not None:
            values = gradient.detach().reshape(-1).to(dtype=torch.float32)
            if reciprocal_scale != 1.0:
                values = values * reciprocal_scale
            output[start:stop].add_(values)
    if finite_check_indices is None and not bool(torch.isfinite(output).all()):
        raise FloatingPointError("Exact gradient acquisition produced non-finite values.")
    if finite_check_indices is not None:
        checked = output.index_select(0, finite_check_indices.to(device=output.device, dtype=torch.int64))
        if not bool(torch.isfinite(checked).all()):
            raise FloatingPointError("Exact gradient acquisition produced non-finite values.")
    return output


def build_dense_optimiser(
    model: nn.Module,
    geometry: _Geometry,
    config: Any,
    options: OptimizerOptions,
) -> tuple[torch.optim.Optimizer, str, tuple[_ParameterSpan, ...]]:
    """Build the pinned ordinary optimiser from typed options and bind gradients."""

    named_parameters = tuple(model.named_parameters(remove_duplicate=False))
    bindings = _resolve_parameter_bindings(model, geometry, named_parameters)
    entries = {
        entry.name: entry
        for entry in geometry.entries
        if entry.requires_grad and entry.cat_managed
    }
    spans = tuple(
        _ParameterSpan(
            name,
            parameter,
            int(entries[name].offset_start),
            int(entries[name].offset_end),
        )
        for name, parameter in bindings
    )
    if not spans:
        raise CATConfigurationError("ordinary dense optimiser requires trainable parameters")
    membership, _ = decay_parameter_projection(geometry, str(options.weight_decay_scope))
    optimiser, tag = build_optimiser(
        tuple((span.name, span.parameter) for span in spans),
        options,
        parameter_group_membership=membership,
    )
    optimiser.cat_parameter_bindings = (
        geometry.parameter_bindings if geometry.gradient_model is model
        else capture_parameter_bindings(model, named_parameters)
    )
    for span in spans:
        span.parameter.grad = torch.zeros_like(span.parameter, dtype=torch.float32)
    optimiser.cat_parameter_gradients = tuple(span.parameter.grad for span in spans)
    if float(options.grad_clip_norm) > 0.0:
        optimiser.cat_partial_norms = torch.empty(
            len(spans), dtype=torch.float64, device=spans[0].parameter.device
        )
        optimiser.cat_total_norm = torch.empty((), dtype=torch.float64, device=spans[0].parameter.device)
        optimiser.cat_clip_scale = torch.empty((), dtype=torch.float64, device=spans[0].parameter.device)
        optimiser.cat_finite_flag = torch.zeros((), dtype=torch.bool, device=spans[0].parameter.device)
    if str(config.training.precision.policy) == "fp16_mixed_static":
        optimiser.cat_found_inf = torch.zeros((), dtype=torch.float32, device=spans[0].parameter.device)
        optimiser.cat_inverse_loss_scale = torch.full(
            (), 1.0 / 1024.0, dtype=torch.float32, device=spans[0].parameter.device
        )
        if not hasattr(optimiser, "cat_finite_flag"):
            optimiser.cat_finite_flag = torch.zeros((), dtype=torch.bool, device=spans[0].parameter.device)
    return optimiser, tag, spans


def apply_dense_optimiser(
    optimiser: torch.optim.Optimizer,
    spans: tuple[_ParameterSpan, ...],
    exact: torch.Tensor,
    optimizer_options: OptimizerOptions,
    *,
    step: int,
    planned_steps: int,
    decay_membership: tuple[bool, ...],
) -> None:
    """Prepare persistent dense gradients and execute one pinned optimiser step."""

    validate_parameter_bindings(optimiser.cat_parameter_bindings)
    if exact.ndim != 1:
        raise CATConfigurationError("ordinary dense source must be a flat vector")
    if int(exact.numel()) != int(spans[-1].stop):
        raise CATConfigurationError("ordinary dense source disagrees with the parameter map")
    optimiser.zero_grad(set_to_none=False)
    coupled = str(optimizer_options.weight_decay_mode) == "coupled"
    decay = float(optimizer_options.weight_decay)
    for index, span in enumerate(spans):
        values = exact.narrow(0, span.start, span.count).reshape_as(span.parameter)
        span.parameter.grad.copy_(values)
        if coupled and decay:
            coefficient = decay if decay_membership[index] else 0.0
            if coefficient:
                span.parameter.grad.add_(span.parameter.detach().to(dtype=torch.float32), alpha=coefficient)
    clip_norm = float(optimizer_options.grad_clip_norm)
    if clip_norm < 0.0 or not math.isfinite(clip_norm):
        raise CATConfigurationError("gradient clipping norm must be finite and nonnegative")
    if clip_norm:
        if str(optimizer_options.grad_clip_scope) not in {"exact_only", "exact_plus_estimated_stream"}:
            raise CATConfigurationError("positive clipping requires an exact gradient scope")
        partial_norms = optimiser.cat_partial_norms
        total_norm = optimiser.cat_total_norm
        clip_scale = optimiser.cat_clip_scale
        finite_flag = optimiser.cat_finite_flag
        for index, span in enumerate(spans):
            torch.linalg.vector_norm(
                span.parameter.grad, ord=2, dtype=torch.float64, out=partial_norms[index]
            )
        torch.linalg.vector_norm(partial_norms, ord=2, dtype=torch.float64, out=total_norm)
        torch.lt(total_norm, float("inf"), out=finite_flag)
        torch._assert_async(finite_flag)
        total_norm.add_(1.0e-12)
        torch.reciprocal(total_norm, out=clip_scale)
        clip_scale.mul_(clip_norm)
        clip_scale.clamp_(max=1.0)
        torch.lt(clip_scale, float("inf"), out=finite_flag)
        torch._assert_async(finite_flag)
        for span in spans:
            span.parameter.grad.mul_(clip_scale.to(dtype=span.parameter.grad.dtype))
    learning_rate = resolve_learning_rate(
        optimizer_options,
        completed_optimizer_steps=int(step),
        planned_optimizer_steps=int(planned_steps),
    )
    for group in optimiser.param_groups:
        group["lr"] = learning_rate
    optimiser.step()


class ReferenceOptimiser:
    """FP32-state full or partitioned optimiser for diagnostic tensor routes."""

    def __init__(
        self,
        model: nn.Module,
        geometry: _Geometry,
        config: Any,
        *,
        steps_per_epoch: int,
        decay_parameter_membership: tuple[bool, ...] | None = None,
    ) -> None:
        """Initialise the ReferenceOptimiser from the supplied arguments."""
        self.model = model
        named_parameters = tuple(model.named_parameters(remove_duplicate=False))
        self.parameter_bindings = (
            geometry.parameter_bindings if geometry.gradient_model is model
            else capture_parameter_bindings(model, named_parameters)
        )
        self._geometry = geometry
        self.training = config.training
        self.optimizer = config.optimizer
        self.optimizer_options = optimizer_options(config)
        self.rule = str(self.training.update_rule)
        if self.rule not in {"sgd", "momentum", "adamw", "conditional_adam"}:
            raise CATConfigurationError(f"Unsupported reference update rule: {self.rule!r}.")
        entries = {entry.name: entry for entry in geometry.entries}
        self.spans = tuple(
            _ParameterSpan(name, parameter, entries[name].offset_start, entries[name].offset_end)
            for name, parameter in _resolve_parameter_bindings(model, geometry, named_parameters)
        )
        self.physical_norm_flops = torch.zeros(
            (), dtype=torch.int64, device=self.spans[0].parameter.device
        )
        # Allocate only the persistent state owned by the configured rule.
        # Keeping dormant optimiser families resident would violate the SPEC's
        # state-accounting contract and is material for BERT-scale models.
        if self.rule in {"adamw", "conditional_adam"}:
            self.first = tuple(
                torch.zeros_like(span.parameter, dtype=torch.float32) for span in self.spans
            )
            self.second = tuple(
                torch.zeros_like(span.parameter, dtype=torch.float32) for span in self.spans
            )
        else:
            self.first = ()
            self.second = ()
        self.momentum = (
            tuple(torch.zeros_like(span.parameter, dtype=torch.float32) for span in self.spans)
            if self.rule == "momentum"
            else ()
        )
        self.beta1 = float(self.optimizer.beta1 if self.optimizer.beta1 is not None else 0.9)
        self.beta2 = float(self.optimizer.beta2 if self.optimizer.beta2 is not None else 0.999)
        self.eps = float(self.optimizer.eps if self.optimizer.eps is not None else 1e-8)
        self.momentum_coefficient = float(
            self.optimizer.momentum if self.optimizer.momentum is not None else 0.0
        )
        self.weight_decay = float(self.training.weight_decay)
        self.decoupled = self.optimizer.weight_decay_mode == "decoupled"
        decay_scope = str(self.optimizer.weight_decay_scope)
        if decay_scope == "none":
            if self.weight_decay != 0.0:
                raise CATConfigurationError(
                    "weight_decay_scope='none' requires training.weight_decay=0.0."
                )
            self.decay_membership = tuple(False for _ in self.spans)
        elif decay_scope in {
            "active_only",
            "exact_plus_estimated_stream",
            "all_trainable",
            "declared_parameter_group",
        }:
            resolved_membership, self.parameter_group_records = decay_parameter_projection(
                geometry, decay_scope
            )
            self.decay_membership = resolved_membership
            if decay_parameter_membership is not None and tuple(
                bool(value) for value in decay_parameter_membership
            ) != resolved_membership:
                raise CATConfigurationError("Reference decay membership disagrees with map metadata.")
            if len(self.decay_membership) != len(self.spans):
                raise CATConfigurationError("Reference decay membership must match managed parameters.")
        else:
            raise CATConfigurationError(
                f"Unsupported reference weight_decay_scope: {decay_scope!r}."
            )
        if not hasattr(self, "parameter_group_records"):
            _, self.parameter_group_records = decay_parameter_projection(
                geometry, decay_scope
            )

    def _decay_coefficient(self, parameter_id: int, source: str) -> float:
        """Implement the decay coefficient operation for the supplied inputs."""
        if not self.weight_decay:
            return 0.0
        scope = str(self.optimizer.weight_decay_scope)
        if scope == "declared_parameter_group":
            return self.weight_decay if self.decay_membership[parameter_id] else 0.0
        if scope == "active_only":
            return self.weight_decay if source in {"exact", "active"} else 0.0
        if scope in {"exact_plus_estimated_stream", "all_trainable"}:
            return self.weight_decay
        return 0.0

    def _apply_full(self, exact: torch.Tensor, *, step: int, planned_steps: int) -> dict[str, Any]:
        """Apply one full-domain dense-control update through the same FP32 state."""

        validate_parameter_bindings(self.parameter_bindings)
        if float(self.training.grad_clip_norm) <= 0.0:
            self._apply_full_without_clipping(exact, step=step, planned_steps=planned_steps)
            self.physical_norm_flops.zero_()
            return {"physical_norm_flops": self.physical_norm_flops}

        indices = torch.arange(
            self._geometry.total_coordinates,
            dtype=torch.int64,
            device=exact.device,
        )
        self._apply_partition(
            active_indices=indices,
            active_values=exact,
            dormant_indices=indices.narrow(0, 0, 0),
            dormant_values=None,
            dormant_variance=None,
            step=step,
            planned_steps=planned_steps,
        )
        if float(self.training.grad_clip_norm) <= 0.0:
            self.physical_norm_flops.zero_()
        else:
            parameter_counts = tuple(int(span.count) for span in self.spans)
            physical_norm_flops = sum(
                count + max(count - 1, 0) + 1 for count in parameter_counts
            )
            partial_count = len(parameter_counts)
            physical_norm_flops += partial_count + max(partial_count - 1, 0) + 1
            self.physical_norm_flops.fill_(physical_norm_flops)
        return {"physical_norm_flops": self.physical_norm_flops}

    def apply_full(self, exact: torch.Tensor, *, step: int, planned_steps: int) -> dict[str, Any]:
        """Apply one full-domain update through the public reference-owner interface."""

        return self._apply_full(exact, step=step, planned_steps=planned_steps)

    def _apply_full_without_clipping(
        self, exact: torch.Tensor, *, step: int, planned_steps: int
    ) -> None:
        """Apply a complete exact stream without constructing index masks."""

        learning_rate = resolve_learning_rate(
            self.optimizer_options,
            completed_optimizer_steps=int(step),
            planned_optimizer_steps=int(planned_steps),
        )
        values = exact.to(dtype=torch.float32)
        with torch.no_grad():
            for segment_id, span in enumerate(self.spans):
                parameter = span.parameter.reshape(-1)
                segment_values = values.narrow(0, span.start, span.count)
                coefficient = self._decay_coefficient(segment_id, "exact")
                if coefficient and not self.decoupled:
                    segment_values = segment_values + parameter.to(torch.float32) * coefficient
                if self.decoupled and coefficient:
                    parameter.mul_(1.0 - learning_rate * coefficient)
                if self.rule == "sgd":
                    parameter.add_(segment_values.to(dtype=parameter.dtype), alpha=-learning_rate)
                elif self.rule == "momentum":
                    state = self.momentum[segment_id].reshape(-1)
                    state.mul_(self.momentum_coefficient).add_(segment_values)
                    parameter.add_(state.to(dtype=parameter.dtype), alpha=-learning_rate)
                else:
                    first = self.first[segment_id].reshape(-1)
                    second = self.second[segment_id].reshape(-1)
                    first.mul_(self.beta1).add_(segment_values, alpha=1.0 - self.beta1)
                    second.mul_(self.beta2).add_(
                        segment_values.square(), alpha=1.0 - self.beta2
                    )
                    corrected_first = first / (1.0 - self.beta1 ** (int(step) + 1))
                    corrected_second = second / (1.0 - self.beta2 ** (int(step) + 1))
                    update = corrected_first / (corrected_second.sqrt() + self.eps)
                    parameter.add_(update.to(dtype=parameter.dtype), alpha=-learning_rate)

    def _apply_partition(
        self,
        *,
        active_indices: torch.Tensor,
        active_values: torch.Tensor,
        dormant_indices: torch.Tensor,
        dormant_values: torch.Tensor | None,
        dormant_variance: torch.Tensor | None,
        step: int,
        planned_steps: int,
    ) -> None:
        """Apply partition to the supplied state."""
        if active_indices.dtype != torch.int64 or dormant_indices.dtype != torch.int64:
            raise CATConfigurationError("Reference optimiser indices must be int64.")
        active_values = active_values.to(dtype=torch.float32)
        if dormant_values is not None:
            dormant_values = dormant_values.to(dtype=torch.float32)
        if self.rule == "conditional_adam" and dormant_indices.numel() and dormant_variance is None:
            raise CATConfigurationError(
                "conditional_adam requires conditional variance for every dormant coordinate."
            )
        if dormant_variance is not None:
            dormant_variance = dormant_variance.to(dtype=torch.float32)

        clip = float(self.training.grad_clip_norm)
        scale = torch.ones((), dtype=torch.float64, device=active_values.device)
        if clip > 0.0:
            norm2 = torch.zeros((), dtype=torch.float64, device=active_values.device)
            for stream_indices, stream_values, source in (
                (active_indices, active_values, "exact"),
                (dormant_indices, dormant_values, "estimated"),
            ):
                if stream_values is None or stream_indices.numel() == 0:
                    continue
                for segment_id, span in enumerate(self.spans):
                    mask = (stream_indices >= span.start) & (stream_indices < span.stop)
                    local = stream_indices.masked_select(mask) - span.start
                    if local.numel() == 0:
                        continue
                    values = stream_values.masked_select(mask).double()
                    coefficient = (
                        self._decay_coefficient(segment_id, source)
                        if not self.decoupled
                        else 0.0
                    )
                    if coefficient:
                        values = values + span.parameter.reshape(-1).index_select(0, local).double() * coefficient
                    norm2 = norm2 + values.square().sum()
            norm = torch.sqrt(norm2)
            scale = torch.minimum(
                torch.ones((), dtype=torch.float64, device=norm.device),
                torch.as_tensor(clip, dtype=torch.float64, device=norm.device)
                / (norm + 1.0e-12),
            )
        active_values = active_values * scale.to(dtype=active_values.dtype)
        if dormant_values is not None:
            dormant_values = dormant_values * scale.to(dtype=dormant_values.dtype)
        if dormant_variance is not None:
            dormant_variance = dormant_variance * scale.square().to(dtype=dormant_variance.dtype)

        learning_rate = resolve_learning_rate(
            self.optimizer_options,
            completed_optimizer_steps=int(step),
            planned_optimizer_steps=int(planned_steps),
        )
        with torch.no_grad():
            for stream_indices, stream_values, stream_variance, source in (
                (active_indices, active_values, None, "active"),
                (dormant_indices, dormant_values, dormant_variance, "dormant"),
            ):
                if stream_indices.numel() == 0:
                    continue
                for segment_id, span in enumerate(self.spans):
                    mask = (stream_indices >= span.start) & (stream_indices < span.stop)
                    local_indices = stream_indices.masked_select(mask) - span.start
                    if local_indices.numel() == 0:
                        continue
                    coefficient = self._decay_coefficient(segment_id, source)
                    if self.decoupled and coefficient:
                        parameter_flat = span.parameter.reshape(-1)
                        parameter_flat.index_copy_(
                            0,
                            local_indices,
                            parameter_flat.index_select(0, local_indices)
                            * (1.0 - learning_rate * coefficient),
                        )
                    values = (
                        torch.zeros(local_indices.numel(), dtype=torch.float32, device=stream_indices.device)
                        if stream_values is None
                        else stream_values.masked_select(mask)
                    )
                    variance = None if stream_variance is None else stream_variance.masked_select(mask)
                    self._apply_segment(
                        segment_id,
                        span,
                        local_indices,
                        values,
                        variance,
                        source=source,
                        learning_rate=learning_rate,
                        step=int(step) + 1,
                    )

    def _apply_segment(
        self,
        segment_id: int,
        span: _ParameterSpan,
        local_indices: torch.Tensor,
        values: torch.Tensor,
        variance: torch.Tensor | None,
        *,
        source: str,
        learning_rate: float,
        step: int,
    ) -> None:
        """Apply segment to the supplied state."""
        parameter = span.parameter.reshape(-1)
        full_segment = (
            local_indices.numel() == parameter.numel()
            and values.numel() == parameter.numel()
        )
        coefficient = self._decay_coefficient(segment_id, source)
        if coefficient and not self.decoupled:
            # Coupled L2 regularisation belongs to the gradient stream.  It is
            # therefore applied only to coordinates represented by this stream,
            # preserving the selected/dormant partition instead of performing an
            # unlabelled full-parameter decay.
            parameter_values = parameter if full_segment else parameter.index_select(0, local_indices)
            values = values + parameter_values.to(torch.float32) * coefficient
        if self.rule in {"sgd", "momentum"}:
            update = values
            if self.rule == "momentum":
                state = self.momentum[segment_id].reshape(-1)
                if full_segment:
                    state.mul_(self.momentum_coefficient).add_(values)
                    parameter.add_(state.to(dtype=parameter.dtype), alpha=-learning_rate)
                    return
                next_state = state.index_select(0, local_indices).mul(self.momentum_coefficient).add(values)
                state.index_copy_(0, local_indices, next_state)
                update = next_state
            if full_segment:
                parameter.add_(update.to(dtype=parameter.dtype), alpha=-learning_rate)
                return
            parameter.index_add_(0, local_indices, update.to(dtype=parameter.dtype), alpha=-learning_rate)
            return

        first = self.first[segment_id].reshape(-1)
        second = self.second[segment_id].reshape(-1)
        previous_first = first.index_select(0, local_indices)
        previous_second = second.index_select(0, local_indices)
        next_first = previous_first.mul(self.beta1).add(values, alpha=1.0 - self.beta1)
        second_input = values.square()
        if self.rule == "conditional_adam" and source == "dormant":
            assert variance is not None
            second_input = second_input + variance
        next_second = previous_second.mul(self.beta2).add(second_input, alpha=1.0 - self.beta2)
        first.index_copy_(0, local_indices, next_first)
        second.index_copy_(0, local_indices, next_second)
        corrected_first = next_first / (1.0 - self.beta1**step)
        corrected_second = next_second / (1.0 - self.beta2**step)
        update = corrected_first / (corrected_second.sqrt() + self.eps)
        parameter.index_add_(0, local_indices, update.to(dtype=parameter.dtype), alpha=-learning_rate)


def optimizer_options(config: Any) -> OptimizerOptions:
    """Resolve the shared optimiser record for CAT and dense controls."""

    optimizer = config.optimizer
    training = config.training
    update_rule = str(training.update_rule or optimizer.rule)
    schedule = getattr(optimizer, "lr_schedule", None) or getattr(
        training,
        "lr_schedule",
        SimpleNamespace(kind="constant"),
    )
    schedule_kind = str(schedule.kind)
    if schedule_kind == "constant":
        lr_schedule = ConstantSchedule()
    elif schedule_kind == "cosine":
        lr_schedule = CosineSchedule(schedule_kind, float(schedule.min_learning_rate))
    elif schedule_kind == "linear_warmup_epochs_cosine":
        steps_per_epoch = training.steps_per_epoch
        if type(steps_per_epoch) is not int or steps_per_epoch <= 0:
            raise CATConfigurationError("Epoch warmup schedule requires factual steps_per_epoch.")
        lr_schedule = EpochWarmupCosineSchedule(
            schedule_kind,
            int(schedule.warmup_epochs),
            float(schedule.warmup_start_factor),
            float(schedule.min_learning_rate),
            int(schedule.warmup_epochs) * steps_per_epoch,
        )
    elif schedule_kind == "linear_warmup_fraction_linear_decay":
        lr_schedule = FractionWarmupLinearSchedule(
            schedule_kind,
            float(schedule.warmup_fraction),
            float(schedule.start_learning_rate),
            float(schedule.final_learning_rate),
        )
    else:
        raise CATConfigurationError(f"Unsupported optimiser schedule: {schedule_kind!r}.")
    momentum = getattr(optimizer, "momentum", None) if update_rule == "momentum" else None
    adam_operands = update_rule in {"adamw", "conditional_adam"}
    return OptimizerOptions(
        rule=update_rule,
        learning_rate=float(getattr(optimizer, "learning_rate", getattr(training, "learning_rate", 0.0))),
        weight_decay=float(getattr(optimizer, "weight_decay", getattr(training, "weight_decay", 0.0))),
        weight_decay_mode=str(getattr(optimizer, "weight_decay_mode", "none")),
        weight_decay_scope=str(getattr(optimizer, "weight_decay_scope", "all")),
        grad_clip_norm=float(getattr(optimizer, "grad_clip_norm", getattr(training, "grad_clip_norm", 0.0))),
        grad_clip_scope=str(getattr(optimizer, "grad_clip_scope", "none")),
        momentum=momentum,
        beta1=getattr(optimizer, "beta1", None) if adam_operands else None,
        beta2=getattr(optimizer, "beta2", None) if adam_operands else None,
        eps=getattr(optimizer, "eps", None) if adam_operands else None,
        lr_schedule=lr_schedule,
    )


def cat_options(config: Any, *, observation_history_capacity: int | None = None) -> CATOptions:
    """Resolve shared CAT options without workload-local hidden defaults."""

    if config.cat is None:
        raise CATConfigurationError("CAT options requested for a CAT-disabled configuration.")
    optimizer_record = optimizer_options(config)
    configured_active_count = getattr(config.cat, "active_count", None)
    configured_active_ratio = getattr(config.cat, "active_ratio", None)
    if configured_active_count is None and configured_active_ratio is None:
        raise CATConfigurationError("CAT requires exactly one active budget.")
    return CATOptions(
        seed=int(config.experiment.seed),
        closure=str(config.cat.closure),
        compute_level=str(config.cat.compute_level),
        active_ratio=configured_active_ratio,
        active_count=configured_active_count,
        warmup_steps=int(config.cat.warmup_steps),
        optimizer=optimizer_record,
        planned_steps=int(config.training.max_steps),
    )


def estimator_options(
    config: Any,
    *,
    observation_history_capacity: int | None = None,
) -> EstimatorOptions:
    """Resolve the estimator name and all estimator-specific settings once.

    Args:
        config: Validated experiment configuration.
        observation_history_capacity: Optional runtime capacity override for LowRankDiagonal.

    Returns:
        Typed estimator options consumed by CAT and estimator-related measurements.

    Raises:
        CATConfigurationError: If the configuration is disabled or the capacity is invalid.
    """

    if config.cat is None:
        raise CATConfigurationError("Estimator options requested for a CAT-disabled configuration.")
    estimator = config.cat.estimator
    update_rule = str(config.optimizer.rule)
    if estimator["name"] == "lowrank_diagonal":
        policies = {"fail": 0, "rescue": 1}
        lowrank_values = dict(estimator["lowrank"])
        psd = estimator["psd"]
        policy = str(psd["on_failure"])
        if policy not in policies:
            raise CATConfigurationError(f"Unsupported LowRankDiagonal PSD failure policy: {policy!r}.")
        if observation_history_capacity is not None:
            resolved_capacity = int(observation_history_capacity)
            if resolved_capacity <= 0:
                raise CATConfigurationError("observation history capacity must be positive")
            lowrank_values["observation_history_capacity"] = resolved_capacity
        if update_rule == "conditional_adam":
            partial_active_selection = (
                (config.cat.active_ratio is not None and float(config.cat.active_ratio) < 1.0)
                or (config.cat.active_count is not None and int(config.cat.active_count) > 0)
            )
            lowrank_values.update(
                write_conditional_variance=partial_active_selection,
                write_unconditional_variance=False,
                write_conditional_trace=False,
                write_unconditional_trace=False,
                write_rb_gain=False,
            )
        return EstimatorOptions(
            name=str(estimator["name"]),
            lowrank=LowRankOptions(**lowrank_values),
            psd=PSDOptions(**dict(psd)),
        )
    elif estimator["name"] in {"student_t_copula", "vine_copula"}:
        estimator_nested = estimator[estimator["name"]]
        if estimator["name"] == "student_t_copula":
            return EstimatorOptions(
                name="student_t_copula",
                student_t_copula=StudentEstimatorOptions(**dict(estimator_nested)),
            )
        return EstimatorOptions(
            name="vine_copula",
            vine_copula=VineEstimatorOptions(**dict(estimator_nested)),
        )
    if estimator["name"] == "history_svd_ridge":
        return EstimatorOptions(
            name="history_svd_ridge",
            history=HistoryOptions(**dict(estimator["history"])),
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
    return EstimatorOptions(name=str(estimator["name"]))


def public_cat_options(config: Any) -> tuple[CATOptions, SelectorOptions, EstimatorOptions, DistributionOptions]:
    """Return the typed public CAT options for one resolved configuration."""

    cat = cat_options(config)
    estimator = estimator_options(config)
    return (
        cat,
        SelectorOptions(
            name=str(config.cat.selector["name"]),
            unit=str(config.cat.selector["unit"]),
            schedule=config.cat.selector.get("schedule"),
        ),
        estimator,
        DistributionOptions(
            name=(config.cat.distribution or {}).get("name"),
            student_t_copula=(
                StudentDistributionOptions(**dict((config.cat.distribution or {}).get("student_t_copula", {})))
                if "student_t_copula" in (config.cat.distribution or {}) else None
            ),
            vine_copula=(
                VineDistributionOptions(**dict((config.cat.distribution or {}).get("vine_copula", {})))
                if "vine_copula" in (config.cat.distribution or {}) else None
            ),
        ),
    )


def build_public_cat_step(
    *,
    config: Any,
    model: nn.Module,
    prepare_batch_fn: Any | None = None,
    forward_fn: Any,
    loss_fn: Any,
    exact_fn: Any,
    planned_steps: int,
    recorder: StepRecorder | None = None,
    bind_coordinate_data: Any = None,
    recorder_factory: Any | None = None,
    event_capacity: int | None = None,
    exact_capture_index_capacity: int | None = None,
    exact_capture_full_indices: torch.Tensor | None = None,
    estimator_override: EstimatorOptions | None = None,
    setup_bindings: dict[str, Any] | None = None,
    report_metadata: Any | None = None,
) -> Any:
    """Bind existing workload bodies to the sole public CAT transaction."""

    options, selector, estimator, distribution = public_cat_options(config)
    if estimator_override is not None:
        estimator = estimator_override
    options = replace(options, planned_steps=int(planned_steps))
    current_step = {"value": 0}

    class _WorkloadModel(nn.Module):
        """Expose the CAT callback contract while retaining model parameters."""

        def __init__(self, wrapped: nn.Module) -> None:
            """Initialise the _WorkloadModel from the supplied arguments."""
            super().__init__()
            self.wrapped = wrapped

        def named_parameters(self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True) -> Any:
            """Retain the workload's parameter names and registered order."""
            return self.wrapped.named_parameters(prefix=prefix, recurse=recurse, remove_duplicate=remove_duplicate)

        def named_modules(self, memo: Any = None, prefix: str = "", remove_duplicate: bool = True) -> Any:
            """Expose the actual graph without adding a wrapper path component."""
            return self.wrapped.named_modules(memo=memo, prefix=prefix, remove_duplicate=remove_duplicate)

        def __getattr__(self, name: str) -> Any:
            """Resolve concrete graph attributes on the wrapped workload model."""
            try:
                return super().__getattr__(name)
            except AttributeError:
                return getattr(super().__getattr__("wrapped"), name)

        def _bind_coordinate_data(self, parameter_pairs: tuple, parameter_offsets: tuple,
                                  component_ids: tuple, component_families: tuple,
                                  component_runs: tuple, forced_runs: tuple) -> None:
            """Bind only retained raw coordinate tuples during CAT construction."""
            if bind_coordinate_data is not None:
                result = bind_coordinate_data(parameter_pairs, parameter_offsets, component_ids,
                                              component_families, component_runs, forced_runs)
                if result is not None:
                    raise CATConfigurationError("workload coordinate binding must return None")

        def forward(
            self,
            batch: Any,
            *,
            active_indices: Any,
            active_count: Any,
            global_step: int,
            recorder: Any,
        ) -> Any:
            """Run the _WorkloadModel forward operation for the supplied inputs."""
            del recorder
            current_step["value"] = int(global_step)
            current_step["value"] = int(global_step)
            try:
                return forward_fn(
                    batch,
                    active_indices=active_indices,
                    active_count=active_count,
                    step=int(global_step),
                )
            except BaseException:
                raise

    wrapped = _WorkloadModel(model)
    if prepare_batch_fn is not None:
        wrapped._cat_prepare_batch = prepare_batch_fn
    wrapped._cat_planned_steps = int(planned_steps)
    if event_capacity is not None:
        if (
            isinstance(event_capacity, bool)
            or not isinstance(event_capacity, int)
            or event_capacity <= 0
        ):
            raise ValueError("CAT event capacity must be positive")
        wrapped._cat_event_capacity_hint = event_capacity

    def public_loss(prediction: Any, batch: Any, *, recorder: Any) -> Any:
        """Return the public loss result for the supplied inputs."""
        del recorder
        return loss_fn(prediction, batch, step=current_step["value"])

    def public_exact(
        batch: Any,
        prediction: Any,
        loss: Any,
        *,
        active_indices: Any,
        active_count: Any,
        exact_out: Any,
        global_step: int,
        recorder: Any,
    ) -> None:
        """Return the public exact result for the supplied inputs."""
        del prediction, recorder
        exact_kwargs = {
            "active_indices": active_indices,
            "active_count": active_count,
            "exact_out": exact_out,
            "step": int(global_step),
        }
        result = exact_fn(loss, **exact_kwargs)
        if result is not None:
            raise CATConfigurationError("CAT exact acquisition must write exact_out and return None.")

    if recorder_factory is not None:
        if exact_capture_index_capacity is not None:
            wrapped._cat_exact_index_capacity = int(exact_capture_index_capacity)
        if exact_capture_full_indices is not None:
            wrapped._cat_exact_full_indices = exact_capture_full_indices
        recorder = recorder_factory(wrapped)
    cat_step = build_cat_step(
        wrapped,
        options=options,
        selector=selector,
        estimator=estimator,
        distribution=distribution,
        loss_fn=public_loss,
        exact_values_fn=public_exact,
        recorder=recorder,
    )
    cat_step._report_metadata = report_metadata
    if setup_bindings is not None:
        bound_selector = getattr(cat_step, "_selector", None)
        bound_estimator = getattr(cat_step, "_estimator", None)
        setup_bindings.update({
            "cat_recorder": recorder,
            "cat_selector": bound_selector,
            "cat_estimator": bound_estimator,
            "cat_fatal_selector_status": getattr(bound_selector, "fatal_selector_status", None),
            "cat_fatal_estimator_status": getattr(bound_estimator, "fatal_estimator_status", None),
            "cat_optimiser": getattr(cat_step, "_optimiser", None),
            "cat_first_failed_step_device": getattr(cat_step, "_first_failed_step_device", None),
            "cat_selector_status": getattr(bound_selector, "fatal_selector_status", None),
            "cat_estimator_status": getattr(bound_estimator, "fatal_estimator_status", None),
            "fatal_selector_status": getattr(bound_selector, "fatal_selector_status", None),
            "fatal_estimator_status": getattr(bound_estimator, "fatal_estimator_status", None),
        })
    return cat_step


def resolve_ordinary_event_capacity(
    config: Any,
    planned_steps: int,
    snapshot_after_steps: Mapping[int, Any] | None,
    temporal_fill_loader_length: int | None = None,
) -> int:
    """Return the largest span between ordinary timing boundaries.

    Args:
        config: Validated configuration with diagnostic and training sections.
        planned_steps: Total optimiser steps in the trajectory.
        snapshot_after_steps: Snapshot boundaries keyed by completed step.
        temporal_fill_loader_length: Sized loader length for temporal-fill runs.

    Returns:
        Positive maximum adjacent boundary span.
    """

    if isinstance(planned_steps, bool) or not isinstance(planned_steps, int):
        raise ValueError("planned_steps must be an integer")
    final_step = planned_steps
    if final_step <= 0:
        raise ValueError("planned_steps must be positive")
    cat_config = getattr(config, "cat", None)
    if cat_config is None or getattr(cat_config, "enabled", True) is False:
        return final_step
    boundaries: set[int] = {0, final_step}
    for step in (snapshot_after_steps or {}).keys():
        if isinstance(step, bool) or not isinstance(step, int):
            raise ValueError("snapshot boundaries must be integers")
        boundary = step
        if 0 < boundary <= final_step:
            boundaries.add(boundary)
    diagnostic = getattr(config, "diagnostic", None)
    training = getattr(config, "training", None)
    max_steps = int(getattr(training, "max_steps", 0) or 0)
    if (
        diagnostic is not None
        and diagnostic.kind == "linear_mnist_temporal_fill"
        and max_steps == 0
    ):
        if temporal_fill_loader_length is None:
            raise ValueError("temporal-fill event capacity requires loader length")
        if isinstance(temporal_fill_loader_length, bool) or not isinstance(
            temporal_fill_loader_length, int
        ):
            raise ValueError("temporal-fill loader length must be an integer")
        epoch_steps = temporal_fill_loader_length
        if epoch_steps <= 0:
            raise ValueError("temporal-fill event capacity requires a non-empty loader")
        boundaries.update(range(epoch_steps, final_step + 1, epoch_steps))
    ordered = sorted(boundaries)
    from experiments.measurements import ORDINARY_EVENT_RING_MAX_STEPS

    return min(
        ORDINARY_EVENT_RING_MAX_STEPS,
        max(after - before for before, after in zip(ordered, ordered[1:])),
    )


def planned_steps(config: Any, train_loader: Any) -> int:
    """Resolve the earlier of the epoch horizon and the configured step limit."""
    from . import vision_planned_steps

    try:
        steps_per_epoch = len(train_loader)
    except (TypeError, AttributeError) as exc:
        raise ValueError("planned trajectories require a sized train_loader") from exc
    return vision_planned_steps(config, steps_per_epoch)


def loss_scale(config: Any) -> float:
    """Return the implementation-owned static scale for the validated precision policy."""

    return 1024.0 if config.training.precision.policy == "fp16_mixed_static" else 1.0


def autocast_context(config: Any) -> Any:
    """Return pinned CUDA autocast only for the mixed WikiText diagnostic route."""

    enabled = config.training.precision.policy == "fp16_mixed_static"
    return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=enabled)


def _counted_prefix(values: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    """Return the dynamic counted prefix without reading a CUDA count on the host."""

    if values.ndim != 1:
        raise CATConfigurationError("Counted prefix values must be one-dimensional.")
    if count.numel() != 1:
        raise CATConfigurationError("Counted prefix count must be scalar.")
    count_on_values = count.to(device=values.device)
    positions = torch.arange(values.numel(), dtype=count_on_values.dtype, device=values.device)
    return values.masked_select(positions < count_on_values)


def _runtime_segment_descriptor(runtime: Any, source: str) -> Any:
    """Return one private setup-owned descriptor for internal workload application."""

    if runtime is None:
        raise CATConfigurationError("CAT application requires a runtime descriptor.")
    if source not in {"active", "dormant"}:
        raise CATConfigurationError(f"Unsupported CAT descriptor source: {source!r}")
    getter = getattr(runtime, "_segment_descriptors", None)
    if callable(getter):
        return getter(source)
    selector = getattr(runtime, "selector", None)
    if selector is not None:
        name = f"{source}_parameter_descriptors"
        value = getattr(selector, name, None)
        if value is not None:
            return value
    name = f"{source}_segment_descriptors"
    value = getattr(runtime, name, None)
    if value is None:
        raise CATConfigurationError(f"CAT runtime is missing {source} descriptors.")
    return value


def _runtime_descriptor(runtime: Any) -> Any:
    """Validate a runtime's private descriptor storage for legacy internal callers."""

    _runtime_segment_descriptor(runtime, "active")
    _runtime_segment_descriptor(runtime, "dormant")
    return runtime


def _index_descriptor(indices: Sequence[int] | Any) -> Any:
    """Implement the index descriptor operation for the supplied inputs."""
    if hasattr(indices, "runs"):
        return {"runs": indices.descriptor(), "count": len(indices)}
    return tuple(int(index) for index in indices)


__all__ = [
    "autocast_context",
    "cat_options",
    "dense_exact_gradients",
    "estimator_options",
    "indices_for_parameter",
    "loss_scale",
    "planned_steps",
    "resolve_ordinary_event_capacity",
    "require_cuda_config",
    "seed_process",
    "trainable_spans",
]
