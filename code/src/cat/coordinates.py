"""Private, structure-derived model geometry used by CAT setup."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence
from itertools import product
from types import MappingProxyType
from typing import Any, Mapping

import torch

from cat.index_domain import _CompactIndexDomain, _IndexRun, compact_domain
from cat.common import CATConfigurationError


def capture_parameter_bindings(model: torch.nn.Module, registrations: tuple) -> tuple:
    """Retain registered owners and their original storage metadata."""

    bindings = []
    storages = {}
    for name, parameter in registrations:
        storage = parameter.untyped_storage()
        storage_id = storage._cdata
        storage = storages.setdefault(storage_id, storage)
        parts = name.split(".")
        owner = model
        owners = []
        for part in parts[:-1]:
            owner = getattr(owner, part)
            owners.append((part, owner))
        bindings.append((
            name, tuple(owners), parts[-1], parameter, storage, storage_id, parameter.storage_offset(),
            tuple(parameter.shape), tuple(parameter.stride()), parameter.dtype,
            parameter.device, parameter.requires_grad,
        ))
    return model, tuple(bindings)


def validate_parameter_bindings(binding: tuple) -> None:
    """Reject changed registrations or physical views before a transaction."""

    model, registrations = binding
    for name, owners, leaf, parameter, storage, storage_id, offset, shape, stride, dtype, device, trainable in registrations:
        current = model
        try:
            for part, owner in owners:
                current = getattr(current, part)
                if current is not owner:
                    raise CATConfigurationError(f"Parameter owner binding {name!r} was replaced")
            current = getattr(current, leaf)
        except AttributeError as exc:
            raise CATConfigurationError(f"Parameter binding {name!r} was replaced") from exc
        if current is not parameter:
            raise CATConfigurationError(f"Parameter binding {name!r} was replaced")
        if (
            parameter.untyped_storage()._cdata != storage_id
            or parameter.storage_offset() != offset
            or tuple(parameter.shape) != shape
            or tuple(parameter.stride()) != stride
            or parameter.dtype != dtype
            or parameter.device != device
            or parameter.requires_grad != trainable
        ):
            raise CATConfigurationError(f"Parameter storage or view binding {name!r} changed")


@dataclass(frozen=True, slots=True)
class _Entry:
    """Represent Entry state and behaviour."""
    name: str
    param_id: int
    offset_start: int
    offset_end: int
    shape: tuple[int, ...]
    dtype: torch.dtype
    device: torch.device
    requires_grad: bool
    forced_active: bool = False
    family: str = "parameter"
    parameter_group: str = "default"

    @property
    def flat_start(self) -> int:
        """Return the flat start result for the supplied inputs."""
        return self.offset_start

    @property
    def flat_stop(self) -> int:
        """Return the flat stop result for the supplied inputs."""
        return self.offset_end

    @property
    def canonical_name(self) -> str:
        """Return the canonical name result for the supplied inputs."""
        return self.name

    @property
    def coordinate_count(self) -> int:
        """Return the coordinate count result for the supplied inputs."""
        return self.offset_end - self.offset_start


@dataclass(frozen=True, slots=True)
class _NaturalUnit:
    """Represent NaturalUnit state and behaviour."""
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
    """Represent Geometry state and behaviour."""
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
    metadata: Mapping[str, Any] = None
    component_ids: tuple[str, ...] = ()
    component_families: tuple[str, ...] = ()
    component_runs: tuple[tuple[tuple[int, int, int], ...], ...] = ()
    forced_runs: tuple[tuple[int, int, int], ...] = ()
    parameter_bindings: tuple = ()

    def __post_init__(self) -> None:
        """Freeze retained host metadata and mutable sequence inputs."""

        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata or {})))
        for field in ("trainable_indices", "forced_indices", "candidate_indices"):
            value = getattr(self, field)
            if isinstance(value, (list, set)):
                object.__setattr__(self, field, tuple(value))


def _physical_intervals(parameter: torch.Tensor) -> tuple[int, list[tuple[int, int]]]:
    """Return the storage identity and byte intervals occupied by a tensor view."""

    if parameter.numel() == 0 or any(int(size) <= 0 for size in parameter.shape):
        raise ValueError("CAT parameters must have a non-empty positive shape")
    storage = parameter.untyped_storage()
    element_size = parameter.element_size()
    storage_offset = int(parameter.storage_offset())
    lower = upper = storage_offset
    for size, stride in zip(parameter.shape, parameter.stride(), strict=True):
        extent = (int(size) - 1) * int(stride)
        lower += min(0, extent)
        upper += max(0, extent)
    if lower < 0 or upper >= storage.nbytes() // element_size:
        raise ValueError("CAT parameter view exceeds its storage bounds")
    address = int(storage.data_ptr())
    if parameter.is_contiguous():
        return address, [(lower * element_size, (upper + 1) * element_size)]
    intervals = []
    for index in product(*(range(int(size)) for size in parameter.shape)):
        element = storage_offset + sum(value * int(stride) for value, stride in zip(index, parameter.stride(), strict=True))
        intervals.append((element * element_size, (element + 1) * element_size))
    return address, intervals


def _same_physical_view(left: torch.Tensor, right: torch.Tensor) -> bool:
    """Return whether two tensors have identical physical view metadata."""

    return (
        left.untyped_storage().data_ptr() == right.untyped_storage().data_ptr()
        and left.storage_offset() == right.storage_offset()
        and tuple(left.shape) == tuple(right.shape)
        and tuple(left.stride()) == tuple(right.stride())
        and left.dtype == right.dtype
        and left.device == right.device
    )


def _same_view(left: torch.Tensor, right: torch.Tensor) -> bool:
    """Return whether two parameters also have identical gradient metadata."""

    return _same_physical_view(left, right) and left.requires_grad == right.requires_grad


def _overlap(left: list[tuple[int, int]], right: list[tuple[int, int]]) -> bool:
    """Return whether two byte-interval sets overlap."""

    return any(a < d and c < b for a, b in left for c, d in right)


def _unit(family: str, module_path: str, local_index: int, indices: Sequence[int]) -> _NaturalUnit:
    """Create one canonical unit from row-major scalar coordinates."""

    if not indices:
        raise ValueError(f"{family} unit {module_path}:{local_index} is empty")
    indices = compact_domain(indices)
    return _NaturalUnit(
        f"{family}:{module_path}:{local_index}",
        family,
        indices[0],
        indices[-1] + 1,
        indices,
        len(indices),
        native_capabilities=("linear_selected_backward_values",) if family == "linear_row" else (),
    )


def _module_path(name: str) -> str:
    """Return a parameter's owning module path."""

    return name.rsplit(".", 1)[0] if "." in name else ""


def _linear_units(family: str, modules: tuple[tuple[str, torch.nn.Module], ...], by_name: Mapping[str, _Entry]) -> tuple[_NaturalUnit, ...]:
    """Build output-row units for registered Linear modules, including bias."""

    units: list[_NaturalUnit] = []
    for path, module in modules:
        if not isinstance(module, torch.nn.Linear):
            continue
        weight_name = f"{path}.weight" if path else "weight"
        entry = by_name.get(weight_name)
        if entry is None:
            continue
        if entry.shape != (module.out_features, module.in_features):
            raise ValueError(f"{family} found an invalid Linear layout at {path!r}")
        bias_name = f"{path}.bias" if path else "bias"
        bias = by_name.get(bias_name)
        if bias is not None and bias.shape != (module.out_features,):
            raise ValueError(f"{family} found an invalid Linear bias at {path!r}")
        for row in range(module.out_features):
            start = entry.flat_start + row * module.in_features
            runs = [(start, start + module.in_features)]
            if bias is not None:
                runs.append((bias.flat_start + row, bias.flat_start + row + 1))
            units.append(_unit(family, path, row, _CompactIndexDomain(runs)))
    return tuple(units)


def _conv_units(family: str, modules: tuple[tuple[str, torch.nn.Module], ...], by_name: Mapping[str, _Entry]) -> tuple[_NaturalUnit, ...]:
    """Build output-channel units for registered Conv2d modules."""

    units: list[_NaturalUnit] = []
    for path, module in modules:
        if not isinstance(module, torch.nn.Conv2d):
            continue
        entry = by_name.get(f"{path}.weight")
        if entry is None or tuple(entry.shape) != tuple(module.weight.shape):
            raise ValueError(f"{family} found an invalid Conv2d layout at {path!r}")
        bias = by_name.get(f"{path}.bias")
        width = module.weight[0].numel()
        for channel in range(module.out_channels):
            start = entry.flat_start + channel * width
            runs = [(start, start + width)]
            if bias is not None:
                runs.append((bias.flat_start + channel, bias.flat_start + channel + 1))
            units.append(_unit(family, path, channel, _CompactIndexDomain(runs)))
    return tuple(units)


def _module_indices(path: str, modules: Mapping[str, torch.nn.Module], by_name: Mapping[str, _Entry]) -> _CompactIndexDomain:
    """Return retained parameter ranges below one concrete module."""
    prefix = f"{path}." if path else ""
    return _CompactIndexDomain((entry.flat_start, entry.flat_stop)
                              for name, entry in by_name.items() if name.startswith(prefix))


def _component_id(family: str, path: str, index: int) -> str:
    """Preserve scientific layer IDs from the declared module hierarchy."""
    parts = path.split(".")
    for marker in ("layers", "layer"):
        if marker in parts:
            position = parts.index(marker) + 1
            if position < len(parts) and parts[position].isdigit():
                return f"layer:{parts[position]}:{family}:{index}"
    return f"{path}:{family}:{index}" if path else f"{family}:{index}"


def _range_unit(family: str, unit_id: str, runs: Sequence[tuple[int, int]]) -> _NaturalUnit:
    """Create one disjoint component from its row-major parameter ranges."""
    domain = _CompactIndexDomain(runs)
    if not domain:
        raise ValueError(f"{family} component is empty")
    return _NaturalUnit(unit_id, family, domain[0], domain[-1] + 1, domain, len(domain))


def _attention_units(family: str, modules: tuple[tuple[str, torch.nn.Module], ...], by_name: Mapping[str, _Entry]) -> tuple[_NaturalUnit, ...]:
    """Use explicit heads and QKV/O modules in flat attention or nested BERT."""
    units: list[_NaturalUnit] = []
    for path, module in modules:
        attention = getattr(module, "self", module)
        projections = tuple(getattr(attention, name, None) for name in ("query", "key", "value"))
        output = getattr(module, "output", None)
        output = getattr(output, "dense", output)
        if not all(isinstance(item, torch.nn.Linear) for item in (*projections, output)):
            continue
        prefix = f"{path}.self" if attention is not module else path
        output_path = f"{path}.output.dense" if attention is not module else f"{path}.output"
        query, key, value = projections
        heads = getattr(attention, "num_attention_heads", getattr(attention, "num_heads", getattr(attention, "nhead", None)))
        if type(heads) is not int or heads <= 0 or query.out_features % heads:
            raise ValueError(f"{path}.num_heads must be explicit and divide the attention width")
        width = query.out_features
        if any(item.in_features != query.in_features or item.out_features != width for item in (key, value)) or output.in_features != width:
            raise ValueError(f"{path} Q/K/V/O projection shapes disagree")
        head_width = width // heads
        for head in range(heads):
            low, high = head * head_width, (head + 1) * head_width
            runs = []
            for name, projection in zip(("query", "key", "value"), projections, strict=True):
                weight = by_name.get(f"{prefix}.{name}.weight")
                if weight is None:
                    raise ValueError(f"{prefix}.{name}.weight must be trainable")
                runs.append((weight.flat_start + low * projection.in_features,
                             weight.flat_start + high * projection.in_features))
                bias = by_name.get(f"{prefix}.{name}.bias")
                if bias is not None:
                    runs.append((bias.flat_start + low, bias.flat_start + high))
            weight = by_name[f"{output_path}.weight"]
            runs.extend((weight.flat_start + row * output.in_features + low,
                         weight.flat_start + row * output.in_features + high)
                        for row in range(output.out_features))
            units.append(_range_unit(family, _component_id(family, path, head), runs))
    return tuple(units)


def _ffn_units(family: str, modules: tuple[tuple[str, torch.nn.Module], ...], by_name: Mapping[str, _Entry]) -> tuple[_NaturalUnit, ...]:
    """Build disjoint 64-wide row/column tiles in actual FFN registration order."""
    units: list[_NaturalUnit] = []
    for path, module in modules:
        if hasattr(module, "intermediate") and hasattr(module, "attention"):
            first = getattr(module.intermediate, "dense", None)
            second = getattr(getattr(module, "output", None), "dense", None)
            first_name, second_name = "intermediate.dense", "output.dense"
        else:
            first_name = "linear1" if hasattr(module, "linear1") else "fc1"
            second_name = "linear2" if hasattr(module, "linear2") else "fc2"
            first, second = getattr(module, first_name, None), getattr(module, second_name, None)
        if not isinstance(first, torch.nn.Linear) or not isinstance(second, torch.nn.Linear):
            continue
        if ".experts." in path:
            continue
        if first.out_features % 64 or second.in_features != first.out_features or second.out_features != first.in_features:
            raise ValueError(f"{path} requires matching 64-wide FFN projections")
        first_weight = by_name[f"{path}.{first_name}.weight"]
        second_weight = by_name[f"{path}.{second_name}.weight"]
        bias = by_name.get(f"{path}.{first_name}.bias")
        for tile in range(first.out_features // 64):
            low, high = tile * 64, (tile + 1) * 64
            runs = [(first_weight.flat_start + low * first.in_features,
                     first_weight.flat_start + high * first.in_features)]
            if bias is not None:
                runs.append((bias.flat_start + low, bias.flat_start + high))
            runs.extend((second_weight.flat_start + row * second.in_features + low,
                         second_weight.flat_start + row * second.in_features + high)
                        for row in range(second.out_features))
            units.append(_range_unit(family, _component_id(family, path, tile), runs))
    return tuple(units)


def _resnet_units(surface: str, model: torch.nn.Module, by_name: Mapping[str, _Entry]) -> tuple[_NaturalUnit, ...]:
    """Own eight complete ResNet blocks or the five declared identity branches."""
    stages = tuple(getattr(model, f"stage{index}", None) for index in range(1, 5))
    if any(not isinstance(stage, torch.nn.Sequential) or len(stage) != 2 for stage in stages):
        raise ValueError("ResNet geometry requires four declared two-block stages")
    units = []
    for stage_index, stage in enumerate(stages, 1):
        for block_index, block in enumerate(stage):
            ordinal = 2 * (stage_index - 1) + block_index
            path = f"stage{stage_index}.{block_index}"
            if not all(isinstance(getattr(block, name, None), kind) for name, kind in
                       (("conv1", torch.nn.Conv2d), ("conv2", torch.nn.Conv2d),
                        ("bn1", torch.nn.BatchNorm2d), ("bn2", torch.nn.BatchNorm2d))):
                raise ValueError(f"{path} must contain both convolutions and affine normalization pairs")
            if surface == "residual_block":
                if ordinal not in (0, 1, 3, 5, 7):
                    continue
                if (block.projection is not None or block.conv1.stride != (1, 1)
                        or block.conv2.stride != (1, 1)
                        or block.conv1.in_channels != block.conv2.out_channels):
                    raise ValueError(f"{path} residual_block requires an identity skip")
            domain = _module_indices(path, {}, by_name)
            family = "resnet_basic_block" if surface == "resnet_natural_component" else surface
            label = "basic_block" if surface == "resnet_natural_component" else surface
            units.append(_range_unit(family, f"{label}:stage{stage_index}:{block_index}",
                                     tuple((run.start, run.stop) for run in domain.runs)))
    if surface == "resnet_natural_component":
        classifier = getattr(model, "fc", None)
        if not isinstance(classifier, torch.nn.Linear) or classifier.out_features != 10:
            raise ValueError("ResNet fc must contain ten classifier rows")
        for row, unit in enumerate(_linear_units("linear_row", (("fc", classifier),), by_name)):
            units.append(_NaturalUnit(f"linear_row:{row}", "linear_row", unit.flat_start,
                                      unit.flat_stop, unit.flat_indices, unit.coordinate_cost))
    return tuple(units)


def _surface_units(selector_unit: str, model: torch.nn.Module, parameters: tuple[tuple[str, torch.nn.Parameter], ...], entries: tuple[_Entry, ...], total: int, active_count: object) -> tuple[_NaturalUnit, ...]:
    """Dispatch one selector surface to its direct structure-derived builder."""

    by_name = dict(zip((name for name, _ in parameters), entries, strict=True))
    modules = tuple(model.named_modules())
    backbone = getattr(model, "bert", None)
    if isinstance(backbone, torch.nn.Module) and hasattr(backbone, "encoder"):
        required = "adapter_rank16_block" if isinstance(getattr(model, "adapters", None), torch.nn.ModuleList) else "transformer_natural_component"
        if selector_unit != required:
            raise ValueError(f"BERT selector.unit must be {required}")
    if selector_unit in {"flat_parameter", "parameter", "quantum_parameter"}:
        if selector_unit == "quantum_parameter" and total not in (120, 252):
            raise ValueError("quantum_parameter geometry requires VQC120 or VQC252 coordinates")
        return tuple(_unit(selector_unit, _module_path(name), index, (by_name[name].flat_start + index,)) for name, parameter in parameters for index in range(parameter.numel()))
    if selector_unit == "linear_row":
        units = _linear_units(selector_unit, modules, by_name)
    elif selector_unit == "convnet_natural_component":
        units = tuple(unit for item in modules
                      for unit in (_conv_units("conv_out_channel", (item,), by_name)
                                   + _linear_units("linear_row", (item,), by_name)))
    elif selector_unit == "conv_out_channel":
        convs = [(path, module) for path, module in modules if isinstance(module, torch.nn.Conv2d)]
        linears = [(path, module) for path, module in modules if isinstance(module, torch.nn.Linear)]
        if not convs or not linears or convs[-1][1].out_channels != 32 or linears[0][1].in_features != 32 * 49:
            raise ValueError("conv_out_channel requires the declared 32-channel, 49-pixel final convolution")
        path, conv = convs[-1]
        entry = by_name[f"{path}.weight"]
        bias = by_name.get(f"{path}.bias")
        classifier_path, classifier = linears[0]
        classifier_entry = by_name[f"{classifier_path}.weight"]
        width = conv.weight[0].numel()
        units = []
        for channel in range(32):
            start = entry.flat_start + channel * width
            runs = [(start, start + width)]
            if bias is not None:
                runs.append((bias.flat_start + channel, bias.flat_start + channel + 1))
            runs.extend((classifier_entry.flat_start + row * classifier.in_features + channel * 49,
                         classifier_entry.flat_start + row * classifier.in_features + (channel + 1) * 49)
                        for row in range(classifier.out_features))
            units.append(_range_unit(selector_unit, f"{path}:conv_out_channel:{channel}", runs))
    elif selector_unit in {"attention_head", "transformer_natural_component"}:
        units = _attention_units("attention_head", modules, by_name)
        if selector_unit == "transformer_natural_component":
            units += _ffn_units("ffn_block", modules, by_name)
            units = tuple(sorted(units, key=lambda unit: (
                int(unit.unit_id.split(":")[1]) if unit.unit_id.startswith("layer:") else unit.flat_start,
                unit.family != "attention_head", int(unit.unit_id.rsplit(":", 1)[1]))))
    elif selector_unit == "ffn_block":
        units = _ffn_units(selector_unit, modules, by_name)
    elif selector_unit in {"residual_block", "resnet_natural_component"}:
        units = _resnet_units(selector_unit, model, by_name)
    elif selector_unit == "expert":
        layers = getattr(model, "layers", ())
        if len(layers) != 6:
            raise ValueError("expert geometry requires six declared decoder layers")
        units = []
        for layer in (2, 5):
            experts = getattr(getattr(layers[layer], "ffn", None), "experts", ())
            if len(experts) != 4:
                raise ValueError(f"layers.{layer}.ffn.experts must contain four experts")
            for index, expert in enumerate(experts):
                if not all(isinstance(getattr(expert, name, None), torch.nn.Linear) for name in ("linear1", "linear2")):
                    raise ValueError(f"layers.{layer}.ffn.experts.{index} requires both projections")
                path = f"layers.{layer}.ffn.experts.{index}"
                domain = _module_indices(path, {}, by_name)
                units.append(_range_unit("expert", f"layer:{layer}:expert:{index}",
                                         tuple((run.start, run.stop) for run in domain.runs)))
    elif selector_unit == "embedding_dimension_tile":
        embeddings = [(path, module) for path, module in modules if isinstance(module, torch.nn.Embedding)]
        if len(embeddings) != 2 or any(module.embedding_dim < 64 for _, module in embeddings):
            raise ValueError("embedding_dimension_tile requires two embeddings with at least 64 dimensions")
        units = tuple(_unit(selector_unit, "pair", dimension, tuple(by_name[f"{path}.weight"].flat_start + row * module.embedding_dim + dimension for path, module in embeddings for row in range(module.num_embeddings))) for dimension in range(64))
    elif selector_unit == "adapter_rank16_block":
        adapters = [(path, module) for path, module in modules if isinstance(getattr(module, "down", None), torch.nn.Linear) and isinstance(getattr(module, "up", None), torch.nn.Linear)]
        if not adapters:
            raise ValueError("adapter_rank16_block requires down and up Linear modules")
        units = []
        if len(adapters) != 24:
            raise ValueError("adapter_rank16_block requires 24 declared adapters")
        for adapter_index, (path, module) in enumerate(adapters):
            if module.down.out_features != 64 or module.up.in_features != 64 or module.up.out_features != module.down.in_features:
                raise ValueError(f"{path} requires matching bottleneck-64 adapter projections")
            down = by_name[f"{path}.down.weight"]
            up = by_name[f"{path}.up.weight"]
            bias = by_name.get(f"{path}.down.bias")
            for block in range(4):
                low, high = block * 16, (block + 1) * 16
                runs = [(down.flat_start + low * down.shape[1], down.flat_start + high * down.shape[1])]
                if bias is not None:
                    runs.append((bias.flat_start + low, bias.flat_start + high))
                runs.extend((up.flat_start + row * up.shape[1] + low,
                             up.flat_start + row * up.shape[1] + high) for row in range(up.shape[0]))
                units.append(_range_unit(selector_unit, f"adapter:{adapter_index}:rank16:{block}", runs))
    elif selector_unit in {"vqc_vine_window", "vine_d8_window"}:
        required = 252 if selector_unit == "vqc_vine_window" else 8
        if total != required:
            raise ValueError(f"{selector_unit} geometry requires exactly {required} coordinates")
        if selector_unit == "vqc_vine_window":
            starts = (0, 26, 52, 78, 104, 130, 156, 182, 208, 226)
            return tuple(_unit(selector_unit, "vqc", ordinal, tuple(range(start, start + 26)))
                         for ordinal, start in enumerate(starts))
        if type(active_count) is not int or active_count not in (2, 4):
            raise ValueError("vine_d8_window active_count must be exactly 2 or 4")
        return tuple(_unit(selector_unit, "vqc", start, tuple(range(start, start + active_count))) for start in range(9 - active_count))
    else:
        raise ValueError(f"unsupported CAT selector unit geometry: {selector_unit!r}")
    if not units:
        raise ValueError(f"{selector_unit} found no declared structure")
    return tuple(units)


def _validate_units(units: tuple[_NaturalUnit, ...], total: int, selector_unit: str) -> _CompactIndexDomain:
    """Validate unit costs, bounds, order and permitted overlap."""

    runs: list[_IndexRun] = []
    for unit in units:
        if unit.coordinate_cost != len(unit.flat_indices) or not unit.flat_indices:
            raise ValueError("CAT geometry contains an invalid unit cost")
        domain = compact_domain(unit.flat_indices)
        if domain[0] < 0 or domain[-1] >= total:
            raise ValueError("CAT geometry contains an out-of-bounds coordinate")
        if not unit.forced_active:
            runs.extend(domain.runs)
    runs.sort(key=lambda run: run.start)
    merged: list[_IndexRun] = []
    for run in runs:
        if merged and run.start < merged[-1].stop:
            if selector_unit not in {"vqc_vine_window", "vine_d8_window"}:
                raise ValueError("CAT geometry contains overlapping units")
            merged[-1] = _IndexRun(merged[-1].start, max(merged[-1].stop, run.stop))
        else:
            merged.append(run)
    return _CompactIndexDomain(merged)


def _prepare_geometry(model: torch.nn.Module, device: torch.device, *, selector_unit: str, active_count: object = None) -> _Geometry:
    """Validate physical registered parameters and build persistent geometry buffers."""

    if not isinstance(model, torch.nn.Module):
        raise TypeError("CAT model must be a torch.nn.Module")
    if device.type != "cuda" or device.index is None:
        raise ValueError("CAT configured device must be an indexed CUDA device")
    parameters = tuple(model.named_parameters(remove_duplicate=False))
    if not parameters:
        raise ValueError("CAT requires at least one model parameter")
    seen: list[tuple[torch.nn.Parameter, list[tuple[int, int]]]] = []
    retained: list[tuple[str, torch.nn.Parameter]] = []
    entries: list[_Entry] = []
    offsets: list[tuple[int, int]] = []
    groups: dict[int, str] = {}
    for _, module in model.named_modules():
        for local_name, parameter in module._parameters.items():
            if parameter is None or not parameter.requires_grad:
                continue
            group = "default"
            if isinstance(module, (torch.nn.Linear, torch.nn.Embedding, torch.nn.Conv1d,
                                   torch.nn.Conv2d, torch.nn.Conv3d)):
                if local_name == "weight":
                    group = "decay"
                elif local_name == "bias":
                    group = "no_decay"
            elif isinstance(module, (torch.nn.LayerNorm, torch.nn.modules.batchnorm._BatchNorm)):
                group = "no_decay"
            previous = groups.get(id(parameter))
            if previous is not None and previous != group:
                raise ValueError("tied parameter aliases have conflicting decay roles")
            groups[id(parameter)] = group
    cursor = 0
    for name, parameter in parameters:
        if not isinstance(parameter, torch.nn.Parameter):
            raise TypeError(f"CAT parameter {name!r} is not a torch.nn.Parameter")
        storage_id, intervals = _physical_intervals(parameter)
        alias = False
        for prior, prior_intervals in seen:
            if storage_id != int(prior.untyped_storage().data_ptr()):
                continue
            if _same_physical_view(parameter, prior):
                if not _same_view(parameter, prior):
                    raise ValueError("exact aliases must have consistent requires_grad metadata")
                alias = True
                break
            if _overlap(intervals, prior_intervals):
                raise ValueError("CAT parameters contain overlapping storage views")
        if alias:
            continue
        seen.append((parameter, intervals))
        if parameter.device != device:
            raise ValueError("CAT managed parameters must use the configured device")
        if parameter.dtype != torch.float32:
            raise ValueError("CAT managed parameters must use FP32")
        if not parameter.is_contiguous():
            raise ValueError("CAT managed parameters must be contiguous")
        if not parameter.requires_grad:
            continue
        stop = cursor + int(parameter.numel())
        retained.append((name, parameter))
        entries.append(_Entry(name, len(entries), cursor, stop, tuple(parameter.shape),
                              parameter.dtype, parameter.device, True,
                              parameter_group=groups[id(parameter)]))
        offsets.append((cursor, stop))
        cursor = stop
    if not retained:
        raise ValueError("CAT requires at least one trainable parameter")
    retained_tuple, entries_tuple = tuple(retained), tuple(entries)
    units = _surface_units(selector_unit, model, retained_tuple, entries_tuple, cursor, active_count)
    candidate = _validate_units(units, cursor, selector_unit)
    forced = candidate.complement(cursor)
    active_indices = torch.arange(cursor, dtype=torch.int64, device=device)
    return _Geometry(
        retained_tuple,
        entries_tuple,
        units,
        tuple(offsets),
        cursor,
        cursor,
        _CompactIndexDomain.full(cursor),
        forced,
        candidate,
        active_indices,
        torch.zeros((), dtype=torch.int64, device=device),
        torch.empty(cursor, dtype=torch.int64, device=device),
        torch.zeros((), dtype=torch.int64, device=device),
        torch.zeros(cursor, dtype=torch.float32, device=device),
        {"selector_unit": selector_unit},
        tuple(unit.unit_id for unit in units),
        tuple(unit.family for unit in units),
        tuple(compact_domain(unit.flat_indices).descriptor() for unit in units),
        forced.descriptor(),
        capture_parameter_bindings(model, parameters),
    )
