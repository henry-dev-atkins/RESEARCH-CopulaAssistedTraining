"""Full declared CUDA models exercise canonical setup and its memory bounds."""

from __future__ import annotations

import ctypes
from dataclasses import fields, is_dataclass
import inspect
import time
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cat.coordinates import _prepare_geometry
from cat.index_domain import _CompactIndexDomain as CompactIndexDomain, domains_partition


def test_coordinate_geometry_is_private_setup_state() -> None:
    """Coordinate geometry remains private setup state rather than a public map API."""

    import cat.coordinates as coordinates

    assert not hasattr(coordinates, "Geometry")
    assert coordinates._Geometry.__name__ == "_Geometry"


def test_geometry_has_no_public_map_capability_or_input_surface() -> None:
    """Geometry remains private setup state and is absent from public capability names."""

    import cat.coordinates as coordinates

    public_names = {name for name in vars(coordinates) if not name.startswith("_")}
    assert public_names.isdisjoint({"Geometry", "ParameterMap", "CapabilityDescription", "ExperimentGeometry"})
    assert not hasattr(coordinates, "geometry")
    assert not hasattr(coordinates, "parameter_map")


def test_natural_units_are_parameter_backed_executable_components() -> None:
    """Natural units must own real parameter coordinates and cannot be metadata labels."""

    from experiments.workloads.mnist import MNISTLinear

    model = MNISTLinear().cuda()
    geometry = _prepare_geometry(model, torch.device("cuda:0"), selector_unit="linear_row")
    parameter_ranges = tuple(
        range(start, stop)
        for start, stop in geometry.offsets
    )
    assert geometry.metadata.get("selector_unit") == "linear_row"
    assert all(unit.unit_id == f"linear_row:linear:{index}" for index, unit in enumerate(geometry.units))
    assert all(unit.family == "linear_row" for unit in geometry.units)
    assert all(unit.flat_indices and unit.coordinate_cost == len(unit.flat_indices) for unit in geometry.units)
    parameter_coordinates = set().union(*(set(parameter_range) for parameter_range in parameter_ranges))
    assert all(set(unit.flat_indices).issubset(parameter_coordinates) for unit in geometry.units)
    assert all(not hasattr(unit, "score") for unit in geometry.units)
def test_setup_geometry_materialises_private_kernel_inputs_once() -> None:
    """Setup materialises references, offsets, domains, and component boundaries for kernel use."""

    from experiments.workloads.mnist import MNISTLinear

    model = MNISTLinear().cuda()
    geometry = _prepare_geometry(model, torch.device("cuda:0"), selector_unit="linear_row")
    assert isinstance(geometry.parameters, tuple)
    assert isinstance(geometry.offsets, tuple)
    assert isinstance(geometry.trainable_indices, CompactIndexDomain)
    assert isinstance(geometry.forced_indices, CompactIndexDomain)
    assert isinstance(geometry.candidate_indices, CompactIndexDomain)
    assert isinstance(geometry.units, tuple)
    assert isinstance(geometry.component_ids, tuple)
    assert isinstance(geometry.component_families, tuple)
    assert isinstance(geometry.component_runs, tuple)
    assert isinstance(geometry.forced_runs, tuple)
    for value in (geometry.active_indices, geometry.dormant_indices, geometry.exact_values):
        assert isinstance(value, torch.Tensor)
    assert len(geometry.component_ids) == len(geometry.component_families) == len(geometry.component_runs)


def test_selection_exact_and_application_share_the_setup_geometry() -> None:
    """The CAT builder passes one geometry object through binding, selection, and optimisation."""

    from cat.step import build_cat_step

    source = inspect.getsource(build_cat_step)
    assert source.count("_prepare_geometry(") == 1
    assert "geometry.parameters" in source
    assert "geometry.offsets" in source
    assert "geometry" in source[source.index("return CATStep("):]
    assert "_build_configured_optimiser" in source


def test_cat_step_reuses_checked_geometry_without_reconstruction() -> None:
    """The execution object consumes setup geometry and never prepares a second map per step."""

    from cat.step import CATStep, build_cat_step

    builder_source = inspect.getsource(build_cat_step)
    execution_source = inspect.getsource(CATStep)
    assert builder_source.count("_prepare_geometry(") == 1
    assert "_prepare_geometry(" not in execution_source
    assert "self._geometry" in execution_source
    assert "_geometry.active_indices" in execution_source
    assert "_geometry.dormant_indices" in execution_source


def _config(unit: str, *, rule: str = "sgd") -> Any:
    """Use ordinary typed-option conversion for the actual setup boundary."""
    optimizer = SimpleNamespace(rule=rule, learning_rate=0.01, weight_decay=0.0,
                                weight_decay_mode="none", weight_decay_scope="none",
                                grad_clip_norm=0.0, grad_clip_scope="none",
                                lr_schedule=SimpleNamespace(kind="constant"),
                                momentum=None, beta1=None, beta2=None, eps=None)
    if rule == "conditional_adam":
        optimizer.update(beta1=0.9, beta2=0.999, eps=1e-8)
    return SimpleNamespace(experiment=SimpleNamespace(seed=0),
                           training=SimpleNamespace(max_steps=1, update_rule=None),
                           optimizer=optimizer, cat=SimpleNamespace(
                           enabled=True, active_ratio=1.0, active_count=None, warmup_steps=0,
                           closure="gradient", compute_level="tensor", estimator={"name": "zero"},
                           selector={"name": "random_sparse_architectural", "unit": unit,
                                     "schedule": "global" if unit == "expert" else None},
                           distribution={}))


@pytest.mark.parametrize("name", ("linear", "resnet", "moe"))
def test_private_binding_contract_actual_wrapped_models(name: str) -> None:
    """Actual graph attributes and names survive the concrete workload wrapper."""
    from experiments.workloads._reference import build_public_cat_step
    from experiments.workloads.mnist import MNISTLinear
    from experiments.workloads.cifar10 import CIFAR10ResNet18
    from experiments.workloads.wikitext2 import WikiText2MoE

    constructors = {"linear": MNISTLinear, "resnet": CIFAR10ResNet18,
                    "moe": lambda: WikiText2MoE(root_seed=0, batch_size=1)}
    units = {"linear": "linear_row", "resnet": "resnet_natural_component", "moe": "expert"}
    model = constructors[name]().cuda()
    received = []

    def bind(*fields: tuple) -> None:
        """Retain the actual setup values without converting or renumbering them."""
        received.append(fields)

    step = build_public_cat_step(config=_config(units[name]), model=model,
                                 forward_fn=model, loss_fn=lambda *args, **kwargs: None,
                                 exact_fn=lambda *args, **kwargs: None, planned_steps=1,
                                 bind_coordinate_data=bind)
    assert len(received) == 1 and len(received[0]) == 6
    geometry = step._geometry
    assert not hasattr(step._estimator.runtime, "candidate_indices")
    assert not hasattr(step._selector, "_candidate_set")
    assert not hasattr(step._selector, "_trainable_set")
    assert received[0][0] is geometry.parameters
    assert received[0][1] is geometry.offsets
    assert received[0][2] is geometry.component_ids
    assert received[0][3] is geometry.component_families
    assert received[0][4] is geometry.component_runs
    assert received[0][5] is geometry.forced_runs
    assert tuple(name for name, _ in geometry.parameters) == tuple(name for name, _ in model.named_parameters())


def _setup(model: torch.nn.Module, unit: str, record_property: Any) -> Any:
    """Prepare actual model geometry and record bounded allocation evidence."""
    from experiments.workloads._reference import build_public_cat_step

    model.cuda()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    bound = []
    step = build_public_cat_step(config=_config(unit), model=model,
                                 forward_fn=model, loss_fn=lambda *args, **kwargs: None,
                                 exact_fn=lambda *args, **kwargs: None, planned_steps=1,
                                 bind_coordinate_data=lambda *fields: bound.append(fields))
    geometry = step._geometry
    assert len(bound) == 1 and bound[0][0] is geometry.parameters and bound[0][1] is geometry.offsets
    torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    allocated = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    counters = (ctypes.c_size_t * 10)()
    counters[0] = ctypes.sizeof(counters)
    ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    process = ctypes.c_void_p(ctypes.windll.kernel32.GetCurrentProcess())
    assert ctypes.windll.psapi.GetProcessMemoryInfo(process, ctypes.byref(counters), ctypes.sizeof(counters))
    host_peak = int(counters[1])
    assert elapsed < 300
    assert allocated < 24 * 2**30
    assert host_peak < 12 * 2**30
    record_property("setup_seconds", elapsed)
    record_property("host_peak_bytes", host_peak)
    record_property("cuda_peak_allocated_bytes", allocated)
    record_property("cuda_peak_reserved_bytes", reserved)
    record_property("coordinate_count", geometry.total)
    record_property("component_run_count", sum(len(component.flat_indices.runs) for component in geometry.units))
    record_property("geometry_numeric_bytes", sum(tensor.numel() * tensor.element_size() for tensor in (
        geometry.active_indices, geometry.dormant_indices, geometry.exact_values)))
    assert step._selector.geometry is geometry
    assert not hasattr(step._estimator.runtime, "candidate_indices")
    assert not hasattr(step._selector, "_candidate_set")
    assert not hasattr(step._selector, "_trainable_set")
    containers, numeric_bytes = _retained_storage((geometry, step._selector, step._estimator, bound),
                                                 max(1024, 16 * len(geometry.parameters) + 4 * len(geometry.units)))
    record_property("retained_container_count", containers)
    record_property("retained_numeric_bytes", numeric_bytes)
    assert isinstance(geometry.trainable_indices, CompactIndexDomain)
    assert domains_partition(geometry.trainable_indices, geometry.forced_indices, geometry.candidate_indices)
    assert sum(unit.coordinate_cost for unit in geometry.units) == len(geometry.candidate_indices)
    assert geometry.total == sum(parameter.numel() for _, parameter in geometry.parameters)
    assert all(parameter is dict(model.named_parameters())[name] for name, parameter in geometry.parameters)
    return geometry


@pytest.mark.parametrize("name", ("linear", "student", "mlp", "convnet", "channel", "resnet", "residual"))
def test_real_vision_geometry(name: str, record_property: Any) -> None:
    """Actual vision graphs have complete, disjoint, graph-ordered components."""
    from experiments.workloads.mnist import MNISTLinear, MNISTMLP, MNISTConvNet, StudentMNIST49Linear
    from experiments.workloads.cifar10 import CIFAR10ResNet18

    constructors = {"linear": MNISTLinear, "student": StudentMNIST49Linear,
                    "mlp": MNISTMLP, "convnet": MNISTConvNet, "channel": MNISTConvNet,
                    "resnet": CIFAR10ResNet18, "residual": CIFAR10ResNet18}
    surfaces = {"linear": "linear_row", "student": "linear_row", "mlp": "linear_row",
                "convnet": "convnet_natural_component", "channel": "conv_out_channel",
                "resnet": "resnet_natural_component", "residual": "residual_block"}
    model = constructors[name]()
    geometry = _setup(model, surfaces[name], record_property)
    expected = {"linear": 10, "student": 10, "mlp": 202, "convnet": 122,
                "channel": 32, "resnet": 18, "residual": 5}
    assert len(geometry.units) == expected[name]
    assert all(unit.coordinate_cost == len(unit.flat_indices) for unit in geometry.units)
    assert all(
        set(geometry.units[index].flat_indices).isdisjoint(geometry.units[index + 1].flat_indices)
        for index in range(len(geometry.units) - 1)
    )
    if name in {"linear", "student"}:
        assert tuple(unit.unit_id for unit in geometry.units) == tuple(
            f"linear_row:linear:{index}" for index in range(10)
        )
    elif name == "mlp":
        assert tuple(unit.unit_id for unit in geometry.units) == tuple(
            f"linear_row:{layer}:{index}"
            for layer, width in (("fc1", 128), ("fc2", 64), ("fc3", 10))
            for index in range(width)
        )
    if name == "resnet":
        assert len(geometry.forced_indices) == model.stem_conv.weight.numel() + 128
        for ordinal, unit in enumerate(geometry.units[:8]):
            block = getattr(model, f"stage{ordinal // 2 + 1}")[ordinal % 2]
            assert unit.coordinate_cost == sum(parameter.numel() for parameter in block.parameters())
    elif name == "residual":
        assert tuple(unit.unit_id for unit in geometry.units) == (
            "residual_block:stage1:0", "residual_block:stage1:1", "residual_block:stage2:1",
            "residual_block:stage3:1", "residual_block:stage4:1")
    elif name in {"linear", "student", "mlp", "convnet"}:
        assert len(geometry.forced_indices) == 0


@pytest.mark.parametrize("moe", (False, True))
def test_real_language_geometry(moe: bool, record_property: Any) -> None:
    """Six real decoder layers retain explicit eight-head and expert ownership."""
    from experiments.workloads.wikitext2 import WikiText2Transformer, WikiText2MoE

    model = (WikiText2MoE if moe else WikiText2Transformer)(root_seed=0, batch_size=1)
    geometry = _setup(model, "expert" if moe else "transformer_natural_component", record_property)
    if moe:
        assert tuple(unit.unit_id for unit in geometry.units) == tuple(
            f"layer:{layer}:expert:{expert}" for layer in (2, 5) for expert in range(4))
        offsets = dict(zip((name for name, _ in geometry.parameters), geometry.offsets, strict=True))
        for unit, (layer, expert) in zip(geometry.units, ((layer, expert) for layer in (2, 5)
                                                       for expert in range(4)), strict=True):
            prefix = f"layers.{layer}.ffn.experts.{expert}."
            expected = CompactIndexDomain(offset for name, offset in offsets.items() if name.startswith(prefix))
            assert unit.flat_indices == expected
    else:
        assert len(geometry.units) == 6 * (8 + 16)
        assert tuple(unit.unit_id for unit in geometry.units) == tuple(
            f"layer:{layer}:{family}:{index}" for layer in range(6)
            for family, count in (("attention_head", 8), ("ffn_block", 16)) for index in range(count))
        for layer in range(6):
            _assert_projection_slices(geometry, f"layers.{layer}.attention", f"layers.{layer}.ffn", 8, False)
    assert all(unit.coordinate_cost == len(unit.flat_indices) for unit in geometry.units)


def test_real_bert_full_geometry(record_property: Any) -> None:
    """Full BERT-base uses nested projections and leaves shared parameters forced."""
    from experiments.workloads.glue import BERTGlueModel

    model = BERTGlueModel(task="sst2", checkpoint_dir=None, maximum_batch_size=1)
    geometry = _setup(model, "transformer_natural_component", record_property)
    assert len(geometry.units) == 12 * (12 + 48)
    assert all(unit.family == "attention_head" for unit in geometry.units[:12])
    assert all(unit.family == "ffn_block" for unit in geometry.units[12:60])
    for layer in range(12):
        _assert_projection_slices(geometry, f"bert.encoder.layer.{layer}.attention",
                                  f"bert.encoder.layer.{layer}", 12, True)
    for entry in geometry.entries:
        if entry.name.startswith(("bert.embeddings.", "bert.pooler.", "classifier.")) or "LayerNorm" in entry.name:
            assert entry.flat_start in geometry.forced_indices
            assert entry.flat_stop - 1 in geometry.forced_indices


def test_real_bert_peft_geometry(record_property: Any) -> None:
    """A full frozen backbone owns no CAT coordinates and adapters split four ways."""
    from experiments.workloads.glue import BERTGlueHoulsbyPEFT

    model = BERTGlueHoulsbyPEFT(task="sst2", checkpoint_dir=None, maximum_batch_size=1)
    geometry = _setup(model, "adapter_rank16_block", record_property)
    assert len(geometry.units) == 96
    assert all(not name.startswith("bert.") for name, _ in geometry.parameters)
    assert all(unit.coordinate_cost == 16 * (768 + 1 + 768) for unit in geometry.units)
    offsets = dict(zip((name for name, _ in geometry.parameters), geometry.offsets, strict=True))
    for adapter_index, adapter in enumerate(model.adapters):
        for block in range(4):
            start, stop = block * 16, (block + 1) * 16
            prefix = f"adapters.{adapter_index}"
            down = offsets[prefix + ".down.weight"][0]
            bias = offsets[prefix + ".down.bias"][0]
            up = offsets[prefix + ".up.weight"][0]
            expected = [(down + start * adapter.down.in_features, down + stop * adapter.down.in_features),
                        (bias + start, bias + stop)]
            expected.extend((up + row * adapter.up.in_features + start,
                             up + row * adapter.up.in_features + stop) for row in range(adapter.up.out_features))
            assert geometry.units[adapter_index * 4 + block].flat_indices == CompactIndexDomain(expected)
    assert len(geometry.forced_indices) == 24 * 768 + sum(parameter.numel() for parameter in model.classifier.parameters())


@pytest.mark.parametrize("field", ("conv1", "conv2"))
def test_real_vision_geometry_rejects_strided_identity(field: str) -> None:
    """An identity candidate cannot change spatial size in either convolution."""
    from experiments.workloads.cifar10 import CIFAR10ResNet18

    model = CIFAR10ResNet18().cuda()
    getattr(model.stage1[0], field).stride = (2, 2)
    with pytest.raises(ValueError, match="stage1.0"):
        _prepare_geometry(model, torch.device("cuda:0"), selector_unit="residual_block")


def _assert_projection_slices(geometry: Any, attention: str, ffn: str, heads: int, bert: bool) -> None:
    """Compare every QKV row, O column and FFN tile against parameter dimensions."""
    parameters = dict(geometry.parameters)
    offsets = dict(zip(parameters, geometry.offsets, strict=True))
    layer = int(attention.split(".")[-2])
    units = {unit.unit_id: unit for unit in geometry.units}
    query_prefix = attention + ".self" if bert else attention
    output = attention + (".output.dense" if bert else ".output")
    width = parameters[f"{query_prefix}.query.weight"].shape[0]
    for head in range(heads):
        start, stop = head * (width // heads), (head + 1) * (width // heads)
        expected = []
        for projection in ("query", "key", "value"):
            weight = f"{query_prefix}.{projection}.weight"
            bias = f"{query_prefix}.{projection}.bias"
            columns = parameters[weight].shape[1]
            expected.append((offsets[weight][0] + start * columns, offsets[weight][0] + stop * columns))
            if bias in offsets:
                expected.append((offsets[bias][0] + start, offsets[bias][0] + stop))
        weight = f"{output}.weight"
        rows, columns = parameters[weight].shape
        expected.extend((offsets[weight][0] + row * columns + start,
                         offsets[weight][0] + row * columns + stop) for row in range(rows))
        assert units[f"layer:{layer}:attention_head:{head}"].flat_indices == CompactIndexDomain(expected)
    first = ffn + (".intermediate.dense" if bert else ".linear1")
    second = ffn + (".output.dense" if bert else ".linear2")
    rows, columns = parameters[first + ".weight"].shape
    for tile in range(rows // 64):
        start, stop = tile * 64, (tile + 1) * 64
        expected = [(offsets[first + ".weight"][0] + start * columns,
                     offsets[first + ".weight"][0] + stop * columns)]
        if first + ".bias" in offsets:
            expected.append((offsets[first + ".bias"][0] + start, offsets[first + ".bias"][0] + stop))
        output_rows, output_columns = parameters[second + ".weight"].shape
        expected.extend((offsets[second + ".weight"][0] + row * output_columns + start,
                         offsets[second + ".weight"][0] + row * output_columns + stop)
                        for row in range(output_rows))
        assert units[f"layer:{layer}:ffn_block:{tile}"].flat_indices == CompactIndexDomain(expected)


def _retained_storage(roots: tuple, metadata_bound: int) -> tuple[int, int]:
    """Inspect live setup containers and count unique retained tensor storage."""
    seen: set[int] = set()
    storage: dict[tuple[str, int], int] = {}
    pending = list(roots)
    containers = 0
    while pending:
        value = pending.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        if isinstance(value, torch.Tensor):
            memory = value.untyped_storage()
            storage[(str(value.device), memory.data_ptr())] = memory.nbytes()
        elif isinstance(value, torch.nn.Module) or callable(value):
            continue
        elif isinstance(value, CompactIndexDomain):
            pending.append(value.runs)
        elif isinstance(value, (tuple, list, set, frozenset)):
            containers += 1
            assert len(value) <= metadata_bound or not all(type(item) is int for item in value), "boxed coordinate domain"
            pending.extend(value)
        elif isinstance(value, dict):
            containers += 1
            assert len(value) <= metadata_bound or not all(type(key) is int for key in value), "boxed coordinate map"
            pending.extend(value.values())
        elif is_dataclass(value):
            pending.extend(getattr(value, field.name) for field in fields(value))
        elif hasattr(value, "__dict__"):
            pending.append(vars(value))
    return containers, sum(storage.values())
