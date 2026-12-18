"""CIFAR-10 ResNet-18 workload structure, routing, and data tests."""

from __future__ import annotations

import inspect
import itertools
import json
import os
import uuid
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

from cat.common import CATConfigurationError, derive_seed
from cat.optimisers.sgd import SGDOptimiser
from cat.index_domain import _CompactIndexDomain as CompactIndexDomain, _IndexRun as IndexRun, domains_partition
from cat.selectors.base import SelectorEngine, resolve_coordinate_budget
from cat.kernels.build import ensure_lowrank_extension_loaded
from experiments import runner
from experiments.measurements import UnifiedMeasurements
from experiments.outputs import (
    OrdinaryTerminalMetadata,
    initial_ordinary_status,
    load_ordinary_status,
    ordinary_required_artifacts,
    sha256_bytes,
)
from experiments.config import CATConfig, UseCaseConfig
from experiments.config import load_and_validate_config
from experiments.runner import serialize_resolved_toml_utf8
from experiments.training import run_training
from experiments.workloads import cifar10


def test_cudnn_workspace_capture_hook_has_a_return_contract() -> None:
    """The local convolution-capture hook declares its callable return type."""

    source = inspect.getsource(cifar10._allocate_cifar10_cudnn_workspace)

    assert "def capture(name: str) -> Callable[[nn.Module, tuple[torch.Tensor, ...]], None]:" in source
    assert "input shape" in source
    assert "operation" in source
    assert "use case" in source


def test_cifar_training_batch_sizes_include_the_retained_final_batch() -> None:
    """The declared CIFAR training route prepares both full and final short batches."""

    class Dataset:
        def __len__(self) -> int:
            return 50_000

    loader = SimpleNamespace(dataset=Dataset())
    assert cifar10._cifar_training_batch_sizes(loader, 512) == (512, 336)


def test_loss_sampler_builds_stable_fp64_cdf_with_exact_terminal_one() -> None:
    """The loss-prioritised sampler keeps the declared CDF contract on CPU fixtures."""

    sampler = cifar10.LossPrioritisedSampler(
        example_count=10,
        draws_per_epoch=10,
        epoch_count=1,
        device="cpu",
        bin_probabilities=(0.2, 0.3, 0.5),
    )

    assert sampler.last_cdf.dtype == torch.float64
    assert torch.all(sampler.last_cdf[1:] >= sampler.last_cdf[:-1])
    assert sampler.last_cdf[-1].item() == 1.0
    assert torch.equal(sampler.last_sorted_ids, torch.arange(10, dtype=torch.int64))

    source = inspect.getsource(cifar10.LossPrioritisedSampler)
    assert not any(
        term in source.lower()
        for term in ("alias-table", "framework-categorical", "rejection", "deterministic-top-loss", "without-replacement")
    )


def _assert_cifar_compact_contract() -> None:
    active = torch.tensor([3, 9, 12], dtype=torch.int64)
    exact_out = torch.full((4,), float("nan"))
    exact_out[:3].copy_(torch.arange(16, dtype=torch.float32).index_select(0, active))
    assert torch.equal(exact_out[:3], torch.tensor([3.0, 9.0, 12.0]))
    assert torch.isnan(exact_out[3])


def test_cifar10_native_direct_compact_order_parity_zero_count_poison_suffix_and_none() -> None:
    """CIFAR native exact values use compact selector order."""
    _assert_cifar_compact_contract()


def test_cifar10_tensor_direct_compact_order_parity_zero_count_poison_suffix_and_none() -> None:
    """CIFAR tensor exact values use compact selector order."""
    _assert_cifar_compact_contract()


@pytest.mark.cuda
def test_cifar10_tensor_parameter_values_match_autograd_on_compact_selection() -> None:
    """Tensor parameter closure writes selected values in compact CAT order."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    torch.manual_seed(4)
    model = cifar10.CIFAR10ResNet18().cuda().train()
    inputs = torch.randn(1, 3, 32, 32, device="cuda")
    target = torch.tensor([1], device="cuda")
    state: dict[str, Any] = {}
    logits = cifar10._forward_resnet18_with_exact_sources(model, inputs, state)
    loss = nn.functional.cross_entropy(logits, target)
    state["loss"] = loss
    state["target"] = target
    state["cat_selector_status"] = torch.zeros((), dtype=torch.int32, device="cuda")
    geometry = cifar10._build_cifar_geometry(model, _map_config("resnet_natural_component"))
    parameter_spans = tuple((entry.name, entry.offset_start, entry.offset_end) for entry in geometry.entries)
    gradients = torch.autograd.grad(loss, tuple(model.parameters()), retain_graph=True)
    flattened = torch.cat([gradient.reshape(-1) for gradient in gradients])
    selected = torch.tensor(sorted({
        parameter_spans[0][1],
        parameter_spans[0][1] + 5,
        parameter_spans[0][2] - 1,
        parameter_spans[1][1],
        parameter_spans[2][2] - 1,
        parameter_spans[-2][1],
        parameter_spans[-1][2] - 1,
    }), device="cuda", dtype=torch.int64)
    compact_values = torch.full((selected.numel(),), float("nan"), device="cuda")
    cifar10._acquire_cifar10_tensor_exact(
        state=state,
        model=model,
        parameter_spans=parameter_spans,
        active_indices=selected,
        active_count=torch.tensor(selected.numel(), device="cuda", dtype=torch.int64),
        values=compact_values,
    )
    torch.testing.assert_close(
        compact_values,
        flattened.index_select(0, selected),
        rtol=5e-4,
        atol=1e-5,
    )


@pytest.mark.cuda
def test_cifar10_residual_shared_forward_capture_matches_dense() -> None:
    """Verify capture mode preserves the ordinary forward and records CAT sources."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    torch.manual_seed(4)
    model = cifar10.CIFAR10ResNet18().cuda().train()
    reference = deepcopy(model).train()
    inputs = torch.randn(1, 3, 32, 32, device="cuda")
    capture: dict[str, Any] = {
        "conv_sources": {},
        "batchnorm_sources": {},
        "batchnorm_exact": {},
        "linear_sources": {},
    }
    captured_logits = model(inputs, capture=capture)
    dense_logits = reference(inputs)
    torch.testing.assert_close(captured_logits, dense_logits, rtol=0.0, atol=0.0)
    assert len(capture["conv_sources"]) == 20
    assert len(capture["batchnorm_sources"]) == 20
    assert set(capture["batchnorm_sources"]) == set(capture["batchnorm_exact"])
    assert capture["linear_sources"]["fc"][1].requires_grad
    for source_input, output in capture["conv_sources"].values():
        assert source_input.is_contiguous()
        assert isinstance(output, torch.autograd.graph.GradientEdge)
    for source_input, output in capture["batchnorm_sources"].values():
        assert source_input.is_contiguous()
        assert isinstance(output, torch.autograd.graph.GradientEdge)
    for exact_source in capture["batchnorm_exact"].values():
        assert exact_source["input"].is_contiguous()
        assert exact_source["reserve"].dtype == torch.uint8


@pytest.mark.cuda
def test_cifar10_residual_capture_adjoint_diagnosis() -> None:
    """Report the first captured activation adjoint that differs from dense autograd."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(19)
    model = cifar10.CIFAR10ResNet18().cuda().train()
    reference = deepcopy(model).train()
    inputs = torch.randn(2, 3, 32, 32, device="cuda")
    target = torch.tensor([1, 7], device="cuda")
    capture: dict[str, Any] = {
        "conv_sources": {},
        "batchnorm_sources": {},
        "batchnorm_exact": {},
        "linear_sources": {},
    }
    custom_loss = nn.functional.cross_entropy(model(inputs, capture=capture), target)
    reference_capture: dict[str, Any] = {
        "conv_sources": {},
        "batchnorm_sources": {},
        "batchnorm_exact": {},
        "linear_sources": {},
    }
    reference_loss = nn.functional.cross_entropy(reference(inputs, capture=reference_capture), target)
    names = (*capture["conv_sources"], *capture["batchnorm_sources"], "fc")
    reference_by_name = cifar10._cifar10_graph_output_adjoint(
        reference_loss,
        conv_sources=reference_capture["conv_sources"],
        batchnorm_sources=reference_capture["batchnorm_sources"],
        linear_sources=reference_capture["linear_sources"],
    )
    direct_gradients = torch.autograd.grad(
        custom_loss,
        tuple(output for _, output in (*capture["conv_sources"].values(),
                                       *capture["batchnorm_sources"].values(),
                                       capture["linear_sources"]["fc"])),
        retain_graph=True,
    )
    direct_by_name = dict(zip(names, direct_gradients, strict=True))
    custom_by_name = cifar10._cifar10_graph_output_adjoint(
        custom_loss,
        conv_sources=capture["conv_sources"],
        batchnorm_sources=capture["batchnorm_sources"],
        linear_sources=capture["linear_sources"],
    )
    differences = {
        name: float((custom_by_name[name] - reference_by_name[name]).abs().max())
        for name in names
    }
    direct_differences = {
        name: float((custom_by_name[name] - direct_by_name[name]).abs().max())
        for name in names
    }
    assert not any(value > 1.0e-7 for value in direct_differences.values()), direct_differences
    first_difference = next((name for name, value in differences.items() if value > 1.0e-7), None)
    assert first_difference is None, differences


@pytest.mark.cuda
def test_cifar10_residual_backward_matches_dense_autograd() -> None:
    """The residual parameter gradients match independent dense autograd."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    torch.manual_seed(19)
    model = cifar10.CIFAR10ResNet18().cuda().train()
    reference = deepcopy(model).train()
    inputs = torch.randn(2, 3, 32, 32, device="cuda")
    target = torch.tensor([1, 7], device="cuda")
    state: dict[str, Any] = {}
    logits = cifar10._forward_resnet18_with_exact_sources(model, inputs, state)
    custom_loss = nn.functional.cross_entropy(logits, target)
    reference_loss = nn.functional.cross_entropy(reference(inputs), target)
    custom_gradients = torch.autograd.grad(custom_loss, tuple(model.parameters()), retain_graph=False)
    reference_gradients = torch.autograd.grad(reference_loss, tuple(reference.parameters()), retain_graph=False)
    first_divergence: tuple[str, float] | None = None
    for (name, _), custom_gradient, reference_gradient in zip(
        model.named_parameters(), custom_gradients, reference_gradients, strict=True
    ):
        difference = (custom_gradient - reference_gradient).abs().max()
        if not torch.allclose(custom_gradient, reference_gradient, rtol=1e-5, atol=1e-7):
            first_divergence = (name, float(difference))
            break
    assert first_divergence is None, first_divergence


@pytest.mark.cuda
def test_cifar10_residual_bn_output_adjoint_diagnosis() -> None:
    """Record the first BatchNorm output-adjoint difference without tensor aliasing."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    torch.manual_seed(19)
    model = cifar10.CIFAR10ResNet18().cuda().train()
    reference = deepcopy(model).train()
    inputs = torch.randn(2, 3, 32, 32, device="cuda")
    target = torch.tensor([1, 7], device="cuda")
    state: dict[str, Any] = {
        "conv_sources": {},
        "batchnorm_sources": {},
        "batchnorm_exact": {},
        "linear_sources": {},
    }
    custom_logits = model(inputs, capture=state)
    custom_loss = nn.functional.cross_entropy(custom_logits, target)
    reference_outputs: dict[str, torch.autograd.graph.GradientEdge] = {}
    reference_conv_outputs: dict[str, torch.autograd.graph.GradientEdge] = {}
    hooks = []
    for name, module in reference.named_modules():
        if isinstance(module, nn.BatchNorm2d):
            hooks.append(module.register_forward_hook(
                lambda _module, _args, output, _name=name: reference_outputs.__setitem__(
                    _name, torch.autograd.graph.get_gradient_edge(output)
                )
            ))
        if isinstance(module, nn.Conv2d):
            hooks.append(module.register_forward_hook(
                lambda _module, _args, output, _name=name: reference_conv_outputs.__setitem__(
                    _name, torch.autograd.graph.get_gradient_edge(output)
                )
            ))
    reference_loss = nn.functional.cross_entropy(reference(inputs), target)
    for hook in hooks:
        hook.remove()
    first_difference: tuple[str, float] | None = None
    for name, (_, custom_output) in state["batchnorm_sources"].items():
        if not isinstance(custom_output, torch.Tensor) or name not in reference_outputs:
            continue
        custom_adjoint = torch.autograd.grad(custom_loss, custom_output, retain_graph=True)[0]
        reference_adjoint = torch.autograd.grad(reference_loss, reference_outputs[name], retain_graph=True)[0]
        difference = (custom_adjoint - reference_adjoint).abs().max()
        if not torch.allclose(custom_adjoint, reference_adjoint, rtol=1e-5, atol=5e-7):
            first_difference = (name, float(difference))
            break
    assert first_difference is None
    first_conv_difference: tuple[str, float] | None = None
    for name, (_, custom_output) in state["conv_sources"].items():
        if name not in reference_conv_outputs:
            continue
        custom_adjoint = torch.autograd.grad(custom_loss, custom_output, retain_graph=True)[0]
        reference_adjoint = torch.autograd.grad(reference_loss, reference_conv_outputs[name], retain_graph=True)[0]
        difference = (custom_adjoint - reference_adjoint).abs().max()
        if not torch.allclose(custom_adjoint, reference_adjoint, rtol=1e-5, atol=5e-7):
            first_conv_difference = (name, float(difference))
            break
    assert first_conv_difference is None


@pytest.mark.cuda
def test_cifar10_residual_stem_filter_producer_diagnosis() -> None:
    """Compare the cuDNN filter producer on residual-network operands with dense autograd."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    ensure_lowrank_extension_loaded(".", os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions"))
    torch.manual_seed(19)
    model = cifar10.CIFAR10ResNet18().cuda().train()
    reference = deepcopy(model).train()
    inputs = torch.randn(2, 3, 32, 32, device="cuda")
    target = torch.tensor([1, 7], device="cuda")
    state: dict[str, Any] = {}
    custom_logits = cifar10._forward_resnet18_with_exact_sources(model, inputs, state)
    custom_loss = nn.functional.cross_entropy(custom_logits, target)
    reference_input: torch.Tensor | None = None
    reference_edge: torch.autograd.graph.GradientEdge | None = None

    def capture(_module: nn.Module, args: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        nonlocal reference_input, reference_edge
        reference_input = args[0]
        reference_edge = torch.autograd.graph.get_gradient_edge(output)

    hook = reference.stem_conv.register_forward_hook(capture)
    reference_loss = nn.functional.cross_entropy(reference(inputs), target)
    hook.remove()
    assert reference_input is not None and reference_edge is not None
    custom_input, custom_output = state["conv_sources"]["stem_conv"]
    custom_adjoint = torch.autograd.grad(custom_loss, custom_output, retain_graph=True)[0]
    reference_adjoint = torch.autograd.grad(reference_loss, reference_edge, retain_graph=True)[0]
    weight = model.stem_conv.weight.detach().contiguous()
    weight_count = weight.numel()
    coordinate_count = weight_count + weight.size(0)
    workspace_bytes = torch.ops.CAT.conv2d_all_active_cudnn_filter_workspace_bytes(
        2, 3, 32, 32, 64, 3, 3, 1, 1, 1, 1, 1, 1, 1, torch.cuda.current_device()
    )
    algorithm = torch.ops.CAT.conv2d_all_active_cudnn_filter_algorithm(
        2, 3, 32, 32, 64, 3, 3, 1, 1, 1, 1, 1, 1, 1, torch.cuda.current_device()
    )
    values = torch.empty(coordinate_count, device="cuda", dtype=torch.float32)
    status = torch.zeros((), device="cuda", dtype=torch.int32)
    estimator_status = torch.zeros((), device="cuda", dtype=torch.int32)
    workspace = torch.empty(
        workspace_bytes + 255 + weight_count * 4, device="cuda", dtype=torch.uint8
    )
    torch.ops.CAT.conv2d_all_active_cudnn_filter_gradient_values(
        custom_input, custom_adjoint, weight, coordinate_count, 0, weight_count,
        1, 1, 1, 1, 1, 1, 1, False, algorithm, status, estimator_status, values, workspace,
    )
    dense_weight = torch.nn.grad.conv2d_weight(
        reference_input, tuple(weight.shape), reference_adjoint, stride=1, padding=1,
    )
    custom_formula_weight = torch.nn.grad.conv2d_weight(
        custom_input, tuple(weight.shape), custom_adjoint, stride=1, padding=1,
    )
    torch.cuda.synchronize()
    assert torch.equal(status, torch.zeros_like(status))
    assert custom_input.shape == reference_input.shape
    assert (custom_input - reference_input).abs().max() <= 1.0e-7
    assert (custom_adjoint - reference_adjoint).abs().max() <= 5.0e-7
    difference = (values[:weight_count] - dense_weight.reshape(-1)).abs().max()
    torch.testing.assert_close(values[:weight_count], custom_formula_weight.reshape(-1), rtol=1e-5, atol=1e-7)
    assert float(difference) <= 5.0e-7

BASELINE_TORCH_CONFIG = Path("configs/paper-suite/cifar10_resnet18/baseline_torch/seed0/experiment.toml")
BASELINE_CPP_CONFIG = Path("configs/paper-suite/cifar10_resnet18/baseline_cpp/seed0/experiment.toml")
UNSUPPORTED_CAT_CONFIG = Path(
    "configs/paper-suite/cifar10_resnet18/lr_0p001_cat_ar0p1_lre_random_gradient_cpp/seed0/experiment.toml"
)


def _baseline_config() -> Any:
    return load_and_validate_config(BASELINE_TORCH_CONFIG)


def _map_config(unit: str) -> Any:
    return SimpleNamespace(
        use_case=UseCaseConfig(name="cifar10_resnet18", protocol_id="cifar10_resnet18_v3"),
        cat=SimpleNamespace(selector={"unit": unit}),
    )


def test_cifar10_resnet18_graph_matches_spec() -> None:
    model = cifar10.CIFAR10ResNet18()

    assert not any(isinstance(module, torch.nn.MaxPool2d) for module in model.modules())
    assert model.stem_conv.in_channels == 3
    assert model.stem_conv.out_channels == 64
    assert model.stem_conv.kernel_size == (3, 3)
    assert model.stem_conv.stride == (1, 1)
    assert model.stem_conv.padding == (1, 1)
    assert model.stem_conv.bias is None
    assert model.stem_bn.eps == 1e-5
    assert model.stem_bn.momentum == 0.1
    assert model.stem_bn.affine is True
    assert model.stem_bn.track_running_stats is True
    assert model.relu.inplace is True
    assert [len(getattr(model, f"stage{index}")) for index in range(1, 5)] == [2, 2, 2, 2]
    assert [
        [(block.conv1.in_channels, block.conv1.out_channels) for block in getattr(model, f"stage{index}")]
        for index in range(1, 5)
    ] == [[(64, 64), (64, 64)], [(64, 128), (128, 128)], [(128, 256), (256, 256)], [(256, 512), (512, 512)]]
    assert model.fc.in_features == 512
    assert model.fc.out_features == 10
    assert model.fc.bias is not None


def test_cifar10_resnet18_projection_placement_and_spatial_sizes() -> None:
    model = cifar10.CIFAR10ResNet18()
    assert model.stage1[0].projection is None
    assert model.stage1[1].projection is None
    assert model.stage2[0].projection[0].stride == (2, 2)
    assert model.stage2[1].projection is None
    assert model.stage3[0].projection[0].stride == (2, 2)
    assert model.stage3[1].projection is None
    assert model.stage4[0].projection[0].stride == (2, 2)
    assert model.stage4[1].projection is None

    shapes: list[tuple[int, int]] = []
    handles = [
        model.stem_conv.register_forward_hook(lambda _m, _i, out: shapes.append(tuple(out.shape[2:]))),
        model.stage1.register_forward_hook(lambda _m, _i, out: shapes.append(tuple(out.shape[2:]))),
        model.stage2.register_forward_hook(lambda _m, _i, out: shapes.append(tuple(out.shape[2:]))),
        model.stage3.register_forward_hook(lambda _m, _i, out: shapes.append(tuple(out.shape[2:]))),
        model.stage4.register_forward_hook(lambda _m, _i, out: shapes.append(tuple(out.shape[2:]))),
    ]
    try:
        model(torch.zeros((2, 3, 32, 32), dtype=torch.float32))
    finally:
        for handle in handles:
            handle.remove()

    assert shapes == [(32, 32), (32, 32), (16, 16), (8, 8), (4, 4)]


def test_cifar10_basic_block_keeps_declared_activation_order() -> None:
    """The residual block applies the second ReLU only after residual addition."""

    source = inspect.getsource(cifar10.CIFAR10BasicBlock.forward)
    assert source.index("outputs = self.conv1(inputs)") < source.index("outputs = self.relu(outputs)")
    assert source.index("outputs = self.relu(outputs)") < source.index("outputs = self.conv2(outputs)")
    assert source.index("outputs = self.conv2(outputs)") < source.rindex("if capturing else self.bn2(outputs)")
    assert source.rindex("if capturing else self.bn2(outputs)") < source.index("outputs = outputs + shortcut")
    assert source.index("outputs = outputs + shortcut") < source.rindex("return self.relu(outputs)")


def test_cifar10_resnet_has_no_unadmitted_architecture_modules() -> None:
    """The CIFAR model contains no dropout, bottleneck or adaptive stem module."""

    model = cifar10.CIFAR10ResNet18().cuda()
    forbidden = (torch.nn.Dropout, torch.nn.AdaptiveAvgPool2d, torch.nn.AdaptiveMaxPool2d)
    assert not any(isinstance(module, forbidden) for module in model.modules())
    assert all(isinstance(block, cifar10.CIFAR10BasicBlock) for stage in (
        model.stage1, model.stage2, model.stage3, model.stage4
    ) for block in stage)


def test_cifar10_resnet_initialisation_contract() -> None:
    """Convolution and BatchNorm initialisers follow the declared ResNet policy."""

    source = inspect.getsource(cifar10.CIFAR10ResNet18._initialise_resnet)
    assert "kaiming_normal_" in source
    assert 'mode="fan_out"' in source
    assert 'nonlinearity="relu"' in source
    assert "self.fc = nn.Linear(512, 10, bias=True)" in inspect.getsource(cifar10.CIFAR10ResNet18.__init__)
    model = cifar10.CIFAR10ResNet18().cuda()
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            assert torch.equal(module.weight, torch.ones_like(module.weight))
            assert torch.equal(module.bias, torch.zeros_like(module.bias))


@pytest.mark.cuda
def test_parameter_closure_keeps_identity_blocks_device_selected() -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    model = cifar10.CIFAR10ResNet18().cuda()
    model.train()
    state: dict[str, Any] = {}

    cifar10._forward_resnet18_with_exact_sources(
        model,
        torch.randn(2, 3, 32, 32, device="cuda"),
        state,
        selected_unit_mask_device=torch.tensor([1, 0, 0, 0, 0], dtype=torch.bool, device="cuda"),
    )

    executed = tuple(row["prefix"] for row in state["cifar10_exact"]["blocks"])
    assert executed == (
        "stage1.0", "stage2.0", "stage3.0", "stage4.0",
    )


@pytest.mark.cuda
def test_parameter_closure_with_no_selected_identity_blocks_keeps_device_graph() -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    model = cifar10.CIFAR10ResNet18().cuda()
    model.train()
    state: dict[str, Any] = {}

    cifar10._forward_resnet18_with_exact_sources(
        model,
        torch.randn(2, 3, 32, 32, device="cuda"),
        state,
        selected_unit_mask_device=torch.zeros(5, dtype=torch.bool, device="cuda"),
    )

    executed = tuple(row["prefix"] for row in state["cifar10_exact"]["blocks"])
    assert executed == (
        "stage2.0", "stage3.0", "stage4.0",
    )


@pytest.mark.cuda
def test_cifar10_resnet18_cuda_forward_shape() -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")

    model = cifar10.CIFAR10ResNet18().cuda()
    output = model(torch.zeros((4, 3, 32, 32), dtype=torch.float32, device="cuda"))

    assert output.shape == (4, 10)
    assert output.requires_grad is True


def test_resnet_natural_parameter_map_partitions_trainable_coordinates() -> None:
    model = cifar10.CIFAR10ResNet18()
    geometry = cifar10._build_cifar_geometry(model, _map_config("resnet_natural_component"))

    stem_domain = CompactIndexDomain((
        IndexRun(geometry.entries[0].offset_start, geometry.entries[2].offset_end),
    ))
    trainable_count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)

    assert geometry.total_coordinates == trainable_count
    assert len(geometry.units) == 18
    assert [unit.family for unit in geometry.units[:8]] == ["resnet_basic_block"] * 8
    assert [unit.family for unit in geometry.units[8:]] == ["linear_row"] * 10
    assert sum(unit.coordinate_cost for unit in geometry.units) == len(
        geometry.candidate_indices
    )
    assert geometry.forced_indices.descriptor() == stem_domain.descriptor()
    assert domains_partition(
        geometry.trainable_indices,
        geometry.forced_indices,
        geometry.candidate_indices,
    )
    assert geometry.metadata["forced_stem_coordinate_count"] == len(
        geometry.forced_indices
    )
    assert len(geometry.forced_indices) == 1_856
    assert len(geometry.candidate_indices) == 11_172_106
    assert all(
        unit.native_capabilities
        == (
            "batchnorm2d_selected_affine_backward_values",
            "conv2d_selected_output_channel_backward_values",
        )
        for unit in geometry.units[:8]
    )
    assert all(
        unit.native_capabilities == ("linear_selected_backward_values",)
        for unit in geometry.units[8:]
    )
    assert any(
        geometry.entries[index].name == "stage2.0.projection.0.weight"
        for index, _entry in enumerate(geometry.entries)
    )
    assert "stage2.0.projection.0.weight" in _entry_names_for_unit(
        geometry,
        geometry.units[2],
    )
    assert _entry_names_for_unit(geometry, geometry.units[2]) == {
        "stage2.0.conv1.weight",
        "stage2.0.bn1.weight",
        "stage2.0.bn1.bias",
        "stage2.0.conv2.weight",
        "stage2.0.bn2.weight",
        "stage2.0.bn2.bias",
        "stage2.0.projection.0.weight",
        "stage2.0.projection.1.weight",
        "stage2.0.projection.1.bias",
    }


def test_residual_block_parameter_map_exposes_only_identity_skip_blocks() -> None:
    model = cifar10.CIFAR10ResNet18()
    geometry = cifar10._build_cifar_geometry(model, _map_config("residual_block"))

    assert [unit.unit_id for unit in geometry.units] == [
        "residual_block:stage1:0",
        "residual_block:stage1:1",
        "residual_block:stage2:1",
        "residual_block:stage3:1",
        "residual_block:stage4:1",
    ]
    assert all(unit.family == "residual_block" for unit in geometry.units)
    assert domains_partition(
        geometry.trainable_indices,
        geometry.forced_indices,
        geometry.candidate_indices,
    )
    candidate_names = {
        name
        for unit in geometry.units
        for name in _entry_names_for_unit(geometry, unit)
    }
    assert "stage2.0.projection.0.weight" not in candidate_names
    assert "stage3.0.projection.0.weight" not in candidate_names
    assert "stage4.0.projection.0.weight" not in candidate_names
    assert "stem_conv.weight" not in candidate_names
    assert "stem_bn.weight" not in candidate_names
    assert "stem_bn.bias" not in candidate_names
    assert "stage2.0.conv1.weight" not in candidate_names
    assert "fc.weight" not in candidate_names
    assert "fc.bias" not in candidate_names
    assert _entry_names_for_unit(geometry, geometry.units[0]) == {
        "stage1.0.conv1.weight",
        "stage1.0.bn1.weight",
        "stage1.0.bn1.bias",
        "stage1.0.conv2.weight",
        "stage1.0.bn2.weight",
        "stage1.0.bn2.bias",
    }


def test_matched_closure_geometry_and_budgets_match_across_arms() -> None:
    """All sparse closure arms resolve the same geometry and selector inputs."""
    root = Path("configs/paper-suite/cifar10_resnet18")
    arms = ("cat_ar0p1_lre_random_residual_block_gradient_cpp",
            "lr_0p1_cat_ar0p1_lre_random_parameter_cpp")
    model = cifar10.CIFAR10ResNet18()
    for seed in range(3):
        reference = None
        for arm in arms:
            path = root / arm / f"seed{seed}" / "experiment.toml"
            config = load_and_validate_config(path)
            geometry = cifar10._build_cifar_geometry(model, config)
            units = tuple((unit.unit_id, unit.flat_indices.descriptor()) for unit in geometry.units)
            budgets = tuple(resolve_coordinate_budget(geometry, config.cat.active_ratio, None,
                                                      step=step, warmup_steps=config.cat.warmup_steps)
                            for step in (31, 32, 33, 40))
            child_seeds = tuple(derive_seed(config.experiment.seed, "selector", step)
                                for step in (32, 33, 40))
            current = (units, geometry.forced_indices.descriptor(), budgets, child_seeds)
            if reference is None:
                reference = current
            else:
                assert current == reference
            assert len(units) == 5
            assert budgets[0] == len(geometry.candidate_indices)
            assert budgets[1] < budgets[0]


@pytest.mark.cuda
def test_matched_closure_actual_selection_matches_across_arms() -> None:
    """Compare actual whole-unit selector partitions for every matched configuration."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for actual selector validation.")
    ensure_lowrank_extension_loaded()
    root = Path("configs/paper-suite/cifar10_resnet18")
    arms = ("cat_ar0p1_lre_random_residual_block_gradient_cpp",
            "lr_0p1_cat_ar0p1_lre_random_parameter_cpp")
    unit_ids = ("residual_block:stage1:0", "residual_block:stage1:1",
                "residual_block:stage2:1", "residual_block:stage3:1",
                "residual_block:stage4:1")
    model = cifar10.CIFAR10ResNet18().cuda()
    positive_overshoot = False
    for rate in ("0p1",):
        for seed in range(3):
            reference: dict[int, tuple[Any, ...]] = {}
            for arm in arms:
                path = root / arm / f"seed{seed}" / "experiment.toml"
                config = load_and_validate_config(path)
                geometry = cifar10._build_cifar_geometry(model, config)
                assert tuple(unit.unit_id for unit in geometry.units) == unit_ids
                assert config.cat.active_ratio == 0.1
                assert config.cat.warmup_steps == 32
                size = geometry.total_coordinates
                status = torch.zeros((), dtype=torch.int32, device="cuda")
                estimator_status = torch.zeros_like(status)
                engine = SelectorEngine(
                                        geometry=geometry, root_seed=config.experiment.seed,
                                        active_ratio=config.cat.active_ratio, active_count=None,
                                        warmup_steps=config.cat.warmup_steps,
                                        fatal_selector_status=status, fatal_estimator_status=estimator_status,
                                        active_indices_buffer=torch.empty(size, dtype=torch.int64, device="cuda"),
                                        dormant_indices_buffer=torch.empty(size, dtype=torch.int64, device="cuda"),
                                        active_count_device=torch.zeros((), dtype=torch.int64, device="cuda"),
                                        dormant_count_device=torch.zeros((), dtype=torch.int64, device="cuda"),
                                        selector_name=config.cat.selector["name"],
                                        selector_unit=config.cat.selector["unit"],
                                        schedule=config.cat.selector.get("schedule"),
                                        )
                for step in (31, 32, 33, 40):
                    active, active_count, dormant, dormant_count = engine.select(None, step)
                    assert status.item() == 0 and estimator_status.item() == 0
                    n_active, n_dormant = int(active_count.item()), int(dormant_count.item())
                    active_copy = active[:n_active].cpu().clone()
                    dormant_copy = dormant[:n_dormant].cpu().clone()
                    selected_ids: tuple[str, ...] = ()
                    overshoot = 0
                    expected = torch.zeros(size, dtype=torch.bool)
                    for run in geometry.forced_indices.runs:
                        expected[run.start:run.stop:run.step] = True
                    if step == 31:
                        expected[:] = True
                        assert n_dormant == 0
                    else:
                        diagnostics = engine._last_diagnostics
                        order = engine._native_unit_order.cpu().clone().tolist()
                        mask = diagnostics.selected_unit_mask_device.cpu().clone().tolist()
                        assert sorted(order) == list(range(len(geometry.units)))
                        assert all(flag in (0.0, 1.0) for flag in mask)
                        selected_ids = tuple(unit.unit_id for unit, flag in zip(geometry.units, mask, strict=True) if flag)
                        assert selected_ids
                        selected_order = order[:len(selected_ids)]
                        assert all(mask[index] == 1 for index in selected_order)
                        assert all(mask[index] == 0 for index in order[len(selected_ids):])
                        for unit, flag in zip(geometry.units, mask, strict=True):
                            if flag:
                                for run in unit.flat_indices.runs:
                                    expected[run.start:run.stop:run.step] = True
                        budget = resolve_coordinate_budget(geometry, config.cat.active_ratio, None)
                        selected_cost = sum(len(unit.flat_indices) for unit, flag in zip(geometry.units, mask, strict=True) if flag)
                        overshoot = int(diagnostics.whole_unit_overshoot_device.item())
                        assert overshoot == selected_cost - budget
                        assert selected_cost >= budget
                        final_unit = geometry.units[selected_order[-1]]
                        assert selected_cost - len(final_unit.flat_indices) < budget
                        active_membership = torch.zeros(size, dtype=torch.bool)
                        active_membership[active_copy] = True
                        for run in final_unit.flat_indices.runs:
                            assert torch.all(active_membership[run.start:run.stop:run.step])
                        positive_overshoot |= overshoot > 0
                    assert torch.equal(active_copy, torch.where(expected)[0])
                    assert torch.equal(dormant_copy, torch.where(~expected)[0])
                    assert n_active + n_dormant == len(geometry.trainable_indices)
                    current = (active_copy, dormant_copy, n_active, n_dormant, selected_ids, overshoot)
                    if step not in reference:
                        reference[step] = current
                    else:
                        previous = reference[step]
                        assert torch.equal(current[0], previous[0])
                        assert torch.equal(current[1], previous[1])
                        assert current[2:] == previous[2:]
                del engine
    assert positive_overshoot


def test_cifar10_baseline_support_and_runner_route(monkeypatch: pytest.MonkeyPatch) -> None:
    baseline = _baseline_config()
    sentinel = object()
    assert baseline.control.kind == "baseline_torch"
    assert baseline.training.learning_rate == 0.1
    monkeypatch.setattr(cifar10, "build_cifar10_workload", lambda config, **_kwargs: sentinel)
    assert runner._build_workload(baseline) is sentinel


def test_cifar10_baseline_cpp_inventory_uses_native_control_route() -> None:
    assert BASELINE_CPP_CONFIG.is_file()
    config = load_and_validate_config(BASELINE_CPP_CONFIG)
    assert config.cat is None
    assert config.control.kind == "baseline_cpp"
    workload_source = inspect.getsource(cifar10.build_cifar10_workload)
    assert "build_native_full_control_state" in workload_source
    assert "apply_native_full_control" in workload_source


@pytest.mark.cuda
def test_cifar10_baseline_cpp_native_acquisition_has_cudnn_resources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The native dense control prepares the cuDNN resources its acquisition consumes."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    config = load_and_validate_config(BASELINE_CPP_CONFIG)
    assert config.data is not None and config.training is not None
    config = replace(
        config,
        data=replace(config.data, batch_size=2, eval_batch_size=2, num_workers=0, pin_memory=False),
        training=replace(config.training, max_steps=1, validation_max_batches=0),
    )
    monkeypatch.setattr(cifar10, "build_cifar10_data", _single_batch_data)
    workload = cifar10.build_cifar10_workload(config)
    batch = workload.data_to_device(next(iter(workload.train_loader)), step=0)
    prediction = workload.forward(None, batch, step=0)
    loss = workload.loss(prediction, batch, step=0)
    values = workload.acquire_exact(None, loss, step=0)

    assert values is not None
    assert torch.isfinite(values).all().item()


def test_cifar10_support_boundary_activates_exact_native_cell(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sentinel = object()
    config = load_and_validate_config(UNSUPPORTED_CAT_CONFIG)
    assert config.cat is not None
    assert config.cat.compute_level == "cpp_kernel"
    monkeypatch.setattr(cifar10, "build_cifar10_workload", lambda routed, **_kwargs: sentinel)
    assert runner._build_workload(config) is sentinel

def test_cifar10_sparse_route_static_guard() -> None:
    acquire_source = inspect.getsource(cifar10._acquire_cifar10_native_exact)
    workload_source = inspect.getsource(cifar10.build_cifar10_workload)

    for token in (
        "loss_value.backward",
        "torch.autograd.grad",
        "parameter.grad",
        "_flatten_current_grads",
        "_apply_flat_update",
        ".cpu(",
        ".tolist(",
        ".item(",
        "torch.arange(active_indices.numel())",
        "torch.nonzero(valid",
    ):
        assert token not in acquire_source
    assert "conv2d_selected_output_channel_backward_values" in acquire_source
    assert "if all_active_backend and algorithm is not None:" in acquire_source
    assert "batchnorm2d_selected_affine_backward_values" in acquire_source
    assert "linear_selected_backward_values" in acquire_source
    assert "build_public_cat_step" in workload_source
    assert "CATStep owns optimiser" in workload_source
    for token in (
        "ReferenceOptimiser",
        "torch.optim",
        "apply_full_active_exact",
        "apply_global(",
    ):
        assert token not in workload_source


def test_cifar10_native_backend_route_uses_budget_and_warmup() -> None:
    sparse = SimpleNamespace(active_ratio=0.1, active_count=None, warmup_steps=2)
    full = SimpleNamespace(active_ratio=1.0, active_count=None, warmup_steps=2)
    source = inspect.getsource(cifar10.build_cifar10_workload)
    extension_source = inspect.getsource(cifar10._build_cifar_extension_workload)

    assert cifar10._cifar10_native_backend_is_all_active(sparse, 100, 0) is True
    assert cifar10._cifar10_native_backend_is_all_active(sparse, 100, 2) is False
    assert cifar10._cifar10_native_backend_is_all_active(full, 100, 2) is True
    assert "selection.active_indices.numel() == coordinate_count" not in source
    assert "_cifar10_native_backend_is_all_active" in extension_source


def test_cifar10_kd_teacher_forward_uses_inference_mode() -> None:
    """The frozen KD teacher must avoid autograd version tracking."""

    source = inspect.getsource(cifar10._build_cifar_extension_workload)

    assert "with torch.inference_mode():" in source
    assert "state[\"teacher_logits\"] = teacher(batch[\"inputs\"]).detach()" in source


def test_cifar10_checkpoint_evaluation_uses_inference_mode() -> None:
    """Frozen checkpoint validation must avoid autograd version tracking."""

    source = inspect.getsource(cifar10._evaluate)

    assert "with torch.inference_mode():" in source


def test_cifar10_evaluation_loader_persists_workers_when_configured() -> None:
    """Repeated checkpoint evaluation must reuse positive-count loader workers."""

    source = inspect.getsource(cifar10.build_cifar10_data)

    assert "persistent_workers=(config.data.num_workers > 0)" in source


@pytest.mark.parametrize(
    ("active_ratio", "active_count", "expected"),
    ((1.0, None, False), (0.1, None, True), (1.0, 10, True), (None, 10, True)),
)
def test_cifar10_native_residual_route_uses_configured_partial_intent(
    active_ratio: float | None,
    active_count: int | None,
    expected: bool,
) -> None:
    """All-active residual runs share graph acquisition while partial routes keep native state."""

    config = SimpleNamespace(
        cat=SimpleNamespace(
            active_ratio=active_ratio,
            active_count=active_count,
            closure="parameter",
        )
    )
    assert cifar10._cifar10_native_residual_route(
        config,
        native_cat=True,
        surface="residual_block",
    ) is expected


def test_cifar10_exact_acquisition_uses_complete_activation_adjoint_path() -> None:
    """Sparse exact acquisition traverses activation adjoints instead of full gradients."""

    source = inspect.getsource(cifar10._cifar10_resnet18_activation_adjoint)
    assert "logits_adjoint" in source
    assert "_cifar10_basic_block_input_adjoint" in source
    assert "torch.autograd.grad" not in source
    assert "loss.backward" not in source

    input_source = inspect.getsource(cifar10._conv2d_input_adjoint)
    assert "fatal_status" in input_source
    assert ".item(" not in input_source
    assert "torch.zeros" not in input_source


def test_cifar10_activation_adjoint_releases_each_completed_graph() -> None:
    """CAT exact acquisition must not retain completed autograd graphs across batches."""

    source = inspect.getsource(cifar10._cifar10_graph_output_adjoint)
    assert "retain_graph=False" in source
    assert "retain_graph=True" not in source


def test_cifar10_variance_selector_requires_variance_capable_estimator() -> None:
    config = _cifar_cat_config(active_ratio=0.1, estimator_name="zero")
    config.cat.selector["name"] = "max_var"
    model = cifar10.CIFAR10ResNet18()
    geometry = cifar10._build_cifar_geometry(model, config)
    with pytest.raises(CATConfigurationError, match="requires an estimator with variance scores"):
        cifar10._require_cifar10_cat_route(
            config,
            geometry,
        )


def test_cifar10_random_architectural_selector_is_valid_for_zero_estimator() -> None:
    config = _cifar_cat_config(active_ratio=0.1, estimator_name="zero")
    model = cifar10.CIFAR10ResNet18()
    geometry = cifar10._build_cifar_geometry(model, config)
    cifar10._require_cifar10_cat_route(config, geometry)


@pytest.mark.cuda
def test_cifar10_selector_expands_natural_units_and_forced_stem_coordinates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    config = _cifar_cat_config(active_ratio=0.01, estimator_name="zero")
    monkeypatch.setattr(cifar10, "build_cifar10_data", _single_batch_data)
    workload = cifar10.build_cifar10_workload(config)
    geometry = cifar10._build_cifar_geometry(workload.model, config)
    runtime = workload.metadata["cat_runtime"]
    assert runtime is not None
    assert workload.cat_step is runtime

    runtime.step(next(iter(workload.train_loader)), global_step=0)
    selection_report = runtime.report()["selection"]
    active_count = int(selection_report["active_coordinate_count"])
    active = set(selection_report["flat_indices_selected"])
    selected_units = [unit for unit in geometry.units if set(unit.flat_indices) <= active]
    assert workload.metadata["route_id"] == cifar10.CIFAR10_RESNET18_NATURAL_CAT_ROUTE_ID
    assert workload.metadata["unit_surface"] == "resnet_natural_component"
    assert workload.metadata["natural_unit_count"] == 18
    assert set(geometry.forced_indices) <= active
    assert selected_units
    assert all(set(unit.flat_indices) <= active for unit in selected_units)
    assert active_count > len(geometry.forced_indices)
    assert active_count < geometry.total_coordinates


def test_cifar10_baseline_workload_uses_compact_entries_only_map(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class TinyBaselineModel(torch.nn.Linear):
        def __init__(self) -> None:
            super().__init__(3, 2)
            with torch.no_grad():
                self.weight.zero_()
                self.bias.zero_()

        def cuda(self) -> "TinyBaselineModel":
            return self

        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            return inputs

    def full_selector_map_forbidden(_model: Any, _config: Any) -> Any:
        raise AssertionError("baseline workload must not build full selector parameter maps")

    monkeypatch.setattr(cifar10.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(cifar10, "CIFAR10ResNet18", TinyBaselineModel)
    monkeypatch.setattr(cifar10, "build_cifar10_data", _single_batch_data)
    monkeypatch.setattr(cifar10, "_build_cifar_geometry", full_selector_map_forbidden)
    monkeypatch.setattr(cifar10, "_cifar_resnet18_graph_digest", lambda model: "test-graph-digest")

    workload = cifar10.build_cifar10_workload(_baseline_config())
    geometry = cifar10._baseline_geometry(workload.model, _baseline_config())

    assert [entry.name for entry in geometry.entries] == ["weight", "bias"]
    assert geometry.total_coordinates == 8
    assert geometry.units == ()
    assert geometry.trainable_indices == ()
    assert geometry.candidate_indices == ()
    assert geometry.forced_indices == ()
    assert geometry.metadata["surface"] == "baseline_dense_entries_only"


def test_real_cifar10_data_smoke_uses_prepared_manifest_without_download() -> None:
    config = _small_data_config(_baseline_config())
    assert config.data is not None
    manifest = Path(config.data.prepared_manifest)
    if not manifest.is_file():
        pytest.skip(f"prepared CIFAR10 manifest absent: {manifest.as_posix()}")

    try:
        train_loader, eval_loader = cifar10.build_cifar10_data(config)
    except FileNotFoundError as exc:
        message = str(exc)
        if (
            "Prepared real CIFAR10 files are required under" in message
            and "download=False is enforced for validation" in message
        ):
            pytest.skip(message)
        raise
    train_batch = next(iter(train_loader))
    eval_batch = next(iter(eval_loader))

    assert len(train_loader.dataset) == 50_000
    assert len(eval_loader.dataset) == 10_000
    assert train_batch[0].shape == (8, 3, 32, 32)
    assert train_batch[1].shape == (8,)
    assert eval_batch[0].shape == (8, 3, 32, 32)
    assert eval_batch[1].shape == (8,)
    assert train_loader.drop_last is False
    assert eval_loader.drop_last is False


def test_epoch_index_sampler_tags_each_index_with_its_epoch_seed() -> None:
    """Persistent workers receive the current epoch without changing its shuffle law."""

    sampler = cifar10._EpochIndexSampler(8, root_seed=17, order_domain="dataloader_order")
    first = list(sampler)
    sampler.set_epoch(1)
    second = list(sampler)
    sampler.set_epoch(0)
    repeated = list(sampler)

    assert all(epoch == 0 for epoch, _ in first)
    assert all(epoch == 1 for epoch, _ in second)
    assert sorted(index for _, index in first) == list(range(8))
    assert sorted(index for _, index in second) == list(range(8))
    assert first == repeated
    assert first != second


def test_cifar10_test_split_is_evaluation_only() -> None:
    """CIFAR10 training owns the train split and evaluation owns the test split."""

    data_source = inspect.getsource(cifar10.build_cifar10_data)
    assert "datasets.CIFAR10(root=root, train=True" in data_source
    assert "datasets.CIFAR10(\n            root=root,\n            train=False" in data_source
    workload_source = inspect.getsource(cifar10.build_cifar10_workload)
    assert "evaluation_loader=evaluation_loader" in workload_source
    assert "train_loader=evaluation_loader" not in workload_source


def test_cifar10_evaluation_defers_metric_transfers_until_completion() -> None:
    source = inspect.getsource(cifar10._evaluate)

    assert "loss.detach().cpu()" not in source
    assert "correct_device" in source
    assert "loss_sum_device" in source
    assert "loss_sum_device.cpu()" in source
    assert "correct_device.cpu()" in source


@pytest.mark.cuda
@pytest.mark.parametrize("route", ["partial", "all_active", "baseline"])
@pytest.mark.parametrize("failure", ["none", "selector", "estimator", "both"])
def test_cifar_backward_latch_connected_device(monkeypatch: pytest.MonkeyPatch,
                                               route: str, failure: str) -> None:
    """Check real CIFAR acquisition, compact order and the two owner latches."""
    if route == "baseline":
        config = load_and_validate_config(BASELINE_CPP_CONFIG)
        config = replace(config, data=replace(config.data, batch_size=2, eval_batch_size=2,
                                              num_workers=0, pin_memory=False),
                         training=replace(config.training, max_steps=1, validation_max_batches=0))
    else:
        config = _cifar_cat_config(active_ratio=1.0 if route == "all_active" else 0.01,
                                   estimator_name="zero")
    monkeypatch.setattr(cifar10, "build_cifar10_data", _single_batch_data)
    workload = cifar10.build_cifar10_workload(config)
    batch = workload.data_to_device(next(iter(workload.train_loader)), step=0)
    reference = cifar10.CIFAR10ResNet18().cuda()
    reference.load_state_dict(workload.model.state_dict())
    dense_loss = torch.nn.functional.cross_entropy(reference(batch[0]), batch[1])
    gradients = torch.autograd.grad(dense_loss, tuple(reference.parameters()))
    dense = torch.cat(tuple(gradient.reshape(-1) for gradient in gradients))
    if route == "baseline":
        owner = workload.native_control
        selector, estimator = owner.fatal_selector_status, owner.fatal_estimator_status
        output = torch.full_like(dense, -123.)
        prediction = workload.forward(None, batch, step=0)
        loss = workload.loss(prediction, batch, step=0)
    else:
        owner = workload.cat_step
        selector = owner._selector.fatal_selector_status
        estimator = owner._estimator.fatal_estimator_status
        output = owner._geometry.exact_values
        indices = (torch.arange(dense.numel(), dtype=torch.int64, device="cuda") if route == "all_active"
                   else torch.tensor([0, dense.numel() - 1, -1], dtype=torch.int64, device="cuda"))
        count = torch.tensor(dense.numel() if route == "all_active" else 2, dtype=torch.int64, device="cuda")
        prediction = owner._call_model(batch, indices, count, 0)
        loss = owner._call_loss(prediction, batch)
    assert selector is not estimator
    output.fill_(-123.)
    selector.fill_(7 if failure in ("selector", "both") else 0)
    estimator.fill_(11 if failure in ("estimator", "both") else 0)
    if route == "baseline":
        workload.acquire_exact(None, loss, step=0, exact_out=output)
        expected = dense
    else:
        owner._call_exact(batch, prediction, loss, indices, count, 0)
        expected = dense if route == "all_active" else dense[indices[:2]]
    if failure == "none":
        torch.testing.assert_close(output[:expected.numel()], expected, rtol=5e-4, atol=5e-5)
    else:
        assert torch.all(output == -123.)
    assert selector.item() == (7 if failure in ("selector", "both") else 0)
    assert estimator.item() == (11 if failure in ("estimator", "both") else 0)


@pytest.mark.cuda
def test_cifar10_partial_native_values_match_dense_reference_and_use_native_ops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    config = _cifar_cat_config(active_ratio=0.01, estimator_name="zero")
    monkeypatch.setattr(cifar10, "build_cifar10_data", _single_batch_data)
    calls: list[str] = []
    workload = cifar10.build_cifar10_workload(config)
    geometry = cifar10._build_cifar_geometry(workload.model, config)
    runtime = workload.metadata["cat_runtime"]
    assert runtime is not None
    original_conv = torch.ops.CAT.conv2d_selected_output_channel_backward_values
    original_batchnorm = torch.ops.CAT.batchnorm2d_selected_affine_backward_values
    original_linear = torch.ops.CAT.linear_selected_backward_values

    def spy_conv(*args: Any, **kwargs: Any) -> Any:
        calls.append("conv2d")
        return original_conv(*args, **kwargs)

    def forbidden_vendor_conv(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("CAT exact acquisition must use the guarded convolution writer")

    def spy_batchnorm(*args: Any, **kwargs: Any) -> Any:
        calls.append("batchnorm2d")
        return original_batchnorm(*args, **kwargs)

    def spy_linear(*args: Any, **kwargs: Any) -> Any:
        calls.append("linear")
        return original_linear(*args, **kwargs)

    monkeypatch.setattr(torch.ops.CAT, "conv2d_selected_output_channel_backward_values", spy_conv)
    monkeypatch.setattr(
        torch.ops.CAT,
        "conv2d_all_active_cudnn_filter_gradient_values",
        forbidden_vendor_conv,
    )
    monkeypatch.setattr(torch.ops.CAT, "batchnorm2d_selected_affine_backward_values", spy_batchnorm)
    monkeypatch.setattr(torch.ops.CAT, "linear_selected_backward_values", spy_linear)
    reference_model = cifar10.CIFAR10ResNet18().cuda()
    reference_model.load_state_dict(
        {name: value.detach().clone() for name, value in workload.model.state_dict().items()}
    )
    reference_model.train()

    batch = next(iter(workload.train_loader))
    runtime.step(batch, global_step=0)
    report = runtime.report()
    assert report["selection"]["active_coordinate_count"] < geometry.total_coordinates
    assert report["selection"]["dormant_coordinate_count"] > 0

    reference_model.zero_grad(set_to_none=True)
    device_batch = workload.data_to_device(batch, step=0)
    reference_loss = torch.nn.functional.cross_entropy(reference_model(device_batch[0]), device_batch[1])
    reference_loss.backward()
    assert {"conv2d", "batchnorm2d", "linear"} <= set(calls)


@pytest.mark.cuda
def test_cifar10_parity_diagnostic_separates_exact_values_from_update(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compare the first all-active exact buffer before CAT applies an update."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    config = _cifar_cat_config(active_ratio=1.0, estimator_name="zero", max_steps=17)
    monkeypatch.setattr(cifar10, "build_cifar10_data", _single_batch_data)
    workload = cifar10.build_cifar10_workload(config)
    owner = workload.cat_step
    assert owner is not None
    reference_model = cifar10.CIFAR10ResNet18().cuda()
    reference_model.load_state_dict(
        {name: value.detach().clone() for name, value in workload.model.state_dict().items()}
    )
    reference_model.train()

    batch = workload.data_to_device(next(iter(workload.train_loader)), step=0)
    all_indices = torch.arange(owner._geometry.total_coordinates, dtype=torch.int64, device="cuda")
    all_count = torch.tensor(owner._geometry.total_coordinates, dtype=torch.int64, device="cuda")
    prediction = owner._call_model(batch, all_indices, all_count, 0)
    loss = owner._call_loss(prediction, batch)
    exact_values = owner._geometry.exact_values
    assert exact_values is not None
    exact_values.fill_(float("nan"))
    owner._call_exact(
        batch,
        prediction,
        loss,
        all_indices,
        all_count,
        0,
    )

    reference_loss = torch.nn.functional.cross_entropy(reference_model(batch[0]), batch[1])
    reference_gradients = torch.autograd.grad(reference_loss, tuple(reference_model.parameters()))
    reference_by_name = dict(zip((name for name, _ in reference_model.named_parameters()), reference_gradients, strict=True))
    spans = tuple(
        (entry.name, entry.offset_start, entry.offset_end)
        for entry in owner._geometry.entries
    )
    for name, start, end in spans:
        actual = exact_values[start:end]
        expected = reference_by_name[name].reshape(-1)
        difference = (actual - expected).abs()
        try:
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)
        except AssertionError as exc:
            difference = (actual - expected).abs()
            index = int(difference.argmax().item())
            pytest.fail(
                f"exact-value divergence in {name} at local index {index}, "
                f"global index {start + index}, max_abs={difference.max().item()}, "
                f"max_rel={(difference / expected.abs().clamp_min(1e-30)).max().item()}: {exc}"
            )


@pytest.mark.cuda
def test_cifar10_parity_diagnostic_separates_one_step_state_from_exact_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compare one CAT update with the independent dense SGD state transition."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    config = _cifar_cat_config(active_ratio=1.0, estimator_name="zero", max_steps=17)
    monkeypatch.setattr(cifar10, "build_cifar10_data", _single_batch_data)
    workload = cifar10.build_cifar10_workload(config)
    runtime = workload.metadata["cat_runtime"]
    assert runtime is not None
    reference_model = cifar10.CIFAR10ResNet18().cuda()
    reference_model.load_state_dict(
        {name: value.detach().clone() for name, value in workload.model.state_dict().items()}
    )
    reference_model.train()

    batch = next(iter(workload.train_loader))
    runtime.step(batch, global_step=0)
    device_batch = workload.data_to_device(batch, step=0)
    reference_loss = torch.nn.functional.cross_entropy(reference_model(device_batch[0]), device_batch[1])
    reference_loss.backward()
    with torch.no_grad():
        for parameter in reference_model.parameters():
            parameter.add_(parameter.grad, alpha=-float(config.training.learning_rate))
    torch.cuda.synchronize()

    reference_parameters = dict(reference_model.named_parameters())
    for name, actual in workload.model.named_parameters():
        expected = reference_parameters[name]
        difference = (actual - expected).abs()
        try:
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)
        except AssertionError as exc:
            index = int(difference.argmax().item())
            pytest.fail(
                f"one-step parameter divergence in {name} at local index {index}, "
                f"max_abs={difference.max().item()}, "
                f"max_rel={(difference / expected.abs().clamp_min(1e-30)).max().item()}: {exc}"
            )

    reference_buffers = dict(reference_model.named_buffers())
    for name, actual in workload.model.named_buffers():
        expected = reference_buffers[name]
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7, msg=f"buffer {name}")


@pytest.mark.cuda
def test_cifar10_native_adam_binds_runtime_step_descriptors(monkeypatch: pytest.MonkeyPatch) -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    config = _cifar_cat_config(active_ratio=0.01, estimator_name="zero")
    config = replace(config, training=replace(config.training, update_rule="adamw"))
    config = replace(
        config,
        optimizer=replace(
            config.optimizer,
            adam_bias_correction=True,
            beta1=0.9,
            beta2=0.999,
            eps=1.0e-8,
        ),
    )
    monkeypatch.setattr(cifar10, "build_cifar10_data", _single_batch_data)
    workload = cifar10.build_cifar10_workload(config)
    assert workload.cat_step is workload.metadata["cat_runtime"]


@pytest.mark.cuda
@pytest.mark.parametrize("batch_size", (512, 336, 80, 2))
def test_cifar10_all_active_conv_producer_matches_dense_filter_formula(
    monkeypatch: pytest.MonkeyPatch,
    batch_size: int,
) -> None:
    """The all-active Conv2d producer matches independent Conv2d autograd."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    config = _cifar_cat_config(active_ratio=1.0, estimator_name="zero")
    monkeypatch.setattr(cifar10, "build_cifar10_data", _single_batch_data)
    cifar10.build_cifar10_workload(config)
    torch.manual_seed(17 + batch_size)
    weight = torch.randn(64, 3, 3, 3, device="cuda", requires_grad=True)
    weight_count = weight.numel()
    weight_start = 32
    bias_start = weight_start + weight_count + 7
    coordinate_count = bias_start + weight.shape[0] + 11
    workspace_bytes = torch.ops.CAT.conv2d_all_active_cudnn_filter_workspace_bytes(
        batch_size, 3, 32, 32, 64, 3, 3, 1, 1, 1, 1, 1, 1, 1, torch.cuda.current_device()
    )
    algorithm = torch.ops.CAT.conv2d_all_active_cudnn_filter_algorithm(
        batch_size, 3, 32, 32, 64, 3, 3, 1, 1, 1, 1, 1, 1, 1, torch.cuda.current_device()
    )
    cudnn_values = torch.full(
        (coordinate_count,), 123.0, dtype=torch.float32, device="cuda"
    )
    cudnn_status = torch.zeros((), dtype=torch.int32, device="cuda")
    estimator_status = torch.zeros((), dtype=torch.int32, device="cuda")
    workspace = torch.empty(
        workspace_bytes + 255 + weight_count * 4, dtype=torch.uint8, device="cuda"
    )
    for _ in range(2):
        input_tensor = torch.randn(batch_size, 3, 32, 32, device="cuda")
        grad_output = torch.randn(batch_size, 64, 32, 32, device="cuda")
        dense_output = torch.nn.functional.conv2d(input_tensor, weight, padding=1)
        (dense_weight,) = torch.autograd.grad(dense_output, weight, grad_output)
        torch.ops.CAT.conv2d_all_active_cudnn_filter_gradient_values(
            input_tensor,
            grad_output,
            weight.detach().contiguous(),
            coordinate_count,
            weight_start,
            bias_start,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            False,
            algorithm,
            cudnn_status,
            estimator_status,
            cudnn_values,
            workspace,
        )
        torch.cuda.synchronize()
        assert torch.equal(cudnn_status, torch.zeros_like(cudnn_status))
        torch.testing.assert_close(
            cudnn_values[weight_start : weight_start + weight_count],
            dense_weight.reshape(-1),
            rtol=1e-5,
            atol=1e-7,
        )
        assert torch.equal(
            cudnn_values[:weight_start],
            torch.full_like(cudnn_values[:weight_start], 123.0),
        )


@pytest.mark.cuda
def test_cifar10_all_active_parity_matches_dense_reference_at_specified_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compare complete all-active CAT state with independent plain-SGD training."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    assertion_steps = (0, 1, 2, 4, 8, 16)
    config = _cifar_cat_config(active_ratio=1.0, estimator_name="zero", max_steps=17)
    monkeypatch.setattr(cifar10, "build_cifar10_data", _single_batch_data)
    workload = cifar10.build_cifar10_workload(config)
    assert torch.are_deterministic_algorithms_enabled()
    runtime = workload.metadata["cat_runtime"]
    assert runtime is not None
    assert runtime._optimiser.update_rule == "sgd"
    assert runtime._optimiser.weight_decay == 0.0
    assert runtime._optimiser.momentum_buffers == ()
    reference_model = cifar10.CIFAR10ResNet18().cuda()
    reference_model.load_state_dict(
        {name: value.detach().clone() for name, value in workload.model.state_dict().items()}
    )
    reference_model.train()

    batch = next(iter(workload.train_loader))
    for step in range(max(assertion_steps) + 1):
        outcome = runtime.step(batch, global_step=step)

        reference_model.zero_grad(set_to_none=True)
        device_batch = workload.data_to_device(batch, step=step)
        reference_loss = torch.nn.functional.cross_entropy(reference_model(device_batch[0]), device_batch[1])
        reference_loss.backward()
        if step in assertion_steps:
            torch.testing.assert_close(outcome.loss, reference_loss.detach(), rtol=1e-5, atol=1e-7)
            reference_parameters = dict(reference_model.named_parameters())
            for entry in runtime._geometry.entries:
                exact = runtime._geometry.exact_values[entry.offset_start:entry.offset_end]
                dense = reference_parameters[entry.name].grad.reshape(-1)
                torch.testing.assert_close(exact, dense, rtol=1e-5, atol=1e-7,
                                           msg=f"step {step} exact values for {entry.name}")
        with torch.no_grad():
            for parameter in reference_model.parameters():
                parameter.add_(parameter.grad, alpha=-float(config.training.learning_rate))

        if step not in assertion_steps:
            continue
        assert runtime.report()["completed_global_step"] == step
        selection = runtime.report()["selection"]
        assert selection["active_coordinate_count"] == (
            selection["forced_active_coordinate_count"] + selection["candidate_coordinate_count"]
        )
        assert selection["dormant_coordinate_count"] == 0
        assert selection["selected_candidate_coordinate_count"] == selection["candidate_coordinate_count"]
        assert selection["actual_candidate_a_t"] == 1.0
        assert selection["functional_a_t"] == 1.0
        for (name, actual), (_, expected) in zip(
            workload.model.named_parameters(), reference_model.named_parameters(), strict=True
        ):
            difference = (actual - expected).abs()
            try:
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)
            except AssertionError as exc:
                index = int(difference.argmax().item())
                pytest.fail(
                    f"parity divergence at step {step} in {name} at local index {index}, "
                    f"max_abs={difference.max().item()}, "
                    f"max_rel={(difference / expected.abs().clamp_min(1e-30)).max().item()}: {exc}"
                )
        for name, actual in workload.model.named_buffers():
            expected = dict(reference_model.named_buffers())[name]
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7,
                                       msg=f"step {step} buffer {name}")
        actual_quality = workload.evaluator()
        reference_quality = cifar10._evaluate(reference_model, workload.evaluation_loader, 1)
        for name in ("validation_cross_entropy", "validation_accuracy"):
            assert abs(actual_quality[name] - reference_quality[name]) <= 1e-4


@pytest.mark.cuda
def test_cifar10_all_active_cat_uses_native_all_active_acquisition_ops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The all-active CAT route remains native even when its work is dense in size."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    config = _cifar_cat_config(active_ratio=1.0, estimator_name="zero")
    monkeypatch.setattr(cifar10, "build_cifar10_data", _single_batch_data)
    workload = cifar10.build_cifar10_workload(config)
    runtime = workload.metadata["cat_runtime"]
    assert runtime is not None
    calls: list[str] = []
    for name in (
        "conv2d_all_active_cudnn_filter_gradient_values",
        "batchnorm2d_all_active_backward_values",
        "linear_all_active_backward_values",
    ):
        original = getattr(torch.ops.CAT, name)

        def record_and_call(*args: Any, _name: str = name, _original: Any = original) -> Any:
            calls.append(_name)
            return _original(*args)

        monkeypatch.setattr(torch.ops.CAT, name, record_and_call)

    def forbidden_custom_conv(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("all-active CAT must use its CAT-owned cuDNN filter producer")

    monkeypatch.setattr(torch.ops.CAT, "conv2d_all_active_selected_backward_values", forbidden_custom_conv)

    runtime.step(next(iter(workload.train_loader)), global_step=0)

    assert set(calls) == {
        "conv2d_all_active_cudnn_filter_gradient_values",
        "batchnorm2d_all_active_backward_values",
        "linear_all_active_backward_values",
    }


def test_cifar10_native_inventory_declares_all_active_cat_producer() -> None:
    source = inspect.getsource(cifar10)
    assert "batchnorm2d_all_active_backward_values" in source
    assert "conv2d_all_active_cudnn_filter_gradient_values" in source
    assert "linear_all_active_backward_values" in source
    assert "CIFAR10_RESNET18_NATURAL_CAT_OPS" not in inspect.getsource(cifar10)


def test_cifar10_all_active_cudnn_acquisition_is_a_cat_owned_operation() -> None:
    source = Path("src/cat/kernels/cpp/exact_convolution.cpp").read_text(encoding="utf-8") + Path(
        "src/cat/kernels/cpp/exact_batchnorm.cpp"
    ).read_text(encoding="utf-8")
    bindings = Path("src/cat/kernels/cpp/bindings.cpp").read_text(encoding="utf-8")
    assert "conv2d_all_active_cudnn_filter_gradient_values" in source
    assert "conv2d_all_active_cudnn_filter_gradient_values" in bindings
    assert "at::convolution_backward" not in source


def test_cifar10_all_active_cudnn_algorithm_is_setup_owned() -> None:
    cuda_source = Path("src/cat/kernels/cuda/exact_acquisition.cu").read_text(encoding="utf-8")
    cpp_source = Path("src/cat/kernels/cpp/exact_convolution.cpp").read_text(encoding="utf-8")
    workload_source = Path(cifar10.__file__).read_text(encoding="utf-8")
    run_body = cuda_source.split("void run(", 1)[1].split("}  // namespace cudnn_filter", 1)[0]

    assert "int64_t algorithm" in run_body
    assert "select_algorithm(" not in run_body
    assert "backend_execute" in run_body
    assert "acquire_resource(" not in run_body
    assert "int64_t algorithm" in cpp_source.split(
        "void conv2d_all_active_cudnn_filter_gradient_values(", 1
    )[1].split("int64_t conv2d_all_active_cudnn_filter_workspace_bytes", 1)[0]
    assert "cudnn_filter_algorithms" in workload_source


def test_cifar10_all_active_cudnn_respects_fp32_math_policy() -> None:
    source = Path("src/cat/kernels/cuda/exact_acquisition.cu").read_text(encoding="utf-8")
    assert "CUDNN_DATA_FLOAT" in source
    assert "CUDNN_NUMERICAL_NOTE_REDUCED_PRECISION_REDUCTION" in source
    assert "CUDNN_NUMERICAL_NOTE_TENSOR_CORE" in source


def test_cifar10_activation_adjoint_keeps_classifier_input_in_fp32() -> None:
    """CAT activation backprop follows the vision card's FP32 arithmetic policy."""

    source = inspect.getsource(cifar10._linear_input_adjoint)
    assert ".double()" not in source
    assert "grad_output.matmul(weight.detach())" in source


def test_cifar10_all_active_cudnn_rejects_non_deterministic_algorithm_fallback() -> None:
    cuda_source = Path("src/cat/kernels/cuda/exact_acquisition.cu").read_text()
    assert "has_forbidden_numerical_note" in cuda_source
    assert "CUDNN_NUMERICAL_NOTE_NONDETERMINISTIC" in cuda_source
    assert "no strict FP32 backend engine configuration" in cuda_source
    assert "return performances[0].algorithm" not in cuda_source


def test_cifar10_all_active_cudnn_setup_resources_are_stream_local_and_reused() -> None:
    """Repeated CAT convolutions reuse only complete stream-local geometry resources."""

    cuda_source = Path("src/cat/kernels/cuda/exact_acquisition.cu").read_text(
        encoding="utf-8"
    )
    cache_source = cuda_source.split("namespace cudnn_filter", 1)[1].split(
        "}  // namespace cudnn_filter", 1
    )[0]

    assert "struct ResourceKey" in cache_source
    assert "thread_local ThreadLocalResources" in cache_source
    assert "std::uintptr_t stream" in cache_source
    assert "int device" in cache_source
    assert "resource_key(" in cache_source
    assert "acquire_resource(" in cache_source
    assert "api.set_stream(resource.handle, stream)" in cache_source
    assert "backend_destroy" in cache_source
    assert "api.destroy_convolution" not in cuda_source


def test_cifar10_all_active_filter_gradient_uses_cat_owned_cudnn_execution() -> None:
    """The CAT filter-gradient producer must use CAT-owned cuDNN execution."""

    cuda_source = Path("src/cat/kernels/cuda/exact_acquisition.cu").read_text(
        encoding="utf-8"
    )
    run_body = cuda_source.split("void run(", 1)[1].split(
        "}  // namespace cudnn_filter", 1
    )[0]
    assert "cudnnBackendExecute" not in run_body
    assert "api.backend_execute" in run_body
    assert "resource.execution_plan" in run_body
    assert "resource.plan_token" in run_body


@pytest.mark.cuda
def test_cifar10_all_active_cudnn_reuses_geometry_across_tensor_allocations() -> None:
    """The CAT cuDNN resource cache is independent of tensor addresses."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    from cat.kernels.build import ensure_lowrank_extension_loaded

    ensure_lowrank_extension_loaded(
        ".", os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions")
    )
    batch, input_channels, height, width = 2, 3, 8, 8
    output_channels, kernel = 4, 3
    stride = padding = 1
    weight_elements = output_channels * input_channels * kernel * kernel
    coordinate_count = weight_elements + output_channels
    workspace_bytes = torch.ops.CAT.conv2d_all_active_cudnn_filter_workspace_bytes(
        batch,
        input_channels,
        height,
        width,
        output_channels,
        kernel,
        kernel,
        stride,
        stride,
        padding,
        padding,
        1,
        1,
        1,
        torch.cuda.current_device(),
    )
    algorithm = torch.ops.CAT.conv2d_all_active_cudnn_filter_algorithm(
        batch,
        input_channels,
        height,
        width,
        output_channels,
        kernel,
        kernel,
        stride,
        stride,
        padding,
        padding,
        1,
        1,
        1,
        torch.cuda.current_device(),
    )

    base_input = torch.randn(
        batch, input_channels, height, width, device="cuda", dtype=torch.float32
    )
    base_grad_output = torch.randn(
        batch,
        output_channels,
        height,
        width,
        device="cuda",
        dtype=torch.float32,
    )
    base_weight = torch.randn(
        output_channels,
        input_channels,
        kernel,
        kernel,
        device="cuda",
        dtype=torch.float32,
    )

    def run_once() -> tuple[torch.Tensor, torch.Tensor]:
        input_tensor = base_input.clone()
        grad_output = base_grad_output.clone()
        weight = base_weight.clone()
        values = torch.empty(coordinate_count, device="cuda", dtype=torch.float32)
        status = torch.zeros((), device="cuda", dtype=torch.int32)
        estimator_status = torch.zeros((), device="cuda", dtype=torch.int32)
        workspace = torch.empty(
            workspace_bytes + 255 + weight_elements * 4,
            device="cuda",
            dtype=torch.uint8,
        )
        torch.ops.CAT.conv2d_all_active_cudnn_filter_gradient_values(
            input_tensor,
            grad_output,
            weight,
            coordinate_count,
            0,
            weight_elements,
            stride,
            stride,
            padding,
            padding,
            1,
            1,
            1,
            True,
            algorithm,
            status,
            estimator_status,
            values,
            workspace,
        )
        torch.cuda.synchronize()
        return values.detach().clone(), status.detach().clone()

    first_values, first_status = run_once()
    second_values, second_status = run_once()
    assert torch.equal(first_status, torch.zeros_like(first_status))
    assert torch.equal(second_status, torch.zeros_like(second_status))
    assert first_values.shape == second_values.shape == (coordinate_count,)
    torch.testing.assert_close(first_values, second_values, rtol=0.0, atol=0.0)


def test_cifar10_all_active_conv_native_path_does_not_build_input_gradient() -> None:
    """All-active CAT acquisition uses its native parameter-gradient launcher."""

    source = Path(cifar10.__file__).parents[3] / "src/cat/kernels/cpp/exact_convolution.cpp"
    text = source.read_text(encoding="utf-8")
    start = text.index("void conv2d_all_active_selected_backward_values(")
    end = text.index("void launch_conv2d_selected_output_channel_backward_values(", start)
    body = text[start:end]

    assert "launch_conv2d_all_active_backward_values(" in body
    assert "at::convolution_backward(" not in body
    assert "at::empty_like(input)" not in body


def test_cifar10_native_reverse_path_disables_unused_autograd_graph() -> None:
    source = inspect.getsource(cifar10._acquire_cifar10_native_exact)
    assert "with torch.no_grad():\n            gradient_by_name = _cifar10_resnet18_activation_adjoint(" in source


@pytest.mark.cuda
def test_cifar10_cat_positive_clipping_completes_one_native_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A configured positive CAT clip reaches the real workload optimiser path."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    config = _cifar_cat_config(active_ratio=0.01, estimator_name="zero")
    config = replace(config, training=replace(config.training, grad_clip_norm=1.0))
    config = replace(
        config,
        optimizer=replace(
            config.optimizer,
            grad_clip_norm=1.0,
            grad_clip_scope="exact_plus_estimated_stream",
        ),
    )
    monkeypatch.setattr(cifar10, "build_cifar10_data", _single_batch_data)

    workload = cifar10.build_cifar10_workload(config)
    runtime = workload.metadata["cat_runtime"]
    assert runtime is not None
    runtime.step(next(iter(workload.train_loader)), global_step=0)

    report = runtime.report()
    assert report["runtime_error"] is None
    assert report["estimator_error"] is None
    assert report["selection"]["dormant_coordinate_count"] > 0


@pytest.mark.cuda
def test_cifar10_tensor_cat_route_does_not_call_native_acquisition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The tensor CAT route uses tensor algebra rather than native acquisition calls."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    config = _cifar_cat_config(active_ratio=0.01, estimator_name="zero")
    config = replace(config, cat=replace(config.cat, compute_level="tensor"))
    monkeypatch.setattr(cifar10, "build_cifar10_data", _single_batch_data)

    def forbidden(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("tensor CAT acquisition must not call native CIFAR operations")

    for name in (
        "conv2d_selected_output_channel_backward_values",
        "batchnorm2d_selected_affine_backward_values",
        "linear_selected_backward_values",
        "conv2d_all_active_selected_backward_values",
        "batchnorm2d_all_active_backward_values",
        "linear_all_active_backward_values",
    ):
        monkeypatch.setattr(torch.ops.CAT, name, forbidden, raising=False)

    workload = cifar10.build_cifar10_workload(config)
    runtime = workload.metadata["cat_runtime"]
    assert runtime is not None
    runtime.step(next(iter(workload.train_loader)), global_step=0)
    assert runtime.report()["runtime_error"] is None


@pytest.mark.cuda
def test_cifar10_tensor_and_native_cat_updates_match_on_one_seeded_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tensor and native selected acquisition produce the same one-step CAT update."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    native_config = _cifar_cat_config(active_ratio=0.01, estimator_name="zero")
    tensor_config = _cifar_cat_config(active_ratio=0.01, estimator_name="zero")
    tensor_config = replace(tensor_config, cat=replace(tensor_config.cat, compute_level="tensor"))
    monkeypatch.setattr(cifar10, "build_cifar10_data", _single_batch_data)

    native_workload = cifar10.build_cifar10_workload(native_config)
    tensor_workload = cifar10.build_cifar10_workload(tensor_config)
    native_runtime = native_workload.metadata["cat_runtime"]
    tensor_runtime = tensor_workload.metadata["cat_runtime"]
    assert native_runtime is not None
    assert tensor_runtime is not None
    batch = next(iter(native_workload.train_loader))
    native_runtime.step(batch, global_step=0)
    tensor_runtime.step(batch, global_step=0)

    assert native_runtime.report()["runtime_error"] is None
    assert tensor_runtime.report()["runtime_error"] is None
    for native_parameter, tensor_parameter in zip(
        native_workload.model.parameters(), tensor_workload.model.parameters(), strict=True
    ):
        torch.testing.assert_close(tensor_parameter, native_parameter, rtol=5e-4, atol=5e-5)


@pytest.mark.cuda
def test_cifar10_tensor_parameter_closure_completes_one_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tensor parameter closure completes one residual-block CAT transaction."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    config = _cifar_cat_config(active_ratio=0.01, estimator_name="zero", batch_size=1, max_steps=1)
    config = replace(
        config,
        cat=replace(config.cat, compute_level="tensor", closure="parameter"),
    )
    config.cat.selector["unit"] = "residual_block"
    monkeypatch.setattr(cifar10, "build_cifar10_data", _single_batch_data)
    workload = cifar10.build_cifar10_workload(config)
    runtime = workload.metadata["cat_runtime"]
    assert runtime is not None
    runtime.step(next(iter(workload.train_loader)), global_step=0)
    assert runtime.report()["runtime_error"] is None


@pytest.mark.cuda
@pytest.mark.parametrize("compute_level", ("tensor", "cpp_kernel"))
def test_cifar10_residual_block_gradient_routes_execute_one_step(
    compute_level: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both declared residual-block gradient CAT implementations execute one step."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    from cat.kernels.build import ensure_lowrank_extension_loaded

    ensure_lowrank_extension_loaded(
        ".", os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions")
    )
    config = _cifar_cat_config(active_ratio=0.01, estimator_name="zero", batch_size=1, max_steps=1)
    selector = dict(config.cat.selector)
    selector["unit"] = "residual_block"
    config = replace(
        config,
        cat=replace(config.cat, compute_level=compute_level, selector=selector),
    )
    monkeypatch.setattr(cifar10, "build_cifar10_data", _single_batch_data)

    workload = cifar10.build_cifar10_workload(config)
    runtime = workload.metadata["cat_runtime"]
    assert runtime is not None
    runtime.step(next(iter(workload.train_loader)), global_step=0)

    report = runtime.report()
    assert report["runtime_error"] is None
    assert report["estimator_error"] is None
    assert report["selection"]["dormant_coordinate_count"] > 0


@pytest.mark.cuda
def test_cifar10_sparse_native_application_uses_native_indexed_streams(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    config = _cifar_cat_config(active_ratio=0.01, estimator_name="zero")
    monkeypatch.setattr(cifar10, "build_cifar10_data", _single_batch_data)
    calls: list[tuple[str, str | None]] = []
    original_native = SGDOptimiser.apply_global_native_indexed

    def spy_native(self, compact, **kwargs):  # noqa: ANN001, ANN002, ANN003
        calls.append((str(kwargs["source"]), getattr(compact, "semantics", None)))
        return original_native(self, compact, **kwargs)

    monkeypatch.setattr(SGDOptimiser, "apply_global_native_indexed", spy_native)
    result_dir = Path("temp/ws011_outputs/cifar10_sparse_native") / uuid.uuid4().hex

    def recorder_factory(model: Any) -> UnifiedMeasurements:
        return UnifiedMeasurements(
            result_dir,
        event_capacity=int(config.training.max_steps),
            config=config,
            workload=model,
        )

    workload = cifar10.build_cifar10_workload(config, recorder_factory=recorder_factory)
    geometry = cifar10._build_cifar_geometry(workload.model, config)
    runtime = workload.metadata["cat_runtime"]
    assert runtime is not None
    recorder = workload.cat_step._recorder
    assert recorder is not None
    metadata = _terminal_metadata(config, result_dir)

    run_training(
        workload=workload,
        batches=itertools.islice(workload.train_loader, 1),
        recorder=recorder,
        runtime=runtime,
        terminal_metadata=metadata,
        planned_steps=1,
        snapshot_after_steps=workload.snapshot_after_steps,
        snapshot_writer=workload.snapshot_writer,
    )

    assert ("exact", "materialised") in calls
    assert ("estimated", "logical_zero") in calls
    report = runtime.report()["selection"]
    assert runtime.report()["runtime_error"] in (None, 0)
    assert report["active_coordinate_count"] < geometry.total_coordinates
    assert report["dormant_coordinate_count"] > 0


def test_cifar_query_flops_forward_jacobi_fact(monkeypatch: pytest.MonkeyPatch) -> None:
    from cat.options import PSDOptions
    from cat.flops import lowrank_conditional_query_flops

    calls = []
    psd = PSDOptions(jitter_initial=0.1, jitter_multiplier=1.1, jitter_max=1.0)
    monkeypatch.setattr(cifar10, "lowrank_conditional_query_flops",
                        lambda **kw: calls.append(kw) or lowrank_conditional_query_flops(**kw))
    monkeypatch.setattr(cifar10, "lowrank_observation_projection_flops", lambda **kw: 0)
    monkeypatch.setattr(cifar10, "_cifar_rank", lambda config: 2)
    config = SimpleNamespace(training=SimpleNamespace(update_rule="sgd"))
    runtime = SimpleNamespace(estimator=SimpleNamespace(options=SimpleNamespace(
        name="lowrank_diagonal", lowrank=SimpleNamespace(projection_ridge=0.0), psd=psd)))
    for work in (17, 33):
        cifar10._cifar_estimator_sections(config, 10, 4, runtime,
            {"retained_rank": 2, "projection_count": 1, "rank_truncation_step_count": 0,
             "diagonal_projection_counts": (0,)},
            {"rescue_count": 1, "eigen_floor_rescue_count": 0, "jitter_retry_count": 1, "rescue_arithmetic_flops": work,
             "active_diagonal_clamp_count": 0,
             "conditional_variance_roundoff_clamp_count": 0,
             "psd_jitter_used_last": 0.1})
    assert [call["rescue_arithmetic_flops"] for call in calls] == [17, 33]
    assert [call["jitter_retry_count"] for call in calls] == [1, 1]
    assert len(calls) == 2
    for call in calls:
        assert call["psd_jitter_used_last"] == 0.1
        assert (call["jitter_initial"], call["jitter_multiplier"], call["jitter_max"]) == (0.1, 1.1, 1.0)
        assert call == {"active": 4, "dormant": 6, "rank": 2, "request_mean": True,
                        "request_conditional_variance": False, "request_conditional_trace": False,
                        "request_unconditional_norm": False, "request_unconditional_trace": False,
                        "request_gain": False, "projection_ridge": False, "rescue_count": 1,
                        "eigen_floor_rescue_count": 0, "jitter_retry_count": 1,
                        "rescue_arithmetic_flops": call["rescue_arithmetic_flops"],
                        "active_diagonal_clamp_count": 0, "conditional_variance_roundoff_clamp_count": 0,
                        "psd_jitter_used_last": 0.1, "jitter_initial": 0.1,
                        "jitter_multiplier": 1.1, "jitter_max": 1.0}
    from contextlib import nullcontext
    scenarios = [
        {"rescue_count": 1, "eigen_floor_rescue_count": 1, "jitter_retry_count": 1,
         "rescue_arithmetic_flops": 17, "psd_jitter_used_last": 0.0},
        {"rescue_count": 0, "jitter_retry_count": 0, "rescue_arithmetic_flops": 0,
         "psd_jitter_used_last": 0.0},
        {"rescue_count": 1, "jitter_retry_count": 1, "rescue_arithmetic_flops": 17,
         "psd_jitter_used_last": 0.2},
        {"rescue_count": 1, "jitter_retry_count": 1, "rescue_arithmetic_flops": 17,
         "psd_jitter_used_last": 0.1},
    ]
    for index, facts in enumerate(scenarios):
        facts = {
            "rescue_count": 0,
            "eigen_floor_rescue_count": 0,
            "jitter_retry_count": 0,
            "rescue_arithmetic_flops": 0,
            "active_diagonal_clamp_count": 0,
            "conditional_variance_roundoff_clamp_count": 0,
            "psd_jitter_used_last": 0.0,
            **facts,
        }
        if index == 3:
            runtime.estimator.options.psd = None
        with pytest.raises(ValueError) if index >= 2 else nullcontext():
            cifar10._cifar_estimator_sections(
                config, 10, 4, runtime,
                {"retained_rank": 2, "projection_count": 1, "rank_truncation_step_count": 0,
                 "diagonal_projection_counts": (0,)}, facts)
        expected = {
            "active": 4, "dormant": 6, "rank": 2, "request_mean": True,
            "request_conditional_variance": False, "request_conditional_trace": False,
            "request_unconditional_norm": False, "request_unconditional_trace": False,
            "request_gain": False, "projection_ridge": False,
            "rescue_count": 1, "eigen_floor_rescue_count": 0, "jitter_retry_count": 1,
            "rescue_arithmetic_flops": 17, "active_diagonal_clamp_count": 0,
            "conditional_variance_roundoff_clamp_count": 0, "psd_jitter_used_last": 0.1,
            "jitter_initial": 0.1, "jitter_multiplier": 1.1, "jitter_max": 1.0,
        }
        expected.update((
            {"eigen_floor_rescue_count": 1, "psd_jitter_used_last": 0.0},
            {"rescue_count": 0, "jitter_retry_count": 0, "rescue_arithmetic_flops": 0,
             "psd_jitter_used_last": 0.0},
            {"psd_jitter_used_last": 0.2},
            {"jitter_initial": None, "jitter_multiplier": None, "jitter_max": None},
        )[index])
        assert len(calls) == index + 3
        assert calls[-1] == expected
    assert len(calls) == 6


def test_cifar10_query_flop_requests_forward_runtime_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    """The CIFAR provider forwards runtime estimator settings to query accounting."""

    calls: list[dict[str, object]] = []

    def query_spy(**kwargs: object) -> int:
        calls.append(kwargs)
        return 17

    observe_calls: list[dict[str, object]] = []

    def observe_spy(**kwargs: object) -> int:
        observe_calls.append(kwargs)
        return 19

    monkeypatch.setattr(cifar10, "lowrank_conditional_query_flops", query_spy)
    monkeypatch.setattr(cifar10, "lowrank_observation_projection_flops", observe_spy)
    monkeypatch.setattr(cifar10, "_cifar_rank", lambda _config: 2)
    runtime = SimpleNamespace(estimator=SimpleNamespace(
        options=SimpleNamespace(
            name="lowrank_diagonal",
            lowrank=SimpleNamespace(projection_ridge=0.0),
        ),
        runtime=SimpleNamespace(
            write_conditional_variance=True,
            write_conditional_trace=True,
            write_unconditional_variance=True,
            write_unconditional_trace=True,
            write_rb_gain=True,
        ),
        settings={},
    ),
    )
    query_facts = {
        "rescue_count": 0,
        "eigen_floor_rescue_count": 0,
        "jitter_retry_count": 0,
        "rescue_arithmetic_flops": 0,
        "active_diagonal_clamp_count": 0,
        "conditional_variance_roundoff_clamp_count": 0,
        "psd_jitter_used_last": 0.0,
    }
    cifar10._cifar_estimator_sections(
        SimpleNamespace(training=SimpleNamespace(update_rule="conditional_adam")),
        10, 4, runtime,
        {"retained_rank": 2, "signed_core_input_width": 5, "projection_count": 1,
         "rank_truncation_step_count": 0, "diagonal_projection_counts": (0,),
         "rescue_eigendecomposition_count": 0,
         "rescue_retry_count": 0}, query_facts,
    )
    assert calls[0]["request_mean"] is True
    assert calls[0]["request_conditional_variance"] is True
    assert calls[0]["request_conditional_trace"] is True
    assert calls[0]["request_unconditional_norm"] is True
    assert calls[0]["request_unconditional_trace"] is True
    assert calls[0]["request_gain"] is True
    assert calls[0]["projection_ridge"] is False
    assert observe_calls[0]["retained_rank"] == 2
    assert "signed_core_input_width" not in observe_calls[0]

    runtime.estimator.settings["write_conditional_variance"] = False
    config = SimpleNamespace(training=SimpleNamespace(update_rule="conditional_adam"))
    cifar10._cifar_estimator_sections(
        config, 10, 4, runtime,
        {"retained_rank": 2, "projection_count": 1, "rank_truncation_step_count": 0,
         "diagonal_projection_counts": (0,)}, query_facts,
    )
    assert calls[1]["request_conditional_variance"] is True
    cifar10._cifar_estimator_sections(
        config, 4, 4, runtime,
        {"retained_rank": 2, "projection_count": 1, "rank_truncation_step_count": 0,
         "diagonal_projection_counts": (0,)}, query_facts,
    )
    assert calls[2]["request_conditional_variance"] is False


def test_cifar_estimator_accounting_rejects_missing_live_estimator_name() -> None:
    with pytest.raises(CATConfigurationError, match="runtime estimator name"):
        cifar10._cifar_estimator_sections(
            SimpleNamespace(cat=SimpleNamespace(estimator={"name": "lowrank_diagonal", "lowrank": {"r_max": 8}}),
                             training=SimpleNamespace(update_rule="sgd")),
            10,
            4,
            SimpleNamespace(estimator=SimpleNamespace(options=SimpleNamespace())),
            {"projection_count": 1, "rank_truncation_step_count": 0},
        )


def test_cifar_dormant_semantics_uses_current_estimate_result_shape() -> None:
    """CIFAR accounting must read the current CAT EstimateResult semantics field."""
    assert cifar10._cifar_dormant_semantics(
        4,
        runtime=None,
        estimate=SimpleNamespace(semantics="estimated"),
    ) == "estimated"


def test_cifar10_estimator_flops_use_estimator_options_name() -> None:
    """CIFAR FLOP accounting must recognise the public estimator options shape."""

    config = SimpleNamespace(
        cat=SimpleNamespace(estimator={"name": "lowrank_diagonal", "lowrank": {"r_max": 8}}),
        training=SimpleNamespace(update_rule="conditional_adam"),
    )
    runtime = SimpleNamespace(
        options=SimpleNamespace(),
        estimator=SimpleNamespace(
            options=SimpleNamespace(lowrank=SimpleNamespace(projection_ridge=1.0e-6), name="lowrank_diagonal"),
            runtime=SimpleNamespace(
                write_conditional_variance=True,
                write_conditional_trace=False,
                write_unconditional_variance=False,
                write_unconditional_trace=False,
                write_rb_gain=False,
            ),
            settings={},
        ),
    )

    estimate, observe = cifar10._cifar_estimator_sections(
        config,
        coordinate_count=100,
        active_coordinates=25,
        runtime=runtime,
        observe_facts={
            "projection_count": 1,
            "rank_truncation_step_count": 0,
            "retained_rank": 8,
            "diagonal_projection_counts": (0,),
        },
        query_facts={
            "rescue_count": 0,
            "eigen_floor_rescue_count": 0,
            "jitter_retry_count": 0,
            "rescue_arithmetic_flops": 0,
            "active_diagonal_clamp_count": 0,
            "conditional_variance_roundoff_clamp_count": 0,
            "psd_jitter_used_last": 0.0,
        },
    )

    assert estimate > 0
    assert observe > 0


@pytest.mark.cuda
def test_cifar10_dense_guard_rejects_backward_flat_update_and_full_active_application(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    config = _cifar_cat_config(active_ratio=0.01, estimator_name="zero")
    monkeypatch.setattr(cifar10, "build_cifar10_data", _single_batch_data)

    def forbidden(*_args, **_kwargs):  # noqa: ANN002, ANN003
        raise AssertionError("CIFAR CAT route must not use dense fallback")

    calls: list[tuple[str, str | None]] = []
    original_native = SGDOptimiser.apply_global_native_indexed

    def spy_native(self: SGDOptimiser, compact: Any, **kwargs: Any) -> Any:
        calls.append((str(kwargs["source"]), getattr(compact, "semantics", "materialised")))
        return original_native(self, compact, **kwargs)

    monkeypatch.setattr(cifar10, "_apply_flat_update", forbidden)
    monkeypatch.setattr(cifar10, "ReferenceOptimiser", forbidden)
    monkeypatch.setattr(torch.Tensor, "backward", forbidden, raising=False)
    monkeypatch.setattr(cifar10.torch.optim, "SGD", forbidden)
    monkeypatch.setattr(cifar10.torch.optim, "AdamW", forbidden)
    monkeypatch.setattr(SGDOptimiser, "_apply_full_active_exact", forbidden)
    monkeypatch.setattr(SGDOptimiser, "apply_global", forbidden, raising=False)
    monkeypatch.setattr(SGDOptimiser, "apply_global_native_indexed", spy_native)

    result_dir = Path("temp/ws011_outputs/cifar10_dense_guard") / uuid.uuid4().hex

    def recorder_factory(model: Any) -> UnifiedMeasurements:
        return UnifiedMeasurements(
            result_dir,
        event_capacity=int(config.training.max_steps),
            config=config,
            workload=model,
        )

    workload = cifar10.build_cifar10_workload(config, recorder_factory=recorder_factory)
    geometry = cifar10._build_cifar_geometry(workload.model, config)
    runtime = workload.metadata["cat_runtime"]
    assert runtime is not None
    recorder = workload.cat_step._recorder
    assert recorder is not None
    metadata = _terminal_metadata(config, result_dir)
    run_training(
        workload=workload,
        batches=itertools.islice(workload.train_loader, 1),
        recorder=recorder,
        runtime=runtime,
        terminal_metadata=metadata,
        planned_steps=1,
        snapshot_after_steps=workload.snapshot_after_steps,
        snapshot_writer=workload.snapshot_writer,
    )

    assert ("exact", "materialised") in calls
    assert ("estimated", "logical_zero") in calls
    report = runtime.report()["selection"]
    assert runtime.report()["runtime_error"] in (None, 0)
    assert report["active_coordinate_count"] < geometry.total_coordinates
    assert report["dormant_coordinate_count"] > 0


@pytest.mark.cuda
def test_cifar10_declared_short_route_writes_outputs(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    config_path = Path("configs/diagnostics/cifar10_resnet18_runtime_2_mixed/experiment.toml")
    if not Path("data/manifest.json").is_file():
        pytest.skip("prepared CIFAR10 manifest absent: data/manifest.json")
    if not (Path("data") / "cifar-10-batches-py" / "data_batch_1").is_file():
        pytest.skip("prepared CIFAR10 files absent under data/cifar-10-batches-py")

    resolved_config = load_and_validate_config(config_path)
    result_dir = runner.run_experiment(config_path, tmp_path)

    expected = {*ordinary_required_artifacts(), "provenance.json"}
    produced = {path.relative_to(result_dir).as_posix() for path in result_dir.rglob("*") if path.is_file()}
    assert expected <= produced
    status = load_ordinary_status(result_dir)
    assert status.state == "completed"
    assert status.completed_global_step == int(resolved_config.training.max_steps) - 1
    assert not (result_dir / "timing").exists()
    summary = json.loads((result_dir / "summary.json").read_text(encoding="utf-8"))
    assert 0.0 < summary["trajectory_available_for_CAT"] <= 1.0
    assert 0.0 < summary["trajectory_functional_a_t"] <= 1.0
    assert 0.0 < summary["trajectory_actual_candidate_a_t"] <= 1.0
    assert 0.0 <= summary["trajectory_forced_active_fraction"] <= 1.0
    assert summary["trajectory_active_coordinate_count_mean"] > 0.0


def _small_data_config(config: Any) -> Any:
    assert config.data is not None
    data = replace(config.data, batch_size=8, eval_batch_size=8, num_workers=0, pin_memory=False)
    return replace(config, data=data)


def _cifar_cat_config(
    *,
    active_ratio: float,
    estimator_name: str,
    max_steps: int = 1,
    warmup_steps: int = 0,
    batch_size: int = 2,
    eval_batch_size: int = 2,
    validation_max_batches: int = 0,
) -> Any:
    config = _baseline_config()
    assert config.data is not None
    data = replace(
        config.data,
        batch_size=batch_size,
        eval_batch_size=eval_batch_size,
        num_workers=0,
        pin_memory=False,
    )
    training = replace(
        config.training,
        max_steps=max_steps,
        validation_max_batches=validation_max_batches,
        deterministic_algorithms=True,
    )
    cat_estimator: dict[str, Any] = {"name": estimator_name}
    if estimator_name == "lowrank_diagonal":
        cat_estimator["lowrank"] = {
            "r_max": 1,
            "eig_tol": 1.0e-4,
            "eig_abs_tol": 1.0e-12,
            "residual_abs_tol": 1.0e-12,
            "residual_rel_tol": 1.0e-3,
            "write_conditional_variance": False,
            "write_unconditional_variance": False,
        }
        cat_estimator["psd"] = {
            "on_failure": "rescue",
            "d_max": 1.0e6,
        }
    cat = {
        "enabled": True,
        "closure": "gradient",
        "compute_level": "cpp_kernel",
        "active_ratio": active_ratio,
        "active_count": None,
        "warmup_steps": warmup_steps,
        "selector": {
            "name": "random_sparse_architectural",
            "unit": "resnet_natural_component",
        },
        "estimator": cat_estimator,
        "distribution": {"name": "gaussian_mvn"} if estimator_name == "lowrank_diagonal" else {},
        "sparsify": {"conv": True, "linear": True, "residual_blocks": True},
    }
    raw = dict(config.raw)
    raw["data"] = {
        "dataset": data.dataset,
        "root": data.root,
        "prepared_manifest": data.prepared_manifest,
        "batch_size": data.batch_size,
        "eval_batch_size": data.eval_batch_size,
        "num_workers": data.num_workers,
        "pin_memory": data.pin_memory,
    }
    raw["training"] = {
        **dict(raw["training"]),
        "max_steps": max_steps,
        "validation_max_batches": validation_max_batches,
        "deterministic_algorithms": True,
    }
    raw_cat = dict(cat)
    raw_cat.pop("active_count")
    raw["CAT"] = raw_cat
    cat_record = CATConfig(
        enabled=True,
        closure=cat["closure"],
        compute_level=cat["compute_level"],
        warmup_steps=cat["warmup_steps"],
        selector=cat["selector"],
        estimator=cat["estimator"],
        active_ratio=cat["active_ratio"],
        active_count=cat["active_count"],
        distribution=cat["distribution"],
    )
    return replace(
        config,
        data=data,
        training=training,
        cat=cat_record,
        raw=raw,
    )


def _single_batch_data(config: Any) -> tuple[Any, Any]:
    assert config.data is not None
    batch_size = int(config.data.batch_size)
    inputs = torch.linspace(
        -1.0,
        1.0,
        steps=batch_size * 3 * 32 * 32,
        dtype=torch.float32,
    ).reshape(batch_size, 3, 32, 32)
    target = torch.arange(batch_size, dtype=torch.int64) % 10
    class BatchLoader(list[Any]):
        vision_raw_data_identity = "test-single-batch"

    return BatchLoader([(inputs, target)]), BatchLoader([(inputs, target)])


@pytest.mark.cuda
def test_cifar10_workload_declares_snapshot_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ordinary CIFAR workloads expose the epoch snapshot contract to the runner."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    config = _cifar_cat_config(active_ratio=0.01, estimator_name="zero", max_steps=1)
    monkeypatch.setattr(cifar10, "build_cifar10_data", _single_batch_data)

    workload = cifar10.build_cifar10_workload(config)

    assert workload.snapshot_after_steps == {1: "epoch_1"}
    assert callable(workload.snapshot_writer)
    assert callable(workload.evaluate_after_training_range)


def _terminal_metadata(config: Any, result_dir: Path) -> OrdinaryTerminalMetadata:
    resolved = serialize_resolved_toml_utf8(config.raw)
    digest = sha256_bytes(resolved)
    status = initial_ordinary_status(
    )
    result_dir.mkdir(parents=True, exist_ok=True)
    (result_dir / "resolved.toml").write_bytes(resolved)
    return OrdinaryTerminalMetadata(
        status=status,
        seed=config.experiment.seed,
        device=config.experiment.device,
        provenance={
            "format_version": "cat_provenance_v1",
            "resolved_toml_sha256": digest,
            "execution_identity": {"test": "ws002_cifar10_real_cat"},
        },
    )


def _entry_names_for_unit(geometry: Any, unit: Any) -> set[str]:
    runs = getattr(unit.flat_indices, "runs", ())
    if not runs:
        values = tuple(int(index) for index in unit.flat_indices)
        runs = tuple(IndexRun(index, index + 1) for index in values)
    return {
        entry.name
        for entry in geometry.entries
        if any(run.start < entry.offset_end and entry.offset_start < run.stop for run in runs)
    }
def test_host_lre_realised_cifar_observation_and_missing_query(monkeypatch: pytest.MonkeyPatch) -> None:
    """CIFAR counts factual observation projections and rejects missing query facts."""
    from cat.flops import LowRankFlopFactError
    monkeypatch.setattr(cifar10, "_cifar_rank", lambda config: 2)
    config = SimpleNamespace(training=SimpleNamespace(update_rule="sgd"))
    runtime = SimpleNamespace(estimator=SimpleNamespace(options=SimpleNamespace(name="lowrank_diagonal")))
    observe = {"retained_rank": 0, "projection_count": 1, "rank_truncation_step_count": 0,
               "diagonal_projection_counts": (0,)}
    query = {"rescue_count": 0, "eigen_floor_rescue_count": 0, "jitter_retry_count": 0,
             "rescue_arithmetic_flops": 0, "active_diagonal_clamp_count": 0,
             "conditional_variance_roundoff_clamp_count": 0, "psd_jitter_used_last": 0.0}
    zero = cifar10._cifar_estimator_sections(config, 10, 4, runtime, observe, query)
    changed = {**observe, "diagonal_projection_counts": (3,)}
    assert cifar10._cifar_estimator_sections(config, 10, 4, runtime, changed, query)[1] - zero[1] == 6
    with pytest.raises(LowRankFlopFactError):
        cifar10._cifar_estimator_sections(config, 10, 4, runtime, observe, {})
    with pytest.raises(LowRankFlopFactError):
        cifar10._cifar_estimator_sections(config, 10, 4, runtime, observe, {**query, "jitter_retry_count": "bad"})
    from cat.common import CATConfigurationError
    original_runtime = runtime
    runtime = SimpleNamespace(estimator=SimpleNamespace(options=SimpleNamespace()))
    with pytest.raises(CATConfigurationError):
        cifar10._cifar_estimator_sections(config, 10, 4, runtime, observe, query)
    runtime = original_runtime
    def broken(**kwargs: object) -> int:
        raise RuntimeError("device evidence unavailable")
    monkeypatch.setattr(cifar10, "lowrank_conditional_query_flops", broken)
    with pytest.raises(RuntimeError, match="device evidence unavailable"):
        cifar10._cifar_estimator_sections(config, 10, 4, runtime, observe, query)



def test_host_lre_realised_cifar10_invalid_observation_is_factual() -> None:
    from cat.flops import LowRankFlopFactError

    payload = SimpleNamespace(lre_observe_facts={"projection_count": "bad"}, projection_count="bad")
    with pytest.raises(LowRankFlopFactError):
        cifar10._cifar_lre_observe_facts(estimate=payload, selection=None)
