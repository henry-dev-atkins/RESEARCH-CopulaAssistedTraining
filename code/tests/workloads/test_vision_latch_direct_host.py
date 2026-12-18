"""Host checks for vision acquisition latch ownership."""

from dataclasses import replace
from inspect import getclosurevars
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from experiments.config import load_and_validate_config
from experiments.workloads import fashion_mnist, mnist
from cat.index_domain import compact_domain
from tests.experiments.test_vision_loaded_data_identity import VerifiedTestLoader
from tests.workloads.test_cifar_cat_latch import _real_acquisition_workload


def _host_setup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace CUDA setup allocations and native loading for callback inspection."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(mnist, "_seed_process", lambda config: None)
    monkeypatch.setattr(mnist, "_build_model_with_initialisation_stream", lambda factory, root_seed: factory())
    monkeypatch.setattr(mnist, "ensure_lowrank_extension_loaded", lambda *args: None)
    monkeypatch.setattr(mnist, "require_registered_ops", lambda *args: None)
    monkeypatch.setattr(mnist, "_model_applier_provenance", lambda *args: {})
    for name in ("empty", "zeros", "full", "tensor"):
        original = getattr(torch, name)

        def allocate(*args: Any, _original: Any = original, **kwargs: Any) -> Any:
            """Allocate setup tensors on the host for this callback test."""
            if kwargs.get("device") == "cuda":
                kwargs["device"] = "cpu"
            return _original(*args, **kwargs)

        monkeypatch.setattr(torch, name, allocate)


@pytest.mark.parametrize("budget", ["full_ratio", "full_count", "sparse_ratio", "sparse_count", "ceiling"])
@pytest.mark.parametrize("forced", [False, True])
def test_vision_native_budget_dispatch(monkeypatch: pytest.MonkeyPatch, budget: str, forced: bool) -> None:
    """Bind the real vision layout and inspect its configured native branch."""
    family = "mnist_convnet" if forced else "mnist_mlp"
    route = "conv_out_channel_reference_condition" if forced else "reference_condition"
    config = load_and_validate_config(f"configs/test-suite/{family}/{route}/experiment.toml")
    factory = mnist.MNISTConvNet if forced else mnist.MNISTMLP
    geometry = mnist._build_vision_geometry(factory(), config)
    total = geometry.total_coordinates - len(geometry.forced_indices)
    assert bool(geometry.forced_indices) is forced
    ratio, count = {
        "full_ratio": (1.0, None), "full_count": (None, total),
        "sparse_ratio": (0.1, None), "sparse_count": (None, 1),
        "ceiling": ((total - 0.5) / total, None),
    }[budget]
    config = replace(config, cat=replace(config.cat, compute_level="cpp_kernel", active_ratio=ratio,
                                         active_count=count))
    _host_setup(monkeypatch)
    original_to = torch.Tensor.to
    def host_to(tensor: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Keep setup-owned closure metadata on the host in this binding check."""
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return original_to(tensor, *args, **kwargs)
    monkeypatch.setattr(torch.Tensor, "to", host_to)
    monkeypatch.setattr(torch.ops.CAT, "vision_closure_membership_out", lambda *args: None, raising=False)
    required_ops: list[tuple[str, ...]] = []
    monkeypatch.setattr(mnist, "require_registered_ops", lambda names: required_ops.append(tuple(names)))
    selector = torch.zeros((), dtype=torch.int32)
    estimator = torch.zeros((), dtype=torch.int32)
    owner = SimpleNamespace(selector=SimpleNamespace(fatal_selector_status=selector),
                            estimator=SimpleNamespace(fatal_estimator_status=estimator), optimiser=object())
    captured: dict[str, Any] = {}

    def build(**kwargs: Any) -> Any:
        """Bind the model's actual parameter and selector geometry."""
        captured.update(kwargs)
        geometry = mnist._build_vision_geometry(kwargs["model"], kwargs["config"])
        runs = tuple(tuple((run.start, run.stop, run.step) for run in compact_domain(unit.flat_indices).runs)
                     for unit in geometry.units)
        forced = tuple((run.start, run.stop, run.step) for run in compact_domain(geometry.forced_indices).runs)
        pairs = tuple(kwargs["model"].named_parameters())
        offsets = tuple((entry.offset_start, entry.offset_end) for entry in geometry.entries)
        kwargs["bind_coordinate_data"](pairs, offsets,
                                       tuple(unit.unit_id for unit in geometry.units),
                                       tuple(unit.family for unit in geometry.units), runs, forced)
        return owner

    monkeypatch.setattr(mnist, "build_public_cat_step", build)
    batch = (torch.zeros(2, 1, 28, 28), torch.tensor([0, 1]))
    train = VerifiedTestLoader([batch])
    mnist.build_vision_image_workload(config, dataset_name="MNIST", model_factory=factory,
                                      data_builder=lambda config: (train, [batch]), allowed_use_cases={family})
    acquire = getclosurevars(captured["exact_fn"]).nonlocals["acquire_exact"]
    state = getclosurevars(acquire).nonlocals["state"]
    assert state["native_all_active"] is (budget in {"full_ratio", "full_count", "ceiling"})
    assert ("linear_all_active_backward_values" in required_ops[-1]) is state["native_all_active"]
    assert state["fatal_selector_status"] is selector
    assert state["fatal_estimator_status"] is estimator


def test_backward_schema_contract() -> None:
    """Every changed writer schema names both independent latch operands."""
    source = Path("src/cat/kernels/cpp/bindings.cpp").read_text(encoding="utf-8")
    for name in (
        "linear_selected_row_backward_values", "linear_full_row_backward_values",
        "linear_all_active_backward_values", "conv2d_all_active_selected_backward_values",
        "conv2d_selected_output_channel_backward_values", "conv2d_input_adjoint_out",
        "conv2d_selected_input_adjoint_out", "maxpool2d_adjoint_out",
        "maxpool2d_selected_adjoint_out", "batchnorm2d_selected_affine_backward_values",
        "residual_block_backward_values_out", "warmup_range_update_out", "warmup_range_check_out",
    ):
        start = source.index('"' + name + '(')
        end = source.index('-> ()"', start)
        schema = source[start:end]
        assert "selector_status" in schema, name
        assert "estimator_status" in schema, name


def test_student_warmup_same_device_validation() -> None:
    """Both warmup wrappers check all operands against their launch device."""
    source = Path("src/cat/kernels/cpp/exact_linear.cpp").read_text(encoding="utf-8")
    update = source.split("void warmup_range_update_out(", 1)[1].split("void warmup_range_check_out(", 1)[0]
    check = source.split("void warmup_range_check_out(", 1)[1].split("}  // namespace cat::linear", 1)[0]
    for operand in ("minimum", "maximum", "selector_status", "estimator_status"):
        assert f'require_same_device(values, {operand},' in update, operand
    for operand in ("maximum", "selector_status", "estimator_status"):
        assert f'require_same_device(minimum, {operand},' in check, operand


def test_linear_all_active_two_latch_contract() -> None:
    """Check all-active linear schema, validation, kernel and workload callers."""
    binding = Path("src/cat/kernels/cpp/bindings.cpp").read_text(encoding="utf-8")
    schema = binding.split('"linear_all_active_backward_values(', 1)[1].split('-> ()"', 1)[0]
    assert "fatal_estimator_status" in schema
    cpp = Path("src/cat/kernels/cpp/exact_linear.cpp").read_text(encoding="utf-8")
    wrapper = cpp.split("void linear_all_active_backward_values(", 1)[1].split("void linear_selected_row", 1)[0]
    assert 'require_same_device(input, fatal_estimator_status,' in wrapper
    assert '{&fatal_estimator_status, "fatal_estimator_status"}' in wrapper
    cuda = Path("src/cat/kernels/cuda/exact_acquisition.cu").read_text(encoding="utf-8")
    validator = cuda.split("__global__ void validate_all_active_linear_kernel(", 1)[1].split(
        "__global__ void all_active_linear_bias_kernel(", 1
    )[0]
    publisher = cuda.split("__global__ void guarded_pair_kernel(", 1)[1].split(
        "void launch_guarded_pair(", 1
    )[0]
    assert "*selector_status != 0 || *estimator_status != 0" in validator
    assert "*selector_status != 0 || *estimator_status != 0" in publisher
    for path in ("src/experiments/workloads/mnist.py", "src/experiments/workloads/cifar10.py"):
        source = Path(path).read_text(encoding="utf-8")
        call = source.split("torch.ops.CAT.linear_all_active_backward_values(", 1)[1].split("\n            )", 1)[0]
        assert "fatal_selector_status" in call and "fatal_estimator_status" in call


def test_convolution_all_active_two_latch_contract() -> None:
    """The all-active convolution ABI and kernel use both owner latches."""
    binding = Path("src/cat/kernels/cpp/bindings.cpp").read_text(encoding="utf-8")
    schema = binding.split('"conv2d_all_active_selected_backward_values(', 1)[1].split('-> ()"', 1)[0]
    assert "fatal_selector_status" in schema and "fatal_estimator_status" in schema
    cpp = Path("src/cat/kernels/cpp/exact_convolution.cpp").read_text(encoding="utf-8")
    wrapper = cpp.split("void conv2d_all_active_selected_backward_values(", 1)[1].split(
        "void conv2d_all_active_cudnn_filter_gradient_values(", 1)[0]
    assert 'require_same_device(input, fatal_estimator_status' in wrapper
    assert '{&fatal_estimator_status, "fatal_estimator_status"}' in wrapper
    cuda = Path("src/cat/kernels/cuda/exact_acquisition.cu").read_text(encoding="utf-8")
    kernel = cuda.split("__global__ void all_active_conv2d_kernel(", 1)[1].split(
        "__global__ void", 1)[0]
    assert "*fatal_selector_status != 0 || *fatal_estimator_status != 0" in kernel
    assert "*fatal_selector_status == 0 && *fatal_estimator_status == 0" in kernel


def test_batchnorm_input_adjoint_native_contract() -> None:
    """Native BatchNorm adjoints use saved statistics and both owner latches."""
    binding = Path("src/cat/kernels/cpp/bindings.cpp").read_text(encoding="utf-8")
    schema = binding.split('"batchnorm2d_input_adjoint_out(', 1)[1].split('-> ()"', 1)[0]
    for name in ("input", "grad_output", "weight", "mean", "invstd",
                 "fatal_selector_status", "fatal_estimator_status", "output"):
        assert name in schema
    cuda = Path("src/cat/kernels/cuda/exact_acquisition.cu").read_text(encoding="utf-8")
    kernel = cuda.split("__global__ void batchnorm2d_input_adjoint_kernel(", 1)[1].split(
        "__global__ void", 1)[0]
    assert "*fatal_selector_status != 0 || *fatal_estimator_status != 0" in kernel
    assert "*fatal_selector_status == 0 && *fatal_estimator_status == 0" in kernel


@pytest.mark.parametrize("route", ["native", "kd", "sampling"])
@pytest.mark.parametrize("all_active", [False, True])
def test_backward_real_latch_routing(monkeypatch: pytest.MonkeyPatch, route: str, all_active: bool) -> None:
    """Check actual CIFAR exact callbacks pass both root latches to native writers."""
    from experiments.workloads import cifar10

    workload, captured, selector, _ = _real_acquisition_workload(monkeypatch, route)
    estimator = workload.cat_step._estimator.fatal_estimator_status
    assert selector is not estimator
    calls: list[tuple[str, tuple[Any, ...]]] = []
    monkeypatch.setattr(cifar10, "_cifar10_native_backend_is_all_active", lambda *args: all_active)
    for name in ("conv2d_all_active_cudnn_filter_gradient_values",
                 "conv2d_all_active_selected_backward_values", "batchnorm2d_all_active_backward_values",
                 "linear_all_active_backward_values",
                 "conv2d_selected_output_channel_backward_values",
                 "batchnorm2d_selected_affine_backward_values", "linear_selected_backward_values"):
        def record(*args: Any, _name: str = name) -> None:
            """Capture native operands without launching a kernel."""
            calls.append((_name, args))
        monkeypatch.setattr(torch.ops.CAT, name, record, raising=False)
    inputs = torch.randn(2, 3, 8, 8)
    labels = torch.tensor([0, 1])
    batch = ((inputs, labels) if route == "native" else
             {"inputs": inputs, "labels": labels, "sample_weight": torch.ones(2),
              "example_ids": labels, "sampling_positions": labels})
    indices = torch.tensor([0, 1])
    count = torch.tensor(2)
    output = torch.empty(2)
    logits = captured["forward_fn"](batch, active_indices=indices, active_count=count, step=0)
    loss = captured["loss_fn"](logits, batch, step=0)
    captured["exact_fn"](loss, active_indices=indices, active_count=count, exact_out=output, step=0)
    assert calls
    for name, args in calls:
        assert any(value is selector for value in args), name
        assert any(value is estimator for value in args), name
        assert any(value is output for value in args), name


def test_native_baseline_real_latch_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    """The native control forwards its two independent latches to each writer."""
    workload, captured, selector, _ = _real_acquisition_workload(monkeypatch, "baseline")
    estimator = captured["control"].fatal_estimator_status
    assert selector is not estimator
    calls: list[tuple[str, tuple[Any, ...]]] = []
    for name in ("conv2d_all_active_cudnn_filter_gradient_values", "conv2d_all_active_selected_backward_values",
                 "batchnorm2d_all_active_backward_values", "batchnorm2d_selected_affine_backward_values",
                 "linear_all_active_backward_values"):
        def record(*args: Any, _name: str = name) -> None:
            """Capture the native baseline's actual operator arguments."""
            calls.append((_name, args))
        monkeypatch.setattr(torch.ops.CAT, name, record, raising=False)
    batch = (torch.randn(2, 3, 8, 8), torch.tensor([0, 1]))
    prediction = workload.forward(None, batch, step=0)
    loss = workload.loss(prediction, batch, step=0)
    output = torch.empty(2)
    workload.acquire_exact(None, loss, step=0, exact_out=output)
    assert calls
    for name, args in calls:
        assert any(value is selector for value in args), name
        assert any(value is estimator for value in args), name
        assert any(value is output for value in args), name


@pytest.mark.parametrize("family", ["linear_mnist", "fashion_linear"])
def test_row_linear_real_latch_routing(monkeypatch: pytest.MonkeyPatch, family: str) -> None:
    """Check the real linear image callback forwards both CAT root latches."""
    config = load_and_validate_config(Path(f"configs/test-suite/{family}/reference_condition/experiment.toml"))
    config = replace(config, cat=replace(config.cat, compute_level="cpp_kernel"))
    _host_setup(monkeypatch)
    selector = torch.zeros((), dtype=torch.int32)
    estimator = torch.zeros((), dtype=torch.int32)
    owner = SimpleNamespace(selector=SimpleNamespace(fatal_selector_status=selector),
                            estimator=SimpleNamespace(fatal_estimator_status=estimator), optimiser=object())
    captured: dict[str, Any] = {}

    def build(**kwargs: Any) -> Any:
        """Bind the real parameter layout to the callback under test."""
        captured.update(kwargs)
        pairs = tuple(kwargs["model"].named_parameters())
        offsets = []
        start = 0
        for _, parameter in pairs:
            offsets.append((start, start + parameter.numel()))
            start += parameter.numel()
        kwargs["bind_coordinate_data"](pairs, tuple(offsets), (), (), (), ())
        return owner

    monkeypatch.setattr(mnist, "build_public_cat_step", build)
    calls: list[tuple[Any, ...]] = []
    monkeypatch.setattr(torch.ops.CAT, "linear_selected_row_backward_values",
                        lambda *args: calls.append(args), raising=False)
    batch = (torch.zeros(2, 1, 28, 28), torch.tensor([0, 1]))
    train = VerifiedTestLoader([batch])
    factory = mnist.MNISTLinear if family == "linear_mnist" else fashion_mnist.FashionMNISTLinear
    mnist.build_linear_image_workload(config, dataset_name="MNIST", model_factory=factory,
                                      data_builder=lambda config: (train, [batch]), allowed_use_cases={family})
    indices, count, output = torch.tensor([0]), torch.tensor(1), torch.empty(1)
    logits = captured["forward_fn"](batch, active_indices=indices, active_count=count, step=0)
    loss = captured["loss_fn"](logits, batch, step=0)
    captured["exact_fn"](loss, active_indices=indices, active_count=count, exact_out=output, step=0)
    assert len(calls) == 1
    assert any(value is selector for value in calls[0])
    assert any(value is estimator for value in calls[0])
    assert calls[0][4] is indices and calls[0][5] is count and calls[0][-1] is output


def test_student_warmup_latch_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check Student warmup acquisition, extrema and check use both owner latches."""
    config = load_and_validate_config(Path("configs/test-suite/non_gaussian/student_mnist49/reference_condition/experiment.toml"))
    _host_setup(monkeypatch)
    allocations: list[torch.Tensor] = []
    for factory_name in ("empty", "zeros", "ones", "full", "empty_like", "zeros_like", "ones_like", "full_like"):
        original_factory = getattr(torch, factory_name)

        def record_allocation(*args: Any, _factory: Any = original_factory, **kwargs: Any) -> torch.Tensor:
            """Record public tensor-factory allocations during Student setup and acquisition."""
            result = _factory(*args, **kwargs)
            allocations.append(result)
            return result

        monkeypatch.setattr(torch, factory_name, record_allocation)
    selector = torch.zeros((), dtype=torch.int32)
    estimator = torch.zeros((), dtype=torch.int32)
    owner = SimpleNamespace(selector=SimpleNamespace(fatal_selector_status=selector),
                            estimator=SimpleNamespace(fatal_estimator_status=estimator), optimiser=object())
    captured: dict[str, Any] = {}
    monkeypatch.setattr(mnist, "build_public_cat_step", lambda **kwargs: (captured.update(kwargs), owner)[1])
    batch = (torch.zeros(2, 1, 28, 28), torch.tensor([0, 1]))
    train = VerifiedTestLoader([batch])
    monkeypatch.setattr(mnist, "build_student_mnist49_data", lambda config: (train, [batch]))
    calls: list[tuple[str, tuple[Any, ...]]] = []
    for name in ("linear_full_row_backward_values", "linear_selected_row_backward_values",
                 "warmup_range_update_out", "warmup_range_check_out"):
        def record(*args: Any, _name: str = name) -> None:
            """Capture Student operands without a native launch."""
            calls.append((_name, args))
        monkeypatch.setattr(torch.ops.CAT, name, record, raising=False)
    workload = mnist.build_student_mnist49_workload(config)
    assert workload.metadata["flops_applicable"] is False
    state = getclosurevars(captured["exact_fn"]).nonlocals["state"]
    setup_allocations = tuple(allocations)
    indices, count = torch.arange(500), torch.tensor(500)
    warmup_output, selected_output = torch.empty(500), torch.empty(500)
    logits = captured["forward_fn"](batch, active_indices=indices, active_count=count, step=0)
    loss = captured["loss_fn"](logits, batch, step=0)
    allocations.clear()
    captured["exact_fn"](loss, active_indices=indices, active_count=count, exact_out=warmup_output, step=0)
    workload.metadata["student_warmup_range_guard"]()
    assert {name for name, _ in calls} == {"linear_full_row_backward_values", "warmup_range_update_out", "warmup_range_check_out"}
    for name, args in calls:
        assert any(value is selector for value in args), name
        assert any(value is estimator for value in args), name
    warmup_calls = tuple(calls)
    calls.clear()
    captured["exact_fn"](loss, active_indices=indices, active_count=count, exact_out=selected_output,
                         step=int(config.cat.warmup_steps))
    assert len(calls) == 1 and calls[0][0] == "linear_selected_row_backward_values"
    assert calls[0][1][4] is indices and calls[0][1][5] is count
    assert any(value is selector for value in calls[0][1])
    assert any(value is estimator for value in calls[0][1])

    def assert_bound_outputs(full: tuple[Any, ...], update: tuple[Any, ...], selected: tuple[Any, ...]) -> None:
        """Verify the exact writers and range reader share their supplied outputs."""
        assert full[-1] is warmup_output
        assert update[0] is warmup_output
        assert selected[-1] is selected_output
        assert update[1] is state["warmup_minimum"] and update[2] is state["warmup_maximum"]
        assert update[3] is selector and update[4] is estimator

    full_args, update_args = warmup_calls[0][1], warmup_calls[1][1]
    selected_args = calls[0][1]
    assert selector is not estimator
    assert_bound_outputs(full_args, update_args, selected_args)
    with pytest.raises(AssertionError):
        assert_bound_outputs((*full_args[:-1], selected_output), update_args, selected_args)
    with pytest.raises(AssertionError):
        assert_bound_outputs(full_args, (selected_output, *update_args[1:]), selected_args)
    with pytest.raises(AssertionError):
        assert_bound_outputs(full_args, update_args, (*selected_args[:-1], warmup_output))

    def assert_no_staging(observed: tuple[torch.Tensor, ...]) -> None:
        """Reject a private FP32 full-coordinate vector in observed factory allocations."""
        assert not any(tensor.dtype == torch.float32 and tuple(tensor.shape) == (500,) for tensor in observed)

    assert_no_staging(setup_allocations)
    assert_no_staging(tuple(allocations))
    with pytest.raises(AssertionError):
        assert_no_staging((*setup_allocations, torch.empty(500)))
