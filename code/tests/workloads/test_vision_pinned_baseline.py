"""CPU evidence for the ordinary vision optimiser and FLOP ledger."""

from pathlib import Path
from copy import deepcopy
from dataclasses import replace
from inspect import getclosurevars
from typing import Any
from types import SimpleNamespace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from cat.common import CATConfigurationError
from cat.index_domain import compact_domain
from cat.optimisers.base import SparseUpdateApplier, _ParameterRecord
from cat.step import CATStep
from experiments.config import load_and_validate_config
from experiments.workloads import fashion_mnist, mnist
from tests.experiments.test_vision_loaded_data_identity import VerifiedTestLoader


def _assert_trajectory_writers(calls: list[tuple[str, tuple[Any, ...]]], runtime: Any, family: str) -> None:
    """Check the writer families and latch owners for one transaction."""
    names = {name for name, _ in calls}
    required = {"linear_all_active_backward_values"}
    if family in {"mnist_convnet", "fashion_convnet", "cifar", "federated", "cifar_residual"}:
        required.add(
            "conv2d_all_active_cudnn_filter_gradient_values"
            if family in {"cifar", "federated", "cifar_residual"}
            else "conv2d_all_active_selected_backward_values"
        )
    if family in {"cifar", "federated", "cifar_residual"}:
        required.add("batchnorm2d_all_active_backward_values")
    assert required <= names
    assert not names.intersection({"linear_selected_backward_values",
                                   "conv2d_selected_output_channel_backward_values"})
    selector_owner = runtime._selector
    estimator_owner = runtime._estimator
    selector = selector_owner.fatal_selector_status
    estimator = estimator_owner.fatal_estimator_status
    assert selector is not estimator
    positions = {"linear_all_active_backward_values": (6, 7, 9),
                 "conv2d_all_active_selected_backward_values": (14, 15, 17),
                              "conv2d_all_active_cudnn_filter_gradient_values": (15, 16, 19),
                 "batchnorm2d_all_active_backward_values": (11, 12, 14),
                 "residual_block_backward_values_out": (30, 31, 32)}
    for name, args in calls:
        assert name in positions
        selector_pos, estimator_pos, count = positions[name]
        assert len(args) == count
        assert args[selector_pos] is selector
        if estimator_pos is not None:
            assert args[estimator_pos] is estimator


@pytest.mark.parametrize("family", ["mnist_mlp", "fashion_mlp", "mnist_convnet", "fashion_convnet",
                                    "cifar", "federated", "cifar_residual"])
def test_trajectory_writer_assertions_host(family: str) -> None:
    """Reject missing writer families and incorrect latch ownership on the host."""
    selector = object()
    estimator = object()
    runtime = SimpleNamespace(_selector=SimpleNamespace(fatal_selector_status=selector),
                              _estimator=SimpleNamespace(fatal_estimator_status=estimator))
    linear = "linear_all_active_backward_values"
    convolution = "conv2d_all_active_selected_backward_values"
    cudnn_convolution = "conv2d_all_active_cudnn_filter_gradient_values"
    batchnorm = "batchnorm2d_all_active_backward_values"
    names = [linear]
    if family in {"mnist_convnet", "fashion_convnet", "cifar", "federated", "cifar_residual"}:
        names.append(cudnn_convolution if family in {"cifar", "federated", "cifar_residual"} else convolution)
    if family in {"cifar", "federated", "cifar_residual"}:
        names.append(batchnorm)
    positions = {linear: (6, 7, 9), convolution: (14, 15, 17), cudnn_convolution: (15, 16, 19),
                 batchnorm: (11, 12, 14)}

    def writer_call(name: str, ordinal: int | None = None) -> tuple[str, tuple[Any, ...]]:
        """Build a call record with latch operands at their schema positions."""
        selector_pos, estimator_pos, count = positions[name]
        args = [None] * count
        args[selector_pos] = selector
        if estimator_pos is not None:
            args[estimator_pos] = estimator
        if ordinal is not None:
            args[3] = ordinal
        return name, tuple(args)

    calls = [writer_call(name) for name in names]
    _assert_trajectory_writers(calls, runtime, family)
    for name in names:
        with pytest.raises(AssertionError):
            _assert_trajectory_writers([call for call in calls if call[0] != name], runtime, family)
    for bad_name in ("linear_selected_backward_values", "conv2d_selected_output_channel_backward_values"):
        with pytest.raises(AssertionError):
            _assert_trajectory_writers([*calls, (bad_name, (selector, estimator))], runtime, family)
    for index, (name, args) in enumerate(calls):
        selector_pos, estimator_pos, _ = positions[name]
        for variant in ("swapped", "wrong_selector", "wrong_estimator", "selector_elsewhere", "estimator_elsewhere"):
            altered = list(args)
            if estimator_pos is None and variant in {"swapped", "wrong_estimator", "estimator_elsewhere"}:
                continue
            if variant == "swapped":
                altered[selector_pos], altered[estimator_pos] = estimator, selector
            elif variant in {"wrong_selector", "selector_elsewhere"}:
                altered[selector_pos] = object()
                if variant == "selector_elsewhere":
                    altered[0] = selector
            else:
                altered[estimator_pos] = object()
                if variant == "estimator_elsewhere":
                    altered[0] = estimator
            changed = list(calls)
            changed[index] = (name, tuple(altered))
            with pytest.raises(AssertionError):
                _assert_trajectory_writers(changed, runtime, family)
        with pytest.raises(AssertionError):
            _assert_trajectory_writers([*calls, (name, ())], runtime, family)
    bad_names = ["batchnorm2d_selected_affine_backward_values", "unknown_writer"]
    if family not in {"cifar", "federated", "cifar_residual"}:
        bad_names.append("conv2d_all_active_cudnn_filter_gradient_values")
    for bad_name in bad_names:
        with pytest.raises(AssertionError):
            _assert_trajectory_writers([*calls, (bad_name, (selector, estimator))], runtime, family)
    shared = SimpleNamespace(_selector=SimpleNamespace(fatal_selector_status=selector),
                             _estimator=SimpleNamespace(fatal_estimator_status=selector))
    with pytest.raises(AssertionError):
        _assert_trajectory_writers(calls, shared, family)


@pytest.mark.cuda
@pytest.mark.parametrize("family", ["mnist_mlp", "mnist_convnet", "fashion_mlp", "fashion_convnet",
                                    "cifar", "federated", "cifar_residual"])
def test_vision_all_active_training_parity_device(monkeypatch: pytest.MonkeyPatch, family: str) -> None:
    """Compare actual all-active CAT training with independent dense SGD."""
    from tests.workloads import test_cifar10_workload as cifar_tests
    from tests.workloads import test_mnist_vision_workloads as vision_tests
    from experiments.workloads import cifar10, federated
    def observe_writers() -> list[tuple[str, tuple[Any, ...]]]:
        """Record compiled writer calls while still executing the real operators."""
        calls: list[tuple[str, tuple[Any, ...]]] = []
        names = ("linear_all_active_backward_values", "linear_selected_backward_values",
                 "conv2d_all_active_selected_backward_values", "conv2d_all_active_cudnn_filter_gradient_values",
                 "conv2d_selected_output_channel_backward_values", "batchnorm2d_all_active_backward_values",
                 "batchnorm2d_selected_affine_backward_values", "residual_block_backward_values_out")
        for name in names:
            original = getattr(torch.ops.CAT, name)
            def record(*args: Any, _name: str = name, _original: Any = original) -> Any:
                """Delegate to the compiled writer after recording its operands."""
                calls.append((_name, args))
                return _original(*args)
            monkeypatch.setattr(torch.ops.CAT, name, record)
        return calls

    if family == "federated":
        config = load_and_validate_config("configs/test-suite/federated_cifar10_resnet18/reference_condition/experiment.toml")
        config = replace(config, cat=replace(config.cat, compute_level="dense", active_ratio=1.0,
                                             warmup_steps=0, estimator={"name": "zero"}))
        workload = federated.build_federated_workload(config)
        batches = iter(workload.train_loader)
        first = next(batches)
        runtime = workload.cat_step_for_batch(first)
        assert runtime._options.planned_steps >= 3
        calls = observe_writers()
        model = runtime._model.wrapped
        reference = deepcopy(model)
        optimiser = torch.optim.SGD(reference.parameters(), lr=float(config.optimizer.learning_rate),
                                    foreach=False, fused=False)
        assert runtime._optimiser.momentum_buffers == ()
        for step in range(3):
            batch = first if step == 0 else next(batches)
            assert batch.client_id == first.client_id and not batch.client_end
            assert workload.cat_step_for_batch(batch) is runtime
            device_batch = workload.data_to_device(batch, step=step)
            inputs = batch.inputs.to("cuda", dtype=torch.float32)
            targets = batch.targets.to("cuda", dtype=torch.int64)
            optimiser.zero_grad(set_to_none=True)
            expected_loss = torch.nn.functional.cross_entropy(reference(inputs), targets)
            expected_loss.backward()
            actual = runtime.step(device_batch, global_step=step)
            _assert_trajectory_writers(calls, runtime, family)
            calls.clear()
            optimiser.step()
            torch.testing.assert_close(actual.loss, expected_loss.detach(), rtol=2e-4, atol=2e-5)
            for actual_value, expected in zip(model.state_dict().values(), reference.state_dict().values(), strict=True):
                torch.testing.assert_close(actual_value, expected, rtol=5e-4, atol=5e-5)
            assert not optimiser.state and runtime._optimiser.momentum_buffers == ()
        return
    if family in {"cifar", "cifar_residual"}:
        if family == "cifar_residual":
            config = load_and_validate_config(
                "configs/paper-suite/cifar10_resnet18/lr_0p1_cat_ar0p1_lre_random_parameter_cpp/seed0/experiment.toml")
            config = replace(config, cat=replace(config.cat, active_ratio=1.0, active_count=None,
                                                     warmup_steps=0, estimator={"name": "zero"}),
                             data=replace(config.data, batch_size=2, eval_batch_size=2, num_workers=0,
                                          pin_memory=False),
                             training=replace(config.training, max_steps=3, epochs=3))
        else:
            config = cifar_tests._cifar_cat_config(active_ratio=1.0, estimator_name="zero", max_steps=3)
            config = replace(config, training=replace(config.training, epochs=3))
        def cifar_data(config: Any) -> tuple[Any, Any]:
            """Provide a three-step loader with the normal identity fixture."""
            train, validation = cifar_tests._single_batch_data(config)
            return VerifiedTestLoader(train * 3), validation
        monkeypatch.setattr(cifar10, "build_cifar10_data", cifar_data)
        workload = cifar10.build_cifar10_workload(config)
        learning_rate = config.training.learning_rate
    else:
        is_conv = family.endswith("convnet")
        is_fashion = family.startswith("fashion")
        factory = (fashion_mnist.FashionMNISTConvNet if is_conv else fashion_mnist.FashionMNISTMLP) if is_fashion else (
            mnist.MNISTConvNet if is_conv else mnist.MNISTMLP)
        route = mnist.VISION_CONVNET_NATURAL_CAT_ROUTE_ID if is_conv else mnist.VISION_LINEAR_ROW_CAT_ROUTE_ID
        unit = "convnet_natural_component" if is_conv else "linear_row"
        ops = (("conv2d_input_adjoint_out", "conv2d_selected_output_channel_backward_values",
                "linear_selected_backward_values", "maxpool2d_adjoint_out") if is_conv else
               ("linear_selected_backward_values",))
        config = vision_tests._vision_cat_config(family, route, unit, ops)
        config.training.max_steps = 3
        def vision_data(config: Any) -> tuple[Any, Any]:
            """Provide three batches for the configured training horizon."""
            train, validation = vision_tests._single_batch_data(config)
            return VerifiedTestLoader(list(train) * 3), validation
        workload = mnist.build_vision_image_workload(
            config, dataset_name="FashionMNIST" if is_fashion else "MNIST", model_factory=factory,
            data_builder=vision_data, allowed_use_cases={family})
        learning_rate = config.optimizer.learning_rate
    runtime = workload.cat_step
    assert runtime._options.planned_steps == 3
    calls = observe_writers()
    reference = deepcopy(workload.model)
    optimiser = torch.optim.SGD(reference.parameters(), lr=float(learning_rate), foreach=False, fused=False)
    assert runtime._optimiser.momentum_buffers == ()
    batch = next(iter(workload.train_loader))
    inputs, targets = workload.data_to_device(batch, step=0)
    for step in range(3):
        optimiser.zero_grad(set_to_none=True)
        expected_loss = torch.nn.functional.cross_entropy(reference(inputs), targets)
        expected_loss.backward()
        actual = runtime.step(batch, global_step=step)
        _assert_trajectory_writers(calls, runtime, family)
        calls.clear()
        optimiser.step()
        torch.testing.assert_close(actual.loss, expected_loss.detach(), rtol=2e-4, atol=2e-5)
        for (name, actual_value), (_, expected) in zip(workload.model.state_dict().items(),
                                                       reference.state_dict().items(), strict=True):
            torch.testing.assert_close(actual_value, expected, rtol=5e-4, atol=5e-5,
                                       msg=f"{family} state {name} after step {step}")
        assert not optimiser.state
        assert runtime._optimiser.momentum_buffers == ()


def _workload(monkeypatch: pytest.MonkeyPatch, family: str, *, native: bool = False,
              cat: bool = False, nonconstant: bool = False) -> tuple[Any, Any, Any]:
    """Build the real vision workload using host-only setup and fixed batches."""
    route = "reference_condition" if cat else "baseline_cpp" if native else "baseline_torch"
    config = load_and_validate_config(Path(f"configs/test-suite/{family}/{route}/experiment.toml"))
    if nonconstant:
        schedule = replace(config.optimizer.lr_schedule, kind="cosine", min_learning_rate=0.0)
        config = replace(config, optimizer=replace(config.optimizer, lr_schedule=schedule))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(mnist, "_seed_process", lambda config: None)
    monkeypatch.setattr(mnist, "_build_model_with_initialisation_stream", lambda factory, root_seed: factory())
    original_zeros = torch.zeros

    def host_zeros(*args: object, **kwargs: object) -> torch.Tensor:
        """Redirect the setup status allocation to the host."""
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return original_zeros(*args, **kwargs)

    monkeypatch.setattr(torch, "zeros", host_zeros)
    if native:
        latch = torch.zeros((), dtype=torch.int32)
        control = SimpleNamespace(fatal_selector_status=latch, setup_latch=latch,
                                  fatal_estimator_status=torch.zeros((), dtype=torch.int32),
                                  all_indices=torch.arange(1), all_count_device=torch.ones((), dtype=torch.int64),
                                  optimizer_applier=object())
        monkeypatch.setattr(mnist, "ensure_lowrank_extension_loaded", lambda *args: None)
        monkeypatch.setattr(mnist, "require_registered_ops", lambda *args: None)
        monkeypatch.setattr(mnist, "build_native_full_control_state", lambda *args, **kwargs: control)
        monkeypatch.setattr(mnist, "_model_applier_provenance", lambda model, owner: {})
    batch = (torch.zeros(2, 1, 28, 28), torch.tensor([0, 1]))
    fashion = family.startswith("fashion")
    factory = (fashion_mnist.FashionMNISTMLP if family == "fashion_mlp" else
               fashion_mnist.FashionMNISTConvNet if fashion else
               mnist.MNISTMLP if family == "mnist_mlp" else mnist.MNISTConvNet)
    train = VerifiedTestLoader([batch])
    workload = mnist.build_vision_image_workload(
        config, dataset_name="FashionMNIST" if fashion else "MNIST", model_factory=factory,
        data_builder=lambda config: (train, [batch]), allowed_use_cases={family},
    )
    assert workload.metadata["vision_raw_data_identity"] is train.vision_raw_data_identity
    return config, workload, batch


@pytest.mark.parametrize("family", ["mnist_mlp", "mnist_convnet", "fashion_mlp", "fashion_convnet"])
def test_vision_baseline_rejects_nonconstant_schedule(monkeypatch: pytest.MonkeyPatch, family: str) -> None:
    """Ordinary vision builders do not silently ignore a nonconstant schedule."""
    with pytest.raises(CATConfigurationError, match="constant"):
        _workload(monkeypatch, family, nonconstant=True)


@pytest.mark.parametrize("family", ["mnist_mlp", "mnist_convnet"])
def test_cat_builder_passes_ownership_to_cat_boundary(monkeypatch: pytest.MonkeyPatch, family: str) -> None:
    """A labelled CAT construction double records the real workload callback boundary."""
    captured: dict[str, Any] = {}
    owner = object()
    selector_latch = torch.zeros((), dtype=torch.int32)
    estimator_latch = torch.zeros((), dtype=torch.int32)
    cat_boundary_double = SimpleNamespace(optimiser=owner, selector=SimpleNamespace(fatal_selector_status=selector_latch),
                                          estimator=SimpleNamespace(fatal_estimator_status=estimator_latch))

    def record_cat_construction(**kwargs: Any) -> Any:
        """Record the workload's CAT arguments without constructing CAT."""
        captured.update(kwargs)
        acquire = getclosurevars(kwargs["exact_fn"]).nonlocals["acquire_exact"]
        captured["initial_latch"] = getclosurevars(acquire).nonlocals["state"]["fatal_selector_status"]
        geometry = mnist._build_vision_geometry(kwargs["model"], kwargs["config"])
        pairs = geometry.parameters
        offsets = geometry.offsets
        ids = tuple(unit.unit_id for unit in geometry.units)
        families = tuple(unit.family for unit in geometry.units)
        runs = tuple(tuple((run.start, run.stop, run.step)
                           for run in compact_domain(unit.flat_indices).runs) for unit in geometry.units)
        forced = tuple((run.start, run.stop, run.step) for run in compact_domain(geometry.forced_indices).runs)
        captured["bound"] = (pairs, offsets, ids, families, runs, forced)
        kwargs["bind_coordinate_data"](*captured["bound"])
        return cat_boundary_double

    monkeypatch.setattr(mnist, "build_public_cat_step", record_cat_construction)
    monkeypatch.setattr(mnist, "_model_applier_provenance", lambda model, optimiser: {})
    monkeypatch.setattr(mnist, "ensure_lowrank_extension_loaded", lambda *args: None)
    monkeypatch.setattr(mnist, "require_registered_ops", lambda *args: None)
    acquisition: list[dict[str, Any]] = []

    def native_acquisition_double(**kwargs: Any) -> torch.Tensor:
        """Record the native boundary and write only the counted output prefix."""
        acquisition.append(kwargs)
        kwargs["values"][0] = 7.0
        kwargs["fatal_selector_status"].fill_(73)
        return kwargs["values"]

    monkeypatch.setattr(mnist, "_acquire_vision_native_exact", native_acquisition_double)
    config, workload, batch = _workload(monkeypatch, family, cat=True)
    assert captured["config"] is config
    assert captured["model"] is workload.model
    assert workload.cat_step is cat_boundary_double
    assert workload.optimiser is None
    active_indices = torch.tensor([0, 1], dtype=torch.int64)
    active_count = torch.tensor(1, dtype=torch.int64)
    exact_out = torch.tensor([float("nan"), -9.0])
    logits = captured["forward_fn"](batch, active_indices=active_indices,
                                    active_count=active_count, step=0)
    loss = captured["loss_fn"](logits, batch, step=0)
    assert logits.shape == (2, 10)
    assert loss.ndim == 0
    assert captured["exact_fn"](loss, active_indices=active_indices, active_count=active_count,
                                 exact_out=exact_out, step=0) is None
    boundary = acquisition[0]
    pairs, offsets, ids, families, runs, forced = captured["bound"]
    assert boundary["model"] is workload.model
    assert boundary["state"]["coordinate_data"] == (pairs, offsets, ids, families, runs, forced)
    assert boundary["parameter_spans"] == tuple((name, start, stop)
                                                  for (name, _), (start, stop) in zip(pairs, offsets, strict=True))
    assert all(parameter is dict(workload.model.named_parameters())[name] for name, parameter in pairs)
    assert boundary["fatal_selector_status"] is selector_latch
    assert boundary["fatal_estimator_status"] is estimator_latch
    assert captured["initial_latch"] is not selector_latch
    assert captured["initial_latch"].item() == 0
    step = object.__new__(CATStep)
    step._selector = cat_boundary_double.selector
    step._estimator = cat_boundary_double.estimator
    step._completed_step_device = torch.tensor(-1, dtype=torch.int64)
    step._first_failed_step_device = torch.tensor(-1, dtype=torch.int64)
    with pytest.raises(RuntimeError, match="runtime_error=73"):
        step._raise_if_device_failure(0)

    def host_commit_double(selector: torch.Tensor, estimator: torch.Tensor, completed: torch.Tensor,
                           failed: torch.Tensor, ordinal: int) -> None:
        """Model the native guard on host tensors without executing its kernel."""
        assert selector is selector_latch
        assert estimator is step._estimator.fatal_estimator_status
        if selector.item() or estimator.item():
            failed.fill_(ordinal)
        else:
            completed.fill_(ordinal)

    monkeypatch.setattr(torch.ops.CAT, "commit_cat_step_out", host_commit_double, raising=False)
    selector_latch.zero_()
    step._commit_step(0)
    assert step._completed_step_device.item() == 0
    selector_latch.fill_(73)
    step._commit_step(1)
    assert step._completed_step_device.item() == 0
    assert step._first_failed_step_device.item() == 1
    assert boundary["active_indices"] is active_indices
    assert boundary["active_count"] is active_count
    assert boundary["values"] is exact_out
    assert exact_out.tolist() == [7.0, -9.0]
    with pytest.raises(CATConfigurationError, match="CATStep owns"):
        workload.prepare_optimizer_state(None, None, None, step=0)
    with pytest.raises(CATConfigurationError, match="CATStep owns"):
        workload.apply_update(None, None, None, step=0)


@pytest.mark.parametrize("family", ["mnist_convnet", "fashion_convnet"])
def test_parameter_closure_cat_exact_uses_selector_latch(monkeypatch: pytest.MonkeyPatch, family: str) -> None:
    """Trace parameter closure to host doubles for the selected native operations."""
    config = load_and_validate_config(
        Path(f"configs/test-suite/{family}/conv_out_channel_reference_condition/experiment.toml")
    )
    config = replace(config, cat=replace(config.cat, closure="parameter"))
    selector_latch = torch.zeros((), dtype=torch.int32)
    estimator_latch = torch.zeros((), dtype=torch.int32)
    selector = SimpleNamespace(fatal_selector_status=selector_latch)
    cat_double = SimpleNamespace(optimiser=object(), selector=selector,
                                 estimator=SimpleNamespace(fatal_estimator_status=estimator_latch))
    captured: dict[str, Any] = {}
    original_tensor = torch.tensor
    original_to = torch.Tensor.to
    original_owners = mnist._vision_closure_coordinate_owners

    def host_owners(*args: Any) -> torch.Tensor:
        """Capture the real owner map before its device transfer."""
        owners = original_owners(*args)
        captured["owners"] = owners
        return owners

    def host_to(tensor: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Redirect only the computed closure owner map to host storage."""
        if tensor is captured.get("owners") and not args and kwargs == {"device": "cuda"}:
            captured["owners_transferred"] = True
            return tensor
        return original_to(tensor, *args, **kwargs)

    def host_tensor(*args: Any, **kwargs: Any) -> torch.Tensor:
        """Redirect only the closure size constructor to host storage."""
        if (kwargs.get("device") == "cuda" and kwargs.get("dtype") == torch.int64
                and args == (captured.get("expected_sizes"),)):
            captured["sizes_constructed"] = True
            kwargs["device"] = "cpu"
        return original_tensor(*args, **kwargs)

    def unexpected_membership(*args: Any, **kwargs: Any) -> None:
        """Reject calls to the registration-only membership boundary."""
        raise AssertionError("unexpected closure membership operation")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(mnist, "_seed_process", lambda config: None)
    monkeypatch.setattr(mnist, "_build_model_with_initialisation_stream", lambda factory, root_seed: factory())
    original_zeros = torch.zeros

    def host_zeros(*args: Any, **kwargs: Any) -> torch.Tensor:
        """Redirect CUDA setup allocation to host storage for this test."""
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return original_zeros(*args, **kwargs)

    def cat_construction_double(**kwargs: Any) -> Any:
        """Bind actual geometry while recording the pre-construction latch."""
        captured.update(kwargs)
        acquire = getclosurevars(kwargs["exact_fn"]).nonlocals["acquire_exact"]
        state = getclosurevars(acquire).nonlocals["state"]
        captured["state"] = state
        captured["initial_latch"] = state["fatal_selector_status"]
        geometry = mnist._build_vision_geometry(kwargs["model"], kwargs["config"])
        named = dict(kwargs["model"].named_parameters())
        pairs = tuple((entry.name, named[entry.name]) for entry in geometry.entries)
        offsets = tuple((entry.offset_start, entry.offset_end) for entry in geometry.entries)
        assert list(named) == [name for name, _ in pairs]
        assert [(name, tuple(parameter.shape), *offset) for (name, parameter), offset in zip(pairs, offsets, strict=True)] == [
            ("conv1.weight", (16, 1, 3, 3), 0, 144), ("conv1.bias", (16,), 144, 160),
            ("conv2.weight", (32, 16, 3, 3), 160, 4768), ("conv2.bias", (32,), 4768, 4800),
            ("fc1.weight", (64, 1568), 4800, 105152), ("fc1.bias", (64,), 105152, 105216),
            ("fc2.weight", (10, 64), 105216, 105856), ("fc2.bias", (10,), 105856, 105866),
        ]
        assert all(parameter.requires_grad and parameter is named[name] for name, parameter in pairs)
        captured["selected"] = sorted((*geometry.forced_indices, *geometry.units[0].flat_indices))
        ids = tuple(unit.unit_id for unit in geometry.units)
        families = tuple(unit.family for unit in geometry.units)
        runs = tuple(tuple((run.start, run.stop, run.step)
                           for run in compact_domain(unit.flat_indices).runs) for unit in geometry.units)
        forced = tuple((run.start, run.stop, run.step) for run in compact_domain(geometry.forced_indices).runs)
        captured["expected_sizes"] = tuple(sum(len(range(*run)) for run in unit) for unit in runs)
        captured["bound"] = (pairs, offsets, ids, families, runs, forced)
        kwargs["bind_coordinate_data"](*captured["bound"])
        assert captured["owners_transferred"] and captured["sizes_constructed"]
        assert state["closure_owners"] is captured["owners"]
        assert state["closure_owners"].dtype == torch.int64
        assert state["closure_owners"].shape == (offsets[-1][1],)
        for start, stop, stride in forced:
            assert torch.all(state["closure_owners"][start:stop:stride] == -1)
        for ordinal, unit in enumerate(runs):
            for start, stop, stride in unit:
                assert torch.all(state["closure_owners"][start:stop:stride] == ordinal)
        assert state["closure_sizes"].tolist() == list(captured["expected_sizes"])
        assert state["closure_sizes"].dtype == torch.int64
        owner = object.__new__(SparseUpdateApplier)
        owner.parameter_records = tuple(_ParameterRecord(name, parameter, start, stop)
                                        for (name, parameter), (start, stop) in zip(pairs, offsets, strict=True))
        owner.optimizer_cfg = {"weight_decay_scope": config.optimizer.weight_decay_scope,
                               "weight_decay_mode": config.optimizer.weight_decay_mode}
        owner._typed_optimizer_options = mnist.optimizer_options(config)
        owner.weight_decay = owner._typed_optimizer_options.weight_decay
        owner.decay_parameter_membership = (False,) * len(pairs)
        cat_double.optimiser = owner
        return cat_double

    calls: list[tuple[str, tuple[Any, ...]]] = []

    def host_pool_double(*args: Any) -> None:
        """Record the CUDA pool boundary and zero its host output."""
        calls.append(("pool", args))
        args[-1].zero_()

    def host_input_adjoint_double(*args: Any) -> None:
        """Record the CUDA convolution adjoint boundary and zero its host output."""
        calls.append(("adjoint", args))
        args[-1].zero_()

    def host_conv_double(*args: Any) -> None:
        """Record the selected convolution operation and inject a host error."""
        calls.append(("conv", args))
        args[-3].fill_(73)

    def host_linear_double(*args: Any) -> None:
        """Record the selected linear operation without executing CUDA."""
        calls.append(("linear", args))

    monkeypatch.setattr(torch, "zeros", host_zeros)
    monkeypatch.setattr(torch, "tensor", host_tensor)
    monkeypatch.setattr(torch.Tensor, "to", host_to)
    monkeypatch.setattr(mnist, "_vision_closure_coordinate_owners", host_owners)
    monkeypatch.setattr(mnist, "build_public_cat_step", cat_construction_double)
    monkeypatch.setattr(mnist, "ensure_lowrank_extension_loaded", lambda *args: None)
    monkeypatch.setattr(mnist, "require_registered_ops", lambda *args: None)
    monkeypatch.setattr(torch.ops.CAT, "maxpool2d_adjoint_out", host_pool_double, raising=False)
    monkeypatch.setattr(torch.ops.CAT, "conv2d_input_adjoint_out", host_input_adjoint_double, raising=False)
    monkeypatch.setattr(torch.ops.CAT, "conv2d_selected_output_channel_backward_values", host_conv_double, raising=False)
    monkeypatch.setattr(torch.ops.CAT, "linear_selected_backward_values", host_linear_double, raising=False)
    monkeypatch.setattr(torch.ops.CAT, "vision_closure_membership_out", unexpected_membership, raising=False)
    batch = (torch.zeros(2, 1, 28, 28), torch.tensor([0, 1]))
    fashion = family.startswith("fashion")
    factory = fashion_mnist.FashionMNISTConvNet if fashion else mnist.MNISTConvNet
    train = VerifiedTestLoader([batch])
    workload = mnist.build_vision_image_workload(
        config, dataset_name="FashionMNIST" if fashion else "MNIST", model_factory=factory,
        data_builder=lambda config: (train, [batch]), allowed_use_cases={family},
    )
    assert workload.metadata["vision_raw_data_identity"] is train.vision_raw_data_identity
    pairs, offsets, *_ = captured["bound"]
    spans = {name: (start, stop) for (name, _), (start, stop) in zip(pairs, offsets, strict=True)}
    assert captured["model"] is workload.model
    assert all(parameter is dict(workload.model.named_parameters())[name] for name, parameter in pairs)
    provenance = workload._model_provenance
    assert [(entry["name"], entry["shape"], entry["offset_start"], entry["offset_end"])
            for entry in provenance["parameters"]] == [
                (name, list(parameter.shape), start, stop)
                for (name, parameter), (start, stop) in zip(pairs, offsets, strict=True)
            ]
    assert len(provenance["groups"]) == 1
    group = provenance["groups"][0]
    assert group["members"] == [name for name, _ in pairs]
    assert group["rule"] == config.optimizer.rule
    assert group["scope"] == config.optimizer.weight_decay_scope
    assert group["mode"] == config.optimizer.weight_decay_mode
    assert group["learning_rate"] == config.optimizer.learning_rate
    assert group["decay_member"] is False
    assert group["exact_decay"] == group["estimated_decay"] == 0.0
    state = captured["state"]
    assert state["native_all_active"] is False
    assert captured["initial_latch"] is not selector_latch
    active = torch.tensor(captured["selected"], dtype=torch.int64)
    count = torch.tensor(active.numel(), dtype=torch.int64)
    exact = torch.full((active.numel(),), float("nan"))
    logits = captured["forward_fn"](batch, active_indices=active, active_count=count, step=0)
    loss = captured["loss_fn"](logits, batch, step=0)
    assert state["parameter_closure_channels"].tolist() == [0]
    assert state["parameter_closure_columns"].tolist() == list(range(49))
    step = object.__new__(CATStep)
    step._selector = selector
    step._estimator = cat_double.estimator

    for latch in (selector_latch, captured["initial_latch"], selector_latch):
        calls.clear()
        selector_latch.zero_()
        captured["initial_latch"].zero_()
        state["fatal_selector_status"] = latch
        assert captured["exact_fn"](loss, active_indices=active, active_count=count, exact_out=exact, step=0) is None
        assert [kind for kind, _ in calls] == ["pool", "adjoint", "pool", "conv", "conv", "linear", "linear"]
        adjoints = calls[:3]
        assert [tuple(args[-1].shape) for _, args in adjoints] == [
            (2, 1, 14, 14), (2, 16, 14, 14), (2, 16, 28, 28)
        ]
        assert all(args[12 if kind == "pool" else 13] is latch for kind, args in adjoints)
        assert all(args[-2] is estimator_latch for _, args in adjoints)
        selected = calls[3:]
        for kind, args in selected:
            assert args[2] is active and args[3] is count
            assert args[4] == 105866
            assert args[18 if kind == "conv" else 10] is latch
            assert args[-2] is estimator_latch
            assert args[-1] is exact
        assert latch.shape == torch.Size([]) and latch.dtype == torch.int32
        assert [(args[5], args[6]) for _, args in selected] == [
            (0, 144), (160, 4768), (4800, 105152), (105216, 105856)
        ]
        assert selected[1][1][1].shape[1] == 32
        assert selected[2][1][0].shape[1] == 1568
        assert latch.item() == 73
        if latch is selector_latch:
            assert captured["initial_latch"].item() == 0
            with pytest.raises(RuntimeError, match="runtime_error=73"):
                step._raise_if_device_failure(0)
        else:
            assert selector_latch.item() == 0
            step._raise_if_device_failure(0)


@pytest.mark.parametrize("family", ["linear_mnist", "fashion_linear"])
@pytest.mark.parametrize("compute", ["dense", "cpp_kernel"])
def test_linear_cat_exact_uses_selector_latch(monkeypatch: pytest.MonkeyPatch, family: str, compute: str) -> None:
    """Linear CAT exact callbacks pass the selector latch to the operator boundary."""
    config = load_and_validate_config(Path(f"configs/test-suite/{family}/reference_condition/experiment.toml"))
    config = replace(config, cat=replace(config.cat, compute_level=compute))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(mnist, "_seed_process", lambda config: None)
    monkeypatch.setattr(mnist, "_build_model_with_initialisation_stream", lambda factory, root_seed: factory())
    for name in ("empty", "zeros", "full", "tensor"):
        original = getattr(torch, name)

        def host_allocation(*args: Any, _original: Any = original, **kwargs: Any) -> Any:
            """Redirect CUDA setup allocations to host storage for this diagnostic."""
            if kwargs.get("device") == "cuda":
                kwargs["device"] = "cpu"
            return _original(*args, **kwargs)

        monkeypatch.setattr(torch, name, host_allocation)
    monkeypatch.setattr(mnist, "ensure_lowrank_extension_loaded", lambda *args: None)
    monkeypatch.setattr(mnist, "require_registered_ops", lambda *args: None)
    monkeypatch.setattr(mnist, "_model_applier_provenance", lambda model, optimiser: {})
    latch = torch.zeros((), dtype=torch.int32)
    captured: dict[str, Any] = {}
    estimator_latch = torch.zeros((), dtype=torch.int32)
    cat_double = SimpleNamespace(optimiser=object(), selector=SimpleNamespace(fatal_selector_status=latch),
                                 estimator=SimpleNamespace(fatal_estimator_status=estimator_latch))

    def cat_construction_double(**kwargs: Any) -> Any:
        """Bind real model parameters without constructing a CAT runtime."""
        captured.update(kwargs)
        captured["initial_latch"] = getclosurevars(kwargs["exact_fn"]).nonlocals["state"]["fatal_selector_status"]
        pairs = tuple(kwargs["model"].named_parameters())
        offsets = []
        start = 0
        for _, parameter in pairs:
            offsets.append((start, start + parameter.numel()))
            start += parameter.numel()
        kwargs["bind_coordinate_data"](pairs, tuple(offsets), (), (), (), ())
        return cat_double

    monkeypatch.setattr(mnist, "build_public_cat_step", cat_construction_double)
    seen: list[torch.Tensor] = []
    outputs: list[torch.Tensor] = []
    failures: list[torch.Tensor] = []

    def native_boundary_double(*args: Any) -> None:
        """Record the latch received by the unexecuted native operator."""
        seen.append(args[5] if compute == "dense" else args[6])
        if compute != "dense":
            assert args[7] is estimator_latch
        if compute == "dense":
            outputs.append(args[4])
            failures.append(args[6])

    op = "compact_indexed_values_copy_out" if compute == "dense" else "linear_selected_row_backward_values"
    monkeypatch.setattr(torch.ops.CAT, op, native_boundary_double, raising=False)
    batch = (torch.zeros(2, 1, 28, 28), torch.tensor([0, 1]))
    model_factory = mnist.MNISTLinear if family == "linear_mnist" else fashion_mnist.FashionMNISTLinear
    train = VerifiedTestLoader([batch])
    workload = mnist.build_linear_image_workload(config, dataset_name="MNIST", model_factory=model_factory,
                                                 data_builder=lambda config: (train, [batch]),
                                                 allowed_use_cases={family})
    assert workload.metadata["vision_raw_data_identity"] is train.vision_raw_data_identity
    active = torch.tensor([0], dtype=torch.int64)
    count = torch.tensor(1, dtype=torch.int64)
    exact = torch.empty(1)
    logits = captured["forward_fn"](batch, active_indices=active, active_count=count, step=0)
    loss = captured["loss_fn"](logits, batch, step=0)
    assert captured["exact_fn"](loss, active_indices=active, active_count=count, exact_out=exact, step=0) is None
    assert workload.optimiser is None
    assert seen[0].shape == torch.Size([]) and seen[0].dtype == torch.int32
    if compute == "dense":
        assert outputs[0] is exact
        assert failures[0].shape == torch.Size([]) and failures[0].dtype == torch.int64
    assert len(seen) == 1 and seen[0] is latch
    assert captured["initial_latch"] is not latch


@pytest.mark.parametrize("family", ["mnist_mlp", "mnist_convnet"])
def test_native_vision_builder_keeps_owner_and_latch(monkeypatch: pytest.MonkeyPatch, family: str) -> None:
    """Native acquisition receives its original control and selector latch."""
    _, workload, batch = _workload(monkeypatch, family, native=True)
    assert workload.optimiser is None
    control = workload.native_control
    captured: list[dict[str, Any]] = []

    def acquire(**kwargs: Any) -> torch.Tensor:
        """Inspect the native extension boundary without executing a kernel."""
        captured.append(kwargs)
        return kwargs["values"]

    monkeypatch.setattr(mnist, "_acquire_vision_native_exact", acquire)
    original_empty = torch.empty

    def host_empty(*args: Any, **kwargs: Any) -> torch.Tensor:
        """Redirect the acquisition output allocation to the host."""
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return original_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", host_empty)
    prediction = workload.forward(None, batch, step=0)
    loss = workload.loss(prediction, batch, step=0)
    workload.acquire_exact(None, loss, step=0)
    assert captured[0]["fatal_selector_status"] is control.fatal_selector_status is control.setup_latch
    assert captured[0]["fatal_estimator_status"] is control.fatal_estimator_status
    assert captured[0]["active_indices"] is control.all_indices
    assert captured[0]["active_count"] is control.all_count_device
    assert captured[0]["model"] is workload.model


@pytest.mark.parametrize("family", ["mnist_mlp", "mnist_convnet", "fashion_mlp", "fashion_convnet"])
def test_vision_baseline_owns_pinned_sgd(monkeypatch: pytest.MonkeyPatch, family: str) -> None:
    """The real builder retains an eagerly initialised single-tensor SGD owner."""
    _, workload, _ = _workload(monkeypatch, family)
    owner = workload.optimiser
    assert isinstance(owner, torch.optim.SGD)
    assert owner.defaults["foreach"] is False
    assert owner.defaults["fused"] is False
    assert all(parameter.grad is not None for parameter in workload.model.parameters())
    assert all(torch.count_nonzero(parameter.grad) == 0 for parameter in workload.model.parameters())
    named = dict(workload.model.named_parameters())
    assert [parameter for group in owner.param_groups for parameter in group["params"]] == list(named.values())
    record = workload._model_provenance
    assert [entry["name"] for entry in record["parameters"]] == list(named)
    assert record["groups"][0]["rule"] == "sgd"
    assert record["groups"][0]["learning_rate"] == owner.param_groups[0]["lr"]


@pytest.mark.parametrize("family", ["mnist_mlp", "mnist_convnet", "fashion_mlp", "fashion_convnet"])
def test_real_vision_steps_match_independent_sgd(monkeypatch: pytest.MonkeyPatch, family: str) -> None:
    """Real callback steps and held-out accuracy match a separate pinned SGD."""
    config, workload, batch = _workload(monkeypatch, family)
    oracle = deepcopy(workload.model)
    independent = torch.optim.SGD(oracle.parameters(), lr=float(config.optimizer.learning_rate),
                                  foreach=False, fused=False)
    owner = workload.optimiser
    resets: list[bool] = []
    original_reset = owner.zero_grad

    def zero_grad(*, set_to_none: bool = True) -> None:
        """Record the actual reset policy without replacing the operation."""
        resets.append(set_to_none)
        original_reset(set_to_none=set_to_none)

    monkeypatch.setattr(owner, "zero_grad", zero_grad)
    gradients = tuple(parameter.grad for parameter in workload.model.parameters())
    validation = (torch.ones(2, 1, 28, 28), torch.tensor([2, 3]))
    workload.evaluation_loader[:] = [validation]
    calls: list[str] = []

    class Dispatch(TorchDispatchMode):
        """Record operations dispatched by the real optimiser."""
        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            calls.append(str(func))
            return func(*args, **(kwargs or {}))

    for step in range(3):
        independent.zero_grad(set_to_none=False)
        expected_loss = torch.nn.functional.cross_entropy(oracle(batch[0]), batch[1])
        expected_loss.backward()
        prediction = workload.forward(None, batch, step=step)
        loss = workload.loss(prediction, batch, step=step)
        exact = workload.acquire_exact(None, loss, step=step)
        assert isinstance(exact, torch.Tensor)
        torch.testing.assert_close(loss, expected_loss)
        for actual, expected, initial in zip(workload.model.parameters(), oracle.parameters(), gradients, strict=True):
            assert actual.grad is initial
            torch.testing.assert_close(actual.grad, expected.grad)
        calls.clear()
        with Dispatch():
            workload.prepare_optimizer_state(None, exact, None, step=step)
        assert not any(name.startswith("aten.add_") for name in calls)
        calls.clear()
        with Dispatch():
            workload.apply_update(None, exact, None, step=step)
        assert sum(name.startswith("aten.add_") for name in calls) == len(gradients)
        assert not any("foreach" in name or "fused" in name for name in calls)
        independent.step()
        for actual, expected in zip(workload.model.parameters(), oracle.parameters(), strict=True):
            torch.testing.assert_close(actual, expected)
            assert not owner.state[actual]
        with torch.no_grad():
            expected_accuracy = float((oracle(validation[0]).argmax(1) == validation[1]).float().mean())
        assert workload.evaluator()["validation_accuracy"] == expected_accuracy
    assert resets == [False, False, False]


@pytest.mark.parametrize("family", ["mnist_mlp", "mnist_convnet", "fashion_mlp", "fashion_convnet"])
def test_real_transaction_calls_one_sgd_step(monkeypatch: pytest.MonkeyPatch, family: str) -> None:
    """The real section transaction performs one pinned step in apply_update."""
    from experiments import training

    config, workload, batch = _workload(monkeypatch, family)
    workload.data_to_device = lambda batch, step: batch
    calls: list[str] = []
    original_step = workload.optimiser.step

    def step(*args: Any, **kwargs: Any) -> Any:
        """Count calls while retaining the actual optimiser implementation."""
        calls.append("step")
        return original_step(*args, **kwargs)

    monkeypatch.setattr(workload.optimiser, "step", step)

    class Recorder:
        """Record section order without CUDA events."""
        def write_value(self, name: str, value: Any) -> None:
            """Accept scalar section values written by the current recorder contract."""
            del name, value

        def begin_step(self, ordinal: int) -> None:
            calls.append("begin_step")

        def end_step(self, ordinal: int, *, outcome: str) -> None:
            pass

        def begin_section(self, section: str, ordinal: int) -> None:
            calls.append(section)

        def end_section(self, section: str, ordinal: int, *, outcome: str) -> None:
            pass

        def record_calculated_step_flops(self, **kwargs: Any) -> None:
            """Accept the current calculated-FLOP recording call."""
            del kwargs

        def record_language_activity(self, *args: Any, **kwargs: Any) -> None:
            """Accept the shared activity recording call."""
            del args, kwargs

        def record_completed_work(self, **kwargs: Any) -> None:
            """Accept the current completed-work recording call."""
            del kwargs

    resolved = training.resolve_training_step(config, workload, None, workload.optimiser)
    training._run_step_transaction(workload=workload, batch=batch, step=0,
                                   recorder=Recorder(), resolved_step=resolved)
    assert calls.count("step") == 1
    assert calls.index("optimizer_state") < calls.index("apply_update") < calls.index("step")
    assert calls.index("step") < calls.index("observe_active")


@pytest.mark.parametrize("family", ["mnist_mlp", "mnist_convnet"])
def test_vision_fp32_packing_has_no_flops(family: str) -> None:
    """FP32 exact-value packing does not perform floating-point arithmetic."""
    config = load_and_validate_config(Path(f"configs/test-suite/{family}/baseline_torch/experiment.toml"))
    model = mnist.MNISTMLP() if family == "mnist_mlp" else mnist.MNISTConvNet()
    geometry = mnist._build_vision_geometry(model, config)
    ledger = mnist._vision_image_flop_provider(config=config, model=model, geometry=geometry,
                                                step=0, examples=2, runtime=None,
                                                selection=None, estimate=None)
    assert ledger.section_flops["prepare_exact_values"] == 0


@pytest.mark.parametrize("family", ["mnist_mlp", "mnist_convnet"])
@pytest.mark.parametrize("route", ["baseline", "native", "cat_full", "cat_partial", "cat_zero"])
def test_vision_flop_ledger_reconciles_without_packing(
        monkeypatch: pytest.MonkeyPatch, family: str, route: str) -> None:
    """Compare actual ledgers with the former packing term at the composition boundary."""
    config = load_and_validate_config(Path(f"configs/test-suite/{family}/baseline_torch/experiment.toml"))
    model = mnist.MNISTMLP() if family == "mnist_mlp" else mnist.MNISTConvNet()
    geometry = mnist._build_vision_geometry(model, config)
    unit = geometry.units[0]
    unit_id = unit.unit_id
    active = unit.coordinate_cost
    runtime = None
    selection = None
    if route.startswith("cat_"):
        full = route == "cat_full"
        runtime = SimpleNamespace(selector=SimpleNamespace(selection_is_full_active=lambda step: full),
                                  estimator=SimpleNamespace(options=SimpleNamespace(name="zero")))
        selection = SimpleNamespace(diagnostics=SimpleNamespace(
            active_count_device=active if route == "cat_partial" else 0,
            selected_unit_ids=(unit_id,) if route == "cat_partial" else (),
        ))
    if route in {"baseline", "native", "cat_full"}:
        active = geometry.total_coordinates
    elif route == "cat_zero":
        active = 0
    original = mnist._compose_step_flops
    captured: list[dict[str, Any]] = []

    def capture(**kwargs: Any) -> Any:
        """Record composition inputs while running the real ledger builder."""
        captured.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(mnist, "_compose_step_flops", capture)
    actual = mnist._vision_image_flop_provider(
        config=config, model=model, geometry=geometry,
        unit_ids=tuple(item.unit_id for item in geometry.units),
        component_families=tuple(item.family for item in geometry.units), step=0, examples=2, runtime=runtime,
        selection=selection, estimate=None,
    )
    old = original(**{**captured[0], "exact_update": active})
    assert actual.section_flops["prepare_exact_values"] == 0
    assert actual.step_flops + active == old.step_flops
    assert all(actual.section_flops[name] == value for name, value in old.section_flops.items()
               if name != "prepare_exact_values")
    assert all(actual.operation_flops[name] == value for name, value in old.operation_flops.items()
               if not name.endswith("_exact_unscale_and_packing"))
    for section, value in actual.section_flops.items():
        assert value == sum(actual.operation_flops[name] for name, owner in actual.operation_sections.items()
                            if owner == section)
    assert sum(actual.section_flops.values()) == actual.step_flops
    assert actual.section_flops["apply_update"] == 2 * active
    if route == "cat_partial":
        selection.diagnostics.active_count_device = 0
        selection.diagnostics.selected_unit_ids = ()
        empty = mnist._vision_image_flop_provider(
            config=config, model=model, geometry=geometry, step=0, examples=2,
            runtime=runtime, selection=selection, estimate=None,
        )
        if family == "mnist_mlp":
            selected = mnist.selected_linear_row_gradient_flops(batch=2, input_width=784, active_rows=1, bias=True)
        else:
            selected = mnist.conv2d_selected_output_channel_gradient_flops(
                batch=2, input_channels=1, height=28, width=28,
                kernel_height=3, kernel_width=3, active_channels=1, bias=True,
            )
        assert actual.section_flops["exact_values"] - empty.section_flops["exact_values"] == selected


def test_vision_lowrank_ledger_preserves_estimator_work(monkeypatch: pytest.MonkeyPatch) -> None:
    """Valid realised LowRank facts remain counted after the packing correction."""
    config = load_and_validate_config(Path(
        "configs/test-suite/mnist_mlp/cat_ar0p1_lre_random_gradient_tensor/experiment.toml"))
    model = mnist.MNISTMLP()
    geometry = mnist._build_vision_geometry(model, config)
    unit = geometry.units[0]
    diagnostics = SimpleNamespace(
        active_count_device=unit.coordinate_cost, selected_unit_ids=(unit.unit_id,),
        dormant_count_device=geometry.total_coordinates - unit.coordinate_cost,
        lre_observe_facts={"retained_rank": 0, "projection_count": 1,
                           "rank_truncation_step_count": 0, "diagonal_projection_counts": (0,)},
        lre_query_facts={"rescue_count": 0, "eigen_floor_rescue_count": 0,
                         "jitter_retry_count": 0, "rescue_arithmetic_flops": 0,
                         "active_diagonal_clamp_count": 0,
                         "conditional_variance_roundoff_clamp_count": 0, "psd_jitter_used_last": 0.0},
    )
    runtime = SimpleNamespace(selector=SimpleNamespace(selection_is_full_active=lambda step: False),
                              estimator=SimpleNamespace(options=SimpleNamespace(name="lowrank_diagonal"),
                                                        settings={"projection_ridge": 1e-6}))
    captured: list[dict[str, Any]] = []
    original = mnist._compose_step_flops

    def capture(**kwargs: Any) -> Any:
        """Capture the realised operation counts at the existing composition boundary."""
        captured.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(mnist, "_compose_step_flops", capture)
    ledger = mnist._vision_image_flop_provider(config=config, model=model, geometry=geometry,
                                                step=0, examples=2, runtime=runtime,
                                                selection=SimpleNamespace(diagnostics=diagnostics), estimate=None)
    old = original(**{**captured[0], "exact_update": unit.coordinate_cost})
    assert ledger.section_flops["estimate_dormant"] > 0
    assert ledger.section_flops["observe_active"] > 0
    assert ledger.section_flops["estimate_dormant"] == old.section_flops["estimate_dormant"]
    assert ledger.section_flops["observe_active"] == old.section_flops["observe_active"]
    assert ledger.step_flops + unit.coordinate_cost == old.step_flops
