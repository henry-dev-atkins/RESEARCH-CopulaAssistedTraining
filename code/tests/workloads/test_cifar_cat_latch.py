"""CPU boundary tests for CIFAR CAT acquisition status ownership."""

from contextlib import nullcontext
import ast
from dataclasses import replace
from inspect import getclosurevars
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from experiments.config import load_and_validate_config
from experiments.protocols import validate_protocol_table
from experiments.workloads import cifar10
from tests.experiments.test_vision_loaded_data_identity import VerifiedTestLoader


def _replace_protocol_values(config: Any, values: dict[str, Any]) -> Any:
    """Rebuild a protocol card after changing its canonical test values."""
    card = validate_protocol_table(config.protocol.protocol_id, values)
    return replace(config, protocol=card)


def test_cifar_extension_native_baseline_requests_all_active_writer() -> None:
    """The extension control selects its full-domain native producer."""
    import inspect
    import textwrap

    source = textwrap.dedent(inspect.getsource(cifar10._build_cifar_extension_workload))
    tree = ast.parse(source)
    acquire = next(node for node in ast.walk(tree)
                   if isinstance(node, ast.FunctionDef) and node.name == "acquire_exact")
    branch = next(node for node in acquire.body
                  if isinstance(node, ast.If) and isinstance(node.test, ast.Name)
                  and node.test.id == "baseline_cpp")
    call = next(node for node in ast.walk(branch)
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "_acquire_cifar10_native_exact")
    keyword = next((item for item in call.keywords if item.arg == "all_active_backend"), None)
    assert keyword is not None and isinstance(keyword.value, ast.Constant) and keyword.value.value is True


def _sampling_fixture(config: Any) -> tuple[Any, Any]:
    """Supply one coherent sampled batch and its bound selector metadata."""
    batch_size = int(config.data.batch_size)
    policy = config.protocol.values["sampler"]
    observations: list[tuple[torch.Tensor, torch.Tensor]] = []

    def observe(positions: torch.Tensor, losses: torch.Tensor) -> None:
        """Capture the real loss callback's sampling operands."""
        observations.append((positions, losses.detach().clone()))

    controller = SimpleNamespace(policy=policy, draws_per_epoch=config.protocol.values["draws_per_epoch"],
                                 example_count=batch_size, epoch_count=config.training.epochs,
                                 root_seed=config.experiment.seed, setup_record={"policy": policy},
                                 observe=observe, observations=observations)
    selector = SimpleNamespace(root_seed=config.experiment.seed,
                               geometry=SimpleNamespace(candidate_indices=range(10)),
                               active_ratio=config.cat.active_ratio, active_count=None,
                               warmup_steps=config.cat.warmup_steps,
                               selector_name=config.cat.selector["name"],
                               selector_unit=config.cat.selector["unit"])
    return controller, selector


@pytest.mark.parametrize("route", ["native", "residual", "tensor", "kd", "sampling"])
@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("all_active", [False, True])
def test_cifar_cat_acquisition_uses_selector_latch(
        monkeypatch: pytest.MonkeyPatch, route: str, direct: bool, all_active: bool,
        ) -> None:
    """Real builder callbacks pass the CAT selector's persistent latch to acquisition."""
    family = {"kd": "cifar10_kd", "sampling": "cifar10_loss_sampling"}.get(route, "cifar10_resnet18")
    config = load_and_validate_config(Path(f"configs/test-suite/{family}/reference_condition/experiment.toml"))
    if route in {"residual", "tensor"}:
        selector = dict(config.cat.selector)
        if route == "residual":
            selector["unit"] = "residual_block"
        config = replace(config, cat=replace(config.cat, selector=selector,
                         closure="parameter" if route == "residual" else "gradient",
                         compute_level="tensor" if route == "tensor" else "cpp_kernel"),
                         data=replace(config.data, batch_size=1))
    if route == "kd":
        values = dict(config.protocol.values, teacher_path="test", teacher_sha256="0" * 64)
        config = _replace_protocol_values(config, values)
    if route == "sampling":
        controller, sampling_selector = _sampling_fixture(config)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda seed: None)
    monkeypatch.setattr(torch.random, "fork_rng", lambda **kwargs: nullcontext())
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self: self)
    monkeypatch.setattr(cifar10, "_seed_process", lambda config: None)
    monkeypatch.setattr(cifar10, "seed_process", lambda config: None)
    monkeypatch.setattr(cifar10, "require_cuda_config", lambda *args: None)
    loader = VerifiedTestLoader([None])
    monkeypatch.setattr(cifar10, "build_cifar10_data", lambda *args, **kwargs: (loader, [None]))
    monkeypatch.setattr(cifar10, "_build_cuda_sampling_data", lambda config: (loader, [None], controller))
    monkeypatch.setattr(cifar10, "_load_verified_teacher", lambda config: torch.nn.Identity())
    monkeypatch.setattr(cifar10, "ensure_lowrank_extension_loaded", lambda *args: None)
    monkeypatch.setattr(cifar10, "require_registered_ops", lambda *args: None)
    monkeypatch.setattr(cifar10, "_require_cifar_extension_native_ops", lambda **kwargs: None)
    monkeypatch.setattr(cifar10, "_require_cifar10_cat_route", lambda *args: None)
    monkeypatch.setattr(cifar10, "_cifar_training_batch_sizes", lambda *args: (1,))
    monkeypatch.setattr(cifar10, "_allocate_cifar10_cudnn_workspace", lambda *args: (object(), {}))
    monkeypatch.setattr(cifar10, "_model_applier_provenance", lambda *args: {})
    monkeypatch.setattr(cifar10, "_cifar_resnet18_graph_digest", lambda model: "test")
    monkeypatch.setattr(cifar10, "_cifar10_native_backend_is_all_active", lambda *args: all_active)

    for name in ("empty", "zeros", "tensor", "arange"):
        original = getattr(torch, name)

        def host_allocation(*args: Any, _original: Any = original, _name: str = name, **kwargs: Any) -> torch.Tensor:
            """Replace setup-only CUDA buffers with small CPU buffers."""
            if kwargs.get("device") == "cuda":
                kwargs["device"] = "cpu"
                if _name == "empty":
                    args = (1,)
            return _original(*args, **kwargs)

        monkeypatch.setattr(torch, name, host_allocation)

    latch = torch.zeros((), dtype=torch.int32)
    estimator_latch = torch.zeros((), dtype=torch.int32)
    cat = SimpleNamespace(selector=SimpleNamespace(fatal_selector_status=latch),
                          estimator=SimpleNamespace(fatal_estimator_status=estimator_latch), optimiser=object(),
                          _selector=None,
                          _optimiser=object(),
                          _fatal_status_tensors=lambda: (latch, estimator_latch))
    if route == "sampling":
        sampling_selector.fatal_selector_status = latch
        cat.selector = sampling_selector
    cat._selector = cat.selector
    captured: dict[str, Any] = {}

    def build_cat(**kwargs: Any) -> Any:
        """Bind actual parameters and capture the real workload callbacks."""
        captured.update(kwargs)
        pair = next(iter(kwargs["model"].named_parameters()))
        captured["pairs"] = (pair,)
        if route == "sampling":
            cat.selector.geometry.candidate_indices = range(pair[1].numel())
        kwargs["setup_bindings"].update({
            "cat_optimiser": cat.optimiser,
            "cat_selector": cat.selector,
            "cat_fatal_selector_status": cat.selector.fatal_selector_status,
            "cat_fatal_estimator_status": cat.estimator.fatal_estimator_status,
            "cat_selector_status": cat.selector.fatal_selector_status,
            "cat_estimator_status": cat.estimator.fatal_estimator_status,
            "cat_first_failed_step_device": torch.full((), -1, dtype=torch.int64),
        })
        kwargs["bind_coordinate_data"]((pair,), ((0, pair[1].numel()),), ("unit",),
                                       ("unit",), (((0, 1, 1),),), ())
        return cat

    monkeypatch.setattr(cifar10, "build_public_cat_step", build_cat)
    calls: list[dict[str, Any]] = []

    def native_exact(**kwargs: Any) -> None:
        """Inject an acquisition failure at the native boundary."""
        calls.append(kwargs)
        kwargs["fatal_selector_status"].fill_(17)

    def tensor_exact(**kwargs: Any) -> None:
        """Inject an acquisition failure through the tensor helper state."""
        calls.append(kwargs)
        kwargs["state"]["cat_selector_status"].fill_(17)

    monkeypatch.setattr(cifar10, "_acquire_cifar10_native_exact", native_exact)
    monkeypatch.setattr(cifar10, "_acquire_cifar10_tensor_exact", tensor_exact)
    if route in {"kd", "sampling"}:
        workload = cifar10._build_cifar_extension_workload(
            config, extension="knowledge_distillation" if route == "kd" else "loss_sampling")
    else:
        workload = cifar10.build_cifar10_workload(config)
    if route == "sampling":
        assert workload.metadata["sampling_component"] is controller
        assert workload.metadata["data_provenance"]["cifar_sampling_setup"] is controller.setup_record
        plans = workload.metadata["rng"]["child_stream_draw_plans"]
        assert plans["loss_sampler"]["draws_per_epoch"] == controller.draws_per_epoch
        assert plans["selector"]["candidate_coordinates"] == len(cat.selector.geometry.candidate_indices)
    indices = torch.tensor([0], dtype=torch.int64)
    count = torch.tensor(1, dtype=torch.int64)
    output = torch.empty(1)
    selection = SimpleNamespace(active_indices=indices, diagnostics=SimpleNamespace(active_count_device=count))
    if direct:
        workload.acquire_exact(selection, torch.tensor(0.0), step=0, exact_out=output)
    else:
        captured["exact_fn"](torch.tensor(0.0), active_indices=indices, active_count=count, exact_out=output, step=0)
    call = calls[0]
    actual = call.get("fatal_selector_status", call["state"]["cat_selector_status"])
    assert actual is latch
    if route != "tensor":
        assert call["fatal_estimator_status"] is estimator_latch
    assert latch.item() == 17
    assert call["state"]["coordinate_data"][0] == captured["pairs"]
    assert call["active_indices"] is indices
    assert call["active_count"] is count
    if route != "tensor":
        assert call["all_active_backend"] is all_active


def test_tensor_helper_without_cat_status_retains_non_cat_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    """The standalone tensor helper still supplies a local status when none exists."""
    model = torch.nn.Sequential(torch.nn.Linear(2, 1))
    source = torch.ones(1, 2)
    state = {"target": torch.tensor([0]), "cifar10_exact": {"present": True},
             "linear_sources": {"0": (source, source)}}
    seen: list[torch.Tensor] = []

    def adjoint(*args: Any, fatal_status: torch.Tensor, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Record the helper's status without CUDA or graph construction."""
        seen.append(fatal_status)
        return {"0": torch.ones(1, 1)}

    monkeypatch.setattr(cifar10, "_cifar10_resnet18_activation_adjoint", adjoint)
    out = torch.zeros(0)
    cifar10._acquire_cifar10_tensor_exact(
        state=state, model=model, parameter_spans=(("0.weight", 0, 2), ("0.bias", 2, 3)),
        active_indices=torch.empty(0, dtype=torch.int64), active_count=torch.tensor(0), values=out)
    assert seen[0].item() == 0
    assert "cat_selector_status" not in state


def test_native_baseline_uses_control_latch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Native dense acquisition keeps its control-owned status."""
    config = load_and_validate_config(Path("configs/test-suite/cifar10_resnet18/baseline_cpp/experiment.toml"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda seed: None)
    monkeypatch.setattr(torch.random, "fork_rng", lambda **kwargs: nullcontext())
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self: self)
    monkeypatch.setattr(cifar10, "_seed_process", lambda config: None)
    monkeypatch.setattr(cifar10, "build_cifar10_data", lambda *args: (VerifiedTestLoader([None]), [None]))
    monkeypatch.setattr(cifar10, "ensure_lowrank_extension_loaded", lambda *args: None)
    monkeypatch.setattr(cifar10, "require_registered_ops", lambda *args: None)
    monkeypatch.setattr(cifar10, "_cifar_training_batch_sizes", lambda *args: (1,))
    monkeypatch.setattr(cifar10, "_allocate_cifar10_cudnn_workspace", lambda *args: (object(), {}))
    monkeypatch.setattr(cifar10, "_model_applier_provenance", lambda *args: {})
    monkeypatch.setattr(cifar10, "_cifar_resnet18_graph_digest", lambda model: "test")
    original_empty, original_zeros = torch.empty, torch.zeros

    def host_buffer(*args: Any, _factory: Any, **kwargs: Any) -> torch.Tensor:
        """Redirect setup-only native buffers to small CPU tensors."""
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
            args = (1,)
        return _factory(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", lambda *args, **kwargs: host_buffer(*args, _factory=original_empty, **kwargs))
    monkeypatch.setattr(torch, "zeros", lambda *args, **kwargs: host_buffer(*args, _factory=original_zeros, **kwargs))
    latch = torch.tensor(0, dtype=torch.int32)
    control = SimpleNamespace(fatal_selector_status=latch, fatal_estimator_status=torch.zeros((), dtype=torch.int32), all_indices=torch.tensor([0]),
                              all_count_device=torch.tensor(1), optimizer_applier=object())
    monkeypatch.setattr(cifar10, "build_native_full_control_state", lambda *args, **kwargs: control)
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(cifar10, "_acquire_cifar10_native_exact", lambda **kwargs: calls.append(kwargs))
    workload = cifar10.build_cifar10_workload(config)
    workload.acquire_exact(None, torch.tensor(0.0), step=0, exact_out=torch.empty(1))
    assert calls[0]["fatal_selector_status"] is control.fatal_selector_status
    assert calls[0]["fatal_estimator_status"] is control.fatal_estimator_status


def _real_acquisition_workload(monkeypatch: pytest.MonkeyPatch, route: str) -> tuple[Any, Any, Any, Any]:
    """Build real callbacks and real parameter spans with CPU-only setup boundaries."""
    family = {"kd": "cifar10_kd", "sampling": "cifar10_loss_sampling"}.get(route, "cifar10_resnet18")
    condition = "baseline_cpp" if route == "baseline" else "reference_condition"
    config = load_and_validate_config(Path(f"configs/test-suite/{family}/{condition}/experiment.toml"))
    if route == "tensor":
        config = replace(config, cat=replace(config.cat, compute_level="tensor"))
    if route == "residual":
        config = replace(config, cat=replace(config.cat, closure="parameter",
                         selector=dict(config.cat.selector, unit="residual_block")),
                         data=replace(config.data, batch_size=2))
    if route == "kd":
        config = _replace_protocol_values(config, dict(
            config.protocol.values, teacher_path="test", teacher_sha256="0" * 64))
    if route == "sampling":
        controller, sampling_selector = _sampling_fixture(config)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda seed: None)
    monkeypatch.setattr(torch.random, "fork_rng", lambda **kwargs: nullcontext())
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self: self)
    monkeypatch.setattr(cifar10, "_seed_process", lambda config: None)
    monkeypatch.setattr(cifar10, "seed_process", lambda config: None)
    monkeypatch.setattr(cifar10, "require_cuda_config", lambda *args: None)
    loader = VerifiedTestLoader([None])
    monkeypatch.setattr(cifar10, "build_cifar10_data", lambda *args, **kwargs: (loader, [None]))
    monkeypatch.setattr(cifar10, "_build_cuda_sampling_data", lambda config: (loader, [None], controller))

    class Teacher(torch.nn.Module):
        """CPU-only teacher boundary for the KD callback."""
        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            return torch.zeros(inputs.shape[0], 10)

    monkeypatch.setattr(cifar10, "_load_verified_teacher", lambda config: Teacher())
    monkeypatch.setattr(cifar10, "ensure_lowrank_extension_loaded", lambda *args: None)
    monkeypatch.setattr(cifar10, "require_registered_ops", lambda *args: None)
    monkeypatch.setattr(cifar10, "_require_cifar_extension_native_ops", lambda **kwargs: None)
    monkeypatch.setattr(cifar10, "_require_cifar10_cat_route", lambda *args: None)
    monkeypatch.setattr(cifar10, "_cifar_training_batch_sizes", lambda *args: (2,))

    def workspace(model: torch.nn.Module, sizes: Any) -> tuple[torch.Tensor, dict]:
        """Supply a CPU workspace and cached algorithms at the CUDA setup boundary."""
        algorithms = {(name, 2): 0 for name, module in model.named_modules() if isinstance(module, torch.nn.Conv2d)}
        return torch.empty(1, dtype=torch.uint8), algorithms

    monkeypatch.setattr(cifar10, "_allocate_cifar10_cudnn_workspace", workspace)
    monkeypatch.setattr(cifar10, "_model_applier_provenance", lambda *args: {})
    monkeypatch.setattr(cifar10, "_cifar_resnet18_graph_digest", lambda model: "test")
    if route in {"residual", "baseline"}:
        for name in ("empty", "zeros", "tensor", "arange"):
            original = getattr(torch, name)

            def host_allocation(*args: Any, _original: Any = original, _name: str = name, **kwargs: Any) -> torch.Tensor:
                """Redirect setup buffers and use the test batch's smaller spatial shape."""
                if kwargs.get("device") == "cuda":
                    kwargs["device"] = "cpu"
                    if route == "residual" and _name == "empty" and args and isinstance(args[0], tuple) and len(args[0]) == 4:
                        shape = args[0]
                        args = ((shape[0], shape[1], shape[2] // 4, shape[3] // 4), *args[1:])
                return _original(*args, **kwargs)

            monkeypatch.setattr(torch, name, host_allocation)

    def cpu_batchnorm(name: str, layer: Any, inputs: torch.Tensor, sources: dict, exact: dict,
                      *, retain_normalized: bool) -> torch.Tensor:
        """Replace cuDNN forward while retaining the real CPU autograd graph and statistics."""
        mean = inputs.mean((0, 2, 3), keepdim=True)
        invstd = torch.rsqrt(inputs.var((0, 2, 3), unbiased=False, keepdim=True) + layer.eps)
        normalized = ((inputs - mean) * invstd).detach()
        output = layer(inputs)
        sources[name] = (normalized, output)
        exact[name] = {"input": inputs.detach(), "mean": mean.detach(), "invstd": invstd.detach(),
                       "normalized": normalized}
        if route not in {"tensor", "residual"}:
            exact[name]["reserve"] = torch.empty(0)
        return output

    monkeypatch.setattr(cifar10, "_batchnorm2d_forward_with_source", cpu_batchnorm)
    latch = torch.zeros((), dtype=torch.int32)
    estimator_latch = torch.zeros((), dtype=torch.int32)
    cat = SimpleNamespace(selector=SimpleNamespace(fatal_selector_status=latch),
                          estimator=SimpleNamespace(fatal_estimator_status=estimator_latch), optimiser=object(),
                          _selector=None,
                          _optimiser=object(),
                          _fatal_status_tensors=lambda: (latch, estimator_latch))
    if route == "sampling":
        sampling_selector.fatal_selector_status = latch
        cat.selector = sampling_selector
    cat._selector = cat.selector
    captured: dict[str, Any] = {}
    if route == "baseline":
        control = SimpleNamespace(fatal_selector_status=latch, fatal_estimator_status=estimator_latch, all_indices=torch.tensor([0, 1]),
                                  all_count_device=torch.tensor(2), optimizer_applier=object())
        captured["control"] = control
        monkeypatch.setattr(cifar10, "build_native_full_control_state", lambda *args, **kwargs: control)

    def build_cat(**kwargs: Any) -> Any:
        """Bind every actual model parameter in its contiguous coordinate order."""
        captured.update(kwargs)
        pairs = tuple(kwargs["model"].named_parameters())
        offsets = []
        position = 0
        for _, parameter in pairs:
            offsets.append((position, position + parameter.numel()))
            position += parameter.numel()
        captured["pairs"], captured["offsets"] = pairs, tuple(offsets)
        if route == "sampling":
            cat.selector.geometry.candidate_indices = range(position)
        if route == "residual":
            starts = dict(zip((name for name, _ in pairs), offsets, strict=True))
            runs = tuple(((starts[f"{prefix}.conv1.weight"][0], starts[f"{prefix}.conv1.weight"][1], 1),)
                         for prefix in ("stage1.0", "stage1.1", "stage2.1", "stage3.1", "stage4.1"))
            ids = tuple(f"residual_block:{prefix.replace('.', ':')}" for prefix in
                        ("stage1.0", "stage1.1", "stage2.1", "stage3.1", "stage4.1"))
            kwargs["bind_coordinate_data"](pairs, tuple(offsets), ids, ("unit",) * 5, runs, ((0, 1, 1),))
        else:
            kwargs["bind_coordinate_data"](pairs, tuple(offsets), ("unit",), ("unit",), (((0, 1, 1),),), ((0, 1, 1),))
        kwargs["setup_bindings"].update({
            "cat_optimiser": cat.optimiser,
            "cat_selector": cat.selector,
            "cat_fatal_selector_status": cat.selector.fatal_selector_status,
            "cat_fatal_estimator_status": cat.estimator.fatal_estimator_status,
            "cat_selector_status": cat.selector.fatal_selector_status,
            "cat_estimator_status": cat.estimator.fatal_estimator_status,
            "cat_first_failed_step_device": torch.full((), -1, dtype=torch.int64),
        })
        return cat

    monkeypatch.setattr(cifar10, "build_public_cat_step", build_cat)
    if route in {"kd", "sampling"}:
        workload = cifar10._build_cifar_extension_workload(
            config, extension="knowledge_distillation" if route == "kd" else "loss_sampling")
    else:
        workload = cifar10.build_cifar10_workload(config)
    if route == "sampling":
        assert workload.metadata["sampling_component"] is controller
        assert workload.metadata["data_provenance"]["cifar_sampling_setup"] is controller.setup_record
        assert workload.metadata["rng"]["child_stream_draw_plans"]["loss_sampler"]["draws_per_epoch"] == controller.draws_per_epoch
    return workload, captured, latch, config


@pytest.mark.parametrize("route", ["native", "kd", "sampling"])
@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("all_active", [False, True])
@pytest.mark.parametrize("split", [False, True])
def test_real_cifar_native_acquisition_dispatches_selector_latch(
        monkeypatch: pytest.MonkeyPatch, route: str, direct: bool, all_active: bool, split: bool) -> None:
    """Real acquisition reaches each selected or all-active operator with the selector latch."""
    workload, captured, latch, config = _real_acquisition_workload(monkeypatch, route)
    state = getclosurevars(captured["exact_fn"]).nonlocals["state"]
    if split:
        state["cat_selector_status"] = torch.zeros((), dtype=torch.int32)
    monkeypatch.setattr(cifar10, "_cifar10_native_backend_is_all_active", lambda *args: all_active)
    names = ("conv2d_all_active_selected_backward_values", "conv2d_all_active_cudnn_filter_gradient_values",
             "conv2d_selected_output_channel_backward_values", "batchnorm2d_all_active_backward_values",
             "batchnorm2d_selected_affine_backward_values", "linear_all_active_backward_values",
             "linear_selected_backward_values")
    calls: list[tuple[str, tuple]] = []
    for name in names:
        def boundary(*args: Any, _name: str = name) -> None:
            """Record a native operator call without launching a CUDA kernel."""
            calls.append((_name, args))
            status_index = -3
            args[status_index].fill_(17)
        monkeypatch.setattr(torch.ops.CAT, name, boundary, raising=False)
    inputs = torch.randn(2, 3, 8, 8)
    labels = torch.tensor([0, 1])
    batch = ((inputs, labels) if route == "native" else
             {"inputs": inputs, "labels": labels, "sample_weight": torch.ones(2),
              "example_ids": torch.tensor([0, 1]), "sampling_positions": torch.tensor([0, 1])})
    indices = torch.tensor([0, 1], dtype=torch.int64)
    count = torch.tensor(2, dtype=torch.int64)
    output = torch.empty(2)
    logits = captured["forward_fn"](batch, active_indices=indices, active_count=count, step=0)
    loss = captured["loss_fn"](logits, batch, step=0)
    if route == "sampling":
        controller = workload.metadata["sampling_component"]
        assert len(controller.observations) == 1
        positions, losses = controller.observations[0]
        assert positions is batch["sampling_positions"]
        torch.testing.assert_close(losses, torch.nn.functional.cross_entropy(
            logits.detach().float(), labels, reduction="none", label_smoothing=0.1))
    selection = SimpleNamespace(active_indices=indices, diagnostics=SimpleNamespace(active_count_device=count))
    if direct:
        workload.acquire_exact(selection, loss, step=0, exact_out=output)
    else:
        captured["exact_fn"](loss, active_indices=indices, active_count=count, exact_out=output, step=0)
    observed = {name for name, _ in calls}
    expected = ({"conv2d_all_active_cudnn_filter_gradient_values", "batchnorm2d_all_active_backward_values",
                 "linear_all_active_backward_values"} if all_active else
                {"conv2d_selected_output_channel_backward_values",
                 "batchnorm2d_selected_affine_backward_values", "linear_selected_backward_values"})
    assert observed == expected
    for name, args in calls:
        status_index = -3
        if split:
            with pytest.raises(AssertionError):
                assert torch.equal(args[status_index], latch)
        else:
            assert torch.equal(args[status_index], latch)
        if name == "conv2d_all_active_cudnn_filter_gradient_values":
            assert args[-2] is output
        else:
            assert args[-1] is output
            assert args[-2] is state["cat_estimator_status"]
        if name in {"conv2d_selected_output_channel_backward_values", "linear_selected_backward_values"}:
            assert args[2] is indices and args[3] is count
        if name == "batchnorm2d_selected_affine_backward_values":
            assert args[4] is indices and args[5] is count
    assert latch.item() == (0 if split else 17)


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("preset", [False, True])
def test_real_cifar_tensor_acquisition_uses_selector_latch(
        monkeypatch: pytest.MonkeyPatch, direct: bool, preset: bool) -> None:
    """The real tensor helper passes the selector latch to its real adjoint calculation."""
    workload, captured, latch, _ = _real_acquisition_workload(monkeypatch, "tensor")
    real_adjoint = cifar10._cifar10_resnet18_activation_adjoint
    seen: list[tuple[Any, Any]] = []

    def observe_adjoint(*args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Observe the status while executing the actual tensor adjoint."""
        seen.append((kwargs["fatal_status"], kwargs["use_native_input_adjoint"]))
        return real_adjoint(*args, **kwargs)

    monkeypatch.setattr(cifar10, "_cifar10_resnet18_activation_adjoint", observe_adjoint)
    if preset:
        latch.fill_(17)
    offsets = dict(zip((name for name, _ in captured["pairs"]), captured["offsets"], strict=True))
    indices = torch.tensor([offsets["stem_bn.weight"][0]], dtype=torch.int64)
    count = torch.tensor(1, dtype=torch.int64)
    output = torch.full((1,), float("nan"))
    batch = (torch.randn(2, 3, 8, 8), torch.tensor([0, 1]))
    logits = captured["forward_fn"](batch, active_indices=indices, active_count=count, step=0)
    loss = captured["loss_fn"](logits, batch, step=0)
    if direct:
        selection = SimpleNamespace(active_indices=indices, diagnostics=SimpleNamespace(active_count_device=count))
        workload.acquire_exact(selection, loss, step=0, exact_out=output)
    else:
        captured["exact_fn"](loss, active_indices=indices, active_count=count, exact_out=output, step=0)
    assert seen == [(latch, False)]
    assert torch.isfinite(output).all()
    assert latch.item() == (17 if preset else 0)


def test_real_residual_backward_dispatch_uses_selector_latch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Real residual acquisition reaches the registered backward boundary with CAT-owned operands."""
    workload, captured, latch, _ = _real_acquisition_workload(monkeypatch, "residual")
    calls: list[tuple[str, tuple]] = []

    def forward_boundary(*args: Any) -> None:
        """Replace only the CUDA residual forward operator with shape-correct CPU buffers."""
        assert len(args) == 26
        assert args[25].shape == () and args[25].dtype == torch.int32
        assert all(args[index].shape == args[0].shape for index in range(16, 23))
        assert args[23].shape == (2 * args[5].numel(),)
        assert args[24].shape == (2 * args[10].numel(),)
        args[16].copy_(args[0])
        for index in range(17, 23):
            args[index].zero_()
        args[23].zero_()
        args[24].zero_()
        args[23][args[5].numel():].fill_(1)
        args[24][args[10].numel():].fill_(1)

    monkeypatch.setattr(torch.ops.CAT, "residual_block_forward_active_out", forward_boundary, raising=False)
    names = ("residual_block_backward_values_out", "conv2d_input_adjoint_out", "batchnorm2d_input_adjoint_out",
             "conv2d_all_active_cudnn_filter_gradient_values", "conv2d_selected_output_channel_backward_values",
             "batchnorm2d_selected_affine_backward_values", "linear_selected_backward_values")
    for name in names:
        def boundary(*args: Any, _name: str = name) -> None:
            """Record the real dispatch and supply a zero CPU activation adjoint."""
            calls.append((_name, args))
            if _name == "residual_block_backward_values_out":
                args[-4].zero_()
                args[-2].fill_(17)
            elif _name in ("conv2d_input_adjoint_out", "batchnorm2d_input_adjoint_out"):
                args[-1].zero_()
        monkeypatch.setattr(torch.ops.CAT, name, boundary, raising=False)
    monkeypatch.setattr(cifar10, "_cifar10_native_backend_is_all_active", lambda *args: False)
    offsets = dict(zip((name for name, _ in captured["pairs"]), captured["offsets"], strict=True))
    capacity = captured["offsets"][-1][1]
    indices = torch.zeros(capacity, dtype=torch.int64)
    indices[0] = offsets["stage1.0.conv1.weight"][0]
    count = torch.tensor(1, dtype=torch.int64)
    output = torch.empty(capacity)
    batch = (torch.randn(2, 3, 8, 8), torch.tensor([0, 1]))
    logits = captured["forward_fn"](batch, active_indices=indices, active_count=count, step=0)
    loss = captured["loss_fn"](logits, batch, step=0)
    captured["exact_fn"](loss, active_indices=indices, active_count=count, exact_out=output, step=0)
    residual_calls = [args for name, args in calls if name == "residual_block_backward_values_out"]
    assert len(residual_calls) == 1
    args = residual_calls[0]
    state = getclosurevars(captured["exact_fn"]).nonlocals["state"]
    assert args[2] is state["native_residual"]["mask"]
    assert args[17] is indices and args[18] is count
    assert args[-3] is output and torch.equal(args[-2], latch)
    assert args[-1] is state["cat_estimator_status"]
    assert latch.item() == 17
    assert any(name == "conv2d_selected_output_channel_backward_values" and torch.equal(args[-3], latch)
               for name, args in calls)


def test_real_native_baseline_acquisition_dispatches_control_latch(monkeypatch: pytest.MonkeyPatch) -> None:
    """The real dense native helper dispatches the baseline control latch to its operators."""
    workload, captured, latch, _ = _real_acquisition_workload(monkeypatch, "baseline")
    calls: list[tuple[str, tuple]] = []
    names = ("conv2d_all_active_cudnn_filter_gradient_values",
             "batchnorm2d_all_active_backward_values", "linear_all_active_backward_values")
    for name in names:
        def boundary(*args: Any, _name: str = name) -> None:
            """Record the operator boundary without executing native CUDA."""
            calls.append((_name, args))
        monkeypatch.setattr(torch.ops.CAT, name, boundary, raising=False)
    batch = (torch.randn(2, 3, 8, 8), torch.tensor([0, 1]))
    logits = workload.forward(None, batch, step=0)
    loss = workload.loss(logits, batch, step=0)
    output = torch.empty(2)
    workload.acquire_exact(None, loss, step=0, exact_out=output)
    assert {name for name, _ in calls} == set(names)
    assert captured["control"].fatal_selector_status is latch
    for name, args in calls:
        assert torch.equal(args[-3], latch)
        if name == "conv2d_all_active_cudnn_filter_gradient_values":
            assert args[-2] is output
        else:
            assert args[-2] is captured["control"].fatal_estimator_status
            assert args[-1] is output
