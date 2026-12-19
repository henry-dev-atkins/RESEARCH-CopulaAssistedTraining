"""Host controls for setup-owned parameter and storage identity."""

from types import SimpleNamespace
from time import perf_counter_ns
import inspect

import pytest
import torch
from torch import nn

from cat import coordinates
from cat import CATOptions, DistributionOptions, EstimatorOptions, SelectorOptions
from cat.options import ConstantSchedule, OptimizerOptions
from cat.common import CATConfigurationError
from cat.step import CATStep
from cat import step as step_module


def _optimizer() -> OptimizerOptions:
    return OptimizerOptions(
        rule="sgd", learning_rate=0.01, weight_decay=0.0,
        weight_decay_mode="none", weight_decay_scope="none",
        grad_clip_norm=0.0, grad_clip_scope="none", momentum=None,
        beta1=None, beta2=None, eps=None, lr_schedule=ConstantSchedule(),
    )


def _model() -> nn.Module:
    model = nn.Module()
    model.nested = nn.Module()
    model.nested.first = nn.Linear(2, 1, bias=False)
    model.nested.same = nn.Linear(2, 1, bias=False)
    model.nested.same.weight = model.nested.first.weight
    model.nested.view = nn.Linear(2, 1, bias=False)
    model.nested.view.weight = nn.Parameter(model.nested.first.weight.detach())
    return model


def _binding(model: nn.Module):
    registrations = tuple(model.named_parameters(remove_duplicate=False))
    return coordinates.capture_parameter_bindings(model, registrations)


def test_setup_binding_rejects_parameter_and_storage_replacement() -> None:
    model = _model()
    binding = _binding(model)
    coordinates.validate_parameter_bindings(binding)
    with torch.no_grad():
        model.nested.first.weight.add_(1)
    coordinates.validate_parameter_bindings(binding)

    for case in ("parameter", "storage", "alias_storage", "module"):
        model = _model()
        binding = _binding(model)
        if case == "parameter":
            model.nested.first.weight = nn.Parameter(model.nested.first.weight.detach().clone())
        elif case == "storage":
            model.nested.first.weight.data = model.nested.first.weight.detach().clone()
        elif case == "alias_storage":
            model.nested.view.weight.data = model.nested.view.weight.detach().clone()
        else:
            model.nested = nn.Module()
        with pytest.raises(CATConfigurationError, match="(?i)(parameter|storage|binding|replac)"):
            coordinates.validate_parameter_bindings(binding)


def _runtime(model: nn.Module) -> CATStep:
    runtime = CATStep.__new__(CATStep)
    runtime._model = model
    runtime._geometry = SimpleNamespace(
        parameter_bindings=_binding(model),
        total_coordinates=2,
        exact_values=torch.empty(2),
    )
    runtime._host_failed_step = -1
    runtime._next_submitted_step = 0
    runtime._recorder = None
    runtime._prepare_batch_fn = lambda *args, **kwargs: pytest.fail("batch preparation reached")

    class Selector:
        def _set_selection_context(self, **kwargs):
            pytest.fail("selection reached")

        def _clear_selection_context(self):
            pass

    runtime._selector = Selector()
    return runtime


def test_transactions_use_setup_owned_parameter_bindings() -> None:
    assert "validate_parameter_bindings" not in inspect.getsource(CATStep.step)
    assert "validate_parameter_bindings" not in inspect.getsource(CATStep._replay_exact_updates)
    assert "validate_parameter_bindings" in inspect.getsource(step_module.build_cat_step)


def test_parameter_binding_repeated_check_host_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    """Measure bounded host validation with trainable and frozen registrations."""

    model = nn.Module()
    model.layers = nn.ModuleList(nn.Linear(4, 4) for _ in range(128))
    for layer in model.layers[::2]:
        layer.requires_grad_(False)
    registrations = tuple(model.named_parameters(remove_duplicate=False))
    assert len(registrations) == 256
    assert sum(not parameter.requires_grad for _, parameter in registrations) == 128
    binding = coordinates.capture_parameter_bindings(model, registrations)

    def reject_enumeration(*args: object, **kwargs: object) -> None:
        pytest.fail("validation enumerated parameters")

    monkeypatch.setattr(model, "named_parameters", reject_enumeration)
    for layer in model.layers[::2]:
        for name in ("weight", "bias"):
            original = getattr(layer, name)
            setattr(layer, name, nn.Parameter(original.detach().clone(), requires_grad=False))
            try:
                with pytest.raises(CATConfigurationError, match="(?i)(parameter|storage|binding|replac)"):
                    coordinates.validate_parameter_bindings(binding)
            finally:
                setattr(layer, name, original)
    coordinates.validate_parameter_bindings(binding)
    durations = []
    for _ in range(5):
        started = perf_counter_ns()
        for _ in range(100):
            coordinates.validate_parameter_bindings(binding)
        durations.append(perf_counter_ns() - started)
    print(f"registrations={len(registrations)} batch_ns={durations} median_ns_per_check={sorted(durations)[2] / 100:.0f}")


def _constructed_cat(monkeypatch: pytest.MonkeyPatch):
    """Run the real builder and geometry with CPU-backed device boundaries."""

    class DeviceTag:
        type = "cuda"
        index = 0

    tag = DeviceTag()

    class HostParameter(nn.Parameter):
        @property
        def device(self):
            return tag

    class CoordinateTorch:
        def __getattr__(self, name: str):
            if name in {"arange", "zeros", "empty"}:
                operation = getattr(torch, name)

                def allocate(*args, **kwargs):
                    if kwargs.get("device") is tag:
                        kwargs["device"] = "cpu"
                    elif "device" in kwargs:
                        raise AssertionError("unexpected coordinate allocation device")
                    return operation(*args, **kwargs)

                return allocate
            return getattr(torch, name)

    model = nn.Module()
    model.nested = nn.Module()
    model.nested.first = nn.Linear(2, 1, bias=False)
    model.nested.first.weight = HostParameter(model.nested.first.weight.detach())
    model.nested.same = nn.Linear(2, 1, bias=False)
    model.nested.same.weight = model.nested.first.weight
    model.nested.view = nn.Linear(2, 1, bias=False)
    model.nested.view.weight = HostParameter(model.nested.first.weight.detach())
    model.nested.frozen = nn.Linear(2, 1, bias=False)
    model.nested.frozen.weight = HostParameter(model.nested.frozen.weight.detach(), requires_grad=False)
    model.nested.frozen_alias = nn.Linear(2, 1, bias=False)
    model.nested.frozen_alias.weight = model.nested.frozen.weight
    original_named = model.named_parameters
    setup_registrations = []

    def named_parameters(*args, **kwargs):
        registrations = tuple(original_named(*args, **kwargs))
        if kwargs.get("remove_duplicate") is False:
            setup_registrations.append(registrations)
        return iter(registrations)

    monkeypatch.setattr(model, "named_parameters", named_parameters)
    monkeypatch.setattr(coordinates, "torch", CoordinateTorch())
    status = torch.zeros((), dtype=torch.int32)
    estimator = SimpleNamespace(
        runtime=SimpleNamespace(
            fatal_selector_status=status,
            _fatal_status_tensors=lambda: (status, status),
        ),
        fatal_estimator_status=status,
        options=SimpleNamespace(name="zero"),
    )

    class Selector:
        selector_name = "random"

        def _set_selection_context(self, **kwargs):
            pytest.fail("selection reached")

        def _clear_selection_context(self):
            pass

    class Recorder:
        exact_capture_available = False

        def __init__(self):
            self.outcomes = []

        def begin_step(self, step):
            return 0

        def begin_section(self, section, step):
            pass

        def end_section(self, section, step, *, outcome):
            pass

        def end_step(self, *args, **kwargs):
            self.outcomes.append(kwargs["outcome"])

    recorder = Recorder()
    monkeypatch.setattr(step_module, "_build_estimator_for_cat", lambda *args, **kwargs: estimator)
    monkeypatch.setattr(step_module, "SelectorEngine", lambda **kwargs: Selector())
    monkeypatch.setattr(step_module.native_build, "ensure_lowrank_extension_loaded", lambda: None)
    monkeypatch.setattr(step_module, "require_registered_ops", lambda *args: None)
    monkeypatch.setattr(step_module, "_build_configured_optimiser", lambda *args: object())
    runtime = step_module.build_cat_step(
        model,
        options=CATOptions(seed=0, closure="None", compute_level="dense", planned_steps=1, active_count=2, optimizer=_optimizer()),
        selector=SelectorOptions(name="random", unit="flat_parameter"),
        estimator=EstimatorOptions(name="zero"),
        distribution=DistributionOptions(),
        loss_fn=lambda *args, **kwargs: pytest.fail("loss reached"),
        exact_values_fn=lambda *args, **kwargs: pytest.fail("exact acquisition reached"),
        recorder=recorder,
    )
    return model, runtime, recorder, setup_registrations, HostParameter


def test_real_cat_builder_retains_complete_registration_binding(monkeypatch: pytest.MonkeyPatch) -> None:
    """The real builder retains frozen registrations outside its coordinate domain."""

    model, runtime, _, registrations, _ = _constructed_cat(monkeypatch)
    assert len(registrations) == 1
    assert tuple(name for name, _ in registrations[0]) == (
        "nested.first.weight", "nested.same.weight", "nested.view.weight",
        "nested.frozen.weight", "nested.frozen_alias.weight",
    )
    assert runtime._geometry.total_coordinates == 2
    assert len(runtime._geometry.parameters) == 1
    coordinates.validate_parameter_bindings(runtime._geometry.parameter_bindings)
    model.nested.frozen.weight.data = model.nested.frozen.weight.detach().clone()
    with pytest.raises(CATConfigurationError, match="(?i)(parameter|storage|binding|replac)"):
        coordinates.validate_parameter_bindings(runtime._geometry.parameter_bindings)
