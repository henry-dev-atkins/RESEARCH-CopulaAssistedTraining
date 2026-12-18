"""Host checks for image geometry ownership at native-control setup."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

from cat.common import CATConfigurationError
from cat.coordinates import validate_parameter_bindings
from cat.optimisers.base import SparseUpdateApplier
from experiments.config import load_and_validate_config
from experiments.workloads import _reference, cifar10, fashion_mnist, mnist


CASES = {
    "linear_mnist": (mnist.MNISTLinear, mnist._build_linear_geometry),
    "mnist_mlp": (mnist.MNISTMLP, mnist._build_vision_geometry),
    "mnist_convnet": (mnist.MNISTConvNet, mnist._build_vision_geometry),
    "fashion_linear": (fashion_mnist.FashionMNISTLinear, fashion_mnist._build_fashion_geometry),
    "fashion_mlp": (fashion_mnist.FashionMNISTMLP, fashion_mnist._build_fashion_geometry),
    "fashion_convnet": (fashion_mnist.FashionMNISTConvNet, fashion_mnist._build_fashion_geometry),
}


def _config(case: str) -> Any:
    """Load a checked-in native baseline configuration without accessing data."""
    return load_and_validate_config(f"configs/test-suite/{case}/baseline_cpp/experiment.toml")


class _HostApplier(SparseUpdateApplier):
    """Record the native boundary and expose its real provenance operands."""

    def __init__(self, config: Any, model: nn.Module, geometry: Any) -> None:
        parameters = dict(model.named_parameters(remove_duplicate=False))
        self.parameter_records = tuple(
            SimpleNamespace(name=entry.name, parameter=parameters[entry.name],
                            flat_start=entry.offset_start, flat_stop=entry.offset_end)
            for entry in geometry.entries
        )
        self.decay_parameter_membership, _ = _reference.decay_parameter_projection(
            geometry, str(config.optimizer.weight_decay_scope)
        )
        self.optimizer_cfg = {"weight_decay_scope": config.optimizer.weight_decay_scope,
                              "weight_decay_mode": config.optimizer.weight_decay_mode}
        self._typed_optimizer_options = _reference.optimizer_options(config)
        self.calls: list[str] = []

    def _decay_coefficient(self, parameter_id: int, source: str) -> float:
        return 0.0

    def _prepare_logical_step(self, *args: Any, **kwargs: Any) -> None:
        self.calls.append("prepare")

    def apply_global_native_indexed(self, *args: Any, **kwargs: Any) -> None:
        self.calls.append("apply")

    def _finish_logical_step(self) -> None:
        self.calls.append("finish")

    def _completed_operation_facts(self) -> dict[str, Any]:
        return {}


def _host_applier(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace only native optimiser construction with a call-recording owner."""
    monkeypatch.setattr(_reference, "build_native_optimizer_applier",
                        lambda config, model, geometry, **kwargs: _HostApplier(config, model, geometry))


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("replacement", ["parameter", "storage"])
def test_mnist_native_control_uses_real_geometry_owner(
    monkeypatch: pytest.MonkeyPatch, case: str, replacement: str,
) -> None:
    """Real image geometry must bind the same owner through native application."""
    _host_applier(monkeypatch)
    factory, builder = CASES[case]
    config = _config(case)
    model = factory()
    geometry = builder(model, config)
    with pytest.raises(CATConfigurationError, match="(?i)(binding|owner|model)"):
        _reference.build_native_full_control_state(config, factory(), geometry, device="cpu")
    state = _reference.build_native_full_control_state(config, model, geometry, device="cpu")
    exact = torch.ones(geometry.total_coordinates)
    _reference.apply_native_full_control(state, exact, completed_optimizer_steps=0, planned_optimizer_steps=1)
    assert state.optimizer_applier.calls.count("prepare") == 1
    assert state.optimizer_applier.calls.count("apply") == len(geometry.entries)
    assert state.optimizer_applier.calls.count("finish") == 1
    state.optimizer_applier.calls.clear()
    name, parameter = next(iter(model.named_parameters()))
    owner_name, leaf = name.rsplit(".", 1)
    owner = model.get_submodule(owner_name)
    if replacement == "parameter":
        setattr(owner, leaf, nn.Parameter(parameter.detach().clone(), requires_grad=parameter.requires_grad))
    else:
        parameter.data = parameter.detach().clone()
    before = tuple(p.detach().clone() for p in model.parameters())
    with pytest.raises(CATConfigurationError, match="(?i)(binding|storage|replac)"):
        _reference.apply_native_full_control(state, exact, completed_optimizer_steps=1, planned_optimizer_steps=2)
    assert state.optimizer_applier.calls == []
    for parameter, saved in zip(model.parameters(), before, strict=True):
        torch.testing.assert_close(parameter, saved)


@pytest.mark.parametrize("case", [*CASES, "student_mnist49"])
def test_mnist_geometry_builders_capture_their_real_owner(monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    """All image geometry builders retain the setup registrations and owner."""
    if case == "student_mnist49":
        model = mnist.StudentMNIST49Linear()
        config = load_and_validate_config(
            "configs/test-suite/non_gaussian/student_mnist49/reference_condition/experiment.toml"
        )
        geometry = mnist._build_student_mnist49_geometry(model, config)
    else:
        factory, builder = CASES[case]
        model = factory()
        geometry = builder(model, _config(case))
    expected = tuple(model.named_parameters(remove_duplicate=False))
    assert geometry.gradient_model is model
    assert geometry.parameter_bindings[0] is model
    assert tuple((item[0], item[3]) for item in geometry.parameter_bindings[1]) == expected
    assert geometry.total_coordinates == sum(parameter.numel() for _, parameter in expected if parameter.requires_grad)
    assert tuple(entry.name for entry in geometry.entries) == tuple(name for name, _ in expected)
    monkeypatch.setattr(model, "named_parameters", lambda *args, **kwargs: pytest.fail("enumerated after setup"))
    validate_parameter_bindings(geometry.parameter_bindings)
    validate_parameter_bindings(geometry.parameter_bindings)


@pytest.mark.parametrize("case", ["linear_mnist", "mnist_mlp"])
def test_mnist_public_native_workload_reaches_real_control_owner(
    monkeypatch: pytest.MonkeyPatch, case: str,
) -> None:
    """The public workload returns the real CPU-substituted native-control owner."""
    from tests.experiments.test_vision_loaded_data_identity import VerifiedTestLoader

    _host_applier(monkeypatch)
    config = _config(case)
    factory, _ = CASES[case]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(mnist, "_seed_process", lambda config: None)
    monkeypatch.setattr(mnist, "_build_model_with_initialisation_stream",
                        lambda model_factory, root_seed: model_factory())
    monkeypatch.setattr(mnist, "ensure_lowrank_extension_loaded", lambda *args: None)
    monkeypatch.setattr(mnist, "require_registered_ops", lambda *args: None)
    for name in ("empty", "zeros"):
        original = getattr(torch, name)

        def allocate(*args: Any, _original: Any = original, **kwargs: Any) -> torch.Tensor:
            if kwargs.get("device") == "cuda":
                kwargs["device"] = "cpu"
            return _original(*args, **kwargs)

        monkeypatch.setattr(torch, name, allocate)
    original_builder = _reference.build_native_full_control_state
    observed: list[tuple[Any, Any, Any]] = []

    def host_control(config: Any, model: nn.Module, geometry: Any, *, device: str) -> Any:
        assert device == "cuda"
        state = original_builder(config, model, geometry, device="cpu")
        observed.append((model, geometry, state))
        return state

    monkeypatch.setattr(mnist, "build_native_full_control_state", host_control)
    batch = (torch.zeros(2, 1, 28, 28), torch.tensor([0, 1]))
    train = VerifiedTestLoader([batch])
    kwargs = dict(dataset_name="MNIST", model_factory=factory,
                  data_builder=lambda config: (train, [batch]), allowed_use_cases={case})
    if case == "linear_mnist":
        workload = mnist.build_linear_image_workload(config, **kwargs)
    else:
        workload = mnist.build_vision_image_workload(config, **kwargs)
    assert len(observed) == 1
    model, geometry, state = observed[0]
    assert workload.model is model
    assert workload._geometry is geometry
    assert workload.native_control is state
    assert geometry.gradient_model is model
    assert state.parameter_bindings[0] is model
    with pytest.raises(CATConfigurationError, match="(?i)(binding|owner|model)"):
        original_builder(config, factory(), geometry, device="cpu")


def test_cifar_native_baseline_keeps_bound_reference_geometry(monkeypatch: pytest.MonkeyPatch) -> None:
    """CIFAR's baseline retains owner metadata through dataclass replacement."""
    _host_applier(monkeypatch)
    config = load_and_validate_config("configs/test-suite/cifar10_resnet18/reference_condition/experiment.toml")
    model = cifar10.CIFAR10ResNet18()
    geometry = cifar10._baseline_geometry(model, config)
    assert geometry.gradient_model is model
    with pytest.raises(CATConfigurationError, match="(?i)(binding|owner|model)"):
        _reference.build_native_full_control_state(config, cifar10.CIFAR10ResNet18(), geometry, device="cpu")
    state = _reference.build_native_full_control_state(config, model, geometry, device="cpu")
    _reference.apply_native_full_control(state, torch.ones(geometry.total_coordinates),
                                         completed_optimizer_steps=0, planned_optimizer_steps=1)
    assert state.optimizer_applier.calls[0] == "prepare"
    assert state.optimizer_applier.calls[-1] == "finish"
