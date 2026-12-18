"""Trace ordinary vision builder capacity through the real recorder binding."""

from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from experiments import measurements, runner
from experiments.config import load_and_validate_config
from experiments.workloads import _reference, cifar10, fashion_mnist, mnist
from tests.experiments.test_training_sections import _Event
from tests.experiments.test_vision_loaded_data_identity import VerifiedTestLoader


@pytest.mark.parametrize("protocol", [
    "mnist_mlp", "mnist_convnet", "fashion_linear", "fashion_mlp",
    "fashion_convnet", "cifar10_resnet18",
])
@pytest.mark.parametrize("maximum,expected_steps,expected_schedule,capacity", [
    (1, 1, {}, 1),
    (2, 2, {2: "epoch_1"}, 2),
    (5, 5, {2: "epoch_1", 4: "epoch_2"}, 2),
    (0, 6, {2: "epoch_1", 4: "epoch_2", 6: "epoch_3"}, 2),
])
def test_builder_passes_capacity_to_real_recorder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str,
    maximum: int, expected_steps: int, expected_schedule: dict[int, str], capacity: int,
) -> None:
    config_path = Path(f"configs/test-suite/{protocol}/reference_condition/experiment.toml")
    original = load_and_validate_config(config_path)
    config = replace(original, training=replace(original.training, epochs=3, max_steps=maximum))
    def forbid_cuda_initialisation() -> None:
        raise AssertionError("host fixture attempted CUDA initialisation")
    def unavailable_memory(*args, **kwargs):
        raise RuntimeError("CUDA memory counters unavailable in host fixture")
    monkeypatch.setattr(torch.cuda, "_lazy_init", forbid_cuda_initialisation)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", unavailable_memory)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", unavailable_memory)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(mnist, "_seed_process", lambda config: None)
    monkeypatch.setattr(mnist, "_build_model_with_initialisation_stream", lambda factory, root_seed: factory())
    loader = VerifiedTestLoader(range(2))
    monkeypatch.setattr(mnist, "build_mnist_data", lambda config: (loader, ()))
    monkeypatch.setattr(mnist, "ensure_lowrank_extension_loaded", lambda *args: None)
    monkeypatch.setattr(mnist, "require_registered_ops", lambda *args: None)
    monkeypatch.setattr(fashion_mnist, "build_fashion_mnist_data", lambda config: (loader, ()))
    monkeypatch.setattr(mnist, "_model_applier_provenance", lambda model, optimiser: {})
    monkeypatch.setattr(cifar10, "_seed_process", lambda config: None)
    cifar_loader = VerifiedTestLoader(range(2))
    monkeypatch.setattr(cifar10, "build_cifar10_data", lambda config: (cifar_loader, ()))
    monkeypatch.setattr(cifar10, "_cifar_training_batch_sizes", lambda *args: (1,))
    monkeypatch.setattr(cifar10, "_allocate_cifar10_cudnn_workspace", lambda *args: (None, {}))
    monkeypatch.setattr(cifar10, "ensure_lowrank_extension_loaded", lambda *args: None)
    monkeypatch.setattr(cifar10, "require_registered_ops", lambda *args: None)
    monkeypatch.setattr(cifar10, "_model_applier_provenance", lambda model, optimiser: {})
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda seed: None)
    monkeypatch.setattr(torch.random, "fork_rng", lambda **kwargs: nullcontext())
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self: self)
    for name in ("empty", "zeros", "full"):
        original_factory = getattr(torch, name)

        def host_factory(*args, _original=original_factory, **kwargs):
            if kwargs.get("device") == "cuda":
                kwargs["device"] = "cpu"
            return _original(*args, **kwargs)

        monkeypatch.setattr(torch, name, host_factory)
    original_recorder = measurements.UnifiedMeasurements

    def host_recorder(*args, **kwargs):
        return original_recorder(*args, **kwargs, event_factory=_Event, synchronizer=lambda: None,
                                 elapsed_ms=lambda *_: 1.0)

    monkeypatch.setattr(measurements, "UnifiedMeasurements", host_recorder)
    received = {}
    selector_status = torch.zeros((), dtype=torch.int32)
    estimator_status = torch.zeros((), dtype=torch.int32)
    assert selector_status is not estimator_status

    def native_boundary(model, **kwargs):
        received["recorder"] = kwargs["recorder"]
        received["planned"] = kwargs["options"].planned_steps
        return SimpleNamespace(
            estimator=SimpleNamespace(report=lambda: {}, fatal_estimator_status=estimator_status),
            optimiser=object(),
            _optimiser=object(),
            selector=SimpleNamespace(fatal_selector_status=selector_status),
            _fatal_status_tensors=lambda: (selector_status, estimator_status),
        )

    monkeypatch.setattr(_reference, "build_cat_step", native_boundary)
    builder = (cifar10.build_cifar10_workload if protocol.startswith("cifar10") else
               fashion_mnist.build_fashion_mnist_workload if protocol.startswith("fashion") else
               mnist.build_mnist_workload)
    workload = builder(config, recorder_factory=runner._ordinary_recorder_factory(config, tmp_path))
    if not protocol.startswith("cifar10"):
        assert workload.metadata["vision_raw_data_identity"] is loader.vision_raw_data_identity
    else:
        assert workload.metadata["vision_raw_data_identity"] is cifar_loader.vision_raw_data_identity
    assert workload.snapshot_after_steps == expected_schedule
    assert received["planned"] == expected_steps
    assert received["recorder"].event_capacity == capacity
    assert workload.cat_step is not None
    assert workload.cat_step._selector.fatal_selector_status is selector_status
    assert workload.cat_step._estimator.fatal_estimator_status is estimator_status
