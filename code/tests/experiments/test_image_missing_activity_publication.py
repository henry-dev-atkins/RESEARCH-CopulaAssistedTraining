"""Connected host checks for image missing-activity publication."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any
import json
import socket
import subprocess

import pytest
import torch

from cat.index_domain import compact_domain
from experiments.config import load_and_validate_config
from experiments.workloads import fashion_mnist, mnist
from tests.experiments.test_outputs import _finalized_recorder


@pytest.fixture
def host_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject device, network, subprocess and native loading in the connected check."""
    def denied(*args: Any, **kwargs: Any) -> None:
        """Reject an unsafe operation during this host fixture."""
        raise AssertionError("connected image host test forbids device and external operations")

    monkeypatch.setattr(torch.cuda, "_lazy_init", denied)
    monkeypatch.setattr(subprocess, "Popen", denied)
    monkeypatch.setattr(subprocess, "run", denied)
    monkeypatch.setattr(socket.socket, "connect", denied)
    monkeypatch.setattr(socket.socket, "connect_ex", denied)
    monkeypatch.setattr(socket, "create_connection", denied)
    monkeypatch.setattr(torch.ops, "load_library", denied)
    monkeypatch.setattr(mnist, "ensure_lowrank_extension_loaded", lambda *args, **kwargs: None)
    monkeypatch.setattr(mnist, "require_registered_ops", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *args, **kwargs: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda *args, **kwargs: 0)


@pytest.mark.parametrize(("name", "factory", "linear"), [
    ("linear_mnist", mnist.MNISTLinear, True),
    ("fashion_linear", fashion_mnist.FashionMNISTLinear, True),
    ("mnist_mlp", mnist.MNISTMLP, False),
    ("fashion_mlp", fashion_mnist.FashionMNISTMLP, False),
    ("mnist_convnet", mnist.MNISTConvNet, False),
    ("fashion_convnet", fashion_mnist.FashionMNISTConvNet, False),
])
@pytest.mark.parametrize("missing", ["selection", "diagnostics"])
@pytest.mark.parametrize("order", ["cat_first", "flops_first"])
def test_image_bound_provider_missing_activity_publication(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, host_boundaries: None,
        name: str, factory: Any, linear: bool, missing: str, order: str,
        ) -> None:
    """Capture missing activity through the builder-bound provider and real recorder."""
    config = load_and_validate_config(
        f"configs/paper-suite/{name}/cat_ar0p5_zero_random_gradient_cpp/seed0/experiment.toml")
    model = factory()
    geometry = (mnist._build_linear_geometry(model, config) if linear
                else mnist._build_vision_geometry(model, config))
    pairs = tuple(model.named_parameters())
    offsets = tuple((entry.offset_start, entry.offset_end) for entry in geometry.entries)
    ids = tuple(unit.unit_id for unit in geometry.units)
    families = tuple(unit.family for unit in geometry.units)
    runs = tuple(compact_domain(unit.flat_indices).descriptor() for unit in geometry.units)
    forced = compact_domain(geometry.forced_indices).descriptor()
    runtime = SimpleNamespace(
        geometry=geometry,
        selector=SimpleNamespace(selection_is_full_active=lambda _step: False, fatal_selector_status=None),
        estimator=SimpleNamespace(fatal_estimator_status=None, options=SimpleNamespace(name="zero")),
        optimiser=object(),
    )
    runtime._fatal_status_tensors = lambda: (None, None)
    runtime._optimiser = runtime.optimiser

    class Loader(list):
        """Provide loader identity without opening a dataset."""
        vision_raw_data_identity = {"fixture": "host"}

    loader = Loader([(torch.zeros(1, 1, 28, 28), torch.zeros(1, dtype=torch.long))])
    original_empty, original_zeros = torch.empty, torch.zeros

    def host_allocation(factory: Any, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Represent builder setup storage with host tensors."""
        if kwargs.get("device") == "cuda":
            kwargs = {**kwargs, "device": "cpu"}
        return factory(*args, **kwargs)

    def construct_cat(**kwargs: Any) -> Any:
        """Bind the actual model's geometry at the builder callback."""
        assert kwargs["model"] is model
        kwargs["bind_coordinate_data"](pairs, offsets, ids, families, runs, forced)
        return runtime

    monkeypatch.setattr(mnist, "_seed_process", lambda _config: None)
    monkeypatch.setattr(mnist, "_build_model_with_initialisation_stream", lambda *args, **kwargs: model)
    monkeypatch.setattr(torch, "empty", lambda *args, **kwargs: host_allocation(original_empty, *args, **kwargs))
    monkeypatch.setattr(torch, "zeros", lambda *args, **kwargs: host_allocation(original_zeros, *args, **kwargs))
    monkeypatch.setattr(mnist, "build_public_cat_step", construct_cat)
    monkeypatch.setattr(mnist, "_model_applier_provenance", lambda *args: {})
    builder = mnist.build_linear_image_workload if linear else mnist.build_vision_image_workload
    with monkeypatch.context() as builder_patch:
        builder_patch.setattr(torch.cuda, "is_available", lambda: True)
        workload = builder(config, dataset_name="host", model_factory=factory,
                           data_builder=lambda _config: (loader, loader), allowed_use_cases={name})
    bound = workload.step_flops
    expected_provider = mnist._linear_image_flop_provider if linear else mnist._vision_image_flop_provider
    assert bound.func is expected_provider
    assert bound.keywords["model"] is model and bound.keywords["config"] is config
    seen: list[Any] = []

    def provider(*, selection: Any, **kwargs: Any) -> Any:
        """Observe materialisation and forward to the real builder-bound provider."""
        seen.append(selection)
        return bound(selection=selection, **kwargs)

    if hasattr(bound, "independent_physical_norm_flops"):
        provider.independent_physical_norm_flops = bound.independent_physical_norm_flops
    workload.step_flops = provider
    selection = None if missing == "selection" else SimpleNamespace(diagnostics=None)

    def capture(recorder: Any, step: int) -> None:
        """Call the recorder's two real capture boundaries in the requested order."""
        def flops() -> None:
            recorder.record_calculated_step_flops(step=step, examples=1, runtime=runtime, selection=selection)

        def cat() -> None:
            recorder.capture_cat_step(step=step, runtime=runtime, selection=selection)

        for callback in ((cat, flops) if order == "cat_first" else (flops, cat)):
            callback()

    _finalized_recorder(tmp_path, {"validation_accuracy": 0.5}, workload=workload,
                        config=config, protocol_id=config.use_case.protocol_id, capture_step=capture)
    row = json.loads((tmp_path / "steps.jsonl").read_text(encoding="utf-8").splitlines()[0])
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert len(seen) == (2 if missing == "diagnostics" else 1)
    assert row["step_flops"] is None
    assert row["realised_active_coordinate_count"] is None
    assert row["realised_dormant_coordinate_count"] is None
    assert any(error["code"] == "missing_cat_selection_activity"
               for error in summary["checks"]["resources"]["errors"])
