"""CPU checks for the CIFAR ResNet-18 model-forward graph identity."""

from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from experiments.workloads import cifar10
from experiments import measurements, runner, training
from experiments.config import load_and_validate_config
from experiments.outputs import OrdinaryTerminalMetadata, finalize_ordinary_completed_result, initial_ordinary_status


def _model():
    """Construct the actual model without allocating parameter storage."""
    with torch.device("meta"):
        return cifar10.CIFAR10ResNet18()


class ChangedForward(cifar10.CIFAR10ResNet18):
    """Change the real model output operation for the identity check."""

    def forward(self, inputs):
        """Negate the original model output."""
        return -super().forward(inputs)


class ChangedInitialiser(cifar10.CIFAR10ResNet18):
    """Identify a different initialisation implementation."""

    def _initialise_resnet(self):
        """Use the parent initialisation implementation."""
        super()._initialise_resnet()


def test_graph_record_contains_real_operations_and_edges():
    """Record additions, repeated activations, projection order and pooling."""
    record = cifar10._cifar_resnet18_graph_record(_model())
    nodes = record["nodes"]
    assert sum(node["target"] == "_operator.add" for node in nodes) == 8
    assert sum(node["target"] == "stage2.0.relu" for node in nodes) == 2
    assert next(i for i, n in enumerate(nodes) if n["target"] == "stage2.0.projection.0") < next(
        i for i, n in enumerate(nodes) if n["target"] == "stage2.0.conv1")
    assert any(node["op"] == "call_method" and node["target"] == "mean" for node in nodes)
    assert next(node for node in nodes if node["target"] == "relu")["module"]["inplace"] is True
    additions = [node for node in nodes if node["target"] == "_operator.add"]
    assert all(len(node["args"]) == 2 and node["args"][0] != node["args"][1] for node in additions)


def test_digest_tracks_model_structure_and_initialiser():
    """Graph attributes, forward operations and initialiser code affect identity."""
    model = _model()
    original = cifar10._cifar_resnet18_graph_digest(model)
    assert original == cifar10._cifar_resnet18_graph_digest(_model())
    model.stem_conv.stride = (2, 2)
    assert original != cifar10._cifar_resnet18_graph_digest(model)
    model = _model()
    model.stem_bn.track_running_stats = False
    assert original != cifar10._cifar_resnet18_graph_digest(model)
    with torch.device("meta"):
        changed_forward = ChangedForward()
        changed_initialiser = ChangedInitialiser()
    assert original != cifar10._cifar_resnet18_graph_digest(changed_forward)
    assert original != cifar10._cifar_resnet18_graph_digest(changed_initialiser)


def test_digest_does_not_consume_rng_or_change_model():
    """Tracing does not execute the forward or alter model state."""
    model = _model()
    before_rng = torch.random.get_rng_state().clone()
    before_state = tuple((name, value.shape, value.device) for name, value in model.state_dict().items())
    before_mode = model.training
    cifar10._cifar_resnet18_graph_digest(model)
    assert torch.equal(before_rng, torch.random.get_rng_state())
    assert before_state == tuple((name, value.shape, value.device) for name, value in model.state_dict().items())
    assert model.training == before_mode


def _assert_model_identity(workload):
    """Check that the returned workload carries its actual model identity."""
    provenance = workload._model_provenance
    assert provenance["class"] == type(workload.model).__qualname__
    assert provenance["parameters"] and provenance["groups"]
    assert provenance["model_forward_graph"] == cifar10._cifar_resnet18_graph_digest(workload.model)


@pytest.fixture
def cpu_builder(monkeypatch):
    """Run the real builders with substituted CUDA and external setup."""
    no_op = lambda *args, **kwargs: None
    for name in ("_require_cifar10_config", "_seed_process", "seed_process", "require_cuda_config",
                 "ensure_lowrank_extension_loaded", "require_registered_ops", "_require_cifar_extension_native_ops"):
        monkeypatch.setattr(cifar10, name, no_op)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", no_op)
    monkeypatch.setattr(torch, "manual_seed", no_op)
    monkeypatch.setattr(torch.random, "fork_rng", lambda **kwargs: nullcontext())
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self: self)
    for name in ("empty", "zeros"):
        factory = getattr(torch, name)
        def meta_factory(*args, _factory=factory, **kwargs):
            if kwargs.get("device") == "cuda":
                kwargs["device"] = "meta"
            return _factory(*args, **kwargs)
        monkeypatch.setattr(torch, name, meta_factory)
    class HostLoader(list):
        vision_raw_data_identity = {"fixture": True}

    loader = HostLoader([(torch.empty(1, 3, 32, 32), torch.empty(1, dtype=torch.int64))])
    monkeypatch.setattr(cifar10, "build_cifar10_data", lambda config: (loader, loader))
    monkeypatch.setattr(cifar10, "_build_cuda_sampling_data", lambda config: (
        loader, loader, SimpleNamespace(policy=config.protocol.values["sampler"],
                                        setup_record={"policy": config.protocol.values["sampler"]},
                                        root_seed=config.experiment.seed, example_count=1,
                                        epoch_count=1, draws_per_epoch=1)))
    geometry = SimpleNamespace(entries=[], parameters=(), offsets=(), total_coordinates=1,
                               metadata={"surface": "resnet_natural_component"}, units=[])
    monkeypatch.setattr(cifar10, "_baseline_geometry", lambda *args, **kwargs: geometry)
    monkeypatch.setattr(cifar10, "planned_steps", lambda *args: 1)
    monkeypatch.setattr(cifar10, "scientific_snapshot_writer", lambda **kwargs: None)
    monkeypatch.setattr(cifar10, "resolve_ordinary_event_capacity", lambda *args: 1)
    monkeypatch.setattr(cifar10, "_allocate_cifar10_cudnn_workspace", lambda *args: (None, None))
    monkeypatch.setattr(cifar10, "build_native_full_control_state", lambda *args, **kwargs: SimpleNamespace(optimizer_applier="native"))
    latch = torch.zeros((), dtype=torch.int32, device="cpu")
    estimator_latch = torch.zeros((), dtype=torch.int32, device="cpu")
    selector = SimpleNamespace(fatal_selector_status=latch, root_seed=0,
                               geometry=SimpleNamespace(candidate_indices=range(10)),
                               active_ratio=0.1, active_count=None, warmup_steps=0,
                               selector_name="random_sparse_architectural", selector_unit="resnet_natural_component")
    monkeypatch.setattr(cifar10, "build_public_cat_step", lambda *args, **kwargs: SimpleNamespace(
        optimiser="cat", selector=selector, estimator=SimpleNamespace(fatal_estimator_status=estimator_latch)))
    monkeypatch.setattr(cifar10, "ReferenceOptimiser", lambda *args, **kwargs: "reference")
    def provenance(model, *args):
        return {"class": type(model).__qualname__, "parameters": ["p"], "groups": ["g"]}
    for name in ("_model_applier_provenance", "_model_reference_provenance", "_sgd_geometry_provenance"):
        monkeypatch.setattr(cifar10, name, provenance)
    def build(extension, route):
        cat = SimpleNamespace(compute_level="cpp_kernel", closure="gradient",
                              selector={"unit": "resnet_natural_component"}) if route == "cat" else None
        config = SimpleNamespace(
            experiment=SimpleNamespace(seed=0, device="cuda"),
            training=SimpleNamespace(epochs=1, max_steps=1, learning_rate=0.1, loss="cross_entropy", update_rule="sgd", deterministic_algorithms=False),
            data=SimpleNamespace(batch_size=1, root="test", prepared_manifest="test", subset=SimpleNamespace(train_examples=1)),
            use_case=SimpleNamespace(protocol_id="cifar10_resnet18" if extension is None else "cifar10_kd"),
            control=SimpleNamespace(kind="baseline_cpp" if route == "native" else "baseline_torch"),
            cat=cat, source_config=Path("configs/test-suite/cifar10_resnet18/reference_condition/experiment.toml"),
            protocol=SimpleNamespace(values={"objective": "no_kd", "temperature": 1.0, "kd_weight": 0.0, "label_smoothing": 0.0}),
        )
        if extension is not None:
            family = "cifar10_kd" if extension == "knowledge_distillation" else "cifar10_loss_sampling"
            prefix = "no_kd" if extension == "knowledge_distillation" else "uniform_sampler"
            suffix = {"dense": "baseline_torch", "native": "baseline_cpp", "cat": "cat_ar0p1_lre_random_gradient_cpp"}[route]
            config = load_and_validate_config(Path("configs/paper-suite") / family / f"{prefix}_{suffix}" / "seed0/experiment.toml")
        with torch.device("meta"):
            workload = (cifar10.build_cifar10_workload(config) if extension is None
                        else cifar10.build_knowledge_distillation_workload(config) if extension == "knowledge_distillation"
                        else cifar10.build_loss_prioritised_sampling_workload(config))
        return config, workload
    return build


@pytest.mark.parametrize("extension", [None, "knowledge_distillation", "loss_sampling"])
@pytest.mark.parametrize("route", ["dense", "native", "cat"])
def test_builders_attach_model_graph_provenance(cpu_builder, extension, route):
    """Inspect the actual returned workload from each builder branch."""
    _, workload = cpu_builder(extension, route)
    _assert_model_identity(workload)
    assert (workload.cat_step is not None) == (route == "cat")
    if extension is not None:
        assert workload.metadata["reference_compute"] == {
            "dense": "torch_dense_autograd", "native": "native_all_active_exact",
            "cat": "native_selected_activation_adjoint"}[route]


def test_workload_identity_detects_missing_and_stale_values(cpu_builder):
    """Reject a missing digest and a digest for a different graph."""
    _, workload = cpu_builder(None, "dense")
    digest = workload._model_provenance.pop("model_forward_graph")
    with pytest.raises(KeyError):
        _assert_model_identity(workload)
    workload._model_provenance["model_forward_graph"] = digest
    workload.model.stem_conv.stride = (2, 2)
    with pytest.raises(AssertionError):
        _assert_model_identity(workload)


def test_runner_publishes_returned_workload_graph(cpu_builder, monkeypatch, tmp_path):
    """Persist the real builder's model identity through the ordinary runner."""
    from experiments.workloads import _reference

    config, workload = cpu_builder(None, "dense")
    config.raw = {}
    config.use_case.name = "cifar10_resnet18"
    result = tmp_path / "result"
    result.mkdir()
    resolved = result / "resolved.toml"
    resolved.write_text('schema_version = "1.1"\n', encoding="utf-8")
    status = initial_ordinary_status()
    metadata = OrdinaryTerminalMetadata(status=status, seed=0, device="cuda",
                                         provenance={"resolved_toml_sha256": "0" * 64})
    monkeypatch.setattr(runner, "_verify_worker_resolved_input", lambda *args: status)
    monkeypatch.setattr(runner, "load_toml", lambda *args: {})
    monkeypatch.setattr(runner, "validate_resolved_config", lambda *args, **kwargs: config)
    monkeypatch.setattr(runner, "_load_bindings", lambda *args: {})
    monkeypatch.setattr(runner, "_ordinary_terminal_metadata", lambda *args: metadata)
    monkeypatch.setattr(runner, "_preflight_lowrank_memory_fit", lambda *args: None)
    monkeypatch.setattr(runner, "_preflight_native_cuda_runtime", lambda *args: None)
    monkeypatch.setattr(runner, "_ordinary_recorder_factory", lambda *args: None)
    monkeypatch.setattr(runner, "_build_workload", lambda *args, **kwargs: workload)
    monkeypatch.setattr(runner, "_ordinary_event_capacity", lambda *args: 1)
    monkeypatch.setattr(runner, "_training_batches", lambda *args: ())
    monkeypatch.setattr(runner, "_close_workload_data_loaders", lambda *args: None)
    monkeypatch.setattr(_reference, "seed_process", lambda *args: None)
    monkeypatch.setattr(training, "_planned_optimizer_steps", lambda *args: 1)
    monkeypatch.setattr(measurements, "UnifiedMeasurements", lambda *args, **kwargs: SimpleNamespace())

    def finish_training(**kwargs):
        """Write the runner's real terminal metadata without executing training."""
        for name, content in (("summary.json", "{}\n"), ("steps.jsonl", '{"global_step":0}\n'),
                              ("metrics.jsonl", '{"global_step":0}\n')):
            (result / name).write_text(content, encoding="utf-8")
        finalize_ordinary_completed_result(result, metadata=kwargs["terminal_metadata"],
                                           required_artifacts=("resolved.toml",), completed_global_step=0)

    monkeypatch.setattr(training, "run_training", finish_training)
    runner.run_worker(
        resolved_toml=resolved,
        result_dir=result,
        evidence_mode="canonical",
        source_config=config.source_config,
    )
    model_record = json.loads((result / "provenance.json").read_text(encoding="utf-8"))["model"]
    assert model_record == workload._model_provenance
    assert model_record["model_forward_graph"] == cifar10._cifar_resnet18_graph_digest(workload.model)
