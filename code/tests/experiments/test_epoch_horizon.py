"""CPU checks for the common epoch and step horizon."""

from types import SimpleNamespace
from contextlib import nullcontext
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path

import pytest
import torch

from cat.common import CATConfigurationError
from experiments import outputs, runner, training
from experiments.config import load_and_validate_config, serialize_resolved_toml_utf8
from experiments.workloads import _reference, cifar10, federated, mnist, movielens, synthetic, wikitext2


class EpochLoader:
    """Yield two identifiable batches per epoch, including a short batch."""

    def __init__(self):
        self.iterations = 0

    def __len__(self):
        return 2

    def __iter__(self):
        epoch = self.iterations
        self.iterations += 1
        yield (epoch, (0, 1, 2))
        yield (epoch, (3,))


@pytest.mark.parametrize("limit,expected", [(0, 4), (3, 3), (4, 4), (5, 4)])
def test_epoch_and_step_limits_share_one_horizon(limit, expected):
    loader = EpochLoader()
    config = SimpleNamespace(training=SimpleNamespace(epochs=2, max_steps=limit))
    batches = runner._training_batches(loader, config)
    assert loader.iterations == 0
    assert training._planned_optimizer_steps(config, SimpleNamespace(train_loader=loader)) == expected
    assert _reference.planned_steps(config, loader) == expected
    assert list(batches) == [(0, (0, 1, 2)), (0, (3,)), (1, (0, 1, 2)), (1, (3,))][:expected]
    assert loader.iterations == 2


@pytest.mark.parametrize("epochs,limit,loader", [(0, 0, [1]), (1, -1, [1]), (1, 0, []), (1, 1, iter([1]))])
def test_invalid_or_unsized_horizon_fails(epochs, limit, loader):
    config = SimpleNamespace(training=SimpleNamespace(epochs=epochs, max_steps=limit))
    with pytest.raises(ValueError):
        training._planned_optimizer_steps(config, SimpleNamespace(train_loader=loader))


@pytest.mark.parametrize("limit,expected", [(0, 2304), (256, 256), (2304, 2304), (2305, 2304)])
def test_generated_stream_horizon_is_bounded_by_the_fixed_stream(limit, expected):
    config = SimpleNamespace(training={"epochs": 1, "max_steps": limit})
    assert synthetic._configured_steps(config, default=2304) == expected


@pytest.mark.parametrize("epochs,limit", [(0, 256), (2, 256), (1, -1)])
def test_generated_stream_rejects_invalid_horizon_before_generation(epochs, limit):
    """Reject unsupported generated epochs and negative limits."""
    config = SimpleNamespace(training={"epochs": epochs, "max_steps": limit})
    with pytest.raises((ValueError, CATConfigurationError)):
        synthetic._configured_steps(config, default=2304)


def test_cat_disabled_generated_flops_do_not_resolve_estimator_options(monkeypatch):
    """Dense synthetic FLOP accounting must work without a CAT estimator."""
    config = load_and_validate_config(
        "configs/paper-suite/synthetic_gradient_quadratic/full_exact_sgd/seed0/experiment.toml"
    )
    monkeypatch.setattr(synthetic, "_require_cuda_config", lambda config: None)
    monkeypatch.setattr(synthetic, "_torch_device", lambda config: torch.device("cpu"))

    workload = synthetic.build_generated_gradient_workload(config)
    ledger = workload.step_flops(
        step=0,
        examples=1,
        runtime=None,
        selection=None,
        estimate=None,
    )

    assert ledger.step_flops is not None


@pytest.mark.parametrize("limit", [260, 264, 265])
def test_federated_limit_uses_effective_barrier(limit):
    loader = SimpleNamespace(steps_per_epoch=132, barrier_steps=(32, 33))
    class SizedLoader:
        steps_per_epoch = loader.steps_per_epoch
        barrier_steps = loader.barrier_steps
        physical_barriers = (128, 132)
        def __len__(self):
            return 132
    config = SimpleNamespace(training=SimpleNamespace(epochs=2, max_steps=limit))
    federated._validate_shortened_federated_horizon(config, SizedLoader())


def test_federated_partial_barrier_is_rejected():
    class Loader:
        steps_per_epoch = 132
        barrier_steps = (32, 33)
        physical_barriers = (128, 132)
        def __len__(self):
            return 132
    config = SimpleNamespace(training=SimpleNamespace(epochs=2, max_steps=259))
    with pytest.raises(CATConfigurationError, match="barrier"):
        federated._validate_shortened_federated_horizon(config, Loader())


@pytest.mark.parametrize("protocol", ["linear_mnist", "mnist_mlp", "cifar10_resnet18"])
@pytest.mark.parametrize("limit,expected", [(0, 4), (3, 3), (4, 4), (5, 4)])
def test_native_apply_closure_receives_executed_horizon(monkeypatch, protocol, limit, expected):
    """Exercise real workload closures with CPU-only native boundary substitutes."""
    config = load_and_validate_config(f"configs/test-suite/{protocol}/baseline_cpp/experiment.toml")
    config = replace(config, training=replace(config.training, epochs=2, max_steps=limit))
    module = cifar10 if protocol == "cifar10_resnet18" else mnist
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda seed: None)
    monkeypatch.setattr(torch.random, "fork_rng", lambda **kwargs: nullcontext())
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self: self)
    monkeypatch.setattr(module, "_seed_process", lambda config: None)
    monkeypatch.setattr(module, "ensure_lowrank_extension_loaded", lambda *args: None)
    monkeypatch.setattr(module, "require_registered_ops", lambda *args: None)
    monkeypatch.setattr(module, "build_native_full_control_state",
                        lambda *args, **kwargs: SimpleNamespace(
                            optimizer_applier=object(),
                            fatal_selector_status=torch.zeros((), dtype=torch.int32, device="cpu"),
                            fatal_estimator_status=torch.zeros((), dtype=torch.int32, device="cpu")))
    monkeypatch.setattr(module, "_model_applier_provenance", lambda *args: {})
    if module is mnist:
        monkeypatch.setattr(mnist, "_build_model_with_initialisation_stream", lambda factory, root_seed: factory())
        loader = EpochLoader()
        loader.vision_raw_data_identity = object()
        monkeypatch.setattr(mnist, "build_mnist_data", lambda config: (loader, ()))
    else:
        loader = EpochLoader()
        loader.vision_raw_data_identity = object()
        monkeypatch.setattr(cifar10, "build_cifar10_data", lambda config: (loader, ()))
        monkeypatch.setattr(cifar10, "_cifar_training_batch_sizes", lambda *args: (3, 1))
        monkeypatch.setattr(cifar10, "_allocate_cifar10_cudnn_workspace", lambda *args: (None, {}))
    for name in ("empty", "zeros", "full", "arange"):
        factory = getattr(torch, name)
        def host_factory(*args, _factory=factory, **kwargs):
            if kwargs.get("device") == "cuda":
                kwargs["device"] = "cpu"
            return _factory(*args, **kwargs)
        monkeypatch.setattr(torch, name, host_factory)
    received = []
    def apply(*args, **kwargs):
        received.append(kwargs["planned_optimizer_steps"])
        return {}
    monkeypatch.setattr(module, "apply_native_full_control", apply)
    workload = (cifar10.build_cifar10_workload(config) if module is cifar10 else mnist.build_mnist_workload(config))
    if module is mnist:
        assert workload.metadata["vision_raw_data_identity"] is loader.vision_raw_data_identity
    batches = list(runner._training_batches(workload.train_loader, config))
    for step, batch in enumerate(batches):
        workload.apply_update(None, torch.empty(0), None, step=step)
    assert len(batches) == expected
    assert received == [expected] * expected


@pytest.mark.parametrize("limit,expected", [(0, 4), (3, 3), (4, 4), (5, 4)])
@pytest.mark.parametrize("consumer", ["language", "movielens"])
def test_language_and_movielens_consumers_use_the_epoch_horizon(limit, expected, consumer):
    config = SimpleNamespace(training=SimpleNamespace(epochs=2, max_steps=limit, steps_per_epoch=2))
    actual = (wikitext2._wikitext_planned_optimizer_steps(config) if consumer == "language"
              else movielens._planned_movielens_steps(config, range(2)))
    assert actual == expected


@pytest.mark.parametrize("limit,expected", [(0, 4), (3, 3), (4, 4), (5, 4)])
def test_teacher_evidence_uses_the_epoch_horizon(limit, expected):
    resolved = {
        "CAT": {"enabled": False}, "control": {"kind": "teacher_prerequisite"},
        "data": {"dataset": "CIFAR10", "batch_size": 512, "subset": {"train_examples": 513}},
        "model": {"name": "cifar_resnet34"},
        "protocol": {"card_id": "cifar10_kd", "objective": "supervised",
                     "teacher_model": "cifar_resnet34", "teacher_batch_size": 512},
        "training": {"loss": "cross_entropy", "epochs": 2, "max_steps": limit},
    }
    assert cifar10._teacher_horizon_from_resolved_config(resolved, bounded=True) == (expected, 2)


@dataclass
class GeneratedTraining:
    """Configuration for one generated stream."""
    max_steps: int
    epochs: int = 1
    learning_rate: float = 0.01


@pytest.mark.parametrize("protocol", ["synthetic_gradient_variance", "synthetic_gradient_quadratic",
                                      "synthetic_gradient_toeplitz", "synthetic_heavy_tail_copula",
                                      "vine_d8_synthetic"])
@pytest.mark.parametrize("limit,expected", [(0, 2304), (256, 256), (2304, 2304), (2305, 2304)])
def test_generated_builders_publish_only_the_effective_prefix(monkeypatch, protocol, limit, expected):
    """Build the actual generated host streams with CPU model allocation."""
    config = SimpleNamespace(experiment=SimpleNamespace(seed=7, device="cuda"),
                             use_case=SimpleNamespace(protocol_id=protocol),
                             training=GeneratedTraining(max_steps=limit), cat=None, raw={},
                             synthetic_horizon=2304)
    if protocol == "synthetic_heavy_tail_copula":
        config = load_and_validate_config(
            "configs/test-suite/non_gaussian/synthetic_heavy_tail_copula/snapshot_baseline/experiment.toml"
        )
        config = replace(config, training=replace(config.training, epochs=1, max_steps=limit))
    monkeypatch.setattr(synthetic, "_require_cuda_config", lambda config: None)
    monkeypatch.setattr(synthetic, "_torch_device", lambda config: torch.device("cpu"))
    builder = synthetic.build_vine_d8_workload if protocol == "vine_d8_synthetic" else synthetic.build_generated_gradient_workload
    workload = builder(config)
    batches = list(runner._training_batches(workload.train_loader, config))
    assert len(batches) == len(workload.train_loader) == expected
    assert [batch.step for batch in batches] == list(range(expected))
    if protocol.startswith("synthetic_gradient_"):
        assert workload.metadata["generator_stream_steps"] == expected
        assert workload.metadata["generator_stream_digest"] == synthetic._generated_stream_digest(tuple(batches))
    if protocol == "synthetic_heavy_tail_copula":
        assert workload.snapshot_after_steps == synthetic._heavy_tail_snapshot_schedule(expected)
        assert workload.metadata["generator_stream_digest"] == synthetic._stable_digest({
            "root_seed": config.experiment.seed,
            "law": "student_t_copula",
            "steps": expected,
            "stream_domain": "student_truth",
        })
    if protocol == "vine_d8_synthetic":
        assert workload.metadata["generator_stream_digest"] == synthetic._stable_digest({
            "root_seed": config.experiment.seed,
            "law": "fixed_depth_two_vine_d8_v1",
            "steps": expected,
            "stream_domain": "vine_truth",
        })


@pytest.mark.parametrize("limit,expected", [(0, 2304), (256, 256), (2304, 2304), (2305, 2304)])
def test_generated_reference_cat_host_routing(monkeypatch, limit, expected):
    """Check builder routing with substituted CUDA-only CAT and applier boundaries."""
    config = load_and_validate_config(
        "configs/test-suite/non_gaussian/synthetic_heavy_tail_copula/reference_condition/experiment.toml"
    )
    config = replace(config, training=replace(config.training, epochs=1, max_steps=limit))
    monkeypatch.setattr(synthetic, "_require_cuda_config", lambda config: None)
    monkeypatch.setattr(synthetic, "_torch_device", lambda config: torch.device("cpu"))
    calls = []
    runtime = SimpleNamespace(optimiser=object())

    def cat_boundary(**kwargs):
        calls.append(kwargs)
        kwargs["setup_bindings"].update({"cat_optimiser": runtime.optimiser, "cat_recorder": None})
        return runtime

    provenance = {"host_boundary": True}
    monkeypatch.setattr(synthetic, "build_public_cat_step", cat_boundary)
    monkeypatch.setattr(synthetic, "_model_applier_provenance", lambda model, owner: provenance)
    workload = synthetic.build_generated_gradient_workload(config)
    assert len(workload.train_loader) == expected
    assert len(calls) == 1 and calls[0]["planned_steps"] == expected
    assert workload.cat_step is runtime
    assert workload._model_provenance == provenance
    assert workload.snapshot_after_steps == synthetic._heavy_tail_snapshot_schedule(expected)
    assert workload.snapshot_writer is not None


@pytest.mark.parametrize("protocol", ["synthetic_gradient_variance", "synthetic_gradient_quadratic",
                                      "synthetic_gradient_toeplitz", "synthetic_heavy_tail_copula",
                                      "vine_d8_synthetic"])
def test_generated_prefix_matches_full_stream_and_has_no_unused_draws(monkeypatch, protocol):
    """Compare real host-generated vectors and record each requested step."""
    if protocol == "synthetic_heavy_tail_copula":
        config = load_and_validate_config(
            "configs/test-suite/non_gaussian/synthetic_heavy_tail_copula/snapshot_baseline/experiment.toml"
        )
    else:
        config = SimpleNamespace(experiment=SimpleNamespace(seed=7, device="cuda"),
                                 use_case=SimpleNamespace(protocol_id=protocol),
                                 training=GeneratedTraining(max_steps=2304), cat=None, raw={})
    monkeypatch.setattr(synthetic, "_require_cuda_config", lambda config: None)
    monkeypatch.setattr(synthetic, "_torch_device", lambda config: torch.device("cpu"))
    name = "generate_vine_d8_truth" if protocol == "vine_d8_synthetic" else "generate_gradient"
    generator = getattr(synthetic, name)
    calls = []

    def record_draw(**kwargs):
        calls.append(kwargs["step"])
        return generator(**kwargs)

    monkeypatch.setattr(synthetic, name, record_draw)
    builder = synthetic.build_vine_d8_workload if protocol == "vine_d8_synthetic" else synthetic.build_generated_gradient_workload
    full_config = replace(config, training=replace(config.training, max_steps=2304)) if protocol == "synthetic_heavy_tail_copula" else config
    full = builder(full_config)
    assert calls == list(range(2304))
    calls.clear()
    short_config = replace(full_config, training=replace(full_config.training, max_steps=256)) if protocol == "synthetic_heavy_tail_copula" else SimpleNamespace(**{**vars(config), "training": GeneratedTraining(max_steps=256)})
    short = builder(short_config)
    assert calls == list(range(256))
    for first, second in zip(short.train_loader, full.train_loader[:256], strict=True):
        assert first.gradient.numpy().tobytes() == second.gradient.numpy().tobytes()


@pytest.mark.parametrize("existing", [False, True])
def test_generated_heavy_tail_oversized_fresh_and_reuse(monkeypatch, tmp_path, existing):
    """Exercise real baseline generation, writing and both runner completion paths on CPU."""
    from tests.experiments.test_training_sections import _recorder, _terminal_metadata

    source = Path("configs/test-suite/non_gaussian/synthetic_heavy_tail_copula/snapshot_baseline/experiment.toml")
    parsed = load_and_validate_config(source)
    config = replace(parsed, training=replace(parsed.training, epochs=1, max_steps=2305))
    resolved = serialize_resolved_toml_utf8(config.raw)
    digest = hashlib.sha256(resolved).hexdigest()
    monkeypatch.setattr(runner, "validate_resolved_config", lambda *args, **kwargs: config)
    monkeypatch.setattr(synthetic, "_require_cuda_config", lambda config: None)
    monkeypatch.setattr(synthetic, "_torch_device", lambda config: torch.device("cpu"))
    identity = {"identity": "host-test"}
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", lambda **kwargs: identity)
    built = []

    def launch(*, resolved_toml_path, result_dir, **kwargs):
        assert resolved_toml_path.read_bytes() == resolved
        workload = synthetic.build_generated_gradient_workload(config)
        built.append(workload)
        metadata = _terminal_metadata()
        metadata = replace(metadata, provenance={**metadata.provenance, "resolved_toml_sha256": digest,
                                                 "source_config": source.as_posix()})
        training.run_training(workload=workload, batches=runner._training_batches(workload.train_loader, config),
                              recorder=_recorder(result_dir, event_capacity=2304), terminal_metadata=metadata,
                              planned_steps=2304, snapshot_after_steps=workload.snapshot_after_steps,
                              snapshot_writer=workload.snapshot_writer)
        outputs.write_provenance(result_dir, {"format_version": "cat_provenance_v1p8",
                                 "execution_identity": identity, "resolved_toml_sha256": digest,
                                 "source_config": source.as_posix(),
                                 "result_path": result_dir.relative_to(runner.REPO_ROOT).as_posix()})

    monkeypatch.setattr(runner, "launch_fresh_worker", launch)
    if existing:
        destination = runner.REPO_ROOT / runner._run_result_path(
            tmp_path / "results", source_config=source, resolved_toml_sha256=digest
        )
        destination.mkdir(parents=True)
        resolved_path = destination / "resolved.toml"
        resolved_path.write_bytes(resolved)
        launch(resolved_toml_path=resolved_path, result_dir=destination)
    result = runner.run_experiment(source, tmp_path / "results")
    assert len(built) == 1
    rows = json.loads((result / "snapshots/index.json").read_text(encoding="utf-8"))["snapshots"]
    assert [row["step"] for row in rows] == list(range(256, 2305, 256))
    assert outputs.load_ordinary_status(result).completed_global_step == 2303
    assert runner.run_experiment(source, tmp_path / "results") == result
    assert len(built) == 1
