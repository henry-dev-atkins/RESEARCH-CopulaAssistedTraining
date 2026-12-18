"""Host checks for CIFAR sampling setup evidence at the worker boundary."""

import copy
import hashlib
import json
import os
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import numpy as np
import torch

from experiments import measurements, outputs, runner, training
from experiments.config import load_and_validate_config, validate_resolved_config
from experiments.workloads import _reference, cifar10
from tests.experiments import test_outputs as output_tests
from tests.workloads.test_cifar_extensions import _loss_sampling_config
from tests.workloads.test_cifar_sampling_identity import _philox4x32_10


def _cifar_identity() -> dict[str, Any]:
    """Return the complete loaded-data identity required by the CIFAR worker boundary."""

    return {
        "dataset": "CIFAR10",
        "manifest_sha256": "a" * 64,
        "raw_sha256": {
            **{f"cifar-10-batches-py/data_batch_{index}": "b" * 64 for index in range(1, 6)},
            "cifar-10-batches-py/test_batch": "b" * 64,
            "cifar-10-batches-py/batches.meta": "b" * 64,
        },
    }


@pytest.fixture
def host_controller_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Substitute device allocation and the augmentation operator for a host fixture."""

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args, **kwargs: None)
    for name in ("tensor", "empty", "zeros", "ones", "full", "arange"):
        original = getattr(torch, name)

        def host_factory(*args: Any, _original: Any = original, **kwargs: Any) -> torch.Tensor:
            """Allocate actual CPU storage at a substituted CUDA boundary."""

            device = kwargs.get("device")
            if device is not None and torch.device(device).type == "cuda":
                kwargs["device"] = "cpu"
            return _original(*args, **kwargs)

        monkeypatch.setattr(torch, name, host_factory)
    original_to = torch.Tensor.to

    def host_to(tensor: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Substitute CPU for keyword CUDA transfers during controller setup."""

        device = kwargs.get("device")
        if device is not None and torch.device(device).type == "cuda":
            kwargs["device"] = "cpu"
        return original_to(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", host_to)

    def augmentation(ids: torch.Tensor, root_low: int, root_high: int, epoch_low: int,
                     epoch_high: int, top: torch.Tensor, left: torch.Tensor, flip: torch.Tensor) -> None:
        """Replace the deferred CUDA operator with the independent host oracle."""

        from cat.common import derive_seed

        root = root_low | (root_high << 32)
        epoch = epoch_low | (epoch_high << 32)
        for position, source_id in enumerate(ids.tolist()):
            crop_seed = derive_seed(root, "cifar_augmentation", epoch, source_id, 0)
            words = _philox4x32_10((0, 0, 0, 0), (crop_seed & 0xFFFFFFFF, crop_seed >> 32))
            accepted = [word % 9 for word in words if word < 4294967292]
            assert len(accepted) >= 2
            top[position], left[position] = accepted[:2]
            flip_seed = derive_seed(root, "cifar_augmentation", epoch, source_id, 1)
            flip[position] = _philox4x32_10((0, 0, 0, 0), (flip_seed & 0xFFFFFFFF, flip_seed >> 32))[0] < 2147483648

    monkeypatch.setattr(torch.ops.CAT, "cifar_augmentation_plan_out", augmentation, raising=False)


@pytest.fixture
def connected_host_builder(monkeypatch: pytest.MonkeyPatch, host_controller_boundaries: None,
                           tmp_path: Path) -> Any:
    """Keep the real CIFAR builder and controller with host-only external boundaries."""

    del host_controller_boundaries
    monkeypatch.setattr(cifar10, "require_cuda_config", lambda *args: None)
    monkeypatch.setattr(cifar10, "seed_process", lambda *args: None)
    monkeypatch.setattr(cifar10, "_require_cifar_extension_native_ops", lambda **kwargs: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda *args: None)
    monkeypatch.setattr(torch, "manual_seed", lambda seed: torch.default_generator.manual_seed(seed))
    original_fork_rng = torch.random.fork_rng
    monkeypatch.setattr(torch.random, "fork_rng", lambda **kwargs: original_fork_rng(devices=[]))
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda model: model)
    original_generator = torch.Generator
    monkeypatch.setattr(torch, "Generator", lambda *args, **kwargs: original_generator(device="cpu"))
    original_randperm = torch.randperm

    def host_randperm(*args: Any, **kwargs: Any) -> torch.Tensor:
        """Use the real seeded permutation on host storage."""

        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return original_randperm(*args, **kwargs)

    monkeypatch.setattr(torch, "randperm", host_randperm)
    def config_for(policy: str) -> Any:
        """Validate bounded data against the unmodified paper protocol."""

        path = (Path("configs/paper-suite/cifar10_loss_sampling") /
                f"{policy}_sampler_baseline_torch/seed0/experiment.toml")
        raw = copy.deepcopy(load_and_validate_config(path).raw)
        raw["data"].update(root=data_root.relative_to(runner.REPO_ROOT).as_posix(),
                           prepared_manifest=(data_root / "manifest.json").relative_to(runner.REPO_ROOT).as_posix(),
                           num_workers=0, pin_memory=False)
        raw["data"]["subset"] = {"train_examples": 8, "val_examples": 8,
                                  "selection": "first_after_seeded_shuffle"}
        raw["training"]["max_steps"] = 1
        config = validate_resolved_config(raw, source_config=path)
        assert config.training.epochs == 100 and config.training.max_steps == 1
        assert config.data.batch_size == 128 and config.data.subset.train_examples == 8
        assert config.protocol.values["sampler"] == policy
        assert config.protocol.values["draws_per_epoch"] == 50_000
        return config

    from tests.experiments.test_cifar_loaded_data_identity import _host_torchvision_import, _prepared_cifar

    with _host_torchvision_import() as (package, _, _):
        data_root = tmp_path / "data"
        data_root.mkdir()
        expected = _prepared_cifar(data_root, package.datasets.CIFAR10)
        assert expected["manifest_sha256"] == hashlib.sha256((data_root / "manifest.json").read_bytes()).hexdigest()
        yield config_for


@pytest.mark.parametrize("policy", ["uniform", "loss_prioritised"], ids=["uniform", "loss_prioritised"])
def test_connected_builder_model_loss_updates_real_sampler(
        connected_host_builder: Any, monkeypatch: pytest.MonkeyPatch, policy: str,
        ) -> None:
    """Trace actual model loss to the real controller and host sampler update."""

    config = connected_host_builder(policy)
    calls: list[str] = []
    observed: list[tuple[torch.Tensor, torch.Tensor]] = []
    for cls, name in ((cifar10._CUDACIFARSamplingController, "materialise"),
                      (cifar10._CUDACIFARSamplingController, "observe"),
                      (cifar10.LossPrioritisedSampler, "update")):
        original = getattr(cls, name)

        def spy(self: Any, *args: Any, _original: Any = original, _name: str = name, **kwargs: Any) -> Any:
            calls.append(_name)
            if _name == "observe":
                observed.append((args[0].clone(), args[1].detach().clone()))
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(cls, name, spy)
    workload = cifar10.build_loss_prioritised_sampling_workload(config)
    controller = workload.metadata["sampling_component"]
    identity = cifar10._verify_cifar_raw_data(config)
    assert workload.train_loader.vision_raw_data_identity == identity == workload.metadata["vision_raw_data_identity"]
    manifest = runner.REPO_ROOT / config.data.prepared_manifest
    assert identity["manifest_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert len(workload.train_loader) == (1 if policy == "uniform" else 391)
    source_ids = controller.source_ids.tolist()
    assert len(source_ids) == len(set(source_ids)) == 8
    assert source_ids == sorted(source_ids) and source_ids[-1] - source_ids[0] > 7
    if controller.sampler is not None:
        controller.sampler.device = torch.device("cpu")
    controller._prepare_epoch(0)
    assert controller._prepared_epoch == 0
    if policy == "uniform":
        assert sorted(controller._draw_ids.tolist()) == list(range(8))
        assert controller._draw_weights.tolist() == [1.0] * 8
        descriptor = (0, 0, 8)
    else:
        controller._draw_ids[:4] = torch.tensor([4, 1, 4, 7])
        controller._draw_weights[:4] = torch.tensor([0.5, 1.0, 1.5, 2.0])
        descriptor = (0, 0, 128)
    batch = workload.data_to_device(descriptor, step=0)
    positions = batch["sampling_positions"].tolist()
    assert batch["example_ids"].tolist() == [source_ids[position] for position in positions]
    assert batch["labels"].tolist() == [source_ids[position] % 10 for position in positions]
    for row, (source_id, position) in enumerate(zip(batch["example_ids"].tolist(), positions, strict=True)):
        expected_image = np.zeros((3, 32, 32), dtype=np.uint8)
        expected_image[0, 0, 0] = (source_id % 10_000) % 256
        np.testing.assert_array_equal(controller.images[position].numpy(), expected_image)
        padded = np.pad(expected_image, ((0, 0), (4, 4), (4, 4)), mode="reflect")
        top = int(controller.augmentation_top[0, position])
        left = int(controller.augmentation_left[0, position])
        crop = padded[:, top:top + 32, left:left + 32]
        if bool(controller.augmentation_flip[0, position]):
            crop = crop[:, :, ::-1]
        expected = torch.from_numpy(crop.copy()).float().div(255)
        expected = (expected - torch.tensor(cifar10.CIFAR10_MEAN)[:, None, None]) / torch.tensor(cifar10.CIFAR10_STD)[:, None, None]
        torch.testing.assert_close(batch["inputs"][row], expected)
    forward_calls: list[tuple[Any, tuple[Any, ...], Any]] = []

    def observe_forward(model: Any, inputs: tuple[Any, ...], output: Any) -> None:
        """Observe the real model without changing its graph or output."""

        forward_calls.append((model, inputs, output))

    handle = workload.model.register_forward_hook(observe_forward)
    try:
        with torch.no_grad():
            logits = workload.forward(None, batch, step=0)
            value = workload.loss(logits, batch, step=0)
    finally:
        handle.remove()
    assert len(forward_calls) == 1 and forward_calls[0][0] is workload.model
    assert forward_calls[0][1][0] is batch["inputs"]
    torch.testing.assert_close(forward_calls[0][2], logits)
    digest = workload._model_provenance["model_forward_graph"]
    assert digest and digest == cifar10._cifar_resnet18_graph_digest(workload.model)
    logp = torch.log_softmax(logits.float(), dim=1)
    losses = -0.9 * logp.gather(1, batch["labels"][:, None]).squeeze(1) - 0.1 * logp.mean(dim=1)
    torch.testing.assert_close(value, (batch["sample_weight"] * losses).mean())
    assert len(observed) == 1
    torch.testing.assert_close(observed[0][0], batch["sampling_positions"])
    torch.testing.assert_close(observed[0][1], losses)
    assert calls.count("materialise") == calls.count("observe") == 1
    if policy == "uniform":
        assert controller.sampler is None and calls.count("update") == 0
        assert controller.component_counters["ema_observations"] == 0
    else:
        assert batch["sample_weight"][:4].tolist() == [0.5, 1.0, 1.5, 2.0]
        assert torch.all(batch["sample_weight"][4:] > 0.0)
        expected_ema = torch.ones(8)
        for position, loss in zip(positions, losses, strict=True):
            expected_ema[position] = 0.9 * expected_ema[position] + 0.1 * loss
        torch.testing.assert_close(controller.sampler.loss_ema, expected_ema)
        assert calls.count("update") == 1 and controller.component_counters["ema_observations"] == 128


@pytest.mark.parametrize("policy,clock_fails", [
    ("uniform", False), ("uniform", True), ("loss_prioritised", False), ("loss_prioritised", True),
], ids=["uniform-clock_ok", "uniform-clock_error", "loss_prioritised-clock_ok", "loss_prioritised-clock_error"])
def test_connected_builder_controller_worker_publication_and_reuse(
        connected_host_builder: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        policy: str, clock_fails: bool,
        ) -> None:
    """Publish and reuse the real bounded worker with its epoch checkpoint contract."""

    from tests.experiments.test_training_sections import _Workload

    config = connected_host_builder(policy)
    source = config.source_config
    root = tmp_path
    output_root = root / "o"
    assert not output_root.exists()
    assert not (root / "native").exists()
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(root / "native"))
    output_root.mkdir(parents=True)
    if clock_fails:
        def failed_clock() -> float:
            """Record a setup timing failure without invoking a device."""

            raise OSError("setup clock unavailable")

        monkeypatch.setattr(cifar10, "perf_counter", failed_clock)

    real_resolve = runner.resolve_extends

    def resolve(*args: Any, **kwargs: Any) -> dict[str, Any]:
        """Apply the bounded fixture to the real source document."""

        document = real_resolve(*args, **kwargs)
        document["data"].update(copy.deepcopy(config.raw["data"]))
        document["training"]["max_steps"] = 1
        assert document == config.raw
        return document

    monkeypatch.setattr(runner, "resolve_extends", resolve)
    commands: list[list[str]] = []
    allowed = [["git", "rev-parse", "HEAD"], ["git", "status", "--porcelain=v2", "--untracked-files=no"]]

    def git_run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        """Return fixed test identity for the two allowed Git queries."""

        commands.append(command)
        assert command in allowed
        assert kwargs == {"cwd": runner.REPO_ROOT.resolve(), "check": True, "capture_output": True, "text": True,
                          "timeout": 5}
        return subprocess.CompletedProcess(command, 0, stdout=("a" * 40 if command == allowed[0] else ""), stderr="")

    monkeypatch.setattr(outputs.subprocess, "run", git_run)
    gpu_context = {name: None for name in ("hardware_name", "gpu_uuid", "driver_version",
                                            "driver_max_cuda_version", "local_toolkit_cuda_version")}
    gpu_context["availability"] = "unavailable"
    gpu_calls: list[int] = []

    def host_gpu_context() -> dict[str, Any]:
        """Publish unavailable host telemetry without a device query."""

        gpu_calls.append(1)
        return gpu_context.copy()

    monkeypatch.setattr(outputs, "_collect_gpu_runtime_context", host_gpu_context)
    monkeypatch.setattr(outputs, "_prepared_native_identity", lambda *_: {
        "native_binary_sha256": None,
        "native_manifest_sha256": None,
        "native_build_identity_digest": None,
    })
    monkeypatch.setattr(_reference, "seed_process", lambda *_: None)
    monkeypatch.setattr(cifar10, "_evaluate", lambda *_: {"validation_accuracy": 0.75,
                                                           "validation_cross_entropy": 0.5})
    real_builder = runner._build_workload
    workloads: list[Any] = []
    snapshots: list[Any] = []
    evaluations: list[int] = []

    def build(actual_config: Any, *, recorder_factory: Any) -> Any:
        """Keep the real builder and use host transaction methods after construction."""

        assert actual_config.raw == config.raw and actual_config.source_config == source
        try:
            workload = real_builder(actual_config, recorder_factory=recorder_factory)
        finally:
            monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        workloads.append(workload)
        harness = _Workload(planned_steps=1)
        for name in ("forward", "loss", "acquire_exact", "prepare_optimizer_state", "apply_update"):
            setattr(workload, name, getattr(harness, name))
        workload.data_to_device = lambda batch, *, step: {"value": 0, "step": step}
        workload.step_flops = None
        workload.completed_work_counts = None
        writer = workload.snapshot_writer
        evaluator = workload.evaluate_after_training_range

        def snapshot(**kwargs: Any) -> Any:
            """Record the actual scientific snapshot writer result."""

            result = writer(**kwargs)
            snapshots.append(result)
            return result

        def evaluate(**kwargs: Any) -> Any:
            """Observe checkpoint evaluation while preserving the real evaluator."""

            evaluations.append(1)
            first = next(workload.model.parameters()).detach().clone()
            was_training = workload.model.training
            result = evaluator(**kwargs)
            torch.testing.assert_close(next(workload.model.parameters()), first)
            assert workload.model.training is was_training
            return result

        workload.snapshot_writer = snapshot
        workload.evaluate_after_training_range = evaluate
        return workload

    monkeypatch.setattr(runner, "_build_workload", build)
    constructor = measurements.UnifiedMeasurements.__init__

    def host_recorder(recorder: Any, *args: Any, **kwargs: Any) -> None:
        """Keep the real recorder with host timing events."""

        constructor(recorder, *args, **kwargs, event_factory=output_tests._HostEvent,
                    synchronizer=lambda: None, elapsed_ms=output_tests._elapsed_ms)

    monkeypatch.setattr(measurements.UnifiedMeasurements, "__init__", host_recorder)

    def unavailable_memory(*args: Any, **kwargs: Any) -> int:
        """Report unavailable device memory without querying a device."""

        raise RuntimeError("host fixture has no GPU memory measurement")

    monkeypatch.setattr(torch.cuda, "max_memory_allocated", unavailable_memory)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", unavailable_memory)
    boundaries: list[str] = []
    for name in ("_preflight_vision_result_containment", "verify_ordinary_reusable_or_block",
                 "_verify_ordinary_vision_loaded_identity", "_validate_vision_snapshot_index"):
        original = getattr(runner, name)

        def observe(*args: Any, _name: str = name, _original: Any = original, **kwargs: Any) -> Any:
            """Record and delegate each actual public result validation."""

            result = _original(*args, **kwargs)
            boundaries.append(_name)
            return result

        monkeypatch.setattr(runner, name, observe)
    launches: list[int] = []

    def launch(*, resolved_toml_path: Path, result_dir: Path, evidence_mode: str,
               bindings_path: Path | None,
               worker_timeout_seconds: int) -> None:
        """Call the actual worker in-process without launching a child."""

        launches.append(1)
        runner.run_worker(resolved_toml=resolved_toml_path, result_dir=result_dir,
                          evidence_mode=evidence_mode, bindings_path=bindings_path)

    monkeypatch.setattr(runner, "launch_fresh_worker", launch)
    result = runner.run_experiment(source, output_root)
    assert outputs.load_ordinary_status(result).state == "completed"
    assert len(workloads) == len(launches) == len(evaluations) == 1
    assert workloads[0].snapshot_after_steps == ({1: "epoch_1"} if policy == "uniform" else {})
    summary = json.loads((result / "summary.json").read_bytes())
    assert summary["checks"]["quality"]["state"] == "ok"
    assert summary["checks"]["wall_time"]["state"] == "ok"
    assert any(error["code"] == "cuda_peak_memory_unavailable"
               for error in summary["checks"]["memory"]["errors"])
    metrics = [json.loads(line) for line in (result / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    checkpoint_rows = [row for row in metrics if row.get("row_type") == "checkpoint"]
    assert len(checkpoint_rows) == (1 if policy == "uniform" else 0)
    if policy == "uniform":
        rows = json.loads((result / "snapshots" / "index.json").read_bytes())["snapshots"]
        assert len(rows) == len(snapshots) == 1
        row = rows[0]
        with open(outputs._os_path(result / row["path"]), "rb") as stream:
            snapshot_bytes = stream.read()
        assert row["checkpoint_id"] == "epoch_1" and row["completed_global_step"] == 1
        assert row["snapshot_epoch"] == row["epoch"] == row["completed_optimizer_steps"] == 1
        assert row["producer_resolved_toml_sha256"] == hashlib.sha256((result / "resolved.toml").read_bytes()).hexdigest()
        assert row["byte_length"] == len(snapshot_bytes)
        assert row["sha256"] == hashlib.sha256(snapshot_bytes).hexdigest()
        assert checkpoint_rows[0]["sha256"] == row["sha256"]
        assert checkpoint_rows[0]["checkpoint_id"] == "epoch_1"
    else:
        assert not snapshots and not (result / "snapshots" / "index.json").exists()
    provenance = json.loads((result / "provenance.json").read_bytes())
    identity = provenance["execution_identity"]
    loaded_identity = cifar10._verify_cifar_raw_data(config)
    manifest = runner.REPO_ROOT / config.data.prepared_manifest
    assert provenance["vision_raw_data_identity"] == workloads[0].metadata["vision_raw_data_identity"] == loaded_identity
    assert identity["prepared_data_manifest_sha256"] == loaded_identity["manifest_sha256"]
    assert loaded_identity["manifest_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert identity["git_commit"] == "a" * 40
    assert identity["git_dirty_state_digest"] == hashlib.sha256(b"").hexdigest()
    assert identity["gpu_runtime_context"] == gpu_context
    assert all(identity[name] is None for name in
               ("native_binary_sha256", "native_manifest_sha256", "native_build_identity_digest"))
    assert provenance["resolved_toml_sha256"] == hashlib.sha256((result / "resolved.toml").read_bytes()).hexdigest()
    setup = provenance["cifar_sampling_setup"]
    assert setup == workloads[0].metadata["sampling_component"].setup_record
    assert bool(setup["measurement_errors"]) is clock_fails
    assert all(error in summary["checks"]["resources"]["errors"] for error in setup["measurement_errors"])
    plans = provenance["rng"]["child_stream_draw_plans"]
    assert plans["cifar_augmentation"]["source_count"] == 8
    assert plans["cifar_augmentation"]["epoch_count"] == 100
    assert ("dataloader_order" in plans) is (policy == "uniform")
    assert ("loss_sampler" in plans) is (policy == "loss_prioritised")
    if policy == "loss_prioritised":
        assert plans["loss_sampler"]["draws_per_epoch"] == 50_000
    def inventory() -> dict[str, bytes]:
        """Read every result file, including long Windows snapshot paths."""

        root = outputs._os_path(result)
        files: dict[str, bytes] = {}
        def fail_walk(error: OSError) -> None:
            raise error
        for current, _, names in os.walk(root, onerror=fail_walk):
            for name in names:
                path = os.path.join(current, name)
                relative = Path(os.path.relpath(path, root)).as_posix()
                with open(path, "rb") as stream:
                    files[relative] = stream.read()
        return files

    before = inventory()
    snapshot_paths = [name for name in before if name.startswith("snapshots/") and name.endswith(".pt")]
    assert snapshot_paths == ([row["path"]] if policy == "uniform" else [])
    assert runner.run_experiment(source, output_root) == result
    assert launches == [1] and evaluations == [1]
    assert before == inventory()
    assert commands == allowed * 3 and gpu_calls == [1, 1, 1]
    for name in ("_preflight_vision_result_containment", "verify_ordinary_reusable_or_block",
                 "_verify_ordinary_vision_loaded_identity", "_validate_vision_snapshot_index"):
        assert boundaries.count(name) == 2


@pytest.mark.parametrize("policy", ["uniform", "loss_prioritised"])
def test_real_controller_produces_setup_facts(
        host_controller_boundaries: None, policy: str,
        ) -> None:
    """Inspect real controller setup with device allocation boundaries substituted."""

    del host_controller_boundaries
    images = torch.zeros((8, 3, 32, 32), dtype=torch.uint8)
    ids = torch.tensor([1, 3, 4, 6, 7, 11, 17, 31], dtype=torch.int64)
    controller = cifar10._CUDACIFARSamplingController(_loss_sampling_config(policy), images, ids.clone(), ids)
    setup = controller.setup_record
    assert setup["policy"] == policy
    assert setup["image_label"]["bytes"] == images.numel() + ids.numel() * ids.element_size()
    assert setup["stable_ids"]["bytes"] == ids.numel() * ids.element_size()
    assert setup["augmentation_plan"]["bytes"] == 2 * ids.numel() * 3
    assert setup["measurement_errors"] == []
    assert setup["seed_table"]["status"] == ("not_applicable" if policy == "uniform" else "measured")
    if policy == "loss_prioritised":
        assert setup["seed_table"]["bytes"] == 2 * 8 * 8


@pytest.mark.parametrize("policy", ["uniform", "loss_prioritised"])
@pytest.mark.parametrize("maximum_steps", [0, 1, 20])
def test_controller_setup_covers_declared_epochs_for_every_step_limit(
        host_controller_boundaries: None, policy: str, maximum_steps: int,
        ) -> None:
    """Keep setup plans at the declared horizon for truncated and oversized limits."""

    from cat.common import derive_seed

    del host_controller_boundaries
    config = _loss_sampling_config(policy)
    config.training["max_steps"] = maximum_steps
    ids = torch.tensor([1, 3, 4, 6, 7, 11, 17, 31], dtype=torch.int64)
    images = torch.zeros((8, 3, 32, 32), dtype=torch.uint8)
    controller = cifar10._CUDACIFARSamplingController(config, images, ids.clone(), ids)
    assert controller.epoch_count == 2
    assert controller.augmentation_top.shape == (2, 8)
    assert controller.setup_record["augmentation_plan"]["bytes"] == 48
    if policy == "uniform":
        assert controller.uniform_epoch_seeds == tuple(derive_seed(23, "dataloader_order", epoch)
                                                       for epoch in range(2))
        assert controller.setup_record["seed_table"] == {"status": "not_applicable"}
    else:
        expected = [[derive_seed(23, "loss_sampler", epoch, draw) for draw in range(8)]
                    for epoch in range(2)]
        assert controller.sampler.draw_seed_table.tolist() == expected
        assert controller.setup_record["seed_table"]["epochs"] == 2
        assert controller.setup_record["seed_table"]["draws_per_epoch"] == 8
        assert controller.setup_record["seed_table"]["bytes"] == 128


@pytest.mark.parametrize("source_ids", [
    [-1, 1, 3, 4, 6, 7, 11, 17],
    [1, 3, 4, 6, 7, 11, 17, 50000],
    [1, 3, 4, 6, 7, 11, 17, 17],
    [3, 1, 4, 6, 7, 11, 17, 31],
])
def test_real_controller_rejects_invalid_source_ids_before_staging(
        host_controller_boundaries: None, monkeypatch: pytest.MonkeyPatch, source_ids: list[int],
        ) -> None:
    """Reject invalid source identity before reaching a device completion boundary."""

    del host_controller_boundaries

    def unexpected_staging(*args: Any, **kwargs: Any) -> None:
        """Detect any attempt to start device staging."""

        pytest.fail("invalid source IDs reached device staging")

    monkeypatch.setattr(torch.cuda, "synchronize", unexpected_staging)
    ids = torch.tensor(source_ids, dtype=torch.int64)
    images = torch.zeros((8, 3, 32, 32), dtype=torch.uint8)
    with pytest.raises(cifar10.CATConfigurationError, match="ordered, unique source IDs"):
        cifar10._CUDACIFARSamplingController(_loss_sampling_config(), images, ids.clone(), ids)


def test_real_controller_preserves_facts_when_setup_clock_fails(
        host_controller_boundaries: None, monkeypatch: pytest.MonkeyPatch,
        ) -> None:
    """Keep staged byte facts when every setup timing observation fails."""

    del host_controller_boundaries

    def failed_clock() -> float:
        """Fail the setup clock without failing the substituted device boundary."""

        raise OSError("clock unavailable")

    monkeypatch.setattr(cifar10, "perf_counter", failed_clock)
    images = torch.zeros((8, 3, 32, 32), dtype=torch.uint8)
    ids = torch.tensor([1, 3, 4, 6, 7, 11, 17, 31], dtype=torch.int64)
    controller = cifar10._CUDACIFARSamplingController(_loss_sampling_config(), images, ids.clone(), ids)
    setup = controller.setup_record
    assert setup["image_label"]["bytes"] == images.numel() + ids.numel() * ids.element_size()
    assert setup["seed_table"]["bytes"] == 2 * 8 * 8
    assert setup["stable_ids"]["bytes"] == ids.numel() * ids.element_size()
    assert setup["augmentation_plan"]["bytes"] == 2 * ids.numel() * 3
    assert {error["field"] for error in setup["measurement_errors"]} == {
        "image_label.elapsed_seconds", "seed_table.elapsed_seconds", "stable_ids.elapsed_seconds",
        "augmentation_plan.elapsed_seconds",
    }
    assert all(setup[name]["elapsed_seconds"] is None for name in
               ("image_label", "seed_table", "stable_ids", "augmentation_plan"))


def test_setup_timing_failure_preserves_known_allocation_facts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Represent a failed setup clock as an error without losing known bytes."""

    def failed_clock() -> float:
        """Fail the host clock without affecting device completion."""

        raise OSError("clock unavailable")

    monkeypatch.setattr(cifar10, "perf_counter", failed_clock)
    with cifar10._CIFARSetupTimer("image_label.elapsed_seconds") as timer:
        measured_bytes = 20
    assert measured_bytes == 20
    assert timer.elapsed_seconds is None
    assert timer.error is not None
    assert timer.error["field"] == "image_label.elapsed_seconds"
    assert timer.error["global_step"] is None
    assert "clock unavailable" in timer.error["observed"]


def test_setup_timing_rejects_a_negative_elapsed_value(monkeypatch: pytest.MonkeyPatch) -> None:
    """Represent a non-monotonic clock as a measurement error."""

    ticks = iter((2.0, 1.0))
    monkeypatch.setattr(cifar10, "perf_counter", lambda: next(ticks))
    with cifar10._CIFARSetupTimer("seed_table.elapsed_seconds") as timer:
        pass
    assert timer.elapsed_seconds is None
    assert timer.error is not None
    assert timer.error["field"] == "seed_table.elapsed_seconds"


def test_setup_timing_does_not_hide_device_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Preserve a setup-operation failure when the timing clock also fails."""

    def failed_clock() -> float:
        """Simulate a host timing error."""

        raise OSError("clock unavailable")

    monkeypatch.setattr(cifar10, "perf_counter", failed_clock)
    with pytest.raises(RuntimeError, match="device completion failed"):
        with cifar10._CIFARSetupTimer("image_label.elapsed_seconds"):
            raise RuntimeError("device completion failed")


@pytest.mark.parametrize("policy", ["uniform", "loss_prioritised"])
@pytest.mark.parametrize("recorder_owner", ["runner", "workload"])
def test_worker_passes_sampling_setup_to_real_recorder(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, policy: str, recorder_owner: str,
        ) -> None:
    """Pass setup facts to both worker and pre-existing workload recorders."""

    result = tmp_path / "result"
    result.mkdir()
    resolved = result / "resolved.toml"
    resolved.write_text('schema_version = "1.1"\n', encoding="utf-8")
    status = outputs.initial_ordinary_status()
    config = SimpleNamespace(
                            raw={}, source_config=Path("unused.toml"), cat=None,
                            experiment=SimpleNamespace(seed=7, device="cuda"),
                            use_case=SimpleNamespace(protocol_id="cifar10_loss_sampling"),
                            data=SimpleNamespace(dataset="CIFAR10", batch_size=1,
                                                 subset=SimpleNamespace(train_examples=1)),
                            protocol=SimpleNamespace(values={"sampler": policy, "draws_per_epoch": 1}),
                            training=SimpleNamespace(max_steps=1, epochs=1),
                            )
    seed_table = {"status": "not_applicable"} if policy == "uniform" else {
                    "status": "measured", "epochs": 1, "draws_per_epoch": 1,
                    "bytes": 8, "elapsed_seconds": 0.001, "transfer_occurred": True,
                    }
    setup = {
            "policy": policy,
            "boundary": "host work and completed device operations",
            "image_label": {"image_bytes": 12, "label_bytes": 8, "bytes": 20, "elapsed_seconds": 0.002,
                            "transfer_occurred": True},
            "seed_table": seed_table,
            "stable_ids": {"bytes": 8, "elapsed_seconds": 0.001, "transfer_occurred": True},
            "augmentation_plan": {"bytes": 3, "elapsed_seconds": 0.001, "transfer_occurred": False},
            "measurement_errors": [],
            }
    controller = SimpleNamespace(policy=policy, root_seed=7, example_count=1,
                                 epoch_count=1, draws_per_epoch=1)
    rng = cifar10._cifar_sampling_rng_metadata(controller, None, 1)
    workload = SimpleNamespace(
                                metadata={"data_provenance": {"cifar_sampling_setup": setup}, "rng": rng,
                                          "vision_raw_data_identity": _cifar_identity()},
                                train_loader=[object()], model=SimpleNamespace(),
                                _model_provenance={"class": "SimpleNamespace", "parameters": [{}], "groups": [{}]},
                                )
    monkeypatch.setattr(runner, "_verify_worker_resolved_input", lambda *_: status)
    monkeypatch.setattr(runner, "load_toml", lambda *_: {})
    monkeypatch.setattr(runner, "validate_resolved_config", lambda *args, **kwargs: config)
    monkeypatch.setattr(runner, "_ordinary_terminal_metadata", lambda *args: outputs.OrdinaryTerminalMetadata(
                        status=status, seed=7, device="cuda",
                        provenance={"execution_identity": {"prepared_data_manifest_sha256": "a" * 64}}))
    monkeypatch.setattr(_reference, "seed_process", lambda *_: None)
    monkeypatch.setattr(runner, "_preflight_native_cuda_runtime", lambda *_: None)
    monkeypatch.setattr(runner, "_preflight_lowrank_memory_fit", lambda *_: None)
    monkeypatch.setattr(runner, "_build_workload", lambda *args, **kwargs: workload)
    monkeypatch.setattr(runner, "_ordinary_event_capacity", lambda *args: 1)
    monkeypatch.setattr(training, "_planned_optimizer_steps", lambda *args: 1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    class HostEvent:
        """Supply the recorder's setup-only host event boundary."""

        def record(self) -> None:
            """Complete an event without device work."""

    constructor = measurements.UnifiedMeasurements.__init__

    def host_recorder(recorder: Any, *args: Any, **kwargs: Any) -> None:
        """Construct the actual recorder with host event and timing functions."""

        constructor(recorder, *args, **kwargs, event_factory=HostEvent,
                    synchronizer=lambda: None, elapsed_ms=lambda *_: 1.0)

    monkeypatch.setattr(measurements.UnifiedMeasurements, "__init__", host_recorder)
    prebuilt = None
    if recorder_owner == "workload":
        prebuilt = measurements.UnifiedMeasurements(result, event_capacity=1, config=config, workload=workload)
        workload.cat_recorder = prebuilt
    captured: dict[str, Any] = {}
    monkeypatch.setattr(training, "run_training", lambda **kwargs: captured.update(kwargs))

    runner.run_worker(resolved_toml=resolved, result_dir=result, evidence_mode="canonical", source_config=resolved)

    recorder = captured["recorder"]
    assert isinstance(recorder, measurements.UnifiedMeasurements)
    assert recorder.workload is workload
    assert recorder.workload.metadata["data_provenance"]["cifar_sampling_setup"] == setup
    if prebuilt is not None:
        assert recorder is prebuilt
    provenance = captured["terminal_metadata"].provenance
    assert provenance["cifar_sampling_setup"] == setup
    assert provenance["rng"]["child_stream_draw_plans"] == rng["child_stream_draw_plans"]
    assert set(provenance["rng"]["child_stream_state_digests"]) == set(rng["child_stream_domains"])


@pytest.mark.parametrize("policy", ["uniform", "loss_prioritised"])
@pytest.mark.parametrize("recorder_owner", ["runner", "workload"])
@pytest.mark.parametrize("clock_fails", [False, True])
def test_controller_worker_recorder_and_reuse_preserve_setup_and_draw_plan(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, host_controller_boundaries: None,
        policy: str, recorder_owner: str, clock_fails: bool,
        ) -> None:
    """Publish real controller facts through the worker, recorder and reuse verifier."""

    from cat.common import derive_seed

    del host_controller_boundaries
    if clock_fails:
        def failed_clock() -> float:
            """Keep device operations successful while the setup clock fails."""

            raise OSError("setup clock unavailable")

        monkeypatch.setattr(cifar10, "perf_counter", failed_clock)
    controller_config = _loss_sampling_config(policy)
    controller_config.training["max_steps"] = 1
    ids = torch.tensor([1, 3, 4, 6, 7, 11, 17, 31], dtype=torch.int64)
    images = torch.zeros((8, 3, 32, 32), dtype=torch.uint8)
    controller = cifar10._CUDACIFARSamplingController(controller_config, images, ids.clone(), ids)
    setup = copy.deepcopy(controller.setup_record)
    assert bool(setup["measurement_errors"]) is clock_fails
    rng = cifar10._cifar_sampling_rng_metadata(controller, None, 1)
    root = tmp_path / "result"
    root.mkdir()
    resolved = root / "resolved.toml"
    resolved.write_text(
        f'[use_case]\nprotocol_id = "cifar10_loss_sampling"\n'
        f'[protocol]\nsampler = "{policy}"\ndraws_per_epoch = 8\n'
        '[data]\nbatch_size = 4\n[data.subset]\ntrain_examples = 8\n'
        '[training]\nepochs = 2\nmax_steps = 1\n', encoding="utf-8",
    )
    config = SimpleNamespace(
        raw={"schema_version": "1.1"}, source_config=Path("unused.toml"), cat=None,
        experiment=SimpleNamespace(seed=23, device="cuda"),
        use_case=SimpleNamespace(protocol_id="cifar10_loss_sampling"),
        data=SimpleNamespace(dataset="CIFAR10", batch_size=4, subset=SimpleNamespace(train_examples=8)),
        protocol=SimpleNamespace(values={"sampler": policy, "draws_per_epoch": 8}),
        training=SimpleNamespace(max_steps=1, epochs=2),
    )
    workload = output_tests._public_workload(1)
    workload.train_loader = [object(), object()]
    workload._model_provenance = {"class": "Linear", "parameters": [{}], "groups": [{}]}
    workload.metadata = {"data_provenance": {"cifar_sampling_setup": controller.setup_record}, "rng": rng,
                         "vision_raw_data_identity": _cifar_identity()}
    status = outputs.initial_ordinary_status()
    terminal = replace(
        output_tests._terminal_metadata(outputs.sha256_file(resolved)),
        status=status,
        seed=23,
        provenance={"source_config": resolved.as_posix(),
                    "resolved_toml_sha256": outputs.sha256_file(resolved),
                    "execution_identity": {"prepared_data_manifest_sha256": "a" * 64}},
    )
    monkeypatch.setattr(runner, "_verify_worker_resolved_input", lambda *_: status)
    monkeypatch.setattr(runner, "load_toml", lambda *_: {})
    monkeypatch.setattr(runner, "validate_resolved_config", lambda *args, **kwargs: config)
    monkeypatch.setattr(runner, "_ordinary_terminal_metadata", lambda *args: terminal)
    monkeypatch.setattr(_reference, "seed_process", lambda *_: None)
    monkeypatch.setattr(runner, "_preflight_native_cuda_runtime", lambda *_: None)
    monkeypatch.setattr(runner, "_preflight_lowrank_memory_fit", lambda *_: None)
    monkeypatch.setattr(runner, "_ordinary_event_capacity", lambda *args: 1)
    monkeypatch.setattr(training, "_planned_optimizer_steps", lambda *args: 1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    constructor = measurements.UnifiedMeasurements.__init__

    def host_recorder(recorder: Any, *args: Any, **kwargs: Any) -> None:
        """Use the real recorder with host timing events."""

        constructor(recorder, *args, **kwargs, event_factory=output_tests._HostEvent,
                    synchronizer=lambda: None, elapsed_ms=output_tests._elapsed_ms)

    monkeypatch.setattr(measurements.UnifiedMeasurements, "__init__", host_recorder)
    calls: list[str] = []
    completion_calls: list[str] = []
    reuse_calls: list[Path] = []
    real_completion = measurements.finalize_ordinary_completed_result
    real_reuse = outputs.verify_ordinary_reusable_or_block

    def completed(*args: Any, **kwargs: Any) -> Any:
        """Observe the real first completion and retain its returned status."""

        status = real_completion(*args, **kwargs)
        completion_calls.append(status.state)
        return status

    def reused(*args: Any, **kwargs: Any) -> Any:
        """Observe the real reuse verifier returning successfully."""

        result = real_reuse(*args, **kwargs)
        reuse_calls.append(result)
        return result

    monkeypatch.setattr(measurements, "finalize_ordinary_completed_result", completed)
    monkeypatch.setattr(outputs, "verify_ordinary_reusable_or_block", reused)

    def builder(actual_config: Any, *, recorder_factory: Any) -> Any:
        """Supply prepared host data at the real worker builder dispatch."""

        assert actual_config is config
        calls.append(policy)
        if recorder_owner == "workload":
            workload.cat_recorder = recorder_factory(workload)
        return workload

    monkeypatch.setattr(cifar10, "build_loss_prioritised_sampling_workload", builder)

    def finish(**kwargs: Any) -> None:
        """Run actual recorder finalisation without a device training loop."""

        recorder = kwargs["recorder"]
        assert recorder.workload is workload
        recorder.begin_trajectory()
        recorder.begin_step(0)
        for section in training.CANONICAL_SECTION_IDS:
            recorder.begin_section(section, 0)
            recorder.end_section(section, 0, outcome="completed")
        recorder.end_step(0, outcome="completed")
        recorder.record_completed_work(step=0, examples=1)
        recorder.end_trajectory(outcome="completed")
        recorder.finalize(terminal_metadata=kwargs["terminal_metadata"],
                          terminal_metrics={"validation_accuracy": 0.5,
                                            "_protocol_resources_applicable": True})

    monkeypatch.setattr(training, "run_training", finish)
    runner.run_worker(resolved_toml=resolved, result_dir=root, evidence_mode="canonical", source_config=resolved)
    assert calls == [policy]
    assert completion_calls == ["completed"]
    assert outputs.load_ordinary_status(root).state == "completed"
    summary = output_tests.json.loads((root / "summary.json").read_text(encoding="utf-8"))
    assert summary["checks"]["quality"]["state"] == "ok"
    assert summary["training_wall_time_seconds"] is not None
    resources = summary["checks"]["resources"]
    assert resources["state"] == "error"
    assert any(error["code"] == "missing_applicable_direct_resource_evidence"
               for error in resources["errors"])
    assert all(error in resources["errors"] for error in setup["measurement_errors"])
    provenance = output_tests.json.loads((root / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["cifar_sampling_setup"] == setup
    plans = provenance["rng"]["child_stream_draw_plans"]
    assert plans["model_initialisation"]["derived_seed"] == derive_seed(23, "model_initialisation")
    assert plans["cifar_augmentation"]["counter_rule"] == ["epoch", "source_id", "transform_id"]
    assert plans["cifar_augmentation"]["source_count"] == 8
    assert plans["cifar_augmentation"]["epoch_count"] == 2
    assert plans["cifar_augmentation"]["transforms"] == {"0": "crop_top_then_left", "1": "horizontal_flip"}
    if policy == "uniform":
        assert plans["dataloader_order"]["counter_rule"] == ["epoch"]
        assert plans["dataloader_order"]["source_count"] == 8
        assert "loss_sampler" not in plans
    else:
        assert plans["loss_sampler"]["counter_rule"] == ["epoch", "draw_ordinal"]
        assert plans["loss_sampler"]["draws_per_epoch"] == 8
        assert plans["loss_sampler"]["tie_order"] == "ascending_source_id"
        assert "dataloader_order" not in plans
    before = {path.relative_to(root).as_posix(): path.read_bytes()
              for path in root.rglob("*") if path.is_file()}
    outputs.verify_ordinary_reusable_or_block(
        root, expected_digest=outputs.sha256_file(resolved),
        expected_execution_identity=terminal.provenance["execution_identity"],
        required_artifacts=outputs.ordinary_required_artifacts(),
    )
    assert reuse_calls == [root]
    assert before == {path.relative_to(root).as_posix(): path.read_bytes()
                      for path in root.rglob("*") if path.is_file()}


@pytest.mark.parametrize("policy", ["uniform", "loss_prioritised"])
def test_real_setup_timing_errors_reach_recorder_and_preserve_other_checks(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, host_controller_boundaries: None, policy: str,
        ) -> None:
    """Publish actual controller clock failures alongside independent resource errors."""

    del host_controller_boundaries

    def failed_clock() -> float:
        """Fail the setup clock without failing substituted device operations."""

        raise OSError("setup clock unavailable")

    monkeypatch.setattr(cifar10, "perf_counter", failed_clock)
    ids = torch.tensor([1, 3, 4, 6, 7, 11, 17, 31], dtype=torch.int64)
    images = torch.zeros((8, 3, 32, 32), dtype=torch.uint8)
    controller = cifar10._CUDACIFARSamplingController(_loss_sampling_config(policy), images, ids.clone(), ids)
    setup = controller.setup_record
    assert setup["measurement_errors"]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    workload = output_tests._public_workload(1)
    workload.metadata = {"data_provenance": {"cifar_sampling_setup": setup}}
    original_metadata = output_tests._terminal_metadata

    def terminal_metadata(digest: str = output_tests.DIGEST) -> outputs.OrdinaryTerminalMetadata:
        """Pass the controller's original record into real finalisation."""

        original = original_metadata(digest)
        return replace(original, provenance={**original.provenance, "cifar_sampling_setup": setup})

    monkeypatch.setattr(output_tests, "_terminal_metadata", terminal_metadata)
    root = tmp_path / "result"
    root.mkdir()
    resolved = (f'[use_case]\nprotocol_id = "cifar10_loss_sampling"\n'
                f'[protocol]\nsampler = "{policy}"\ndraws_per_epoch = 8\n'
                '[data]\nbatch_size = 4\n[data.subset]\ntrain_examples = 8\n'
                '[training]\nepochs = 2\nmax_steps = 0\n').encode()
    output_tests._finalized_recorder(
        root, {"validation_accuracy": 0.5, "_protocol_resources_applicable": True},
        workload=workload, protocol_id="cifar10_loss_sampling", resolved_override=resolved,
    )
    assert outputs.load_ordinary_status(root).state == "completed"
    summary = output_tests.json.loads((root / "summary.json").read_text(encoding="utf-8"))
    resources = summary["checks"]["resources"]
    assert resources["state"] == "error"
    assert all(error in resources["errors"] for error in setup["measurement_errors"])
    assert any(error["code"] == "missing_applicable_direct_resource_evidence" for error in resources["errors"])
    assert summary["checks"]["quality"]["state"] == "ok"
    assert summary["training_wall_time_seconds"] is not None
    provenance = output_tests.json.loads((root / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["cifar_sampling_setup"] == setup


@pytest.mark.parametrize("boundary", ["completion", "reuse"])
@pytest.mark.parametrize("maximum_steps", [1, 20])
@pytest.mark.parametrize(
    ("policy", "case"),
    [(policy, case) for policy in ("uniform", "loss_prioritised") for case in (
        "valid", "timing_image_label", "timing_stable_ids", "timing_augmentation_plan",
        "missing", "bad_bytes", "contradiction", "wrong_policy", "wrong_transfer", "unmatched_error",
        "duplicate_error", "positive_image_total", "positive_image_bytes", "positive_label_bytes",
        "positive_ids_bytes", "positive_augmentation_bytes", "malformed_timing", "negative_timing",
        "missing_elapsed_image_label", "missing_elapsed_stable_ids", "missing_elapsed_augmentation_plan",
    )] + [("loss_prioritised", case) for case in (
        "timing_seed_table", "bad_seed_dimensions", "positive_seed_epochs", "positive_seed_draws",
        "positive_seed_bytes", "missing_elapsed_seed_table",
    )],
)
def test_setup_evidence_completion_and_reuse(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, policy: str, boundary: str, case: str,
        maximum_steps: int,
        ) -> None:
    """Use the actual recorder and both result validators for sampling setup facts."""

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    timing_section = case.removeprefix("timing_") if case.startswith("timing_") else None
    if case.startswith("missing_elapsed_"):
        timing_section = case.removeprefix("missing_elapsed_")
    if case == "duplicate_error":
        timing_section = "image_label"
    error = {"code": "cifar_setup_timing", "global_step": None,
             "field": f"{timing_section or 'image_label'}.elapsed_seconds",
             "expected": "finite non-negative elapsed seconds",
             "observed": "clock unavailable", "message": "CIFAR sampling setup timing is unavailable."}
    setup = {
            "policy": policy, "boundary": "host work and completed device operations",
            "image_label": {"image_bytes": 24576, "label_bytes": 64, "bytes": 24640,
                            "elapsed_seconds": 0.002,
                            "transfer_occurred": True},
            "seed_table": ({"status": "not_applicable"} if policy == "uniform" else
                           {"status": "measured", "epochs": 2, "draws_per_epoch": 8,
                            "bytes": 128, "elapsed_seconds": 0.001, "transfer_occurred": True}),
            "stable_ids": {"bytes": 64, "elapsed_seconds": 0.001, "transfer_occurred": True},
            "augmentation_plan": {"bytes": 48, "elapsed_seconds": 0.001, "transfer_occurred": False},
            "measurement_errors": [],
            }
    if timing_section is not None:
        setup[timing_section]["elapsed_seconds"] = None
        setup["measurement_errors"].append(error)
    root = tmp_path / "result"
    root.mkdir()
    workload = output_tests._public_workload(1)
    workload.metadata = {"data_provenance": {"cifar_sampling_setup": setup}}
    original_metadata = output_tests._terminal_metadata

    def terminal_metadata(digest: str = output_tests.DIGEST) -> outputs.OrdinaryTerminalMetadata:
        """Supply the real recorder with the producer's setup record."""

        original = original_metadata(digest)
        return replace(original, provenance={**original.provenance, "cifar_sampling_setup": setup})

    monkeypatch.setattr(output_tests, "_terminal_metadata", terminal_metadata)
    resolved = (f'[use_case]\nprotocol_id = "cifar10_loss_sampling"\n'
                f'[protocol]\nsampler = "{policy}"\ndraws_per_epoch = 8\n'
                '[data]\nbatch_size = 4\n[data.subset]\ntrain_examples = 8\n'
                f'[training]\nepochs = 2\nmax_steps = {maximum_steps}\n').encode()
    damaged = copy.deepcopy(setup)
    if case == "missing":
        damaged = None
    elif case == "bad_bytes":
        damaged["image_label"]["bytes"] = -1
    elif case == "contradiction":
        damaged["image_label"]["elapsed_seconds"] = None
    elif case == "wrong_policy":
        damaged["policy"] = "loss_prioritised" if policy == "uniform" else "uniform"
    elif case == "wrong_transfer":
        damaged["image_label"]["transfer_occurred"] = False
    elif case == "unmatched_error":
        damaged["measurement_errors"].append(error)
    elif case == "duplicate_error":
        damaged["measurement_errors"].append(copy.deepcopy(error))
    elif case == "bad_seed_dimensions":
        damaged["seed_table"]["epochs"] = 0
    elif case == "positive_image_total":
        damaged["image_label"]["bytes"] += 1
    elif case == "positive_image_bytes":
        damaged["image_label"]["image_bytes"] += 1
        damaged["image_label"]["bytes"] += 1
    elif case == "positive_label_bytes":
        damaged["image_label"]["label_bytes"] += 1
        damaged["image_label"]["bytes"] += 1
    elif case == "positive_ids_bytes":
        damaged["stable_ids"]["bytes"] += 8
    elif case == "positive_augmentation_bytes":
        damaged["augmentation_plan"]["bytes"] += 3
    elif case == "positive_seed_epochs":
        damaged["seed_table"]["epochs"] += 1
    elif case == "positive_seed_draws":
        damaged["seed_table"]["draws_per_epoch"] += 1
    elif case == "positive_seed_bytes":
        damaged["seed_table"]["bytes"] += 8
    elif case == "malformed_timing":
        damaged["image_label"]["elapsed_seconds"] = "0.002"
    elif case == "negative_timing":
        damaged["image_label"]["elapsed_seconds"] = -0.001
    elif case.startswith("missing_elapsed_"):
        assert damaged[timing_section]["elapsed_seconds"] is None
        assert error in damaged["measurement_errors"]
        del damaged[timing_section]["elapsed_seconds"]
    invalid = case not in {"valid", "timing_image_label", "timing_stable_ids",
                           "timing_augmentation_plan", "timing_seed_table"}
    completion_states: list[str] = []
    real_completion = measurements.finalize_ordinary_completed_result

    def completion(*args: Any, **kwargs: Any) -> Any:
        """Forward the recorder's first publication with selected test damage."""

        assert not (root / "status.json").exists()
        metadata = kwargs["metadata"]
        provenance = dict(metadata.provenance)
        if boundary == "completion":
            if damaged is None:
                provenance.pop("cifar_sampling_setup")
            else:
                provenance["cifar_sampling_setup"] = damaged
            kwargs["metadata"] = replace(metadata, provenance=provenance)
        status = real_completion(*args, **kwargs)
        completion_states.append(status.state)
        return status

    monkeypatch.setattr(measurements, "finalize_ordinary_completed_result", completion)
    output_tests._finalized_recorder(root, {"validation_accuracy": 0.5}, workload=workload,
                                     protocol_id="cifar10_loss_sampling", resolved_override=resolved,
                                     steps=1 if maximum_steps == 1 else 4)
    expected_state = "failed" if boundary == "completion" and invalid else "completed"
    assert completion_states == [expected_state]
    saved_status = outputs.load_ordinary_status(root)
    assert saved_status.state == expected_state
    if boundary == "completion" and case.startswith("missing_elapsed_"):
        assert saved_status.failure_stage == "output"
        assert "CIFAR" in saved_status.exception_message
        assert "elapsed" in saved_status.exception_message
    summary = output_tests.json.loads((root / "summary.json").read_text(encoding="utf-8"))
    assert summary["checks"]["quality"]["state"] == "ok"
    assert summary["training_wall_time_seconds"] is not None
    if timing_section is not None:
        assert summary["checks"]["resources"]["state"] == "error"
        assert error in summary["checks"]["resources"]["errors"]
    else:
        assert summary["checks"]["resources"]["state"] == "ok"
    if boundary == "completion":
        return
    else:
        metadata = terminal_metadata(outputs.sha256_file(root / "resolved.toml"))
        provenance = dict(metadata.provenance)
        if damaged is None:
            provenance.pop("cifar_sampling_setup")
        else:
            provenance["cifar_sampling_setup"] = damaged
        outputs.write_provenance(root, provenance)
        before = {path.relative_to(root).as_posix(): path.read_bytes()
                  for path in root.rglob("*") if path.is_file()}
        kwargs = {"expected_digest": outputs.sha256_file(root / "resolved.toml"),
                  "expected_execution_identity": provenance["execution_identity"],
                  "required_artifacts": outputs.ordinary_required_artifacts()}
        reached: list[bool] = []
        original_reuse = outputs.verify_ordinary_reusable_or_block

        def reuse(*args: Any, **kwargs: Any) -> Any:
            """Record entry into the real ordinary result verifier."""

            reached.append(True)
            return original_reuse(*args, **kwargs)

        monkeypatch.setattr(outputs, "verify_ordinary_reusable_or_block", reuse)
        if invalid:
            with pytest.raises(outputs.ExistingResultError) as exc:
                outputs.verify_ordinary_reusable_or_block(root, **kwargs)
            if case.startswith("missing_elapsed_"):
                assert "CIFAR" in str(exc.value)
                assert "elapsed" in str(exc.value)
        else:
            outputs.verify_ordinary_reusable_or_block(root, **kwargs)
        assert reached == [True]
        assert before == {path.relative_to(root).as_posix(): path.read_bytes()
                          for path in root.rglob("*") if path.is_file()}
