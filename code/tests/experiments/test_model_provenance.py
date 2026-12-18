"""Host checks for ordinary model provenance setup requirements."""

from __future__ import annotations

import json
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from experiments import measurements, outputs, runner, training
from experiments.config import ALLOWED_CONDITIONS, ConfigError, _validate_protocol_control_pair
from experiments.outputs import OrdinaryTerminalMetadata, finalize_ordinary_completed_result, initial_ordinary_status
from experiments.workloads import _reference
from experiments.workloads.mnist import MNISTLinear


def test_identity_digest_rejects_unsupported_values_and_colliding_keys() -> None:
    """All provenance identity values must use the closed digest representation."""

    with pytest.raises(Exception, match="unsupported value type"):
        outputs._state_digest({"value": object()})
    with pytest.raises(Exception, match="unsupported value type"):
        outputs._state_digest({"value": iter([1])})
    with pytest.raises(Exception, match="non-finite"):
        outputs._state_digest({"value": float("nan")})
    with pytest.raises(Exception, match="keys must be strings"):
        outputs._state_digest({"value": {1: "collision"}})
    assert outputs._state_digest({"value": {"nested": [1, True, None]}})


def _write_minimal_ordinary_rows(root: Path) -> None:
    """Supply readable ordinary rows for host-only provenance fixtures."""
    for name, contents in (("summary.json", "{}\n"), ("steps.jsonl", '{"global_step": 0}\n'),
                           ("metrics.jsonl", '{"global_step": 0}\n')):
        path = root / name
        if not path.exists():
            path.write_text(contents, encoding="utf-8")


def test_model_dimensions_record_nonstandard_parameter_shapes() -> None:
    """Record dimensions directly from synthetic and VQC parameter tensors."""
    from experiments.workloads.quantum import VQC252Model
    from experiments.workloads.quantum_vqc_120 import VQC120Model
    from experiments.workloads.synthetic import SyntheticUpdateTarget64

    synthetic = SyntheticUpdateTarget64(root_seed=0, device=torch.device("cpu"))
    vqc252 = object.__new__(VQC252Model)
    torch.nn.Module.__init__(vqc252)
    vqc252.encoding_weight = torch.nn.Parameter(torch.zeros(6, 2))
    vqc252.layer_angle = torch.nn.Parameter(torch.zeros(20, 6, 2))
    vqc120 = object.__new__(VQC120Model)
    torch.nn.Module.__init__(vqc120)
    vqc120.w = torch.nn.Parameter(torch.zeros(10, 6, 2))

    for model, shapes in (
        (synthetic, {"theta": [64]}),
        (vqc252, {"encoding_weight": [6, 2], "layer_angle": [20, 6, 2]}),
        (vqc120, {"w": [10, 6, 2]}),
    ):
        dimensions = _reference._model_dimensions(model)
        assert dimensions == [{"name": "", "class": type(model).__qualname__,
                               "parameter_shapes": shapes}]


def test_model_provenance_preserves_registration_aliases_and_frozen() -> None:
    """Keep the first registered view and exclude frozen parameters."""
    model = torch.nn.Module()
    model.first = torch.nn.Parameter(torch.ones(2, 3))
    model.alias = model.first
    model.frozen = torch.nn.Parameter(torch.ones(2), requires_grad=False)
    model.last = torch.nn.Parameter(torch.ones(1))
    record = _reference._model_parameter_provenance(
        model, (("first", model.first), ("last", model.last))
    )
    assert record == [
        {"name": "first", "shape": [2, 3], "dtype": "torch.float32",
         "offset_start": 0, "offset_end": 6, "aliases": ["alias"]},
        {"name": "last", "shape": [1], "dtype": "torch.float32",
         "offset_start": 6, "offset_end": 7, "aliases": []},
    ]


@pytest.mark.parametrize("case", ["partial", "frozen_alias", "reordered"])
def test_model_provenance_rejects_overlapping_views(case: str) -> None:
    """Reject ambiguous storage and ownership order."""
    model = torch.nn.Module()
    storage = torch.ones(4)
    model.first = torch.nn.Parameter(storage[:3])
    if case == "partial":
        model.second = torch.nn.Parameter(storage[1:])
    elif case == "frozen_alias":
        model.second = torch.nn.Parameter(storage[:3], requires_grad=False)
    else:
        model.second = torch.nn.Parameter(torch.ones(1))
    parameters = tuple(model.named_parameters())
    if case == "reordered":
        parameters = tuple(reversed(parameters))
    with pytest.raises(ValueError, match="(?i)(overlap|alias|order|owner)"):
        _reference._model_parameter_provenance(model, parameters)


@pytest.mark.parametrize(
    "scope,membership,expected",
    [
        ("declared_parameter_group", (True, False), [(0.2, 0.2), (0.0, 0.0)]),
        ("active_only", (True, True), [(0.2, 0.0), (0.2, 0.0)]),
        ("exact_plus_estimated_stream", (True, True), [(0.2, 0.2), (0.2, 0.2)]),
    ],
)
def test_model_provenance_uses_actual_ordered_group_coefficients(
    scope: str, membership: tuple[bool, bool], expected: list[tuple[float, float]],
) -> None:
    """Record effective source-specific coefficients from the executing applier."""
    from cat.optimisers.base import SparseUpdateApplier, _ParameterRecord

    model = torch.nn.Linear(2, 1)
    owner = object.__new__(SparseUpdateApplier)
    owner.parameter_records = (
        _ParameterRecord("weight", model.weight, 0, 2),
        _ParameterRecord("bias", model.bias, 2, 3),
    )
    owner.optimizer_cfg = {"update_rule": "sgd", "weight_decay_scope": scope,
                           "weight_decay_mode": "coupled"}
    owner._typed_optimizer_options = SimpleNamespace(rule="sgd", learning_rate=0.1,
                                                      momentum=None, beta1=None, beta2=None, eps=None)
    owner.training_cfg = {"learning_rate": 0.1}
    owner.weight_decay = 0.2
    owner.decay_parameter_membership = membership
    record = _reference._model_applier_provenance(model, owner)
    coefficients = {
        member: (group["exact_decay"], group["estimated_decay"])
        for group in record["groups"] for member in group["members"]
    }
    assert list(coefficients) == ["weight", "bias"]
    assert list(coefficients.values()) == expected
    assert all(group["rule"] == "sgd" and group["scope"] == scope for group in record["groups"])


def test_model_provenance_rejects_inconsistent_owner_offsets() -> None:
    """Reject an executing owner whose spans do not match the registered model."""
    from cat.optimisers.base import SparseUpdateApplier, _ParameterRecord

    model = torch.nn.Linear(2, 1)
    owner = object.__new__(SparseUpdateApplier)
    owner.parameter_records = (
        _ParameterRecord("weight", model.weight, 0, 1),
        _ParameterRecord("bias", model.bias, 1, 3),
    )
    owner.optimizer_cfg = {"update_rule": "sgd", "weight_decay_scope": "none",
                           "weight_decay_mode": "none"}
    owner._typed_optimizer_options = SimpleNamespace(rule="sgd", learning_rate=0.1,
                                                      momentum=None, beta1=None, beta2=None, eps=None)
    owner.weight_decay = 0.0
    owner.decay_parameter_membership = (False, False)
    with pytest.raises(ValueError, match="owner offsets"):
        _reference._model_applier_provenance(model, owner)


def _pinned_linear_owner(model: MNISTLinear) -> tuple[object, dict]:
    """Construct the actual pinned linear owner and its provenance on CPU."""
    from experiments.config import load_and_validate_config
    from experiments.workloads import mnist

    config = load_and_validate_config("configs/test-suite/linear_mnist/baseline_torch/experiment.toml")
    geometry = mnist._build_linear_geometry(model, config)
    options = _reference.optimizer_options(config)
    owner, _, spans = _reference.build_dense_optimiser(model, geometry, config, options)
    membership, _ = _reference.decay_parameter_projection(geometry, options.weight_decay_scope)
    return owner, _reference._model_pinned_provenance(model, owner, spans, options, membership)


def test_model_provenance_records_linear_pinned_optimiser() -> None:
    """Read momentum and order from the optimiser bound to the linear model."""
    model = MNISTLinear()
    owner, record = _pinned_linear_owner(model)
    assert isinstance(owner, torch.optim.SGD)
    assert [item["name"] for item in record["parameters"]] == ["linear.weight", "linear.bias"]
    assert record["groups"][0]["momentum"] == 0.9
    assert record["groups"][0]["learning_rate"] == 1.0
    assert record["groups"][0]["exact_decay"] == 0.0


def test_model_provenance_uses_cat_and_reference_owners() -> None:
    """Use the reference owner's real span and source-dependent decay method."""
    model = torch.nn.Linear(2, 1)
    owner = object.__new__(_reference.ReferenceOptimiser)
    owner.model = model
    owner.spans = (
        _reference._ParameterSpan("weight", model.weight, 0, 2),
        _reference._ParameterSpan("bias", model.bias, 2, 3),
    )
    owner.rule = "sgd"
    owner.optimizer = SimpleNamespace(weight_decay_scope="active_only", weight_decay_mode="coupled")
    owner.training = SimpleNamespace(learning_rate=0.1)
    owner.optimizer_options = SimpleNamespace(learning_rate=0.1)
    owner.weight_decay = 0.2
    owner.decay_membership = (True, True)
    record = _reference._model_reference_provenance(model, owner)
    assert record["groups"][0]["members"] == ["weight", "bias"]
    assert record["groups"][0]["exact_decay"] == 0.2
    assert record["groups"][0]["estimated_decay"] == 0.0


@pytest.mark.parametrize("missing", ["model", "update_owner"])
def test_model_provenance_rejects_missing_or_inconsistent_owner(
                                                            missing: str,
                                                            monkeypatch: pytest.MonkeyPatch,
                                                            tmp_path: Path,
                                                            ) -> None:
    """Reject missing model or executing update owner before training begins."""
    result = tmp_path / "result"
    result.mkdir()
    resolved = result / "resolved.toml"
    resolved.write_text('schema_version = "1.1"\n[use_case]\nprotocol_id = "test_protocol"\n', encoding="utf-8")
    status = initial_ordinary_status()
    config = SimpleNamespace(
                            raw={},
                            source_config=Path("configs/test-suite/linear_mnist/baseline_torch/experiment.toml"),
                            experiment=SimpleNamespace(seed=0, device="cuda"),
                            use_case=SimpleNamespace(name="linear_mnist", protocol_id="mnist_linear"),
                            data=SimpleNamespace(subset=None, batch_size=256),
                            training=SimpleNamespace(max_steps=1, epochs=1, learning_rate=0.01),
                                cat=None,
                            )
    workload = SimpleNamespace(metadata={}, train_loader=[object()] * 235, cat_step=None)
    if missing == "update_owner":
        workload.model = torch.nn.Linear(784, 10)
    metadata = OrdinaryTerminalMetadata(
                                        status=status,
                                        seed=0,
                                        device="cuda",
                                        provenance={"resolved_toml_sha256": "0" * 64},
                                        )
    training_called = []
    monkeypatch.setattr(runner, "_verify_worker_resolved_input", lambda *_args: status)
    monkeypatch.setattr(runner, "load_toml", lambda *_args: {})
    monkeypatch.setattr(runner, "validate_resolved_config", lambda *_args, **_kwargs: config)
    monkeypatch.setattr(runner, "_load_bindings", lambda *_args: {})
    monkeypatch.setattr(runner, "_ordinary_terminal_metadata", lambda *_args: metadata)
    monkeypatch.setattr(runner, "_preflight_lowrank_memory_fit", lambda *_args: None)
    monkeypatch.setattr(runner, "_preflight_native_cuda_runtime", lambda *_args: None)
    monkeypatch.setattr(runner, "_ordinary_recorder_factory", lambda *_args: None)
    monkeypatch.setattr(runner, "_build_workload", lambda *_args, **_kwargs: workload)
    monkeypatch.setattr(runner, "_ordinary_event_capacity", lambda *_args: 1)
    monkeypatch.setattr(runner, "_training_batches", lambda *_args: ())
    monkeypatch.setattr(runner, "_close_workload_data_loaders", lambda *_args: None)
    monkeypatch.setattr(_reference, "seed_process", lambda *_args: None)
    monkeypatch.setattr(training, "_planned_optimizer_steps", lambda *_args: 1)
    monkeypatch.setattr(training, "run_training", lambda **_kwargs: training_called.append(True))

    class Recorder:
        """Host-only recorder boundary for runner setup."""

        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

    monkeypatch.setattr(measurements, "UnifiedMeasurements", Recorder)
    with pytest.raises(Exception, match="(?i)(model|owner|provenance)"):
        runner.run_worker(resolved_toml=resolved, result_dir=result, evidence_mode="canonical",
                          source_config=config.source_config)
    assert training_called == []


def test_worker_writes_model_provenance(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Persist actual model evidence through the ordinary worker output boundary."""
    result = tmp_path / "result"
    result.mkdir()
    resolved = result / "resolved.toml"
    resolved.write_text('schema_version = "1.1"\n', encoding="utf-8")
    status = initial_ordinary_status()
    config = SimpleNamespace(
                            raw={},
                            source_config=Path("configs/test-suite/linear_mnist/baseline_torch/experiment.toml"),
                            experiment=SimpleNamespace(seed=0, device="cuda"),
                            use_case=SimpleNamespace(name="linear_mnist", protocol_id="mnist_linear"),
                            data=SimpleNamespace(subset=None, batch_size=256),
                            training=SimpleNamespace(max_steps=1, epochs=1, learning_rate=0.01),
                            cat=None,
                            optimizer=SimpleNamespace(
                                                    rule="momentum",
                                                    momentum=0.9,
                                                    learning_rate=0.01,
                                                    weight_decay=0.0,
                                                    weight_decay_mode="none",
                                                    weight_decay_scope="none",
                                                    ),
                            )
    model = MNISTLinear()
    optimiser, model_provenance = _pinned_linear_owner(model)

    def apply_update(*_args: object, **_kwargs: object) -> None:
        """Expose the executing optimiser."""
        optimiser.step()

    workload = SimpleNamespace(
                                model=model,
                                metadata={},
                                train_loader=[object()] * 235,
                                cat_step=None,
                                cat_step_for_batch=None,
                                apply_update=apply_update,
                                optimiser=optimiser,
                                _model_provenance=model_provenance,
                                )
    metadata = OrdinaryTerminalMetadata(
                                        status=status,
                                        seed=0,
                                        device="cuda",
                                        provenance={"resolved_toml_sha256": "0" * 64},
                                        )
    monkeypatch.setattr(runner, "_verify_worker_resolved_input", lambda *_args: status)
    monkeypatch.setattr(runner, "load_toml", lambda *_args: {})
    monkeypatch.setattr(runner, "validate_resolved_config", lambda *_args, **_kwargs: config)
    monkeypatch.setattr(runner, "_load_bindings", lambda *_args: {})
    monkeypatch.setattr(runner, "_ordinary_terminal_metadata", lambda *_args: metadata)
    monkeypatch.setattr(runner, "_preflight_lowrank_memory_fit", lambda *_args: None)
    monkeypatch.setattr(runner, "_preflight_native_cuda_runtime", lambda *_args: None)
    monkeypatch.setattr(runner, "_ordinary_recorder_factory", lambda *_args: None)
    monkeypatch.setattr(runner, "_build_workload", lambda *_args, **_kwargs: workload)
    monkeypatch.setattr(runner, "_ordinary_event_capacity", lambda *_args: 1)
    monkeypatch.setattr(runner, "_training_batches", lambda *_args: ())
    monkeypatch.setattr(runner, "_close_workload_data_loaders", lambda *_args: None)
    monkeypatch.setattr(_reference, "seed_process", lambda *_args: None)
    monkeypatch.setattr(training, "_planned_optimizer_steps", lambda *_args: 1)

    class Recorder:
        """Keep the worker's measurement boundary host-only."""

        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

    def finalise_training(**kwargs: object) -> None:
        """Publish the worker's terminal metadata through the real output writer."""
        _write_minimal_ordinary_rows(result)
        finalize_ordinary_completed_result(
                                            result,
                                            metadata=kwargs["terminal_metadata"],
                                            required_artifacts=("resolved.toml",),
                                            completed_global_step=0,
                                            )

    monkeypatch.setattr(measurements, "UnifiedMeasurements", Recorder)
    monkeypatch.setattr(training, "run_training", finalise_training)
    runner.run_worker(resolved_toml=resolved, result_dir=result, evidence_mode="canonical",
                      source_config=config.source_config)
    provenance = json.loads((result / "provenance.json").read_text(encoding="utf-8"))
    assert "model" in provenance
    assert set(provenance["model"]) == {"class", "dimensions", "parameters", "groups"}
    assert provenance["model"]["dimensions"]
    assert provenance["model"]["parameters"]
    assert provenance["model"]["groups"]
    assert all("aliases" in parameter for parameter in provenance["model"]["parameters"])
    model_record = json.dumps(provenance["model"])
    assert "MNISTLinear" in model_record
    assert "linear.weight" in model_record
    assert "linear.bias" in model_record


def test_provenance_reuse_preserves_model_record(tmp_path: Path) -> None:
    """Verify reuse accepts and preserves an emitted model record and identity."""
    from experiments.outputs import sha256_file, verify_ordinary_reusable_or_block
    from tests.experiments.test_outputs import _finalized_recorder

    _finalized_recorder(
        tmp_path,
        {"validation_accuracy": 0.5},
        workload=SimpleNamespace(model=MNISTLinear()),
        protocol_id="mnist_linear",
        steps=1,
    )
    resolved = tmp_path / "resolved.toml"
    digest = sha256_file(resolved)
    model = {"class": "Linear", "parameters": [{"name": "weight"}]}
    identity = {"python_sources_sha256": "a" * 64}
    provenance_path = tmp_path / "provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    provenance["execution_identity"] = identity
    provenance["model"] = model
    provenance_path.write_text(json.dumps(provenance), encoding="utf-8")
    before = (tmp_path / "provenance.json").read_bytes()
    assert verify_ordinary_reusable_or_block(
        tmp_path, expected_digest=digest, expected_execution_identity=identity,
        required_artifacts=("resolved.toml", "status.json", "provenance.json"),
    ) == tmp_path
    assert (tmp_path / "provenance.json").read_bytes() == before
    assert json.loads(before)["model"] == model


@pytest.mark.parametrize("missing_flops", [False, True])
def test_heldout_consumer_preserves_model_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing_flops: bool,
) -> None:
    """Read the producer index and snapshot with the real identity checks."""
    from experiments.config import load_and_validate_config
    import math
    import tomllib
    import shutil
    from experiments import outputs
    from experiments.errors import EvidenceIntegrityError
    from experiments.outputs import sha256_file, verify_ordinary_reusable_or_block
    from experiments.workloads import mnist

    source = Path("configs/test-suite/heldout_linear_mnist/producer/experiment.toml")
    producer_config = load_and_validate_config(source)
    result = tmp_path / "producer"
    result.mkdir()
    resolved = result / "resolved.toml"
    raw_paths = [f"MNIST/raw/{name}" for name in ("train-images-idx3-ubyte", "train-labels-idx1-ubyte",
                 "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte")]
    for relative in raw_paths:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(relative.encode())
    raw_digests = {path: sha256_file(tmp_path / path) for path in raw_paths}
    (tmp_path / "MNIST/provenance.json").write_text(json.dumps({"dataset": "mnist", "downloaded_file_digests": raw_digests}), encoding="utf-8")
    paths = raw_paths + ["MNIST/provenance.json"]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"format_version": "cat_prepared_data_v1", "datasets": [{"name": "mnist", "revision": "torchvision-mnist-test", "relative_paths": paths, "sha256": {path: sha256_file(tmp_path / path) for path in paths}}]}), encoding="utf-8")
    repo = Path(__file__).resolve().parents[2]
    text = source.read_text(encoding="utf-8")
    text = text.replace('prepared_manifest = "data/manifest.json"', f'prepared_manifest = "{manifest.relative_to(repo).as_posix()}"')
    text = text.replace('root = "data"', f'root = "{tmp_path.relative_to(repo).as_posix()}"')
    resolved.write_text(text, encoding="utf-8")
    digest = sha256_file(resolved)
    extensions = tmp_path / "empty_extensions"
    extensions.mkdir()
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(extensions))
    monkeypatch.setattr(outputs, "_collect_gpu_runtime_context", lambda: {"availability": "unavailable"})
    identity = outputs.collect_ordinary_execution_identity(repo_root=repo, config=tomllib.loads(text))
    assert not list(extensions.rglob("cat_lowrank_native.identity.json"))
    assert all(isinstance(identity[field], str) and len(identity[field]) == 64 for field in
               ("native_binary_sha256", "native_manifest_sha256", "native_build_identity_digest"))
    assert identity["prepared_data_manifest_sha256"] == sha256_file(manifest)
    assert identity["gpu_runtime_context"]["availability"] == "unavailable"
    result_path = result.relative_to(repo).as_posix()
    from cat.flops import StepFlops
    from experiments.training import CANONICAL_SECTION_IDS

    class HostEvent:
        """Record deterministic host ticks for the recorder's timing boundary."""

        counter = 0

        def record(self) -> None:
            """Record a host tick."""
            self.tick = HostEvent.counter
            HostEvent.counter += 1

    def elapsed(start: HostEvent, end: HostEvent) -> float:
        """Return the elapsed host ticks as milliseconds."""
        return float(end.tick - start.tick)

    def flops(**_kwargs: object) -> StepFlops:
        """Return complete independently reconciled per-section facts."""
        operations = {f"test_{section}": 1 for section in CANONICAL_SECTION_IDS}
        return StepFlops(
            operation_flops=operations,
            operation_sections={name: section for name, section in zip(operations, CANONICAL_SECTION_IDS)},
            section_flops={section: 1 for section in CANONICAL_SECTION_IDS},
            step_flops=len(CANONICAL_SECTION_IDS), physical_norm_flops=0,
        )

    model_object = MNISTLinear()
    writer = mnist._heldout_snapshot_writer(producer_config, model_object)
    model = {"class": "MNISTLinear", "parameters": [{"name": "linear.weight"}]}
    metadata = OrdinaryTerminalMetadata(
        status=initial_ordinary_status(), seed=0, device="cuda",
        provenance={"resolved_toml_sha256": digest, "source_config": source.as_posix(),
                    "seed": 0, "model": model, "execution_identity": identity, "result_path": result_path,
                    "downloaded_file_digests": raw_digests,
                    "vision_raw_data_identity": {"dataset": "MNIST", "manifest_sha256": sha256_file(manifest),
                                                 "raw_sha256": dict(raw_digests)}},
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *args, **kwargs: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda *args, **kwargs: 0)
    recorder = measurements.UnifiedMeasurements(
        result, event_capacity=2350, config=producer_config,
        workload=SimpleNamespace(model=model_object, step_flops=flops),
        event_factory=HostEvent, synchronizer=lambda: None, elapsed_ms=elapsed,
        hardware_name="host fixture",
    )
    recorder.begin_trajectory()
    snapshot_steps = {235: 1, 470: 2, 1175: 5, 2115: 9, 2350: 10}
    for step in range(2350):
        recorder.begin_step(step)
        for section in CANONICAL_SECTION_IDS:
            recorder.begin_section(section, step)
            recorder.end_section(section, step, outcome="completed")
        recorder.end_step(step, outcome="completed")
        recorder.record_completed_work(step=step, examples=1)
        if not (missing_flops and step == 0):
            recorder.record_calculated_step_flops(step=step, examples=1, runtime=None)
        if step + 1 in snapshot_steps:
            epoch = snapshot_steps[step + 1]
            entry = writer(result_dir=result, global_step=step + 1, epoch=epoch,
                           resolved_toml_sha256=digest, cumulative_training_wall_time_seconds=float(epoch))
            recorder.record_snapshot_completion(
                entry, completed_global_step=step + 1, checkpoint_id=f"epoch_{epoch}",
                cumulative_training_wall_time_seconds=float(epoch),
                checkpoint_artifact_completion_elapsed_seconds=0.01, runtime=None,
            )
    recorder.end_trajectory(outcome="completed")
    recorder.finalize(terminal_metadata=metadata, terminal_metrics={"validation_accuracy": 0.75})
    index = result / "snapshots" / "index.json"
    provenance_path = result / "provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    status = json.loads((result / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "completed"
    assert status["completed_global_step"] == 2349
    summary = json.loads((result / "summary.json").read_text(encoding="utf-8"))
    assert summary["checks"]["flops"]["state"] == ("error" if missing_flops else "ok")
    assert summary["completed_training_steps"] == 2350
    assert summary["checks"]["quality"]["state"] == "ok"
    assert summary["checks"]["gpu_time"]["state"] == "ok"
    for check in ("quality", "wall_time", "gpu_time"):
        assert summary["checks"][check]["state"] == "ok"
        assert summary["checks"][check]["errors"] == []
    rows = [json.loads(line) for line in (result / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2350 and rows[1]["step_flops"] == len(CANONICAL_SECTION_IDS)
    assert [row["global_step"] for row in rows] == list(range(2350))
    assert all(row["step_flops"] == len(CANONICAL_SECTION_IDS) for row in rows[1:])
    assert all(row["step_gpu_ms"] == 14.0 for row in rows)
    synthetic_total = sum(row["step_gpu_ms"] for row in rows)
    assert synthetic_total == 32900.0
    assert summary["training_gpu_time_ms"] == synthetic_total
    assert summary["step_gpu_ms"]["total"] == synthetic_total
    assert summary["step_gpu_ms"]["count"] == 2350
    wall_time = summary["training_wall_time_seconds"]
    assert math.isfinite(wall_time) and wall_time > 0
    metrics = [json.loads(line) for line in (result / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    terminal_rows = [row for row in metrics if row.get("row_type") == "checkpoint"
                     and row.get("completed_global_step") == 2350]
    assert len(terminal_rows) == 1
    terminal = terminal_rows[0]
    assert terminal["validation_accuracy"] == 0.75
    assert terminal["cumulative_training_wall_time_seconds_at_checkpoint"] == 10.0
    assert terminal["cumulative_training_gpu_time_ms_at_checkpoint"] == synthetic_total
    if missing_flops:
        assert summary["checks"]["flops"]["errors"] == [{
            "code": "missing_flop_evidence", "global_step": 0, "field": "step_flops",
            "expected": "complete FLOP facts", "observed": None,
            "message": "confirmed step has no FLOP provider evidence",
        }]
        assert rows[0]["step_flops"] is None
        assert summary["flops"]["training_flops"] is None
    else:
        assert summary["checks"]["flops"]["errors"] == []
        assert rows[0]["step_flops"] == len(CANONICAL_SECTION_IDS)
        assert summary["flops"]["training_flops"] == 2350 * len(CANONICAL_SECTION_IDS)
    assert provenance["heldout_snapshot_index"]["sha256"] == sha256_file(index)
    entries = json.loads(index.read_text(encoding="utf-8"))["snapshots"]
    assert [entry["snapshot_epoch"] for entry in entries] == [1, 2, 5, 9, 10]
    assert [entry["completed_global_step"] for entry in entries] == [235, 470, 1175, 2115, 2350]
    for entry in entries:
        snapshot_path = result / entry["path"]
        assert snapshot_path.stat().st_size == entry["byte_length"]
        assert sha256_file(snapshot_path) == entry["sha256"]
    paths = ("resolved.toml", "status.json", "provenance.json", "summary.json", "steps.jsonl", "metrics.jsonl", "snapshots/index.json", *(entry["path"] for entry in entries))
    required = runner._ordinary_required_artifacts_for_config(producer_config)
    assert "snapshots/" in required and set(paths).issubset(required)
    before = {path: (result / path).read_bytes() for path in paths}
    fresh_identity = outputs.collect_ordinary_execution_identity(repo_root=repo, config=tomllib.loads(text))
    assert fresh_identity == identity
    assert verify_ordinary_reusable_or_block(
        result, expected_digest=digest, expected_execution_identity=fresh_identity,
        required_artifacts=required, expected_result_path=result_path,
    ) == result
    assert json.loads((result / "summary.json").read_text(encoding="utf-8")) == summary
    metrics_after_reuse = [json.loads(line) for line in
                           (result / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row for row in metrics_after_reuse if row.get("row_type") == "checkpoint"
            and row.get("completed_global_step") == 2350] == [terminal]
    for field, value in (("prepared_data_manifest_sha256", "0" * 64),
                         ("native_binary_sha256", "0" * 64)):
        altered_identity = {**fresh_identity, field: value}
        with pytest.raises(outputs.ExistingResultError, match="identity mismatch"):
            verify_ordinary_reusable_or_block(
                result, expected_digest=digest, expected_execution_identity=altered_identity,
                required_artifacts=required, expected_result_path=result_path,
            )
        assert {path: (result / path).read_bytes() for path in paths} == before
    with pytest.raises(outputs.ExistingResultError, match="result_path"):
        verify_ordinary_reusable_or_block(
            result, expected_digest=digest, expected_execution_identity=fresh_identity,
            required_artifacts=required, expected_result_path=result_path + "_other",
        )
    outputs.validate_heldout_producer_snapshots(
        result, config=producer_config, provenance=provenance, resolved_digest=digest, completed_global_step=2349,
    )
    copied_result = tmp_path / "corrupted_producer"
    shutil.copytree(result, copied_result)
    (copied_result / entries[0]["path"]).write_bytes(b"corrupted snapshot")
    with pytest.raises(EvidenceIntegrityError, match="heldout snapshot mismatch"):
        outputs.validate_heldout_producer_snapshots(
            copied_result, config=producer_config, provenance=provenance,
            resolved_digest=digest, completed_global_step=2349,
        )
    assert {path: (result / path).read_bytes() for path in paths} == before
    producer_status, producer_provenance, _, producer_digest = runner.heldout_producer_evidence(
        index, sha256_file(index),
    )
    assert producer_status.completed_global_step == 2349
    assert producer_provenance == provenance
    assert producer_digest == digest
    config = SimpleNamespace(experiment=SimpleNamespace(seed=0),
                             diagnostic=SimpleNamespace(heldout_gradient=SimpleNamespace(snapshot_epoch=1)))
    binding = {"path": index.relative_to(tmp_path).as_posix(), "sha256": sha256_file(index),
               "producer_resolved_toml_sha256": digest}
    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)
    snapshot = runner._heldout_snapshot_binding(config, {"producer_snapshot_index": binding})
    with pytest.raises(Exception, match="heldout snapshot mismatch"):
        runner._heldout_snapshot_binding(config, {"producer_snapshot_index": {**binding, "sha256": "0" * 64}})
    load = torch.load

    def load_on_host(path: Path, *, map_location: str, weights_only: bool) -> object:
        """Read the actual snapshot on host while checking the CUDA request."""
        assert map_location == "cuda"
        return load(path, map_location="cpu", weights_only=weights_only)

    monkeypatch.setattr(torch, "load", load_on_host)
    evidence = mnist._load_and_verify_producer(config, snapshot, index, binding["sha256"])
    assert evidence["provenance"]["model"] == model
    assert evidence["provenance"]["resolved_toml_sha256"] == digest
    assert evidence["snapshot_entry"]["snapshot_epoch"] == 1
    for name, parameter in model_object.state_dict().items():
        assert torch.equal(evidence["snapshot"]["model_state_dict"][name], parameter)
    assert json.loads((result / "summary.json").read_text(encoding="utf-8")) == summary
    metrics_after_consumer = [json.loads(line) for line in
                              (result / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row for row in metrics_after_consumer if row.get("row_type") == "checkpoint"
            and row.get("completed_global_step") == 2350] == [terminal]
    assert {path: (result / path).read_bytes() for path in paths} == before


def test_teacher_binding_preserves_model_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bind a completed teacher through the real parent integrity boundary."""
    from experiments.outputs import load_ordinary_status, sha256_file
    from tests.experiments.test_cifar_teacher_epoch_checkpoints import _publish_one_epoch_teacher

    model = {"class": "CIFAR10ResNet34", "parameters": [{"name": "conv1.weight"}]}
    _, _, result = _publish_one_epoch_teacher(monkeypatch, tmp_path, lambda: torch.nn.Linear(1, 1), model)
    assert load_ordinary_status(result).state == "completed"
    before = (result / "provenance.json").read_bytes()
    provenance = json.loads(before)
    final = provenance["teacher_final_snapshot"]
    rows = json.loads((result / "snapshots/index.json").read_bytes())["snapshots"]
    assert len(rows) == 1
    assert rows[0]["path"] == final["path"] and rows[0]["sha256"] == final["sha256"]
    snapshot = result / final["path"]
    digest = sha256_file(result / "resolved.toml")
    assert sha256_file(snapshot) == final["sha256"]
    assert digest == final["producer_resolved_toml_sha256"] == provenance["resolved_toml_sha256"]
    binding = {"path": snapshot.relative_to(tmp_path).as_posix(), "sha256": final["sha256"],
               "producer_resolved_toml_sha256": digest}
    document = {"protocol": {"card_id": "cifar10_kd", "objective": "knowledge_distillation"}}
    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)
    bound = runner._bind_prerequisite_artifacts(document, {"teacher_snapshot": binding})
    assert bound["protocol"]["teacher_path"] == binding["path"]
    assert bound["protocol"]["teacher_sha256"] == binding["sha256"]
    assert (result / "provenance.json").read_bytes() == before
    assert json.loads(before)["model"] == model


def test_teacher_loader_accepts_model_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check the real teacher evidence reader with host-only model boundaries."""
    from experiments.workloads import cifar10
    from tests.experiments.test_cifar_teacher_epoch_checkpoints import _publish_one_epoch_teacher

    class HostTeacher(torch.nn.Linear):
        """Keep the teacher construction and transfer boundaries on the host."""

        def __init__(self) -> None:
            super().__init__(2, 1)

        def cuda(self) -> "HostTeacher":
            return self

    model = {"class": "CIFAR10ResNet34", "parameters": [{"name": "conv1.weight"}]}
    producer, workload, result = _publish_one_epoch_teacher(monkeypatch, tmp_path, HostTeacher, model)
    state = workload.model.state_dict()
    before = (result / "provenance.json").read_bytes()
    provenance = json.loads(before)
    final = provenance["teacher_final_snapshot"]
    snapshot = result / final["path"]
    config = SimpleNamespace(protocol=SimpleNamespace(values={
            "teacher_path": str(snapshot), "teacher_sha256": final["sha256"],
    }), experiment=SimpleNamespace(seed=0), source_config="test-suite/experiment.toml")
    assert producer.experiment.seed == 0
    teacher = cifar10._load_verified_teacher(config)
    assert not teacher.training
    assert all(not parameter.requires_grad for parameter in teacher.parameters())
    for name, value in teacher.state_dict().items():
        torch.testing.assert_close(value, state[name], rtol=0, atol=0)
    assert (result / "provenance.json").read_bytes() == before
    assert json.loads(before)["model"] == model


@pytest.mark.parametrize(
                        "protocol,kind,allowed",
                        [
                            ("heldout_linear_mnist", "producer", True),
                            ("mnist_linear", "producer", False),
                            ("cifar10_kd", "teacher_prerequisite", True),
                            ("cifar10_loss_sampling", "teacher_prerequisite", False),
                            ("synthetic_binary_vqc120", "full_exact", False),
                            ("student_mnist49", "baseline_cpp", False),
                            ("movielens_dlrm", "baseline_cpp", False),
                            ("bert_glue_full", "baseline_cpp", False),
                            ("bert_glue_houlsby_peft", "baseline_cpp", False),
                            ("federated_cifar10_resnet18", "baseline_cpp", False),
                            ("twomoons_vqc252", "baseline_cpp", False),
                            ("quantum_vqc_vine_252", "baseline_cpp", False),
                            ("synthetic_binary_vqc120", "baseline_cpp", False),
                            ("synthetic_gradient_variance", "baseline_cpp", False),
                            ("synthetic_gradient_quadratic", "baseline_cpp", False),
                            ("synthetic_gradient_toeplitz", "baseline_cpp", False),
                            ("synthetic_heavy_tail_copula", "baseline_cpp", False),
                            ("vine_d8_synthetic", "baseline_cpp", False),
                        ],
                        )
def test_route_contract_matrix(protocol: str, kind: str, allowed: bool) -> None:
    """Check control ownership at the real protocol-control validation boundary."""
    if allowed:
        _validate_protocol_control_pair(protocol, {"kind": kind})
    else:
        with pytest.raises(ConfigError, match="unsupported protocol-control pair"):
            _validate_protocol_control_pair(protocol, {"kind": kind})


def test_embedding_recommender_has_no_ordinary_workload_builder() -> None:
    """Reject the parser-supported protocol that has no ordinary builder."""
    config = SimpleNamespace(use_case=SimpleNamespace(name="embedding_recommender", protocol_id="embedding_recommender"))
    with pytest.raises(ConfigError, match="unsupported executable workload"):
        runner._build_workload(config)


@pytest.mark.parametrize(
    "condition",
    [condition for condition in ALLOWED_CONDITIONS
     if condition[0] != "embedding_recommender"],
)
def test_allowed_cat_condition_configs(condition: tuple[str, str, str, str]) -> None:
    """Validate each listed ordinary selector, closure and compute tuple."""
    from copy import deepcopy
    from experiments.config import load_and_validate_config, validate_resolved_config

    protocol, unit, closure, compute = condition
    family = {"mnist_linear": "linear_mnist", "twomoons_vqc252": "quantum_vqc",
              "synthetic_gradient_variance": "synthetic_gradient"}.get(protocol, protocol)
    non_gaussian = {"vine_d8_synthetic", "synthetic_heavy_tail_copula",
                    "quantum_vqc_vine_252", "student_mnist49"}
    prefix = "configs/test-suite/non_gaussian" if protocol in non_gaussian else "configs/test-suite"
    path = f"{prefix}/{family}/reference_condition/experiment.toml"
    config = load_and_validate_config(path)
    raw = deepcopy(config.raw)
    cat = raw["CAT"]
    cat["selector"]["unit"] = unit
    cat["closure"] = closure
    cat["compute_level"] = compute
    if protocol == "moe_wikitext2":
        if unit == "expert":
            cat["selector"]["name"] = "random_sparse_architectural"
            cat["selector"]["schedule"] = "global"
            if closure == "parameter":
                cat["active_ratio"] = 0.5
        else:
            cat["selector"].pop("schedule", None)
    resolved = validate_resolved_config(raw, source_config=path)
    assert (resolved.use_case.protocol_id, resolved.cat.selector["unit"],
            resolved.cat.closure, resolved.cat.compute_level) == condition


@pytest.mark.parametrize(
    "family,compute",
    [(family, compute)
     for family in ("linear_mnist", "mnist_mlp", "mnist_convnet",
                    "fashion_linear", "fashion_mlp", "fashion_convnet",
                    "cifar10_resnet18", "transformer_wikitext2", "moe_wikitext2")
     for compute in (("dense", "tensor", "cpp_kernel")
                     if family in ("linear_mnist", "fashion_linear", "transformer_wikitext2")
                     else ("tensor", "cpp_kernel"))],
)
def test_actual_builder_compute_config(family: str, compute: str) -> None:
    """Check that each actual-builder compute case has a valid source config."""
    from experiments.config import load_and_validate_config

    ratio = "0p5" if family == "moe_wikitext2" else "0p1"
    path = f"configs/paper-suite/{family}/cat_ar{ratio}_lre_random_gradient_{compute}/seed0/experiment.toml"
    config = load_and_validate_config(path)
    assert config.cat is not None and config.cat.compute_level == compute


@pytest.mark.parametrize("route", ("baseline_torch", "baseline_cpp", "reference_condition"))
def test_cifar_kd_builder_config_accepts_bound_teacher(route: str, tmp_path: Path) -> None:
    """Validate the explicit teacher identity used at the mocked loading boundary."""
    from copy import deepcopy
    from experiments.config import load_and_validate_config, validate_resolved_config

    path = f"configs/test-suite/cifar10_kd/{route}/experiment.toml"
    config = load_and_validate_config(path)
    raw = deepcopy(config.raw)
    raw["protocol"]["teacher_path"] = str(tmp_path / "teacher.pt")
    raw["protocol"]["teacher_sha256"] = "0" * 64
    resolved = validate_resolved_config(raw, source_config=path)
    assert resolved.protocol.values["teacher_path"] == str(tmp_path / "teacher.pt")
    assert resolved.protocol.values["teacher_sha256"] == "0" * 64


@pytest.mark.parametrize(
    "family,condition",
    [("student_mnist49", "baseline_full_exact"),
     ("federated_cifar10_resnet18", "baseline_torch"),
     ("movielens_dlrm", "baseline_full_update"),
     ("synthetic_gradient_variance", "full_exact_sgd"),
     ("synthetic_gradient_quadratic", "full_exact_sgd"),
     ("synthetic_gradient_toeplitz", "full_exact_sgd"),
     ("synthetic_heavy_tail_copula", "baseline_full_exact"),
     ("vine_d8_synthetic", "baseline_full_exact")],
)
@pytest.mark.parametrize("control", ("baseline_torch", "full_exact"))
def test_actual_builder_control_config(family: str, condition: str, control: str) -> None:
    """Validate both declared direct-update control routes before GPU setup."""
    from copy import deepcopy
    from experiments.config import load_and_validate_config, validate_resolved_config

    path = f"configs/paper-suite/{family}/{condition}/seed0/experiment.toml"
    config = load_and_validate_config(path)
    raw = deepcopy(config.raw)
    raw["control"]["kind"] = control
    resolved = validate_resolved_config(raw, source_config=path)
    assert resolved.control.kind == control


@pytest.mark.parametrize(
    "protocol,name,output_dim",
    [
        ("twomoons_vqc252", "quantum_vqc", 1),
        ("quantum_vqc_vine_252", "quantum_vqc_vine_252", 2),
    ],
)
def test_vqc252_builder_rejects_baseline_torch(
    protocol: str, name: str, output_dim: int,
) -> None:
    """Check the builder restriction after the generic control validator."""
    from cat.common import CATConfigurationError
    from experiments.workloads.quantum import _require_vqc252_config

    config = SimpleNamespace(
        use_case=SimpleNamespace(protocol_id=protocol, name=name),
        quantum=SimpleNamespace(
            backend="vqc252_statevector_shots",
            shots_per_expectation=1000,
            parameter_shift=True,
        ),
        data=SimpleNamespace(dataset="TwoMoonsVQC252"),
        model=SimpleNamespace(
            name="vqc_252", hidden_dims=(), activation="quantum_circuit",
            bias=False, input_dim=2, output_dim=output_dim,
        ),
        training=SimpleNamespace(
            loss="sampled_binary_cross_entropy", update_rule="sgd",
            learning_rate=0.01, weight_decay=0.0, grad_clip_norm=0.0,
            precision=SimpleNamespace(policy="fp32"), allow_tf32=False,
        ),
        optimizer=SimpleNamespace(
            grad_clip_scope="none", weight_decay_mode="none", weight_decay_scope="none",
        ),
        cat=None,
        control=SimpleNamespace(kind="baseline_torch"),
    )
    _validate_protocol_control_pair(protocol, {"kind": "baseline_torch"})
    with pytest.raises(CATConfigurationError, match="requires control.kind='full_exact'"):
        _require_vqc252_config(config)


@pytest.mark.cuda
@pytest.mark.parametrize(
    "case",
    ["heldout-linear-producer"] + [
        f"{family}-{route}"
        for family in ("linear_mnist", "mnist_mlp", "mnist_convnet",
                       "fashion_linear", "fashion_mlp", "fashion_convnet")
        for route in ("baseline_torch", "baseline_cpp", "reference_condition")
    ] + [
        f"{family}-cat_{compute}"
        for family in ("linear_mnist", "mnist_mlp", "mnist_convnet",
                       "fashion_linear", "fashion_mlp", "fashion_convnet",
                       "cifar10_resnet18", "transformer_wikitext2", "moe_wikitext2")
        for compute in (("dense", "tensor", "cpp_kernel")
                        if family in ("linear_mnist", "fashion_linear", "transformer_wikitext2")
                        else ("tensor", "cpp_kernel"))
    ] + [
        f"{family}-{route}"
        for family in ("synthetic_gradient_variance", "synthetic_gradient_quadratic",
                       "synthetic_gradient_toeplitz", "synthetic_heavy_tail_copula",
                       "vine_d8_synthetic")
        for route in ("baseline_torch", "full_exact", "cat")
    ] + [
        f"{family}-{route}"
        for family in ("quantum_vqc", "quantum_vqc_vine_252", "synthetic_binary_vqc120")
        for route in ("reference", "cat")
    ] + [
        f"{family}-{route}"
        for family in ("cifar10_resnet18", "cifar10_loss_sampling")
        for route in ("baseline_torch", "baseline_cpp", "reference_condition")
    ] + [
        "cifar10_kd-teacher_prerequisite",
        "cifar10_kd-baseline_torch",
        "cifar10_kd-baseline_cpp",
        "cifar10_kd-reference_condition",
        "student_mnist49-full_exact",
        "student_mnist49-baseline_torch",
        "student_mnist49-cat",
        "movielens_dlrm-baseline_torch",
        "movielens_dlrm-full_exact",
        "movielens_dlrm-cat",
        "federated_cifar10_resnet18-full_exact",
        "federated_cifar10_resnet18-baseline_torch",
        "federated_cifar10_resnet18-cat",
    ] + [
        f"{family}-{route}"
        for family in ("transformer_wikitext2", "moe_wikitext2")
        for route in ("baseline_torch", "baseline_cpp", "reference_condition")
    ] + [
        f"{family}-{route}"
        for family in ("bert_glue_full", "bert_glue_houlsby_peft")
        for route in ("baseline_torch", "cat")
    ],
)
def test_actual_builder_model_provenance_cuda(
                                            case: str,
                                            monkeypatch: pytest.MonkeyPatch,
                                            tmp_path: Path,
                                            ) -> None:
    """Inspect the real held-out producer closure and worker provenance."""
    from experiments.config import load_and_validate_config
    from experiments.workloads import mnist

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required for the actual builder test")
    if case.startswith("student_mnist49-"):
        from copy import deepcopy
        from experiments.config import validate_resolved_config

        route = case.rsplit("-", 1)[1]
        condition = ("cat_ar0p1_zero_random_sparse_architectural_linear_row_gradient_cpp"
                     if route == "cat" else "baseline_full_exact")
        path = f"configs/paper-suite/student_mnist49/{condition}/seed0/experiment.toml"
        config = load_and_validate_config(path)
        if route == "baseline_torch":
            raw = deepcopy(config.raw)
            raw["control"]["kind"] = "baseline_torch"
            config = validate_resolved_config(raw, source_config=path)
        batch = (torch.zeros((256, 1, 28, 28)), torch.zeros(256, dtype=torch.int64))
        from tests.experiments.test_vision_loaded_data_identity import VerifiedTestLoader
        train = VerifiedTestLoader([batch])
        monkeypatch.setattr(mnist, "build_student_mnist49_data", lambda _config: (train, [batch]))
        workload = runner._build_workload(config)
        assert workload.metadata["vision_raw_data_identity"] is train.vision_raw_data_identity
        record = workload._model_provenance
        bound = inspect.getclosurevars(workload.apply_update).nonlocals
        if route == "cat":
            owner = workload.cat_step._optimiser
            assert [row["name"] for row in record["parameters"]] == [span.name for span in owner.parameter_records]
            assert all(span.parameter is dict(workload.model.named_parameters())[span.name]
                       for span in owner.parameter_records)
        else:
            assert bound["model"] is workload.model
            assert [row["name"] for row in record["parameters"]] == [
                entry.name for entry in bound["geometry"].entries if entry.requires_grad
            ]
            assert record["groups"][0]["learning_rate"] == bound["config"].training.learning_rate
        return
    if case.startswith("federated_cifar10_resnet18-"):
        from copy import deepcopy
        from experiments.config import validate_resolved_config
        from experiments.workloads import federated

        route = case.rsplit("-", 1)[1]
        condition = "reference_condition" if route == "cat" else None
        path = (
            f"configs/test-suite/federated_cifar10_resnet18/{condition}/experiment.toml"
            if condition else
            "configs/paper-suite/federated_cifar10_resnet18/baseline_torch/seed0/experiment.toml"
        )
        config = load_and_validate_config(path)
        if route == "baseline_torch":
            raw = deepcopy(config.raw)
            raw["control"]["kind"] = "baseline_torch"
            config = validate_resolved_config(raw, source_config=path)

        class Loader:
            """Represent a complete federated data epoch without data workers."""

            steps_per_epoch = 392
            barrier_steps = (32, 64, 96, 98)
            physical_barriers = (128, 256, 384, 392)
            vision_raw_data_identity = {"dataset": "CIFAR10", "fixture": True}
            client_ids = tuple(tuple(range(3969)) for _ in range(4))

            def __len__(self) -> int:
                return self.steps_per_epoch

        monkeypatch.setattr(federated, "_build_federated_data", lambda _config: (Loader(), []))
        workload = runner._build_workload(config)
        coordinator = inspect.getclosurevars(workload.bind_recorder).nonlocals["coordinator"]
        record = workload._model_provenance
        if route == "cat":
            live = workload.cat_step._optimiser
            assert coordinator.runtime is workload.cat_step
            client_owners = {
                key: getattr(step, "optimiser", getattr(step, "_optimiser"))
                for key, step in coordinator.shadow_steps.items()
            }

            def names(owner) -> list[str]:
                return [span.name for span in owner.parameter_records]
        else:
            live = coordinator.optimiser
            assert inspect.getclosurevars(workload.apply_update).nonlocals["optimiser"] is live
            client_owners = coordinator.shadow_optimisers

            def names(owner) -> list[str]:
                return [span.name for span in owner.spans]
            assert [row["name"] for row in record["shadow_owner"]["parameters"]] == names(coordinator.shadow_optimiser)
            assert coordinator.shadow_optimiser.model is coordinator.shadow_model
        assert [row["name"] for row in record["parameters"]] == names(live)
        assert set(client_owners) == {0, 1, 2, 3}
        assert set(record["client_owners"]) == {"0", "1", "2", "3"}
        for client_id, owner in client_owners.items():
            if route != "cat":
                assert owner.model is coordinator.shadow_models[client_id]
            else:
                assert all(span.parameter is dict(coordinator.shadow_models[client_id].named_parameters())[span.name]
                           for span in owner.parameter_records)
            assert [row["name"] for row in record["client_owners"][str(client_id)]["parameters"]] == names(owner)
        return
    if case.startswith(("bert_glue_full-", "bert_glue_houlsby_peft-")):
        from experiments.workloads import glue

        family, route = case.rsplit("-", 1)
        condition = "sst2_baseline_torch" if route == "baseline_torch" else "sst2_cat_ar0p1_zero_random_gradient_tensor"
        path = f"configs/paper-suite/{family}/{condition}/seed0/experiment.toml"
        config = load_and_validate_config(path)
        batch = {"input_ids": torch.zeros((1, 2), dtype=torch.int64),
                 "attention_mask": torch.ones((1, 2), dtype=torch.int64),
                 "labels": torch.zeros(1, dtype=torch.int64)}
        monkeypatch.setattr(glue, "build_glue_data", lambda _config: ([batch], [batch]))
        monkeypatch.setattr(glue, "_glue_checkpoint_dir", lambda _config: None)
        workload = runner._build_workload(config)
        record = workload._model_provenance
        if route == "cat":
            owner = workload.cat_step._optimiser
            spans = owner.parameter_records
        else:
            owner = inspect.getclosurevars(workload.apply_update).nonlocals["optimizer"]
            named = dict(workload.model.named_parameters())
            assert {id(parameter) for group in owner.param_groups for parameter in group["params"]} == {
                id(parameter) for parameter in named.values() if parameter.requires_grad
            }
            assert [row["name"] for row in record["parameters"]] == [
                name for name, parameter in named.items() if parameter.requires_grad
            ]
            return
        assert [row["name"] for row in record["parameters"]] == [span.name for span in spans]
        assert all(span.parameter.requires_grad for span in spans)
        assert all(span.parameter is dict(workload.model.named_parameters())[span.name] for span in spans)
        return
    if case.startswith(("transformer_wikitext2-", "moe_wikitext2-")):
        from experiments.workloads import wikitext2

        family, route = case.rsplit("-", 1)
        if route.startswith("cat_"):
            compute = route.removeprefix("cat_")
            ratio = "0p5" if family == "moe_wikitext2" else "0p1"
            path = f"configs/paper-suite/{family}/cat_ar{ratio}_lre_random_gradient_{compute}/seed0/experiment.toml"
        else:
            path = f"configs/test-suite/{family}/{route}/experiment.toml"
        config = load_and_validate_config(path)
        batch = (torch.zeros((1, 2), dtype=torch.int64), torch.zeros((1, 2), dtype=torch.int64))
        monkeypatch.setattr(wikitext2, "build_wikitext2_data", lambda _config: ([batch], [batch]))
        workload = runner._build_workload(config)
        record = workload._model_provenance
        bound = inspect.getclosurevars(workload.apply_update).nonlocals
        if route == "reference_condition" or route.startswith("cat_"):
            owner = workload.cat_step._optimiser
            spans = owner.parameter_records
        elif route == "baseline_cpp":
            owner = bound["state"]["native_control"].optimizer_applier
            spans = owner.parameter_records
        else:
            owner = bound["optimizer"]
            spans = bound["optimizer_spans"]
            assert isinstance(owner, torch.optim.Optimizer)
            assert tuple(row["name"] for row in record["parameters"]) == owner.cat_parameter_names
            assert {id(p) for group in owner.param_groups for p in group["params"]} == {
                id(span.parameter) for span in spans
            }
        assert [row["name"] for row in record["parameters"]] == [span.name for span in spans]
        assert all(span.parameter is dict(workload.model.named_parameters())[span.name] for span in spans)
        return
    if case.startswith("movielens_dlrm-"):
        from copy import deepcopy
        from experiments.config import validate_resolved_config
        from experiments.workloads import movielens

        route = case.rsplit("-", 1)[1]
        path = (
            "configs/test-suite/movielens_dlrm/reference_condition/experiment.toml"
            if route == "cat" else
            "configs/paper-suite/movielens_dlrm/baseline_full_update/seed0/experiment.toml"
        )
        config = load_and_validate_config(path)
        if route != "cat" and config.control.kind != route:
            raw = deepcopy(config.raw)
            raw["control"]["kind"] = route
            config = validate_resolved_config(raw, source_config=path)

        class Loader(list):
            """Keep the real builder's dataset boundary inside this process."""

            dataset = SimpleNamespace(provenance=SimpleNamespace(
                data_protocol_id="fixture", u1_base_sha256="a", u1_test_sha256="b",
                train_source_rows=80_000, validation_source_rows=20_000,
                train_positive_count=44_140, validation_positive_count=11_235,
            ))

        batch = (torch.zeros(256, dtype=torch.int64), torch.zeros(256, dtype=torch.int64),
                 torch.zeros(256, dtype=torch.float32))
        monkeypatch.setattr(movielens, "build_movielens_data",
                            lambda _config, **_kwargs: (Loader([batch]), Loader([batch])))
        workload = runner._build_workload(config)
        record = workload._model_provenance
        if route == "cat":
            owner = workload.cat_step._optimiser
            assert [row["name"] for row in record["parameters"]] == [
                span.name for span in owner.parameter_records
            ]
        else:
            assert workload.model is not None
            assert workload._geometry is not None
            assert record["groups"][0]["rule"] == "sgd"
        return
    if case.startswith("cifar10_"):
        from copy import deepcopy
        from experiments.config import validate_resolved_config
        from experiments.workloads import cifar10

        family, route = case.rsplit("-", 1)
        if route.startswith("cat_"):
            compute = route.removeprefix("cat_")
            path = f"configs/paper-suite/{family}/cat_ar0p1_lre_random_gradient_{compute}/seed0/experiment.toml"
        elif route == "teacher_prerequisite":
            path = "configs/paper-suite/cifar10_kd/teacher_prerequisite/seed0/experiment.toml"
        else:
            path = f"configs/test-suite/{family}/{route}/experiment.toml"
        config = load_and_validate_config(path)
        if family == "cifar10_kd" and route != "teacher_prerequisite":
            raw = deepcopy(config.raw)
            raw["protocol"]["teacher_path"] = str(tmp_path / "teacher.pt")
            raw["protocol"]["teacher_sha256"] = "0" * 64
            config = validate_resolved_config(raw, source_config=path)
        batch = (
            torch.zeros((int(config.data.batch_size), 3, 32, 32), dtype=torch.float32),
            torch.zeros(int(config.data.batch_size), dtype=torch.int64),
        )
        from tests.experiments.test_vision_loaded_data_identity import VerifiedTestLoader
        train = VerifiedTestLoader([batch])
        monkeypatch.setattr(cifar10, "build_cifar10_data", lambda *_args, **_kwargs: (train, [batch]))
        if family == "cifar10_kd" and route != "teacher_prerequisite":
            monkeypatch.setattr(cifar10, "_load_verified_teacher",
                                lambda _config: cifar10.CIFAR10ResNet34().cuda().eval())
        if family == "cifar10_loss_sampling":
            sampler = SimpleNamespace(policy="loss_prioritised", draws_per_epoch=50_000,
                                      example_count=50_000,
                                      setup_record={"policy": "loss_prioritised"}, root_seed=0,
                                      epoch_count=1)
            monkeypatch.setattr(cifar10, "_build_cuda_sampling_data", lambda _config: (train, [batch], sampler))
        workload = runner._build_workload(config)
        record = workload._model_provenance
        bound = inspect.getclosurevars(workload.apply_update).nonlocals
        if route == "reference_condition" or route.startswith("cat_"):
            owner = workload.cat_step._optimiser
            spans = owner.parameter_records
        elif route == "baseline_cpp":
            owner = bound["state"]["native_control"].optimizer_applier
            spans = owner.parameter_records
        elif family != "cifar10_resnet18":
            owner = bound["optimizer"]
            assert owner.model is workload.model
            spans = owner.spans
        else:
            owner = None
            assert bound["model"] is workload.model
            assert bound["geometry"] is not None
        if owner is not None:
            assert [item["name"] for item in record["parameters"]] == [span.name for span in spans]
            assert all(span.parameter is dict(workload.model.named_parameters())[span.name] for span in spans)
        else:
            assert record["groups"][0]["rule"] == "sgd"
        return
    if case.startswith(("quantum_vqc-", "quantum_vqc_vine_252-", "synthetic_binary_vqc120-")):
        family, route = case.rsplit("-", 1)
        condition = {
            "quantum_vqc": ("baseline_full_parameter_shift",
                            "cat_ar0p1_zero_random_sparse_architectural_quantum_parameter_gradient_dense"),
            "quantum_vqc_vine_252": (
                "baseline_full_parameter_shift",
                "cat_ar0p1_zero_random_sparse_architectural_vqc_vine_window_gradient_dense"),
            "synthetic_binary_vqc120": ("full_parameter_shift",
                                        "cat_ar0p1_zero_random_sparse_architectural_gradient_dense"),
        }[family][route == "cat"]
        config = load_and_validate_config(
            f"configs/paper-suite/{family}/{condition}/seed0/experiment.toml"
        )
        workload = runner._build_workload(config)
        record = workload._model_provenance
        assert record["dimensions"]
        assert record["class"] == type(workload.model).__qualname__
        if route == "cat":
            owner = workload.cat_step._optimiser
            spans = owner.parameter_records
        else:
            assert workload.cat_step is None
            owner = inspect.getclosurevars(workload.apply_update).nonlocals["optimiser"]
            assert owner.model is workload.model
            spans = owner.spans
        assert [item["name"] for item in record["parameters"]] == [span.name for span in spans]
        assert [item["shape"] for item in record["parameters"]] == [list(span.parameter.shape) for span in spans]
        return
    if case.startswith(("synthetic_", "vine_d8_")):
        from copy import deepcopy
        from experiments.config import validate_resolved_config

        family, route = case.rsplit("-", 1)
        condition = {
            "synthetic_gradient_variance": ("full_exact_sgd", "zero"),
            "synthetic_gradient_quadratic": ("full_exact_sgd", "zero"),
            "synthetic_gradient_toeplitz": ("full_exact_sgd", "zero"),
            "synthetic_heavy_tail_copula": (
                "baseline_full_exact", "cat_ar0p5_zero_random_flat_parameter_none_dense"),
            "vine_d8_synthetic": (
                "baseline_full_exact", "cat_ac4_zero_random_sparse_architectural_vine_d8_window_none_dense"),
        }[family][route == "cat"]
        path = f"configs/paper-suite/{family}/{condition}/seed0/experiment.toml"
        config = load_and_validate_config(path)
        if route != "cat" and config.control.kind != route:
            raw = deepcopy(config.raw)
            raw["control"]["kind"] = route
            config = validate_resolved_config(raw, source_config=path)
        workload = runner._build_workload(config)
        record = workload._model_provenance
        model = workload.model
        parameter_name = "weight" if family == "vine_d8_synthetic" else "theta"
        parameter = getattr(model, parameter_name)
        assert record["class"] == type(model).__qualname__
        assert record["parameters"][0]["name"] == parameter_name
        assert record["parameters"][0]["shape"] == list(parameter.shape)
        assert record["dimensions"]
        if route == "cat":
            owner = workload.cat_step._optimiser
            assert owner.parameter_records[0].parameter is parameter
            assert record["groups"][0]["rule"] == owner._typed_optimizer_options.rule
        else:
            assert workload.cat_step is None
            bound = inspect.getclosurevars(workload.apply_update).nonlocals
            assert bound["model"] is model
            assert record["groups"][0]["learning_rate"] == bound["learning_rate"]
            assert record["groups"][0]["rule"] == "sgd"
        return
    if case != "heldout-linear-producer":
        from experiments.workloads import fashion_mnist

        family, route = case.rsplit("-", 1)
        if route.startswith("cat_"):
            compute = route.removeprefix("cat_")
            path = f"configs/paper-suite/{family}/cat_ar0p1_lre_random_gradient_{compute}/seed0/experiment.toml"
        else:
            path = f"configs/test-suite/{family}/{route}/experiment.toml"
        config = load_and_validate_config(path)
        batch = (
            torch.zeros((int(config.data.batch_size), 1, 28, 28), dtype=torch.float32),
            torch.zeros(int(config.data.batch_size), dtype=torch.int64),
        )
        from tests.experiments.test_vision_loaded_data_identity import VerifiedTestLoader
        train = VerifiedTestLoader([batch])
        if family.startswith("fashion_"):
            monkeypatch.setattr(fashion_mnist, "build_fashion_mnist_data", lambda _config: (train, [batch]))
        else:
            monkeypatch.setattr(mnist, "build_mnist_data", lambda _config: (train, [batch]))
        workload = runner._build_workload(config)
        assert workload.metadata["vision_raw_data_identity"] is train.vision_raw_data_identity
        record = workload._model_provenance
        assert record["class"] == type(workload.model).__qualname__
        named = dict(workload.model.named_parameters())
        parameters = record["parameters"]
        assert [item["name"] for item in parameters] == [name for name, value in named.items() if value.requires_grad]
        assert all(item["shape"] == list(named[item["name"]].shape) for item in parameters)
        if route == "reference_condition" or route.startswith("cat_"):
            owner = workload.cat_step._optimiser
        elif route == "baseline_cpp":
            owner = workload.native_control.optimizer_applier
        else:
            bound = inspect.getclosurevars(workload.apply_update).nonlocals
            owner = None
            assert bound["optimiser"] is workload.optimiser
            assert isinstance(workload.optimiser, torch.optim.SGD)
        if owner is not None:
            assert [(span.name, span.flat_start, span.flat_stop) for span in owner.parameter_records] == [
                (item["name"], item["offset_start"], item["offset_end"]) for item in parameters
            ]
            assert all(span.parameter is named[span.name] for span in owner.parameter_records)
            assert all(group["rule"] == owner._typed_optimizer_options.rule for group in record["groups"])
        else:
            assert record["groups"][0]["rule"] == config.optimizer.rule
        return
    config = load_and_validate_config("configs/test-suite/heldout_linear_mnist/producer/experiment.toml")
    from dataclasses import replace
    from tests.experiments.test_vision_loaded_data_identity import _prepared
    data_root = tmp_path / "mnist_data"
    data_root.mkdir()
    identity = _prepared(data_root, "MNIST")
    config = replace(config, data=replace(config.data, root=str(data_root),
                                           prepared_manifest=str(data_root / "manifest.json"),
                                           num_workers=0, pin_memory=False))
    workload = mnist.build_mnist_workload(config)
    assert workload.metadata["vision_raw_data_identity"] == identity
    assert isinstance(workload.model, mnist.MNISTLinear)
    assert workload.snapshot_after_steps == {235: 1, 470: 2, 1175: 5, 2115: 9, 2350: 10}
    assert workload.snapshot_writer is not None
    assert workload.cat_step is None and isinstance(workload.optimiser, torch.optim.SGD)
    assert callable(workload.apply_update) and callable(workload.prepare_optimizer_state)
    assert config.optimizer.rule == "sgd" and config.optimizer.weight_decay == 0.0

    result = tmp_path / "result"
    result.mkdir()
    resolved = result / "resolved.toml"
    resolved.write_text('schema_version = "1.1"\n', encoding="utf-8")
    status = initial_ordinary_status()
    metadata = OrdinaryTerminalMetadata(
                                        status=status,
                                        seed=0,
                                        device="cuda",
                                        provenance={"resolved_toml_sha256": "0" * 64,
                                                    "execution_identity": {"prepared_data_manifest_sha256": identity["manifest_sha256"]}},
                                        )
    captured = {}
    monkeypatch.setattr(runner, "_verify_worker_resolved_input", lambda *_args: status)
    monkeypatch.setattr(runner, "load_toml", lambda *_args: {})
    monkeypatch.setattr(runner, "validate_resolved_config", lambda *_args, **_kwargs: config)
    monkeypatch.setattr(runner, "_load_bindings", lambda *_args: {})
    monkeypatch.setattr(runner, "_ordinary_terminal_metadata", lambda *_args: metadata)
    monkeypatch.setattr(runner, "_preflight_lowrank_memory_fit", lambda *_args: None)
    monkeypatch.setattr(runner, "_preflight_native_cuda_runtime", lambda *_args: None)
    monkeypatch.setattr(runner, "_ordinary_recorder_factory", lambda *_args: None)
    monkeypatch.setattr(runner, "_build_workload", lambda *_args, **_kwargs: workload)
    monkeypatch.setattr(runner, "_ordinary_event_capacity", lambda *_args: 1)
    monkeypatch.setattr(runner, "_training_batches", lambda *_args: ())
    monkeypatch.setattr(runner, "_close_workload_data_loaders", lambda *_args: None)
    monkeypatch.setattr(_reference, "seed_process", lambda *_args: None)
    monkeypatch.setattr(training, "_planned_optimizer_steps", lambda *_args: 2350)

    class Recorder:
        """Keep measurement execution outside the builder inspection."""

        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

    monkeypatch.setattr(measurements, "UnifiedMeasurements", Recorder)
    monkeypatch.setattr(training, "run_training", lambda **kwargs: captured.update(kwargs))
    runner.run_worker(resolved_toml=resolved, result_dir=result, evidence_mode="canonical",
                      source_config=config.source_config)
    assert captured["workload"] is workload
    assert captured["snapshot_after_steps"] == workload.snapshot_after_steps
    record = captured["terminal_metadata"].provenance["model"]
    assert record["groups"]
    assert all(group["exact_decay"] == 0.0 and group["estimated_decay"] == 0.0
               for group in record["groups"])
    text = json.dumps(record)
    assert "MNISTLinear" in text and "linear.weight" in text and "linear.bias" in text
    assert "sgd" in text
