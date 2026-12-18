"""Host checks for the ordinary vision checkpoint horizon."""

from types import SimpleNamespace
from pathlib import Path
import json
import hashlib
import struct
from copy import deepcopy
from uuid import uuid4

import pytest

from experiments.training import _planned_optimizer_steps
from experiments.workloads._reference import planned_steps, resolve_ordinary_event_capacity
from experiments.workloads import cifar10, fashion_mnist, mnist
from experiments import runner


@pytest.mark.parametrize("protocol", [
    "mnist_linear", "mnist_mlp", "mnist_convnet", "fashion_linear",
    "fashion_mlp", "fashion_convnet", "cifar10_resnet18",
])
@pytest.mark.parametrize("maximum", [1, 2, 5, 0])
def test_cat_recorder_factory_receives_boundary_capacity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, maximum: int,
) -> None:
    """Pass CAT capacity into a real host recorder and exercise each event slot."""

    import torch
    from experiments import measurements
    from tests.experiments.test_training_sections import _Event, _record_completed_step

    config = SimpleNamespace(use_case=SimpleNamespace(protocol_id=protocol),
                             training=SimpleNamespace(epochs=3, max_steps=maximum),
                             diagnostic=None, cat=SimpleNamespace())
    steps = maximum or 6
    schedule = {step: f"epoch_{step // 2}" for step in range(2, steps + 1, 2)}
    capacity = resolve_ordinary_event_capacity(config, steps, schedule)
    workload = SimpleNamespace(model=torch.nn.Linear(1, 1), train_loader=range(2),
                               snapshot_after_steps=schedule, _cat_planned_steps=steps,
                               _cat_event_capacity_hint=capacity)
    assert runner._ordinary_event_capacity(config, workload) == capacity
    original = measurements.UnifiedMeasurements
    def host_recorder(*args, **kwargs):
        return original(*args, **kwargs, event_factory=_Event, synchronizer=lambda: None,
                        elapsed_ms=lambda *_: 1.0)
    monkeypatch.setattr(measurements, "UnifiedMeasurements", host_recorder)
    recorder = runner._ordinary_recorder_factory(config, tmp_path)(workload)
    assert recorder.event_capacity == capacity
    recorder.begin_trajectory()
    boundaries = set(schedule) | {steps}
    if steps >= 3:
        boundaries.add(3)
    for step in range(steps):
        _record_completed_step(recorder, step)
        if step + 1 in boundaries:
            recorder._flush_completed_prefix(step + 1, synchronize=False)
    recorder.end_trajectory(outcome="completed")


_SNAPSHOT_ONLY_FIELDS = (
    "checkpoint_id", "snapshot_path", "snapshot_sha256", "snapshot_epoch",
    "completed_optimizer_steps", "name", "step", "epoch", "producer_result",
    "producer_config", "producer_resolved_toml_sha256", "path", "byte_length",
    "sha256", "estimator_state_sha256", "evaluation_role",
    "source_result", "runtime_state_sha256",
)


def _terminal_digest_case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, maximum: int,
                          damage: object = "valid", phase: str = "reuse", fashion: bool = False,
                          sparse: bool = False) -> None:
    """Produce a host result and exercise its actual terminal digest validation."""
    import torch
    from experiments.config import load_toml, resolve_extends, validate_resolved_config
    from experiments.outputs import OrdinaryTerminalMetadata, _state_digest, load_ordinary_status
    from experiments.training import run_training
    from tests.experiments.test_training_sections import _Workload, _recorder
    from tests.experiments.test_vision_loaded_data_identity import _prepared

    family = "fashion_linear" if fashion else "linear_mnist"
    source = Path(f"configs/test-suite/{family}/{'reference_condition' if sparse else 'baseline_torch'}/experiment.toml")
    document = deepcopy(resolve_extends(source, load_toml(source)))
    data_root = tmp_path / "data"
    identity = _prepared(data_root, "FashionMNIST" if fashion else "MNIST")
    document["data"].update(root=data_root.relative_to(runner.REPO_ROOT).as_posix(),
                            prepared_manifest=(data_root / "manifest.json").relative_to(runner.REPO_ROOT).as_posix(),
                            num_workers=0, pin_memory=False,
                            subset={"train_examples": 257, "val_examples": 2,
                                    "selection": "first_after_seeded_shuffle"})
    document["training"].update(max_steps=maximum, validation_max_batches=0)
    config = validate_resolved_config(document, source_config=source)
    result = tmp_path / "result"
    execution = {"test": "host", "prepared_data_manifest_sha256": identity["manifest_sha256"]}
    monkeypatch.setattr(runner, "load_toml", lambda *_: document)
    monkeypatch.setattr(runner, "resolve_extends", lambda *args: args[1])
    monkeypatch.setattr(runner, "_validate_run_output_root", lambda *_: tmp_path)
    monkeypatch.setattr(runner, "_run_result_path", lambda *_, **__: result)
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", lambda **_: execution)
    module = fashion_mnist if fashion else mnist
    monkeypatch.setattr(module, "_evaluate", lambda *_: {"validation_accuracy": 0.5,
                                                          "validation_cross_entropy": 0.5})
    models = []
    calls = []
    boundaries = []
    for name in ("verify_ordinary_reusable_or_block", "_validate_vision_snapshot_index"):
        original = getattr(runner, name)
        def observe(*args, _name=name, _original=original, **kwargs):
            boundaries.append((_name, "entry"))
            try:
                value = _original(*args, **kwargs)
            except BaseException:
                boundaries.append((_name, "failure"))
                raise
            boundaries.append((_name, "return"))
            return value
        monkeypatch.setattr(runner, name, observe)
    metrics_path = result / "metrics.jsonl"
    summary_path = result / "summary.json"
    saved_metrics = []
    def mutate():
        saved_metrics.append(metrics_path.read_bytes())
        rows = [json.loads(line) for line in saved_metrics[-1].splitlines()]
        if sparse and rows:
            if damage in ("missing", "absent"):
                rows[-1].pop("model_state_sha256", None)
            else:
                rows[-1]["model_state_sha256"] = damage
            metrics_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        else:
            summary = json.loads(summary_path.read_text())
            quality = summary["final_quality"]
            if damage in ("missing", "absent"):
                quality.pop("model_state_sha256", None)
            else:
                quality["model_state_sha256"] = damage
            summary_path.write_text(json.dumps(summary))
    def worker(**kwargs):
        calls.append(1)
        workload = _Workload(planned_steps=maximum)
        workload.model = torch.nn.Linear(1, 1, bias=False)
        if fashion:
            workload.train_loader, workload.evaluation_loader = mnist.build_linear_image_data(
                config, dataset_name="FashionMNIST")
            assert config.data.num_workers == 0
            assert workload.train_loader.loader.num_workers == workload.evaluation_loader.num_workers == 0
        else:
            workload.train_loader = range(2)
            workload.evaluation_loader = ()
        previous_update = workload.apply_update
        def update(selection, exact, estimate, *, step):
            with torch.no_grad():
                workload.model.weight.fill_(step + 1)
            return previous_update(selection, exact, estimate, step=step)
        workload.apply_update = update
        workload.evaluator = lambda: {"validation_accuracy": 0.5, "validation_cross_entropy": 0.5}
        if fashion:
            fashion_mnist._with_fashion_mnist_checkpoints(config, workload, name_prefix=config.use_case.protocol_id)
        else:
            mnist._with_mnist_checkpoints(config, workload, name_prefix=config.use_case.protocol_id)
        digest = hashlib.sha256((result / "resolved.toml").read_bytes()).hexdigest()
        metadata = OrdinaryTerminalMetadata(
            status=load_ordinary_status(result), seed=config.experiment.seed, device="cuda",
            provenance={"format_version": "cat_provenance_v1", "resolved_toml_sha256": digest,
                        "source_config": source.as_posix(), "execution_identity": execution,
                        "vision_raw_data_identity": identity,
                        "result_path": result.relative_to(runner.REPO_ROOT).as_posix()})
        recorder = _recorder(result, event_capacity=runner._ordinary_event_capacity(config, workload),
                             workload=workload, config=config)
        if sparse:
            from tests.experiments.test_mnist_digest_publication import _host_activity
            geometry = fashion_mnist._build_fashion_geometry(fashion_mnist.FashionMNISTLinear(), config)
            activity = _host_activity(geometry, active=len(geometry.forced_indices) + len(geometry.candidate_indices) // 2)
            recorder._step_activity.update({step: dict(activity) for step in range(maximum)})
        run_training(workload=workload, batches=list(range(maximum)), recorder=recorder,
                     terminal_metadata=metadata, planned_steps=maximum,
                     snapshot_after_steps=workload.snapshot_after_steps, snapshot_writer=workload.snapshot_writer)
        models.append(_state_digest(workload.model.state_dict()))
        if damage != "valid" and (fashion or damage != "absent") and phase == "fresh":
            mutate()
    monkeypatch.setattr(runner, "launch_fresh_worker", worker)
    try:
        if sparse and maximum > 1 and damage != "valid" and phase == "fresh":
            if damage == "absent":
                assert runner.run_experiment(source, tmp_path) == result
                assert boundaries == [("verify_ordinary_reusable_or_block", "entry"),
                                      ("verify_ordinary_reusable_or_block", "return"),
                                      ("_validate_vision_snapshot_index", "entry"),
                                      ("_validate_vision_snapshot_index", "return")]
            else:
                with pytest.raises(runner.ExistingResultError, match="vision terminal checkpoint metric is invalid"):
                    runner.run_experiment(source, tmp_path)
                assert boundaries == [("verify_ordinary_reusable_or_block", "entry"),
                                      ("verify_ordinary_reusable_or_block", "return"),
                                      ("_validate_vision_snapshot_index", "entry"),
                                      ("_validate_vision_snapshot_index", "failure")]
            assert calls == [1]
            return
        if (damage != "valid" and (fashion or damage != "absent")
                and phase == "fresh" and not (fashion and sparse)):
            message = "vision final model digest is missing or invalid" if fashion else "MNIST final model digest is missing or invalid"
            with pytest.raises(runner.ExistingResultError, match=message):
                runner.run_experiment(source, tmp_path)
            assert boundaries == [("verify_ordinary_reusable_or_block", "entry"),
                                  ("verify_ordinary_reusable_or_block", "failure")]
            assert calls == [1]
            return
        assert runner.run_experiment(source, tmp_path) == result
        rows = [json.loads(line) for line in metrics_path.read_text().splitlines()]
        assert json.loads(summary_path.read_text())["final_quality"]["model_state_sha256"] == models[0]
        assert (result / "snapshots" / "index.json").exists() is (maximum == 2)
        first_boundaries = list(boundaries)
        assert first_boundaries == [("verify_ordinary_reusable_or_block", "entry"),
                                    ("verify_ordinary_reusable_or_block", "return"),
                                    ("_validate_vision_snapshot_index", "entry"),
                                    ("_validate_vision_snapshot_index", "return")]
        if damage != "valid" and (fashion or damage != "absent"):
            mutate()
        saved = {p.relative_to(result): p.read_bytes() for p in result.rglob("*") if p.is_file()}
        if sparse and maximum > 1 and damage not in {"valid", "absent"}:
            with pytest.raises(runner.ExistingResultError, match="vision terminal checkpoint metric is invalid"):
                runner.run_experiment(source, tmp_path)
            assert boundaries == first_boundaries + [("verify_ordinary_reusable_or_block", "entry"),
                                                      ("verify_ordinary_reusable_or_block", "return"),
                                                      ("_validate_vision_snapshot_index", "entry"),
                                                      ("_validate_vision_snapshot_index", "failure")]
        elif (damage != "valid" and (fashion or damage != "absent")
              and not (sparse and damage == "absent") and not (fashion and sparse)):
            message = "vision final model digest is missing or invalid" if fashion else "MNIST final model digest is missing or invalid"
            with pytest.raises(runner.ExistingResultError, match=message):
                runner.run_experiment(source, tmp_path)
            expected = [("verify_ordinary_reusable_or_block", "entry"),
                        ("verify_ordinary_reusable_or_block", "failure")]
            assert boundaries == first_boundaries + expected
        else:
            assert runner.run_experiment(source, tmp_path) == result
            assert boundaries == first_boundaries * 2
        assert calls == [1]
        assert saved == {p.relative_to(result): p.read_bytes() for p in result.rglob("*") if p.is_file()}
    finally:
        if saved_metrics:
            metrics_path.write_bytes(saved_metrics[0])
            assert metrics_path.read_bytes() == saved_metrics[0]


@pytest.mark.parametrize("maximum", [1, 2])
def test_terminal_model_digest_fresh_reuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, maximum: int) -> None:
    """Accept a real live digest with no completed epoch and with a saved epoch."""
    _terminal_digest_case(tmp_path, monkeypatch, maximum)


@pytest.mark.parametrize("phase", ["fresh", "reuse"])
@pytest.mark.parametrize("damage", ["missing", "", "abc", "g" * 64, "A" * 64, None, True])
def test_terminal_model_digest_rejects_invalid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                               phase: str, damage: object) -> None:
    """Reject missing and malformed MNIST digests at the earlier verifier."""
    _terminal_digest_case(tmp_path, monkeypatch, 1, damage, phase)


@pytest.mark.parametrize("phase", ["fresh", "reuse"])
@pytest.mark.parametrize("damage", ["absent", "valid", "", "abc", "g" * 64, "A" * 64, None, True])
def test_fashion_terminal_model_digest_optional(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                               phase: str, damage: object) -> None:
    """Require Fashion dense digests at the real generic boundary."""
    _terminal_digest_case(tmp_path, monkeypatch, 1, damage, phase, fashion=True)


@pytest.mark.parametrize("phase", ["fresh", "reuse"])
@pytest.mark.parametrize("damage", ["absent", "valid", "", "abc", "g" * 64, "A" * 64, None, True])
def test_fashion_sparse_terminal_model_digest_optional(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                      phase: str, damage: object) -> None:
    """Keep sparse digests optional while validating each present value."""
    _terminal_digest_case(tmp_path, monkeypatch, 1, damage, phase, fashion=True, sparse=True)


@pytest.mark.parametrize("field", [[], {}, None, 1, True])
def test_vision_quality_rejects_nonstring_error_field(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: object,
) -> None:
    """Reject malformed error fields through the controlled result error."""

    config = SimpleNamespace(
        use_case=SimpleNamespace(protocol_id="fashion_linear"),
        training=SimpleNamespace(epochs=3, max_steps=1),
        data=SimpleNamespace(batch_size=3, subset=SimpleNamespace(train_examples=5)),
    )
    monkeypatch.setattr(runner, "load_ordinary_status", lambda root: SimpleNamespace(
        state="completed", completed_global_step=0))
    terminal = {"row_type": "checkpoint", "completed_global_step": 1,
                "validation_accuracy": 0.7, "validation_cross_entropy": None}
    error = {"code": "bad", "global_step": 0, "field": field, "expected": "finite",
             "observed": {"checkpoint_id": "terminal", "raw": "nan"}, "message": "bad"}
    (tmp_path / "metrics.jsonl").write_text(json.dumps(terminal) + "\n")
    (tmp_path / "summary.json").write_text(json.dumps({"checks": {"quality": {
        "state": "error", "errors": [error]}}}))
    with pytest.raises(runner.ExistingResultError):
        runner._validate_vision_snapshot_index(tmp_path, config=config, resolved_digest="digest")


@pytest.mark.parametrize("value,errors,valid", [
    ("bad", [], False),
    (None, [], False),
    (None, [{"code": "bad", "global_step": None, "field": "loss",
             "expected": "finite", "observed": "unknown", "message": "bad"}], False),
    (None, [{"code": "bad", "global_step": 0, "field": "validation_accuracy",
             "expected": "finite", "observed": {"checkpoint_id": "terminal", "raw": "nan"},
             "message": "bad"}], False),
    (0.7, [{"code": "bad", "global_step": 0, "field": "validation_accuracy",
            "expected": "finite", "observed": {"checkpoint_id": "terminal", "raw": "nan"},
            "message": "bad"}], False),
])
def test_vision_quality_error_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: object, errors: list[dict], valid: bool,
) -> None:
    """Validate terminal quality without assigning ambiguous saved errors."""

    config = SimpleNamespace(
        use_case=SimpleNamespace(protocol_id="fashion_linear"),
        training=SimpleNamespace(epochs=3, max_steps=1),
        data=SimpleNamespace(batch_size=3, subset=SimpleNamespace(train_examples=5)),
    )
    monkeypatch.setattr(runner, "load_ordinary_status", lambda root: SimpleNamespace(
        state="completed", completed_global_step=0))
    terminal = {"completed_global_step": 1, "validation_accuracy": 0.7,
                "validation_cross_entropy": value}
    if value == 0.7:
        terminal["validation_accuracy"] = value
        terminal["validation_cross_entropy"] = 0.5
    (tmp_path / "metrics.jsonl").write_text("")
    (tmp_path / "summary.json").write_text(json.dumps({"final_quality": terminal, "checks": {"quality": {
        "state": "error" if errors else "ok", "errors": errors}}}))
    if valid:
        runner._validate_vision_snapshot_index(tmp_path, config=config, resolved_digest="digest")
    else:
        with pytest.raises(runner.ExistingResultError):
            runner._validate_vision_snapshot_index(tmp_path, config=config, resolved_digest="digest")


_QUALITY_DAMAGE = {
    "field_list": ([], {"checkpoint_id": "epoch_1"}, False),
    "field_object": ({}, {"checkpoint_id": "epoch_1"}, False),
    "unknown_same": ("validation_cross_entropy", {"checkpoint_id": ["unknown"]}, False),
    "unknown_other": ("validation_accuracy", {"checkpoint_id": {"unknown": 1}}, False),
    "unknown_string_same": ("validation_cross_entropy", {"checkpoint_id": "unknown"}, False),
    "unknown_string_other": ("checkpoint_validation_accuracy", {"checkpoint_id": "unknown"}, False),
    "generic_unknown": ("unrecognised_quality", {"checkpoint_id": "unknown"}, False),
    "known_other": ("validation_cross_entropy", {"checkpoint_id": "epoch_2"}, False),
}
for _name, _identity in (("null", None), ("number", 3), ("boolean", True),
                         ("empty", ""), ("object", {}), ("list", [])):
    _QUALITY_DAMAGE[f"{_name}_same"] = ("validation_cross_entropy", {"checkpoint_id": _identity}, False)
    _QUALITY_DAMAGE[f"{_name}_other"] = ("validation_accuracy", {"checkpoint_id": _identity}, False)
_QUALITY_DAMAGE["missing_same"] = ("validation_cross_entropy", {}, False)
_QUALITY_DAMAGE["missing_other"] = ("validation_accuracy", {}, False)
for _name, _field in (("null", None), ("number", 3), ("boolean", True)):
    _QUALITY_DAMAGE[f"field_{_name}"] = (_field, {"checkpoint_id": "terminal"}, False)


@pytest.fixture(scope="module")
def cifar_prepared_identity(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict]:
    """Create shared prepared CIFAR identity bytes without a device or loader."""
    from tests.experiments.test_cifar_loaded_data_identity import _prepared_cifar

    root = runner.REPO_ROOT / "temp" / "tests" / "pytest_tmp_path" / f"cifar_identity_{uuid4().hex}"
    root.mkdir(parents=True)
    return root, _prepared_cifar(root, type("CifarFixture", (), {}))


@pytest.mark.parametrize("family,maximum,field,phase", [
    ("linear_mnist", maximum, field, phase)
    for maximum in (1, 2, 5, 0)
    for field, phase in [(None, None)] + [
        (field, phase) for field in _SNAPSHOT_ONLY_FIELDS for phase in ("fresh", "reuse")
        if maximum >= 2
    ]
] + [
    (family, maximum, None, None)
    for family in ("mnist_mlp", "mnist_convnet", "fashion_linear", "fashion_mlp",
                   "fashion_convnet", "cifar10_resnet18")
    for maximum in (1, 2, 5, 0)
 ] + [
    (family, maximum, "quality_error", "quality_error")
    for family in ("linear_mnist", "mnist_mlp", "mnist_convnet", "fashion_linear",
                   "fashion_mlp", "fashion_convnet", "cifar10_resnet18")
    for maximum in (1, 2, 5, 0)
 ] + [
    ("linear_mnist", 5, None, phase)
    for phase in ("accuracy_checkpoint", "accuracy_terminal", "accuracy_both")
 ] + [
    ("linear_mnist", 5, damage, phase)
    for damage in ("damage_bytes", "forged_empty_index", "wrong_producer", "duplicate_row",
                   "missing_row", "reordered_rows", "extra_idless_row",
                   "escape_snapshots", "escape_index", "escape_indexed",
                   "escape_unlisted", "escape_root", "lexical_traversal")
    for phase in ("fresh", "reuse")
 ] + [
    ("linear_mnist", 5, f"quality_{row}_{case}", phase)
    for row in ("checkpoint", "terminal")
    for case in _QUALITY_DAMAGE
    for phase in ("fresh", "reuse")
 ] + [
    ("linear_mnist", 5, f"matrix_{row}_{metric}_{case}", phase)
    for row in ("checkpoint", "terminal")
    for metric in ("accuracy", "crossentropy")
    for case in ("missing", "null", "boolean", "string", "nonfinite", "hugepos", "hugeneg",
                 "matchingnull", "matchingfinite", "unrelated", "ambiguous", "mixedcontradiction",
                 "mixednull", "mixedfinite")
    for phase in ("fresh", "reuse")
])
def test_real_fresh_and_reused_vision_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, family: str, maximum: int,
    field: str | None, phase: str | None, request: pytest.FixtureRequest,
) -> None:
    """Verify complete host-produced evidence through both ordinary result paths."""
    originals: dict[Path, bytes] = {}
    try:
        _real_fresh_and_reused_vision_result(tmp_path, monkeypatch, family, maximum, field, phase, originals, request)
    finally:
        monkeypatch.undo()
        for path, content in originals.items():
            path.write_bytes(content)
            assert path.read_bytes() == content


def _real_fresh_and_reused_vision_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, family: str, maximum: int,
    field: str | None, phase: str | None, originals: dict[Path, bytes], request: pytest.FixtureRequest,
) -> None:
    """Exercise the result matrix while preserving test-owned mutated files."""

    import torch
    import builtins
    from experiments import outputs
    from experiments.config import load_toml, resolve_extends, validate_resolved_config
    from experiments.outputs import OrdinaryTerminalMetadata, load_ordinary_status
    from experiments.training import run_training
    from tests.experiments.test_training_sections import _Workload, _recorder
    from tests.experiments.test_vision_loaded_data_identity import _prepared

    source = Path("configs/test-suite") / family / "baseline_torch/experiment.toml"
    document = deepcopy(resolve_extends(source, load_toml(source)))
    document["data"]["subset"] = {
        "train_examples": document["data"]["batch_size"] + 1,
        "val_examples": 2, "selection": "first_after_seeded_shuffle",
    }
    identity = None
    execution = {"test": "host"}
    if family == "cifar10_resnet18":
        data_root, identity = request.getfixturevalue("cifar_prepared_identity")
        document["data"]["root"] = data_root.relative_to(runner.REPO_ROOT).as_posix()
        document["data"]["prepared_manifest"] = (data_root / "manifest.json").relative_to(runner.REPO_ROOT).as_posix()
        execution["prepared_data_manifest_sha256"] = identity["manifest_sha256"]
    else:
        data_root = tmp_path / "data"
        dataset = "FashionMNIST" if family.startswith("fashion_") else "MNIST"
        identity = _prepared(data_root, dataset, train_count=2, test_count=1)
        document["data"]["root"] = data_root.relative_to(runner.REPO_ROOT).as_posix()
        document["data"]["prepared_manifest"] = (data_root / "manifest.json").relative_to(runner.REPO_ROOT).as_posix()
        execution["prepared_data_manifest_sha256"] = identity["manifest_sha256"]
    document["training"].update(max_steps=maximum, validation_max_batches=0)
    config = validate_resolved_config(document, source_config=source)
    steps = maximum or 2 * config.training.epochs
    expected = list(range(2, steps + 1, 2))
    result = tmp_path / "result"
    monkeypatch.setattr(runner, "load_toml", lambda *_: document)
    monkeypatch.setattr(runner, "resolve_extends", lambda *args: args[1])
    monkeypatch.setattr(runner, "_validate_run_output_root", lambda *_: tmp_path)
    monkeypatch.setattr(runner, "_run_result_path", lambda *_, **__: result)
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", lambda **_: execution)
    order = []
    identity_returns = []
    boundary_events = []
    if identity is not None:
        original_identity = runner._verify_ordinary_vision_loaded_identity
        def verify_identity(*args, **kwargs):
            """Forward identity verification and record successful returns."""
            boundary_events.append(("identity", "entry"))
            try:
                value = original_identity(*args, **kwargs)
            except Exception:
                boundary_events.append(("identity", "failure"))
                raise
            identity_returns.append(True)
            boundary_events.append(("identity", "return"))
            return value
        monkeypatch.setattr(runner, "_verify_ordinary_vision_loaded_identity", verify_identity)
    validator_calls = []
    direct_validator = runner._validate_vision_snapshot_index
    for name in ("_preflight_vision_result_containment", "verify_ordinary_reusable_or_block",
                 "_validate_vision_snapshot_index"):
        original = getattr(runner, name)
        def record(*args, _name=name, _original=original, **kwargs):
            order.append(_name)
            if _name == "_validate_vision_snapshot_index" and identity is not None:
                assert len(identity_returns) > len(validator_calls)
                validator_calls.append(True)
            boundary_events.append((_name, "entry"))
            try:
                value = _original(*args, **kwargs)
            except Exception:
                boundary_events.append((_name, "failure"))
                raise
            boundary_events.append((_name, "return"))
            return value
        monkeypatch.setattr(runner, name, record)

    def rejected(start, error, boundary, message, *, direct=False):
        """Check the actual failing boundary and optionally the downstream validator."""
        events = boundary_events[start:]
        assert events[-1] == (boundary, "failure")
        assert message in str(error.value)
        if direct:
            digest = hashlib.sha256((result / "resolved.toml").read_bytes()).hexdigest()
            with pytest.raises(runner.ExistingResultError, match="vision"):
                direct_validator(result, config=config, resolved_digest=digest)

    evaluations = []
    def quality(model, loader, limit):
        value = float(model.weight.detach().item())
        evaluations.append(value)
        if phase in {"negative_checkpoint", "negative_terminal", "negative_both"}:
            terminal = len(evaluations) == 1
            affected = (phase == "negative_both" or
                        (phase == "negative_terminal" and terminal) or
                        (phase == "negative_checkpoint" and not terminal))
            return {"validation_accuracy": -0.1 if affected else 0.5,
                    "validation_cross_entropy": value}
        if phase == "quality_error":
            return {"validation_accuracy": 0.5, "validation_cross_entropy": float("nan")}
        if ((phase in ("accuracy_checkpoint", "accuracy_both") and value < steps)
                or (phase in ("accuracy_terminal", "accuracy_both") and value == steps)):
            return {"validation_accuracy": 1.1, "validation_cross_entropy": value}
        return {"validation_accuracy": value / 10, "validation_cross_entropy": value}

    module = fashion_mnist if family.startswith("fashion_") else (
        cifar10 if family == "cifar10_resnet18" else mnist)
    monkeypatch.setattr(module, "_evaluate", quality)
    def guard_external_reads(target: Path, outside: Path) -> None:
        """Fail if validation reads or hashes a controlled escaped target."""
        original_open = builtins.open
        original_path_open = Path.open
        original_hash = outputs.sha256_file
        def check(path) -> None:
            if isinstance(path, (str, Path)):
                candidate = Path(path)
                if candidate == outside or candidate == target or target in candidate.parents:
                    pytest.fail(f"read or hash of escaped target: {candidate}")
        def open_checked(path, *args, **kwargs):
            check(path)
            return original_open(path, *args, **kwargs)
        def path_open_checked(path, *args, **kwargs):
            check(path)
            return original_path_open(path, *args, **kwargs)
        def hash_checked(path, *args, **kwargs):
            check(path)
            return original_hash(path, *args, **kwargs)
        monkeypatch.setattr(builtins, "open", open_checked)
        monkeypatch.setattr(Path, "open", path_open_checked)
        monkeypatch.setattr(outputs, "sha256_file", hash_checked)
        monkeypatch.setattr(runner, "sha256_file", hash_checked)

    def damage_result() -> None:
        """Damage one result to exercise containment and semantic checks."""
        for path in (result / "metrics.jsonl", result / "summary.json", result / "snapshots" / "index.json"):
            if path.is_file() and path not in originals:
                originals[path] = path.read_bytes()
        snapshot_dir = result / "snapshots"
        if snapshot_dir.is_dir():
            for path in snapshot_dir.glob("*.pt"):
                if path not in originals:
                    originals[path] = path.read_bytes()
        metrics = result / "metrics.jsonl"
        rows = [json.loads(line) for line in metrics.read_text().splitlines()]
        summary_path = result / "summary.json"
        summary = json.loads(summary_path.read_text())
        index_path = result / "snapshots" / "index.json"
        target = metrics
        if field.startswith("matrix_"):
            _, row_name, metric, case = field.split("_")
            row = rows[0] if row_name == "checkpoint" else summary["final_quality"]
            identity = "epoch_1" if row_name == "checkpoint" else "terminal"
            key = ("checkpoint_" if row_name == "checkpoint" else "") + (
                "validation_accuracy" if metric == "accuracy" else "validation_cross_entropy")
            other = "validation_cross_entropy" if metric == "accuracy" else "validation_accuracy"
            raw = {"classification": "nan", "float64_bits": struct.pack(">d", float("nan")).hex()}
            error = {"code": "nonfinite_quality", "global_step": row["completed_global_step"] - 1, "field": key,
                     "expected": "finite", "observed": {"checkpoint_id": identity, "raw": raw},
                     "message": "bad"}
            errors = []
            if case == "missing":
                del row[key]
            elif case in {"mixednull", "mixedfinite"}:
                if case == "mixednull":
                    row[key] = None
                errors = [
                    error,
                    {**error, "field": other, "observed": {"checkpoint_id": "unknown", "raw": "other"}},
                    {**error, "observed": {"checkpoint_id": "unknown", "raw": "ambiguous"}},
                ]
            elif case in {"null", "matchingnull", "unrelated", "ambiguous"}:
                row[key] = None
                if case == "matchingnull":
                    errors = [error]
                elif case == "unrelated":
                    errors = [{**error, "field": other}]
                elif case == "ambiguous":
                    errors = [{**error, "observed": {"checkpoint_id": "unknown", "raw": "bad"}}]
            elif case in {"matchingfinite", "mixedcontradiction"}:
                errors = [error]
                if case == "mixedcontradiction":
                    errors.insert(0, {**error, "observed": {"raw": "unknown"}})
            else:
                row[key] = {"boolean": True, "string": "bad", "nonfinite": float("inf"),
                            "hugepos": 10**400, "hugeneg": -(10**400)}[case]
            if row_name == "checkpoint":
                metrics.write_text("".join(json.dumps(item) + "\n" for item in rows))
            summary["checks"]["quality"] = {"state": "error" if errors else "ok", "errors": errors}
            summary_path.write_text(json.dumps(summary))
            return
        if field.startswith("quality_"):
            _, row_name, case = field.split("_", 2)
            error_field, observed, _ = _QUALITY_DAMAGE[case]
            row = rows[0] if row_name == "checkpoint" else summary["final_quality"]
            key = "checkpoint_validation_cross_entropy" if row_name == "checkpoint" else "validation_cross_entropy"
            row[key] = None
            if row_name == "checkpoint":
                metrics.write_text("".join(json.dumps(item) + "\n" for item in rows))
            summary["checks"]["quality"] = {"state": "error", "errors": [{
                "code": "bad", "global_step": 1, "field": error_field,
                "expected": "finite", "observed": observed, "message": "bad"}]}
            summary_path.write_text(json.dumps(summary))
            return
        if field.startswith("escape_"):
            index = json.loads(index_path.read_text())
            targets = {
                "escape_snapshots": result / "snapshots",
                "escape_index": index_path,
                "escape_indexed": result / index["snapshots"][0]["path"],
                "escape_unlisted": result / "snapshots" / "unlisted.pt",
                "escape_root": result / "summary.json",
            }
            target = targets[field]
            if field == "escape_unlisted":
                assert not target.exists()
                with target.open("xb") as stream:
                    stream.write(b"x")
            original_resolve = runner._vision_resolved_path
            outside = original_resolve(tmp_path / "outside")
            guard_external_reads(target, outside)
            def resolve(path, *args, **kwargs):
                if path == target:
                    return outside
                return original_resolve(path, *args, **kwargs)
            monkeypatch.setattr(runner, "_vision_resolved_path", resolve)
            return
        if field == "lexical_traversal":
            index = json.loads(index_path.read_text())
            index["snapshots"][0]["path"] = "../outside.pt"
            index_path.write_text(json.dumps(index))
            outside = tmp_path / "outside.pt"
            guard_external_reads(outside, outside)
            return
        if field == "damage_bytes":
            index = json.loads(index_path.read_text())
            target = result / index["snapshots"][0]["path"]
            target.write_bytes(target.read_bytes() + b"damage")
            return
        if field in {"snapshot_path", "snapshot_sha256"}:
            key = "path" if field == "snapshot_path" else "sha256"
            rows[0][key] = "forged"
            metrics.write_text("".join(json.dumps(row) + "\n" for row in rows))
            index = json.loads(index_path.read_text())
            index["snapshots"][0][key] = "forged"
            index_path.write_text(json.dumps(index))
            return
        if field in {"forged_empty_index", "wrong_producer"}:
            target = index_path
            index = json.loads(index_path.read_text())
            if field == "forged_empty_index":
                index["snapshots"] = []
            else:
                index["snapshots"][0]["producer_result"] = "forged"
            target.write_text(json.dumps(index))
        else:
            if field == "duplicate_row":
                rows.insert(-1, dict(rows[0]))
            elif field == "missing_row":
                rows.pop(0)
            elif field == "reordered_rows":
                rows[0], rows[1] = rows[1], rows[0]
            elif field == "extra_idless_row":
                rows.insert(-1, {"row_type": "checkpoint", "completed_global_step": 5})
            else:
                summary["final_quality"][field] = "forged"
                summary_path.write_text(json.dumps(summary))
                return
            metrics.write_text("".join(json.dumps(row) + "\n" for row in rows))

    worker_calls = []
    def worker(**kwargs):
        worker_calls.append(1)
        workload = _Workload(planned_steps=steps)
        workload.model = torch.nn.Linear(1, 1, bias=False)
        workload.train_loader = range(2)
        workload.evaluation_loader = ()
        previous_update = workload.apply_update
        def update(selection, exact, estimate, *, step):
            with torch.no_grad():
                workload.model.weight.fill_(step + 1)
            return previous_update(selection, exact, estimate, step=step)
        workload.apply_update = update
        workload.evaluator = lambda: quality(workload.model, None, 0)
        if module is mnist:
            mnist._with_mnist_checkpoints(config, workload, name_prefix=config.use_case.protocol_id)
        elif module is fashion_mnist:
            fashion_mnist._with_fashion_mnist_checkpoints(
                config, workload, name_prefix=config.use_case.protocol_id)
        else:
            cifar10._with_cifar10_checkpoints(config, workload)
        digest = hashlib.sha256((result / "resolved.toml").read_bytes()).hexdigest()
        metadata = OrdinaryTerminalMetadata(
            status=load_ordinary_status(result), seed=config.experiment.seed, device="cuda",
            provenance={"format_version": "cat_provenance_v1", "resolved_toml_sha256": digest,
                        "source_config": source.as_posix(), "execution_identity": execution,
                        **({"vision_raw_data_identity": identity} if identity is not None else {}),
                        "result_path": result.relative_to(runner.REPO_ROOT).as_posix()},
        )
        capacity = runner._ordinary_event_capacity(config, workload)
        assert capacity == resolve_ordinary_event_capacity(config, steps, workload.snapshot_after_steps)
        recorder = _recorder(result, event_capacity=capacity, workload=workload, config=config)
        assert recorder.config is config
        assert recorder.config.use_case.protocol_id == config.use_case.protocol_id
        assert recorder.event_capacity == capacity
        run_training(workload=workload, batches=list(range(steps)),
                     recorder=recorder,
                     terminal_metadata=metadata, planned_steps=steps,
                     snapshot_after_steps=workload.snapshot_after_steps,
                     snapshot_writer=workload.snapshot_writer)
        assert float(workload.model.weight.detach().item()) == steps
        assert workload.model.training
        if phase == "fresh":
            damage_result()

    monkeypatch.setattr(runner, "launch_fresh_worker", worker)
    if field is not None and field.startswith("matrix_"):
        _, _, metric, case = field.split("_")
        valid = case in {"matchingnull", "mixednull"} or (
            metric == "crossentropy" and case in {"hugepos", "hugeneg"})
        if phase == "reuse":
            assert runner.run_experiment(source, tmp_path) == result
            damage_result()
        if valid:
            assert runner.run_experiment(source, tmp_path) == result
            before = (result / "metrics.jsonl").read_bytes(), (result / "summary.json").read_bytes()
            assert runner.run_experiment(source, tmp_path) == result
            assert before == ((result / "metrics.jsonl").read_bytes(), (result / "summary.json").read_bytes())
        else:
            start = len(boundary_events)
            with pytest.raises(runner.ExistingResultError) as error:
                runner.run_experiment(source, tmp_path)
            if case == "nonfinite":
                rejected(start, error, "verify_ordinary_reusable_or_block", "non-finite JSON value", direct=True)
            else:
                rejected(start, error, "_validate_vision_snapshot_index", "vision")
        if case in {"mixednull", "mixedfinite"}:
            assert load_ordinary_status(result).state == "completed"
            assert len(worker_calls) == 1
            errors = json.loads((result / "summary.json").read_text())["checks"]["quality"]["errors"]
            assert errors[0]["observed"]["raw"]["classification"] == "nan"
            assert [error["observed"]["raw"] for error in errors[1:]] == ["other", "ambiguous"]
        expected_order = ["_preflight_vision_result_containment", "verify_ordinary_reusable_or_block",
                          "_validate_vision_snapshot_index"]
        if case == "nonfinite":
            assert order == (expected_order if phase == "reuse" else []) + expected_order[:2]
        else:
            assert order == expected_order * (2 if phase == "reuse" or valid else 1) + (
                expected_order if phase == "reuse" and valid else [])
        return
    if field is not None and field.startswith("quality_") and field != "quality_error":
        valid = _QUALITY_DAMAGE[field.split("_", 2)[2]][2]
        if phase == "reuse":
            assert runner.run_experiment(source, tmp_path) == result
            damage_result()
        if valid:
            assert runner.run_experiment(source, tmp_path) == result
            assert runner.run_experiment(source, tmp_path) == result
        else:
            start = len(boundary_events)
            with pytest.raises(runner.ExistingResultError) as error:
                runner.run_experiment(source, tmp_path)
            rejected(start, error, "_validate_vision_snapshot_index", "vision")
        expected_order = ["_preflight_vision_result_containment", "verify_ordinary_reusable_or_block",
                          "_validate_vision_snapshot_index"]
        assert order == expected_order * (2 if phase == "reuse" or valid else 1) + (
            expected_order if phase == "reuse" and valid else [])
        return
    if phase == "fresh":
        start = len(boundary_events)
        with pytest.raises(runner.ExistingResultError) as error:
            runner.run_experiment(source, tmp_path)
        expected_order = ["_preflight_vision_result_containment", "verify_ordinary_reusable_or_block"]
        ordinary = field in {"damage_bytes", "forged_empty_index", "duplicate_row", "missing_row",
                             "reordered_rows", "extra_idless_row"}
        if not field.startswith("escape_") and field != "lexical_traversal" and not ordinary:
            expected_order.append("_validate_vision_snapshot_index")
        if field.startswith("escape_") or field == "lexical_traversal" or field == "snapshot_path":
            expected_order = expected_order[:1]
            rejected(start, error, "_preflight_vision_result_containment", "vision")
        elif ordinary or field == "snapshot_sha256":
            expected_order = expected_order[:2]
            if field == "snapshot_sha256":
                rejected(start, error, "verify_ordinary_reusable_or_block", "Existing result requires human review")
            else:
                message = ("metrics.jsonl" if field == "reordered_rows"
                           else "checkpoint snapshot identity")
                rejected(start, error, "verify_ordinary_reusable_or_block", message, direct=True)
        else:
            rejected(start, error, "_validate_vision_snapshot_index", "vision")
        assert order == expected_order
        return
    assert runner.run_experiment(source, tmp_path) == result
    if phase in {"negative_checkpoint", "negative_terminal", "negative_both"}:
        assert load_ordinary_status(result).state == "completed"
        paths = [result / name for name in ("status.json", "metrics.jsonl", "summary.json", "provenance.json")]
        before = [path.read_bytes() for path in paths]
        assert runner.run_experiment(source, tmp_path) == result
        assert len(worker_calls) == 1
        assert [path.read_bytes() for path in paths] == before
        assert order == ["_preflight_vision_result_containment", "verify_ordinary_reusable_or_block",
                         "_validate_vision_snapshot_index"] * 2
        rows = [json.loads(line) for line in (result / "metrics.jsonl").read_text().splitlines()]
        checkpoint, = [row for row in rows if row.get("row_type") == "checkpoint"]
        terminal = json.loads((result / "summary.json").read_text())["final_quality"]
        assert checkpoint["completed_global_step"] == terminal["completed_global_step"] == 2
        affected = ({"epoch_1", "terminal"} if phase == "negative_both" else
                    {"epoch_1"} if phase == "negative_checkpoint" else {"terminal"})
        assert checkpoint["checkpoint_validation_accuracy"] == (None if "epoch_1" in affected else 0.5)
        assert terminal["validation_accuracy"] == (None if "terminal" in affected else 0.5)
        assert checkpoint["checkpoint_validation_cross_entropy"] == terminal["validation_cross_entropy"] == 2.0
        check = json.loads((result / "summary.json").read_text())["checks"]["quality"]
        assert check["state"] == "error"
        assert {error["observed"]["checkpoint_id"]: error["observed"]["raw"]
                for error in check["errors"]} == {identity: -0.1 for identity in affected}
        return
    if phase == "reuse":
        damage_result()
        start = len(boundary_events)
        with pytest.raises(runner.ExistingResultError) as error:
            runner.run_experiment(source, tmp_path)
        expected_order = ["_preflight_vision_result_containment", "verify_ordinary_reusable_or_block",
                          "_validate_vision_snapshot_index"]
        if field.startswith("escape_") or field == "lexical_traversal" or field == "snapshot_path":
            second_order = expected_order[:1]
            rejected(start, error, "_preflight_vision_result_containment", "vision")
        elif field in {"damage_bytes", "forged_empty_index", "duplicate_row", "missing_row",
                       "reordered_rows", "extra_idless_row", "snapshot_sha256"}:
            second_order = expected_order[:2]
            rejected(start, error, "verify_ordinary_reusable_or_block", "Existing result requires human review", direct=field != "snapshot_sha256")
        else:
            second_order = expected_order
            rejected(start, error, "_validate_vision_snapshot_index", "vision")
        assert order == expected_order + second_order
        return
    assert runner.run_experiment(source, tmp_path) == result
    assert order == ["_preflight_vision_result_containment", "verify_ordinary_reusable_or_block",
                     "_validate_vision_snapshot_index"] * 2
    if identity is not None:
        assert len(identity_returns) == len(validator_calls) == 2
    assert load_ordinary_status(result).state == "completed"
    rows = [json.loads(line) for line in (result / "metrics.jsonl").read_text().splitlines()]
    final_quality = json.loads((result / "summary.json").read_text())["final_quality"]
    checkpoints = [row for row in rows if row.get("checkpoint_id")]
    assert [row["completed_global_step"] for row in checkpoints] == expected
    if phase in ("accuracy_checkpoint", "accuracy_terminal", "accuracy_both"):
        affected = ({"epoch_1", "epoch_2"} if phase != "accuracy_terminal" else set())
        if phase != "accuracy_checkpoint":
            affected.add("terminal")
        assert [row["checkpoint_validation_accuracy"] for row in checkpoints] == [
            None if row["checkpoint_id"] in affected else row["completed_global_step"] / 10
            for row in checkpoints]
        assert final_quality["validation_accuracy"] == (None if "terminal" in affected else steps / 10)
        check = json.loads((result / "summary.json").read_text())["checks"]["quality"]
        assert check["state"] == "error"
        assert {error["observed"]["checkpoint_id"] for error in check["errors"]} == affected
        assert all(error["observed"]["raw"] == 1.1 for error in check["errors"])
    elif phase == "quality_error":
        assert [row["checkpoint_validation_cross_entropy"] for row in checkpoints] == [None] * len(expected)
        assert final_quality["validation_cross_entropy"] is None
        check = json.loads((result / "summary.json").read_text())["checks"]["quality"]
        assert check["state"] == "error"
        assert {error["observed"]["checkpoint_id"] for error in check["errors"]} == {
            *(f"epoch_{step // 2}" for step in expected), "terminal"}
    else:
        assert [row["checkpoint_validation_cross_entropy"] for row in checkpoints] == expected
        assert final_quality["validation_cross_entropy"] == steps
    index = result / "snapshots" / "index.json"
    assert index.exists() is bool(expected)


@pytest.mark.parametrize("protocol", [
    "mnist_linear", "mnist_mlp", "mnist_convnet", "fashion_linear",
    "fashion_mlp", "fashion_convnet", "cifar10_resnet18",
])
@pytest.mark.parametrize("maximum,expected", [(0, 6), (1, 1), (2, 2), (5, 5), (6, 6)])
def test_vision_horizon(protocol: str, maximum: int, expected: int) -> None:
    """Both horizon consumers use the bounded trajectory length."""

    config = SimpleNamespace(use_case=SimpleNamespace(protocol_id=protocol),
                             training=SimpleNamespace(epochs=3, max_steps=maximum))
    loader = range(2)
    assert _planned_optimizer_steps(config, SimpleNamespace(train_loader=loader)) == expected
    assert planned_steps(config, loader) == expected


@pytest.mark.parametrize("protocol", ["mnist_linear", "fashion_mlp", "cifar10_resnet18"])
def test_vision_horizon_rejects_extension(protocol: str) -> None:
    """A late step limit does not extend the configured epoch horizon."""

    config = SimpleNamespace(use_case=SimpleNamespace(protocol_id=protocol),
                             training=SimpleNamespace(epochs=3, max_steps=7))
    assert _planned_optimizer_steps(config, SimpleNamespace(train_loader=range(2))) == 6
    assert planned_steps(config, range(2)) == 6


@pytest.mark.parametrize("family", ["mnist", "fashion", "cifar"])
@pytest.mark.parametrize("maximum,expected", [
    (1, {}), (2, {2: "epoch_1"}), (5, {2: "epoch_1", 4: "epoch_2"}),
    (0, {2: "epoch_1", 4: "epoch_2", 6: "epoch_3"}),
])
def test_checkpoint_schedule_and_writer_horizon(
    monkeypatch: pytest.MonkeyPatch, family: str, maximum: int, expected: dict[int, str]
) -> None:
    """Save completed epochs and give the writer the full trajectory horizon."""

    module = {"mnist": mnist, "fashion": fashion_mnist, "cifar": cifar10}[family]
    config = SimpleNamespace(training=SimpleNamespace(epochs=3, max_steps=maximum),
                             use_case=SimpleNamespace(protocol_id={"mnist": "mnist_linear", "fashion": "fashion_linear",
                                                                  "cifar": "cifar10_resnet18"}[family]))
    workload = SimpleNamespace(train_loader=range(2), model=object(), metadata={}, evaluator=lambda: {})
    received = []

    def writer(**kwargs: object) -> object:
        """Capture the configured horizon without constructing a writer."""
        received.append(kwargs["planned_optimizer_steps"])
        return object()

    monkeypatch.setattr(module, "scientific_snapshot_writer", writer)
    if family == "mnist":
        module._with_mnist_checkpoints(config, workload, name_prefix="mnist_linear")
    elif family == "fashion":
        module._with_fashion_mnist_checkpoints(config, workload, name_prefix="fashion_linear")
    else:
        module._with_cifar10_checkpoints(config, workload)
    assert workload.snapshot_after_steps == expected
    assert received == [maximum or 6]


@pytest.mark.parametrize("family", ["mnist", "fashion", "cifar"])
def test_empty_completed_schedule_has_no_snapshot_artifacts(tmp_path: Path, family: str) -> None:
    """A trajectory with no completed epoch produces no snapshot artefacts."""

    config = SimpleNamespace(training=SimpleNamespace(validation_max_batches=0),
                             use_case=SimpleNamespace(name="fashion_linear"))
    workload = SimpleNamespace(model=object(), evaluation_loader=())
    if family == "mnist":
        evaluator = mnist._mnist_checkpoint_evaluator(config=config, workload=workload, schedule={})
    elif family == "fashion":
        evaluator = fashion_mnist._fashion_mnist_checkpoint_evaluator(
            config=config, workload=workload, schedule={})
    else:
        evaluator = cifar10._cifar10_checkpoint_evaluator(config=config, workload=workload, schedule={})
    assert evaluator(result_dir=tmp_path, terminal_metadata=None, completed_steps=1) == {}
    assert not (tmp_path / "snapshots").exists()


@pytest.mark.parametrize("protocol", [
    "mnist_linear", "mnist_mlp", "mnist_convnet", "fashion_linear",
    "fashion_mlp", "fashion_convnet", "cifar10_resnet18",
])
@pytest.mark.parametrize("maximum,required", [(1, False), (2, True)])
def test_required_artifacts_follow_expected_epoch_boundaries(
    protocol: str, maximum: int, required: bool,
) -> None:
    """Require the snapshot index exactly when an epoch completes."""

    config = SimpleNamespace(
        use_case=SimpleNamespace(protocol_id=protocol),
        training=SimpleNamespace(epochs=3, max_steps=maximum),
        data=SimpleNamespace(batch_size=3, subset=SimpleNamespace(train_examples=5)),
        quantum=None,
    )
    artifacts = runner._ordinary_required_artifacts_for_config(config)
    assert ("snapshots/index.json" in artifacts) is required


@pytest.mark.parametrize("maximum,has_index,valid", [(1, False, False), (2, False, False), (2, True, False)])
def test_result_validation_does_not_infer_schedule_from_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, maximum: int, has_index: bool, valid: bool,
) -> None:
    """A forged empty index cannot erase independently required epochs."""

    config = SimpleNamespace(
        use_case=SimpleNamespace(protocol_id="fashion_linear"),
        training=SimpleNamespace(epochs=3, max_steps=maximum),
        data=SimpleNamespace(batch_size=3, subset=SimpleNamespace(train_examples=5)),
    )
    monkeypatch.setattr(runner, "load_ordinary_status", lambda root: SimpleNamespace(
        state="completed", completed_global_step=maximum - 1))
    terminal = {"row_type": "checkpoint", "completed_global_step": maximum,
                "validation_accuracy": 0.7, "validation_cross_entropy": 0.4}
    (tmp_path / "metrics.jsonl").write_text(json.dumps(terminal) + "\n", encoding="utf-8")
    checks = {name: {"state": "ok", "errors": []} for name in
              ("quality", "wall_time", "gpu_time", "flops", "memory", "resources")}
    (tmp_path / "summary.json").write_text(json.dumps({"checks": checks}), encoding="utf-8")
    if has_index:
        (tmp_path / "snapshots").mkdir()
        (tmp_path / "snapshots" / "index.json").write_text(
            json.dumps({"format": "cat_snapshot_index", "snapshots": []}), encoding="utf-8")
    if valid:
        runner._validate_vision_snapshot_index(tmp_path, config=config, resolved_digest="digest")
    else:
        with pytest.raises(runner.ExistingResultError):
            runner._validate_vision_snapshot_index(tmp_path, config=config, resolved_digest="digest")


@pytest.mark.parametrize("temporal", [False, True])
def test_live_quality_precedes_snapshot_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, temporal: bool,
) -> None:
    """Record the live model before post-range snapshot evaluation."""

    from experiments import measurements, training

    calls = []
    captured = {}
    class Recorder:
        config = SimpleNamespace(use_case=SimpleNamespace(protocol_id="mnist_linear"))
        result_dir = tmp_path
        def begin_trajectory(self):
            pass
        def end_trajectory(self, *, outcome):
            assert outcome == "completed"
        def finalize(self, **kwargs):
            captured.update(kwargs)
    def live():
        calls.append("live")
        return {"validation_accuracy": 0.9}
    def snapshots(**kwargs):
        calls.append("snapshots")
        return {"validation_accuracy": 0.1}
    workload = SimpleNamespace(train_loader=range(1), evaluator=live,
                               evaluate_after_training_range=snapshots, metadata={})
    monkeypatch.setattr(measurements, "UnifiedMeasurements", Recorder)
    monkeypatch.setattr(training, "_temporal_fill_epoch_diagnostics_enabled", lambda *_: temporal)
    monkeypatch.setattr(training, "resolve_training_step", lambda *_: SimpleNamespace(runtime=None))
    training.run_training(workload=workload, batches=[], recorder=Recorder(),
                          terminal_metadata=object(), planned_steps=0)
    assert calls == ["live", "snapshots"]
    assert captured["terminal_metrics"]["validation_accuracy"] == 0.9


@pytest.mark.parametrize("protocol", [
    "mnist_linear", "mnist_mlp", "mnist_convnet", "fashion_linear",
    "fashion_mlp", "fashion_convnet", "cifar10_resnet18",
])
@pytest.mark.parametrize("damage", ["none", "digest", "identity", "metrics", "extra"])
def test_result_validation_checks_real_checkpoint_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, damage: str,
) -> None:
    """Check concrete snapshot bytes and matching quality identity."""

    config = SimpleNamespace(
        use_case=SimpleNamespace(protocol_id=protocol), source_config="configs/test.toml",
        training=SimpleNamespace(epochs=3, max_steps=2),
        data=SimpleNamespace(batch_size=3, subset=SimpleNamespace(train_examples=5)),
    )
    monkeypatch.setattr(runner, "load_ordinary_status", lambda root: SimpleNamespace(
        state="completed", completed_global_step=1))
    directory = tmp_path / "snapshots"
    directory.mkdir()
    path = directory / "epoch.pt"
    path.write_bytes(b"checkpoint bytes")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    relative = "snapshots/epoch.pt"
    row = {"name": f"{protocol}_epoch_1", "evaluation_role": f"{protocol}_checkpoint_epoch_1",
           "step": 2, "epoch": 1, "snapshot_epoch": 1, "checkpoint_id": "epoch_1",
           "completed_global_step": 2, "completed_optimizer_steps": 2,
           "producer_result": tmp_path.as_posix(), "producer_config": "configs/test.toml",
           "producer_resolved_toml_sha256": "digest", "path": relative, "snapshot_path": relative,
           "sha256": digest, "snapshot_sha256": digest, "byte_length": path.stat().st_size,
           "cumulative_training_wall_time_seconds_at_checkpoint": 1.0}
    quality = {"row_type": "checkpoint", "checkpoint_id": "epoch_1", "completed_global_step": 2,
               "path": relative, "snapshot_path": relative, "sha256": digest,
               "snapshot_sha256": digest, "byte_length": path.stat().st_size,
               "cumulative_training_wall_time_seconds_at_checkpoint": 1.0,
               "checkpoint_validation_accuracy": 0.7, "checkpoint_validation_cross_entropy": 0.4}
    rows = [row]
    if damage == "digest":
        row["sha256"] = row["snapshot_sha256"] = "0" * 64
    elif damage == "identity":
        row["producer_resolved_toml_sha256"] = "wrong"
    elif damage == "metrics":
        quality["checkpoint_id"] = "epoch_2"
    elif damage == "extra":
        rows.append(dict(row))
    (directory / "index.json").write_text(json.dumps({"format": "cat_snapshot_index", "snapshots": rows}))
    (tmp_path / "provenance.json").write_text("{}", encoding="utf-8")
    terminal = {"completed_global_step": 2, "validation_accuracy": 0.7, "validation_cross_entropy": 0.4}
    (tmp_path / "summary.json").write_text(json.dumps({"final_quality": terminal, "checks": {"quality": {
        "state": "ok", "errors": []}}}))
    (tmp_path / "metrics.jsonl").write_text(json.dumps(quality) + "\n")
    if damage == "none":
        runner._validate_vision_snapshot_index(tmp_path, config=config, resolved_digest="digest")
    else:
        with pytest.raises(runner.ExistingResultError):
            runner._validate_vision_snapshot_index(tmp_path, config=config, resolved_digest="digest")


@pytest.mark.parametrize("extra", [
    {"row_type": "checkpoint", "completed_global_step": 1},
    {"row_type": "checkpoint", "completed_global_step": 1, "snapshot_path": "snapshots/forged.pt"},
])
def test_empty_schedule_rejects_extra_idless_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: dict,
) -> None:
    """One terminal row cannot hide an additional checkpoint without an ID."""

    config = SimpleNamespace(
        use_case=SimpleNamespace(protocol_id="fashion_linear"),
        training=SimpleNamespace(epochs=3, max_steps=1),
        data=SimpleNamespace(batch_size=3, subset=SimpleNamespace(train_examples=5)),
    )
    monkeypatch.setattr(runner, "load_ordinary_status", lambda root: SimpleNamespace(
        state="completed", completed_global_step=0))
    terminal = {"row_type": "checkpoint", "completed_global_step": 1}
    (tmp_path / "metrics.jsonl").write_text(json.dumps(extra) + "\n" + json.dumps(terminal) + "\n")
    with pytest.raises(runner.ExistingResultError):
        runner._validate_vision_snapshot_index(tmp_path, config=config, resolved_digest="digest")


def test_containment_preflight_accepts_provenance_without_derived_hashes(tmp_path: Path) -> None:
    """Containment checks use snapshot index paths without a derived hash inventory."""

    root = tmp_path / "result"
    (root / "snapshots").mkdir(parents=True)
    (root / "provenance.json").write_text("{}", encoding="utf-8")
    (root / "snapshots" / "index.json").write_text('{"snapshots": []}', encoding="utf-8")
    runner._preflight_vision_result_containment(root, required_artifacts=("snapshots/",))


@pytest.mark.parametrize("escaped", ["snapshots", "snapshots/index.json", "snapshots/epoch.pt"])
def test_containment_preflight_rejects_escape_before_hashing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, escaped: str,
) -> None:
    """Reject an escaped snapshot target before generic verification can hash it."""

    root = tmp_path / "result"
    directory = root / "snapshots"
    directory.mkdir(parents=True)
    (root / "provenance.json").write_text("{}", encoding="utf-8")
    (directory / "index.json").write_text(json.dumps({"format": "cat_snapshot_index", "snapshots": [
        {"path": "snapshots/epoch.pt"}]}))
    (directory / "epoch.pt").write_bytes(b"x")
    original_resolve = runner._vision_resolved_path
    escaped_path = root / escaped
    outside = tmp_path / "outside"
    def resolve(path: Path, *args: object, **kwargs: object) -> Path:
        if path == escaped_path:
            return original_resolve(outside)
        return original_resolve(path, *args, **kwargs)
    monkeypatch.setattr(runner, "_vision_resolved_path", resolve)
    monkeypatch.setattr(runner, "sha256_file", lambda *_: pytest.fail("hash before containment"))
    with pytest.raises(runner.ExistingResultError):
        runner._preflight_vision_result_containment(root, required_artifacts=("snapshots/",))


@pytest.mark.parametrize("fresh", [False, True])
@pytest.mark.parametrize("escaped", [False, True])
def test_result_entrypoint_checks_containment_before_generic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fresh: bool, escaped: bool,
) -> None:
    """Both entry paths perform containment before ordinary verification."""

    result = tmp_path / "result"
    config = SimpleNamespace(raw={}, use_case=SimpleNamespace(protocol_id="fashion_linear"),
                             training=SimpleNamespace(epochs=3, max_steps=1),
                             data=SimpleNamespace(batch_size=3, subset=SimpleNamespace(train_examples=5)),
                             quantum=None)
    monkeypatch.setattr(runner, "_repo_relative_file", lambda *_: Path("source.toml"))
    monkeypatch.setattr(runner, "_validate_run_output_root", lambda *_: tmp_path)
    monkeypatch.setattr(runner, "load_toml", lambda *_: {})
    monkeypatch.setattr(runner, "resolve_extends", lambda *_: {})
    monkeypatch.setattr(runner, "validate_resolved_config", lambda *_, **__: config)
    monkeypatch.setattr(runner, "serialize_resolved_toml_utf8", lambda *_: b"resolved")
    monkeypatch.setattr(runner, "_run_result_path", lambda *_, **__: result)
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", lambda **_: {})
    monkeypatch.setattr(runner, "_is_heldout_gradient", lambda *_: False)
    events = []
    def prepare() -> None:
        (result / "snapshots").mkdir(exist_ok=True)
        (result / "provenance.json").write_text("{}", encoding="utf-8")
    if fresh:
        monkeypatch.setattr(runner, "launch_fresh_worker", lambda **_: prepare())
    else:
        result.mkdir()
        prepare()
    original = runner._preflight_vision_result_containment
    def preflight(*args, **kwargs):
        events.append("preflight")
        return original(*args, **kwargs)
    def generic(*args, **kwargs):
        events.append("generic")
        return result
    def semantic(*args, **kwargs):
        events.append("semantic")
    monkeypatch.setattr(runner, "_preflight_vision_result_containment", preflight)
    monkeypatch.setattr(runner, "verify_ordinary_reusable_or_block", generic)
    monkeypatch.setattr(runner, "_validate_vision_snapshot_index", semantic)
    if escaped:
        original_resolve = runner._vision_resolved_path
        def resolve(path, *args, **kwargs):
            if path == result / "snapshots":
                return original_resolve(tmp_path / "outside")
            return original_resolve(path, *args, **kwargs)
        monkeypatch.setattr(runner, "_vision_resolved_path", resolve)
        with pytest.raises(runner.ExistingResultError):
            runner.run_experiment("source.toml", tmp_path)
        assert events == ["preflight"]
    else:
        assert runner.run_experiment("source.toml", tmp_path) == result
        assert events == ["preflight", "generic", "semantic"]
