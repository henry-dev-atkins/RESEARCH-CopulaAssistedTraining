"""Current one-TOML runner coordination and prerequisite-binding tests."""

from __future__ import annotations

import inspect
import importlib.metadata
import hashlib
import json
import ctypes
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock
from uuid import uuid4

import pytest

from experiments.runner import ConfigError, serialize_resolved_toml_utf8
from experiments import outputs, runner, subprocess_control
from experiments.config import HeldoutGradientDiagnosticConfig, UseCaseConfig, load_and_validate_config
from experiments.errors import DataError, EvidenceIntegrityError
from experiments.outputs import (
    DiagnosticTerminalMetadata,
    _finalize_ordinary_status,
    initial_diagnostic_status,
    initial_ordinary_status,
    load_diagnostic_status,
    load_ordinary_status,
    sha256_file,
    write_diagnostic_status,
    write_ordinary_status,
)


def test_student_diagnostic_worker_dispatch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The Student direct-update pair owns its dedicated diagnostic boundary."""

    student = SimpleNamespace(
        use_case=SimpleNamespace(protocol_id="synthetic_heavy_tail_copula"),
        training=SimpleNamespace(loss="direct_generated_update"),
    )
    ordinary = SimpleNamespace(
        use_case=SimpleNamespace(protocol_id="synthetic_gradient_quadratic"),
        training=SimpleNamespace(loss="direct_generated_update"),
    )
    runner._run_student_t_copula_diagnostic(config=student, result_dir=tmp_path, metadata=None)
    with pytest.raises(ConfigError):
        runner._run_student_t_copula_diagnostic(config=ordinary, result_dir=tmp_path, metadata=None)
from experiments.subprocess_control import (
    BoundedSubprocessCleanupError,
    BoundedSubprocessSetupError,
    BoundedSubprocessTimeout,
)


def _use_case(protocol_id: str, name: str | None = None) -> UseCaseConfig:
    return UseCaseConfig(name=name or protocol_id, protocol_id=protocol_id)


def _training(**values: object) -> SimpleNamespace:
    return SimpleNamespace(**values)


BASELINE = Path("configs/test-suite/linear_mnist/baseline_torch/experiment.toml")


def test_runner_learned_evidence_reads_typed_cat_record() -> None:
    """Require learned evidence when runner receives the typed CAT record."""

    config = SimpleNamespace(cat=SimpleNamespace(estimator={"name": "history_svd_ridge"}))
    assert runner._learned_estimator_evidence_required(config) is True


@pytest.fixture(autouse=True)
def _isolate_native_identity_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep runner unit tests independent of prepared native build artefacts."""

    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "torch_extensions"))


def test_existing_run_is_verified_before_fresh_worker_launch() -> None:
    """Existing producer evidence goes through verification before execution can start."""

    source = inspect.getsource(runner.run_experiment)
    existing = source.index("if os.path.exists(_os_path(destination)):")
    launch = source.index("launch_fresh_worker(", existing)
    assert "verify_ordinary_reusable_or_block" in source[existing:launch]
    assert "verify_diagnostic_reusable_or_block" in source[existing:launch]


def test_workload_dispatch_is_explicit_setup_not_class_discovery() -> None:
    """Runner workload construction uses explicit protocol branches."""

    source = inspect.getsource(runner._build_workload)
    assert "protocol_id" in source
    assert "build_mnist_workload" in source
    assert "getattr(" not in source
    assert "importlib" not in source


def test_heldout_diagnostic_writes_resolved_summary_artifact() -> None:
    """Resolved held-out values are persisted in the named diagnostic summary."""

    source = inspect.getsource(runner._run_heldout_gradient_diagnostic)
    assert '"diagnostic_summary.json"' in source
    assert "write_json_atomic" in source
BASELINE_CPP_FLOPS = Path("configs/test-suite/linear_mnist/baseline_cpp/experiment.toml")
CAT_LINEAR = Path(
    "configs/test-suite/linear_mnist/cat_ar0p1_lre_random_gradient_cpp/experiment.toml"
)
HELDOUT = Path("configs/test-suite/heldout_linear_mnist/diagnostic/experiment.toml")
STUDENT_MNIST49 = Path(
    "configs/test-suite/non_gaussian/student_mnist49/reference_condition/experiment.toml"
)


def test_worker_argv_is_closed_and_carries_only_explicit_bindings(tmp_path: Path) -> None:
    resolved = tmp_path / "result" / "resolved.toml"
    bindings = tmp_path / "result" / runner.INPUT_BINDINGS_FILENAME
    argv = runner.worker_argv(
        resolved_toml_path=resolved,
        result_dir=resolved.parent,
        evidence_mode="canonical",
        bindings_path=bindings,
    )

    assert argv[:4] == [sys.executable, "-m", "experiments.runner", "_worker"]
    assert argv[argv.index("--resolved-toml") + 1] == str(resolved.resolve())
    assert "--evidence-mode" not in argv
    assert "--bindings" not in argv
    source = tmp_path / "configs" / "test-suite" / "experiment.toml"
    argv_with_source = runner.worker_argv(
        resolved_toml_path=resolved,
        result_dir=resolved.parent,
        evidence_mode="canonical",
        source_config_path=source,
    )
    assert "--source-config" not in argv_with_source
    assert argv_with_source == argv


def test_numerical_worker_failure_keeps_confirmed_prefix_in_execution_status(
    tmp_path: Path,
) -> None:
    """Numerical failure records the successful prefix and excludes later steps."""

    result_dir = tmp_path / "result"
    result_dir.mkdir()
    status = replace(initial_ordinary_status(), completed_global_step=2)

    runner._finalize_worker_failure(
        result_dir,
        status=status,
        exception=ValueError("non-finite numerical execution result"),
    )

    persisted = load_ordinary_status(result_dir)
    assert persisted.state == "failed"
    assert persisted.failure_stage == "training"
    assert persisted.completed_global_step == 2
    assert persisted.exception_type == "ValueError"
    assert persisted.exception_message == "non-finite numerical execution result"


def test_worker_failure_uses_confirmed_cat_prefix_when_status_is_initial(
    tmp_path: Path,
) -> None:
    """A CAT failure writes the last confirmed prefix instead of the initial status value."""

    result_dir = tmp_path / "result"
    result_dir.mkdir()
    status = initial_ordinary_status()

    runner._finalize_worker_failure(
        result_dir,
        status=status,
        exception=ValueError("non-finite numerical execution result"),
        completed_global_step=3,
    )

    persisted = load_ordinary_status(result_dir)
    assert persisted.state == "failed"
    assert persisted.completed_global_step == 3


@pytest.mark.parametrize("prefix", [0, 2])
def test_host_wikitext_activity_worker_route_failure_status(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, prefix: int
) -> None:
    """The real worker persists the baseline's exclusive route-failure prefix."""
    import experiments.measurements as measurements
    import experiments.training as training
    import experiments.workloads._reference as reference

    result = tmp_path / "result"
    result.mkdir()
    resolved = result / "resolved.toml"
    resolved.write_text('schema_version = "1.1"\n', encoding="utf-8")
    status = initial_ordinary_status()
    config = SimpleNamespace(raw={}, source_config=BASELINE,
                             experiment=SimpleNamespace(seed=7, device="cuda"),
                             use_case=_use_case("moe_wikitext2"),
                                 training=_training(max_steps=3, epochs=1), cat=None)
    monkeypatch.setattr(runner, "_verify_worker_resolved_input", lambda *_args: status)
    monkeypatch.setattr(runner, "load_toml", lambda *_args: {})
    monkeypatch.setattr(runner, "validate_resolved_config", lambda *_args, **_kwargs: config)
    monkeypatch.setattr(runner, "_ordinary_terminal_metadata", lambda *_args: SimpleNamespace(
        status=status, seed=7, device="cuda", provenance={}))
    monkeypatch.setattr(runner, "_ordinary_rng_record", lambda *_args: {})
    monkeypatch.setattr(runner, "_preflight_native_cuda_runtime", lambda *_args: None)
    monkeypatch.setattr(runner, "_preflight_lowrank_memory_fit", lambda *_args: None)
    monkeypatch.setattr(reference, "seed_process", lambda *_args: None)
    workload = SimpleNamespace(metadata={}, train_loader=[object()], model=SimpleNamespace(),
                               cat_step_for_batch=None,
                               _model_provenance={"class": "SimpleNamespace", "parameters": [{}], "groups": [{}]})
    monkeypatch.setattr(runner, "_build_workload", lambda *_args, **_kwargs: workload)
    monkeypatch.setattr(runner, "_ordinary_event_capacity", lambda *_args: 3)
    monkeypatch.setattr(measurements, "UnifiedMeasurements", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(training, "_planned_optimizer_steps", lambda *_args: 3)

    def fail_training(**_kwargs: object) -> None:
        raise measurements.MoERouteFailure(prefix, 1, 105)

    monkeypatch.setattr(training, "run_training", fail_training)
    with pytest.raises(measurements.MoERouteFailure):
        runner.run_worker(resolved_toml=resolved, result_dir=result, evidence_mode="canonical",
                          source_config=BASELINE)
    persisted = load_ordinary_status(result)
    assert persisted.state == "failed"
    assert persisted.completed_global_step == prefix - 1
    assert persisted.exception_message == f"MoE routing failed at step {prefix}, layer 1, code 105"
    assert not (result / "summary.json").exists()


def test_host_bert_checkpoint_worker_failure_persists_confirmed_prefix(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The actual worker persists a BERT checkpoint identity failure from its evaluator."""

    import torch
    import experiments.measurements as measurements
    import experiments.training as training
    import experiments.workloads._reference as reference
    from cat.common import CATConfigurationError
    from experiments.workloads import glue

    result = tmp_path / "result"
    result.mkdir()
    resolved = result / "resolved.toml"
    resolved.write_text('schema_version = "1.1"\n', encoding="utf-8")
    source = Path("configs/test-suite/bert_glue_full/reference_condition/experiment.toml")
    digest = "a" * 64
    status = initial_ordinary_status()
    manifest_root = tmp_path / "data"
    manifest_root.mkdir()
    from experiments.workloads.glue import GLUE_PREPARED_REQUIRED_FILES
    manifest_path = manifest_root / "manifest.json"
    manifest_path.write_text(json.dumps({
        "format_version": "cat_prepared_data_v1",
        "datasets": [{
            "name": "glue",
            "sha256": {path: "0" * 64 for path in GLUE_PREPARED_REQUIRED_FILES},
        }],
    }), encoding="utf-8")
    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)
    config = SimpleNamespace(raw={}, source_config=source, experiment=SimpleNamespace(seed=7, device="cuda"),
                             use_case=_use_case("bert_glue_full"), training=_training(max_steps=2, epochs=1,
                                                                                      validation_max_batches=1),
                             data=SimpleNamespace(prepared_manifest="data/manifest.json"),
                             protocol=SimpleNamespace(values={"task": "sst2"}), cat=None)
    model = torch.nn.Linear(2, 1)
    entry = asdict(outputs.write_scientific_snapshot(
        result, name="bert_glue_full_epoch_1", step=2, epoch=1, producer_result=result.as_posix(),
        producer_config=source.as_posix(), producer_resolved_toml_sha256=digest,
        scientific_state={"model_state": model.state_dict()}, evaluation_role="bert_glue_full_checkpoint_epoch_1"))
    entry.update(checkpoint_id="epoch_1", snapshot_epoch=1, completed_global_step=2,
                 completed_optimizer_steps=2,
                 cumulative_training_wall_time_seconds_at_checkpoint=1.0)
    index_path = result / "snapshots" / "index.json"
    index_path.write_text(json.dumps({"format": "cat_snapshot_index", "snapshots": [entry]}), encoding="utf-8")
    evaluator = glue._glue_checkpoint_evaluator(config=config, model=model, evaluation_loader=(),
                                                schedule={2: "epoch_1"})
    monkeypatch.setattr(glue, "_evaluate", lambda *_args, **_kwargs: {
        "validation_cross_entropy": 1.0, "validation_exp_cross_entropy": 2.718281828459045,
        "validation_accuracy": 0.5})
    control_metadata = SimpleNamespace(provenance={"resolved_toml_sha256": digest})
    control = evaluator(result_dir=result, terminal_metadata=control_metadata, completed_steps=2)
    assert control["_checkpoint_metric_rows"][0]["checkpoint_id"] == "epoch_1"
    entry["producer_config"] = "different/config.toml"
    index_path.write_text(json.dumps({"format": "cat_snapshot_index", "snapshots": [entry]}), encoding="utf-8")
    original_index = index_path.read_bytes()
    original_snapshot = (result / entry["path"]).read_bytes()
    shutdown = Mock()
    loader = SimpleNamespace(_iterator=SimpleNamespace(_shutdown_workers=shutdown))
    cat_step = SimpleNamespace(
        recorder=SimpleNamespace(
            execution_report_reader=lambda: {
                "completed_global_step": 2,
                "first_failed_step": -1,
                "runtime_error": None,
                "estimator_error": None,
            }
        ),
        report=lambda: {"completed_global_step": 2},
    )
    workload = SimpleNamespace(
        metadata={}, model=model, train_loader=loader, evaluation_loader=None, cat_step=cat_step,
        cat_step_for_batch=None,
        evaluate_after_training_range=evaluator,
        _model_provenance={"class": "Linear", "parameters": [{}], "groups": [{}]},
    )
    monkeypatch.setattr(runner, "_verify_worker_resolved_input", lambda *_args: status)
    monkeypatch.setattr(runner, "load_toml", lambda *_args: {})
    monkeypatch.setattr(runner, "validate_resolved_config", lambda *_args, **_kwargs: config)
    monkeypatch.setattr(runner, "_ordinary_terminal_metadata", lambda *_args: SimpleNamespace(
        status=status, seed=7, device="cuda", provenance={
            "resolved_toml_sha256": digest,
            "execution_identity": {
                "prepared_data_manifest_sha256": sha256_file(manifest_path)
            },
        }))
    monkeypatch.setattr(runner, "_ordinary_rng_record", lambda *_args: {})
    monkeypatch.setattr(runner, "_preflight_native_cuda_runtime", lambda *_args: None)
    monkeypatch.setattr(runner, "_preflight_lowrank_memory_fit", lambda *_args: None)
    monkeypatch.setattr(reference, "seed_process", lambda *_args: None)
    monkeypatch.setattr(runner, "_build_workload", lambda *_args, **_kwargs: workload)
    monkeypatch.setattr(measurements, "UnifiedMeasurements", lambda result_dir, **_kwargs: SimpleNamespace(
        result_dir=result_dir,
        execution_report_reader=lambda: {"completed_global_step": 2},
    ))
    monkeypatch.setattr(training, "_planned_optimizer_steps", lambda *_args: 2)
    loads = Mock(side_effect=AssertionError("invalid identity reached torch.load"))
    monkeypatch.setattr(torch, "load", loads)

    def evaluate_checkpoint(**kwargs: Any) -> None:
        kwargs["workload"].evaluate_after_training_range(
            result_dir=kwargs["recorder"].result_dir, terminal_metadata=kwargs["terminal_metadata"],
            completed_steps=2)

    monkeypatch.setattr(training, "run_training", evaluate_checkpoint)
    with pytest.raises(CATConfigurationError, match="GLUE checkpoint epoch_1 has inconsistent index identity") as error:
        runner.run_worker(resolved_toml=resolved, result_dir=result, evidence_mode="canonical", source_config=source)
    persisted = load_ordinary_status(result)
    assert persisted.state == "failed"
    assert persisted.completed_global_step == 2
    assert persisted.exception_type == "CATConfigurationError"
    assert persisted.exception_message == str(error.value)
    shutdown.assert_called_once_with()
    assert loader._iterator is None
    loads.assert_not_called()
    assert index_path.read_bytes() == original_index
    assert (result / entry["path"]).read_bytes() == original_snapshot
    assert (result / "summary.json").exists()
    assert not (result / "metrics.jsonl").exists()


def test_worker_failure_preserves_cat_execution_report(
    tmp_path: Path,
) -> None:
    """A failed CAT worker retains its factual execution report separately from status."""

    result_dir = tmp_path / "result"
    result_dir.mkdir()
    status = initial_ordinary_status()
    execution_report = {
        "completed_global_step": 7,
        "first_failed_step": 8,
        "runtime_error": None,
        "estimator_error": 11,
        "estimator": {"observe_failure_stage": "candidate_diagonal_above_limit"},
        "selection": {"active_coordinate_count": 3},
        "operations": {"selector": {"count": 1}},
    }

    runner._finalize_worker_failure(
        result_dir,
        status=status,
        exception=RuntimeError("CAT device transaction failed"),
        completed_global_step=7,
        execution_report=execution_report,
    )

    summary = json.loads((result_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["execution_checks"]["cat"] == execution_report
    persisted = load_ordinary_status(result_dir)
    assert persisted.state == "failed"
    assert persisted.completed_global_step == 7
    assert (result_dir / "summary.json").exists()
    assert not (result_dir / "metrics.jsonl").exists()
    assert not (result_dir / "artifact_hashes.json").exists()


def test_worker_trajectory_settings_are_loaded_from_its_resolved_toml() -> None:
    """Workers derive horizon, schedule and optimiser settings from their own resolved config."""

    source = inspect.getsource(runner.run_worker)
    parameter_names = set(inspect.signature(runner.run_worker).parameters)

    assert "document = load_toml(resolved_toml)" in source
    assert "source_config=resolved_toml" in source
    assert "workload = _build_workload(config, recorder_factory=recorder_factory)" in source
    assert "_planned_optimizer_steps(config" in source
    assert "run_training(" in source
    assert {"horizon", "learning_rate", "schedule"}.isdisjoint(parameter_names)
    assert "external_manifest" not in source


def test_each_worker_seeds_only_from_its_own_resolved_configuration() -> None:
    """Independent seed rows use the worker's resolved config without shared seed state."""

    source = inspect.getsource(runner.run_worker)
    assert "document = load_toml(resolved_toml)" in source
    assert "config = validate_resolved_config" in source
    assert "seed_process(config)" in source
    assert "global_seed" not in source


def test_run_result_path_uses_stem_digest_child() -> None:
    """Runner result paths use the TOML stem and resolved digest prefix."""

    path = runner._run_result_path(
        Path("outputs/notebooks/use_cases/mnist/linear"),
        source_config=CAT_LINEAR,
        resolved_toml_sha256="a" * 64,
    )

    assert path == Path(
        "outputs/notebooks/use_cases/mnist/linear/experiment__aaaaaaaaaaaaaaaa"
    )


def test_run_result_path_uses_stem_digest_child_in_pytest_temp_root(
    tmp_path: Path,
) -> None:
    """Pytest temp result paths keep the same child-name contract."""

    output_root = tmp_path / "run"
    path = runner._run_result_path(
        output_root,
        source_config=CAT_LINEAR,
        resolved_toml_sha256="b" * 64,
    )

    assert path == output_root / "experiment__bbbbbbbbbbbbbbbb"


def test_worker_requires_result_owned_resolved_toml_before_loading(tmp_path: Path) -> None:
    result = tmp_path / "result"
    result.mkdir()
    outside = tmp_path / "outside.toml"
    outside.write_text('schema_version = "0.8"\n', encoding="utf-8")

    with pytest.raises(ConfigError, match="resolved.toml inside result_dir"):
        runner.run_worker(
            resolved_toml=outside,
            result_dir=result,
            evidence_mode="canonical",
        )


def test_run_experiment_writes_initial_ordinary_status_without_product_selector(
    monkeypatch: pytest.MonkeyPatch,
    repository_root: Path,
) -> None:
    result = repository_root / "temp" / "tests" / "run_experiment_ordinary_initial"
    if result.exists():
        import shutil

        shutil.rmtree(result)
    captured: dict[str, object] = {}
    monkeypatch.setattr(runner, "result_path", lambda *_args, **_kwargs: result.relative_to(repository_root))
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", lambda **_kwargs: {"test": "ordinary"})
    monkeypatch.setattr(
        runner,
        "verify_ordinary_reusable_or_block",
        lambda destination, **_kwargs: Path(destination),
    )
    monkeypatch.setattr(runner, "_verify_ordinary_vision_loaded_identity", lambda *args: None)
    monkeypatch.setattr(runner, "_verify_ordinary_vision_loaded_identity", lambda *_args: None)
    monkeypatch.setattr(runner, "_validate_vision_snapshot_index", lambda *_args, **_kwargs: None)

    def fake_launch_fresh_worker(**kwargs: object) -> subprocess.CompletedProcess[str]:
        status = load_ordinary_status(result)
        captured["status"] = status
        captured["resolved_toml_path"] = kwargs["resolved_toml_path"]
        (result / "provenance.json").write_text(json.dumps({"test": "ordinary"}), encoding="utf-8")
        return subprocess.CompletedProcess(["worker"], 0)

    monkeypatch.setattr(runner, "launch_fresh_worker", fake_launch_fresh_worker)

    path = runner.run_experiment(BASELINE, "outputs/notebooks/use_cases/mnist/linear")

    assert path == result
    status = captured["status"]
    assert status.format == "cat_status"


def test_run_experiment_marks_parent_interrupt_as_interrupted(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A parent interrupt must not leave a reserved trajectory marked running."""

    result = tmp_path / "result"
    monkeypatch.setattr(runner, "_run_result_path", lambda *_args, **_kwargs: result)
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", lambda **_kwargs: {"test": "interrupt"})

    def interrupt_worker(**_kwargs: object) -> subprocess.CompletedProcess[str]:
        raise KeyboardInterrupt

    monkeypatch.setattr(runner, "launch_fresh_worker", interrupt_worker)

    with pytest.raises(KeyboardInterrupt):
        runner.run_experiment(BASELINE, "outputs/notebooks/use_cases/mnist/linear")

    status = load_ordinary_status(result)
    assert status.state == "interrupted"
    assert status.failure_stage == "training"
    assert status.exception_type == "InterruptedError"


def test_run_experiment_marks_worker_timeout_as_interrupted(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A bounded worker timeout must not leave its reserved result running."""

    result = tmp_path / "result"
    monkeypatch.setattr(runner, "_run_result_path", lambda *_args, **_kwargs: result)
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", lambda **_kwargs: {"test": "timeout"})

    def timeout_worker(**_kwargs: object) -> subprocess.CompletedProcess[str]:
        raise BoundedSubprocessTimeout(role="ordinary experiment worker", timeout_seconds=300)

    monkeypatch.setattr(runner, "launch_fresh_worker", timeout_worker)

    with pytest.raises(BoundedSubprocessTimeout):
        runner.run_experiment(BASELINE, "outputs/notebooks/use_cases/mnist/linear")

    status = load_ordinary_status(result)
    assert status.state == "interrupted"
    assert status.failure_stage == "training"
    assert status.exception_type == "BoundedSubprocessTimeout"
    assert status.completed_global_step == -1


def test_run_experiment_timeout_preserves_confirmed_snapshot_prefix(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A parent timeout retains the last immutable confirmed snapshot prefix."""

    result = tmp_path / "result"
    monkeypatch.setattr(runner, "_run_result_path", lambda *_args, **_kwargs: result)
    monkeypatch.setattr(
        runner,
        "collect_ordinary_execution_identity",
        lambda **_kwargs: {"test": "timeout-snapshot"},
    )

    def timeout_after_snapshot(**kwargs: object) -> subprocess.CompletedProcess[str]:
        result_dir = Path(kwargs["result_dir"])
        snapshot_dir = result_dir / "snapshots"
        snapshot_dir.mkdir()
        (snapshot_dir / "index.json").write_text(
            json.dumps(
                {
                    "format": "cat_snapshot_index",
                    "snapshots": [{"step": 128, "completed_global_step": 128}],
                }
            ),
            encoding="utf-8",
        )
        raise BoundedSubprocessTimeout(role="ordinary experiment worker", timeout_seconds=300)

    monkeypatch.setattr(runner, "launch_fresh_worker", timeout_after_snapshot)

    with pytest.raises(BoundedSubprocessTimeout):
        runner.run_experiment(BASELINE, "outputs/notebooks/use_cases/mnist/linear")

    status = load_ordinary_status(result)
    assert status.state == "interrupted"
    assert status.completed_global_step == 128


def test_timeout_uses_durable_running_prefix_not_newer_snapshot(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        ) -> None:
    """A snapshot ahead of durable rows cannot advance the interrupted prefix."""

    result = tmp_path / "result"
    monkeypatch.setattr(runner, "_validate_run_output_root", lambda _path: tmp_path)
    monkeypatch.setattr(runner, "_run_result_path", lambda *_args, **_kwargs: result)
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", lambda **_kwargs: {})

    def timeout_worker(**kwargs: object) -> subprocess.CompletedProcess[str]:
        """Publish one durable row and an uncommitted later snapshot."""

        root = Path(kwargs["result_dir"])
        (root / "steps.jsonl").write_text('{"global_step":0}\n', encoding="utf-8")
        write_ordinary_status(root, replace(initial_ordinary_status(), completed_global_step=0))
        snapshots = root / "snapshots"
        snapshots.mkdir()
        (snapshots / "index.json").write_text(
                json.dumps({"snapshots": [{"completed_global_step": 2}]}), encoding="utf-8")
        raise BoundedSubprocessTimeout(role="worker", timeout_seconds=1)

    monkeypatch.setattr(runner, "launch_fresh_worker", timeout_worker)
    with pytest.raises(BoundedSubprocessTimeout):
        runner.run_experiment(BASELINE, tmp_path)

    status = load_ordinary_status(result)
    assert status.state == "interrupted"
    assert status.completed_global_step == 0
    assert [json.loads(line)["global_step"] for line in
            (result / "steps.jsonl").read_text(encoding="utf-8").splitlines()] == [0]


def test_snapshot_prefix_recovery_rejects_malformed_index(
    repository_root: Path,
) -> None:
    """Malformed snapshot evidence cannot create an inferred confirmed prefix."""

    result = repository_root / "temp" / "tests" / f"malformed_snapshot_index_{uuid4().hex}"
    snapshot_dir = result / "snapshots"
    snapshot_dir.mkdir(parents=True)
    (snapshot_dir / "index.json").write_text("[]", encoding="utf-8")
    interruption = RuntimeError("interrupted")

    assert runner._confirmed_snapshot_prefix_or_none(result, interruption) is None
    assert interruption.__notes__


def test_run_experiment_cleanup_failure_preserves_running_status(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Unknown cleanup preserves the exact running status and original error."""

    result = tmp_path / "result"
    monkeypatch.setattr(runner, "_run_result_path", lambda *_args, **_kwargs: result)
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", lambda **_kwargs: {"test": "cleanup"})
    error = BoundedSubprocessCleanupError("subprocess cleanup left process alive: 1234")
    captured: dict[str, bytes] = {}

    def cleanup_failure_worker(**_kwargs: object) -> subprocess.CompletedProcess[str]:
        captured["status"] = (result / "status.json").read_bytes()
        raise error

    monkeypatch.setattr(runner, "launch_fresh_worker", cleanup_failure_worker)

    with pytest.raises(BoundedSubprocessCleanupError) as raised:
        runner.run_experiment(BASELINE, "outputs/notebooks/use_cases/mnist/linear")

    assert raised.value is error
    assert (result / "status.json").read_bytes() == captured["status"]
    status = load_ordinary_status(result)
    assert status.state == "running"


def test_run_experiment_parent_does_not_build_ordinary_workload_before_worker(
    monkeypatch: pytest.MonkeyPatch,
    repository_root: Path,
) -> None:
    """The ordinary parent launches a fresh worker without workload state."""

    result = repository_root / "temp" / "tests" / f"parent_boundary_{uuid4().hex}"
    calls: list[str] = []
    captured: dict[str, object] = {}
    monkeypatch.setattr(runner, "_validate_run_output_root", lambda _path: calls.append("resolve") or Path("outputs/notebooks/test"))
    monkeypatch.setattr(runner, "result_path", lambda *_args, **_kwargs: result.relative_to(repository_root))
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", lambda **_kwargs: {"test": "parent-boundary"})
    monkeypatch.setattr(
        runner,
        "verify_ordinary_reusable_or_block",
        lambda destination, **_kwargs: Path(destination),
    )
    monkeypatch.setattr(runner, "_verify_ordinary_vision_loaded_identity", lambda *args: None)
    monkeypatch.setattr(runner, "_validate_vision_snapshot_index", lambda *args, **kwargs: None)

    def fail_build_workload(_config: object) -> object:
        """Fail if the ordinary parent builds workload state."""

        raise AssertionError("parent built ordinary workload")

    def fake_reserve(_path: Path) -> None:
        """Record result directory reservation."""

        calls.append("reserve")
        _path.mkdir(parents=True)

    def fake_write_ordinary_status(_path: Path, status: object) -> None:
        """Record the initial status write before worker launch."""

        calls.append("status")
        write_ordinary_status(_path, status)

    def fake_launch_fresh_worker(**kwargs: object) -> subprocess.CompletedProcess[str]:
        """Capture the closed worker input contract."""

        calls.append("worker")
        captured.update(kwargs)
        result_dir = kwargs["result_dir"]
        assert isinstance(result_dir, Path)
        (result_dir / "provenance.json").write_text("{}", encoding="utf-8")
        return subprocess.CompletedProcess(["worker"], 0)

    monkeypatch.setattr(runner, "_build_workload", fail_build_workload)
    monkeypatch.setattr(runner, "reserve_result_directory", fake_reserve)
    monkeypatch.setattr(runner, "write_ordinary_status", fake_write_ordinary_status)
    monkeypatch.setattr(runner, "launch_fresh_worker", fake_launch_fresh_worker)

    assert runner.run_experiment(CAT_LINEAR, "outputs/notebooks/test") == result
    assert calls == ["resolve", "reserve", "status", "worker"]
    assert set(captured) == {
        "resolved_toml_path",
        "result_dir",
        "evidence_mode",
        "bindings_path",
        "worker_timeout_seconds",
    }
    assert captured["resolved_toml_path"] == result / "resolved.toml"
    assert captured["result_dir"] == result
    assert captured["evidence_mode"] == "canonical"
    assert captured["worker_timeout_seconds"] is None


@pytest.mark.parametrize("cleanup", ["verified", "wait_failure", "close_failure"])
def test_job_creation_cleanup_outcome_controls_parent_publication(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cleanup: str,
        ) -> None:
    """Publish a setup failure only after the retained child is proved closed."""

    result = tmp_path / "result"
    binding = {"instrumentation_qualification": {
                "path": "outputs/notebooks/instrumentation/q/summary.json",
                "sha256": "a" * 64,
                "producer_resolved_toml_sha256": "b" * 64,
                }}
    config = SimpleNamespace(raw={}, source_config=BASELINE,
                             experiment=SimpleNamespace(seed=0, device="cuda"),
                             use_case=_use_case("mnist_linear"))
    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(runner, "_validate_artifact_bindings", lambda _bindings: binding)
    monkeypatch.setattr(runner, "_repo_relative_file", lambda _path: BASELINE)
    monkeypatch.setattr(runner, "_validate_run_output_root", lambda _path: tmp_path)
    monkeypatch.setattr(runner, "load_toml", lambda _path: {})
    monkeypatch.setattr(runner, "resolve_extends", lambda _path, document: document)
    monkeypatch.setattr(runner, "_bind_prerequisite_artifacts", lambda document, _bindings: document)
    monkeypatch.setattr(runner, "validate_resolved_config", lambda *_args, **_kwargs: config)
    monkeypatch.setattr(runner, "_run_result_path", lambda *_args, **_kwargs: result)
    monkeypatch.setattr(runner, "_ordinary_required_artifacts_for_config", lambda _config: ())
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", lambda **_kwargs: {})

    calls: list[str] = []
    captured: dict[str, object] = {}

    class FakeHandle(int):
        """Retain a fake child handle with observable closure."""

        def Close(self) -> None:
            calls.append("child_close")
            if cleanup == "close_failure":
                raise OSError("child close failed")

    process = Mock(pid=12345, _handle=FakeHandle(123))

    def wait_for_child(*args: object, **kwargs: object) -> int:
        """Record the fake exit wait and optionally fail it."""

        del args, kwargs
        calls.append("wait")
        if cleanup == "wait_failure":
            raise OSError("child wait failed")
        return 1

    process.wait.side_effect = wait_for_child
    process.kill.side_effect = lambda: calls.append("terminate")

    def fake_popen(argv: list[str], **kwargs: object) -> Mock:
        """Capture the actual parent files before the fake child is returned."""

        assert kwargs["creationflags"] & subprocess_control._CREATE_SUSPENDED
        assert "--bindings" not in argv
        binding_path = result / runner.INPUT_BINDINGS_FILENAME
        captured["binding_path"] = binding_path
        captured["binding_bytes"] = binding_path.read_bytes()
        captured["status_bytes"] = (result / "status.json").read_bytes()
        return process

    monkeypatch.setattr(subprocess_control, "subprocess", SimpleNamespace(
                        Popen=Mock(side_effect=fake_popen), PIPE=object(), CREATE_NEW_PROCESS_GROUP=0x200,
                        ))
    monkeypatch.setattr(subprocess_control, "sys", SimpleNamespace(platform="win32"))
    lifecycle_calls: list[str] = []

    class FakeEvent:
        """Track lifecycle events without waiting."""

        def __init__(self) -> None:
            self.value = False

        def set(self) -> None:
            self.value = True

        def is_set(self) -> bool:
            return self.value

        def wait(self, timeout: float) -> bool:
            if not self.value:
                raise AssertionError("inline lifecycle did not finish")
            return True

    class FakeThread:
        """Run the lifecycle synchronously without starting a thread."""

        def __init__(self, *, target: object, daemon: bool) -> None:
            self.target = target

        def start(self) -> None:
            lifecycle_calls.append("start")
            self.target()

    monkeypatch.setattr(subprocess_control, "threading", SimpleNamespace(Event=FakeEvent, Thread=FakeThread))
    kernel = Mock(CreateJobObjectW=Mock(return_value=0), GetProcessId=Mock(return_value=12345),
                  GetCurrentProcessId=Mock(return_value=1))
    monkeypatch.setattr(ctypes, "WinDLL", Mock(return_value=kernel), raising=False)
    monkeypatch.setattr(ctypes, "get_last_error", Mock(return_value=987654), raising=False)
    monkeypatch.setattr(subprocess_control.os, "kill", Mock(side_effect=AssertionError("unexpected signal")))
    monkeypatch.setattr(subprocess_control.os, "killpg", Mock(side_effect=AssertionError("unexpected signal")),
                        raising=False)
    assign = Mock(side_effect=AssertionError("unexpected assignment"))
    resume = Mock(side_effect=AssertionError("unexpected resume"))
    monkeypatch.setattr(subprocess_control, "_windows_assign_process", assign)
    monkeypatch.setattr(subprocess_control, "_windows_resume_process", resume)

    write_status = outputs.write_ordinary_status
    finalise = runner.finalize_ordinary_failed_result
    remove_binding = runner._remove_private_worker_bindings

    def observed_status(path: Path, status: object) -> object:
        """Record each real ordinary status publication."""

        calls.append(f"status:{status.state}")
        return write_status(path, status)

    def observed_finalise(*args: object, **kwargs: object) -> object:
        """Record factual failure finalisation."""

        calls.append("finalise")
        return finalise(*args, **kwargs)

    def observed_remove(path: Path) -> None:
        """Record actual private binding removal."""

        calls.append("remove_binding")
        remove_binding(path)

    monkeypatch.setattr(runner, "write_ordinary_status", observed_status)
    monkeypatch.setattr(outputs, "write_ordinary_status", observed_status)
    monkeypatch.setattr(runner, "finalize_ordinary_failed_result", observed_finalise)
    monkeypatch.setattr(runner, "_remove_private_worker_bindings", observed_remove)

    with pytest.raises(Exception) as caught:
        runner.run_experiment(BASELINE, tmp_path, artifact_bindings=binding)
    assert lifecycle_calls == ["start"]

    binding_path = captured["binding_path"]
    assert binding_path == result / runner.INPUT_BINDINGS_FILENAME
    errors: list[BaseException] = []
    error: BaseException | None = caught.value
    while error is not None and all(error is not previous for previous in errors):
        errors.append(error)
        error = error.__cause__
    api_errors = [error for error in errors if getattr(error, "winerror", None) == 987654]
    assert len(api_errors) == 1
    assert api_errors[0].winerror == 987654
    assert "CreateJobObjectW" in str(api_errors[0])
    kernel.CreateJobObjectW.assert_called_once_with(None, None)
    kernel.GetProcessId.assert_called_once()
    kernel.GetCurrentProcessId.assert_called_once()
    process.kill.assert_called_once_with()
    process.wait.assert_called_once()
    assign.assert_not_called()
    resume.assert_not_called()
    assert "status:completed" not in calls
    if cleanup == "verified":
        assert not isinstance(caught.value, BoundedSubprocessCleanupError)
        assert calls.index("wait") < calls.index("child_close")
        assert calls.index("child_close") < calls.index("finalise")
        assert calls.index("child_close") < calls.index("remove_binding")
        assert calls.index("child_close") < calls.index("status:failed")
        assert not binding_path.exists()
        status = load_ordinary_status(result)
        assert status.state == "failed"
        assert status.failure_stage == "setup"
    else:
        assert isinstance(caught.value, BoundedSubprocessCleanupError)
        evidence = " ".join(str(error) + " ".join(getattr(error, "__notes__", ())) for error in errors)
        assert ("child wait failed" if cleanup == "wait_failure" else "child close failed") in evidence
        assert (result / "status.json").read_bytes() == captured["status_bytes"]
        assert binding_path.read_bytes() == captured["binding_bytes"]
        assert "finalise" not in calls
        assert "remove_binding" not in calls
        assert all(call in {"status:running", "terminate", "wait", "child_close"} for call in calls)
        assert ("child_close" in calls) == (cleanup == "close_failure")


def test_bound_ordinary_run_uses_private_binding_handoff(
    monkeypatch: pytest.MonkeyPatch,
    repository_root: Path,
) -> None:
    """Ordinary artifact bindings use private temp input only."""

    result = repository_root / "temp" / "tests" / f"ordinary_private_bindings_{uuid4().hex}"
    binding = {
        "instrumentation_qualification": {
            "path": "outputs/notebooks/instrumentation/q/summary.json",
            "sha256": "a" * 64,
            "producer_resolved_toml_sha256": "b" * 64,
        }
    }
    config = SimpleNamespace(
        raw={},
        source_config=BASELINE,
        experiment=SimpleNamespace(seed=0, device="cuda"),
        use_case=_use_case("mnist_linear"),
        data=SimpleNamespace(subset=SimpleNamespace(train_examples=1), batch_size=1),
        training=SimpleNamespace(epochs=1, max_steps=1),
    )
    captured: dict[str, object] = {}
    monkeypatch.setattr(runner, "_validate_artifact_bindings", lambda _bindings: binding)
    monkeypatch.setattr(runner, "_repo_relative_file", lambda _path: BASELINE)
    monkeypatch.setattr(runner, "_validate_run_output_root", lambda _path: Path("outputs/notebooks/test"))
    monkeypatch.setattr(runner, "load_toml", lambda _path: {})
    monkeypatch.setattr(runner, "_bind_prerequisite_artifacts", lambda document, _bindings: document)
    monkeypatch.setattr(runner, "validate_resolved_config", lambda *_args, **_kwargs: config)
    monkeypatch.setattr(runner, "_run_result_path", lambda *_args, **_kwargs: result.relative_to(repository_root))
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", lambda **_kwargs: {"test": "ordinary"})
    monkeypatch.setattr(runner, "_verify_ordinary_vision_loaded_identity", lambda *args: None)
    monkeypatch.setattr(runner, "_validate_vision_snapshot_index", lambda *args, **kwargs: None)

    def fake_launch_fresh_worker(**kwargs: object) -> subprocess.CompletedProcess[str]:
        """Capture private binding input at worker launch."""

        bindings_path = Path(kwargs["bindings_path"])
        captured["bindings_path"] = bindings_path
        captured["binding_payload"] = json.loads(bindings_path.read_text(encoding="utf-8"))
        assert bindings_path.parent == repository_root / "temp" / "runner_bindings"
        assert bindings_path.parent != result
        assert (result / runner.INPUT_BINDINGS_FILENAME).exists()
        (result / "provenance.json").write_text("{}", encoding="utf-8")
        return subprocess.CompletedProcess(["worker"], 0)

    def fake_verify_ordinary_reusable_or_block(
        destination: Path,
        **kwargs: object,
    ) -> Path:
        """Assert ordinary reuse receives no input binding root."""

        required = tuple(kwargs["required_artifacts"])
        captured["required_artifacts"] = required
        bindings_path = Path(captured["bindings_path"])
        assert runner.INPUT_BINDINGS_FILENAME not in required
        assert not bindings_path.exists()
        assert not (destination / runner.INPUT_BINDINGS_FILENAME).exists()
        return destination

    monkeypatch.setattr(runner, "launch_fresh_worker", fake_launch_fresh_worker)
    monkeypatch.setattr(runner, "verify_ordinary_reusable_or_block", fake_verify_ordinary_reusable_or_block)

    assert runner.run_experiment(
        BASELINE,
        "outputs/notebooks/test",
        artifact_bindings=binding,
    ) == result
    assert captured["binding_payload"] == binding
    assert runner.INPUT_BINDINGS_FILENAME not in captured["required_artifacts"]


def test_canonical_worker_builds_ordinary_recorder_without_status_product(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    result = tmp_path / "result"
    result.mkdir()
    resolved = result / "resolved.toml"
    resolved.write_text('schema_version = "1.1"\n', encoding="utf-8")
    status = initial_ordinary_status()
    calls: dict[str, object] = {}
    monkeypatch.setattr(runner, "_verify_worker_resolved_input", lambda *_args: status)
    monkeypatch.setattr(runner, "load_toml", lambda _path: {"schema_version": "1.1"})
    config = SimpleNamespace(
        raw={},
        source_config=BASELINE,
        experiment=SimpleNamespace(seed=0, device="cuda"),
        use_case=_use_case("mnist_linear"),
        data=SimpleNamespace(subset=SimpleNamespace(train_examples=1), batch_size=1),
        training=_training(max_steps=1, epochs=1, allow_tf32=False, deterministic_algorithms=False),
        cat=None,
    )
    monkeypatch.setattr(runner, "validate_resolved_config", lambda *_args, **_kwargs: config)
    monkeypatch.setattr(runner, "_preflight_native_cuda_runtime", lambda _config: None)
    monkeypatch.setattr(runner, "_preflight_lowrank_memory_fit", lambda _config: None)
    monkeypatch.setattr(runner, "_ordinary_vision_data_provenance", lambda _config: {})
    monkeypatch.setattr(
        runner,
        "replace",
        lambda value, **changes: SimpleNamespace(**(vars(value) | changes)),
    )
    def writer(**kwargs: object) -> dict[str, object]:
        return kwargs
    workload = SimpleNamespace(
        metadata={"cat_runtime": None},
        train_loader=[object()],
        cat_step_for_batch=None,
        model=SimpleNamespace(),
        _model_provenance={"class": "SimpleNamespace", "parameters": [{}], "groups": [{}]},
        snapshot_after_steps={256: "step_256"},
        snapshot_writer=writer,
    )
    monkeypatch.setattr(runner, "_build_workload", lambda _config, **_kwargs: workload)
    import experiments.training as training

    monkeypatch.setattr(training, "_planned_optimizer_steps", lambda *_args: 1)

    class FakeUnifiedMeasurements:
        def __init__(self, *args: object, **kwargs: object) -> None:
            calls["recorder_args"] = args
            calls["recorder_kwargs"] = kwargs

    import experiments.measurements as measurements

    monkeypatch.setattr(measurements, "UnifiedMeasurements", FakeUnifiedMeasurements)

    def fake_run_training(**kwargs: object) -> None:
        calls["terminal_metadata"] = kwargs["terminal_metadata"]
        calls["recorder"] = kwargs["recorder"]
        calls["snapshot_after_steps"] = kwargs["snapshot_after_steps"]
        calls["snapshot_writer"] = kwargs["snapshot_writer"]

    monkeypatch.setattr(training, "run_training", fake_run_training)

    runner.run_worker(
        resolved_toml=resolved,
        result_dir=result,
        evidence_mode="canonical",
        source_config=BASELINE,
    )

    assert isinstance(calls["recorder"], FakeUnifiedMeasurements)
    assert calls["recorder_kwargs"]["language_activity_required"] is False
    assert calls["snapshot_after_steps"] == {256: "step_256"}
    assert calls["snapshot_writer"] is writer


def test_runner_does_not_bind_private_cat_recorder_hooks() -> None:
    assert not hasattr(runner, "_bind_workload_recorder")


def test_ordinary_event_capacity_uses_largest_query_boundary_gap() -> None:
    """Ordinary event capacity is bounded by snapshot, epoch, and final boundaries."""

    config = SimpleNamespace(
        training=_training(max_steps=0, epochs=2),
        diagnostic=SimpleNamespace(kind="linear_mnist_temporal_fill"),
        cat=SimpleNamespace(enabled=True),
    )
    workload = SimpleNamespace(
        metadata={
            "planned_optimizer_steps": 10,
            "event_capacity": 4,
            "observation_history_capacity": 4,
        },
        snapshot_after_steps={3: "three", 8: "eight"},
        train_loader=[object(), object(), object(), object()],
    )

    assert runner._ordinary_event_capacity(config, workload) == 4


def test_ordinary_event_capacity_keeps_full_plan_without_intermediate_boundaries() -> None:
    """A run with no checkpoint boundary keeps full planned event capacity."""

    config = SimpleNamespace(training=_training(max_steps=5, epochs=1), diagnostic=None)
    workload = SimpleNamespace(
        metadata={
            "planned_optimizer_steps": 5,
            "event_capacity": 5,
            "observation_history_capacity": 5,
        },
        train_loader=[object(), object(), object(), object(), object()],
    )

    assert runner._ordinary_event_capacity(config, workload) == 5


def test_ordinary_recorder_factory_uses_workload_capacity_hint(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Direct CAT builders pass their bounded ring capacity before runner finalisation."""

    captured: dict[str, object] = {}

    class FakeUnifiedMeasurements:
        def __init__(self, *args: object, **kwargs: object) -> None:
            del args
            captured.update(kwargs)

    import experiments.measurements as measurements

    monkeypatch.setattr(measurements, "UnifiedMeasurements", FakeUnifiedMeasurements)
    config = SimpleNamespace(
        use_case=SimpleNamespace(protocol_id="mnist_linear"),
        training=_training(max_steps=128, epochs=1),
        cat=None,
    )
    factory = runner._ordinary_recorder_factory(config, tmp_path)
    factory(SimpleNamespace(_cat_planned_steps=128, _cat_event_capacity_hint=4))

    assert captured["event_capacity"] == 4


@pytest.mark.parametrize(
    ("protocol_id", "embedding_required", "federated_required"),
    (
        ("movielens_dlrm", True, False),
        ("federated_cifar10_resnet18", False, True),
        ("mnist_linear", False, False),
    ),
)
def test_worker_required_artifacts_pass_protocol_byte_flags_to_recorder(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    protocol_id: str,
    embedding_required: bool,
    federated_required: bool,
) -> None:
    """Worker recorder construction receives protocol byte requirements."""

    result = tmp_path / "result"
    result.mkdir()
    resolved = result / "resolved.toml"
    resolved.write_text('schema_version = "1.1"\n', encoding="utf-8")
    status = initial_ordinary_status()
    calls: dict[str, object] = {}
    config = SimpleNamespace(
        raw={"schema_version": "1.1"},
        source_config=BASELINE,
        experiment=SimpleNamespace(seed=0, device="cuda"),
        use_case=_use_case(protocol_id),
        data=SimpleNamespace(subset=SimpleNamespace(train_examples=1), batch_size=1),
        training=_training(max_steps=1, epochs=1, allow_tf32=False, deterministic_algorithms=False),
        static_support_entry=None,
        cat=None,
    )
    monkeypatch.setattr(runner, "_verify_worker_resolved_input", lambda *_args: status)
    monkeypatch.setattr(runner, "load_toml", lambda _path: {})
    monkeypatch.setattr(runner, "validate_resolved_config", lambda *_args, **_kwargs: config)
    monkeypatch.setattr(runner, "_preflight_native_cuda_runtime", lambda _config: None)
    monkeypatch.setattr(runner, "_preflight_lowrank_memory_fit", lambda _config: None)
    monkeypatch.setattr(runner, "_ordinary_vision_data_provenance", lambda _config: {})
    monkeypatch.setattr(
        runner,
        "replace",
        lambda value, **changes: replace(value, **changes),
    )
    workload = SimpleNamespace(
        metadata={"cat_runtime": None},
        train_loader=[object()],
        model=SimpleNamespace(),
        cat_step_for_batch=None,
        _model_provenance={"class": "SimpleNamespace", "parameters": [{}], "groups": [{}]},
    )
    monkeypatch.setattr(runner, "_build_workload", lambda _config, **_kwargs: workload)
    import experiments.training as training

    monkeypatch.setattr(training, "_planned_optimizer_steps", lambda *_args: 1)

    class FakeUnifiedMeasurements:
        """Capture constructor inputs without opening CUDA events."""

        def __init__(self, *args: object, **kwargs: object) -> None:
            del args
            calls["recorder_kwargs"] = kwargs

    import experiments.measurements as measurements

    monkeypatch.setattr(measurements, "UnifiedMeasurements", FakeUnifiedMeasurements)
    monkeypatch.setattr(training, "run_training", lambda **kwargs: calls.update(kwargs))

    runner.run_worker(
        resolved_toml=resolved,
        result_dir=result,
        evidence_mode="canonical",
        source_config=BASELINE,
    )

    kwargs = calls["recorder_kwargs"]
    assert kwargs["embedding_bytes_required"] is embedding_required
    assert kwargs["federated_bytes_required"] is federated_required


def test_worker_ordinary_provenance_records_rng_metadata(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Ordinary provenance records private RNG stream evidence."""

    result = tmp_path / "result"
    result.mkdir()
    resolved = result / "resolved.toml"
    resolved.write_text('schema_version = "1.1"\n', encoding="utf-8")
    status = initial_ordinary_status()
    calls: dict[str, object] = {}
    monkeypatch.setattr(runner, "_verify_worker_resolved_input", lambda *_args: status)
    monkeypatch.setattr(runner, "load_toml", lambda _path: {"schema_version": "1.1"})
    config = SimpleNamespace(
        raw={},
        source_config=BASELINE,
        experiment=SimpleNamespace(seed=7, device="cuda"),
        use_case=_use_case("mnist_linear"),
        data=SimpleNamespace(subset=SimpleNamespace(train_examples=1), batch_size=1),
        training=_training(max_steps=1, epochs=1, allow_tf32=False, deterministic_algorithms=False),
        cat=None,
    )
    monkeypatch.setattr(runner, "validate_resolved_config", lambda *_args, **_kwargs: config)
    monkeypatch.setattr(runner, "_preflight_native_cuda_runtime", lambda _config: None)
    monkeypatch.setattr(runner, "_preflight_lowrank_memory_fit", lambda _config: None)
    monkeypatch.setattr(runner, "_ordinary_vision_data_provenance", lambda _config: {})
    monkeypatch.setattr(
        runner,
        "replace",
        lambda value, **changes: replace(value, **changes),
    )
    workload = SimpleNamespace(
        metadata={
            "cat_runtime": None,
            "rng": {
                "child_streams": (
                    {"domain": "dataloader_order", "counters": (0,)},
                ),
            },
        },
        train_loader=[object()],
        model=SimpleNamespace(),
        cat_step_for_batch=None,
        _model_provenance={"class": "SimpleNamespace", "parameters": [{}], "groups": [{}]},
    )
    monkeypatch.setattr(runner, "_build_workload", lambda _config, **_kwargs: workload)
    import experiments.training as training

    monkeypatch.setattr(training, "_planned_optimizer_steps", lambda *_args: 1)

    class FakeUnifiedMeasurements:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

    import experiments.measurements as measurements

    monkeypatch.setattr(measurements, "UnifiedMeasurements", FakeUnifiedMeasurements)

    def fake_run_training(**kwargs: object) -> None:
        calls["terminal_metadata"] = kwargs["terminal_metadata"]

    monkeypatch.setattr(training, "run_training", fake_run_training)

    runner.run_worker(
        resolved_toml=resolved,
        result_dir=result,
        evidence_mode="canonical",
        source_config=BASELINE,
    )

    provenance = calls["terminal_metadata"].provenance
    rng = provenance["rng"]
    assert set(rng) == {
        "experiment_seed",
        "python_seeded",
        "numpy_seeded",
        "torch_seeded",
        "cuda_seeded",
        "derivation_id",
        "child_stream_domains",
        "child_stream_state_digests",
    }
    assert rng["experiment_seed"] == 7
    assert rng["python_seeded"] is True
    assert rng["numpy_seeded"] is True
    assert rng["torch_seeded"] is True
    assert rng["cuda_seeded"] is True
    assert rng["derivation_id"] == "CAT_SEED"
    assert rng["child_stream_domains"] == ["dataloader_order"]
    assert set(rng["child_stream_state_digests"]) == {"dataloader_order"}
    digest = rng["child_stream_state_digests"]["dataloader_order"]
    assert len(digest) == 64
    assert digest == digest.lower()
    assert set(digest) <= set("0123456789abcdef")


def test_worker_ordinary_provenance_records_workload_data_protocol_id(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Ordinary provenance exposes the workload data protocol identifier."""

    result = tmp_path / "result"
    result.mkdir()
    resolved = result / "resolved.toml"
    resolved.write_text('schema_version = "1.1"\n', encoding="utf-8")
    status = initial_ordinary_status()
    calls: dict[str, object] = {}
    monkeypatch.setattr(runner, "_verify_worker_resolved_input", lambda *_args: status)
    monkeypatch.setattr(runner, "load_toml", lambda _path: {"schema_version": "1.1"})
    config = SimpleNamespace(
        raw={},
        source_config=BASELINE,
        experiment=SimpleNamespace(seed=7, device="cuda"),
        use_case=_use_case("movielens_dlrm"),
        training=_training(max_steps=1, epochs=1, allow_tf32=False, deterministic_algorithms=False),
        cat=None,
    )
    monkeypatch.setattr(runner, "validate_resolved_config", lambda *_args, **_kwargs: config)
    monkeypatch.setattr(runner, "_preflight_native_cuda_runtime", lambda _config: None)
    monkeypatch.setattr(runner, "_preflight_lowrank_memory_fit", lambda _config: None)
    monkeypatch.setattr(
        runner,
        "replace",
        lambda value, **changes: SimpleNamespace(**vars(value), **changes),
    )
    workload = SimpleNamespace(
        metadata={
            "data_provenance": {"data_protocol_id": "movielens100k_u1_implicit"},
            "rng": {},
        },
        train_loader=[object()],
        model=SimpleNamespace(),
        _model_provenance={"class": "SimpleNamespace", "parameters": [{}], "groups": [{}]},
        cat_step_for_batch=None,
    )
    monkeypatch.setattr(runner, "_build_workload", lambda _config, **_kwargs: workload)
    import experiments.training as training

    monkeypatch.setattr(training, "_planned_optimizer_steps", lambda *_args: 1)

    class FakeUnifiedMeasurements:
        def __init__(self, *args: object, **kwargs: object) -> None:
            del args, kwargs

    import experiments.measurements as measurements

    monkeypatch.setattr(measurements, "UnifiedMeasurements", FakeUnifiedMeasurements)
    monkeypatch.setattr(
        training,
        "run_training",
        lambda **kwargs: calls.update({"terminal_metadata": kwargs["terminal_metadata"]}),
    )

    runner.run_worker(resolved_toml=resolved, result_dir=result, evidence_mode="canonical",
                      source_config=BASELINE)

    assert calls["terminal_metadata"].provenance["data_protocol_id"] == (
        "movielens100k_u1_implicit"
    )


@pytest.mark.parametrize(
    ("dataset", "manifest_dataset", "relative_path"),
    (
        ("MNIST", "mnist", "MNIST/provenance.json"),
        ("FashionMNIST", "fashion_mnist", "FashionMNIST/provenance.json"),
        ("CIFAR10", "cifar10", "CIFAR10/provenance.json"),
    ),
)
@pytest.mark.parametrize("installed_version", ("0.25.1", "", "   ", None))
def test_ordinary_vision_provenance_records_prepared_file_digests_and_torchvision_version(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    dataset: str,
    manifest_dataset: str,
    relative_path: str,
    installed_version: str | None,
) -> None:
    """Every ordinary vision result retains the prepared dataset identity."""

    repository_root = tmp_path / "repo"
    data_root = repository_root / "data"
    data_root.mkdir(parents=True)
    source_config = repository_root / "experiment.toml"
    source_config.write_text("source = true\n", encoding="utf-8")
    result = repository_root / "result"
    result.mkdir()
    (result / "resolved.toml").write_text("resolved = true\n", encoding="utf-8")

    if dataset == "CIFAR10":
        raw_paths = [*(f"cifar-10-batches-py/data_batch_{i}" for i in range(1, 6)),
                     "cifar-10-batches-py/test_batch", "cifar-10-batches-py/batches.meta"]
    else:
        raw_paths = [f"{dataset}/raw/{name}" for name in
                     ("train-images-idx3-ubyte", "train-labels-idx1-ubyte",
                      "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte")]
    if dataset == "CIFAR10":
        downloaded_file_digests = {path: "a" * 64 for path in raw_paths}
    else:
        for relative in raw_paths:
            raw_path = data_root / relative
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            raw_path.write_bytes(relative.encode("utf-8"))
        downloaded_file_digests = {path: sha256_file(data_root / path) for path in raw_paths}
    provenance_path = data_root / relative_path
    provenance_path.parent.mkdir(parents=True, exist_ok=True)
    provenance_path.write_text(
        json.dumps(
            {
                "dataset": manifest_dataset,
                "torchvision_version": "0.24.0",
                "downloaded_file_digests": downloaded_file_digests,
            }
        ),
        encoding="utf-8",
    )
    (data_root / "manifest.json").write_text(
        json.dumps(
            {
                "datasets": [
                    {
                        "name": manifest_dataset,
                        "relative_paths": [*raw_paths, relative_path],
                        "sha256": {**downloaded_file_digests, relative_path: (
                            "b" * 64 if dataset == "CIFAR10" else sha256_file(provenance_path))},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(runner, "REPO_ROOT", repository_root)
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", lambda **_kwargs: {})
    version_lookup = Mock(
        side_effect=(
            importlib.metadata.PackageNotFoundError("torchvision")
            if installed_version is None
            else None
        ),
        return_value=installed_version,
    )
    monkeypatch.setattr(importlib.metadata, "version", version_lookup)
    config = SimpleNamespace(
        raw={},
        source_config=Path("experiment.toml"),
        experiment=SimpleNamespace(seed=0, device="cuda"),
        data=SimpleNamespace(dataset=dataset, root="data", prepared_manifest="data/manifest.json"),
    )

    if installed_version is None or not installed_version.strip():
        with pytest.raises(ConfigError, match="(?i)torchvision"):
            runner._ordinary_terminal_metadata(config, result, initial_ordinary_status(), {})
        version_lookup.assert_called_once_with("torchvision")
        return

    metadata = runner._ordinary_terminal_metadata(config, result, initial_ordinary_status(), {})

    assert metadata.provenance["downloaded_file_digests"] == downloaded_file_digests
    assert metadata.provenance["torchvision_version"] == installed_version
    version_lookup.assert_called_once_with("torchvision")


@pytest.mark.parametrize("dataset,manifest_name", [("MNIST", "mnist"), ("FashionMNIST", "fashion_mnist"),
                                                  ("CIFAR10", "cifar10")])
@pytest.mark.parametrize("damage", ["empty", "missing", "extra", "malformed", "conflicting",
                                    "wrong_dataset", "manifest_missing_hashes", "manifest_bad_hash"])
def test_ordinary_vision_provenance_rejects_invalid_digest_evidence(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, dataset: str, manifest_name: str, damage: str,
        ) -> None:
    """Reject missing or inconsistent prepared digests against the recorded manifest."""
    root = tmp_path / "data"
    if dataset == "CIFAR10":
        raw = [*(f"cifar-10-batches-py/data_batch_{i}" for i in range(1, 6)),
               "cifar-10-batches-py/test_batch", "cifar-10-batches-py/batches.meta"]
    else:
        raw = [f"{dataset}/raw/{name}" for name in ("train-images-idx3-ubyte", "train-labels-idx1-ubyte",
                                                    "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte")]
    if dataset == "CIFAR10":
        digests = {path: "a" * 64 for path in raw}
    else:
        for relative_path in raw:
            raw_path = root / relative_path
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            raw_path.write_bytes(relative_path.encode("utf-8"))
        digests = {path: sha256_file(root / path) for path in raw}
    prepared = {"dataset": manifest_name, "torchvision_version": "0.24.0",
                "downloaded_file_digests": dict(digests)}
    relative = f"{dataset}/provenance.json"
    entry = {"name": manifest_name, "relative_paths": [*raw, relative],
             "sha256": {**digests, relative: "b" * 64}}
    if damage == "empty":
        prepared["downloaded_file_digests"] = {}
    elif damage == "missing":
        del prepared["downloaded_file_digests"][raw[0]]
    elif damage == "extra":
        prepared["downloaded_file_digests"]["extra"] = "a" * 64
    elif damage == "malformed":
        prepared["downloaded_file_digests"][raw[0]] = "A" * 64
    elif damage == "conflicting":
        prepared["downloaded_file_digests"][raw[0]] = "b" * 64
    elif damage == "wrong_dataset":
        prepared["dataset"] = "other"
    elif damage == "manifest_missing_hashes":
        del entry["sha256"]
    else:
        entry["sha256"][raw[0]] = "bad"
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(prepared), encoding="utf-8")
    if dataset != "CIFAR10" and "sha256" in entry:
        entry["sha256"][relative] = sha256_file(path)
    (root / "manifest.json").write_text(json.dumps({"datasets": [entry]}), encoding="utf-8")
    monkeypatch.setattr(importlib.metadata, "version", lambda _name: "0.25.1")
    config = SimpleNamespace(data=SimpleNamespace(dataset=dataset, root=str(root), prepared_manifest=str(root / "manifest.json")))
    with pytest.raises(ConfigError, match="prepared-data"):
        runner._ordinary_vision_data_provenance(config)


def _vision_cpu_worker_setup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[Path, Path, Path, Mock, Mock, list[Mock]]:
    """Build a real Fashion worker input with CPU-only execution boundaries."""
    import experiments.workloads._reference as reference

    source = Path("configs/test-suite/fashion_mlp/baseline_torch/experiment.toml")
    config = load_and_validate_config(source)
    repository = tmp_path / "repo"
    copy = repository / source
    copy.parent.mkdir(parents=True)
    copy.write_bytes(source.read_bytes())
    result = repository / "result"
    result.mkdir()
    resolved = result / "resolved.toml"
    resolved.write_bytes(serialize_resolved_toml_utf8(config.raw))
    write_ordinary_status(result, initial_ordinary_status())
    monkeypatch.setattr(runner, "REPO_ROOT", repository)
    identity = Mock(return_value={"test": "cpu"})
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", identity)
    seed = Mock(side_effect=RuntimeError("seed boundary sentinel"))
    monkeypatch.setattr(reference, "seed_process", seed)
    boundaries = []
    for name in ("_preflight_native_cuda_runtime", "_preflight_lowrank_memory_fit", "_build_workload"):
        boundary = Mock(side_effect=AssertionError(f"unexpected {name}"))
        monkeypatch.setattr(runner, name, boundary)
        boundaries.append(boundary)
    monkeypatch.setattr(importlib.metadata, "version", lambda _name: "0.25.1")
    return source, result, resolved, identity, seed, boundaries


def test_vision_metadata_failure_unreadable_manifest(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """An unreadable prepared manifest fails with a persisted empty prefix."""
    source, result, resolved, identity, seed, boundaries = _vision_cpu_worker_setup(monkeypatch, tmp_path)
    with pytest.raises(ConfigError, match="prepared-data manifest") as captured:
        runner.run_worker(resolved_toml=resolved, result_dir=result, evidence_mode="canonical", source_config=source)
    status = load_ordinary_status(result)
    assert status.state == "failed"
    assert status.failure_stage == "data"
    assert status.completed_global_step == -1
    assert status.failed_section is None
    assert status.exception_type == type(captured.value).__name__
    assert status.exception_message == str(captured.value)
    identity.assert_called_once()
    seed.assert_not_called()
    for boundary in boundaries:
        boundary.assert_not_called()
    assert {path.name for path in result.iterdir()} == {"resolved.toml", "status.json"}


def _assert_vision_metadata_failure_or_seed_boundary(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, empty: bool,
        ) -> None:
    """Publish invalid digest failure or reach only the substituted seed boundary."""
    source, result, resolved, identity, seed, boundaries = _vision_cpu_worker_setup(monkeypatch, tmp_path)
    root = result.parent / "data"
    relative = "FashionMNIST/provenance.json"
    raw = [f"FashionMNIST/raw/{name}" for name in ("train-images-idx3-ubyte", "train-labels-idx1-ubyte",
                                                    "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte")]
    for relative_path in raw:
        raw_path = root / relative_path
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_bytes(relative_path.encode("utf-8"))
    digests = {path: sha256_file(root / path) for path in raw}
    provenance = root / relative
    provenance.parent.mkdir(parents=True, exist_ok=True)
    provenance.write_text(json.dumps({"dataset": "fashion_mnist", "torchvision_version": "0.24.0",
                                      "downloaded_file_digests": {} if empty else digests}), encoding="utf-8")
    (root / "manifest.json").write_text(json.dumps({"datasets": [{"name": "fashion_mnist",
        "relative_paths": [*raw, relative], "sha256": {**digests, relative: sha256_file(provenance)}}]}), encoding="utf-8")
    expected_type = ConfigError if empty else RuntimeError
    with pytest.raises(expected_type) as captured:
        runner.run_worker(resolved_toml=resolved, result_dir=result, evidence_mode="canonical", source_config=source)
    status = load_ordinary_status(result)
    assert status.state == "failed"
    assert status.completed_global_step == -1
    assert status.failed_section is None
    assert status.exception_type == type(captured.value).__name__
    assert status.exception_message == str(captured.value)
    identity.assert_called_once()
    if empty:
        assert "prepared-data" in str(captured.value)
        assert status.failure_stage == "data"
        seed.assert_not_called()
    else:
        assert captured.value is seed.side_effect
        seed.assert_called_once()
    for boundary in boundaries:
        boundary.assert_not_called()
    assert {path.name for path in result.iterdir()} == {"resolved.toml", "status.json"}


def test_vision_metadata_failure_empty_digest(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Publish the failure when prepared digest evidence is empty."""
    _assert_vision_metadata_failure_or_seed_boundary(monkeypatch, tmp_path, True)


def test_vision_metadata_failure_valid_control(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Valid evidence reaches the substituted seed boundary."""
    _assert_vision_metadata_failure_or_seed_boundary(monkeypatch, tmp_path, False)


def _assert_vision_publication_failure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, after_write: bool) -> None:
    """Keep both exceptions when the ordinary status publisher fails."""
    import traceback

    source, result, resolved, identity, seed, boundaries = _vision_cpu_worker_setup(monkeypatch, tmp_path)
    real_finalize = runner.finalize_ordinary_failed_result
    publication_error = OSError("status publication sentinel")
    def publish(*args: object, **kwargs: object) -> None:
        if after_write:
            real_finalize(*args, **kwargs)
        raise publication_error
    finalizer = Mock(side_effect=publish)
    monkeypatch.setattr(runner, "finalize_ordinary_failed_result", finalizer)
    with pytest.raises(ConfigError, match="prepared-data manifest") as captured:
        runner.run_worker(resolved_toml=resolved, result_dir=result, evidence_mode="canonical", source_config=source)
    finalizer.assert_called_once()
    assert captured.value is finalizer.call_args.kwargs["exception"]
    assert captured.value.__cause__ is publication_error
    rendered = "".join(traceback.format_exception(captured.value))
    assert "OSError: status publication sentinel" in rendered
    assert "ConfigError: ordinary vision prepared-data manifest is unreadable" in rendered
    status = load_ordinary_status(result)
    assert status.state == ("failed" if after_write else "running")
    assert status.completed_global_step == -1
    if after_write:
        assert status.failure_stage == "data"
        assert status.exception_type == type(captured.value).__name__
        assert status.exception_message == str(captured.value)
    identity.assert_called_once()
    seed.assert_not_called()
    for boundary in boundaries:
        boundary.assert_not_called()
    assert {path.name for path in result.iterdir()} == {"resolved.toml", "status.json"}


def test_vision_metadata_failure_publication_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep the original error when status publication fails before writing."""
    _assert_vision_publication_failure(monkeypatch, tmp_path, False)


def test_vision_metadata_failure_publication_after_write(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep both errors when status publication fails after writing."""
    _assert_vision_publication_failure(monkeypatch, tmp_path, True)


@pytest.mark.parametrize("dataset,manifest_name", [("MNIST", "mnist"), ("FashionMNIST", "fashion_mnist"),
                                                  ("CIFAR10", "cifar10")])
@pytest.mark.parametrize("path_case", ["alternate", "traversal", "absolute", "duplicate", "nonstring",
                                      "nonfinal", "valid"])
def test_ordinary_vision_provenance_rejects_path_before_read(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, dataset: str, manifest_name: str, path_case: str,
        ) -> None:
    """Only a canonical manifest may cause the canonical provenance file to be read."""
    root = tmp_path / "data"
    root.mkdir()
    if dataset == "CIFAR10":
        raw = [*(f"cifar-10-batches-py/data_batch_{i}" for i in range(1, 6)),
               "cifar-10-batches-py/test_batch", "cifar-10-batches-py/batches.meta"]
    else:
        raw = [f"{dataset}/raw/{name}" for name in ("train-images-idx3-ubyte", "train-labels-idx1-ubyte",
                                                    "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte")]
    canonical = f"{dataset}/provenance.json"
    if dataset == "CIFAR10":
        digests = {path: "a" * 64 for path in raw}
    else:
        for relative_path in raw:
            raw_path = root / relative_path
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            raw_path.write_bytes(relative_path.encode("utf-8"))
        digests = {path: sha256_file(root / path) for path in raw}
    provenance = root / canonical
    provenance.parent.mkdir(parents=True, exist_ok=True)
    provenance.write_text(json.dumps({"dataset": manifest_name, "torchvision_version": "0.24.0",
                                      "downloaded_file_digests": digests}), encoding="utf-8")
    paths: list[object] = [*raw, canonical]
    if path_case == "alternate":
        paths[-1] = "alternate.json"
    elif path_case == "traversal":
        paths[-1] = "../alternate.json"
    elif path_case == "absolute":
        paths[-1] = str(tmp_path / "alternate.json")
    elif path_case == "duplicate":
        paths.insert(0, raw[0])
    elif path_case == "nonstring":
        paths[-1] = 123
    elif path_case == "nonfinal":
        paths = [canonical, *raw]
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps({"datasets": [{"name": manifest_name, "relative_paths": paths,
        "sha256": {**digests, canonical: ("b" * 64 if dataset == "CIFAR10" else sha256_file(provenance))}}]}), encoding="utf-8")
    import builtins
    import os
    original_open = builtins.open
    reads: list[str] = []
    manifest_name = os.path.normcase(os.fspath(runner._os_path(manifest)))
    provenance_name = os.path.normcase(os.fspath(runner._os_path(provenance)))
    def read(path: object, *args: object, **kwargs: object) -> object:
        name = os.path.normcase(os.fspath(path))
        reads.append(name)
        if name != manifest_name and (path_case != "valid" or name != provenance_name):
            raise AssertionError(f"unexpected provenance read: {name}")
        return original_open(path, *args, **kwargs)
    monkeypatch.setattr(importlib.metadata, "version", lambda _name: "0.25.1")
    config = SimpleNamespace(data=SimpleNamespace(dataset=dataset, root=str(root), prepared_manifest=str(manifest)))
    with monkeypatch.context() as context:
        context.setattr(builtins, "open", read)
        if path_case == "valid":
            assert runner._ordinary_vision_data_provenance(config) == {
                "downloaded_file_digests": digests, "torchvision_version": "0.25.1"}
            assert reads == [manifest_name, provenance_name]
        else:
            with pytest.raises(ConfigError, match="prepared-data"):
                runner._ordinary_vision_data_provenance(config)
            assert reads == [manifest_name]


def test_nonvision_provenance_does_not_query_torchvision_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    version_lookup = Mock(side_effect=AssertionError("unexpected torchvision lookup"))
    monkeypatch.setattr(importlib.metadata, "version", version_lookup)
    config = SimpleNamespace(data=SimpleNamespace(dataset="MovieLens100K"))

    assert runner._ordinary_vision_data_provenance(config) == {}
    version_lookup.assert_not_called()


def test_training_batches_defers_iterator_creation_until_consumed() -> None:
    class Loader:
        iterated = False

        def __len__(self):
            return 1

        def __iter__(self):
            self.iterated = True
            yield "batch"

    loader = Loader()
    config = SimpleNamespace(training=_training(max_steps=1, epochs=1, allow_tf32=False, deterministic_algorithms=False))

    batches = runner._training_batches(loader, config)

    assert loader.iterated is False
    assert list(batches) == ["batch"]
    assert loader.iterated is True


def test_training_batches_does_not_exceed_the_epoch_horizon() -> None:
    class Loader:
        def __len__(self):
            return 2

        def __iter__(self):
            yield from ("epoch_batch_0", "epoch_batch_1")

    config = SimpleNamespace(
        training=_training(max_steps=3, epochs=1, allow_tf32=False, deterministic_algorithms=False)
    )

    assert list(runner._training_batches(Loader(), config)) == [
        "epoch_batch_0",
        "epoch_batch_1",
    ]


def _write_worker_input(source_config: Path, result: Path) -> Path:
    config = load_and_validate_config(source_config)
    resolved = serialize_resolved_toml_utf8(config.raw)
    result.mkdir(parents=True)
    resolved_path = result / "resolved.toml"
    resolved_path.write_bytes(resolved)
    write_ordinary_status(
        result,
        initial_ordinary_status(),
    )
    return resolved_path


def test_runner_has_no_full_training_profiler_capture() -> None:
    source = inspect.getsource(runner)

    assert "profile" + "_replay" not in source
    assert "_run_flop" + "_counting_capture" not in source
    assert "run_ncu" + "_application_replay" not in source


def test_federated_failure_does_not_fabricate_client_prefix_without_evidence() -> None:
    """Generic CAT reports cannot invent a federated committed prefix."""

    source = inspect.getsource(runner.run_worker)
    assert "client_local_prefix={str(client): 1 for client in range(4)}" not in source
    assert "completed_round=last_completed" not in source


def test_ordinary_entrypoint_is_one_literal_trajectory_without_child_or_join_logic() -> None:
    """The ordinary entrypoint accepts one path and does not coordinate other conditions."""

    source = inspect.getsource(runner.run_experiment)

    for forbidden in (
        ".glob(",
        ".rglob(",
        "run_ncu",
        "_run_flop",
        "baseline",
        "control",
        "join(",
    ):
        assert forbidden not in source.lower()
    assert source.count("launch_fresh_worker(") == 1


def test_worker_initialisation_has_no_policy_or_profiler_gate() -> None:
    """The fresh worker owns execution setup without loading external run gates."""

    source = inspect.getsource(runner.run_worker).lower()

    for forbidden in ("policy plan", "run certificate", "expected-kernel", "profiler"):
        assert forbidden not in source


def test_ordinary_training_has_no_timeline_qualification_admission_path() -> None:
    """Optional profiler qualification remains outside ordinary execution admission."""

    source = (inspect.getsource(runner.run_experiment) + inspect.getsource(runner.run_worker)).lower()

    for forbidden in ("run_ncu", "run_nsys", "nsys", "ncu", "qualification"):
        assert forbidden not in source


@pytest.mark.parametrize("inherited_threads", ["1", "32"])
def test_launch_fresh_worker_uses_repository_and_source_pythonpath(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    inherited_threads: str,
) -> None:
    captured: dict[str, object] = {}
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", inherited_threads)
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "caller-cache"))

    def fake_run_bounded(argv, *, role, cwd, check, text, env, timeout_seconds):
        captured.update(
            argv=argv,
            role=role,
            cwd=cwd,
            check=check,
            text=text,
            env=env,
            timeout_seconds=timeout_seconds,
        )
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(runner, "run_bounded", fake_run_bounded)
    completed = runner.launch_fresh_worker(
        resolved_toml_path=tmp_path / "resolved.toml",
        result_dir=tmp_path / "result",
    )

    assert completed.returncode == 0
    assert captured["cwd"] == runner.REPO_ROOT
    assert captured["check"] is True
    assert captured["role"] == "ordinary experiment worker"
    assert captured["timeout_seconds"] is None
    assert str(runner.SRC_ROOT) in captured["env"]["PYTHONPATH"]
    assert captured["env"]["OPENBLAS_NUM_THREADS"] == "8"
    assert "TORCH_EXTENSIONS_DIR" not in captured["env"]


def test_launch_fresh_worker_passes_configured_timeout(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured: dict[str, object] = {}

    def fake_run_bounded(argv, *, role, cwd, check, text, env, timeout_seconds):
        captured["timeout_seconds"] = timeout_seconds
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(runner, "run_bounded", fake_run_bounded)
    runner.launch_fresh_worker(
        resolved_toml_path=tmp_path / "resolved.toml",
        result_dir=tmp_path / "result",
        worker_timeout_seconds=300,
    )

    assert captured["timeout_seconds"] == 300


def test_notebook_worker_timeout_reads_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Notebook execution supplies a positive worker deadline when requested."""

    monkeypatch.setenv(runner.NOTEBOOK_WORKER_TIMEOUT_ENVIRONMENT, "270")

    assert runner._notebook_worker_timeout_seconds() == 270.0


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "invalid"])
def test_notebook_worker_timeout_rejects_invalid_environment(
    monkeypatch: pytest.MonkeyPatch,
    value: str,
) -> None:
    """Notebook execution rejects unusable worker deadlines."""

    monkeypatch.setenv(runner.NOTEBOOK_WORKER_TIMEOUT_ENVIRONMENT, value)

    with pytest.raises(ValueError, match="must be a positive number"):
        runner._notebook_worker_timeout_seconds()


def test_private_worker_identity_uses_worker_lookup_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    repository_root = tmp_path / "repo"
    source = repository_root / "configs" / "example.toml"
    destination = repository_root / "temp" / "tests" / "result"
    source.parent.mkdir(parents=True)
    source.write_text("schema_version = '1.1'\n", encoding="utf-8")
    identity_root = repository_root / "temp" / "runner_identity"
    monkeypatch.setattr(runner, "REPO_ROOT", repository_root)
    monkeypatch.setattr(runner, "WORKER_IDENTITY_ROOT", identity_root)

    identity_path = runner._write_private_worker_identity(destination, Path("configs/example.toml"), "digest")
    relative_result = destination.resolve().relative_to(repository_root.resolve()).as_posix()
    key = hashlib.sha256(relative_result.encode("utf-8")).hexdigest()

    assert identity_path == identity_root / f"runner__{key}.json"
    assert identity_path.is_file()


def test_repo_relative_file_rejects_discovery_escape_and_non_config_paths(
    repository_root: Path,
) -> None:
    with pytest.raises(ConfigError, match="directory discovery is unsupported"):
        runner._repo_relative_file(repository_root / "configs")
    with pytest.raises(ConfigError, match="inside the repository"):
        runner._repo_relative_file(repository_root.parent / "outside.toml")
    with pytest.raises(ConfigError, match="under configs"):
        runner._repo_relative_file(repository_root / "pyproject.toml")


@pytest.mark.parametrize(
                        "source",
                        (
                            "configs/test-suite/linear_mnist/reference_condition/experiment.toml",
                            "configs/paper-suite/synthetic_gradient_variance/full_exact_sgd/seed0/experiment.toml",
                            "configs/diagnostics/temporal_fill/linear_mnist/zero/seed0/experiment.toml",
                        ),
                        )
def test_repo_relative_file_accepts_declared_config_roots(source: str) -> None:
    """Admit an existing scientific TOML from each declared input tree."""

    assert runner._repo_relative_file(source) == Path(source)


@pytest.mark.parametrize(
                        "source",
                        (
                            "temp/tests/pytest_tmp_path/case/experiment.toml",
                            "tests/experiment.toml",
                            "configs/bad/experiment.toml",
                            "configs/test-suite-other/experiment.toml",
                            "other/experiment.toml",
                        ),
                        )
def test_repo_relative_file_rejects_undeclared_config_roots(
                                                        source: str,
                                                        tmp_path: Path,
                                                        monkeypatch: pytest.MonkeyPatch,
                                                        ) -> None:
    """Reject existing TOMLs outside declared roots before parsing content."""

    repo_root = tmp_path / "repo"
    config = repo_root / source
    config.parent.mkdir(parents=True)
    config.write_text("not valid TOML", encoding="utf-8")
    monkeypatch.setattr(runner, "REPO_ROOT", repo_root)

    with pytest.raises(ConfigError, match="under configs/test-suite, configs/paper-suite or configs/diagnostics"):
        runner._repo_relative_file(source)


def test_artifact_bindings_are_closed_and_digest_checked() -> None:
    valid = {
        "teacher_snapshot": {
            "path": "outputs/notebooks/cifar10_kd/teacher/snapshots/cifar10_kd_epoch_1_step_000000000003.pt",
            "sha256": "a" * 64,
            "producer_resolved_toml_sha256": "b" * 64,
        }
    }
    assert runner._validate_artifact_bindings(valid) == valid

    with pytest.raises(ConfigError, match="unsupported artifact binding role"):
        runner._validate_artifact_bindings({"checkpoint": valid["teacher_snapshot"]})
    escaped = {"teacher_snapshot": {**valid["teacher_snapshot"], "path": "../snapshots/teacher_final.pt"}}
    with pytest.raises(ConfigError, match="repository-relative"):
        runner._validate_artifact_bindings(escaped)
    bad_digest = {"teacher_snapshot": {**valid["teacher_snapshot"], "sha256": "A" * 64}}
    with pytest.raises(ConfigError, match="lowercase SHA-256"):
        runner._validate_artifact_bindings(bad_digest)


def test_baseline_and_diagnostic_runs_do_not_require_flop_manifest(
    monkeypatch: pytest.MonkeyPatch,
    repository_root: Path,
) -> None:
    """Non-claim-bearing routes are outside the FLOP-validation gate."""

    result = repository_root / "temp" / "tests" / f"baseline_no_flop_manifest_{uuid4().hex}"
    monkeypatch.setattr(runner, "result_path", lambda *_args, **_kwargs: result.relative_to(repository_root))

    def launch_worker(**_kwargs: object) -> subprocess.CompletedProcess[str]:
        result.mkdir(parents=True, exist_ok=True)
        (result / "resolved.toml").write_text("schema_version = '1.1'\n", encoding="utf-8")
        write_ordinary_status(result, initial_ordinary_status())
        (result / "provenance.json").write_text("{}\n", encoding="utf-8")
        (result / "summary.json").write_text("{}\n", encoding="utf-8")
        (result / "steps.jsonl").write_text("", encoding="utf-8")
        (result / "metrics.jsonl").write_text("", encoding="utf-8")
        return subprocess.CompletedProcess(["worker"], 0)

    monkeypatch.setattr(runner, "launch_fresh_worker", launch_worker)
    monkeypatch.setattr(runner, "verify_ordinary_reusable_or_block", lambda destination, **_kwargs: Path(destination))
    monkeypatch.setattr(runner, "_verify_ordinary_vision_loaded_identity", lambda *_args: None)
    monkeypatch.setattr(runner, "_validate_vision_snapshot_index", lambda *_args, **_kwargs: None)

    assert runner.run_experiment(BASELINE, "outputs/notebooks/use_cases/mnist/linear") == result


def test_heldout_producer_required_artifacts_include_each_snapshot() -> None:
    """Held-out producer reuse requires the index and declared snapshots."""

    config = SimpleNamespace(
        use_case=_use_case("heldout_linear_mnist"),
        training=_training(snapshot_role="heldout_gradient_producer", snapshot_epochs=(1, 2)),
    )

    artifacts = runner._ordinary_required_artifacts_for_config(config)

    assert "snapshots/" in artifacts
    assert "snapshots/index.json" in artifacts
    assert "snapshots/epoch_001.pt" in artifacts
    assert "snapshots/epoch_002.pt" in artifacts


def test_kd_teacher_required_artifacts_include_final_snapshot() -> None:
    config = SimpleNamespace(
        use_case=_use_case("cifar10_kd"),
        control=SimpleNamespace(kind="teacher_prerequisite"),
        data=SimpleNamespace(batch_size=512, subset=SimpleNamespace(train_examples=1025)),
        training=SimpleNamespace(epochs=1, max_steps=3),
    )

    artifacts = runner._ordinary_required_artifacts_for_config(config)

    assert "snapshots/" in artifacts
    assert "snapshots/index.json" in artifacts
    assert "snapshots/teacher_final.pt" not in artifacts


def test_non_student_required_artifacts_keep_base_contract() -> None:
    """Generic ordinary reuse does not accept Student-MNIST49 root files."""

    config = SimpleNamespace(use_case=_use_case("synthetic_gradient_variance"))

    artifacts = runner._ordinary_required_artifacts_for_config(config)

    assert artifacts == runner.ordinary_required_artifacts()
    assert "non_gaussian.csv" not in artifacts


def test_protocol_byte_required_artifacts_are_protocol_specific() -> None:
    """Only the two byte protocols require their byte summary files."""

    movielens = runner._ordinary_required_artifacts_for_config(
        SimpleNamespace(use_case=_use_case("movielens_dlrm"))
    )
    federated = runner._ordinary_required_artifacts_for_config(
        SimpleNamespace(use_case=_use_case("federated_cifar10_resnet18"))
    )
    generic = runner._ordinary_required_artifacts_for_config(
        SimpleNamespace(use_case=_use_case("synthetic_gradient_variance"))
    )

    assert "embedding_bytes/" in movielens
    assert "embedding_bytes/summary.json" in movielens
    assert "federated_bytes/summary.json" not in movielens
    assert "federated_bytes/" in federated
    assert "federated_bytes/summary.json" in federated
    assert "embedding_bytes/summary.json" not in federated
    assert "embedding_bytes/summary.json" not in generic
    assert "federated_bytes/summary.json" not in generic



def test_worker_additional_artifacts_preserve_workload_paths() -> None:
    """Runner-owned binding files join workload-owned extra artefacts."""

    workload = SimpleNamespace(additional_artifacts=("resource.json",))

    runner._add_workload_additional_artifacts(workload, (runner.INPUT_BINDINGS_FILENAME,))

    assert workload.additional_artifacts == (
        "resource.json",
        runner.INPUT_BINDINGS_FILENAME,
    )


@pytest.mark.parametrize(
    "estimator_name",
    (
        "zero",
        "known_law_conditional",
        "warmup_historical_mean",
        "last_exact",
        "cumulative_mean",
        "ema",
        "max_lookback_mean",
    ),
)
def test_non_applicable_estimators_do_not_require_root_evidence(estimator_name: str) -> None:
    """Analytic and temporal estimators do not require learned roots."""

    config = SimpleNamespace(
        use_case=_use_case("synthetic_gradient_variance"),
        cat={"estimator": {"name": estimator_name}},
    )

    artifacts = runner._ordinary_required_artifacts_for_config(config)

    assert "estimator_health.jsonl" not in artifacts
    assert "psd_report.json" not in artifacts


@pytest.mark.parametrize(
    ("protocol_id", "included", "excluded"),
    (
        (
            "movielens_dlrm",
            "embedding_bytes/summary.json",
            "federated_bytes/summary.json",
        ),
        (
            "federated_cifar10_resnet18",
            "federated_bytes/summary.json",
            "embedding_bytes/summary.json",
        ),
    ),
)
def test_run_experiment_reuse_uses_protocol_byte_required_artifacts(
    monkeypatch: pytest.MonkeyPatch,
    repository_root: Path,
    protocol_id: str,
    included: str,
    excluded: str,
) -> None:
    """Reuse checks receive the protocol byte artefact contract."""

    config = SimpleNamespace(
        raw={"schema_version": "1.1"},
        use_case=_use_case(protocol_id),
        cat=None,
        quantum=None,
        training=_training(),
        experiment=SimpleNamespace(seed=0, device="cuda"),
        diagnostic=None,
    )
    result = repository_root / "temp" / "tests" / f"protocol_byte_reuse_{uuid4().hex}"
    result.mkdir(parents=True)
    captured: dict[str, object] = {}
    monkeypatch.setattr(runner, "_validate_run_output_root", lambda _path: Path("outputs/notebooks/test"))
    monkeypatch.setattr(runner, "resolve_extends", lambda _path, document: document)
    monkeypatch.setattr(runner, "load_toml", lambda _path: {})
    monkeypatch.setattr(runner, "validate_resolved_config", lambda *_args, **_kwargs: config)
    monkeypatch.setattr(runner, "serialize_resolved_toml_utf8", lambda _raw: b"resolved")
    monkeypatch.setattr(runner, "result_path", lambda *_args, **_kwargs: result.relative_to(repository_root))
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", lambda **_kwargs: {"test": "protocol-byte"})
    monkeypatch.setattr(
        runner,
        "verify_ordinary_reusable_or_block",
        lambda destination, **kwargs: captured.update(kwargs) or Path(destination),
    )

    assert runner.run_experiment(BASELINE, "outputs/notebooks/test") == result

    artifacts = captured["required_artifacts"]
    assert included in artifacts
    assert excluded not in artifacts


def test_quantum_required_artifacts_include_shot_summary() -> None:
    """Quantum ordinary reuse requires the shot root and summary file."""

    config = SimpleNamespace(
        use_case=_use_case("quantum_vqc_vine_252"),
        quantum={"shots": 128},
    )

    artifacts = runner._ordinary_required_artifacts_for_config(config)

    assert "shots/" in artifacts
    assert "shots/summary.json" in artifacts


def test_quantum_vine_required_artifacts_include_scheduled_snapshot_evidence() -> None:
    """Quantum-vine reuse accepts its deliberate final scientific snapshot."""

    config = SimpleNamespace(
        use_case=_use_case("quantum_vqc_vine_252"),
        quantum={"shots": 128},
    )

    artifacts = runner._ordinary_required_artifacts_for_config(config)

    assert "snapshots/" in artifacts
    assert "snapshots/index.json" in artifacts


def test_non_quantum_required_artifacts_do_not_accept_shots() -> None:
    """Non-quantum ordinary reuse does not require shot artefacts."""

    config = SimpleNamespace(
        use_case=_use_case("synthetic_gradient_variance"),
        quantum=None,
    )

    artifacts = runner._ordinary_required_artifacts_for_config(config)

    assert "shots/" not in artifacts
    assert "shots/summary.json" not in artifacts


@pytest.mark.parametrize(
    "protocol_id",
    ("transformer_wikitext2", "moe_wikitext2"),
)
def test_language_protocols_require_language_activity_artifacts(protocol_id: str) -> None:
    """Transformer and MoE ordinary reuse require language activity."""

    config = SimpleNamespace(use_case=_use_case(protocol_id))

    artifacts = runner._ordinary_required_artifacts_for_config(config)

    assert "language_activity/" in artifacts


def test_non_language_protocols_do_not_require_language_activity_artifacts() -> None:
    """Non-language ordinary reuse does not require language activity."""

    config = SimpleNamespace(use_case=_use_case("synthetic_gradient_variance"))

    artifacts = runner._ordinary_required_artifacts_for_config(config)

    assert "language_activity/" not in artifacts


def test_non_heldout_producer_does_not_require_snapshot_root() -> None:
    """Plain held-out ordinary configs keep the base contract."""

    config = SimpleNamespace(
        use_case=_use_case("heldout_linear_mnist"),
        training=_training(),
    )

    artifacts = runner._ordinary_required_artifacts_for_config(config)

    assert "snapshot_completion.jsonl" not in artifacts
    assert "snapshots/" not in artifacts
    assert "snapshots/index.json" not in artifacts


@pytest.mark.parametrize(("max_steps", "expected_snapshots"), [(32, False), (235, True)])
def test_scheduled_snapshot_required_artifacts_include_saved_evidence(
    monkeypatch: pytest.MonkeyPatch,
    repository_root: Path,
    max_steps: int,
    expected_snapshots: bool,
) -> None:
    """Route snapshot requirements using validated horizons with isolated validators."""

    document = dict(runner.resolve_extends(BASELINE, runner.load_toml(BASELINE)))
    document["training"]["max_steps"] = max_steps
    config = runner.validate_resolved_config(document, source_config=BASELINE)
    result = repository_root / "temp" / "tests" / f"scheduled_snapshot_reuse_{uuid4().hex}"
    result.mkdir(parents=True)
    captured: dict[str, object] = {}

    def fail_build_workload(_config: object) -> object:
        """Fail if parent reuse reads workload metadata."""

        raise AssertionError("parent reuse built workload metadata")

    monkeypatch.setattr(runner, "_build_workload", fail_build_workload)
    monkeypatch.setattr(runner, "_validate_run_output_root", lambda _path: Path("outputs/notebooks/test"))
    monkeypatch.setattr(runner, "resolve_extends", lambda _path, document: document)
    monkeypatch.setattr(runner, "load_toml", lambda _path: {})
    monkeypatch.setattr(runner, "validate_resolved_config", lambda *_args, **_kwargs: config)
    monkeypatch.setattr(runner, "serialize_resolved_toml_utf8", lambda _raw: b"resolved")
    monkeypatch.setattr(runner, "result_path", lambda *_args, **_kwargs: result.relative_to(repository_root))
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", lambda **_kwargs: {"test": "scheduled"})
    monkeypatch.setattr(runner, "_preflight_vision_result_containment",
                        lambda *_args, **_kwargs: captured.update(containment=True))
    monkeypatch.setattr(runner, "_verify_ordinary_vision_loaded_identity", lambda *_args: None)
    monkeypatch.setattr(runner, "_validate_vision_snapshot_index",
                        lambda *_args, **_kwargs: captured.update(index=True))
    monkeypatch.setattr(
        runner,
        "verify_ordinary_reusable_or_block",
        lambda destination, **kwargs: captured.update(kwargs) or Path(destination),
    )

    assert runner.run_experiment(BASELINE, "outputs/notebooks/test") == result

    artifacts = captured["required_artifacts"]
    assert captured["containment"] is True
    assert captured["index"] is True
    assert ("snapshots/" in artifacts) is expected_snapshots
    assert ("snapshots/index.json" in artifacts) is expected_snapshots


def test_run_experiment_uses_heldout_producer_required_artifacts_for_reuse(
    monkeypatch: pytest.MonkeyPatch,
    repository_root: Path,
) -> None:
    """Existing held-out producer reuse uses exact snapshot artefacts."""

    config = SimpleNamespace(
        raw={"schema_version": "1.1"},
        use_case=_use_case("heldout_linear_mnist"),
        training=_training(snapshot_role="heldout_gradient_producer", snapshot_epochs=(1, 2)),
        experiment=SimpleNamespace(seed=0, device="cuda"),
        diagnostic=None,
    )
    result = repository_root / "temp" / "tests" / f"heldout_producer_reuse_{uuid4().hex}"
    result.mkdir(parents=True)
    captured: dict[str, object] = {}
    monkeypatch.setattr(runner, "_validate_run_output_root", lambda _path: Path("outputs/notebooks/test"))
    monkeypatch.setattr(runner, "resolve_extends", lambda _path, document: document)
    monkeypatch.setattr(runner, "load_toml", lambda _path: {"schema_version": "1.1"})
    monkeypatch.setattr(runner, "validate_resolved_config", lambda *_args, **_kwargs: config)
    monkeypatch.setattr(runner, "serialize_resolved_toml_utf8", lambda _raw: b"resolved")
    monkeypatch.setattr(runner, "result_path", lambda *_args, **_kwargs: result.relative_to(repository_root))
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", lambda **_kwargs: {"test": "heldout"})
    monkeypatch.setattr(
        runner,
        "verify_ordinary_reusable_or_block",
        lambda destination, **kwargs: captured.update(kwargs) or Path(destination),
    )
    outputs.write_json_atomic(result / "provenance.json", {})
    _finalize_ordinary_status(result, initial_ordinary_status(), state="completed", completed_global_step=0)
    monkeypatch.setattr(outputs, "validate_heldout_producer_snapshots", lambda *_args, **_kwargs: None)

    assert runner.run_experiment(HELDOUT.parent.parent / "producer/experiment.toml", "outputs/notebooks/test") == result

    artifacts = captured["required_artifacts"]
    assert "snapshots/" in artifacts
    assert "snapshots/index.json" in artifacts
    assert "snapshots/epoch_001.pt" in artifacts
    assert "snapshots/epoch_002.pt" in artifacts


def test_heldout_producer_reuse_rejects_empty_index(
    monkeypatch: pytest.MonkeyPatch, repository_root: Path, tmp_path: Path,
) -> None:
    """The producer reuse boundary rejects an empty but readable index."""

    from experiments.workloads.mnist import MNISTLinear

    resolved = b'[use_case]\nprotocol_id = "heldout_linear_mnist"\n'
    digest = __import__("hashlib").sha256(resolved).hexdigest()
    source = HELDOUT.parent.parent / "producer/experiment.toml"
    config = SimpleNamespace(raw={}, source_config=source, use_case=_use_case("heldout_linear_mnist"),
                             training=_training(snapshot_role="heldout_gradient_producer", snapshot_epochs=(1, 2),
                                                epochs=2, max_steps=0),
                             experiment=SimpleNamespace(seed=0, device="cuda"), diagnostic=None,
                             data=SimpleNamespace(subset=SimpleNamespace(train_examples=2), batch_size=2))
    result = tmp_path / "producer"
    result.mkdir()
    _write_heldout_host_evidence(result, resolved, MNISTLinear(), config)
    outputs.write_json_atomic(result / "snapshots/index.json", {})
    identity = {"test": "heldout"}
    outputs.write_provenance(result, {"resolved_toml_sha256": digest, "execution_identity": identity,
                                     "result_path": result.relative_to(repository_root).as_posix(),
                                     "source_config": source.as_posix(), "seed": 0,
                                     "heldout_snapshot_index": {"path": "snapshots/index.json",
                                                                "sha256": sha256_file(result / "snapshots/index.json")}})
    _finalize_ordinary_status(result, initial_ordinary_status(), state="completed", completed_global_step=1)
    monkeypatch.setattr(runner, "_validate_run_output_root", lambda _path: Path("outputs/notebooks/test"))
    monkeypatch.setattr(runner, "resolve_extends", lambda _path, document: document)
    monkeypatch.setattr(runner, "load_toml", lambda _path: {})
    monkeypatch.setattr(runner, "validate_resolved_config", lambda *_args, **_kwargs: config)
    monkeypatch.setattr(runner, "serialize_resolved_toml_utf8", lambda _raw: resolved)
    monkeypatch.setattr(runner, "result_path", lambda *_args, **_kwargs: result.relative_to(repository_root))
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", lambda **_kwargs: identity)

    with pytest.raises((outputs.ExistingResultError, EvidenceIntegrityError), match="heldout"):
        runner.run_experiment(source, "outputs/notebooks/test")


@pytest.mark.parametrize("damage", ("duplicate", "malformed", "wrong_type", "wrong_format", "missing_row",
                                    "duplicate_row", "extra_row", "seed", "source", "digest", "path",
                                    "epoch", "step", "hash", "length", "completion_step", "completion_path",
                                    "completion_hash", "changed_snapshot", "existing_target", "changed_root",
                                    "missing_index", "missing_snapshot"))
def test_heldout_writer_preserves_prior_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str) -> None:
    """Reject invalid prior evidence without changing any existing bytes."""
    import torch
    from cat.common import CATConfigurationError
    from experiments.measurements import CANONICAL_SECTION_IDS, UnifiedMeasurements
    from experiments.workloads.mnist import MNISTLinear, _heldout_snapshot_writer

    config = SimpleNamespace(source_config=HELDOUT.parent.parent / "producer/experiment.toml",
                             training=_training(snapshot_role="heldout_gradient_producer"),
                             experiment=SimpleNamespace(seed=0))
    model = MNISTLinear()
    writer = _heldout_snapshot_writer(config, model)
    kwargs = {"result_dir": tmp_path, "global_step": 1, "epoch": 1,
              "resolved_toml_sha256": "a" * 64, "cumulative_training_wall_time_seconds": None}
    entry = writer(**kwargs)
    class HostEvent:
        def record(self) -> None:
            pass
    recorder = UnifiedMeasurements(tmp_path, event_capacity=1, workload=SimpleNamespace(model=model),
                                   event_factory=HostEvent, synchronizer=lambda: None,
                                   elapsed_ms=lambda _start, _end: 1.0, hardware_name="test CUDA")
    recorder.begin_trajectory()
    recorder.begin_step(0)
    for section in CANONICAL_SECTION_IDS:
        recorder.begin_section(section, 0)
        recorder.end_section(section, 0, outcome="completed")
    recorder.end_step(0, outcome="completed")
    recorder.record_completed_work(step=0, examples=2)
    recorder.record_snapshot_completion(entry, completed_global_step=1, checkpoint_id="1",
                                        cumulative_training_wall_time_seconds=0.25,
                                        checkpoint_artifact_completion_elapsed_seconds=0.05, runtime=None)
    snapshot = tmp_path / entry["path"]
    index = tmp_path / "snapshots/index.json"
    payload = json.loads(index.read_bytes())
    row = payload["snapshots"][0]
    if damage == "malformed":
        index.write_text("[", encoding="utf-8")
    elif damage == "wrong_type":
        outputs.write_json_atomic(index, [])
    elif damage == "wrong_format":
        payload["format_version"] = "wrong"
    elif damage == "missing_row":
        payload["snapshots"] = []
    elif damage in {"duplicate_row", "extra_row"}:
        payload["snapshots"].append(dict(row))
        if damage == "extra_row":
            payload["snapshots"][-1]["snapshot_epoch"] = 2
    elif damage in {"seed", "source", "digest"}:
        payload[{"seed": "producer_seed", "source": "source_config", "digest": "resolved_toml_sha256"}[damage]] = "wrong"
    elif damage in {"path", "epoch", "step", "hash", "length", "completion_step", "completion_path", "completion_hash"}:
        field = {"path": "path", "epoch": "snapshot_epoch", "step": "completed_optimizer_steps",
                 "hash": "sha256", "length": "byte_length", "completion_step": "completed_optimizer_steps",
                 "completion_path": "path", "completion_hash": "sha256"}[damage]
        row[field] = "wrong"
    elif damage == "changed_snapshot":
        snapshot.write_bytes(b"changed")
    elif damage == "existing_target":
        (snapshot.parent / "epoch_002.pt").write_bytes(b"existing")
    if damage not in {"malformed", "wrong_type"}:
        outputs.write_json_atomic(index, payload)
    before = {path.relative_to(tmp_path): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    with torch.no_grad():
        model.linear.bias.add_(1)
    if damage != "duplicate":
        kwargs.update(global_step=2, epoch=2)
    if damage == "changed_root":
        kwargs["result_dir"] = tmp_path / "other"
    if damage == "missing_index":
        import builtins
        original_open = builtins.open
        def open_missing(path: Any, *args: Any, **kwargs: Any) -> Any:
            if Path(outputs._normal_path_text(str(path))) == index:
                raise FileNotFoundError("snapshot index missing")
            return original_open(path, *args, **kwargs)
        monkeypatch.setattr(builtins, "open", open_missing)
    elif damage == "missing_snapshot":
        from experiments.workloads import mnist
        original_is_file = mnist.path_is_file
        monkeypatch.setattr(mnist, "path_is_file", lambda path: False if Path(path) == snapshot else original_is_file(path))
    with pytest.raises((CATConfigurationError, ValueError, OSError)):
        writer(**kwargs)
    assert {path.relative_to(tmp_path): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()} == before


def test_heldout_index_retains_completion_evidence(tmp_path: Path) -> None:
    """Each producer snapshot keeps the recorder's completion identity."""
    from experiments.workloads.mnist import MNISTLinear

    config = SimpleNamespace(source_config=HELDOUT.parent.parent / "producer/experiment.toml",
                             training=_training(snapshot_role="heldout_gradient_producer"),
                             experiment=SimpleNamespace(seed=0))
    _write_heldout_host_evidence(tmp_path, b"resolved", MNISTLinear(), config)
    index = json.loads((tmp_path / "snapshots/index.json").read_text(encoding="utf-8"))
    for epoch, row in enumerate(index["snapshots"], 1):
        assert row["snapshot_epoch"] == epoch
        assert row["step"] == epoch
        assert row["epoch"] == epoch
        assert row["completed_global_step"] == epoch
        assert row["completed_optimizer_steps"] == epoch
        assert row["path"].startswith("snapshots/")
        assert row["sha256"]


def _heldout_live_prefix(root: Path, count: int) -> tuple[Any, Any]:
    """Create recorder-confirmed snapshots and retain the live writer and recorder."""
    import hashlib
    from experiments.measurements import CANONICAL_SECTION_IDS, UnifiedMeasurements
    from experiments.workloads import mnist

    class HostEvent:
        def record(self) -> None:
            pass

    model = mnist.MNISTLinear()
    config = SimpleNamespace(source_config=HELDOUT.parent.parent / "producer/experiment.toml",
                             training=_training(snapshot_role="heldout_gradient_producer"),
                             experiment=SimpleNamespace(seed=0))
    writer = mnist._heldout_snapshot_writer(config, model)
    recorder = UnifiedMeasurements(root, event_capacity=3, workload=SimpleNamespace(model=model),
                                   event_factory=HostEvent, synchronizer=lambda: None,
                                   elapsed_ms=lambda _start, _end: 1.0, hardware_name="test CUDA")
    recorder.begin_trajectory()
    def save(step: int) -> None:
        recorder.begin_step(step - 1)
        for section in CANONICAL_SECTION_IDS:
            recorder.begin_section(section, step - 1)
            recorder.end_section(section, step - 1, outcome="completed")
        recorder.end_step(step - 1, outcome="completed")
        recorder.record_completed_work(step=step - 1, examples=2)
        entry = writer(result_dir=root, global_step=step, epoch=step, resolved_toml_sha256="a" * 64,
                       cumulative_training_wall_time_seconds=None)
        recorder.record_snapshot_completion(entry, completed_global_step=step, checkpoint_id=str(step),
                                            cumulative_training_wall_time_seconds=0.25 * step,
                                            checkpoint_artifact_completion_elapsed_seconds=0.05, runtime=None)
    for step in range(1, count + 1):
        save(step)
    if count:
        index = json.loads((root / "snapshots/index.json").read_bytes())
        assert len(index["snapshots"]) == count
        for step, row in enumerate(index["snapshots"], 1):
            data = (root / row["path"]).read_bytes()
            assert row["snapshot_epoch"] == step
            assert row["completed_optimizer_steps"] == step
            assert row["path"].startswith("snapshots/")
            assert row["sha256"] == hashlib.sha256(data).hexdigest()
    return writer, save


@pytest.mark.parametrize("later", (False, True))
def test_heldout_snapshot_parent_containment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, later: bool) -> None:
    """Reject an escaping snapshot directory before staging or index access."""
    import builtins
    from experiments.workloads import mnist

    writer, _save = _heldout_live_prefix(tmp_path, int(later))
    kwargs = {"result_dir": tmp_path, "global_step": 1, "epoch": 1,
              "resolved_toml_sha256": "a" * 64, "cumulative_training_wall_time_seconds": None}
    if later:
        kwargs.update(global_step=2, epoch=2)
    before = {path.relative_to(tmp_path): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    original_resolve = Path.resolve
    outside = tmp_path.parent / "outside_snapshot_directory"
    original_open = builtins.open
    original_hash = mnist.sha256_file
    def guarded_open(path: Any, *args: Any, **kwargs: Any) -> Any:
        if Path(outputs._normal_path_text(str(path))).name == "index.json":
            raise AssertionError("index read before containment")
        return original_open(path, *args, **kwargs)
    def guarded_hash(path: Any) -> str:
        if Path(path).suffix == ".pt":
            raise AssertionError("snapshot hash before containment")
        return original_hash(path)
    with pytest.raises(AssertionError, match="index read"):
        guarded_open(tmp_path / "snapshots/index.json")
    with pytest.raises(AssertionError, match="snapshot hash"):
        guarded_hash(tmp_path / "snapshots/epoch_001.pt")
    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(mnist, "sha256_file", guarded_hash)
    def reject_write(*_args: Any) -> None:
        raise AssertionError("index written before containment")
    def reject_stage(**_kwargs: Any) -> None:
        raise AssertionError("staged before containment")
    def reject_link(*_args: Any) -> None:
        raise AssertionError("linked before containment")
    with pytest.raises(AssertionError, match="index written"):
        reject_write(tmp_path / "snapshots/index.json", {})
    with pytest.raises(AssertionError, match="staged"):
        reject_stage()
    with pytest.raises(AssertionError, match="linked"):
        reject_link("stage", "destination")
    monkeypatch.setattr(mnist, "write_json_atomic", reject_write)
    monkeypatch.setattr(Path, "resolve", lambda self, *args, **kwargs:
                        outside if self == tmp_path / "snapshots" else original_resolve(self, *args, **kwargs))
    monkeypatch.setattr(mnist.tempfile, "mkstemp", reject_stage)
    import os
    monkeypatch.setattr(os, "link", reject_link)
    with pytest.raises((ValueError, OSError), match="snapshot"):
        writer(**kwargs)
    monkeypatch.setattr(builtins, "open", original_open)
    assert {path.relative_to(tmp_path): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()} == before


@pytest.mark.parametrize("later", (False, True))
def test_heldout_snapshot_index_containment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, later: bool) -> None:
    """An escaping index is rejected before it can be read or replaced."""
    import builtins
    from experiments.workloads import mnist

    writer, _save = _heldout_live_prefix(tmp_path, int(later))
    before = {path.relative_to(tmp_path): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    index = tmp_path / "snapshots/index.json"
    original_resolve = Path.resolve
    outside = tmp_path.parent / "outside_index.json"
    original_open = builtins.open
    original_hash = mnist.sha256_file
    def guarded_open(path: Any, *args: Any, **kwargs: Any) -> Any:
        if Path(outputs._normal_path_text(str(path))) in {index, outside}:
            raise AssertionError("index read before containment")
        return original_open(path, *args, **kwargs)
    with pytest.raises(AssertionError, match="index read"):
        guarded_open(outside)
    def guarded_hash(path: Any) -> str:
        if Path(path).suffix == ".pt":
            raise AssertionError("snapshot hash before containment")
        return original_hash(path)
    with pytest.raises(AssertionError, match="snapshot hash"):
        guarded_hash(tmp_path / "snapshots/epoch_001.pt")
    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(mnist, "sha256_file", guarded_hash)
    def reject_write(*_args: Any) -> None:
        raise AssertionError("index written before containment")
    def reject_stage(**_kwargs: Any) -> None:
        raise AssertionError("staged before containment")
    def reject_link(*_args: Any) -> None:
        raise AssertionError("linked before containment")
    with pytest.raises(AssertionError, match="index written"):
        reject_write(index, {})
    with pytest.raises(AssertionError, match="staged"):
        reject_stage()
    with pytest.raises(AssertionError, match="linked"):
        reject_link("stage", "destination")
    monkeypatch.setattr(mnist, "write_json_atomic", reject_write)
    monkeypatch.setattr(Path, "resolve", lambda self, *args, **kwargs:
                        outside if self == index else original_resolve(self, *args, **kwargs))
    monkeypatch.setattr(mnist.tempfile, "mkstemp", reject_stage)
    import os
    monkeypatch.setattr(os, "link", reject_link)
    with pytest.raises(ValueError, match="snapshot index"):
        writer(result_dir=tmp_path, global_step=1 + int(later), epoch=1 + int(later), resolved_toml_sha256="a" * 64,
               cumulative_training_wall_time_seconds=None)
    assert not outside.exists()
    monkeypatch.setattr(builtins, "open", original_open)
    assert {path.relative_to(tmp_path): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()} == before


@pytest.mark.parametrize("kind", ("index", "destination"))
@pytest.mark.parametrize("later", (False, True))
@pytest.mark.parametrize("dangling", (False, True))
def test_heldout_simulated_final_links(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                       kind: str, later: bool, dangling: bool) -> None:
    """Reject simulated existing and dangling links without following their targets."""
    import builtins
    import os
    from experiments.workloads import mnist

    writer, _save = _heldout_live_prefix(tmp_path, int(later))
    snapshot_dir = tmp_path / "snapshots"
    snapshot_dir.mkdir(exist_ok=True)
    index = snapshot_dir / "index.json"
    destination = snapshot_dir / f"epoch_{1 + int(later):03d}.pt"
    outside = tmp_path / "outside"
    if not dangling:
        outside.write_bytes(b"outside evidence")
    before = {path.relative_to(tmp_path): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    original_open, original_islink = builtins.open, os.path.islink
    original_link = os.link
    def guarded_open(path: Any, *args: Any, **kwargs: Any) -> Any:
        if Path(outputs._normal_path_text(str(path))) == outside:
            raise AssertionError("outside opened")
        if kind == "index" and Path(outputs._normal_path_text(str(path))) == index:
            raise AssertionError("index opened")
        return original_open(path, *args, **kwargs)
    def islink(path: Any) -> bool:
        if kind == "index" and Path(outputs._normal_path_text(str(path))) == index:
            return True
        return original_islink(path)
    def link(source: str, target: str) -> None:
        if kind == "destination" and Path(outputs._normal_path_text(target)) == destination:
            raise FileExistsError("existing lexical link")
        original_link(source, target)
    with pytest.raises(AssertionError, match="outside opened"):
        guarded_open(outside)
    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(os.path, "islink", islink)
    monkeypatch.setattr(os, "link", link)
    with pytest.raises(ValueError if kind == "index" else FileExistsError):
        writer(result_dir=tmp_path, global_step=1 + int(later), epoch=1 + int(later),
               resolved_toml_sha256="a" * 64, cumulative_training_wall_time_seconds=None)
    monkeypatch.setattr(builtins, "open", original_open)
    assert {path.relative_to(tmp_path): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()} == before
    assert outside.exists() == (not dangling)


@pytest.mark.parametrize("kind", ("parent", "index", "destination"))
@pytest.mark.parametrize("later", (False, True))
@pytest.mark.parametrize("dangling", (False, True))
def test_heldout_real_links_preserve_evidence(tmp_path: Path, kind: str, later: bool, dangling: bool) -> None:
    """Actual links cannot redirect snapshot publication outside its result."""
    import os

    root = tmp_path / "result"
    root.mkdir()
    writer, _save = _heldout_live_prefix(root, int(later))
    snapshots = root / "snapshots"
    snapshots.mkdir(exist_ok=True)
    outside = tmp_path / "outside"
    target = outside / ("folder" if kind == "parent" else "target")
    outside.mkdir()
    if not dangling:
        if kind == "parent":
            target.mkdir()
            (target / "marker").write_bytes(b"outside evidence")
        else:
            target.write_bytes(b"outside evidence")
    if kind == "parent":
        snapshots.rename(root / "saved_snapshots")
        link = snapshots
    elif kind == "index":
        link = snapshots / "index.json"
        if later:
            link.rename(root / "saved_index.json")
    else:
        link = snapshots / f"epoch_{1 + int(later):03d}.pt"
    lexical = os.path.join(outputs._os_path(link.parent), link.name)
    try:
        os.symlink(outputs._os_path(target), lexical, target_is_directory=kind == "parent")
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows symlink privilege unavailable (WinError 1314)")
        raise
    assert os.path.islink(lexical)
    before = {path.relative_to(tmp_path): path.read_bytes() for path in tmp_path.rglob("*")
              if path.is_file() and not path.is_symlink()}
    expected = FileExistsError if kind == "destination" else ValueError
    with pytest.raises(expected):
        writer(result_dir=root, global_step=1 + int(later), epoch=1 + int(later),
               resolved_toml_sha256="a" * 64, cumulative_training_wall_time_seconds=None)
    assert os.path.islink(lexical)
    assert {path.relative_to(tmp_path): path.read_bytes() for path in tmp_path.rglob("*")
            if path.is_file() and not path.is_symlink()} == before
    assert target.exists() == (not dangling)


@pytest.mark.parametrize("damage", ("malformed", "identity", "completion", "missing_row", "duplicate_row",
                                    "reordered", "missing_snapshot", "corrupt_snapshot", "duplicate_epoch",
                                    "existing_target", "valid"))
def test_heldout_two_save_prior_index_integrity(tmp_path: Path, damage: str) -> None:
    """A third save checks two real recorder-confirmed prior snapshots."""
    from cat.common import CATConfigurationError

    writer, save = _heldout_live_prefix(tmp_path, 2)
    index_path = tmp_path / "snapshots/index.json"
    index = json.loads(index_path.read_bytes())
    index["extra_metadata"] = {"retained": True}
    if damage == "identity":
        index["snapshots"][1]["sha256"] = "0" * 64
    elif damage == "completion":
        index["snapshots"][1]["completed_global_step"] = 9
    elif damage == "missing_row":
        index["snapshots"].pop()
    elif damage == "duplicate_row":
        index["snapshots"].append(dict(index["snapshots"][0]))
    elif damage == "reordered":
        index["snapshots"].reverse()
    outputs.write_json_atomic(index_path, index)
    if damage == "malformed":
        index_path.write_bytes(b"[")
    elif damage == "missing_snapshot":
        (tmp_path / "snapshots/epoch_002.pt").rename(tmp_path / "saved_snapshot.pt")
    elif damage == "corrupt_snapshot":
        (tmp_path / "snapshots/epoch_002.pt").write_bytes(b"corrupt")
    elif damage == "existing_target":
        (tmp_path / "snapshots/epoch_003.pt").write_bytes(b"existing")
    before = {path.relative_to(tmp_path): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    if damage == "valid":
        save(3)
        result = json.loads(index_path.read_bytes())
        assert result["extra_metadata"] == {"retained": True}
        assert [row["completed_global_step"] for row in result["snapshots"]] == [1, 2, 3]
        for row in result["snapshots"]:
            assert sha256_file(tmp_path / row["path"]) == row["sha256"]
    else:
        with pytest.raises((ValueError, OSError, CATConfigurationError)):
            writer(result_dir=tmp_path, global_step=3, epoch=2 if damage == "duplicate_epoch" else 3,
                   resolved_toml_sha256="a" * 64, cumulative_training_wall_time_seconds=None)
        assert {path.relative_to(tmp_path): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()} == before
        assert not list((tmp_path / "snapshots").glob(".heldout-*"))


def test_heldout_snapshot_final_link_uses_lexical_long_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A final destination link is never resolved before no-replace publication."""
    import os
    from experiments.workloads import mnist

    root = tmp_path / ("long_directory_" + "a" * 100) / ("long_directory_" + "b" * 100)
    os.makedirs(outputs._os_path(root))
    target = root / "snapshots/epoch_001.pt"
    outside = tmp_path / "outside_snapshot.pt"
    config = SimpleNamespace(source_config=HELDOUT.parent.parent / "producer/experiment.toml",
                             training=_training(snapshot_role="heldout_gradient_producer"),
                             experiment=SimpleNamespace(seed=0))
    writer = mnist._heldout_snapshot_writer(config, mnist.MNISTLinear())
    original_resolve = Path.resolve
    monkeypatch.setattr(Path, "resolve", lambda self, *args, **kwargs:
                        outside if self == target else original_resolve(self, *args, **kwargs))
    def link(_source: str, destination: str) -> None:
        assert Path(outputs._normal_path_text(destination)) == target
        assert len(destination) > 260
        raise FileExistsError("existing final link")
    monkeypatch.setattr(os, "link", link)
    with pytest.raises(FileExistsError, match="existing final link"):
        writer(result_dir=root, global_step=1, epoch=1, resolved_toml_sha256="a" * 64,
               cumulative_training_wall_time_seconds=None)
    assert not outside.exists()
    assert not list((root / "snapshots").glob(".heldout-*"))


@pytest.mark.parametrize("failure", ("fdopen", "write", "flush", "fsync", "link", "cleanup", "link_cleanup", "index"))
def test_heldout_snapshot_publication_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    """Publication failures preserve the destination and expose cleanup failures."""
    import os
    from experiments.workloads import mnist

    config = SimpleNamespace(source_config=HELDOUT.parent.parent / "producer/experiment.toml",
                             training=_training(snapshot_role="heldout_gradient_producer"),
                             experiment=SimpleNamespace(seed=0))
    writer = mnist._heldout_snapshot_writer(config, mnist.MNISTLinear())
    original_fdopen = os.fdopen
    original_unlink = os.unlink
    class FailingStream:
        def __init__(self, stream: Any) -> None:
            self.stream = stream
        def __enter__(self) -> Any:
            return self
        def __exit__(self, *args: Any) -> Any:
            return self.stream.__exit__(*args)
        def write(self, value: bytes) -> Any:
            if failure == "write":
                raise OSError("staging write failed")
            return self.stream.write(value)
        def flush(self) -> None:
            if failure == "flush":
                raise OSError("staging flush failed")
            self.stream.flush()
        def fileno(self) -> int:
            return self.stream.fileno()
    def fdopen(fd: int, mode: str) -> Any:
        if failure == "fdopen":
            raise OSError("fdopen failed")
        return FailingStream(original_fdopen(fd, mode))
    monkeypatch.setattr(os, "fdopen", fdopen)
    if failure == "fsync":
        monkeypatch.setattr(os, "fsync", lambda _fd: (_ for _ in ()).throw(OSError("fsync failed")))
    if failure in {"link", "link_cleanup"}:
        monkeypatch.setattr(os, "link", lambda *_args: (_ for _ in ()).throw(OSError("link failed")))
    if failure in {"cleanup", "link_cleanup"}:
        def unlink(path: Any, *args: Any, **kwargs: Any) -> None:
            if Path(path).name.startswith(".heldout-"):
                raise OSError("cleanup failed")
            original_unlink(path, *args, **kwargs)
        monkeypatch.setattr(os, "unlink", unlink)
    if failure == "index":
        monkeypatch.setattr(mnist, "write_json_atomic", lambda *_args: (_ for _ in ()).throw(OSError("index failed")))
    with pytest.raises(OSError) as error:
        writer(result_dir=tmp_path, global_step=1, epoch=1, resolved_toml_sha256="a" * 64,
               cumulative_training_wall_time_seconds=None)
    if failure == "link_cleanup":
        assert "link failed" in str(error.value)
        assert any("cleanup failed" in note for note in error.value.__notes__)
    target = tmp_path / "snapshots/epoch_001.pt"
    assert target.exists() == (failure in {"cleanup", "index"})
    staged = list((tmp_path / "snapshots").glob(".heldout-*"))
    assert bool(staged) == (failure in {"cleanup", "link_cleanup"})
    assert not (tmp_path / "snapshots/index.json").exists()


def test_heldout_snapshot_noreplace_publication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A concurrent destination cannot be replaced by snapshot publication."""
    import os
    from experiments.workloads.mnist import MNISTLinear, _heldout_snapshot_writer

    config = SimpleNamespace(source_config=HELDOUT.parent.parent / "producer/experiment.toml",
                             training=_training(snapshot_role="heldout_gradient_producer"),
                             experiment=SimpleNamespace(seed=0))
    writer = _heldout_snapshot_writer(config, MNISTLinear())
    original_link = os.link
    target = tmp_path / "snapshots/epoch_001.pt"
    def competing_link(source: str, destination: str) -> None:
        assert not target.exists()
        target.write_bytes(b"competing evidence")
        original_link(source, destination)
    monkeypatch.setattr(os, "link", competing_link)
    with pytest.raises(FileExistsError):
        writer(result_dir=tmp_path, global_step=1, epoch=1, resolved_toml_sha256="a" * 64,
               cumulative_training_wall_time_seconds=None)
    assert target.read_bytes() == b"competing evidence"
    assert sorted(path.name for path in target.parent.iterdir()) == [target.name]


def _write_heldout_host_evidence(root: Path, resolved: bytes, model: Any, config: Any, *, extra_metadata: bool = False) -> None:
    """Create two ordinary training rows using the real host recorder."""

    from experiments.measurements import CANONICAL_SECTION_IDS, UnifiedMeasurements
    from experiments.outputs import OrdinaryTerminalMetadata
    from experiments.workloads.mnist import _heldout_snapshot_writer

    class HostEvent:
        def record(self) -> None:
            return None

    outputs.write_atomic(root / "resolved.toml", resolved)
    recorder = UnifiedMeasurements(root, event_capacity=2, config=SimpleNamespace(),
        workload=SimpleNamespace(model=model), event_factory=HostEvent, synchronizer=lambda: None,
        elapsed_ms=lambda _start, _end: 1.0, hardware_name="test CUDA")
    writer = _heldout_snapshot_writer(config, model)
    digest = __import__("hashlib").sha256(resolved).hexdigest()
    recorder.begin_trajectory()
    for step in range(2):
        recorder.begin_step(step)
        for section in CANONICAL_SECTION_IDS:
            recorder.begin_section(section, step)
            recorder.end_section(section, step, outcome="completed")
        recorder.end_step(step, outcome="completed")
        recorder.record_completed_work(step=step, examples=2)
        entry = writer(result_dir=root, global_step=step + 1, epoch=step + 1,
                       resolved_toml_sha256=digest, cumulative_training_wall_time_seconds=None)
        recorder.record_snapshot_completion(entry, completed_global_step=step + 1, checkpoint_id=str(step + 1),
                                            cumulative_training_wall_time_seconds=0.25 * (step + 1),
                                            checkpoint_artifact_completion_elapsed_seconds=0.05, runtime=None)
        if step == 0 and extra_metadata:
            index_path = root / "snapshots/index.json"
            with open(outputs._os_path(index_path), encoding="utf-8") as stream:
                index = json.load(stream)
            index["extra_metadata"] = {"retained": True}
            outputs.write_json_atomic(index_path, index)
    recorder.end_trajectory(outcome="completed")
    recorder.finalize(terminal_metadata=OrdinaryTerminalMetadata(
        status=initial_ordinary_status(), seed=0, device="cuda",
        provenance={"resolved_toml_sha256": digest,
                    "source_config": "configs/test-suite/heldout_linear_mnist/producer/experiment.toml"}),
        terminal_metrics={"validation_accuracy": 0.5})


def test_heldout_snapshot_two_save_long_path(tmp_path: Path) -> None:
    """Save two snapshots and recorder completion rows on a real long path."""
    import hashlib
    import os
    from experiments.workloads.mnist import MNISTLinear

    root = tmp_path / ("long_directory_" + "a" * 100) / ("long_directory_" + "b" * 100)
    os.makedirs(outputs._os_path(root))
    assert len(str(root / "snapshots" / "epoch_001.pt")) > 260
    config = SimpleNamespace(source_config=HELDOUT.parent.parent / "producer/experiment.toml",
                             training=_training(snapshot_role="heldout_gradient_producer"),
                             experiment=SimpleNamespace(seed=0))
    _write_heldout_host_evidence(root, b'[use_case]\nprotocol_id = "heldout_linear_mnist"\n', MNISTLinear(), config,
                                 extra_metadata=True)
    with open(outputs._os_path(root / "snapshots/index.json"), encoding="utf-8") as stream:
        index = json.load(stream)
    assert len(index["snapshots"]) == 2
    assert index["extra_metadata"] == {"retained": True}
    for step, row in enumerate(index["snapshots"], 1):
        with open(outputs._os_path(root / row["path"]), "rb") as stream:
            payload = stream.read()
        assert row["byte_length"] == len(payload)
        assert row["sha256"] == hashlib.sha256(payload).hexdigest()
        assert row["snapshot_epoch"] == step
        assert row["completed_optimizer_steps"] == step
        assert row["path"].startswith("snapshots/")
        assert row["sha256"]


def test_heldout_fdopen_close_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the fdopen error primary when descriptor cleanup also fails."""
    import os
    from experiments.workloads import mnist

    config = SimpleNamespace(source_config=HELDOUT.parent.parent / "producer/experiment.toml",
                             training=_training(snapshot_role="heldout_gradient_producer"),
                             experiment=SimpleNamespace(seed=0))
    writer = mnist._heldout_snapshot_writer(config, mnist.MNISTLinear())
    original_close = os.close
    def fail_fdopen(_fd: int, _mode: str) -> Any:
        raise OSError("fdopen failed")
    def fail_close(fd: int) -> None:
        original_close(fd)
        raise OSError("close failed")
    monkeypatch.setattr(os, "fdopen", fail_fdopen)
    monkeypatch.setattr(os, "close", fail_close)
    with pytest.raises(OSError, match="fdopen failed") as error:
        writer(result_dir=tmp_path, global_step=1, epoch=1, resolved_toml_sha256="a" * 64,
               cumulative_training_wall_time_seconds=None)
    assert any("close failed" in note for note in error.value.__notes__)
    assert not list((tmp_path / "snapshots").glob(".heldout-*"))
    assert not (tmp_path / "snapshots/epoch_001.pt").exists()


@pytest.mark.parametrize("failure", ("fdopen", "write", "flush", "fsync", "link", "cleanup", "link_cleanup", "index"))
def test_heldout_two_save_failure_preserves_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    """A later link failure preserves two recorder-confirmed snapshots."""
    import os
    from experiments.measurements import CANONICAL_SECTION_IDS, UnifiedMeasurements
    from experiments.workloads import mnist

    class HostEvent:
        def record(self) -> None:
            pass

    model = mnist.MNISTLinear()
    config = SimpleNamespace(source_config=HELDOUT.parent.parent / "producer/experiment.toml",
                             training=_training(snapshot_role="heldout_gradient_producer"),
                             experiment=SimpleNamespace(seed=0))
    writer = mnist._heldout_snapshot_writer(config, model)
    recorder = UnifiedMeasurements(tmp_path, event_capacity=2, workload=SimpleNamespace(model=model),
                                   event_factory=HostEvent, synchronizer=lambda: None,
                                   elapsed_ms=lambda _start, _end: 1.0, hardware_name="test CUDA")
    recorder.begin_trajectory()
    for step in range(2):
        recorder.begin_step(step)
        for section in CANONICAL_SECTION_IDS:
            recorder.begin_section(section, step)
            recorder.end_section(section, step, outcome="completed")
        recorder.end_step(step, outcome="completed")
        recorder.record_completed_work(step=step, examples=2)
        entry = writer(result_dir=tmp_path, global_step=step + 1, epoch=step + 1,
                       resolved_toml_sha256="a" * 64, cumulative_training_wall_time_seconds=None)
        recorder.record_snapshot_completion(entry, completed_global_step=step + 1, checkpoint_id=str(step + 1),
                                            cumulative_training_wall_time_seconds=0.25 * (step + 1),
                                            checkpoint_artifact_completion_elapsed_seconds=0.05, runtime=None)
    index = tmp_path / "snapshots/index.json"
    snapshots = [tmp_path / "snapshots/epoch_001.pt", tmp_path / "snapshots/epoch_002.pt"]
    before = {path: path.read_bytes() for path in [index, *snapshots]}
    original_fdopen, original_unlink = os.fdopen, os.unlink
    published: list[bytes] = []
    original_link = os.link
    class FailingStream:
        def __init__(self, stream: Any) -> None:
            self.stream = stream
        def __enter__(self) -> Any:
            return self
        def __exit__(self, *args: Any) -> Any:
            return self.stream.__exit__(*args)
        def write(self, value: bytes) -> Any:
            if failure == "write":
                raise OSError("write failed")
            return self.stream.write(value)
        def flush(self) -> None:
            if failure == "flush":
                raise OSError("flush failed")
            self.stream.flush()
        def fileno(self) -> int:
            return self.stream.fileno()
    def fdopen(fd: int, mode: str) -> Any:
        if failure == "fdopen":
            raise OSError("fdopen failed")
        return FailingStream(original_fdopen(fd, mode))
    def link(source: str, destination: str) -> None:
        if failure in {"link", "link_cleanup"}:
            raise OSError("link failed")
        with open(source, "rb") as stream:
            published.append(stream.read())
        original_link(source, destination)
    def unlink(path: Any, *args: Any, **kwargs: Any) -> None:
        if failure in {"cleanup", "link_cleanup"} and Path(path).name.startswith(".heldout-"):
            raise OSError("cleanup failed")
        original_unlink(path, *args, **kwargs)
    monkeypatch.setattr(os, "fdopen", fdopen)
    monkeypatch.setattr(os, "link", link)
    monkeypatch.setattr(os, "unlink", unlink)
    if failure == "fsync":
        monkeypatch.setattr(os, "fsync", lambda _fd: (_ for _ in ()).throw(OSError("fsync failed")))
    if failure == "index":
        monkeypatch.setattr(mnist, "write_json_atomic", lambda *_args: (_ for _ in ()).throw(OSError("index failed")))
    with pytest.raises(OSError) as error:
        writer(result_dir=tmp_path, global_step=3, epoch=3, resolved_toml_sha256="a" * 64,
               cumulative_training_wall_time_seconds=None)
    if failure == "link_cleanup":
        assert "link failed" in str(error.value)
        assert any("cleanup failed" in note for note in error.value.__notes__)
    assert {path: path.read_bytes() for path in before} == before
    destination = tmp_path / "snapshots/epoch_003.pt"
    if failure in {"cleanup", "index"}:
        assert destination.read_bytes() == published[0]
    else:
        assert not destination.exists()
    assert bool(list((tmp_path / "snapshots").glob(".heldout-*"))) == (failure in {"cleanup", "link_cleanup"})


@pytest.mark.parametrize("damage", ("valid", "index_digest", "snapshot_bytes", "snapshot_length",
                                   "duplicate_epoch", "missing_epoch", "wrong_seed", "wrong_step",
                                   "index_replace", "snapshot_replace", "malformed_snapshot", "wrong_state",
                                   "path_escape", "absolute_path", "link_escape", "missing_snapshot",
                                   "missing_index", "malformed_index", "unreadable_snapshot",
                                   "unreadable_index", "empty_index", "non_object_index", "wrong_source",
                                   "wrong_resolved", "reordered_epochs", "extra_epoch", "wrong_digest",
                                   "drive_relative", "rooted_path", "wrong_payload_identity", "truncated_snapshot"))
def test_heldout_producer_reuse_authenticates_all_evidence(
    monkeypatch: pytest.MonkeyPatch, repository_root: Path, tmp_path: Path, damage: str,
) -> None:
    """Reuse verifies the producer index and every scientific snapshot."""

    from experiments.workloads.mnist import MNISTLinear

    resolved = b'[use_case]\nprotocol_id = "heldout_linear_mnist"\n'
    digest = __import__("hashlib").sha256(resolved).hexdigest()
    source = HELDOUT.parent.parent / "producer/experiment.toml"
    config = SimpleNamespace(raw={}, source_config=source, use_case=_use_case("heldout_linear_mnist"),
                             training=_training(snapshot_role="heldout_gradient_producer", snapshot_epochs=(1, 2),
                                                epochs=2, max_steps=0),
                             experiment=SimpleNamespace(seed=0, device="cuda"),
                             data=SimpleNamespace(subset=SimpleNamespace(train_examples=2), batch_size=2),
                             diagnostic=None)
    result = tmp_path / "producer"
    result.mkdir()
    model = MNISTLinear()
    _write_heldout_host_evidence(result, resolved, model, config)
    index_path = result / "snapshots/index.json"
    index = json.loads(index_path.read_bytes())
    if damage == "snapshot_bytes":
        outputs.write_atomic(result / "snapshots/epoch_002.pt", b"changed")
    elif damage == "snapshot_length":
        index["snapshots"][1]["byte_length"] += 1
    elif damage == "duplicate_epoch":
        index["snapshots"].append(index["snapshots"][0])
    elif damage == "missing_epoch":
        index["snapshots"].pop()
    elif damage == "extra_epoch":
        index["snapshots"].append({**index["snapshots"][-1], "snapshot_epoch": 3})
    elif damage == "reordered_epochs":
        index["snapshots"].reverse()
    elif damage == "wrong_seed":
        index["producer_seed"] = 7
    elif damage == "wrong_source":
        index["source_config"] = "configs/other.toml"
    elif damage == "wrong_resolved":
        index["resolved_toml_sha256"] = "0" * 64
    elif damage == "wrong_digest":
        index["snapshots"][1]["sha256"] = "0" * 64
    elif damage == "empty_index":
        index = {}
    elif damage == "non_object_index":
        index = []
    elif damage == "wrong_step":
        index["snapshots"][1]["completed_optimizer_steps"] += 1
    elif damage.startswith("completion_"):
        _, action, field = damage.split("_", 2)
        if action == "missing":
            del index["snapshots"][1][field]
        else:
            index["snapshots"][1][field] = -1 if field == "completed_global_step" else "wrong"
    elif damage in {"malformed_snapshot", "wrong_state", "wrong_payload_identity", "truncated_snapshot"}:
        import io
        import torch
        path = result / "snapshots/epoch_002.pt"
        if damage == "malformed_snapshot":
            data = b"invalid snapshot"
        elif damage == "truncated_snapshot":
            data = path.read_bytes()[:128]
        else:
            payload = torch.load(io.BytesIO(path.read_bytes()), map_location="cpu", weights_only=True)
            if damage == "wrong_state":
                payload["model_state_dict"]["linear.bias"][0] += 1
            else:
                payload["producer_seed"] = 7
            buffer = io.BytesIO()
            torch.save(payload, buffer)
            data = buffer.getvalue()
        outputs.write_atomic(path, data)
        index["snapshots"][1]["byte_length"] = len(data)
        index["snapshots"][1]["sha256"] = __import__("hashlib").sha256(data).hexdigest()
    elif damage == "path_escape":
        index["snapshots"][1]["path"] = "../outside.pt"
    elif damage == "absolute_path":
        index["snapshots"][1]["path"] = "C:/outside.pt"
    elif damage == "drive_relative":
        index["snapshots"][1]["path"] = "C:outside.pt"
    elif damage == "rooted_path":
        index["snapshots"][1]["path"] = "\\outside.pt"
    if damage not in {"valid", "snapshot_bytes", "index_digest", "index_replace", "snapshot_replace", "link_escape",
                      "missing_snapshot", "missing_index", "malformed_index", "unreadable_snapshot"}:
        outputs.write_json_atomic(index_path, index)
    identity = {"test": "heldout"}
    index_digest = sha256_file(index_path) if damage != "index_digest" else "0" * 64
    outputs.write_provenance(result, {"resolved_toml_sha256": digest, "execution_identity": identity,
                                     "source_config": source.as_posix(), "seed": 0,
                                     "result_path": result.relative_to(repository_root).as_posix(),
                                     "heldout_snapshot_index": {"path": "snapshots/index.json", "sha256": index_digest}})
    if damage == "missing_snapshot":
        (result / "snapshots/epoch_002.pt").unlink()
    elif damage == "missing_index":
        index_path.unlink()
    elif damage == "malformed_index":
        index_path.write_bytes(b"[")
    _finalize_ordinary_status(result, initial_ordinary_status(), state="completed", completed_global_step=1)
    before = {path.relative_to(result): path.read_bytes() for path in result.rglob("*") if path.is_file()}
    monkeypatch.setattr(runner, "_validate_run_output_root", lambda _path: Path("outputs/notebooks/test"))
    monkeypatch.setattr(runner, "resolve_extends", lambda _path, document: document)
    monkeypatch.setattr(runner, "load_toml", lambda _path: {})
    monkeypatch.setattr(runner, "validate_resolved_config", lambda *_args, **_kwargs: config)
    monkeypatch.setattr(runner, "serialize_resolved_toml_utf8", lambda _raw: resolved)
    monkeypatch.setattr(runner, "result_path", lambda *_args, **_kwargs: result.relative_to(repository_root))
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", lambda **_kwargs: identity)
    if damage in {"unreadable_snapshot", "unreadable_index"}:
        import builtins
        original_open = builtins.open
        def unreadable(path: Any, *args: Any, **kwargs: Any) -> Any:
            if str(path).endswith("epoch_002.pt" if damage == "unreadable_snapshot" else "index.json"):
                raise PermissionError("evidence unreadable")
            return original_open(path, *args, **kwargs)
        monkeypatch.setattr(builtins, "open", unreadable)
    if damage == "link_escape":
        import builtins
        import torch
        original_resolve = Path.resolve
        original_open = builtins.open
        original_hash = runner.sha256_file
        target = result / "snapshots/epoch_002.pt"
        outside = tmp_path / "outside.pt"
        monkeypatch.setattr(Path, "resolve", lambda self, *args, **kwargs:
                            outside if self == target else original_resolve(self, *args, **kwargs))
        def guarded_open(path: Any, *args: Any, **kwargs: Any) -> Any:
            if Path(outputs._normal_path_text(str(path))) in {target, outside}:
                pytest.fail("escaped snapshot was opened")
            return original_open(path, *args, **kwargs)
        def guarded_hash(path: Any) -> str:
            if Path(outputs._normal_path_text(str(path))) in {target, outside}:
                pytest.fail("escaped snapshot was hashed")
            return original_hash(path)
        monkeypatch.setattr(builtins, "open", guarded_open)
        monkeypatch.setattr(runner, "sha256_file", guarded_hash)
        monkeypatch.setattr(outputs, "sha256_file", guarded_hash)
        monkeypatch.setattr(torch, "load", lambda *_args, **_kwargs: pytest.fail("snapshot loaded before containment"))
    swapped: list[bool] = []
    if damage in {"index_replace", "snapshot_replace"}:
        import hashlib
        target = index_path if damage == "index_replace" else result / "snapshots/epoch_002.pt"
        original_bytes = target.read_bytes()
        original_sha256 = hashlib.sha256
        def replace_after_read(data: bytes = b"", **kwargs: Any) -> Any:
            hasher = original_sha256(data, **kwargs)
            if data == original_bytes and not swapped:
                swapped.append(True)
                target.write_bytes(b"replacement")
            return hasher
        monkeypatch.setattr(hashlib, "sha256", replace_after_read)
    if damage in {"valid", "index_replace", "snapshot_replace"}:
        assert runner.run_experiment(source, "outputs/notebooks/test") == result
        if damage != "valid":
            assert swapped == [True]
    else:
        with pytest.raises((outputs.ExistingResultError, EvidenceIntegrityError)):
            runner.run_experiment(source, "outputs/notebooks/test")
    if damage not in {"index_replace", "snapshot_replace", "link_escape"}:
        after = {path.relative_to(result): path.read_bytes() for path in result.rglob("*") if path.is_file()}
        assert after == before


def test_heldout_reuse_with_recorded_measurement_error(
        monkeypatch: pytest.MonkeyPatch, repository_root: Path, tmp_path: Path) -> None:
    """Reuse completed producer evidence when memory measurement reports an error."""
    import torch

    def unavailable() -> int:
        raise RuntimeError("memory counter unavailable")
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", unavailable)
    test_heldout_producer_reuse_authenticates_all_evidence(monkeypatch, repository_root, tmp_path, "valid")
    summary = json.loads((tmp_path / "producer/summary.json").read_bytes())
    assert summary["checks"]["memory"]["state"] == "error"
    assert summary["checks"]["memory"]["errors"][0]["code"] == "cuda_peak_memory_unavailable"
    assert summary["completed_training_steps"] == 2


@pytest.mark.parametrize("damage", [f"completion_{action}_{field}"
                                    for action in ("missing", "wrong")
                                    for field in ("path", "sha256")]
                                   )
def test_heldout_index_completion_identity_reuse(
        monkeypatch: pytest.MonkeyPatch, repository_root: Path, tmp_path: Path, damage: str) -> None:
    """Reuse rejects invalid recorder completion identity with matching index hash."""
    test_heldout_producer_reuse_authenticates_all_evidence(monkeypatch, repository_root, tmp_path, damage)


def test_run_experiment_uses_quantum_required_artifacts_for_existing_reuse(
    monkeypatch: pytest.MonkeyPatch,
    repository_root: Path,
) -> None:
    """Existing quantum reuse uses the config-derived shot contract."""

    config = SimpleNamespace(
        raw={"schema_version": "1.1"},
        use_case=_use_case("quantum_vqc_vine_252"),
        quantum={"shots": 128},
        training=_training(),
        experiment=SimpleNamespace(seed=0, device="cuda"),
        diagnostic=None,
    )
    result = repository_root / "temp" / "tests" / f"quantum_reuse_{uuid4().hex}"
    result.mkdir(parents=True)
    captured: dict[str, object] = {}
    monkeypatch.setattr(runner, "_validate_run_output_root", lambda _path: Path("outputs/notebooks/test"))
    monkeypatch.setattr(runner, "resolve_extends", lambda _path, document: document)
    monkeypatch.setattr(runner, "load_toml", lambda _path: {"schema_version": "1.1"})
    monkeypatch.setattr(runner, "validate_resolved_config", lambda *_args, **_kwargs: config)
    monkeypatch.setattr(runner, "serialize_resolved_toml_utf8", lambda _raw: b"resolved")
    monkeypatch.setattr(runner, "result_path", lambda *_args, **_kwargs: result.relative_to(repository_root))
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", lambda **_kwargs: {"test": "quantum"})
    monkeypatch.setattr(
        runner,
        "verify_ordinary_reusable_or_block",
        lambda destination, **kwargs: captured.update(kwargs) or Path(destination),
    )

    assert runner.run_experiment(
        "configs/test-suite/non_gaussian/quantum_vqc_vine_252/reference_condition/experiment.toml",
        "outputs/notebooks/test",
    ) == result

    artifacts = captured["required_artifacts"]
    assert "shots/" in artifacts
    assert "shots/summary.json" in artifacts


def test_run_experiment_uses_quantum_required_artifacts_after_fresh_worker(
    monkeypatch: pytest.MonkeyPatch,
    repository_root: Path,
) -> None:
    """Fresh quantum completion uses the config-derived shot contract."""

    config = SimpleNamespace(
        raw={"schema_version": "1.1"},
        use_case=_use_case("quantum_vqc_vine_252"),
        quantum={"shots": 128},
        training=_training(),
        experiment=SimpleNamespace(seed=0, device="cuda"),
        diagnostic=None,
    )
    result = repository_root / "temp" / "tests" / f"quantum_fresh_{uuid4().hex}"
    captured: dict[str, object] = {}
    monkeypatch.setattr(runner, "_validate_run_output_root", lambda _path: Path("outputs/notebooks/test"))
    monkeypatch.setattr(runner, "resolve_extends", lambda _path, document: document)
    monkeypatch.setattr(runner, "load_toml", lambda _path: {"schema_version": "1.1"})
    monkeypatch.setattr(runner, "validate_resolved_config", lambda *_args, **_kwargs: config)
    monkeypatch.setattr(runner, "serialize_resolved_toml_utf8", lambda _raw: b"resolved")
    monkeypatch.setattr(runner, "result_path", lambda *_args, **_kwargs: result.relative_to(repository_root))
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", lambda **_kwargs: {"test": "quantum"})
    monkeypatch.setattr(runner, "launch_fresh_worker", lambda **_kwargs: subprocess.CompletedProcess(["worker"], 0))
    monkeypatch.setattr(
        runner,
        "verify_ordinary_reusable_or_block",
        lambda destination, **kwargs: captured.update(kwargs) or Path(destination),
    )

    assert runner.run_experiment(
        "configs/test-suite/non_gaussian/quantum_vqc_vine_252/reference_condition/experiment.toml",
        "outputs/notebooks/test",
    ) == result

    artifacts = captured["required_artifacts"]
    assert "shots/" in artifacts
    assert "shots/summary.json" in artifacts


def _completed_teacher_result(repo_root: Path) -> tuple[dict[str, str], Path]:
    """Create one minimal completed teacher result for binding tests."""

    producer = repo_root / "p"
    snapshots = producer / "snapshots"
    snapshots.mkdir(parents=True)
    resolved = producer / "resolved.toml"
    resolved.write_bytes(b"resolved")
    snapshot = snapshots / "cifar10_kd_epoch_1_step_000000000003.pt"
    snapshot.write_bytes(b"teacher")
    resolved_digest = sha256_file(resolved)
    relative_snapshot = snapshot.relative_to(producer).as_posix()
    final = {"path": relative_snapshot, "byte_length": snapshot.stat().st_size,
             "sha256": sha256_file(snapshot), "model_state_sha256": "a" * 64,
             "source_config_sha256": "b" * 64, "producer_resolved_toml_sha256": resolved_digest,
             "final_successful_step_count": 3, "epoch": 1}
    (snapshots / "index.json").write_text(json.dumps({"format": "cat_snapshot_index",
        "snapshots": [{"path": relative_snapshot, "checkpoint_id": "epoch_1", "snapshot_epoch": 1,
                       "completed_optimizer_steps": 3, "sha256": final["sha256"]}]}), encoding="utf-8")
    (producer / "provenance.json").write_text(
        json.dumps({"resolved_toml_sha256": resolved_digest, "teacher_final_snapshot": final}),
        encoding="utf-8",
    )
    write_ordinary_status(producer, initial_ordinary_status())
    _finalize_ordinary_status(
        producer,
        load_ordinary_status(producer),
        state="completed",
        completed_global_step=0,
    )
    binding = {
        "path": snapshot.relative_to(repo_root).as_posix(),
        "sha256": sha256_file(snapshot),
        "producer_resolved_toml_sha256": resolved_digest,
    }
    return binding, producer


def test_kd_teacher_binding_injects_only_verified_snapshot_identity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    monkeypatch.setattr(runner, "REPO_ROOT", repo_root)
    binding, _ = _completed_teacher_result(repo_root)
    document = {
        "protocol": {
            "card_id": "cifar10_kd",
            "objective": "knowledge_distillation",
        }
    }

    resolved = runner._bind_prerequisite_artifacts(document, {"teacher_snapshot": binding})

    assert resolved["protocol"]["teacher_snapshot_path"] == binding["path"]
    assert resolved["protocol"]["teacher_snapshot_sha256"] == binding["sha256"]
    assert "teacher_snapshot_path" not in document["protocol"]


def test_kd_teacher_binding_fails_closed_on_missing_or_invalid_evidence(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    monkeypatch.setattr(runner, "REPO_ROOT", repo_root)
    document = {
        "protocol": {
            "card_id": "cifar10_kd",
            "objective": "knowledge_distillation",
        }
    }
    with pytest.raises(ConfigError, match="requires artifact_bindings"):
        runner._bind_prerequisite_artifacts(document, {})

    binding, _ = _completed_teacher_result(repo_root)
    binding["sha256"] = "0" * 64
    with pytest.raises(ConfigError, match="SHA-256 mismatch"):
        runner._bind_prerequisite_artifacts(document, {"teacher_snapshot": binding})


def test_teacher_binding_is_rejected_for_non_kd_protocol() -> None:
    binding = {
        "path": "outputs/notebooks/x/snapshots/cifar10_kd_epoch_1_step_000000000003.pt",
        "sha256": "a" * 64,
        "producer_resolved_toml_sha256": "b" * 64,
    }
    with pytest.raises(ConfigError, match="only for a knowledge_distillation consumer"):
        runner._bind_prerequisite_artifacts(
            {"protocol": {"card_id": "cifar10_loss_sampling", "objective": "cross_entropy"}},
            {"teacher_snapshot": binding},
        )


def test_invalid_config_is_rejected_before_reservation_or_worker(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    repo_root = tmp_path / "repo"
    source = repo_root / "configs/test-suite/bad/experiment.toml"
    source.parent.mkdir(parents=True)
    source.write_text('schema_version = "0.9"\n', encoding="utf-8")
    notebook = repo_root / "notebooks/test.ipynb"
    notebook.parent.mkdir(parents=True)
    notebook.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(runner, "REPO_ROOT", repo_root)
    calls: list[str] = []
    monkeypatch.setattr(runner, "reserve_result_directory", lambda path: calls.append("reserve"))
    monkeypatch.setattr(runner, "launch_fresh_worker", lambda **kwargs: calls.append("worker"))

    with pytest.raises(ConfigError, match="schema_version"):
        runner.run_experiment(Path("configs/test-suite/bad/experiment.toml"), "outputs/notebooks/test")
    assert calls == []


def test_heldout_worker_requires_explicit_snapshot_binding(
    repository_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = load_and_validate_config(HELDOUT)
    resolved = serialize_resolved_toml_utf8(config.raw)
    result = repository_root / "temp/tests/heldout_missing_binding"
    if result.exists():
        import shutil

        shutil.rmtree(result)
    result.mkdir(parents=True)
    resolved_path = result / "resolved.toml"
    resolved_path.write_bytes(resolved)
    write_diagnostic_status(
        result,
        initial_diagnostic_status(),
    )

    with pytest.raises(DataError, match="producer snapshot index binding is missing"):
        runner.run_worker(
            resolved_toml=resolved_path,
            result_dir=result,
            evidence_mode="canonical",
                source_config=HELDOUT,
        )

    status = load_diagnostic_status(result)
    assert status.state == "failed"
    assert status.failure_stage == "data"


def _heldout_cpu_worker_setup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[Path, Path, Mock, Mock]:
    """Create a real diagnostic worker input with isolated execution boundaries."""
    config = load_and_validate_config(HELDOUT)
    repository = tmp_path / "repo"
    source = repository / HELDOUT
    source.parent.mkdir(parents=True)
    source.write_bytes(HELDOUT.read_bytes())
    result = repository / "result"
    result.mkdir()
    resolved = result / "resolved.toml"
    resolved.write_bytes(serialize_resolved_toml_utf8(config.raw))
    write_diagnostic_status(result, initial_diagnostic_status())
    monkeypatch.setattr(runner, "REPO_ROOT", repository)
    binding = Mock(side_effect=DataError("heldout snapshot sentinel"))
    diagnostic = Mock(side_effect=AssertionError("unexpected diagnostic execution"))
    monkeypatch.setattr(runner, "_heldout_snapshot_binding", binding)
    monkeypatch.setattr(runner, "_run_heldout_gradient_diagnostic", diagnostic)
    return result, resolved, binding, diagnostic


def test_heldout_metadata_failure_writes_diagnostic_status(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Publish the original metadata exception as a factual diagnostic failure."""
    result, resolved, binding, diagnostic = _heldout_cpu_worker_setup(monkeypatch, tmp_path)
    error = ConfigError("prepared-data manifest sentinel")
    identity = Mock(side_effect=error)
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", identity)
    with pytest.raises(ConfigError) as caught:
        runner.run_worker(resolved_toml=resolved, result_dir=result, evidence_mode="canonical", source_config=HELDOUT)
    assert caught.value is error
    status = load_diagnostic_status(result)
    assert status.state == "failed"
    assert status.failure_stage == "data"
    assert status.failed_section is None
    assert status.exception_type == type(error).__name__
    assert status.exception_message == str(error)
    identity.assert_called_once()
    binding.assert_not_called()
    diagnostic.assert_not_called()
    assert {path.name for path in result.iterdir()} == {"resolved.toml", "status.json", "diagnostic_summary.json"}


@pytest.mark.parametrize("after_write", [False, True])
def test_heldout_metadata_failure_preserves_publication_error(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, after_write: bool,
        ) -> None:
    """Preserve the original and publication errors before or after status writing."""
    import traceback

    result, resolved, binding, diagnostic = _heldout_cpu_worker_setup(monkeypatch, tmp_path)
    error = ConfigError("prepared-data manifest sentinel")
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", Mock(side_effect=error))
    real_finalize = runner.finalize_diagnostic_failed_result
    publication_error = OSError("diagnostic status publication sentinel")

    def publish(*args: Any, **kwargs: Any) -> None:
        """Fail before or after the real diagnostic status write."""
        if after_write:
            real_finalize(*args, **kwargs)
        raise publication_error

    finalizer = Mock(side_effect=publish)
    monkeypatch.setattr(runner, "finalize_diagnostic_failed_result", finalizer)
    with pytest.raises(ConfigError) as caught:
        runner.run_worker(resolved_toml=resolved, result_dir=result, evidence_mode="canonical", source_config=HELDOUT)
    finalizer.assert_called_once()
    assert caught.value is error
    assert caught.value.__cause__ is publication_error
    rendered = "".join(traceback.format_exception(caught.value))
    assert "OSError: diagnostic status publication sentinel" in rendered
    assert "ConfigError: prepared-data manifest sentinel" in rendered
    status = load_diagnostic_status(result)
    assert status.state == ("failed" if after_write else "running")
    if after_write:
        assert status.failure_stage == "data"
        assert status.failed_section is None
        assert status.exception_type == type(error).__name__
        assert status.exception_message == str(error)
    binding.assert_not_called()
    diagnostic.assert_not_called()
    expected_files = {"resolved.toml", "status.json"}
    if after_write:
        expected_files.add("diagnostic_summary.json")
    assert {path.name for path in result.iterdir()} == expected_files


def test_heldout_metadata_success_reaches_binding_failure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A binding failure after metadata construction still uses the diagnostic handler."""
    result, resolved, binding, diagnostic = _heldout_cpu_worker_setup(monkeypatch, tmp_path)
    identity = Mock(return_value={"test": "cpu"})
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", identity)
    with pytest.raises(DataError) as caught:
        runner.run_worker(resolved_toml=resolved, result_dir=result, evidence_mode="canonical", source_config=HELDOUT)
    assert caught.value is binding.side_effect
    status = load_diagnostic_status(result)
    assert status.state == "failed"
    assert status.failure_stage == "data"
    assert status.failed_section is None
    assert status.exception_type == "DataError"
    assert status.exception_message == "heldout snapshot sentinel"
    identity.assert_called_once()
    binding.assert_called_once()
    diagnostic.assert_not_called()
    assert {path.name for path in result.iterdir()} == {"resolved.toml", "status.json", "diagnostic_summary.json"}


def test_heldout_worker_uses_a_diagnostic_consumer_path_without_training() -> None:
    """Held-out worker dispatch does not enter ordinary workload training."""

    source = inspect.getsource(runner.run_worker)
    diagnostic_branch = source.split("if _is_heldout_gradient(config):", maxsplit=1)[1]
    diagnostic_branch = diagnostic_branch.split("if not ordinary:", maxsplit=1)[0]
    assert "_run_heldout_gradient_diagnostic" in diagnostic_branch
    assert "_build_workload" not in diagnostic_branch
    assert "run_training" not in diagnostic_branch


def _heldout_binding_package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Path, dict[str, str]]:
    """Create a completed CPU producer package for real binding checks."""
    import torch
    from experiments.workloads import mnist

    repo = tmp_path / "repo"
    producer = repo / "p"
    snapshot = producer / "snapshots" / "epoch_001.pt"
    snapshot.parent.mkdir(parents=True)
    assert snapshot.resolve().is_relative_to(repo.resolve())
    source = Path("configs/test-suite/heldout_linear_mnist/producer/experiment.toml")
    resolved = producer / "resolved.toml"
    resolved.write_bytes(source.read_bytes())
    parsed = runner.validate_resolved_config(runner.load_toml(resolved), source_config=resolved)
    assert parsed.experiment.seed == 0
    digest = sha256_file(resolved)
    state = {"linear.weight": torch.zeros((10, 784)), "linear.bias": torch.zeros(10)}
    model_digest = mnist._model_state_sha256(state)
    torch.save({"format": "cat_heldout_model_snapshot", "producer_seed": 0, "snapshot_epoch": 1,
                "completed_optimizer_steps": 235, "producer_resolved_toml_sha256": digest,
                "model_state_sha256": model_digest, "model_state_dict": state}, snapshot)
    index = {"format_version": "cat_heldout_snapshot_index_v1", "producer_seed": 0,
             "source_config": source.as_posix(), "resolved_toml_sha256": digest,
             "snapshots": [{"snapshot_epoch": 1, "completed_optimizer_steps": 235,
                            "path": "snapshots/epoch_001.pt", "byte_length": snapshot.stat().st_size,
                            "sha256": sha256_file(snapshot), "model_state_sha256": model_digest}]}
    index_path = snapshot.parent / "index.json"
    index_path.write_text(json.dumps(index), encoding="utf-8")
    index_digest = sha256_file(index_path)
    provenance = {"source_config": source.as_posix(), "resolved_toml_sha256": digest, "seed": 0,
                  "heldout_snapshot_index": {"path": "snapshots/index.json", "sha256": index_digest}}
    (producer / "provenance.json").write_text(json.dumps(provenance), encoding="utf-8")
    _finalize_ordinary_status(producer, initial_ordinary_status(), state="completed", completed_global_step=2349)
    config = SimpleNamespace(experiment=SimpleNamespace(seed=0),
                             diagnostic=SimpleNamespace(heldout_gradient=SimpleNamespace(snapshot_epoch=1)))
    binding = {"path": index_path.relative_to(repo).as_posix(), "sha256": index_digest,
               "producer_resolved_toml_sha256": digest}
    monkeypatch.setattr(runner, "REPO_ROOT", repo)
    return config, snapshot, binding


def test_heldout_snapshot_binding_accepts_matching_index(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Held-out diagnostics bind one exact same-seed producer snapshot."""
    config, snapshot, binding = _heldout_binding_package(tmp_path, monkeypatch)
    assert runner._heldout_snapshot_binding(config, {"producer_snapshot_index": binding}) == snapshot


@pytest.mark.parametrize(
    "index_updates",
    (
        {"source_config": "configs/other.toml"},
        {"resolved_toml_sha256": "0" * 64},
        {"producer_seed": 1},
        {"snapshots": []},
    ),
)
def test_heldout_snapshot_binding_rejects_stale_index_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    index_updates: dict[str, object],
) -> None:
    """Reach the real index check with one stale index field."""
    config, snapshot, binding = _heldout_binding_package(tmp_path, monkeypatch)
    assert runner._heldout_snapshot_binding(config, {"producer_snapshot_index": binding}) == snapshot
    index_path = snapshot.parent / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index.update(index_updates)
    index_path.write_text(json.dumps(index), encoding="utf-8")
    binding["sha256"] = sha256_file(index_path)
    provenance_path = snapshot.parent.parent / "provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    provenance["heldout_snapshot_index"]["sha256"] = binding["sha256"]
    provenance_path.write_text(json.dumps(provenance), encoding="utf-8")
    calls: list[Path] = []
    original = runner.heldout_index_entry
    def observe(path: Path, **kwargs: Any) -> Any:
        """Forward the actual index validation."""
        calls.append(path)
        return original(path, **kwargs)
    monkeypatch.setattr(runner, "heldout_index_entry", observe)
    expected = DataError if "snapshots" in index_updates else EvidenceIntegrityError
    message = "heldout snapshot missing" if expected is DataError else "heldout snapshot mismatch"
    with pytest.raises(expected, match=f"^{message}$") as caught:
        runner._heldout_snapshot_binding(config, {"producer_snapshot_index": binding})
    assert type(caught.value) is expected
    assert calls == [index_path]


def test_heldout_snapshot_binding_rejects_mismatched_snapshot_index(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject an index digest that differs from the producer provenance."""
    config, snapshot, binding = _heldout_binding_package(tmp_path, monkeypatch)
    assert runner._heldout_snapshot_binding(config, {"producer_snapshot_index": binding}) == snapshot
    binding["sha256"] = "0" * 64
    calls: list[Path] = []
    original = runner.heldout_producer_evidence
    def observe(path: Path, digest: str) -> Any:
        """Forward the actual producer evidence check."""
        calls.append(path)
        return original(path, digest)
    monkeypatch.setattr(runner, "heldout_producer_evidence", observe)
    with pytest.raises(EvidenceIntegrityError, match="^heldout snapshot mismatch$") as caught:
        runner._heldout_snapshot_binding(config, {"producer_snapshot_index": binding})
    assert type(caught.value) is EvidenceIntegrityError
    assert calls == [snapshot.parent / "index.json"]


def test_heldout_diagnostic_writer_emits_current_terminal_artifacts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    result = tmp_path / "heldout_writer"
    result.mkdir(parents=True)
    (result / "resolved.toml").write_text('schema_version = "1.0"\n', encoding="utf-8")
    status = initial_diagnostic_status()
    metadata = DiagnosticTerminalMetadata(
        status=status,
        seed=0,
        device="cuda",
        provenance={"format_version": "cat_provenance_v1", "resolved_toml_sha256": "d" * 64},
    )

    from experiments.workloads import mnist

    monkeypatch.setattr(
        mnist,
        "evaluate_heldout_linear_mnist",
        lambda config, snapshot, index, digest: {
            "draw_plan": {"format_version": "cat_heldout_draw_plan_v1", "rows": []},
            "active_set": {"active_indices": [0], "dormant_indices": [1]},
            "truth_rows": [
                {
                        "truth_row_id": 0,
                        "draw_id": 1,
                    "truth_digest": "a" * 64,
                        "prediction_digest": "b" * 64,
                        "sse": 0.0,
                        "sst": 0.0,
                        "mse": 0.0,
                        "mae": 0.0,
                        "bias": 0.0,
                    }
            ],
            "summary": {
                "snapshot_epoch": 1,
                "estimator": "zero",
                "conditional_mse": None,
                "conditional_rmse": None,
                "conditional_mae": None,
                "conditional_bias": None,
                "zero_fill_mse": None,
                "zero_fill_rmse": None,
                "zero_fill_mae": None,
                "zero_fill_bias": None,
                "mean_fill_mse": None,
                "mean_fill_rmse": None,
                "mean_fill_mae": None,
                "mean_fill_bias": None,
                "r2_hold": None,
                "r2_applicability": "not_applicable",
                "r2_reason": "empty_dormant_set",
                "gamma_active_contribution": 0.0,
                "gamma_dormant_contribution": 0.0,
                "gamma_alignment": 0.0,
            },
        },
    )
    ticks = iter((10.0, 12.5))
    monkeypatch.setattr(runner.time, "perf_counter", lambda: next(ticks))

    runner._run_heldout_gradient_diagnostic(
        config=SimpleNamespace(),
        result_dir=result,
        metadata=metadata,
        snapshot_path=Path("producer/snapshots/epoch1.pt"),
        index_path=Path("producer/snapshots/index.json"),
        index_sha256="a" * 64,
        include_bindings=False,
    )

    assert {
        "resolved.toml",
        "metrics.jsonl",
        "diagnostic_draw_plan.json",
        "heldout_active_set.json",
        "diagnostic_truth.jsonl",
        "diagnostic_summary.json",
        "provenance.json",
        "artifact_hashes.json",
        "status.json",
    } <= {path.relative_to(result).as_posix() for path in result.rglob("*") if path.is_file()}
    assert json.loads((result / "diagnostic_summary.json").read_text())["diagnostic_elapsed_seconds"] == 2.5
    truth_rows = [
        json.loads(line)
        for line in (result / "diagnostic_truth.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert {"draw_id", "truth_digest", "prediction_digest", "sse", "sst", "mse", "mae", "bias"} <= truth_rows[0].keys()
    metric_rows = [
        json.loads(line)
        for line in (result / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    for row in metric_rows:
        assert not {
            "cat_warmup_step",
            "active_count",
            "dormant_count",
            "warmup_phase",
            "sparse_phase",
        }.intersection(row)
        assert not {
            "training_loss",
            "optimizer_step",
            "learning_rate",
            "training_elapsed_seconds",
        }.intersection(row)
        assert not {"comparison_gate", "winner", "cross_method_gate"}.intersection(row)
    assert not {
        "conditional_mse",
        "conditional_rmse",
        "conditional_mae",
        "conditional_bias",
        "zero_fill_mse",
        "mean_fill_mse",
        "conditional_variance_calibration_ratio",
    }.intersection(metric_rows[0])
    assert {
        "conditional_mse",
        "conditional_rmse",
        "conditional_mae",
        "conditional_bias",
        "zero_fill_mse",
        "mean_fill_mse",
    } <= metric_rows[-1].keys()
    summary = json.loads((result / "diagnostic_summary.json").read_text())
    assert summary["r2_hold"] is None
    assert summary["gamma_alignment"] == 0.0
    assert "conditional_variance_calibration_ratio" not in summary


def test_activated_quantum_route_dispatches_through_public_workload_builder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sentinel = object()
    from experiments.workloads import quantum

    monkeypatch.setattr(quantum, "build_quantum_workload", lambda config, **_kwargs: sentinel)
    config = SimpleNamespace(
        use_case=_use_case("synthetic_binary_vqc120", "synthetic_binary_vqc120")
    )
    assert runner._build_workload(config) is sentinel


@pytest.mark.parametrize("cleanup", ["verified", "unknown"])
def test_diagnostic_setup_failure_publication_respects_cleanup(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cleanup: str
        ) -> None:
    """Only verified cleanup permits factual setup failure publication."""

    result = tmp_path / "result"
    binding = {"producer_snapshot_index": {
        "path": "outputs/notebooks/producer/snapshots/index.json",
        "sha256": "a" * 64,
        "producer_resolved_toml_sha256": "b" * 64,
    }}
    config = SimpleNamespace(raw={}, source_config=HELDOUT,
                             experiment=SimpleNamespace(seed=0, device="cuda"),
                             diagnostic=SimpleNamespace(kind="heldout_gradient"))
    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(runner, "_repo_relative_file", lambda path: HELDOUT)
    monkeypatch.setattr(runner, "_validate_run_output_root", lambda path: tmp_path)
    monkeypatch.setattr(runner, "_validate_artifact_bindings", lambda bindings: binding)
    monkeypatch.setattr(runner, "load_toml", lambda path: {})
    monkeypatch.setattr(runner, "resolve_extends", lambda path, document: document)
    monkeypatch.setattr(runner, "_bind_prerequisite_artifacts", lambda document, bindings: document)
    monkeypatch.setattr(runner, "validate_resolved_config", lambda *args, **kwargs: config)
    monkeypatch.setattr(runner, "_run_result_path", lambda *args, **kwargs: result)
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", lambda **kwargs: {})
    original = OSError("CreateJobObjectW failed with Windows error 987654")
    outer = (BoundedSubprocessSetupError("verified setup failure") if cleanup == "verified"
             else BoundedSubprocessCleanupError("child cleanup is unknown"))
    captured: dict[str, bytes] = {}

    def fail_launch(**kwargs: object) -> None:
        binding_path = kwargs["bindings_path"]
        assert isinstance(binding_path, Path)
        captured["status"] = (result / "status.json").read_bytes()
        captured["bindings"] = binding_path.read_bytes()
        captured["resolved"] = (result / "resolved.toml").read_bytes()
        raise outer from original

    monkeypatch.setattr(runner, "launch_fresh_worker", fail_launch)
    with pytest.raises(type(outer)) as caught:
        runner.run_experiment(HELDOUT, tmp_path, artifact_bindings=binding)
    assert caught.value is outer
    assert caught.value.__cause__ is original
    binding_path = result / runner.INPUT_BINDINGS_FILENAME
    assert binding_path.read_bytes() == captured["bindings"]
    assert (result / "resolved.toml").read_bytes() == captured["resolved"]
    if cleanup == "verified":
        status = load_diagnostic_status(result)
        assert status.state == "failed"
        assert status.failure_stage == "setup"
        assert status.failed_section is None
        assert status.exception_type == type(original).__name__
        assert status.exception_message == str(original)
    else:
        assert (result / "status.json").read_bytes() == captured["status"]
        assert load_diagnostic_status(result).state == "running"

@pytest.mark.parametrize("steps, required", [(1, False), (256, True), (2304, True)])
def test_host_heavy_tail_snapshot_result_contract(steps: int, required: bool) -> None:
    config = SimpleNamespace(
        use_case=_use_case("synthetic_heavy_tail_copula"),
        training={"epochs": 1, "max_steps": steps},
        control=None,
        quantum=None,
    )
    artifacts = runner._ordinary_required_artifacts_for_config(config)
    assert ("snapshots/index.json" in artifacts) is required


def test_host_heavy_tail_snapshot_requires_each_reached_file() -> None:
    """Each reached scientific snapshot is required for result reuse."""

    config = SimpleNamespace(
        use_case=_use_case("synthetic_heavy_tail_copula"),
        training={"epochs": 1, "max_steps": 767}, control=None, quantum=None,
    )
    artifacts = runner._ordinary_required_artifacts_for_config(config)
    assert "snapshots/evaluation_step_256_step_000000000256.pt" in artifacts
    assert "snapshots/evaluation_step_512_step_000000000512.pt" in artifacts
    assert "snapshots/evaluation_step_768_step_000000000768.pt" not in artifacts


def test_host_heavy_tail_snapshot_runner_paths(tmp_path: Path) -> None:
    """Runner accepts the repository pytest output root and rejects temp TOMLs."""

    assert runner._validate_run_output_root(tmp_path / "results") == tmp_path / "results"
    source = tmp_path / "experiment.toml"
    source.write_text("", encoding="utf-8")
    with pytest.raises(ConfigError, match="experiment TOMLs must be under"):
        runner._repo_relative_file(source)
    outside = runner.REPO_ROOT / "temp" / "not-a-pytest-output"
    with pytest.raises(ValueError, match="notebook_output_root"):
        runner._validate_run_output_root(outside)


def test_runner_rejects_external_output_root(tmp_path: Path) -> None:
    """The runner rejects repository temporary paths as output roots."""

    outside = runner.REPO_ROOT / "temp" / "not-a-pytest-output"
    with pytest.raises(ValueError, match="notebook_output_root"):
        runner._validate_run_output_root(outside)


def test_runner_uses_public_workload_boundary() -> None:
    """Runner dispatch stays on the public workload entry point."""

    source = inspect.getsource(runner.run_experiment)
    assert "_workload_private" not in source
    assert "is_vision_epoch_config" in source


@pytest.mark.parametrize("fault", ["missing_index", "missing_file", "empty", "duplicate", "step", "path", "digest", "none"])
def test_host_heavy_tail_snapshot_reuse_checks_index_identity(tmp_path: Path, fault: str) -> None:
    """Reuse checks identities generated by the actual writer and recorder."""

    from tests.experiments.test_training_sections import _heavy_tail_host_result

    config = load_and_validate_config("configs/test-suite/non_gaussian/synthetic_heavy_tail_copula/snapshot_baseline/experiment.toml")
    resolved = serialize_resolved_toml_utf8(config.raw)
    digest = hashlib.sha256(resolved).hexdigest()
    root = tmp_path / "result"
    _heavy_tail_host_result(root, config=config, planned_steps=256, resolved_bytes=resolved, digest=digest)
    index_path = root / "snapshots/index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    row = index["snapshots"][0]
    if fault == "missing_index":
        index_path.unlink()
    elif fault == "missing_file":
        (root / row["path"]).unlink()
    elif fault == "empty":
        index["snapshots"] = []
    elif fault == "duplicate":
        index["snapshots"].append(dict(row))
    elif fault == "step":
        row["step"] = 255
    elif fault == "path":
        row["path"] = "snapshots/other.pt"
    elif fault == "digest":
        row["sha256"] = "0" * 64
    if fault != "missing_index":
        outputs.write_json_atomic(index_path, index)
    if fault == "none":
        runner._validate_heavy_tail_snapshot_index(root, planned_steps=256, resolved_digest=digest, config=config)
    else:
        with pytest.raises(outputs.ExistingResultError, match="snapshot"):
            runner._validate_heavy_tail_snapshot_index(root, planned_steps=256, resolved_digest=digest, config=config)


def test_host_heavy_tail_snapshot_no_reached_prefix(tmp_path: Path) -> None:
    """A completed bounded run before step 256 needs no index."""

    from tests.experiments.test_training_sections import _heavy_tail_host_result

    config = load_and_validate_config("configs/test-suite/non_gaussian/synthetic_heavy_tail_copula/snapshot_baseline/experiment.toml")
    resolved = serialize_resolved_toml_utf8(config.raw)
    digest = hashlib.sha256(resolved).hexdigest()
    root = tmp_path / "result"
    _heavy_tail_host_result(root, config=config, planned_steps=1, resolved_bytes=resolved, digest=digest)
    runner._validate_heavy_tail_snapshot_index(root, planned_steps=1, resolved_digest=digest, config=config)


@pytest.mark.parametrize("empty_index", [False, True])
def test_host_heavy_tail_snapshot_existing_result_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_index: bool,
) -> None:
    """The runner rejects a correctly hashed empty index from an otherwise complete run."""

    import hashlib
    from tests.experiments.test_training_sections import _heavy_tail_host_result

    source = Path("configs/test-suite/non_gaussian/synthetic_heavy_tail_copula/snapshot_baseline/experiment.toml")
    config = load_and_validate_config(source)
    resolved = serialize_resolved_toml_utf8(config.raw)
    digest = hashlib.sha256(resolved).hexdigest()
    output_root = tmp_path / "results"
    result = runner.REPO_ROOT / runner._run_result_path(output_root, source_config=source, resolved_toml_sha256=digest)
    _heavy_tail_host_result(result, config=config, planned_steps=256, resolved_bytes=resolved, digest=digest)
    if empty_index:
        outputs.write_json_atomic(result / "snapshots/index.json", {"format": "cat_snapshot_index", "snapshots": []})
    identity = {"identity": "host-test"}
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", lambda **kwargs: identity)
    outputs.write_provenance(result, {
        "format_version": "cat_provenance_v1p8", "execution_identity": identity,
        "resolved_toml_sha256": digest, "source_config": source.as_posix(),
        "result_path": result.relative_to(runner.REPO_ROOT).as_posix(),
    })
    if empty_index:
        with pytest.raises(outputs.ExistingResultError, match="snapshot index"):
            runner.run_experiment(source, output_root)
    else:
        assert runner.run_experiment(source, output_root) == result


@pytest.mark.parametrize("field", [
    "checkpoint_id", "completed_global_step",
    "path", "sha256", "runtime_state_sha256",
    "cumulative_training_wall_time_seconds_at_checkpoint", "checkpoint_artifact_completion_elapsed_seconds",
    "learning_rate_current", "learning_rate_next", "producer_result", "producer_config", "epoch",
])
@pytest.mark.parametrize("missing", [False, True])
def test_host_heavy_tail_snapshot_completion_fields(tmp_path: Path, field: str, missing: bool) -> None:
    """The final snapshot completion agrees with the actual writer and recorder."""

    from tests.experiments.test_training_sections import _heavy_tail_host_result

    config = load_and_validate_config("configs/test-suite/non_gaussian/synthetic_heavy_tail_copula/snapshot_baseline/experiment.toml")
    resolved = serialize_resolved_toml_utf8(config.raw)
    digest = hashlib.sha256(resolved).hexdigest()
    root = tmp_path / "result"
    _heavy_tail_host_result(root, config=config, planned_steps=512, resolved_bytes=resolved, digest=digest)
    index_path = root / "snapshots/index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    assert [row["step"] for row in index["snapshots"]] == [256, 512]
    row = index["snapshots"][-1]
    if missing:
        del row[field]
    else:
        row[field] = {"invalid": True}
    outputs.write_json_atomic(index_path, index)
    with pytest.raises(outputs.ExistingResultError, match="snapshot"):
        runner._validate_heavy_tail_snapshot_index(root, planned_steps=512, resolved_digest=digest, config=config)


@pytest.mark.parametrize("corrupt", [False, True])
def test_host_heavy_tail_snapshot_just_completed_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, corrupt: bool,
) -> None:
    """The ordinary runner validates the final row after actual host finalisation."""

    import hashlib
    from tests.experiments.test_training_sections import _heavy_tail_host_result

    source = Path("configs/test-suite/non_gaussian/synthetic_heavy_tail_copula/snapshot_baseline/experiment.toml")
    config = load_and_validate_config(source)
    resolved = serialize_resolved_toml_utf8(config.raw)
    digest = hashlib.sha256(resolved).hexdigest()
    identity = {"identity": "host-test"}
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", lambda **kwargs: identity)

    def launch(*, resolved_toml_path: Path, result_dir: Path, **kwargs: object) -> None:
        """Replace device execution with the real host training and finalisation fixture."""
        del kwargs
        _heavy_tail_host_result(result_dir, config=config, planned_steps=256,
                                resolved_bytes=resolved_toml_path.read_bytes(), digest=digest)
        if corrupt:
            path = result_dir / "snapshots/index.json"
            index = json.loads(path.read_text(encoding="utf-8"))
            index["snapshots"][0]["completed_global_step"] = 255
            outputs.write_json_atomic(path, index)
        outputs.write_provenance(result_dir, {
            "format_version": "cat_provenance_v1p8", "execution_identity": identity,
            "resolved_toml_sha256": digest, "source_config": source.as_posix(),
            "result_path": result_dir.relative_to(runner.REPO_ROOT).as_posix(),
        })

    monkeypatch.setattr(runner, "launch_fresh_worker", launch)
    if corrupt:
        with pytest.raises(outputs.ExistingResultError, match="snapshot completion"):
            runner.run_experiment(source, tmp_path / "results")
    else:
        result = runner.run_experiment(source, tmp_path / "results")
        assert load_ordinary_status(result).completed_global_step == 255


@pytest.mark.parametrize("fault", ["reordered", "extra", "duplicate", "wrong_status", "failed_status", "none"])
def test_host_heavy_tail_snapshot_two_boundary_lifecycle(tmp_path: Path, fault: str) -> None:
    """The final status and both indexed rows describe the same successful run."""

    from tests.experiments.test_training_sections import _heavy_tail_host_result

    config = load_and_validate_config("configs/test-suite/non_gaussian/synthetic_heavy_tail_copula/snapshot_baseline/experiment.toml")
    resolved = serialize_resolved_toml_utf8(config.raw)
    digest = hashlib.sha256(resolved).hexdigest()
    root = tmp_path / "result"
    _heavy_tail_host_result(root, config=config, planned_steps=512, resolved_bytes=resolved, digest=digest)
    path = root / "snapshots/index.json"
    index = json.loads(path.read_text(encoding="utf-8"))
    if fault == "reordered":
        index["snapshots"].reverse()
    elif fault == "extra":
        index["snapshots"].append(dict(index["snapshots"][-1]))
    elif fault == "duplicate":
        index["snapshots"][1] = dict(index["snapshots"][0])
    elif fault in {"wrong_status", "failed_status"}:
        status = json.loads((root / "status.json").read_text(encoding="utf-8"))
        if fault == "wrong_status":
            status["completed_global_step"] = 512
        else:
            status["state"] = "failed"
        outputs.write_json_atomic(root / "status.json", status)
    outputs.write_json_atomic(path, index)
    if fault == "none":
        runner._validate_heavy_tail_snapshot_index(root, planned_steps=512, resolved_digest=digest, config=config)
    else:
        with pytest.raises(outputs.ExistingResultError):
            runner._validate_heavy_tail_snapshot_index(root, planned_steps=512, resolved_digest=digest, config=config)


def test_movielens_rng_draw_plan_and_provenance() -> None:
    """MovieLens provenance hashes actual planned domains and excludes estimator identity."""
    from cat.common import derive_seed
    from cat.selectors.base import SelectorEngine
    from experiments.workloads import movielens
    provenance = SimpleNamespace(u1_base_sha256="a", u1_test_sha256="b", train_source_rows=80000,
                                 validation_source_rows=20000, train_positive_count=44140,
                                 validation_positive_count=11235)
    loader = SimpleNamespace(dataset=SimpleNamespace(provenance=provenance))
    class Loader:
        dataset = loader.dataset
        def __len__(self) -> int:
            return 4
    train = Loader()
    config = SimpleNamespace(experiment=SimpleNamespace(seed=7))
    selector = object.__new__(SelectorEngine)
    selector.geometry = SimpleNamespace(candidate_indices=range(168000), units=range(64))
    selector.root_seed = 7
    selector.active_ratio = 0.25
    selector.active_count = None
    selector.warmup_steps = 2
    selector.selector_name = "random_sparse_architectural"
    selector.selector_unit = "embedding_dimension_tile"
    selector._selection_seed_counters = None
    selector._selection_warmup_step = None
    baseline = movielens._movielens_rng_metadata(config, train, 5, None)
    cat = movielens._movielens_rng_metadata(config, train, 5, selector)
    plans = cat["child_stream_draw_plans"]
    assert plans["model_initialisation"]["derived_seed"] == derive_seed(7, "model_initialisation")
    assert plans["dataloader_order"]["epoch_count"] == 2
    assert plans["dataloader_order"]["algorithm"] == "python_random_shuffle"
    assert derive_seed(7, "dataloader_order", 1) == movielens._derive_seed(7, "dataloader_order", 1)
    assert plans["movielens_negative_pair"]["counter_rule"] == ["user", "item"]
    assert plans["movielens_negative_pair"]["u1_base_sha256"] == "a"
    assert plans["dropout"]["counter_rule"] == ["step", "layer", 0]
    assert plans["dropout"]["layers"] == [0, 1]
    assert plans["selector"]["sparse_step_start"] == 2
    assert plans["selector"]["sparse_step_stop"] == 5
    assert plans["selector"]["coordinate_budget"] == 42000
    assert selector._selector_seed(2) == derive_seed(7, "selector", 2)
    assert "selector" not in baseline["child_stream_domains"]
    def record(metadata: Any) -> Any:
        return runner._ordinary_rng_record(config, SimpleNamespace(metadata={"rng": metadata}))
    first = record(cat)
    again = record(movielens._movielens_rng_metadata(config, train, 5, selector))
    assert first == again
    assert all(len(value) == 64 for value in first["child_stream_state_digests"].values())
    for domain in baseline["child_stream_domains"]:
        assert record(baseline)["child_stream_state_digests"][domain] == first["child_stream_state_digests"][domain]
    digest = first["child_stream_state_digests"]["selector"]
    for horizon, warmup, ratio in ((6, 2, .25), (5, 3, .25), (5, 2, .5)):
        selector.warmup_steps = warmup
        selector.active_ratio = ratio
        changed = record(movielens._movielens_rng_metadata(config, train, horizon, selector))
        assert changed["child_stream_state_digests"]["selector"] != digest
    selector.warmup_steps = 10
    assert movielens._movielens_rng_metadata(config, train, 5, selector)["child_stream_draw_plans"]["selector"]["sparse_step_start"] is None
    selector.warmup_steps = 0
    selector.active_ratio = 1.0
    assert movielens._movielens_rng_metadata(config, train, 5, selector)["child_stream_draw_plans"]["selector"]["sparse_step_start"] is None
    assert json.loads(json.dumps(first, allow_nan=False)) == first
    # These independently constructed host selectors exercise metadata only.
    import copy
    selectors = [copy.copy(selector), copy.copy(selector)]
    for matched in selectors:
        matched.warmup_steps = 2
        matched.active_ratio = .25
    conditions = [SimpleNamespace(experiment=SimpleNamespace(seed=7), estimator=name)
                  for name in ("zero", "lre")]
    matched_plans = [movielens._movielens_rng_metadata(condition, train, 5, bound)
                     for condition, bound in zip(conditions, selectors, strict=True)]
    matched_records = [runner._ordinary_rng_record(condition, SimpleNamespace(metadata={"rng": plan}))
                       for condition, plan in zip(conditions, matched_plans, strict=True)]
    assert matched_plans[0]["child_stream_draw_plans"]["selector"] == matched_plans[1]["child_stream_draw_plans"]["selector"]
    assert matched_records[0]["child_stream_state_digests"]["selector"] == matched_records[1]["child_stream_state_digests"]["selector"]
    other_config = SimpleNamespace(experiment=SimpleNamespace(seed=8))
    other_selector = copy.copy(selectors[0])
    other_selector.root_seed = 8
    other_plan = movielens._movielens_rng_metadata(other_config, train, 5, other_selector)
    other_record = runner._ordinary_rng_record(other_config, SimpleNamespace(metadata={"rng": other_plan}))
    for domain, value in first["child_stream_state_digests"].items():
        assert other_record["child_stream_state_digests"][domain] != value


@pytest.mark.parametrize("mode", ["range_zero", "range_gaussian", "range_student", "fit_mnist", "fit_synthetic"])
@pytest.mark.parametrize("fail_retention", [False, True])
@pytest.mark.parametrize("cleanup_failure", [False, True])
def test_student_boundary_recorder_real_worker_status(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str, fail_retention: bool, cleanup_failure: bool
) -> None:
    if fail_retention and mode != "range_zero":
        pytest.skip("partial retention is covered by the zero control")
    if cleanup_failure and (not fail_retention or mode != "range_zero"):
        pytest.skip("cleanup failure is covered by partial retention")
    import runpy
    import torch
    import experiments.training as training
    import experiments.workloads._reference as reference

    helpers = runpy.run_path(str(Path(__file__).parent / "test_training_sections.py"))
    student_helpers = runpy.run_path(str(Path(__file__).parents[1] / "cat/test_student_t_copula_conformance.py"))
    result = tmp_path / "result"
    result.mkdir()
    resolved = result / "resolved.toml"
    resolved.write_text('schema_version = "1.1"\n', encoding="utf-8")
    resolved_digest = sha256_file(resolved)
    status = initial_ordinary_status()
    protocol = "synthetic_heavy_tail" if mode == "fit_synthetic" else "student_mnist49"
    config = SimpleNamespace(raw={}, source_config=BASELINE,
                             experiment=SimpleNamespace(seed=7, device="cuda"),
                             use_case=_use_case(protocol),
                             data=SimpleNamespace(subset=SimpleNamespace(train_examples=257), batch_size=1),
                             training=_training(max_steps=257, epochs=1),
                             cat=SimpleNamespace(warmup_steps=256))
    monkeypatch.setattr(runner, "_verify_worker_resolved_input", lambda *_args: status)
    monkeypatch.setattr(runner, "load_toml", lambda *_args: {})
    monkeypatch.setattr(runner, "validate_resolved_config", lambda *_args, **_kwargs: config)
    monkeypatch.setattr(runner, "_ordinary_terminal_metadata", lambda *_args: SimpleNamespace(
        status=status, seed=7, device="cuda",
        provenance={"resolved_toml_sha256": resolved_digest}))
    monkeypatch.setattr(runner, "_ordinary_rng_record", lambda *_args: {})
    monkeypatch.setattr(runner, "_preflight_native_cuda_runtime", lambda *_args: None)
    monkeypatch.setattr(runner, "_preflight_lowrank_memory_fit", lambda *_args: None)
    monkeypatch.setattr(reference, "seed_process", lambda *_args: None)
    monkeypatch.setattr(training, "_planned_optimizer_steps", lambda *_args: 257)
    recorder = helpers["_recorder"](result, event_capacity=256)
    recorder.config = config
    stored_steps = []
    original_store = recorder._store_flushed_step
    if fail_retention:
        def store(step):
            stored_steps.append(step)
            if step == 1:
                raise OSError("event read failed")
            original_store(step)
        monkeypatch.setattr(recorder, "_store_flushed_step", store)
    monkeypatch.setattr(recorder, "record_completed_cat_step", lambda **_kwargs: None)
    monkeypatch.setattr(recorder, "record_language_activity", lambda *_args, **_kwargs: None)
    selector_latch = torch.zeros((), dtype=torch.int32)
    estimator_latch = torch.zeros((), dtype=torch.int32)
    if mode.startswith("fit_") or mode == "range_student":
        values, mask = student_helpers["_host_data"]()
        estimator = student_helpers["_host_fit"](values, mask)
        estimator.observation_count = 256
        estimator.fatal_estimator_status = estimator_latch
    else:
        estimator = SimpleNamespace(fatal_estimator_status=estimator_latch)
    seen = []
    snapshots = []
    released_slots = []

    class Cat:
        options = SimpleNamespace(warmup_steps=256)
        last_selection = None
        last_estimate = None
        last_flop_facts = None
        def __init__(self):
            self.recorder = recorder
            self.selector = SimpleNamespace(fatal_selector_status=selector_latch)
            self.estimator = estimator
        def step(self, batch, *, global_step):
            seen.append(global_step)
            helpers["_record_completed_step"](recorder, global_step, record_work=False)
            return SimpleNamespace(prediction=None, loss=None)
        def report(self):
            error = int(selector_latch.item())
            return {"completed_global_step": len(seen), "first_failed_step": -1,
                    "runtime_error": error or None, "estimator_error": None,
                    "estimator": {"estimator_name": "student_t_copula", "warmup_steps": 256,
                                  "fit_ready": not mode.startswith("fit_")}}
        def execution_report(self):
            error = int(selector_latch.item())
            return {"completed_global_step": len(seen), "first_failed_step": -1,
                    "runtime_error": error or None, "estimator_error": None}

    def range_guard():
        def release(slot):
            released_slots.append(slot)
            if cleanup_failure and slot == 2:
                raise OSError("slot release failed")
        recorder._step_recorder = SimpleNamespace(release_slot=release)
        selector_receipt = torch.zeros_like(selector_latch)
        estimator_receipt = torch.zeros_like(estimator_latch)
        selector_latch.fill_(8)
        return selector_receipt, estimator_receipt

    workload = SimpleNamespace(
        metadata={"student_warmup_range_guard": range_guard if mode.startswith("range_") else None},
        train_loader=range(257), model=SimpleNamespace(), cat_step=Cat(),
        cat_recorder=recorder,
        cat_step_for_batch=None,
        _model_provenance={"class": "SimpleNamespace", "parameters": [{}], "groups": [{}]},
        completed_work_counts=lambda _batch: (0, 0),
        snapshot_after_steps={256: "warmup"}, snapshot_writer=lambda **kwargs: snapshots.append(kwargs),
    )
    monkeypatch.setattr(runner, "_build_workload", lambda *_args, **_kwargs: workload)
    with pytest.raises(RuntimeError) as caught:
        runner.run_worker(resolved_toml=resolved, result_dir=result, evidence_mode="canonical",
                          source_config=BASELINE)
    persisted = load_ordinary_status(result)
    expected_prefix = 256
    assert persisted.state == "failed" and persisted.completed_global_step == expected_prefix
    assert persisted.exception_message == str(caught.value)
    assert seen == list(range(256)) and snapshots == []
    if fail_retention:
        assert stored_steps == []
    else:
        assert recorder._last_flushed_completed_step >= 0
def test_json_digest_rejects_key_collisions_and_repr_fallbacks() -> None:
    """Runner identity digests must reject unsupported and non-string inputs."""

    with pytest.raises(runner.ConfigError, match="mapping keys must be strings"):
        runner._json_digest({1: "integer", "1": "string"})
    with pytest.raises(runner.ConfigError, match="unsupported value type"):
        runner._json_digest({"value": object()})
    with pytest.raises(runner.ConfigError, match="finite"):
        runner._json_digest({"value": float("inf")})
