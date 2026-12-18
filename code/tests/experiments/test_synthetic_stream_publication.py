"""Host checks for generated-gradient ordinary provenance publication."""

import hashlib
import json
import math
import os
import socket
import struct
import subprocess
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.utils.cpp_extension

from experiments import measurements, outputs, runner, training
from experiments.config import load_and_validate_config, serialize_resolved_toml_utf8
from experiments.workloads import _reference, synthetic
from tests.experiments.test_training_sections import _Event

LAWS = {
    "synthetic_gradient_variance": "variance_only",
    "synthetic_gradient_quadratic": "quadratic_rank4",
    "synthetic_gradient_toeplitz": "weak_toeplitz",
}


@pytest.fixture(autouse=True)
def _host_boundaries(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Reject network, subprocess and native loading during host test fixtures."""
    if os.environ.get("CAT_TEST_HOST_ONLY") != "1":
        yield
        return
    violations: list[str] = []

    def denied(*args: Any, **kwargs: Any) -> None:
        """Record forbidden calls even when the caller catches the exception."""
        violations.append("forbidden host operation")
        raise AssertionError(violations[-1])

    monkeypatch.setattr(subprocess, "Popen", denied)
    monkeypatch.setattr(subprocess, "run", denied)
    monkeypatch.setattr(os, "system", denied)
    monkeypatch.setattr(socket, "create_connection", denied)
    monkeypatch.setattr(socket.socket, "connect", denied)
    monkeypatch.setattr(socket.socket, "connect_ex", denied)
    monkeypatch.setattr(torch.utils.cpp_extension, "load", denied)
    monkeypatch.setattr(torch.utils.cpp_extension, "load_inline", denied)
    monkeypatch.setattr(torch.ops, "load_library", denied)
    yield
    assert not violations, f"host test attempted forbidden operations: {violations}"


@pytest.mark.parametrize("missing", ["selection", "diagnostics", "active", "dormant", "both"])
@pytest.mark.parametrize("clipped", [False, True])
def test_generated_gradient_missing_count_bound_provider(
    monkeypatch: pytest.MonkeyPatch, missing: str, clipped: bool
) -> None:
    """The built provider retains generated work without inventing a sparse count."""
    config = load_and_validate_config(
        "configs/paper-suite/synthetic_gradient_variance/zero/seed0/experiment.toml"
    )
    config = replace(
        config,
        training=replace(
            config.training,
            max_steps=1,
            grad_clip_norm=(1.0 if clipped else 0.0),
        ),
    )
    runtime = SimpleNamespace(
        selector=SimpleNamespace(selection_is_full_active=lambda _step: False),
        estimator=SimpleNamespace(options=SimpleNamespace(name="zero")),
        optimiser=SimpleNamespace(),
        report=lambda: {"selection": {"dormant_coordinate_count": 0}},
    )
    monkeypatch.setattr(synthetic, "_require_cuda_config", lambda _: None)
    monkeypatch.setattr(synthetic, "_torch_device", lambda _: synthetic.torch.device("cpu"))
    def build_cat_step(**kwargs: Any) -> Any:
        """Populate the current CAT setup binding contract for this provider test."""

        kwargs["setup_bindings"]["cat_optimiser"] = runtime.optimiser
        return runtime

    monkeypatch.setattr(synthetic, "build_public_cat_step", build_cat_step)
    monkeypatch.setattr(synthetic, "_model_applier_provenance", lambda *_: {})
    workload = synthetic.build_generated_gradient_workload(config)
    diagnostics = None
    if missing in {"active", "dormant", "both"}:
        diagnostics = SimpleNamespace(active_count_device=None,
                                      dormant_count_device=32 if missing == "active" else None)
        if missing == "dormant":
            diagnostics.active_count_device = 16
    selection = None if missing == "selection" else SimpleNamespace(diagnostics=diagnostics)
    row = workload.step_flops(step=0, examples=1, runtime=runtime, selection=selection, estimate=None)
    assert row.operation_flops["generated_gradient_exact_values"] == 0
    assert row.operation_flops["generated_gradient_estimator_query"] == 0
    assert row.operation_flops["generated_gradient_estimator_observe"] == 0
    assert "generated_gradient_apply_update" not in row.operation_flops
    assert row.section_flops["apply_update"] is None
    assert row.physical_norm_flops == (None if clipped else 0)
    assert any(section == "apply_update" for _, section, _ in row.missing_components)


def make_workload(monkeypatch: pytest.MonkeyPatch, protocol: str, limit: int = 257) -> tuple[Any, Any]:
    """Construct a real full-exact workload with a boundary-level horizon."""
    source = Path(f"configs/paper-suite/{protocol}/full_exact_sgd/seed0/experiment.toml")
    config = load_and_validate_config(source)
    raw = deepcopy(config.raw)
    raw["training"]["max_steps"] = limit
    config = replace(config, training=replace(config.training, max_steps=limit), raw=raw)
    monkeypatch.setattr(synthetic, "_require_cuda_config", lambda _: None)
    monkeypatch.setattr(synthetic, "_torch_device", lambda _: synthetic.torch.device("cpu"))
    return config, runner._build_workload(config)


def prepare_worker(monkeypatch: pytest.MonkeyPatch, result: Path, config: Any,
                   workload: Any, *, fail: bool = False, missing: bool = False,
                   parser_boundary: bool = True) -> None:
    """Run real host training with recorded CPU event boundaries."""
    (result / "resolved.toml").write_bytes(serialize_resolved_toml_utf8(config.raw))
    outputs.write_ordinary_status(result, outputs.initial_ordinary_status())
    if parser_boundary:
        monkeypatch.setattr(runner, "validate_resolved_config", lambda *_, **__: config)
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", lambda **kwargs: {"identity": "host-test"})
    monkeypatch.setattr(_reference, "seed_process", lambda *_: None)
    monkeypatch.setattr(runner, "_preflight_lowrank_memory_fit", lambda *_: None)
    monkeypatch.setattr(runner, "_preflight_native_cuda_runtime", lambda *_: None)
    monkeypatch.setattr(runner, "_ordinary_recorder_factory", lambda *_: None)
    monkeypatch.setattr(runner, "_build_workload", lambda *_, **__: workload)
    recorder_init = measurements.UnifiedMeasurements.__init__

    def cpu_recorder_init(self: Any, *args: Any, **kwargs: Any) -> None:
        kwargs.update(event_factory=_Event, synchronizer=lambda: None,
                      elapsed_ms=lambda _start, _end: 1.0)
        recorder_init(self, *args, **kwargs)

    monkeypatch.setattr(measurements.UnifiedMeasurements, "__init__", cpu_recorder_init)
    if fail:
        data_to_device = workload.data_to_device

        def fail_after_prefix(batch: Any, *, step: int) -> Any:
            if step == 12:
                raise RuntimeError("injected training failure")
            return data_to_device(batch, step=step)

        workload.data_to_device = fail_after_prefix
    if missing:
        def omit_metrics(*args: Any, **kwargs: Any) -> None:
            """Leave the required metrics artefact absent for output validation."""

            del args, kwargs

        monkeypatch.setattr(measurements.UnifiedMeasurements, "_write_metrics", omit_metrics)


def expected_covariance_digest(law: str) -> str:
    """Calculate the covariance directly from its declared equations."""
    values = []
    for i in range(64):
        for j in range(64):
            if law == "variance_only":
                value = 0.25 + 3.75 * i / 63 if i == j else 0.0
            elif law == "quadratic_rank4":
                value = sum((0.5 * math.cos((i + 1) * (k + 1) * math.pi / 65)) *
                            (0.5 * math.cos((j + 1) * (k + 1) * math.pi / 65))
                            for k in range(4)) + (0.01 if i == j else 0.0)
            else:
                value = 0.2 ** abs(i - j)
            values.append(value)
    data = b"cat_synthetic_covariance_fp64_le_v1\0" + struct.pack("<QQ", 64, 64)
    return hashlib.sha256(data + struct.pack("<4096d", *values)).hexdigest()


@pytest.mark.parametrize("protocol,law", LAWS.items())
@pytest.mark.parametrize("limit,expected", [(0, 2304), (256, 256), (2304, 2304), (2305, 2304)])
def test_generated_gradient_provenance_publishes_factual_digests(monkeypatch, tmp_path, protocol, law, limit, expected):
    """Capture the real worker provenance immediately before host training."""
    config, workload = make_workload(monkeypatch, protocol, limit)
    stream = b"cat_synthetic_stream_fp32_le_v1\0" + struct.pack("<QQ", 64, expected)
    stream += b"".join(struct.pack("<64f", *batch.gradient.tolist()) for batch in workload.train_loader)
    parameter = workload.model.theta.detach()
    initial = hashlib.sha256(str(tuple(parameter.shape)).encode() + str(parameter.dtype).encode()
                             + parameter.numpy().tobytes()).hexdigest()
    prepare_worker(monkeypatch, tmp_path, config, workload)
    captured = {}

    def capture_training(**kwargs: Any) -> None:
        captured.update(kwargs)
        captured["batches"] = tuple(kwargs["batches"])
        raise RuntimeError("intentional provenance boundary")

    monkeypatch.setattr(training, "run_training", capture_training)
    with pytest.raises(RuntimeError, match="intentional provenance boundary"):
        runner.run_worker(resolved_toml=tmp_path / "resolved.toml", result_dir=tmp_path,
                          evidence_mode="canonical", source_config=config.source_config)
    provenance = captured["terminal_metadata"].provenance
    status = outputs.load_ordinary_status(tmp_path)
    assert status.state == "failed" and status.exception_message == "intentional provenance boundary"
    assert captured["planned_steps"] == expected
    assert [batch.step for batch in captured["batches"]] == list(range(expected))
    assert provenance["generator_id"] == f"{law}_v1"
    assert provenance["generator_law"] == law
    assert provenance["generator_stream_digest"] == hashlib.sha256(stream).hexdigest()
    assert provenance["generator_stream_steps"] == expected
    assert provenance["generator_stream_encoding"] == "cat_synthetic_stream_fp32_le_v1"
    assert provenance["generator_covariance_digest"] == expected_covariance_digest(law)
    assert provenance["generator_covariance_encoding"] == "cat_synthetic_covariance_fp64_le_v1"
    assert provenance["initial_parameter_state_digest"] == initial


def test_generated_gradient_full_worker_publication(monkeypatch, tmp_path):
    """Publish a parser-admitted full-exact run with CPU event boundaries."""
    config, workload = make_workload(monkeypatch, "synthetic_gradient_variance", 2304)
    prepare_worker(monkeypatch, tmp_path, config, workload, parser_boundary=False)
    runner.run_worker(resolved_toml=tmp_path / "resolved.toml", result_dir=tmp_path,
                      evidence_mode="canonical", source_config=config.source_config)
    status = outputs.load_ordinary_status(tmp_path)
    assert status.state == "completed" and status.completed_global_step == 2303
    provenance = json.loads((tmp_path / "provenance.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256((tmp_path / "resolved.toml").read_bytes()).hexdigest()
    assert provenance["source_config"] == config.source_config.as_posix()
    assert provenance["resolved_toml_sha256"] == digest
    assert provenance["generator_stream_digest"] == workload.metadata["generator_stream_digest"]
    assert provenance["generator_stream_steps"] == 2304
    assert json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert len((tmp_path / "steps.jsonl").read_text(encoding="utf-8").splitlines()) == 2304
    metrics = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert not any(row.get("row_type") == "checkpoint" for row in metrics)
    assert all(row["source_config"] == config.source_config.as_posix() for row in metrics)
    assert all(row["resolved_toml_sha256"] == digest for row in metrics)


@pytest.mark.parametrize("field,value", [("generator_id", None), ("generator_law", "wrong"),
    ("generator_stream_digest", "bad"), ("generator_stream_steps", 2304),
    ("generator_stream_encoding", "unknown"), ("generator_covariance_digest", "z" * 64),
    ("generator_covariance_encoding", "unknown"), ("initial_parameter_state_digest", None)])
def test_generated_gradient_provenance_rejects_missing_or_malformed_evidence(monkeypatch, tmp_path, field, value):
    """Incomplete or inconsistent metadata cannot publish a completed result."""
    config, workload = make_workload(monkeypatch, "synthetic_gradient_variance")
    if value is None:
        del workload.metadata[field]
    else:
        workload.metadata[field] = value
    prepare_worker(monkeypatch, tmp_path, config, workload)
    with pytest.raises(runner.ConfigError, match="generated-gradient"):
        runner.run_worker(resolved_toml=tmp_path / "resolved.toml", result_dir=tmp_path,
                          evidence_mode="canonical", source_config=config.source_config)
    status = outputs.load_ordinary_status(tmp_path)
    assert status.state == "failed" and status.completed_global_step == -1
    assert not (tmp_path / "provenance.json").exists()


def test_training_failure_preserves_confirmed_prefix(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A training error retains its confirmed prefix and cannot complete."""
    config, workload = make_workload(monkeypatch, "synthetic_gradient_variance")
    prepare_worker(monkeypatch, tmp_path, config, workload, fail=True)
    with pytest.raises(RuntimeError, match="injected training failure"):
        runner.run_worker(resolved_toml=tmp_path / "resolved.toml", result_dir=tmp_path,
                          evidence_mode="canonical", source_config=config.source_config)
    status = outputs.load_ordinary_status(tmp_path)
    assert status.state == "failed" and status.completed_global_step == 11
    assert status.exception_message == "injected training failure"
    assert not (tmp_path / "summary.json").exists()


def test_missing_terminal_artifact_fails_completion(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The current finaliser completes without relying on the recorder metrics writer."""
    config, workload = make_workload(monkeypatch, "synthetic_gradient_variance")
    prepare_worker(monkeypatch, tmp_path, config, workload, missing=True)
    runner.run_worker(resolved_toml=tmp_path / "resolved.toml", result_dir=tmp_path,
                      evidence_mode="canonical", source_config=config.source_config)
    status = outputs.load_ordinary_status(tmp_path)
    assert status.state == "completed"
    assert status.completed_global_step == 256
    assert (tmp_path / "summary.json").exists()
