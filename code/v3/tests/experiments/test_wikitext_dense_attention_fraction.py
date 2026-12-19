"""Host tests for dense WikiText attention activity and publication."""

from __future__ import annotations

from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from experiments import measurements, outputs
from experiments.config import load_and_validate_config, serialize_resolved_toml_utf8
from experiments.metrics.evidence import language_activity_row, write_language_activity
from experiments.workloads import wikitext2
from tests.experiments.test_outputs import _finalized_recorder, _write_ordinary_test_provenance


@pytest.mark.parametrize("kind", ["baseline_torch", "baseline_cpp"])
def test_real_dense_builder_activity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    """Keep actual baseline geometry and activity while isolating device setup."""
    config = load_and_validate_config(f"configs/test-suite/transformer_wikitext2/{kind}/experiment.toml")
    monkeypatch.setattr(wikitext2, "require_cuda_config", lambda *_: None)
    monkeypatch.setattr(wikitext2, "seed_process", lambda *_: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda *_: None)
    monkeypatch.setattr(torch.random, "fork_rng", lambda **_: nullcontext())
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self: self)
    monkeypatch.setattr(wikitext2, "build_wikitext2_data", lambda _: (range(8), ()))
    monkeypatch.setattr(wikitext2, "ensure_lowrank_extension_loaded", lambda *_, **__: None)
    monkeypatch.setattr(wikitext2, "require_registered_ops", lambda *_: None)
    monkeypatch.setattr(wikitext2, "build_native_full_control_state",
                        lambda *_, **__: SimpleNamespace(optimizer_applier=object()))
    monkeypatch.setattr(wikitext2, "_model_applier_provenance", lambda *_, **__: {})
    monkeypatch.setattr(wikitext2, "_model_pinned_provenance", lambda *_, **__: {})
    monkeypatch.setattr(wikitext2, "build_dense_optimiser", lambda *_, **__: (object(), "host", ()))
    monkeypatch.setattr(wikitext2, "decay_parameter_projection", lambda *_, **__: ((), ()))
    for name in ("empty", "zeros", "tensor", "full"):
        original = getattr(torch, name)
        def host_factory(*args: Any, _original: Any = original, **kwargs: Any) -> Any:
            """Redirect only builder setup allocations to CPU."""
            if kwargs.get("device") == "cuda":
                kwargs["device"] = "cpu"
            return _original(*args, **kwargs)
        monkeypatch.setattr(torch, name, host_factory)
    workload = wikitext2.build_transformer_workload(config)
    assert "attention_head_count" not in workload._geometry.metadata
    assert workload.metadata["eligible_attention_head_count"] == 0
    pending = language_activity_row(workload, (torch.zeros((1, 2)),), selection=None, global_step=0)
    assert pending is not None and pending["eligible_attention_head_count"] == 0
    write_language_activity(tmp_path, [pending], [])
    row = json.loads((tmp_path / "language_activity/step_activity.jsonl").read_text())
    summary = json.loads((tmp_path / "language_activity/summary.json").read_text())
    assert row["active_attention_head_fraction"] == 1.0
    assert summary["active_attention_head_fraction"] == 1.0


@pytest.mark.parametrize("boundary", ["completion", "reuse"])
@pytest.mark.parametrize("kind", ["baseline_torch", "baseline_cpp"])
@pytest.mark.parametrize("damage", ["valid", "null", "half", "one_half", "one_null",
                                   "missing_row", "missing_summary", "boolean", "nonfinite",
                                   "missing_route", "contradictory_route"])
def test_dense_attention_completion_and_reuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                              boundary: str, kind: str, damage: str) -> None:
    """Validate every dense row and mean before completion and immutable reuse."""
    config = load_and_validate_config(f"configs/test-suite/transformer_wikitext2/{kind}/experiment.toml")
    resolved = serialize_resolved_toml_utf8(config.raw)
    if damage == "missing_route":
        damaged_resolved = resolved.replace(b"[control]", b"[missing_control]")
    elif damage == "contradictory_route":
        damaged_resolved = resolved.replace(b"enabled = false", b"enabled = true")
    else:
        damaged_resolved = resolved
    rows = [{"row_id": step, "global_step": step, "protocol_id": "transformer_wikitext2",
             "token_count": 3, "eligible_attention_head_count": 2,
             "eligible_ffn_block_count": 2, "baseline": True} for step in range(2)]
    field = "active_attention_head_fraction"

    def damage_activity(root: Path) -> None:
        """Change only test-owned activity evidence after the real writer."""
        row_path = root / "language_activity/step_activity.jsonl"
        summary_path = root / "language_activity/summary.json"
        activity = [json.loads(line) for line in row_path.read_text().splitlines()]
        summary = json.loads(summary_path.read_text())
        if damage in {"null", "half", "boolean", "nonfinite"}:
            value = {"null": None, "half": 0.5, "boolean": True, "nonfinite": float("inf")}[damage]
            for row in activity:
                row[field] = value
            summary[field] = value
        elif damage in {"one_half", "one_null"}:
            activity[1][field] = 0.5 if damage == "one_half" else None
            summary[field] = 0.75 if damage == "one_half" else 1.0
        elif damage == "missing_row":
            del activity[0][field]
        elif damage == "missing_summary":
            del summary[field]
        outputs.write_atomic(row_path, "".join(json.dumps(row) + "\n" for row in activity).encode())
        summary_path.write_text(json.dumps(summary, allow_nan=True), encoding="utf-8")

    statuses: list[str] = []
    if boundary == "completion":
        original_writer = measurements.write_language_activity
        original_status = outputs.write_ordinary_status
        def write_damaged(root: Path, staged: Any, artifacts: Any) -> None:
            """Alter writer output before real finalisation."""
            original_writer(root, staged, artifacts)
            damage_activity(root)
        def record_status(path: Path, status: Any) -> Any:
            """Capture each status without changing the write."""
            statuses.append(status.state)
            return original_status(path, status)
        monkeypatch.setattr(measurements, "write_language_activity", write_damaged)
        monkeypatch.setattr(outputs, "write_ordinary_status", record_status)
    _finalized_recorder(tmp_path, {}, steps=2, protocol_id="transformer_wikitext2", language_rows=rows,
                        config=config, resolved_override=damaged_resolved if boundary == "completion" else resolved)
    if boundary == "completion":
        status = outputs.load_ordinary_status(tmp_path)
        assert status.state == ("completed" if damage == "valid" else "failed")
        assert ("completed" in statuses) == (damage == "valid")
        return
    damage_activity(tmp_path)
    if damaged_resolved != resolved:
        outputs.write_atomic(tmp_path / "resolved.toml", damaged_resolved)
    identity = {"test": "ordinary_outputs"}
    _write_ordinary_test_provenance(tmp_path, identity=identity)
    before = {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    def verify() -> Path:
        """Call actual reuse verification with the test result identity."""
        return outputs.verify_ordinary_reusable_or_block(tmp_path,
            expected_digest=outputs.sha256_file(tmp_path / "resolved.toml"), expected_execution_identity=identity,
            required_artifacts=outputs.ordinary_required_artifacts(language_activity=True))
    if damage == "valid":
        assert verify() == tmp_path
    else:
        with pytest.raises(outputs.ExistingResultError):
            verify()
    assert before == {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}


@pytest.mark.parametrize("boundary", ["completion", "reuse"])
@pytest.mark.parametrize("case", ["cat_fraction", "cat_unsupported", "moe"])
def test_non_dense_activity_controls(tmp_path: Path, boundary: str, case: str) -> None:
    """Retain supported CAT fractions, unsupported nulls and MoE evidence."""
    protocol = "moe_wikitext2" if case == "moe" else "transformer_wikitext2"
    route = "baseline_torch" if case == "moe" else "reference_condition"
    config = load_and_validate_config(f"configs/test-suite/{protocol}/{route}/experiment.toml")
    row = {"row_id": 0, "global_step": 0, "protocol_id": protocol, "token_count": 3,
           "eligible_attention_head_count": 2 if case != "cat_unsupported" else 0,
           "eligible_ffn_block_count": 2, "baseline": case == "moe"}
    if case == "cat_fraction":
        row.update(unit_ids=("layer:0:attention_head:0", "layer:0:attention_head:1"),
                   selected_unit_mask=(1, 0))
    elif case == "moe":
        row.update(eligible_expert_count=8, routing_counts=(torch.tensor([2, 2, 1, 1]),) * 2,
                   routing_activity=(torch.tensor([2, 2, 1, 1, 0, 3]),) * 2)
    _finalized_recorder(tmp_path, {}, protocol_id=protocol, language_rows=[row], config=config,
                        moe_discriminator="")
    assert outputs.load_ordinary_status(tmp_path).state == "completed"
    summary = json.loads((tmp_path / "language_activity/summary.json").read_text())
    assert summary["active_attention_head_fraction"] == {"cat_fraction": 0.5, "cat_unsupported": None,
                                                          "moe": 1.0}[case]
    if boundary == "reuse":
        identity = {"test": "ordinary_outputs"}
        _write_ordinary_test_provenance(tmp_path, identity=identity)
        before = {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        assert outputs.verify_ordinary_reusable_or_block(tmp_path,
            expected_digest=outputs.sha256_file(tmp_path / "resolved.toml"), expected_execution_identity=identity,
            required_artifacts=outputs.ordinary_required_artifacts(language_activity=True)) == tmp_path
        assert before == {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}


@pytest.mark.parametrize("boundary", ["completion", "reuse"])
@pytest.mark.parametrize("kind", ["baseline_torch", "baseline_cpp"])
@pytest.mark.parametrize("invalid_kind", ["[]", "{ nested = 1 }"])
def test_transformer_malformed_control_kind_reports_output_error(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str, kind: str, invalid_kind: str) -> None:
    """Reject unhashable TOML route kinds at both real output boundaries."""
    config = load_and_validate_config(f"configs/test-suite/transformer_wikitext2/{kind}/experiment.toml")
    resolved = serialize_resolved_toml_utf8(config.raw)
    original = f'kind = "{kind}"'.encode()
    assert resolved.count(original) == 1
    malformed = resolved.replace(original, f"kind = {invalid_kind}".encode())
    rows = [{"row_id": step, "global_step": step, "protocol_id": "transformer_wikitext2",
             "token_count": 3, "eligible_attention_head_count": 2,
             "eligible_ffn_block_count": 2, "baseline": True} for step in range(2)]
    statuses: list[str] = []
    original_status = outputs.write_ordinary_status

    def record_status(path: Path, status: Any) -> Any:
        """Capture actual terminal status writes."""
        statuses.append(status.state)
        return original_status(path, status)

    monkeypatch.setattr(outputs, "write_ordinary_status", record_status)
    _finalized_recorder(tmp_path, {}, steps=2, protocol_id="transformer_wikitext2", language_rows=rows,
                        config=config, resolved_override=malformed if boundary == "completion" else resolved)
    status = outputs.load_ordinary_status(tmp_path)
    if boundary == "completion":
        assert status.state == "failed" and status.failure_stage == "output"
        assert "invalid Transformer route identity" in status.exception_message
        assert "failed" in statuses and "completed" not in statuses
        return
    assert status.state == "completed"
    outputs.write_atomic(tmp_path / "resolved.toml", malformed)
    identity = {"test": "ordinary_outputs"}
    _write_ordinary_test_provenance(tmp_path, identity=identity)
    before = {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    with pytest.raises(outputs.ExistingResultError, match="invalid Transformer route identity"):
        outputs.verify_ordinary_reusable_or_block(
            tmp_path, expected_digest=outputs.sha256_file(tmp_path / "resolved.toml"),
            expected_execution_identity=identity,
            required_artifacts=outputs.ordinary_required_artifacts(language_activity=True))
    assert before == {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
