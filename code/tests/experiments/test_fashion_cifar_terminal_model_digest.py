"""Host checks for Fashion and CIFAR terminal model digests."""

from copy import deepcopy
import dataclasses
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import pytest
import torch

from experiments.config import load_and_validate_config, validate_resolved_config
from experiments.outputs import (ExistingResultError, _state_digest, load_ordinary_status,
                                 ordinary_required_artifacts, sha256_file, verify_ordinary_reusable_or_block,
                                 write_atomic)
from experiments.workloads import cifar10, fashion_mnist
import experiments.measurements as measurements
from tests.experiments.test_outputs import _finalized_recorder, _write_ordinary_test_provenance


@pytest.mark.parametrize("family", ["fashion_linear", "fashion_mlp", "fashion_convnet", "cifar10_resnet18"])
@pytest.mark.parametrize("route", ["baseline_torch", "baseline_cpp", "all_active", "sparse"])
def test_target_live_digest_publication(family: str, route: str) -> None:
    """Attach the digest of the live parameter and buffer after quality evaluation."""

    condition = route if route in {"baseline_torch", "baseline_cpp"} else "reference_condition"
    path = f"configs/test-suite/{family}/{condition}/experiment.toml"
    base = load_and_validate_config(path)
    raw = deepcopy(base.raw)
    if route == "all_active":
        raw["CAT"]["active_ratio"] = 1.0
    config = validate_resolved_config(raw, source_config=path)
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.BatchNorm1d(2))
    quality = {"validation_accuracy": 0.75}
    workload = SimpleNamespace(model=model, train_loader=range(2), metadata={}, evaluator=lambda: quality)
    if family == "cifar10_resnet18":
        cifar10._with_cifar10_checkpoints(config, workload)
    else:
        fashion_mnist._with_fashion_mnist_checkpoints(config, workload, name_prefix=family)
    assert callable(workload.snapshot_writer)
    assert isinstance(workload.snapshot_after_steps, dict)
    initial = workload.evaluator()
    assert initial["validation_accuracy"] == quality["validation_accuracy"]
    assert initial["model_state_sha256"] == _state_digest(model.state_dict())
    with torch.no_grad():
        model[0].weight[0, 0] += 1
    changed_parameter = workload.evaluator()["model_state_sha256"]
    assert changed_parameter == _state_digest(model.state_dict())
    assert changed_parameter != initial["model_state_sha256"]
    with torch.no_grad():
        model[1].running_mean[0] += 1
    changed_buffer = workload.evaluator()["model_state_sha256"]
    assert changed_buffer == _state_digest(model.state_dict())
    assert changed_buffer != changed_parameter


@pytest.mark.parametrize("family", ["fashion_linear", "cifar10_resnet18"])
def test_target_quality_exception_is_unchanged(family: str) -> None:
    """Propagate the quality evaluator's exact exception before digesting state."""

    config = load_and_validate_config(f"configs/test-suite/{family}/baseline_torch/experiment.toml")
    failure = RuntimeError("quality evaluator failed")

    def evaluate() -> dict[str, float]:
        raise failure

    workload = SimpleNamespace(model=torch.nn.Linear(1, 1), train_loader=range(2), metadata={}, evaluator=evaluate)
    if family == "cifar10_resnet18":
        cifar10._with_cifar10_checkpoints(config, workload)
    else:
        fashion_mnist._with_fashion_mnist_checkpoints(config, workload, name_prefix=family)
    with pytest.raises(RuntimeError) as caught:
        workload.evaluator()
    assert caught.value is failure


@pytest.mark.parametrize("family", ["cifar10_kd", "cifar10_loss_sampling"])
def test_extension_attachment_preserves_evaluator(family: str) -> None:
    """Other CIFAR protocols retain their original evaluator and result."""

    config = load_and_validate_config(f"configs/test-suite/{family}/baseline_torch/experiment.toml")
    quality = {"validation_accuracy": 0.75}
    evaluator = lambda: quality
    workload = SimpleNamespace(model=torch.nn.Linear(1, 1), train_loader=range(2), metadata={}, evaluator=evaluator)
    cifar10._with_cifar10_checkpoints(config, workload, name_prefix=family)
    assert workload.evaluator is evaluator
    assert workload.evaluator() is quality


@pytest.mark.parametrize("family", ["fashion_linear", "fashion_mlp", "fashion_convnet", "cifar10_resnet18"])
@pytest.mark.parametrize("route", ["full_count", "full_ratio", "sparse_count", "sparse_ratio", "warmup", "overshoot"])
@pytest.mark.parametrize("damage", ["valid", "missing", "null", "boolean", "short", "upper", "nonhex"])
@pytest.mark.parametrize("boundary", ["fresh", "reuse"])
def test_target_budget_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, family: str,
                                route: str, damage: str, boundary: str) -> None:
    """Use real geometry and recorder facts to distinguish configured full and sparse budgets."""

    from cat.selectors.base import resolve_coordinate_budget
    from tests.experiments.test_mnist_digest_publication import _host_activity

    path = f"configs/test-suite/{family}/reference_condition/experiment.toml"
    base = load_and_validate_config(path)
    model = {"fashion_linear": fashion_mnist.FashionMNISTLinear,
             "fashion_mlp": fashion_mnist.FashionMNISTMLP,
             "fashion_convnet": fashion_mnist.FashionMNISTConvNet,
             "cifar10_resnet18": cifar10.CIFAR10ResNet18}[family]()
    geometry = (cifar10._build_cifar_geometry(model, base) if family == "cifar10_resnet18"
                else fashion_mnist._build_fashion_geometry(model, base))
    candidate = len(geometry.candidate_indices)
    forced = len(geometry.forced_indices)
    raw = deepcopy(base.raw)
    raw["CAT"].pop("active_count", None)
    raw["CAT"].pop("active_ratio", None)
    if route in {"full_count", "sparse_count", "warmup", "overshoot"}:
        raw["CAT"]["active_count"] = candidate if route == "full_count" else candidate - 1
    else:
        raw["CAT"]["active_ratio"] = 1 - 0.5 / candidate if route == "full_ratio" else 0.5
    config = validate_resolved_config(raw, source_config=path)
    full = route in {"full_count", "full_ratio"}
    assert (resolve_coordinate_budget(geometry, config.cat.active_ratio, config.cat.active_count) == candidate) is full
    active = candidate + forced if route in {"full_count", "full_ratio", "warmup", "overshoot"} else forced + candidate // 2
    activity = _host_activity(geometry, active=active, warmup=route == "warmup", overshoot=route == "overshoot")
    if family == "cifar10_resnet18":
        evidence_active = min(candidate, active)
        activity.update(
            realised_active_coordinate_count=evidence_active,
            realised_selected_candidate_coordinate_count=evidence_active - forced,
            realised_dormant_coordinate_count=candidate - evidence_active,
            functional_active_ratio=evidence_active / candidate,
        )
    root = tmp_path / "result"
    root.mkdir()
    identity = {"test": "candidate_geometry"}
    originals = []
    def corrupt_digest() -> None:
        summary_path = root / "summary.json"
        originals.append(summary_path.read_bytes())
        summary = json.loads(originals[-1])
        target = summary["final_quality"]
        if damage == "missing":
            target.pop("model_state_sha256", None)
        else:
            target["model_state_sha256"] = {"null": None, "boolean": True, "short": "a",
                                             "upper": "A" * 64, "nonhex": "g" * 64}[damage]
        write_atomic(summary_path, json.dumps(summary).encode())
    if boundary == "fresh" and damage != "valid":
        original_finalizer = measurements.finalize_ordinary_completed_result
        def before_completion(result_dir: Path, **kwargs: object) -> object:
            assert result_dir == root
            corrupt_digest()
            return original_finalizer(result_dir, **kwargs)
        monkeypatch.setattr(measurements, "finalize_ordinary_completed_result", before_completion)
    try:
        _finalized_recorder(root, {"validation_accuracy": 0.5, "model_state_sha256": _state_digest(model.state_dict())},
                            workload=SimpleNamespace(model=model, step_flops=lambda **kwargs: None), config=config,
                            protocol_id=family, activity_rows=(activity,), steps=1)
        if boundary == "fresh":
            status = load_ordinary_status(root)
            assert status.state == ("failed" if full and damage != "valid" else "completed")
            if full and damage != "valid":
                assert status.failure_stage == "output" and "digest" in status.exception_message
            return
        _write_ordinary_test_provenance(root, identity=identity)
        if damage != "valid":
            corrupt_digest()
        before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
        kwargs = {"expected_digest": sha256_file(root / "resolved.toml"), "expected_execution_identity": identity,
                  "required_artifacts": ordinary_required_artifacts()}
        if full and damage != "valid":
            with pytest.raises(ExistingResultError, match="digest"):
                verify_ordinary_reusable_or_block(root, **kwargs)
        else:
            assert verify_ordinary_reusable_or_block(root, **kwargs) == root
        assert before == {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    finally:
        if originals:
            summary_path = root / "summary.json"
            write_atomic(summary_path, originals[0])
            assert summary_path.read_bytes() == originals[0]


@pytest.mark.parametrize("family", ["fashion_linear", "fashion_mlp", "fashion_convnet", "cifar10_resnet18"])
@pytest.mark.parametrize("boundary", ["fresh", "reuse"])
@pytest.mark.parametrize("damage", ["candidate_missing", "candidate_inconsistent", "candidate_oversize",
                                    "invalid_count", "invalid_ratio", "contradictory"])
def test_target_invalid_candidate_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                           family: str, boundary: str, damage: str) -> None:
    """Reject invalid candidate domains and budgets at both output boundaries."""

    from tests.experiments.test_mnist_digest_publication import _host_activity

    path = ("configs/test-suite/fashion_convnet/conv_out_channel_reference_condition/experiment.toml"
            if family == "fashion_convnet" else
            "configs/paper-suite/cifar10_resnet18/lr_0p001_cat_ar0p1_lre_random_parameter_cpp/seed0/experiment.toml"
            if family == "cifar10_resnet18" else f"configs/test-suite/{family}/reference_condition/experiment.toml")
    config = load_and_validate_config(path)
    model = {"fashion_linear": fashion_mnist.FashionMNISTLinear,
             "fashion_mlp": fashion_mnist.FashionMNISTMLP,
             "fashion_convnet": fashion_mnist.FashionMNISTConvNet,
             "cifar10_resnet18": cifar10.CIFAR10ResNet18}[family]()
    geometry = (cifar10._build_cifar_geometry(model, config) if family == "cifar10_resnet18"
                else fashion_mnist._build_fashion_geometry(model, config))
    if family in {"fashion_convnet", "cifar10_resnet18"}:
        assert len(geometry.forced_indices) > 0
    row = _host_activity(geometry, active=geometry.total_coordinates)
    root = tmp_path / "result"
    root.mkdir()
    identity = {"test": "candidate_damage"}
    originals = {}
    def corrupt() -> str:
        originals.update({root / name: (root / name).read_bytes() for name in ("resolved.toml", "metrics.jsonl", "steps.jsonl")})
        if damage.startswith("candidate_"):
            target = root / "steps.jsonl"
            rows = [json.loads(line) for line in originals[target].splitlines()]
            if damage == "candidate_missing":
                rows[0].pop("realised_candidate_coordinate_count")
            elif damage == "candidate_inconsistent":
                rows[-1]["realised_candidate_coordinate_count"] -= 1
            else:
                for item in rows:
                    item.update(realised_candidate_coordinate_count=sys.maxsize + 1,
                                realised_forced_coordinate_count=0, realised_active_coordinate_count=1,
                                realised_dormant_coordinate_count=sys.maxsize,
                                realised_selected_candidate_coordinate_count=1)
            write_atomic(target, "".join(json.dumps(item) + "\n" for item in rows).encode())
        else:
            target = root / "resolved.toml"
            text = originals[target].decode("utf-8")
            if damage == "contradictory":
                text += '\n[control]\nkind = "baseline_torch"\n'
            else:
                replacement = f"active_count = {len(geometry.candidate_indices) + 1}" if damage == "invalid_count" else "active_ratio = 2.0"
                text, count = re.subn(r"(?m)^active_(?:ratio|count)\s*=.*$", replacement, text)
                assert count == 1
            write_atomic(target, text.encode())
            digest = sha256_file(target)
            rows = [json.loads(line) for line in originals[root / "metrics.jsonl"].splitlines()]
            for item in rows:
                item["resolved_toml_sha256"] = digest
            write_atomic(root / "metrics.jsonl", "".join(json.dumps(item) + "\n" for item in rows).encode())
        return sha256_file(root / "resolved.toml")

    original_finalizer = measurements.finalize_ordinary_completed_result
    if boundary == "fresh":
        def before_completion(result_dir: Path, **kwargs: object) -> object:
            assert result_dir == root
            digest = corrupt()
            metadata = kwargs["metadata"]
            kwargs["metadata"] = dataclasses.replace(metadata, provenance={**metadata.provenance, "resolved_toml_sha256": digest})
            return original_finalizer(result_dir, **kwargs)
        monkeypatch.setattr(measurements, "finalize_ordinary_completed_result", before_completion)
    try:
        _finalized_recorder(root, {"validation_accuracy": 0.5, "model_state_sha256": _state_digest(model.state_dict())},
                            workload=SimpleNamespace(model=model, step_flops=lambda **kwargs: None), config=config,
                            protocol_id=family, activity_rows=(row, row), steps=2)
        if boundary == "fresh":
            status = load_ordinary_status(root)
            assert status.state == "failed" and status.failure_stage == "output"
            assert "candidate" in status.exception_message or "route identity" in status.exception_message
            return
        corrupt()
        _write_ordinary_test_provenance(root, identity=identity)
        before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
        with pytest.raises(ExistingResultError, match="candidate|route identity"):
            verify_ordinary_reusable_or_block(root, expected_digest=sha256_file(root / "resolved.toml"),
                                             expected_execution_identity=identity,
                                             required_artifacts=ordinary_required_artifacts())
        assert before == {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    finally:
        for file, content in originals.items():
            write_atomic(file, content)
            assert file.read_bytes() == content


@pytest.mark.parametrize("family", ["fashion_linear", "cifar10_resnet18"])
def test_terminal_digest_differs_from_epoch_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                     family: str) -> None:
    """Publish the live terminal state after saving an earlier epoch snapshot."""

    from experiments import runner
    from experiments.config import serialize_resolved_toml_utf8
    from experiments.outputs import OrdinaryTerminalMetadata, initial_ordinary_status
    from experiments.training import run_training
    from tests.experiments.test_training_sections import _Workload, _recorder

    path = f"configs/test-suite/{family}/baseline_torch/experiment.toml"
    raw = deepcopy(load_and_validate_config(path).raw)
    raw["training"]["max_steps"] = 3
    config = validate_resolved_config(raw, source_config=path)
    write_atomic(tmp_path / "resolved.toml", serialize_resolved_toml_utf8(config.raw))
    digest = sha256_file(tmp_path / "resolved.toml")
    metadata = OrdinaryTerminalMetadata(status=initial_ordinary_status(), seed=config.experiment.seed, device="cuda",
                                       provenance={"format_version": "cat_provenance_v1", "resolved_toml_sha256": digest,
                                                   "source_config": path, "execution_identity": {"test": "host"}})
    workload = _Workload(planned_steps=3)
    workload.train_loader = range(2)
    workload.evaluation_loader = ()
    workload.model = torch.nn.Linear(1, 1, bias=False)
    calls: list[str] = []
    live: list[str] = []

    def quality() -> dict[str, float]:
        calls.append("live")
        live.append(_state_digest(workload.model.state_dict()))
        return {"validation_accuracy": 0.75, "validation_cross_entropy": 0.25}

    workload.evaluator = quality
    original_update = workload.apply_update

    def update(selection: object, exact: object, estimate: object, *, step: int) -> object:
        with torch.no_grad():
            workload.model.weight.fill_(step + 1)
        return original_update(selection, exact, estimate, step=step)

    workload.apply_update = update
    module = cifar10 if family == "cifar10_resnet18" else fashion_mnist
    monkeypatch.setattr(module, "_evaluate", lambda *_: {"validation_accuracy": 0.5, "validation_cross_entropy": 0.5})
    if family == "cifar10_resnet18":
        module._with_cifar10_checkpoints(config, workload)
    else:
        module._with_fashion_mnist_checkpoints(config, workload, name_prefix=family)
    snapshot_evaluator = workload.evaluate_after_training_range

    def evaluate_snapshots(**kwargs: object) -> object:
        calls.append("snapshots")
        return snapshot_evaluator(**kwargs)

    workload.evaluate_after_training_range = evaluate_snapshots
    recorder = _recorder(tmp_path, event_capacity=runner._ordinary_event_capacity(config, workload),
                         workload=workload, config=config)
    run_training(workload=workload, batches=range(3), recorder=recorder, terminal_metadata=metadata,
                 planned_steps=3, snapshot_after_steps=workload.snapshot_after_steps,
                 snapshot_writer=workload.snapshot_writer)
    index = json.loads((tmp_path / "snapshots" / "index.json").read_text(encoding="utf-8"))
    assert len(index["snapshots"]) == 1
    snapshot = index["snapshots"][0]
    assert snapshot["checkpoint_id"] == "epoch_1" and snapshot["step"] == 2
    with open(tmp_path / snapshot["path"], "rb") as stream:
        payload = torch.load(stream, map_location="cpu", weights_only=False)
    assert _state_digest(payload["model_state"]) != live[0]
    assert calls == ["live", "snapshots"]
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["checkpoint_id"] for row in rows if row.get("row_type") == "checkpoint"] == ["epoch_1"]
    terminal = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))["final_quality"]
    assert terminal["completed_global_step"] == 3
    assert terminal["validation_accuracy"] == 0.75
    assert terminal["model_state_sha256"] == live[0]


@pytest.mark.parametrize("family", ["fashion_linear", "fashion_mlp", "fashion_convnet", "cifar10_resnet18"])
@pytest.mark.parametrize("boundary", ["fresh", "reuse"])
@pytest.mark.parametrize("control", ["baseline_torch", "baseline_cpp"])
@pytest.mark.parametrize("damage", ["valid", "missing", "null", "boolean", "short", "upper", "nonhex"])
def test_target_digest_fresh_and_reuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                       family: str, boundary: str, control: str, damage: str) -> None:
    """Check dense digests at actual publication and reuse boundaries."""

    path = f"configs/test-suite/{family}/{control}/experiment.toml"
    config = load_and_validate_config(path)
    model = torch.nn.Linear(2, 2)
    workload = SimpleNamespace(model=model, step_flops=lambda **kwargs: None)
    root = tmp_path / "result"
    root.mkdir()
    originals: list[bytes] = []

    def corrupt_digest() -> None:
        summary_path = root / "summary.json"
        originals.append(summary_path.read_bytes())
        summary = json.loads(originals[-1])
        target = summary["final_quality"]
        if damage == "missing":
            target.pop("model_state_sha256", None)
        else:
            target["model_state_sha256"] = {"null": None, "boolean": True, "short": "a",
                                             "upper": "A" * 64, "nonhex": "g" * 64}[damage]
        write_atomic(summary_path, json.dumps(summary).encode())

    if boundary == "fresh" and damage != "valid":
        original = measurements.finalize_ordinary_completed_result

        def finalise(result_dir: Path, **kwargs: object) -> object:
            corrupt_digest()
            return original(result_dir, **kwargs)

        monkeypatch.setattr(measurements, "finalize_ordinary_completed_result", finalise)
    if boundary == "fresh":
        try:
            _finalized_recorder(root, {"validation_accuracy": 0.5, "model_state_sha256": _state_digest(model.state_dict())},
                                workload=workload, config=config, protocol_id=config.use_case.protocol_id, steps=1)
            status = load_ordinary_status(root)
            assert status.state == ("completed" if damage == "valid" else "failed")
            if damage != "valid":
                assert status.failure_stage == "output" and "digest" in status.exception_message
        finally:
            if originals:
                summary_path = root / "summary.json"
                summary_path.write_bytes(originals[0])
                assert summary_path.read_bytes() == originals[0]
        return
    _finalized_recorder(root, {"validation_accuracy": 0.5, "model_state_sha256": _state_digest(model.state_dict())},
                        workload=workload, config=config, protocol_id=config.use_case.protocol_id, steps=1)
    identity = {"test": "vision_digest"}
    _write_ordinary_test_provenance(root, identity=identity)
    metrics = root / "metrics.jsonl"
    original_bytes = metrics.read_bytes()
    try:
        if damage != "valid":
            corrupt_digest()
        before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
        kwargs = {"expected_digest": sha256_file(root / "resolved.toml"), "expected_execution_identity": identity,
                  "required_artifacts": ordinary_required_artifacts()}
        if damage == "valid":
            assert verify_ordinary_reusable_or_block(root, **kwargs) == root
        else:
            with pytest.raises(ExistingResultError, match="digest"):
                verify_ordinary_reusable_or_block(root, **kwargs)
        assert before == {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    finally:
        metrics.write_bytes(original_bytes)
        assert metrics.read_bytes() == original_bytes


@pytest.mark.parametrize("family", ["fashion_linear", "fashion_mlp", "fashion_convnet", "cifar10_resnet18"])
@pytest.mark.parametrize("boundary", ["fresh", "reuse"])
@pytest.mark.parametrize("mismatch", [False, True])
def test_target_protocol_name_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                       family: str, boundary: str, mismatch: bool) -> None:
    """Require the protocol and use-case name to identify the same target route."""

    path = f"configs/test-suite/{family}/baseline_torch/experiment.toml"
    config = load_and_validate_config(path)
    model = torch.nn.Linear(2, 2)
    workload = SimpleNamespace(model=model, step_flops=lambda **kwargs: None)
    root = tmp_path / "result"
    root.mkdir()
    originals: dict[Path, bytes] = {}

    def corrupt() -> str:
        resolved = root / "resolved.toml"
        metrics = root / "metrics.jsonl"
        originals.update({resolved: resolved.read_bytes(), metrics: metrics.read_bytes()})
        text = originals[resolved].decode("utf-8")
        text, count = re.subn(r'(?m)^name\s*=\s*"' + re.escape(family) + r'"$',
                              'name = "wrong_vision_route"', text)
        assert count == 1
        write_atomic(resolved, text.encode("utf-8"))
        digest = sha256_file(resolved)
        rows = [json.loads(line) for line in originals[metrics].splitlines()]
        for row in rows:
            row["resolved_toml_sha256"] = digest
        write_atomic(metrics, "".join(json.dumps(row) + "\n" for row in rows).encode("utf-8"))
        return digest

    if boundary == "fresh" and mismatch:
        original = measurements.finalize_ordinary_completed_result

        def finalise(result_dir: Path, **kwargs: object) -> object:
            digest = corrupt()
            metadata = kwargs["metadata"]
            kwargs["metadata"] = dataclasses.replace(metadata, provenance={**metadata.provenance, "resolved_toml_sha256": digest})
            return original(result_dir, **kwargs)

        monkeypatch.setattr(measurements, "finalize_ordinary_completed_result", finalise)
    try:
        _finalized_recorder(root, {"validation_accuracy": 0.5, "model_state_sha256": _state_digest(model.state_dict())},
                            workload=workload, config=config, protocol_id=config.use_case.protocol_id, steps=1)
        status = load_ordinary_status(root)
        if boundary == "fresh":
            assert status.state == ("failed" if mismatch else "completed")
            if mismatch:
                assert status.failure_stage == "output" and "route identity" in status.exception_message
            return
        assert status.state == "completed"
        identity = {"test": "vision_route"}
        if mismatch:
            digest = corrupt()
        else:
            digest = sha256_file(root / "resolved.toml")
        _write_ordinary_test_provenance(root, identity=identity)
        before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
        kwargs = {"expected_digest": digest, "expected_execution_identity": identity,
                  "required_artifacts": ordinary_required_artifacts()}
        if mismatch:
            with pytest.raises(ExistingResultError, match="route identity"):
                verify_ordinary_reusable_or_block(root, **kwargs)
        else:
            assert verify_ordinary_reusable_or_block(root, **kwargs) == root
        assert before == {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    finally:
        for file, content in originals.items():
            write_atomic(file, content)
            assert file.read_bytes() == content


@pytest.mark.parametrize("family", ["fashion_linear", "cifar10_resnet18"])
@pytest.mark.parametrize("damage", ["valid", "missing"])
def test_target_public_runner_digest_boundary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                              family: str, damage: str) -> None:
    """Exercise real fresh and reuse checks with a controlled in-process worker."""

    from experiments import runner
    from experiments.outputs import OrdinaryTerminalMetadata
    from experiments.training import run_training
    from experiments.workloads import mnist
    from tests.experiments.test_training_sections import _Workload, _recorder
    from tests.experiments.test_vision_loaded_data_identity import _prepared

    path = Path(f"configs/test-suite/{family}/baseline_torch/experiment.toml")
    raw = deepcopy(load_and_validate_config(path).raw)
    data_root = tmp_path / "data"
    if family == "fashion_linear":
        identity = _prepared(data_root, "FashionMNIST")
    else:
        raw_paths = [*(f"cifar-10-batches-py/data_batch_{i}" for i in range(1, 6)),
                     "cifar-10-batches-py/test_batch", "cifar-10-batches-py/batches.meta"]
        hashes = {}
        for index, relative in enumerate(raw_paths):
            target = data_root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(f"fixture-{index}".encode())
            hashes[relative] = sha256_file(target)
        provenance = data_root / "CIFAR10" / "provenance.json"
        provenance.parent.mkdir(parents=True)
        provenance.write_text(json.dumps({"dataset": "cifar10", "torchvision_version": "fixture",
                                          "downloaded_file_digests": hashes,
                                          "class_order": [str(index) for index in range(10)],
                                          "train_examples": 50_000, "test_examples": 10_000}), encoding="utf-8")
        relative = "CIFAR10/provenance.json"
        (data_root / "manifest.json").write_text(json.dumps({
            "format_version": "cat_prepared_data_v1",
            "datasets": [{"name": "cifar10",
                "relative_paths": [*raw_paths, relative],
                "sha256": {**hashes, relative: sha256_file(provenance)},
                "revision": "torchvision-cifar10-fixture-canonical-50000-10000"}],
        }), encoding="utf-8")
        identity = {"manifest_sha256": sha256_file(data_root / "manifest.json")}
    raw["data"].update(root=data_root.relative_to(runner.REPO_ROOT).as_posix(),
                       prepared_manifest=(data_root / "manifest.json").relative_to(runner.REPO_ROOT).as_posix(),
                       num_workers=0, pin_memory=False)
    if family == "fashion_linear":
        raw["data"]["subset"] = {"train_examples": 257, "val_examples": 2,
                                  "selection": "first_after_seeded_shuffle"}
    raw["training"].update(max_steps=1, validation_max_batches=0)
    config = validate_resolved_config(raw, source_config=path)
    if family == "cifar10_resnet18":
        assert runner._ordinary_vision_data_provenance(config)["downloaded_file_digests"] == hashes
    execution = {"test": "host", "prepared_data_manifest_sha256": identity["manifest_sha256"]}
    result = tmp_path / "result"
    monkeypatch.setattr(runner, "load_toml", lambda *_: raw)
    monkeypatch.setattr(runner, "resolve_extends", lambda *args: args[1])
    monkeypatch.setattr(runner, "_validate_run_output_root", lambda *_: tmp_path)
    monkeypatch.setattr(runner, "_run_result_path", lambda *_, **__: result)
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", lambda **_: execution)
    module = fashion_mnist if family == "fashion_linear" else cifar10
    monkeypatch.setattr(module, "_evaluate", lambda *_: {"validation_accuracy": 0.5, "validation_cross_entropy": 0.5})
    boundaries: list[tuple[str, str]] = []
    for name in ("verify_ordinary_reusable_or_block", "_validate_vision_snapshot_index"):
        original = getattr(runner, name)

        def observe(*args: object, _name: str = name, _original: object = original, **kwargs: object) -> object:
            boundaries.append((_name, "entry"))
            try:
                value = _original(*args, **kwargs)
            except BaseException:
                boundaries.append((_name, "failure"))
                raise
            boundaries.append((_name, "return"))
            return value

        monkeypatch.setattr(runner, name, observe)
    calls: list[int] = []
    live_digests: list[str] = []

    def worker(**kwargs: object) -> None:
        calls.append(1)
        workload = _Workload(planned_steps=1)
        workload.model = torch.nn.Linear(1, 1, bias=False)
        if family == "fashion_linear":
            workload.train_loader, workload.evaluation_loader = mnist.build_linear_image_data(config, dataset_name="FashionMNIST")
            assert workload.train_loader.loader.num_workers == workload.evaluation_loader.num_workers == 0
            module._with_fashion_mnist_checkpoints(config, workload, name_prefix=family)
        else:
            workload.train_loader, workload.evaluation_loader = range(2), ()
            module._with_cifar10_checkpoints(config, workload)
        provenance = {"format_version": "cat_provenance_v1", "resolved_toml_sha256": sha256_file(result / "resolved.toml"),
                      "source_config": path.as_posix(), "execution_identity": execution,
                      "result_path": result.relative_to(runner.REPO_ROOT).as_posix()}
        provenance["vision_raw_data_identity"] = (
            identity if family == "fashion_linear" else module._verify_cifar_raw_data(config)
        )
        metadata = OrdinaryTerminalMetadata(status=load_ordinary_status(result), seed=config.experiment.seed,
                                            device="cuda", provenance=provenance)
        recorder = _recorder(result, event_capacity=runner._ordinary_event_capacity(config, workload),
                             workload=workload, config=config)
        run_training(workload=workload, batches=[0], recorder=recorder, terminal_metadata=metadata,
                     planned_steps=1, snapshot_after_steps=workload.snapshot_after_steps,
                     snapshot_writer=workload.snapshot_writer)
        live_digests.append(_state_digest(workload.model.state_dict()))

    monkeypatch.setattr(runner, "launch_fresh_worker", worker)
    assert runner.run_experiment(path, tmp_path) == result
    summary_path = result / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if damage == "valid":
        assert summary["final_quality"]["model_state_sha256"] == live_digests[0]
    before_boundaries = list(boundaries)
    assert before_boundaries == [("verify_ordinary_reusable_or_block", "entry"),
                                 ("verify_ordinary_reusable_or_block", "return"),
                                 ("_validate_vision_snapshot_index", "entry"),
                                 ("_validate_vision_snapshot_index", "return")]
    original_bytes = summary_path.read_bytes()
    try:
        if damage == "missing":
            summary["final_quality"].pop("model_state_sha256", None)
            write_atomic(summary_path, json.dumps(summary).encode())
        saved = {p.relative_to(result): p.read_bytes() for p in result.rglob("*") if p.is_file()}
        if damage == "missing":
            with pytest.raises(ExistingResultError, match="digest"):
                runner.run_experiment(path, tmp_path)
            assert boundaries[len(before_boundaries):] == [("verify_ordinary_reusable_or_block", "entry"),
                                                         ("verify_ordinary_reusable_or_block", "failure")]
        else:
            assert runner.run_experiment(path, tmp_path) == result
            assert boundaries[len(before_boundaries):] == before_boundaries
        assert calls == [1]
        assert saved == {p.relative_to(result): p.read_bytes() for p in result.rglob("*") if p.is_file()}
    finally:
        write_atomic(summary_path, original_bytes)
        assert summary_path.read_bytes() == original_bytes
