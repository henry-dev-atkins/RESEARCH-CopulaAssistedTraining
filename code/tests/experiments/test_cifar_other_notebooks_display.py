"""Check CIFAR notebook displays and teacher bindings without starting workers."""

import ast
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Callable

import pytest
import torch

from experiments import runner as actual_runner
from experiments.config import load_toml
from experiments.outputs import ExistingResultError, OrdinaryResultStatus
import experiments.outputs as outputs


ROOT = Path(__file__).resolve().parents[2]
NAMES = ("cifar10_loss_sampling", "federated_cifar10_resnet18", "cifar10_kd")
_fixture_os_path = outputs._os_path


def _setup(name: str, monkeypatch: pytest.MonkeyPatch, run: Callable[..., Path],
           shown: list[Any], override: Path | None) -> tuple[dict[str, Any], str, list[str]]:
    """Run one actual notebook setup with a fake runner and captured display."""

    path = ROOT / f"notebooks/use_cases/{name}.ipynb"
    document = json.loads(path.read_text(encoding="utf-8"))
    sources = ["".join(cell["source"]) for cell in document["cells"] if cell["cell_type"] == "code"]
    setup = [source for source in sources if "EXECUTION_TOMLS = [" in source]
    loops = [source for source in sources if "for config_path in EXECUTION_TOMLS:" in source]
    assert len(setup) == len(loops) == 1
    assignments = [node for node in ast.parse(setup[0]).body if isinstance(node, ast.Assign)
                   and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                   and node.targets[0].id == "EXECUTION_TOMLS"]
    literal_assignments = [node for node in assignments if isinstance(node.value, ast.List)]
    assert len(assignments) in {1, 2} and len(literal_assignments) == 1
    paths = ast.literal_eval(literal_assignments[0].value)
    assert isinstance(paths, list) and len(paths) > 1 and len(paths) == len(set(paths))
    runner = ModuleType("experiments.runner")
    runner.run_experiment = run
    validation_calls: list[Path] = []
    def validate(result: Path, **kwargs: Any) -> None:
        """Record the boundary and run the real snapshot validator."""
        validation_calls.append(result)
        actual_runner._validate_vision_snapshot_index(result, **kwargs)
    runner._validate_vision_snapshot_index = validate
    monkeypatch.setitem(sys.modules, "experiments.runner", runner)
    if override is None:
        monkeypatch.delenv("CAT_NOTEBOOK_OUTPUT_ROOT", raising=False)
    else:
        monkeypatch.setenv("CAT_NOTEBOOK_OUTPUT_ROOT", str(override))

    def display(*values: Any) -> None:
        """Capture displayed values in order."""

        shown.extend(values)

    monkeypatch.setattr("IPython.display.display", display)
    namespace: dict[str, Any] = {"display": display, "validation_calls": validation_calls}
    exec(compile(setup[0], str(path), "exec"), namespace)
    return namespace, loops[0], paths


def _status(index: int) -> dict[str, Any]:
    """Return valid ordinary status evidence for an index."""

    return {"format": "cat_status", "state": "completed", "completed_global_step": index,
            "failure_stage": None, "failed_section": None, "exception_type": None, "exception_message": None}


def _result(root: Path, index: int, teacher: bool = False, *, monkeypatch: pytest.MonkeyPatch,
            fixture_root: Path | None = None, omit_status: bool = False, omit_summary: bool = False,
            omit_snapshot: bool = False, omit_provenance: bool = False,
            relative_result: bool = False, seed: int = 0) -> Path:
    """Create local display evidence and, for teachers, canonical recorder output."""

    result = root / str(index)
    os.makedirs(_fixture_os_path(result))
    def write(path: Path, payload: bytes) -> None:
        """Write a new fixture file using Windows long-path conversion."""
        with open(_fixture_os_path(path), "xb") as stream:
            stream.write(payload)

    summary: dict[str, Any] = {"checks": {"index": index}, "payload": [index, "complete"]}
    if teacher:
        from experiments.config import serialize_resolved_toml_utf8
        from experiments.outputs import OrdinaryTerminalMetadata, initial_ordinary_status
        from experiments.training import run_training
        from experiments.workloads import vision_config_steps_per_epoch
        from experiments.workloads import cifar10
        from tests.experiments import test_cifar_teacher_epoch_checkpoints as teacher_fixture
        from tests.experiments.test_training_sections import _Workload, _recorder

        source_root = (fixture_root or root) / f"p{index}"
        source_root.mkdir()
        with monkeypatch.context() as setup:
            paper = ROOT / f"configs/paper-suite/cifar10_kd/teacher_prerequisite/seed{seed}/experiment.toml"
            setup.setattr(teacher_fixture, "PAPER", paper)
            config, workload = teacher_fixture._host_teacher(setup, source_root, 1, 3,
                                                             lambda: torch.nn.Linear(1, 1), {})
            assert config.raw["experiment"]["seed"] == seed
            assert vision_config_steps_per_epoch(config) == len(workload.train_loader) == 3
            producer = source_root / "result"
            producer.mkdir()
            resolved = serialize_resolved_toml_utf8(config.raw)
            (producer / "resolved.toml").write_bytes(resolved)
            metadata = OrdinaryTerminalMetadata(
                status=initial_ordinary_status(), seed=seed, device="cuda",
                provenance={"format_version": "cat_provenance_v1", "source_config": config.source_config.as_posix(),
                            "source_toml_sha256": hashlib.sha256((ROOT / config.source_config).read_bytes()).hexdigest(),
                            "resolved_toml_sha256": hashlib.sha256(resolved).hexdigest(), "seed": seed,
                            "model": {}, "execution_identity": {"test": "host"}},
            )
            harness = _Workload(planned_steps=3)
            for name in ("data_to_device", "forward", "loss", "acquire_exact", "prepare_optimizer_state", "apply_update"):
                setattr(workload, name, getattr(harness, name))
            workload.step_flops = None
            workload.completed_work_counts = None
            setup.setattr(cifar10, "_evaluate", lambda *args: {"validation_accuracy": 0.75,
                                                                "validation_cross_entropy": 0.5})
            recorder = _recorder(producer, event_capacity=actual_runner._ordinary_event_capacity(config, workload),
                                 workload=workload, config=config)
            run_training(workload=workload, batches=list(range(3)), recorder=recorder,
                         terminal_metadata=metadata, planned_steps=3,
                         snapshot_after_steps=workload.snapshot_after_steps, snapshot_writer=workload.snapshot_writer)
        provenance = json.loads((producer / "provenance.json").read_bytes())
        final = provenance["teacher_final_snapshot"]
        snapshot = Path(final["path"])
        os.makedirs(_fixture_os_path(result / "snapshots"))
        index_document = json.loads((producer / "snapshots/index.json").read_bytes())
        index_document["snapshots"][0]["producer_result"] = (
            result.relative_to(ROOT).as_posix() if relative_result else result.as_posix()
        )
        write(result / "snapshots/index.json", json.dumps(index_document).encode())
        if not omit_snapshot:
            write(result / snapshot, (producer / snapshot).read_bytes())
        if not omit_provenance:
            write(result / "provenance.json", json.dumps(provenance).encode())
        for name in ("resolved.toml", "metrics.jsonl"):
            write(result / name, (producer / name).read_bytes())
        actual_summary = json.loads((producer / "summary.json").read_bytes())
        summary["checks"]["quality"] = actual_summary["checks"]["quality"]
        summary["final_quality"] = actual_summary["final_quality"]
    if not omit_status:
        write(result / "status.json", json.dumps(_status(2 if teacher else index)).encode())
    if not omit_summary:
        write(result / "summary.json", json.dumps(summary).encode())
    return result


def _values(value: Any) -> list[Any]:
    """Flatten displayed objects while retaining complete containers."""

    if isinstance(value, dict):
        return [value, *(item for child in value.values() for item in _values(child))]
    if isinstance(value, (tuple, list)):
        return [value, *(item for child in value for item in _values(child))]
    return [value]


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("override", [False, True])
def test_cifar_notebooks_display_each_result_before_next_run(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, override: bool) -> None:
    """Check ordered displays, roots, mappings and KD bindings for every result."""

    shown: list[Any] = []
    calls: list[str] = []
    results: list[Path] = []
    teachers: dict[int, tuple[Path, int]] = {}
    branches: set[str] = set()
    paths: list[str] = []
    offset = 0
    root = tmp_path / "custom" if override else Path(f"outputs/notebooks/use_cases/{name}")

    def check(index: int, start: int) -> None:
        """Check one complete display before the next result is requested."""

        values = [item for output in shown[start:] for item in _values(output)]
        assert calls[index] in values and (results[index] in values or str(results[index]) in values)
        is_teacher = name == "cifar10_kd" and Path(calls[index]).parts[3] == "teacher_prerequisite"
        assert OrdinaryResultStatus(**_status(2 if is_teacher else index)) in values
        summary = json.loads((results[index] / "summary.json").read_text(encoding="utf-8"))
        assert summary["checks"]["index"] == index and summary["payload"] == [index, "complete"]
        assert summary in values

    def run(config: str, output_root: Path, **kwargs: Any) -> Path:
        """Write distinct fake evidence and validate any exact teacher binding."""

        nonlocal offset
        index = len(calls)
        if index:
            check(index - 1, offset)
        offset = len(shown)
        assert config == paths[index] and output_root == root
        teacher = False
        if name == "cifar10_kd":
            source = load_toml(config)
            seed = int(source["experiment"]["seed"])
            teacher = Path(config).parts[3] == "teacher_prerequisite"
            if teacher:
                branches.add("teacher")
                assert kwargs == {}
            elif source["protocol"]["objective"] == "knowledge_distillation":
                branches.add("kd")
                producer, _ = teachers[seed]
                provenance = json.loads((producer / "provenance.json").read_text(encoding="utf-8"))
                snapshot = producer / provenance["teacher_final_snapshot"]["path"]
                assert kwargs == {"artifact_bindings": {"teacher_snapshot": {
                    "path": snapshot.resolve().relative_to(ROOT).as_posix(),
                    "sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest(),
                    "producer_resolved_toml_sha256": provenance["resolved_toml_sha256"]}}}
            else:
                branches.add("non_kd")
                assert kwargs == {}
        else:
            assert kwargs == {}
        calls.append(config)
        result = _result(tmp_path, index, teacher, monkeypatch=monkeypatch, seed=seed if teacher else 0)
        results.append(result)
        if teacher:
            teachers[seed] = (result, index)
        return result

    namespace, loop, paths = _setup(name, monkeypatch, run, shown, root if override else None)
    assert namespace["EXECUTION_TOMLS"] == paths and namespace["NOTEBOOK_OUTPUT_ROOT"] == root
    exec(compile(loop, name, "exec"), namespace)
    assert calls == paths and namespace["results"] == dict(zip(paths, results, strict=True))
    check(len(paths) - 1, offset)
    if name == "cifar10_kd":
        assert branches == {"teacher", "kd", "non_kd"}
        digests: set[str] = set()
        for seed, (producer, _) in teachers.items():
            resolved = (producer / "resolved.toml").read_bytes()
            provenance = json.loads((producer / "provenance.json").read_bytes())
            assert load_toml(producer / "resolved.toml")["experiment"]["seed"] == seed == provenance["seed"]
            digest = hashlib.sha256(resolved).hexdigest()
            assert digest == provenance["resolved_toml_sha256"]
            digests.add(digest)
        assert len(teachers) > 1 and len(digests) == len(teachers)


@pytest.mark.parametrize("name,target", [(name, 0) for name in NAMES] + [("cifar10_kd", 3)])
@pytest.mark.parametrize("failure", ["status_missing", "status_malformed", "status_invalid", "summary_missing",
                                    "summary_malformed", "summary_nonobject", "checks_missing", "checks_nonobject"])
def test_cifar_notebooks_reject_invalid_result_evidence(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, target: int, failure: str) -> None:
    """Reject bad result evidence on each loop, including teacher and consumer."""

    calls: list[str] = []
    originals: dict[Path, bytes] = {}

    def run(config: str, root: Path, **kwargs: Any) -> Path:
        """Write prior valid results and one selected invalid result."""

        index = len(calls)
        calls.append(config)
        teacher = name == "cifar10_kd" and Path(config).parts[3] == "teacher_prerequisite"
        result = _result(tmp_path, index, teacher, monkeypatch=monkeypatch,
                         seed=int(load_toml(config)["experiment"]["seed"]) if teacher else 0,
                         omit_status=index == target and failure == "status_missing",
                         omit_summary=index == target and failure == "summary_missing")
        if index == target:
            status = result / "status.json"
            summary = result / "summary.json"
            if failure not in {"status_missing", "summary_missing"}:
                changed = status if failure.startswith("status_") else summary
                originals[changed] = changed.read_bytes()
            if failure == "status_missing" or failure == "summary_missing":
                pass
            elif failure == "status_malformed":
                status.write_text("{", encoding="utf-8")
            elif failure == "status_invalid":
                status.write_text("{}", encoding="utf-8")
            elif failure == "summary_malformed":
                summary.write_text("{", encoding="utf-8")
            elif failure == "summary_nonobject":
                summary.write_text("[]", encoding="utf-8")
            elif failure == "checks_missing":
                summary.write_text("{}", encoding="utf-8")
            else:
                summary.write_text('{"checks": []}', encoding="utf-8")
        return result

    namespace, loop, paths = _setup(name, monkeypatch, run, [], tmp_path)
    error = (ExistingResultError if failure in {"status_missing", "status_invalid"} else
             json.JSONDecodeError if failure.endswith("malformed") else
             FileNotFoundError if failure == "summary_missing" else ValueError)
    try:
        with pytest.raises(error):
            exec(compile(loop, name, "exec"), namespace)
        assert calls == (paths[:target + 1] if name == "cifar10_kd" else paths)
    finally:
        for path, content in originals.items():
            path.write_bytes(content)


@pytest.mark.parametrize("name,target", [(name, 1) for name in NAMES] + [("cifar10_kd", 4)])
def test_cifar_notebooks_propagate_runner_failure(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, target: int) -> None:
    """Keep preceding display and propagate the exact runner exception."""

    calls: list[str] = []
    shown: list[Any] = []
    failure = subprocess.CalledProcessError(7, "fake-worker")

    def run(config: str, root: Path, **kwargs: Any) -> Path:
        """Fail on the selected call after valid fake results."""

        index = len(calls)
        calls.append(config)
        if index == target:
            raise failure
        teacher = name == "cifar10_kd" and Path(config).parts[3] == "teacher_prerequisite"
        return _result(tmp_path, index, teacher, monkeypatch=monkeypatch,
                       seed=int(load_toml(config)["experiment"]["seed"]) if teacher else 0)

    namespace, loop, paths = _setup(name, monkeypatch, run, shown, tmp_path)
    expected_error = subprocess.CalledProcessError if name == "cifar10_kd" else RuntimeError
    with pytest.raises(expected_error) as caught:
        exec(compile(loop, name, "exec"), namespace)
    if name == "cifar10_kd":
        assert caught.value is failure
    else:
        assert str(failure) in str(caught.value)
    assert calls == (paths[:target + 1] if name == "cifar10_kd" else paths)
    values = [item for output in shown for item in _values(output)]
    previous_teacher = name == "cifar10_kd" and Path(paths[target - 1]).parts[3] == "teacher_prerequisite"
    assert paths[target - 1] in values and OrdinaryResultStatus(**_status(2 if previous_teacher else target - 1)) in values
    summary = json.loads((tmp_path / str(target - 1) / "summary.json").read_text(encoding="utf-8"))
    assert summary["checks"]["index"] == target - 1 and summary["payload"] == [target - 1, "complete"]
    assert summary in values


@pytest.mark.parametrize("failure", ["missing_teacher", "missing_snapshot", "missing_provenance", "bad_provenance"])
def test_cifar_kd_preserves_teacher_binding_and_failures(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    """Stop before a KD consumer when its same-seed teacher evidence is absent."""

    calls: list[str] = []
    originals: dict[Path, bytes] = {}

    def run(config: str, root: Path, **kwargs: Any) -> Path:
        """Write teacher evidence with the selected first-seed failure."""

        index = len(calls)
        calls.append(config)
        result = _result(tmp_path, index, True, monkeypatch=monkeypatch,
                         seed=int(load_toml(config)["experiment"]["seed"]),
                         omit_snapshot=index == 0 and failure == "missing_snapshot",
                         omit_provenance=index == 0 and failure == "missing_provenance")
        if index == 0 and failure == "bad_provenance":
            path = result / "provenance.json"
            originals[path] = path.read_bytes()
            path.write_text("{", encoding="utf-8")
        return result

    namespace, loop, paths = _setup("cifar10_kd", monkeypatch, run, [], tmp_path)
    if failure == "missing_teacher":
        namespace["EXECUTION_TOMLS"] = paths[1:]
    error = (RuntimeError if failure == "missing_teacher" else
             ExistingResultError if failure == "missing_snapshot" else
             json.JSONDecodeError if failure == "bad_provenance" else FileNotFoundError)
    try:
        with pytest.raises(error) as caught:
            exec(compile(loop, "cifar10_kd", "exec"), namespace)
        assert calls == (paths[1:3] if failure == "missing_teacher" else paths[:3])
        if failure == "missing_snapshot":
            assert type(caught.value) is ExistingResultError
            assert "snapshot file evidence" in str(caught.value)
            assert namespace["validation_calls"] == [tmp_path / "0"]
            index = json.loads((tmp_path / "0" / "snapshots/index.json").read_text(encoding="utf-8"))
            assert len(index["snapshots"]) == 1
            assert not (tmp_path / "0" / index["snapshots"][0]["path"]).exists()
    finally:
        for path, content in originals.items():
            path.write_bytes(content)


def _teacher_and_consumer(paths: list[str]) -> tuple[str, str]:
    """Choose one teacher and a KD consumer with the same configured seed."""

    teacher = next(path for path in paths if Path(path).parts[3] == "teacher_prerequisite"
                   and Path(path).name == "experiment.toml")
    seed = load_toml(teacher)["experiment"]["seed"]
    consumer = next(path for path in paths if Path(path).parts[3] != "teacher_prerequisite"
                    and load_toml(path)["experiment"]["seed"] == seed
                    and load_toml(path)["protocol"]["objective"] == "knowledge_distillation")
    return teacher, consumer


@pytest.mark.parametrize("name,target", [("cifar10_loss_sampling", 0),
                                          ("federated_cifar10_resnet18", 0),
                                          ("cifar10_kd", 0), ("cifar10_kd", 1)])
def test_cifar_notebooks_convert_summary_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                               name: str, target: int) -> None:
    """Each actual notebook branch converts the summary before the next runner call."""

    shown: list[Any] = []
    calls: list[str] = []
    target_path = tmp_path / str(target) / "summary.json"
    replacement = tmp_path / "replacement.json"
    marker = {"checks": {"marker": "converted"}, "payload": ["replacement"]}
    replacement.write_text(json.dumps(marker), encoding="utf-8")
    original = outputs._os_path
    converted: list[Path] = []

    def convert(path: Path) -> str:
        """Redirect the selected summary only."""

        if path == target_path:
            converted.append(path)
            return original(replacement)
        return original(path)

    def run(config: str, root: Path, **kwargs: Any) -> Path:
        """Check the selected display before allowing the following fake run."""

        if len(calls) == target + 1:
            assert marker in [value for item in shown for value in _values(item)]
        index = len(calls)
        calls.append(config)
        teacher = name == "cifar10_kd" and Path(config).parts[3] == "teacher_prerequisite"
        return _result(tmp_path, index, teacher, monkeypatch=monkeypatch,
                       seed=int(load_toml(config)["experiment"]["seed"]) if teacher else 0)

    namespace, loop, paths = _setup(name, monkeypatch, run, shown, tmp_path)
    if name == "cifar10_kd":
        teacher, consumer = _teacher_and_consumer(paths)
        selected = [teacher, consumer, consumer]
    else:
        selected = paths[:2]
    namespace["EXECUTION_TOMLS"] = selected
    monkeypatch.setattr(outputs, "_os_path", convert)
    exec(compile(loop, name, "exec"), namespace)
    assert calls == selected and converted == [target_path]


def test_cifar_kd_converts_teacher_provenance_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The real binding reads converted provenance and hashes the exact teacher snapshot."""

    namespace, loop, paths = _setup("cifar10_kd", monkeypatch, lambda *args, **kwargs: tmp_path, [], tmp_path)
    teacher, _ = _teacher_and_consumer(paths)
    result = _result(tmp_path, 0, True, monkeypatch=monkeypatch,
                     seed=int(load_toml(teacher)["experiment"]["seed"]))
    replacement = tmp_path / "replacement.json"
    replacement.write_bytes((result / "provenance.json").read_bytes())
    target = result / "provenance.json"
    original = outputs._os_path
    converted: list[Path] = []

    def convert(path: Path) -> str:
        """Redirect provenance while leaving snapshot hashing untouched."""

        if path == target:
            converted.append(path)
            return original(replacement)
        return original(path)

    monkeypatch.setattr(outputs, "_os_path", convert)
    tree = ast.parse(loop)
    definition = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))
                  or isinstance(node, ast.FunctionDef) and node.name == "teacher_snapshot_binding"]
    exec(compile(ast.Module(body=definition, type_ignores=[]), "cifar10_kd", "exec"), namespace)
    binding = namespace["teacher_snapshot_binding"](result)
    provenance = json.loads(replacement.read_bytes())
    snapshot = result / provenance["teacher_final_snapshot"]["path"]
    assert teacher in paths and converted == [target]
    assert binding == {"teacher_snapshot": {"path": snapshot.resolve().relative_to(ROOT).as_posix(),
                                              "sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest(),
                                              "producer_resolved_toml_sha256": provenance["resolved_toml_sha256"]}}


@pytest.mark.skipif(os.name != "nt", reason="Windows long-path check")
@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("relative", [False, True])
def test_cifar_notebooks_real_long_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                         name: str, relative: bool) -> None:
    """Read actual long-path evidence and preserve the KD same-seed binding."""

    root = tmp_path / ("a" * 90) / ("b" * 90)
    assert len(str(root / "0" / "summary.json")) > 260
    shown: list[Any] = []
    calls: list[str] = []
    summaries: list[dict[str, Any]] = []
    returned: list[Path] = []
    bindings: list[dict[str, Any]] = []

    def run(config: str, output_root: Path, **kwargs: Any) -> Path:
        """Write local evidence and capture any binding from the notebook."""

        index = len(calls)
        calls.append(config)
        teacher = name == "cifar10_kd" and Path(config).parts[3] == "teacher_prerequisite"
        result = _result(root, index, teacher, monkeypatch=monkeypatch, fixture_root=tmp_path,
                         relative_result=relative,
                         seed=int(load_toml(config)["experiment"]["seed"]) if teacher else 0)
        with open(outputs._os_path(result / "summary.json"), encoding="utf-8") as stream:
            summary = json.load(stream)
        summary["payload"] = ["long", index]
        with open(outputs._os_path(result / "summary.json"), "w", encoding="utf-8") as stream:
            json.dump(summary, stream)
        summaries.append(summary)
        if kwargs:
            bindings.append(kwargs["artifact_bindings"])
        value = result.relative_to(ROOT) if relative else result
        returned.append(value)
        return value

    namespace, loop, paths = _setup(name, monkeypatch, run, shown, tmp_path)
    selected = list(_teacher_and_consumer(paths)) if name == "cifar10_kd" else paths[:1]
    namespace["EXECUTION_TOMLS"] = selected
    exec(compile(loop, name, "exec"), namespace)
    assert calls == selected
    assert shown == [{"config": config, "result_dir": returned[index],
                      "status": OrdinaryResultStatus(**_status(2 if name == "cifar10_kd" and index == 0 else index)),
                      "summary": summaries[index]}
                     for index, config in enumerate(selected)]
    if name == "cifar10_kd":
        with open(outputs._os_path(root / "0" / "provenance.json"), encoding="utf-8") as stream:
            provenance = json.load(stream)
        snapshot = root / "0" / provenance["teacher_final_snapshot"]["path"]
        with open(outputs._os_path(snapshot), "rb") as stream:
            digest = hashlib.sha256(stream.read()).hexdigest()
        assert bindings == [{"teacher_snapshot": {
            "path": snapshot.resolve().relative_to(ROOT).as_posix(),
            "sha256": digest,
            "producer_resolved_toml_sha256": provenance["resolved_toml_sha256"]}}]
