"""Fresh-process worker for direct CUDA validation cases."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from experiments.outputs import reserve_result_directory, write_atomic, write_json_atomic

from .flop_cases import FlopValidationError, case_result, validate_direct_case


def run_case(input_path: str | Path, output_root: str | Path) -> Path:
    """Execute one direct case and write its fixed FLOP artefacts."""
    from cat.kernels.build import require_release_scientific_profile

    require_release_scientific_profile()
    payload = _load_input(input_path)
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    try:
        result = case_result(payload)
        write_json_atomic(root / "case_inputs.json", payload)
        write_json_atomic(root / "case_summary.json", result)
        write_json_atomic(root / "checksum.json", {
            "input_checksum_sha256": result["input_checksum_sha256"],
            "output_checksum_sha256": result["output_checksum_sha256"],
            "consumed_after_capture": True,
        })
        status = {"state": "completed", "pass": result["pass"], "device": "cuda"}
    except Exception as exc:
        write_json_atomic(root / "case_inputs.json", payload)
        write_json_atomic(root / "case_summary.json", {
            "format_version": "cat_flop_case_summary_v1",
            "case": payload["case"],
            "dimensions": payload["dimensions"],
            "repetitions": payload["repetitions"],
            "device_type": "cuda",
            "pass": False,
            "failure": {"type": type(exc).__name__, "message": str(exc)},
        })
        write_json_atomic(root / "checksum.json", {
            "input_checksum_sha256": hashlib.sha256(
                json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
            "output_checksum_sha256": None,
            "consumed_after_capture": False,
        })
        status = {"state": "failed", "pass": False, "device": "cuda", "error": f"{type(exc).__name__}: {exc}"}
        write_json_atomic(root / "status.json", status)
        _write_hashes(root)
        raise
    status["elapsed_seconds"] = time.perf_counter() - started
    write_json_atomic(root / "status.json", status)
    _write_hashes(root)
    return root


class _RawRecorder:
    """Keep diagnostic reconciliation on the member's private CUDA stream."""

    def __init__(self, recorder: Any, stream: Any) -> None:
        """Initialise the _RawRecorder from the supplied arguments."""
        self.recorder = recorder
        self.stream = stream

    def join_diagnostic_step(self, step: int) -> None:
        """Return the join diagnostic step result for the supplied inputs."""
        import torch

        with torch.cuda.stream(self.stream):
            self.recorder.join_diagnostic_step(step)

    def join_diagnostic_stream(self) -> None:
        """Seal and join even when no closed step exists."""

        import torch

        with torch.cuda.stream(self.stream):
            self.recorder.join_diagnostic_stream()

    def closed_step_outcome(self, step: int) -> str | None:
        """Return the host-owned outcome only when a closed pending slot exists."""

        return self.recorder.closed_diagnostic_step_outcome(step)

    def release_diagnostic_slot(self, step: int) -> None:
        """Return the release diagnostic slot result for the supplied inputs."""
        import torch

        with torch.cuda.stream(self.stream):
            self.recorder.release_diagnostic_slot(step)

    def reconcile_failed_diagnostic_step(self, step: int) -> dict[str, Any]:
        """Return the reconcile failed diagnostic step result for the supplied inputs."""
        import torch

        with torch.cuda.stream(self.stream):
            return self.recorder.reconcile_failed_diagnostic_step(step)


def _require_cpu_raw_batch(batch: Any) -> None:
    """Require both fixed batch tensors to be CPU-backed."""

    import torch

    if (not isinstance(batch, (tuple, list)) or len(batch) != 2
            or any(not isinstance(value, torch.Tensor) or value.device.type != "cpu"
                   for value in batch)):
        raise RuntimeError("raw diagnostic requires CPU-backed image and label tensors")


class _RawWorkload:
    """Own the fixed MNIST batch and construct an independent member per reset."""

    def __init__(self, config: Any, source_identity: Mapping[str, Any],
                 *, config_identity: Mapping[str, str]) -> None:
        """Initialise the _RawWorkload from the supplied arguments."""
        import torch
        from experiments.workloads import seed_process
        from experiments.workloads.mnist import build_mnist_workload

        self.config = config
        self.source_identity = source_identity
        self.config_identity = config_identity
        self.body_identity = "experiments.training.run_step_transaction"
        self.device_identity = torch.cuda.get_device_name(torch.cuda.current_device())
        seed_process(config)
        self.canonical_stream = torch.cuda.Stream()
        join_attempted = False
        try:
            with torch.cuda.stream(self.canonical_stream):
                self.canonical = build_mnist_workload(config)
                canonical = self.canonical
                sgd_type = getattr(getattr(torch, "optim", None), "SGD", None)
                if canonical.cat_step is not None or (sgd_type is not None
                                                       and not isinstance(canonical.optimiser, sgd_type)):
                    raise RuntimeError("raw diagnostic requires the pinned dense MNIST optimiser")
                model = canonical.model
                if (tuple(model.linear.weight.shape) != (10, 784) or model.linear.bias is None
                        or tuple(model.linear.bias.shape) != (10,)):
                    raise RuntimeError("raw diagnostic requires a biased 784-to-10 linear model")
                self.batch = next(iter(canonical.train_loader))
                _require_cpu_raw_batch(self.batch)
                images, labels = self.batch
                if tuple(images.shape) != (32, 1, 28, 28) or tuple(labels.shape) != (32,):
                    raise RuntimeError("raw diagnostic requires a complete 32-image MNIST batch")
                if tuple(images.flatten(1).shape) != (32, 784):
                    raise RuntimeError("raw diagnostic requires 784 input features")
                self.model_state = {}
                for name, value in model.state_dict().items():
                    self.model_state[name] = value.detach().clone()
                self.gradients = {}
                for name, parameter in model.named_parameters():
                    self.gradients[name] = None if parameter.grad is None else parameter.grad.detach().clone()
                self.training = model.training
            join_attempted = True
            self.canonical_stream.synchronize()
        except BaseException as primary:
            joined = False
            if not join_attempted:
                try:
                    self.canonical_stream.synchronize()
                    joined = True
                except BaseException as secondary:
                    _note_secondary(primary, "canonical stream join", secondary)
            if not joined:
                try:
                    BaseException.__setattr__(primary, "_raw_diagnostic_owner", self)
                    BaseException.add_note(primary, "Canonical CUDA stream join is unknown. Ownership lasts while this exception is retained.")
                except BaseException as secondary:
                    _note_secondary(primary, "canonical owner retention", secondary)
            raise
        self.model_state = {name: value.cpu() for name, value in self.model_state.items()}
        self.gradients = {name: None if value is None else value.cpu()
                          for name, value in self.gradients.items()}
        import numpy as np

        self.python_rng = random.getstate()
        self.numpy_rng = np.random.get_state()
        self.cpu_rng = torch.get_rng_state().clone()
        self.cuda_rng = torch.cuda.get_rng_state_all()

    def reset(self) -> None:
        """Construct fresh closure-owned state on a new private stream."""

        import torch
        from experiments.training import resolve_training_step
        from experiments.workloads.mnist import build_mnist_workload

        self.stream = None
        self.member_recorder = None
        self.setup_join_failed = False
        _require_cpu_raw_batch(self.batch)
        self.stream = torch.cuda.Stream()
        with torch.cuda.stream(self.stream):
            self.workload = build_mnist_workload(self.config)
            if self.workload.cat_step is not None or not isinstance(self.workload.optimiser, torch.optim.SGD):
                raise RuntimeError("raw diagnostic requires the pinned dense MNIST optimiser")
            self.workload.model.load_state_dict(self.model_state, strict=True)
            self.workload.model.train(self.training)
            for name, parameter in self.workload.model.named_parameters():
                gradient = self.gradients[name]
                if gradient is None or parameter.grad is None:
                    raise RuntimeError(f"raw diagnostic requires setup-owned gradients: {name}")
                parameter.grad.copy_(gradient.to(parameter.device))
            self.resolved_step = resolve_training_step(self.config, self.workload, None, None)

    def new_recorder(self, section_events_enabled: bool) -> _RawRecorder:
        """Bind one recorder and restore RNG after all member construction."""

        import torch
        import numpy as np
        from experiments.measurements import UnifiedMeasurements

        with torch.cuda.stream(self.stream):
            recorder = UnifiedMeasurements(result_dir=Path("."), event_capacity=1,
                                           config=self.config, workload=self.workload,
                                           diagnostic_only=True,
                                           section_events_enabled=section_events_enabled)
            self.member_recorder = recorder
            if self.workload.bind_recorder is not None:
                self.workload.bind_recorder(recorder)
            recorder.begin_diagnostic()
            optimiser = self.workload.optimiser
            parameters = tuple(self.workload.model.parameters())
            owned = tuple(parameter for group in optimiser.param_groups for parameter in group["params"])
            if len(owned) != len(parameters) or any(a is not b for a, b in zip(owned, parameters, strict=True)):
                raise RuntimeError("raw diagnostic optimiser parameters disagree with model")
            gradients = getattr(optimiser, "cat_parameter_gradients", ())
            if len(gradients) != len(parameters) or any(
                    parameter.grad is not gradient for parameter, gradient in zip(parameters, gradients, strict=True)):
                raise RuntimeError("raw diagnostic optimiser gradients disagree with model")
            buffers = []
            for parameter in parameters:
                state = optimiser.state.get(parameter, {})
                if set(state) != {"momentum_buffer"}:
                    raise RuntimeError("raw diagnostic requires initial momentum state")
                value = state["momentum_buffer"]
                if (not isinstance(value, torch.Tensor) or value.shape != parameter.shape
                        or value.dtype != parameter.dtype or value.device != parameter.device
                        or not value.is_contiguous()):
                    raise RuntimeError("raw diagnostic invalid initial momentum buffer")
                buffers.append(value)
            self.setup_join_failed = True
            self.stream.synchronize()
            self.setup_join_failed = False
            for value in buffers:
                if torch.count_nonzero(value).item() != 0:
                    raise RuntimeError("raw diagnostic nonzero initial momentum buffer")
            random.setstate(self.python_rng)
            np.random.set_state(self.numpy_rng)
            torch.set_rng_state(self.cpu_rng)
            torch.cuda.set_rng_state_all(self.cuda_rng)
            for name, value in self.workload.model.state_dict().items():
                if not torch.equal(value, self.model_state[name].to(value.device)):
                    raise RuntimeError(f"raw diagnostic initial model mismatch: {name}")
            for name, parameter in self.workload.model.named_parameters():
                expected = self.gradients[name]
                if (expected is None) != (parameter.grad is None):
                    raise RuntimeError(f"raw diagnostic initial gradient mismatch: {name}")
                if expected is not None and not torch.equal(parameter.grad, expected.to(parameter.device)):
                    raise RuntimeError(f"raw diagnostic initial gradient mismatch: {name}")
            if self.workload.model.training != self.training:
                raise RuntimeError("raw diagnostic initial model mode mismatch")
        return _RawRecorder(recorder, self.stream)

    def synchronize(self) -> None:
        """Finish setup and verify the restored random states before timing."""

        import torch
        import numpy as np

        self.stream.synchronize()
        if random.getstate() != self.python_rng:
            raise RuntimeError("raw diagnostic Python RNG restore mismatch")
        actual_numpy_rng = np.random.get_state()
        expected_numpy_rng = self.numpy_rng
        if (actual_numpy_rng[0] != expected_numpy_rng[0]
                or not np.array_equal(actual_numpy_rng[1], expected_numpy_rng[1])
                or actual_numpy_rng[2:] != expected_numpy_rng[2:]):
            raise RuntimeError("raw diagnostic NumPy RNG restore mismatch")
        if not torch.equal(torch.get_rng_state(), self.cpu_rng):
            raise RuntimeError("raw diagnostic Torch CPU RNG restore mismatch")
        cuda_states = torch.cuda.get_rng_state_all()
        if (len(cuda_states) != len(self.cuda_rng)
                or any(not torch.equal(actual, expected)
                       for actual, expected in zip(cuda_states, self.cuda_rng))):
            raise RuntimeError("raw diagnostic CUDA RNG restore mismatch")

    def run_step(self, recorder: _RawRecorder) -> None:
        """Run the real dense transaction on its recorder's private stream."""

        import torch
        from experiments.training import run_step_transaction

        with torch.cuda.stream(self.stream):
            run_step_transaction(workload=self.workload, batch=self.batch, step=0,
                                 recorder=recorder.recorder, resolved_step=self.resolved_step)


def _prepare_raw_workload(payload: Mapping[str, Any]) -> _RawWorkload:
    """Resolve the fixed real MNIST diagnostic and capture its canonical state."""

    from experiments.config import load_toml, resolve_extends, validate_resolved_config
    from experiments.outputs import hash_tree

    if (payload["case"] != "selected_linear_rows"
            or payload["dimensions"] != {"batch": 32, "input_width": 784,
                                         "output_width": 10, "active_rows": 10, "bias": True}):
        raise FlopValidationError("raw diagnostic requires the fixed MNIST linear dimensions")
    source = Path("configs/test-suite/linear_mnist/baseline_torch/experiment.toml")
    root = Path(__file__).resolve().parents[2]
    required_sources = (
        "src/validation/case_worker.py", "src/validation/flop_cases.py",
        "src/experiments/config.py", "src/experiments/outputs.py",
        "src/experiments/training.py", "src/experiments/measurements.py",
        "src/experiments/workloads/__init__.py", "src/experiments/workloads/_reference.py",
        "src/experiments/workloads/mnist.py", "src/cat/recording.py",
    )
    missing = [path for path in required_sources if not (root / path).is_file()]
    if missing:
        raise RuntimeError(f"raw diagnostic required source identity is unavailable: {missing}")
    python_patterns = ("src/**/*.py",)
    native_patterns = ("src/cat/kernels/**/*.cpp", "src/cat/kernels/**/*.cu",
                       "src/cat/kernels/**/*.h", "src/cat/kernels/**/*.hpp",
                       "src/cat/kernels/**/*.cuh")
    python_digest = hash_tree(root, python_patterns)
    native_digest = hash_tree(root, native_patterns)
    if python_digest is None or native_digest is None:
        raise RuntimeError("raw diagnostic source identity is unavailable")
    base_digest = hashlib.sha256((root / source).read_bytes()).hexdigest()
    config_path = root / source
    resolved = copy.deepcopy(resolve_extends(config_path, load_toml(config_path)))
    if resolved["data"]["batch_size"] != 256 or resolved["data"]["num_workers"] != 0:
        raise RuntimeError("raw diagnostic requires batch size 256 and no loader workers in the base config")
    resolved["data"]["batch_size"] = 32
    config = validate_resolved_config(resolved, source_config=config_path)
    if config.data.num_workers != 0 or config.cat is not None:
        raise RuntimeError("raw diagnostic requires no loader workers or CAT estimator")
    derived_digest = hashlib.sha256(json.dumps(resolved, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    config = replace(config, data=replace(
        config.data,
        root=str(root / config.data.root),
        prepared_manifest=str(root / config.data.prepared_manifest),
    ))
    source_identity = {"python_patterns": python_patterns, "python_sha256": python_digest,
                       "native_patterns": native_patterns, "native_sha256": native_digest}
    config_identity = {"base_path": source.as_posix(), "base_sha256": base_digest,
                       "derived_sha256": derived_digest}
    return _RawWorkload(config, source_identity, config_identity=config_identity)


def _error_text(error: BaseException) -> str:
    """Describe an exception without allowing its formatter to mask it."""

    try:
        return f"{type(error).__name__}: {error}"
    except BaseException:
        return f"{type(error).__name__}: message unavailable"


def _note_secondary(primary: BaseException, operation: str, error: BaseException) -> None:
    """Retain secondary failure evidence without replacing the primary error."""

    try:
        BaseException.add_note(primary, f"{operation}: {_error_text(error)}")
    except BaseException:
        pass


def run_raw_case(input_path: str | Path, output_root: str | Path) -> Path:
    """Run alternating diagnostic members and publish factual raw observations."""

    from cat.kernels.build import require_release_scientific_profile

    require_release_scientific_profile()
    payload = _load_input(input_path)
    if payload["repetitions"] != 7:
        raise FlopValidationError("raw instrumentation requires exactly seven repetitions")
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    pairs: list[dict[str, Any]] = []
    untimed_executions = 0
    completed_status_attempted = False
    def publish(state: str, error: str | None) -> None:
        """Write the observed members and status without inventing completed pairs."""

        nonlocal completed_status_attempted
        pairs_bytes = "".join(
            json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in pairs
        ).encode("utf-8")
        write_atomic(root / "pairs.jsonl", pairs_bytes)
        completed = sum(row["error"] is None for row in pairs if row["pair_index"] is not None)
        write_json_atomic(root / "summary.json", {
            "format_version": "cat_raw_instrumentation_v1",
            "case": payload["case"], "repetitions": payload["repetitions"],
            "untimed_executions": untimed_executions, "timed_pairs": completed // 2,
            "pairs": len(pairs), "pass": state == "completed",
        })
        status = {
            "state": state, "device": "cuda", "pass": state == "completed", "error": error,
        }
        status_bytes = json.dumps(
            status, sort_keys=True, indent=2, allow_nan=False
        ).encode("utf-8") + b"\n"
        _write_hashes(root, status_bytes=status_bytes)
        if state == "completed":
            completed_status_attempted = True
        write_atomic(root / "status.json", status_bytes)

    try:
        write_json_atomic(root / "case_inputs.json", payload)
        workload = _prepare_raw_workload(payload)

        def member(mode: bool, pair_index: int | None, ordinal: int) -> None:
            """Execute and reconcile one member, preserving its first failure."""

            nonlocal untimed_executions
            timed = pair_index is not None
            row = {
                "pair_index": pair_index, "member_ordinal": ordinal,
                "member_order": ("instrumented_first" if pair_index is not None and pair_index % 2 == 0
                                 else "control_first" if pair_index is not None else None),
                "mode": "instrumented" if mode else "control",
                "body_identity": workload.body_identity, "source_identity": workload.source_identity,
                "config_identity": workload.config_identity,
                "device_identity": workload.device_identity, "step_count": 1,
                "host_seconds": None, "error": None,
            }
            recorder = None
            body_started = False
            body_returned = False
            joined = False
            join_attempted = False
            phase = "setup"
            try:
                workload.reset()
                recorder = workload.new_recorder(mode)
                phase = "pre_start_join"
                workload.synchronize()
                phase = "start_clock"
                started = time.perf_counter() if timed else None
                body_started = True
                phase = "transaction"
                workload.run_step(recorder)
                body_returned = True
                row["step_outcome"] = "completed"
                join_attempted = True
                phase = "end_join"
                recorder.join_diagnostic_step(0)
                joined = True
                if timed:
                    phase = "end_clock"
                    duration = time.perf_counter() - started
                    phase = "duration_validation"
                    if not math.isfinite(duration):
                        row["duration_error"] = ("nan" if math.isnan(duration)
                                                 else "+inf" if duration > 0 else "-inf")
                        raise ValueError("raw diagnostic duration must be finite and positive")
                    row["host_seconds"] = duration
                    if duration <= 0:
                        raise ValueError("raw diagnostic duration must be finite and positive")
                row["release_outcome"] = "unknown"
                phase = "release"
                recorder.release_diagnostic_slot(0)
                row["release_outcome"] = "released"
            except BaseException as primary:
                row["failure_phase"] = phase
                outcome = "completed" if body_returned else None
                outcome_known = body_returned
                if not body_started and phase in {"setup", "pre_start_join"}:
                    raw_recorder = getattr(workload, "member_recorder", None)
                    if raw_recorder is not None:
                        raw_recorder.seal_diagnostic()
                    if phase == "setup" and not getattr(workload, "setup_join_failed", False):
                        stream = getattr(workload, "stream", None)
                        if stream is not None:
                            try:
                                stream.synchronize()
                                joined = True
                            except BaseException as secondary:
                                _note_secondary(primary, "diagnostic setup join", secondary)
                    row["stream_join"] = "completed" if joined else "unknown"
                if body_started and recorder is not None and not join_attempted:
                    try:
                        outcome = recorder.closed_step_outcome(0)
                        outcome_known = True
                    except BaseException as secondary:
                        _note_secondary(primary, "diagnostic step state", secondary)
                    try:
                        if outcome is None:
                            row["step_outcome"] = "no_closed_pending_step" if outcome_known else "unknown"
                            recorder.join_diagnostic_stream()
                        else:
                            row["step_outcome"] = outcome
                            recorder.join_diagnostic_step(0)
                        joined = True
                    except BaseException as secondary:
                        _note_secondary(primary, "diagnostic join", secondary)
                if body_started:
                    row["stream_join"] = "completed" if joined else "unknown"
                if not joined and (body_started or phase in {"setup", "pre_start_join"}):
                    try:
                        BaseException.__setattr__(primary, "_raw_diagnostic_owner", (workload, recorder))
                        BaseException.add_note(primary, "CUDA stream join is unknown. Ownership lasts while this exception is retained.")
                    except BaseException as secondary:
                        _note_secondary(primary, "diagnostic owner retention", secondary)
                if outcome == "failed" and joined and recorder is not None:
                    try:
                        row["failed_evidence"] = recorder.reconcile_failed_diagnostic_step(0)
                    except BaseException as secondary:
                        _note_secondary(primary, "diagnostic reconciliation", secondary)
                row["error"] = _error_text(primary)
                try:
                    notes = BaseException.__getattribute__(primary, "__notes__")
                    row["secondary_errors"] = [note for note in notes if isinstance(note, str)]
                except BaseException:
                    row["secondary_errors"] = []
                pairs.append(row)
                raise
            if timed:
                pairs.append(row)
            else:
                untimed_executions += 1

        for mode in (True, False, True, False):
            member(mode, None, 0)
        for pair_index in range(7):
            for ordinal, mode in enumerate((True, False) if pair_index % 2 == 0 else (False, True)):
                member(mode, pair_index, ordinal)
        publish("completed", None)
    except BaseException as primary:
        if completed_status_attempted:
            try:
                BaseException.add_note(primary, "Completed status publication is unknown. Inspect the existing status and hashes.")
            except BaseException:
                pass
        else:
            try:
                publish("failed", _error_text(primary))
            except BaseException as secondary:
                _note_secondary(primary, "raw evidence publication", secondary)
        raise
    return root


def _load_input(path: str | Path) -> dict[str, Any]:
    """Load and validate the exact four-key worker input."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping) or set(payload) != {"format_version", "case", "dimensions", "repetitions"}:
        raise FlopValidationError("worker input has invalid keys")
    if payload["format_version"] != 1:
        raise FlopValidationError("worker input format_version must be 1")
    return validate_direct_case(payload)


def _write_hashes(root: Path, *, status_bytes: bytes | None = None) -> None:
    """Write hashes for files present in one worker root."""
    rows = []
    for path in sorted(root.iterdir()):
        if (path.name in {"artifact_hashes.json", "worker_input.json"}
                or (status_bytes is not None and path.name == "status.json") or not path.is_file()):
            continue
        data = path.read_bytes()
        rows.append({"path": path.name, "byte_length": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    if status_bytes is not None:
        rows.append({"path": "status.json", "byte_length": len(status_bytes),
                     "sha256": hashlib.sha256(status_bytes).hexdigest()})
        rows.sort(key=lambda row: row["path"])
    write_json_atomic(root / "artifact_hashes.json", {"format_version": "cat_validation_artifact_hashes_v2", "artifacts": rows})


def main(argv: Sequence[str] | None = None) -> int:
    """Run the worker from a direct input JSON file."""
    parser = argparse.ArgumentParser()
    parser.add_argument("input_path", type=Path)
    parser.add_argument("output_root", type=Path)
    parser.add_argument("--raw", action="store_true")
    args = parser.parse_args(argv)
    (run_raw_case if args.raw else run_case)(args.input_path, args.output_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
