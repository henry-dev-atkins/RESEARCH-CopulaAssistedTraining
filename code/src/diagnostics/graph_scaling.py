"""Direct graph-scaling diagnostic harness."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sys
import time
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final, Literal, Mapping, Sequence, TextIO

from cat.common import derive_seed
from cat.flops import (
    checked_int64,
    linear_forward_flops,
    matrix_multiply_flops,
    optimiser_section_flops,
    reduction_flops,
)
from experiments.outputs import (
    ExistingResultError,
    collect_source_identity,
    actual_relative_files,
    os_path,
    path_is_dir,
    path_is_file,
    reserve_result_directory,
    result_path,
    validate_notebook_output_root,
    write_atomic,
    write_json_atomic,
)
from experiments.subprocess_control import BoundedSubprocessCleanupError, BoundedSubprocessTimeout, run_bounded

# Keep the existing diagnostic implementation names local while its dependency
# boundary uses the public output helpers above.
_actual_relative_files = actual_relative_files
_os_path = os_path
_path_is_dir = path_is_dir
_path_is_file = path_is_file

try:
    import torch
    from torch import nn
except ModuleNotFoundError as exc:  # pragma: no cover - import proof handles installed envs.
    raise ModuleNotFoundError("PyTorch is required for graph-scaling diagnostics") from exc


Algorithm = Literal["full_backward", "mask_after_backward", "graph_closed"]
FailureStage = Literal[
        "setup",
        "data",
        "model",
        "training",
        "evaluation",
        "profiler",
        "output",
        ]

_ROOT_KEYS: Final[frozenset[str]] = frozenset(
        {"experiment", "diagnostic", "graph_scaling"}
        )
_EXPERIMENT_KEYS: Final[frozenset[str]] = frozenset({"seed", "device", "name"})
_DIAGNOSTIC_KEYS: Final[frozenset[str]] = frozenset({"kind"})
_GRAPH_KEYS: Final[frozenset[str]] = frozenset(
        {"algorithm", "active_fraction", "steps", "batch_size"}
        )
_GRAPH_STATUS_KEYS: Final[frozenset[str]] = frozenset(
        {
                "format",
                "state",
                "completed_global_step",
                "failure_stage",
                "failed_section",
                "exception_type",
                "exception_message",
                }
        )
_GRAPH_STEP_KEYS: Final[frozenset[str]] = frozenset(
        {
                "step",
                "algorithm",
                "selected_experts",
                "selected_expert_count",
                "loss",
                "cuda_complete_step_ms",
                "calculated_flops",
                "step_flops",
                "operation_flops",
                "section_flops",
                "section_gpu_ms",
                "before_mask_digest",
                "parameter_digest",
                "measurement_facts",
                }
        )
DEFAULT_GRAPH_WORKER_TIMEOUT_SECONDS: Final[float] = 6 * 60 * 60
_GRAPH_IDENTITY_KEYS: Final[frozenset[str]] = frozenset(
        {
                "format_version",
                "source_config",
                "resolved_toml_sha256",
                "algorithm",
                "seed",
                "device",
                "active_fraction",
                "steps",
                "batch_size",
                "expert_count",
                "input_dim",
                "hidden_dim",
                "output_dim",
                "learning_rate",
                "harness_identity",
                "source_identity",
                "prepared_extension",
                "lockfile_identity",
                "gpu_identity",
                "gpu_environment_identity",
                }
        )
_GRAPH_SUMMARY_KEYS: Final[frozenset[str]] = frozenset(
        {
                "format_version",
                "algorithm",
                "steps",
                "batch_size",
                "active_fraction",
                "selected_expert_count",
                "expert_count",
                "wall_time_seconds",
                "cuda_complete_step_ms_total",
                "cuda_complete_step_ms_mean",
                "calculated_flops",
                "input_digest",
                "target_digest",
                "active_schedule_digest",
                "final_parameter_digest",
                "summary_scope",
                "completed_steps",
                "checks",
                "execution_checks",
                }
        )
_GRAPH_CHECKS_KEYS: Final[frozenset[str]] = frozenset(
        {
                "format_version",
                "cuda_required",
                "cuda_available",
                "device",
                "uses_ordinary_training",
                "uses_cat_estimator_state",
                "mask_after_backward_is_negative_control",
                "flops_follow_selected_experts",
                "dense_forward_backward_flops",
                }
        )
_ALGORITHMS: Final[frozenset[str]] = frozenset(
        {"full_backward", "mask_after_backward", "graph_closed"}
        )
GRAPH_SCALING_SECTION_IDS: Final[tuple[str, ...]] = (
        "forward",
        "loss",
        "backward",
        "apply_update",
        )
_EXPERT_COUNT: Final[int] = 16
_INPUT_DIM: Final[int] = 64
_HIDDEN_DIM: Final[int] = 128
_OUTPUT_DIM: Final[int] = 64
_LEARNING_RATE: Final[float] = 1.0e-3
REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[2]


class GraphScalingConfigError(ValueError):
    """Raised when one graph-scaling diagnostic TOML is invalid."""


@dataclass(frozen=True)
class GraphScalingConfig:
    """Validated input for one direct graph-scaling diagnostic.

    Args:
        source_config: Source TOML path.
        raw: Closed raw config mapping.
        seed: Unsigned integer root seed.
        device: Literal CUDA device.
        name: Optional stable label.
        algorithm: One declared graph-scaling algorithm.
        active_fraction: Selected expert fraction in ``(0, 1]``.
        steps: Positive optimiser-step count.
        batch_size: Positive batch size.

    Returns:
        Immutable config used by the direct harness.
    """

    source_config: Path
    raw: Mapping[str, Any]
    seed: int
    device: Literal["cuda"]
    name: str | None
    algorithm: Algorithm
    active_fraction: float
    steps: int
    batch_size: int


@dataclass(frozen=True)
class GraphFlopLedger:
    """Calculated FLOPs for one graph-scaling step.

    Args:
        operation_flops: Operation totals keyed by direct operation id.
        section_flops: Section totals keyed by graph diagnostic section id.
        step_flops: Sum of all section totals.

    Returns:
        Immutable FLOP ledger for one realised step.
    """

    operation_flops: Mapping[str, int | None]
    section_flops: Mapping[str, int | None]
    step_flops: int | None


@dataclass(frozen=True)
class StepResult:
    """One measured graph-scaling step.

    Args:
        loss: Scalar loss value after the backward pass.
        selected_experts: Sorted selected expert ids.
        before_mask_digest: Digest of dense gradients before masking.
        parameter_digest: Digest of model parameters after the update.
        operation_flops: Calculated FLOPs by operation.
        section_flops: Calculated FLOPs by direct section.
        step_flops: Calculated step FLOPs.
        section_events: CUDA event pairs by direct section.

    Returns:
        Immutable row data for output and tests.
    """

    loss: float
    selected_experts: tuple[int, ...]
    before_mask_digest: str
    parameter_digest: str
    operation_flops: Mapping[str, int | None]
    section_flops: Mapping[str, int | None]
    step_flops: int | None
    section_events: Mapping[str, tuple[Any, Any]]


class _GraphSnapshots:
    """Own fixed per-step loss, gradient and parameter snapshots."""

    def __init__(self, parameters: tuple[torch.Tensor, ...], *, steps: int, device: str) -> None:
        """Allocate slots for each parameter and one scalar loss per step."""
        self.source_parameters = parameters
        self.losses = torch.empty((steps,), dtype=torch.float32, device=device)
        self.gradients = [torch.empty((steps, *p.shape), dtype=p.dtype, device=device) for p in parameters]
        self.parameters = [torch.empty((steps, *p.shape), dtype=p.dtype, device=device) for p in parameters]
        self.gradient_present = [[False] * len(parameters) for _ in range(steps)]

    def stage_loss(self, step: int, loss: torch.Tensor) -> None:
        """Copy one scalar before its source is reused."""
        self.losses[step].copy_(loss.detach())

    def stage_gradients(self, step: int, parameters: tuple[torch.Tensor, ...]) -> None:
        """Copy actual pre-update gradients and mark absent gradients."""
        for index, parameter in enumerate(parameters):
            if parameter.grad is not None:
                self.gradients[index][step].copy_(parameter.grad.detach())
                self.gradient_present[step][index] = True

    def stage_parameters(self, step: int, parameters: tuple[torch.Tensor, ...]) -> None:
        """Copy updated parameters into slots owned by this step."""
        for index, parameter in enumerate(parameters):
            self.parameters[index][step].copy_(parameter.detach())


class _GraphGuard:
    """Own the device latch and scratch storage for graph updates."""

    def __init__(self, parameters: tuple[torch.Tensor, ...]) -> None:
        """Load the prepared operation and allocate device-local guard state."""
        from cat.kernels.build import ensure_lowrank_extension_loaded

        self.prepared_identity = _graph_prepared_identity()
        binary = ensure_lowrank_extension_loaded()
        if (str(binary) != self.prepared_identity["binary_path"]
                or _graph_prepared_identity() != self.prepared_identity):
            raise RuntimeError("prepared graph extension changed during loading")
        try:
            self.operation = torch.ops.graph_diagnostic.guarded_update
        except AttributeError as exc:
            raise RuntimeError("prepared extension lacks the graph numerical guard") from exc
        if not torch._C._dispatch_has_kernel_for_dispatch_key("graph_diagnostic::guarded_update", "CUDA"):
            raise RuntimeError("prepared graph numerical guard lacks a CUDA kernel")
        device = parameters[0].device
        self.candidates = torch.empty(sum(p.numel() for p in parameters), device=device, dtype=torch.float32)
        self.status = torch.zeros((), device=device, dtype=torch.int32)
        self.failed_step = torch.full((), -1, device=device, dtype=torch.int32)
        self.completed_step = torch.full((), -1, device=device, dtype=torch.int32)

    def apply(self, model: _SixteenExpertModel, loss: torch.Tensor,
              update_experts: set[int], step: int) -> None:
        """Queue validation and the guarded update for every executed gradient."""
        parameters: list[torch.Tensor] = []
        gradients: list[torch.Tensor] = []
        selected: list[int] = []
        for expert_id, expert in enumerate(model.experts):
            for parameter in expert.parameters():
                if parameter.grad is not None:
                    parameters.append(parameter)
                    gradients.append(parameter.grad)
                    selected.append(int(expert_id in update_experts))
        with torch.no_grad():
            self.operation(loss.detach(), parameters, gradients, selected, self.candidates,
                           self.status, self.failed_step, self.completed_step, step, _LEARNING_RATE)
        for parameter in parameters:
            parameter.grad = None


def _read_graph_guard(guard: _GraphGuard) -> tuple[int, int, str]:
    """Read joined device facts and translate the numerical failure reason."""
    status = int(guard.status.cpu().item())
    failed = int(guard.failed_step.cpu().item())
    completed = int(guard.completed_step.cpu().item())
    reasons = {0: "", 1: "non-finite loss", 2: "non-finite gradient", 3: "non-finite update candidate"}
    if status not in reasons or (status == 0 and failed != -1) or (status != 0 and failed < 0):
        raise RuntimeError("graph numerical guard returned inconsistent device status")
    return completed, failed, reasons[status]


class _Expert(nn.Module):
    """One fixed 64-128-64 GELU expert.

    Args:
        No inputs.

    Returns:
        Module used by the closed diagnostic model.
    """

    def __init__(self) -> None:
        """Initialise the _Expert from the supplied arguments."""
        super().__init__()
        self.in_proj = nn.Linear(_INPUT_DIM, _HIDDEN_DIM, bias=True)
        self.activation = nn.GELU(approximate="tanh")
        self.out_proj = nn.Linear(_HIDDEN_DIM, _OUTPUT_DIM, bias=True)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return one expert output.

        Args:
            inputs: CUDA FP32 tensor with shape ``[batch, 64]``.

        Returns:
            CUDA FP32 tensor with shape ``[batch, 64]``.
        """

        return self.out_proj(self.activation(self.in_proj(inputs)))


class _SixteenExpertModel(nn.Module):
    """Sixteen independent experts for the direct diagnostic.

    Args:
        No inputs.

    Returns:
        Module whose selected execution is controlled by the harness.
    """

    def __init__(self) -> None:
        """Initialise the _SixteenExpertModel from the supplied arguments."""
        super().__init__()
        self.experts = nn.ModuleList(_Expert() for _ in range(_EXPERT_COUNT))

    def forward_experts(
            self,
            inputs: torch.Tensor,
            expert_ids: tuple[int, ...],
            ) -> torch.Tensor:
        """Execute selected experts and average their outputs.

        Args:
            inputs: CUDA FP32 input tensor with shape ``[batch, 64]``.
            expert_ids: Non-empty sorted expert ids.

        Returns:
            CUDA FP32 mean output with shape ``[batch, 64]``.
        """

        if not expert_ids:
            raise ValueError("expert_ids must be non-empty")
        outputs = [self.experts[expert_id](inputs) for expert_id in expert_ids]
        return torch.stack(outputs, dim=0).mean(dim=0)


def run_graph_scaling(config_path: str | Path, notebook_output_root: str | Path) -> Path:
    """Run one closed graph-scaling diagnostic on CUDA.

    Args:
        config_path: Path to one closed graph-scaling TOML.
        notebook_output_root: Notebook-owned output root.

    Returns:
        Path to the completed output directory.
    """

    from cat.kernels.build import require_release_scientific_profile

    require_release_scientific_profile()
    source_config = _repository_relative_config_path(config_path)
    output_root = validate_notebook_output_root(notebook_output_root, repo_root=REPO_ROOT)
    source_path = REPO_ROOT / source_config
    config = replace(
            validate_graph_scaling_config(
                    tomllib.loads(source_path.read_text(encoding="utf-8")),
                    source_config=source_path,
                    ),
            source_config=source_config,
            )
    resolved_toml = _serialise_toml(config.raw)
    resolved_sha256 = hashlib.sha256(resolved_toml.encode("utf-8")).hexdigest()
    result_dir = REPO_ROOT / result_path(
            output_root,
            source_config=source_config,
            resolved_toml_sha256=resolved_sha256,
            )
    if _path_is_dir(result_dir):
        _verify_graph_scaling_worker_result(
                result_dir=result_dir,
                expected_resolved_sha256=resolved_sha256,
                expected_source_config=source_config.as_posix(),
                expected_algorithm=config.algorithm,
                )
        return result_dir
    reserve_result_directory(result_dir)
    resolved_path = result_dir / "resolved.toml"
    status_initialised = False
    try:
        write_json_atomic(result_dir / "status.json", _status(config, state="running", result_dir=result_dir))
        status_initialised = True
        _write_text(resolved_path, resolved_toml)
        _launch_graph_scaling_worker(
                resolved_path=resolved_path.resolve(),
                result_dir=result_dir.resolve(),
                resolved_sha256=resolved_sha256,
                source_config=source_config.as_posix(),
                )
        _verify_graph_scaling_worker_result(
                result_dir=result_dir,
                expected_resolved_sha256=resolved_sha256,
                expected_source_config=source_config.as_posix(),
                expected_algorithm=config.algorithm,
                )
    except BoundedSubprocessCleanupError:
        raise
    except Exception as exc:
        try:
            try:
                status = _graph_failure_status(result_dir, config.algorithm)
            except FileNotFoundError:
                if status_initialised:
                    raise ExistingResultError("graph status disappeared after initial creation")
                status = None
            if status is None or status["state"] != "failed":
                if status is not None:
                    _graph_failure_rows(result_dir, config.algorithm, status)
                _write_failed_status(
                        config=config,
                        result_dir=result_dir,
                        exception=exc,
                        failure_stage="training" if isinstance(exc, BoundedSubprocessTimeout) else "output",
                        failed_section=None,
                        source_config=source_config.as_posix(),
                        initial_creation_failed=status is None,
                        )
                status = _graph_failure_status(result_dir, config.algorithm)
            if status["state"] == "failed":
                try:
                    rows = _graph_failure_rows(result_dir, config.algorithm, status)
                except Exception as inspection_error:
                    exc.add_note(f"Graph failure summary: unavailable: {inspection_error!r}")
                else:
                    try:
                        summary_path = result_dir / "summary.json"
                        exists = _path_is_file(summary_path)
                        summary_bytes = Path(_os_path(summary_path)).read_bytes() if exists else None
                    except Exception as inspection_error:
                        exc.add_note(f"Graph failure summary: unavailable: {inspection_error!r}")
                    else:
                        if summary_bytes is None:
                            exc.add_note("Graph failure summary: unavailable")
                        else:
                            try:
                                summary_text = summary_bytes.decode("utf-8")
                                _verify_graph_failure_summary(result_dir=result_dir, config=config,
                                                              failure_status=status, rows=rows, summary_text=summary_text)
                            except Exception as inspection_error:
                                exc.add_note(f"Graph failure summary: invalid: {inspection_error!r}")
                            else:
                                exc.add_note("Graph failure summary: verified")
                try:
                    if not _path_is_file(result_dir / "artifact_hashes.json"):
                        exc.add_note("Graph failure inventory: unavailable")
                    else:
                        _verify_artifact_hashes(result_dir, actual_relative_files(result_dir))
                        exc.add_note("Graph failure inventory: verified")
                except OSError as inspection_error:
                    exc.add_note(f"Graph failure inventory: unavailable: {inspection_error!r}")
                except Exception as inspection_error:
                    exc.add_note(f"Graph failure inventory: invalid: {inspection_error!r}")
        except Exception as inspection_error:
            exc.add_note(f"Graph status inspection failed; graph failure summary unavailable: {inspection_error!r}")
        raise
    return result_dir


def _repository_relative_config_path(config_path: str | Path) -> Path:
    """Return a repository-relative graph-scaling TOML path."""

    raw = Path(config_path)
    resolved = raw.resolve() if raw.is_absolute() else (REPO_ROOT / raw).resolve()
    try:
        relative = resolved.relative_to(REPO_ROOT.resolve())
    except ValueError as exc:
        raise ValueError("graph-scaling config_path must be inside the repository") from exc
    if relative.suffix != ".toml":
        raise ValueError("graph-scaling config_path must be a .toml file")
    return relative


def _launch_graph_scaling_worker(
        *,
        resolved_path: Path,
        result_dir: Path,
        resolved_sha256: str,
        source_config: str,
        timeout_seconds: float = DEFAULT_GRAPH_WORKER_TIMEOUT_SECONDS,
        ) -> None:
    """Launch one graph-scaling worker process.

    Args:
        resolved_path: Absolute resolved TOML path inside ``result_dir``.
        result_dir: Absolute output directory path.
        resolved_sha256: Expected SHA-256 digest for ``resolved_path``.
        source_config: Repository-relative source config path.

    Returns:
        None.
    """

    identity_root = REPO_ROOT / "temp" / "runner_identity"
    identity_root.mkdir(parents=True, exist_ok=True)
    relative = result_dir.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    key = hashlib.sha256(relative.encode("utf-8")).hexdigest()
    identity = identity_root / f"graph__{key}.json"
    _write_json(identity, {"result_dir": result_dir.resolve().relative_to(REPO_ROOT.resolve()).as_posix(),
                           "resolved_sha256": resolved_sha256, "source_config": source_config})
    try:
        run_bounded(
            [
                    sys.executable,
                    "-m",
                    "diagnostics.graph_scaling",
                    "_worker",
                    str(resolved_path),
                    str(result_dir),
                    ],
            role="graph scaling worker",
            cwd=REPO_ROOT,
            check=True,
            env=_child_env(),
            timeout_seconds=timeout_seconds,
            )
    finally:
        try:
            identity.unlink()
        except FileNotFoundError:
            pass


def _run_graph_scaling_worker(
        *,
        resolved_path: Path,
        result_dir: Path,
        expected_resolved_sha256: str,
        source_config: str,
        ) -> Path:
    """Run graph-scaling CUDA work inside a worker process.

    Args:
        resolved_path: Absolute resolved TOML path.
        result_dir: Absolute output directory path.
        expected_resolved_sha256: Digest computed by the parent process.
        source_config: Repository-relative source config path.

    Returns:
        Completed output directory path.
    """

    from cat.kernels.build import require_release_scientific_profile

    require_release_scientific_profile()
    if not resolved_path.is_absolute() or not result_dir.is_absolute():
        raise GraphScalingConfigError("worker paths must be absolute")
    if resolved_path != result_dir / "resolved.toml":
        raise GraphScalingConfigError("worker resolved.toml must be inside result_dir")
    if _sha256_file(resolved_path) != expected_resolved_sha256:
        raise GraphScalingConfigError("resolved.toml SHA-256 mismatch")
    config = load_graph_scaling_config(resolved_path)
    try:
        _require_cuda()
    except Exception as exc:
        try:
            if _path_is_file(result_dir / "summary.json"):
                exc.add_note("Graph existing summary comparison unavailable without a joined interval.")
        except Exception as reporting_error:
            exc.add_note(f"Graph summary inspection failed: {reporting_error!r}")
        _write_failed_status(
                config=config,
                result_dir=result_dir,
                exception=exc,
                failure_stage="setup",
                failed_section=None,
                source_config=source_config,
                )
        raise
    try:
        summary = _run_harness(config, result_dir)
    except Exception as exc:
        try:
            existing = _path_is_file(result_dir / "summary.json")
        except Exception as inspection_error:
            exc.add_note(f"Graph existing summary comparison unavailable: {inspection_error!r}")
        else:
            if not getattr(exc, "graph_join_succeeded", False):
                if existing:
                    exc.add_note("Graph existing summary comparison unavailable without a joined interval.")
            elif existing:
                _compare_graph_failure_summary(config, result_dir, exc)
            else:
                try:
                    write_json_atomic(result_dir / "summary.json", _graph_prefix_summary(config, result_dir, exc))
                except Exception as reporting_error:
                    exc.add_note(f"Graph prefix summary failed: {reporting_error!r}")
        _write_failed_status(
                config=config,
                result_dir=result_dir,
                exception=exc,
                failure_stage=getattr(exc, "graph_failure_stage", "training"),
                failed_section=None,
                source_config=source_config,
                )
        raise
    try:
        if _path_is_file(result_dir / "summary.json"):
            raise ExistingResultError("graph summary already exists before publication")
        identity = _graph_identity(config=config, result_dir=result_dir, source_config=source_config)
        prepared_identity = summary.get("prepared_identity")
        if prepared_identity is not None and identity["prepared_extension"] != prepared_identity:
            raise ExistingResultError("prepared graph extension changed during execution")
        write_json_atomic(result_dir / "summary.json", summary["summary"])
        _write_json(
                result_dir / "graph_identity.json",
                identity,
                )
        write_json_atomic(
                result_dir / "status.json",
                _status(
                        config,
                        state="completed",
                        result_dir=result_dir,
                        source_config=source_config,
                        ),
                )
        _write_artifact_hashes(result_dir)
    except Exception as exc:
        wall_seconds = summary.get("wall_seconds")
        if isinstance(wall_seconds, (int, float)):
            exc.graph_elapsed_seconds = wall_seconds
        exc.graph_failure_stage = "output"
        try:
            existing = _path_is_file(result_dir / "summary.json")
        except Exception as inspection_error:
            exc.add_note(f"Graph existing summary comparison unavailable: {inspection_error!r}")
        else:
            if existing:
                _compare_graph_failure_summary(config, result_dir, exc, expected=summary["summary"])
            else:
                try:
                    write_json_atomic(result_dir / "summary.json", _graph_prefix_summary(config, result_dir, exc))
                except Exception as reporting_error:
                    exc.add_note(f"Graph prefix summary failed: {reporting_error!r}")
        _write_failed_status(
                config=config,
                result_dir=result_dir,
                exception=exc,
                failure_stage="output",
                failed_section=None,
                source_config=source_config,
                )
        raise
    return result_dir


def _compare_graph_failure_summary(config: GraphScalingConfig, result_dir: Path, failure: BaseException,
                                   expected: Mapping[str, Any] | None = None) -> None:
    """Compare existing summary bytes only after acquiring validated prefix facts."""
    publication = expected is not None
    try:
        status, rows = _graph_failure_inputs(result_dir, config.algorithm)
        status = dict(status, state="failed", failure_stage=getattr(failure, "graph_failure_stage", "training"),
                      failed_section=None, exception_type=type(failure).__name__, exception_message=str(failure))
        if expected is None:
            expected = _graph_prefix_summary(config, result_dir, failure, rows=rows)
    except Exception as comparison_error:
        failure.add_note(f"Graph existing summary comparison unavailable: {comparison_error!r}")
        return
    try:
        summary_bytes = Path(_os_path(result_dir / "summary.json")).read_bytes()
    except Exception as inspection_error:
        failure.add_note(f"Graph existing summary comparison unavailable: {inspection_error!r}")
        return
    try:
        summary_text = summary_bytes.decode("utf-8")
        _verify_graph_failure_summary(result_dir=result_dir, config=config, failure_status=status,
                                      rows=rows, summary_text=summary_text)
        actual = json.loads(summary_text)
    except Exception as validation_error:
        failure.add_note(f"Graph existing summary invalid: {validation_error!r}")
        if publication:
            failure.add_note(f"Graph prefix summary failed: {validation_error!r}")
        return
    if not publication:
        actual = {**actual, "execution_checks": {
            key: value for key, value in actual["execution_checks"].items() if key != "cuda_available"
        }}
        expected = {**expected, "execution_checks": {
            key: value for key, value in expected["execution_checks"].items() if key != "cuda_available"
        }}
    outcome = "matching" if actual == expected else "conflicting"
    failure.add_note(f"Graph existing summary {outcome}.")
    if outcome == "conflicting" and expected.get("summary_scope") == "complete":
        failure.add_note("Graph prefix summary failed: existing summary differs from completed facts")


def _verify_graph_scaling_worker_result(
        *,
        result_dir: Path,
        expected_resolved_sha256: str,
        expected_source_config: str | None = None,
        expected_algorithm: str | None = None,
        ) -> None:
    """Validate the graph-scaling worker output contract.

    Args:
        result_dir: Output directory path.
        expected_resolved_sha256: Expected resolved TOML SHA-256 digest.

    Returns:
        None.
    """

    required = {
            "resolved.toml",
            "steps.jsonl",
            "summary.json",
            "status.json",
            "graph_identity.json",
            "artifact_hashes.json",
            }
    missing = sorted(name for name in required if not _path_is_file(result_dir / name))
    if missing:
        raise ExistingResultError(
                f"graph-scaling worker missed required artefact(s): {missing}"
                )
    if _sha256_file(result_dir / "resolved.toml") != expected_resolved_sha256:
        raise ExistingResultError("graph-scaling worker changed resolved.toml")
    status = json.loads(Path(_os_path(result_dir / "status.json")).read_text(encoding="utf-8"))
    summary = json.loads(Path(_os_path(result_dir / "summary.json")).read_text(encoding="utf-8"))
    checks = summary.get("execution_checks")
    identity = json.loads(Path(_os_path(result_dir / "graph_identity.json")).read_text(encoding="utf-8"))
    if set(status) != _GRAPH_STATUS_KEYS:
        raise ExistingResultError("graph-scaling worker wrote malformed status")
    for field in ("input_digest", "target_digest"):
        value = summary.get(field)
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ExistingResultError(f"graph summary {field} is invalid")
    if set(summary) != _GRAPH_SUMMARY_KEYS:
        raise ExistingResultError("graph-scaling worker wrote malformed summary")
    if not isinstance(checks, Mapping) or set(checks) != _GRAPH_CHECKS_KEYS:
        raise ExistingResultError("graph-scaling worker wrote malformed measurement checks")
    _validate_graph_checks(summary.get("checks"))
    if set(identity) != _GRAPH_IDENTITY_KEYS:
        raise ExistingResultError("graph-scaling worker wrote malformed graph identity")
    if status.get("state") != "completed":
        raise ExistingResultError("graph-scaling worker did not complete")
    _validate_graph_status_payload(status, expected_algorithm=expected_algorithm)
    if status["completed_global_step"] != int(summary["steps"]) - 1:
        raise ExistingResultError("completed graph status does not report the final confirmed prefix")
    _verify_graph_identity(
            result_dir=result_dir,
            identity=identity,
            expected_resolved_sha256=expected_resolved_sha256,
            expected_source_config=expected_source_config,
            expected_algorithm=expected_algorithm,
            )
    config = load_graph_scaling_config(result_dir / "resolved.toml")
    _validate_graph_summary_execution(summary, config.algorithm)
    if summary["steps"] != config.steps:
        raise ExistingResultError("graph summary does not match configured steps")
    selected_count = max(1, math.ceil(config.active_fraction * _EXPERT_COUNT))
    expected_summary = {
            "algorithm": config.algorithm,
            "batch_size": config.batch_size,
            "active_fraction": config.active_fraction,
            "selected_expert_count": selected_count,
            "expert_count": _EXPERT_COUNT,
            }
    for field, expected in expected_summary.items():
        if type(summary[field]) is not type(expected) or summary[field] != expected:
            raise ExistingResultError(f"graph summary {field} does not match configured value")
    if summary["summary_scope"] != "complete" or summary["completed_steps"] != config.steps:
        raise ExistingResultError("graph summary does not describe a complete trajectory")
    _verify_graph_wall(summary, config.steps, config.steps, "output")
    steps_bytes = Path(_os_path(result_dir / "steps.jsonl")).read_bytes()
    rows = _verify_graph_steps(result_dir / "steps.jsonl", expected_steps=config.steps,
                               expected_algorithm=config.algorithm, captured_bytes=steps_bytes)
    if summary["final_parameter_digest"] != rows[-1]["parameter_digest"]:
        raise ExistingResultError("graph final parameter digest does not match the last confirmed step")
    flop_check = summary["checks"]["flops"]
    expected_flops = sum(row["step_flops"] for row in rows)
    if (summary["calculated_flops"] != expected_flops
            or flop_check != {"state": "ok", "errors": []}):
        raise ExistingResultError("graph FLOP evidence does not match confirmed rows")
    schedule_digest = hashlib.sha256()
    for row in rows:
        if tuple(row["selected_experts"]) != _selected_experts(config.seed, row["step"], selected_count):
            raise ExistingResultError(f"graph selection does not match configured schedule at step {row['step']}")
        schedule_digest.update(json.dumps(row["selected_experts"]).encode("utf-8"))
        executed = selected_count if config.algorithm == "graph_closed" else _EXPERT_COUNT
        updated = _EXPERT_COUNT if config.algorithm == "full_backward" else selected_count
        ledger = _graph_flop_ledger(batch_size=config.batch_size, executed_experts=executed,
                                    updated_experts=updated)
        if (row["operation_flops"] != ledger.operation_flops or row["section_flops"] != ledger.section_flops
                or row["step_flops"] != ledger.step_flops
                or row["calculated_flops"] != ledger.step_flops):
            raise ExistingResultError("graph FLOP evidence does not match the executed graph")
    if summary["active_schedule_digest"] != schedule_digest.hexdigest():
        raise ExistingResultError("graph schedule digest does not match recorded selections")
    gpu_check = summary["checks"]["gpu_time"]
    failed_steps = {error["global_step"] for error in gpu_check["errors"]}
    missing_steps = {row["step"] for row in rows if row["cuda_complete_step_ms"] is None}
    if failed_steps != missing_steps:
        raise ExistingResultError("graph GPU timing errors do not match affected rows")
    if gpu_check["errors"] != [_graph_timing_error(row["step"], row["measurement_facts"]["gpu_time"])
                               for row in rows if row["cuda_complete_step_ms"] is None]:
        raise ExistingResultError("graph GPU timing errors do not match raw facts")
    totals = (summary["cuda_complete_step_ms_total"], summary["cuda_complete_step_ms_mean"])
    if missing_steps:
        if totals != (None, None):
            raise ExistingResultError("graph GPU timing totals must be null after a timing error")
    else:
        total = sum(row["cuda_complete_step_ms"] for row in rows)
        if (not all(_finite_nonnegative_graph_number(value) for value in totals)
                or not math.isclose(totals[0], total, rel_tol=1e-9, abs_tol=1e-9)
                or not math.isclose(totals[1], total / len(rows), rel_tol=1e-9, abs_tol=1e-9)):
            raise ExistingResultError("graph GPU timing totals do not match steps")
    if gpu_check["state"] != ("error" if gpu_check["errors"] else "ok"):
        raise ExistingResultError("graph GPU timing check state does not match errors")
    _verify_artifact_hashes(result_dir, required, steps_bytes=steps_bytes)


def _verify_graph_failure_output(*, result_dir: Path, config: GraphScalingConfig) -> None:
    """Validate available failed-run evidence without admitting it for reuse."""
    _verify_graph_failure_summary(result_dir=result_dir, config=config)
    if _path_is_file(result_dir / "artifact_hashes.json"):
        _verify_artifact_hashes(result_dir, actual_relative_files(result_dir))


def _verify_graph_failure_summary(*, result_dir: Path, config: GraphScalingConfig,
                                  failure_status: Mapping[str, Any] | None = None,
                                  rows: list[dict[str, Any]] | None = None,
                                  summary_text: str | None = None) -> None:
    """Validate confirmed failure facts independently of the artifact inventory."""
    if rows is None:
        actual_status, rows = _graph_failure_inputs(result_dir, config.algorithm)
    else:
        actual_status = None
    status = failure_status if failure_status is not None else actual_status
    _validate_graph_status_payload(status, expected_algorithm=config.algorithm)
    if status["state"] != "failed":
        raise ExistingResultError("graph failure output requires failed status")
    if summary_text is None:
        summary_path = result_dir / "summary.json"
        if not _path_is_file(summary_path):
            raise ExistingResultError("graph failure output lacks prefix summary evidence")
        summary_text = Path(_os_path(summary_path)).read_text(encoding="utf-8")
    summary = json.loads(summary_text)
    if not isinstance(summary, Mapping) or set(summary) != _GRAPH_SUMMARY_KEYS:
        raise ExistingResultError("graph failure summary has wrong schema")
    if (summary["completed_steps"] != len(rows) or summary["steps"] != config.steps
            or summary["algorithm"] != config.algorithm or summary["batch_size"] != config.batch_size
            or summary["active_fraction"] != config.active_fraction or len(rows) > config.steps):
        raise ExistingResultError("graph failure summary does not match confirmed prefix")
    selected_count = max(1, math.ceil(config.active_fraction * _EXPERT_COUNT))
    if (summary["format_version"] != "cat_graph_scaling_summary_v1"
            or summary["selected_expert_count"] != selected_count or summary["expert_count"] != _EXPERT_COUNT):
        raise ExistingResultError("graph failure summary does not match configured graph")
    if not isinstance(summary["execution_checks"], Mapping) or set(summary["execution_checks"]) != _GRAPH_CHECKS_KEYS:
        raise ExistingResultError("graph failure execution checks are malformed")
    if summary["summary_scope"] == "confirmed_prefix":
        if any(summary[name] is not None for name in ("input_digest", "target_digest",
                                                       "active_schedule_digest", "final_parameter_digest")):
            raise ExistingResultError("graph prefix summary contains unsupported digests")
    elif summary["summary_scope"] == "complete":
        if len(rows) != config.steps or status["failure_stage"] != "output":
            raise ExistingResultError("graph complete summary does not match failed output")
        for name in ("input_digest", "target_digest", "active_schedule_digest", "final_parameter_digest"):
            value = summary[name]
            if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ExistingResultError("graph complete summary digest is invalid")
        if summary["final_parameter_digest"] != rows[-1]["parameter_digest"]:
            raise ExistingResultError("graph final parameter digest does not match the last confirmed step")
        schedule = hashlib.sha256()
        for row in rows:
            schedule.update(json.dumps(row["selected_experts"]).encode("utf-8"))
        if summary["active_schedule_digest"] != schedule.hexdigest():
            raise ExistingResultError("graph failure schedule digest does not match rows")
    else:
        raise ExistingResultError("graph failure summary scope is invalid")
    _validate_graph_checks(summary["checks"])
    _validate_graph_summary_execution(summary, config.algorithm)
    checks = summary["checks"]
    for name in ("quality", "memory", "resources"):
        if checks[name] != {"state": "not_applicable", "errors": []}:
            raise ExistingResultError(f"graph failure {name} check must be not applicable")
    _verify_graph_wall(summary, len(rows), config.steps, status["failure_stage"])
    gpu_errors = [_graph_timing_error(row["step"], row["measurement_facts"]["gpu_time"])
                  for row in rows if row["cuda_complete_step_ms"] is None]
    if not rows:
        gpu_errors = [_graph_empty_prefix_error("gpu_time")]
    if checks["gpu_time"] != {"state": "error" if gpu_errors else "ok", "errors": gpu_errors}:
        raise ExistingResultError("graph prefix GPU errors do not match raw facts")
    expected_flops = sum(row["step_flops"] for row in rows) if rows else None
    expected_flop_check = ({"state": "ok", "errors": []} if rows
                           else {"state": "error", "errors": [_graph_empty_prefix_error("flops")]})
    if checks["flops"] != expected_flop_check or summary["calculated_flops"] != expected_flops:
        raise ExistingResultError("graph prefix FLOP evidence does not match rows")
    times = [row["cuda_complete_step_ms"] for row in rows if row["cuda_complete_step_ms"] is not None]
    totals = (summary["cuda_complete_step_ms_total"], summary["cuda_complete_step_ms_mean"])
    if gpu_errors:
        if totals != (None, None):
            raise ExistingResultError("graph prefix GPU totals must be null")
    elif totals != (sum(times), sum(times) / len(times)):
        raise ExistingResultError("graph prefix GPU totals do not match rows")
    for row in rows:
        if tuple(row["selected_experts"]) != _selected_experts(config.seed, row["step"], selected_count):
            raise ExistingResultError("graph prefix selection does not match configured schedule")
        count = len(row["selected_experts"])
        executed = count if config.algorithm == "graph_closed" else _EXPERT_COUNT
        updated = _EXPERT_COUNT if config.algorithm == "full_backward" else count
        ledger = _graph_flop_ledger(batch_size=config.batch_size, executed_experts=executed, updated_experts=updated)
        if row["operation_flops"] != ledger.operation_flops or row["section_flops"] != ledger.section_flops:
            raise ExistingResultError("graph prefix FLOP evidence does not match executed graph")
def _confirmed_graph_step_prefix(path: Path, expected_algorithm: str | None = None) -> int:
    """Return the last contiguous integer step in a possibly incomplete JSONL file."""

    confirmed = -1
    if not _path_is_file(path):
        return confirmed
    with open(_os_path(path), "rb") as stream:
        for line in stream:
            try:
                row = json.loads(line.decode("utf-8"))
                _validate_graph_row(row, confirmed + 1, expected_algorithm)
            except (UnicodeDecodeError, json.JSONDecodeError, ExistingResultError):
                break
            confirmed += 1
    return confirmed


def _validate_graph_row(row: Any, expected_step: int, expected_algorithm: str | None = None) -> None:
    """Validate one complete graph row and its contiguous step number."""

    if isinstance(row, Mapping) and "section_gpu_ms" not in row:
        raise ExistingResultError("graph steps section_gpu_ms must be a mapping")
    if not isinstance(row, Mapping) or set(row) != _GRAPH_STEP_KEYS:
        raise ExistingResultError("graph steps row has wrong schema keys")
    if type(row["step"]) is not int or row["step"] != expected_step:
        raise ExistingResultError("graph steps step values must be contiguous integers from zero")
    if not isinstance(row["algorithm"], str) or row["algorithm"] not in _ALGORITHMS:
        raise ExistingResultError("graph steps algorithm is invalid")
    if expected_algorithm is not None and row["algorithm"] != expected_algorithm:
        raise ExistingResultError("graph steps algorithm does not match configured algorithm")
    selected = row["selected_experts"]
    if (not isinstance(selected, list) or not selected
            or any(type(value) is not int or not 0 <= value < _EXPERT_COUNT for value in selected)
            or selected != sorted(set(selected))
            or type(row["selected_expert_count"]) is not int
            or row["selected_expert_count"] != len(selected)):
        raise ExistingResultError("graph steps selected experts are invalid")
    for key in ("loss",):
        value = row[key]
        if not _finite_nonnegative_graph_number(value):
            raise ExistingResultError(f"graph steps {key} must be finite and non-negative")
    for key in ("before_mask_digest", "parameter_digest"):
        value = row[key]
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ExistingResultError(f"graph steps {key} is invalid")
    for key in ("operation_flops", "section_flops", "section_gpu_ms"):
        if not isinstance(row[key], Mapping):
            raise ExistingResultError(f"graph steps {key} must be a mapping")
    if set(row["section_flops"]) != set(GRAPH_SCALING_SECTION_IDS):
        raise ExistingResultError("graph steps section_flops has wrong keys")
    if set(row["section_gpu_ms"]) != set(GRAPH_SCALING_SECTION_IDS):
        raise ExistingResultError("graph steps section_gpu_ms has wrong keys")
    for key in ("operation_flops", "section_flops"):
        values = row[key]
        if not values or any(not isinstance(name, str) or not name
                             or (value is not None and (type(value) is not int or value < 0))
                             for name, value in values.items()):
            raise ExistingResultError(f"graph steps {key} has invalid values")
    operations = row["operation_flops"]
    sections = row["section_flops"]
    if (type(row["step_flops"]) is not int or row["step_flops"] < 0
            or type(row["calculated_flops"]) is not int
            or any(value is None for value in operations.values())
            or any(value is None for value in sections.values())
            or sum(operations.values()) != row["step_flops"]
            or sum(sections.values()) != row["step_flops"]
            or row["calculated_flops"] != row["step_flops"]):
        raise ExistingResultError("graph steps FLOPs do not reconcile")
    complete = row["cuda_complete_step_ms"]
    sections = row["section_gpu_ms"].values()
    facts = row["measurement_facts"]
    if not isinstance(facts, Mapping) or set(facts) != {"gpu_time", "flops"}:
        raise ExistingResultError("graph measurement facts have wrong schema")
    if facts["flops"] is not None:
        raise ExistingResultError("graph FLOP facts do not match row")
    raw = facts["gpu_time"]
    raw_keys = {"cuda_complete_step_ms", *(f"section_gpu_ms.{name}" for name in GRAPH_SCALING_SECTION_IDS)}
    if (not isinstance(raw, Mapping) or set(raw) != raw_keys
            or any(not _finite_nonnegative_graph_number(value)
                   and not (type(value) in {int, float} and math.isfinite(value))
                   and not (isinstance(value, str) and value) for value in raw.values())):
        raise ExistingResultError("graph GPU timing facts are malformed")
    if complete is None and all(value is None for value in sections):
        raw_complete = raw["cuda_complete_step_ms"]
        raw_sections = [raw[f"section_gpu_ms.{name}"] for name in GRAPH_SCALING_SECTION_IDS]
        if (all(_finite_nonnegative_graph_number(value) for value in (raw_complete, *raw_sections))
                and abs(raw_complete - sum(raw_sections)) <= max(0.005, 0.01 * raw_complete)):
            raise ExistingResultError("graph GPU timing facts do not explain null values")
        return
    if not _finite_nonnegative_graph_number(complete):
        raise ExistingResultError("graph steps cuda_complete_step_ms must be finite and non-negative")
    if not all(_finite_nonnegative_graph_number(value) for value in sections):
        raise ExistingResultError("graph steps section_gpu_ms must be finite and non-negative")
    if abs(complete - sum(sections)) > max(0.005, 0.01 * complete):
        raise ExistingResultError("graph steps GPU timings do not reconcile")
    expected_raw = {"cuda_complete_step_ms": complete,
                    **{f"section_gpu_ms.{name}": row["section_gpu_ms"][name] for name in GRAPH_SCALING_SECTION_IDS}}
    if raw != expected_raw:
        raise ExistingResultError("graph GPU timing facts do not match row")


def _validate_graph_checks(checks: Any) -> None:
    """Validate independent measurement checks and their error records."""
    names = {"quality", "wall_time", "gpu_time", "flops", "memory", "resources"}
    fields = {"code", "global_step", "field", "expected", "observed", "message"}
    if not isinstance(checks, Mapping) or set(checks) != names:
        raise ExistingResultError("graph summary checks have wrong keys")
    for check in checks.values():
        if (not isinstance(check, Mapping) or set(check) != {"state", "errors"}
                or check["state"] not in {"ok", "error", "not_applicable"}
                or not isinstance(check["errors"], list)
                or bool(check["errors"]) != (check["state"] == "error")
                or any(not isinstance(error, Mapping) or set(error) != fields
                       or type(error["global_step"]) is not int or error["global_step"] < 0
                       or any(not isinstance(error[key], str) or not error[key]
                              for key in ("code", "field", "message"))
                       for error in check["errors"])):
            raise ExistingResultError("graph summary check is malformed")


def _validate_graph_summary_execution(summary: Mapping[str, Any], algorithm: str) -> None:
    """Validate graph execution claims and inapplicable measurement categories."""
    if summary["format_version"] != "cat_graph_scaling_summary_v1":
        raise ExistingResultError("graph summary format is invalid")
    checks = summary["execution_checks"]
    expected = {
            "format_version": "cat_graph_scaling_checks_v1",
            "cuda_required": True,
            "device": "cuda",
            "uses_ordinary_training": False,
            "uses_cat_estimator_state": False,
            "mask_after_backward_is_negative_control": algorithm == "mask_after_backward",
            "flops_follow_selected_experts": algorithm == "graph_closed",
            "dense_forward_backward_flops": algorithm in {"full_backward", "mask_after_backward"},
            }
    for field, value in expected.items():
        if type(checks[field]) is not type(value) or checks[field] != value:
            raise ExistingResultError(f"graph execution check {field} is invalid")
    if type(checks["cuda_available"]) is not bool:
        raise ExistingResultError("graph execution check cuda_available is invalid")
    for name in ("quality", "memory", "resources"):
        if summary["checks"][name] != {"state": "not_applicable", "errors": []}:
            raise ExistingResultError(f"graph summary {name} check must be not applicable")


def _graph_flop_error(step: int) -> dict[str, Any]:
    """Describe the unknown exact-GELU cost for one confirmed step."""
    return {
            "code": "exact_gelu_flops_undefined",
            "global_step": step,
            "field": "operation_flops.gelu_forward, operation_flops.gelu_backward",
            "expected": "defined exact-GELU primitive FLOP convention",
            "observed": {"forward": None, "backward": None},
            "message": "Exact GELU FLOPs are undefined; forward and backward totals are unavailable.",
            }


def _graph_timing_error(step: int, raw: Mapping[str, Any]) -> dict[str, Any]:
    """Describe invalid or non-reconciling raw CUDA event readings."""
    return {
            "code": "graph_gpu_time_invalid",
            "global_step": step,
            "field": "cuda_complete_step_ms and section_gpu_ms",
            "expected": "finite non-negative times reconciled within max(0.005 ms, 1% of complete)",
            "observed": dict(raw),
            "message": "Graph GPU timing could not be collected or reconciled.",
            }


def _finite_nonnegative_graph_number(value: Any) -> bool:
    """Check a graph measurement can be represented as a finite non-negative float."""
    if type(value) not in {int, float}:
        return False
    try:
        return math.isfinite(value) and value >= 0
    except OverflowError:
        return False


def _valid_graph_wall_observation(value: Any) -> bool:
    """Accept absent, finite numeric or encoded non-finite wall observations."""
    if value is None or value in ("nan", "inf", "-inf"):
        return True
    if type(value) not in {int, float}:
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _graph_empty_prefix_error(measurement: str) -> dict[str, Any]:
    """Describe unavailable GPU or FLOP evidence for an empty prefix."""
    gpu = measurement == "gpu_time"
    return {"code": "graph_gpu_time_no_confirmed_steps" if gpu else "graph_flops_no_confirmed_steps",
            "global_step": 0, "field": "cuda_complete_step_ms" if gpu else "calculated_flops",
            "expected": "at least one confirmed step", "observed": 0,
            "message": "No confirmed step GPU timing is available." if gpu else
                       "No confirmed step FLOP evidence is available."}


def _graph_wall_result(elapsed: Any, completed: int, steps: int, stage: str) -> tuple[Any, dict[str, Any]]:
    """Build the wall measurement from a joined observation and confirmed boundary."""
    if type(elapsed) is float and not math.isfinite(elapsed):
        elapsed = "nan" if math.isnan(elapsed) else "inf" if elapsed > 0 else "-inf"
    if not _valid_graph_wall_observation(elapsed):
        raise ExistingResultError("graph wall observation is invalid")
    if completed == steps and _finite_nonnegative_graph_number(elapsed):
        return elapsed, {"state": "ok", "errors": []}
    if completed == steps and elapsed is not None:
        error = {"code": "graph_wall_time_invalid", "global_step": steps - 1,
                 "field": "wall_time_seconds", "expected": "finite non-negative elapsed seconds",
                 "observed": elapsed, "message": "Graph wall time is invalid."}
    else:
        message = ("Elapsed interval was unavailable." if elapsed is None else
                   "The joined interval covers more work than the persisted prefix." if stage == "output" else
                   "Elapsed time includes an incomplete step.")
        error = {"code": "prefix_wall_time_unavailable", "global_step": completed,
                 "field": "wall_time_seconds", "expected": "complete successful trajectory",
                 "observed": elapsed, "message": message}
    return None, {"state": "error", "errors": [error]}


def _verify_graph_wall(summary: Mapping[str, Any], completed: int, steps: int, stage: str) -> None:
    """Check that the wall result matches its recorded raw observation."""
    check = summary["checks"]["wall_time"]
    if check["state"] == "ok":
        observed = summary["wall_time_seconds"]
    elif check["state"] == "error" and len(check["errors"]) == 1:
        observed = check["errors"][0]["observed"]
    else:
        raise ExistingResultError("graph wall time check is invalid")
    if not _valid_graph_wall_observation(observed):
        raise ExistingResultError("graph wall time check is invalid")
    total, expected = _graph_wall_result(observed, completed, steps, stage)
    if summary["wall_time_seconds"] != total or check != expected:
        raise ExistingResultError("graph wall time check is invalid")


def _persist_graph_step(stream: TextIO, result_dir: Path, row: Mapping[str, Any], expected_algorithm: str) -> None:
    """Flush a validated step and atomically advance its running status."""

    status_path = result_dir / "status.json"
    status = json.loads(Path(_os_path(status_path)).read_text(encoding="utf-8"))
    if not isinstance(status, Mapping):
        raise ExistingResultError("graph-scaling status must be an object")
    _validate_graph_status_payload(status, expected_algorithm=expected_algorithm)
    if status["state"] != "running":
        raise ExistingResultError("graph step persistence requires running status")
    _committed_graph_prefix(result_dir, expected_algorithm)
    _validate_graph_row(row, status["completed_global_step"] + 1, expected_algorithm)
    line = json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    if stream.write(line) != len(line):
        raise OSError("graph step write was incomplete")
    stream.flush()
    os.fsync(stream.fileno())
    status["completed_global_step"] = row["step"]
    try:
        write_json_atomic(status_path, status)
    except Exception as exc:
        try:
            _committed_graph_prefix(result_dir, expected_algorithm)
        except Exception as inconsistency:
            exc.add_note(f"Graph committed prefix validation failed: {inconsistency!r}")
        raise


def _committed_graph_prefix(result_dir: Path, expected_algorithm: str) -> int:
    """Read the status boundary and validate exactly its committed rows."""
    previous = json.loads(Path(_os_path(result_dir / "status.json")).read_text(encoding="utf-8"))
    if not isinstance(previous, Mapping):
        raise ExistingResultError("graph-scaling status must be an object")
    _validate_graph_status_payload(previous, expected_algorithm=expected_algorithm)
    confirmed = previous["completed_global_step"]
    if type(confirmed) is not int or confirmed < -1:
        raise ExistingResultError("graph committed status boundary is invalid")
    if confirmed >= 0:
        try:
            with open(_os_path(result_dir / "steps.jsonl"), "rb") as stream:
                for step in range(confirmed + 1):
                    line = stream.readline()
                    if not line.endswith(b"\n"):
                        raise ExistingResultError("graph committed row is missing or incomplete")
                    _validate_graph_row(json.loads(line), step, expected_algorithm)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ExistingResultError) as exc:
            raise ExistingResultError(f"graph committed prefix is inconsistent: {exc}") from exc
    return confirmed


def _graph_failure_inputs(result_dir: Path, algorithm: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Capture and validate the actual status and its confirmed rows once."""
    status = _graph_failure_status(result_dir, algorithm)
    return status, _graph_failure_rows(result_dir, algorithm, status)


def _graph_failure_status(result_dir: Path, algorithm: str) -> dict[str, Any]:
    """Capture and validate the persisted graph status."""
    status = json.loads(Path(_os_path(result_dir / "status.json")).read_text(encoding="utf-8"))
    if not isinstance(status, dict):
        raise ExistingResultError("graph-scaling status must be an object")
    _validate_graph_status_payload(status, expected_algorithm=algorithm)
    return status


def _graph_failure_rows(result_dir: Path, algorithm: str, status: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Read and validate exactly the rows confirmed by the captured status."""
    boundary = status["completed_global_step"]
    rows = []
    if boundary >= 0:
        with open(_os_path(result_dir / "steps.jsonl"), "rb") as stream:
            for step in range(boundary + 1):
                line = stream.readline()
                if not line.endswith(b"\n"):
                    raise ExistingResultError("graph committed row is missing or incomplete")
                row = json.loads(line)
                _validate_graph_row(row, step, algorithm)
                rows.append(row)
    return rows


def _read_committed_graph_rows(result_dir: Path, algorithm: str) -> list[dict[str, Any]]:
    """Read exactly the status-confirmed rows and ignore any uncommitted suffix."""
    _, rows = _graph_failure_inputs(result_dir, algorithm)
    return rows


def _graph_prefix_summary(config: GraphScalingConfig, result_dir: Path, failure: BaseException,
                          rows: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Describe only confirmed rows after a handled trajectory failure."""
    if rows is None:
        rows = _read_committed_graph_rows(result_dir, config.algorithm)
    timing_errors = [_graph_timing_error(row["step"], row["measurement_facts"]["gpu_time"])
                     for row in rows if row["cuda_complete_step_ms"] is None]
    if not rows:
        timing_errors = [_graph_empty_prefix_error("gpu_time")]
    times = [row["cuda_complete_step_ms"] for row in rows if row["cuda_complete_step_ms"] is not None]
    elapsed = getattr(failure, "graph_elapsed_seconds", None)
    wall_total, wall_check = _graph_wall_result(elapsed, len(rows), config.steps,
                                                getattr(failure, "graph_failure_stage", "training"))
    return {
            "format_version": "cat_graph_scaling_summary_v1", "algorithm": config.algorithm,
            "steps": config.steps, "batch_size": config.batch_size, "active_fraction": config.active_fraction,
            "selected_expert_count": max(1, math.ceil(config.active_fraction * _EXPERT_COUNT)),
            "expert_count": _EXPERT_COUNT, "summary_scope": "confirmed_prefix", "completed_steps": len(rows),
            "wall_time_seconds": wall_total,
            "cuda_complete_step_ms_total": sum(times) if not timing_errors else None,
            "cuda_complete_step_ms_mean": sum(times) / len(times) if not timing_errors else None,
            "calculated_flops": (sum(row["step_flops"] for row in rows) if rows else None),
            "input_digest": None, "target_digest": None,
            "active_schedule_digest": None, "final_parameter_digest": None,
            "checks": {
                    "quality": {"state": "not_applicable", "errors": []},
                    "wall_time": wall_check,
                    "gpu_time": {"state": "error" if timing_errors else "ok", "errors": timing_errors},
                    "flops": ({"state": "ok", "errors": []} if rows
                               else {"state": "error", "errors": [_graph_empty_prefix_error("flops")]}),
                    "memory": {"state": "not_applicable", "errors": []},
                    "resources": {"state": "not_applicable", "errors": []},
                    },
            "execution_checks": {
                    "format_version": "cat_graph_scaling_checks_v1", "cuda_required": True,
                    "cuda_available": bool(torch.cuda.is_available()), "device": "cuda",
                    "uses_ordinary_training": False, "uses_cat_estimator_state": False,
                    "mask_after_backward_is_negative_control": config.algorithm == "mask_after_backward",
                    "flops_follow_selected_experts": config.algorithm == "graph_closed",
                    "dense_forward_backward_flops": config.algorithm in {"full_backward", "mask_after_backward"},
                    },
            }


def _verify_graph_steps(path: Path, *, expected_steps: int | None = None, expected_algorithm: str | None = None,
                        captured_bytes: bytes | None = None) -> list[dict[str, Any]]:
    """Validate row-level graph section timing evidence.

    Args:
        path: Graph ``steps.jsonl`` path.

    Returns:
        Validated rows.
    """

    if captured_bytes is None:
        captured_bytes = Path(_os_path(path)).read_bytes()
    rows = []
    for line in captured_bytes.decode("utf-8").splitlines():
        row = json.loads(line)
        _validate_graph_row(row, len(rows), expected_algorithm)
        rows.append(row)
    if expected_steps is not None and len(rows) != expected_steps:
        raise ExistingResultError("graph steps row count does not match configured steps")
    return rows


def _validate_graph_status_payload(
        payload: Mapping[str, Any],
        *,
        expected_algorithm: str | None,
        ) -> None:
    """Validate one compact graph-scaling status payload.

    Args:
        payload: Parsed status JSON mapping.
        expected_algorithm: Optional expected graph algorithm.

    Returns:
        None.
    """

    valid_failure_stages = set(FailureStage.__args__)  # type: ignore[attr-defined]
    state = payload.get("state")
    if set(payload) != _GRAPH_STATUS_KEYS:
        raise ExistingResultError("graph-scaling status has the wrong schema keys")
    if payload.get("format") != "cat_status":
        raise ExistingResultError("graph-scaling status has unsupported format")
    if not isinstance(state, str) or state not in {"running", "completed", "failed", "interrupted"}:
        raise ExistingResultError("graph-scaling status has invalid state")
    if type(payload.get("completed_global_step")) is not int or payload["completed_global_step"] < -1:
        raise ExistingResultError("graph completed_global_step must be an integer >= -1")
    failure_fields = ("failure_stage", "failed_section", "exception_type", "exception_message")
    if state == "running":
        for name in failure_fields:
            if payload[name] is not None:
                raise ExistingResultError("running graph status fields must be null")
        return
    if state == "completed":
        for name in failure_fields:
            if payload[name] is not None:
                raise ExistingResultError("completed graph status failure fields must be null")
    else:
        if not isinstance(payload["failure_stage"], str) or payload["failure_stage"] not in valid_failure_stages:
            raise ExistingResultError("failed or interrupted graph status requires valid failure_stage")
        section = payload["failed_section"]
        if section is not None and (not isinstance(section, str) or section not in GRAPH_SCALING_SECTION_IDS
                                    or payload["failure_stage"] != "training"):
            raise ExistingResultError("graph failed_section is invalid")
        for name in ("exception_type", "exception_message"):
            if payload[name] is not None and not isinstance(payload[name], str):
                raise ExistingResultError(f"graph status {name} must be a string or null")


def _verify_graph_identity(
        *,
        result_dir: Path,
        identity: Mapping[str, Any],
        expected_resolved_sha256: str,
        expected_source_config: str | None,
        expected_algorithm: str | None,
        ) -> None:
    """Validate graph identity against the resolved TOML and current runtime.

    Args:
        result_dir: Output directory containing ``resolved.toml``.
        identity: Parsed ``graph_identity.json`` mapping.
        expected_resolved_sha256: Expected resolved TOML digest.
        expected_source_config: Optional expected source config path.
        expected_algorithm: Optional expected graph algorithm.

    Returns:
        None.
    """

    if identity.get("format_version") != "cat_graph_identity_v1":
        raise ExistingResultError("graph identity has unsupported format")
    if identity.get("resolved_toml_sha256") != expected_resolved_sha256:
        raise ExistingResultError("graph identity resolved TOML mismatch")
    if expected_source_config is not None and identity.get("source_config") != expected_source_config:
        raise ExistingResultError("graph identity source config mismatch")
    if expected_algorithm is not None and identity.get("algorithm") != expected_algorithm:
        raise ExistingResultError("graph identity algorithm mismatch")
    config = load_graph_scaling_config(result_dir / "resolved.toml")
    expected = _graph_identity(
            config=config,
            result_dir=result_dir,
            source_config=expected_source_config or str(identity["source_config"]),
            )
    if dict(identity) != expected:
        raise ExistingResultError("graph identity does not match current execution identity")


def _verify_artifact_hashes(result_dir: Path, required: set[str], *, steps_bytes: bytes | None = None) -> None:
    """Verify the graph result flat artifact inventory exactly."""

    payload = json.loads(Path(_os_path(result_dir / "artifact_hashes.json")).read_text(encoding="utf-8"))
    artifacts = payload.get("artifacts")
    if not isinstance(artifacts, list):
        raise ExistingResultError("graph-scaling artifact hashes must list artifacts")
    expected_paths = required - {"artifact_hashes.json"}
    file_paths = actual_relative_files(result_dir)
    unlisted_paths = sorted(file_paths - expected_paths - {"artifact_hashes.json"})
    if unlisted_paths:
        raise ExistingResultError(
                f"graph-scaling result contains unlisted file(s): {unlisted_paths}"
                )
    actual_paths = set()
    for item in artifacts:
        if not isinstance(item, Mapping):
            raise ExistingResultError("graph-scaling artifact hash row must be an object")
        path = item.get("path")
        if not isinstance(path, str):
            raise ExistingResultError("graph-scaling artifact hash path must be a string")
        if path in actual_paths:
            raise ExistingResultError("graph-scaling artifact hash contains duplicate path")
        actual_paths.add(path)
        file_path = result_dir / path
        if not _path_is_file(file_path):
            raise ExistingResultError("graph-scaling artifact hash names a missing file")
        length = len(steps_bytes) if path == "steps.jsonl" and steps_bytes is not None else os.stat(_os_path(file_path)).st_size
        if item.get("byte_length") != length:
            raise ExistingResultError("graph-scaling artifact byte length mismatch")
        digest = hashlib.sha256(steps_bytes).hexdigest() if path == "steps.jsonl" and steps_bytes is not None else _sha256_file(file_path)
        if item.get("sha256") != digest:
            raise ExistingResultError("graph-scaling artifact digest mismatch")
    if actual_paths != expected_paths:
        raise ExistingResultError("graph-scaling artifact hash inventory mismatch")


def load_graph_scaling_config(config_path: str | Path) -> GraphScalingConfig:
    """Load and validate one closed graph-scaling TOML.

    Args:
        config_path: Source TOML path.

    Returns:
        Validated graph-scaling config.
    """

    path = Path(config_path)
    raw = tomllib.loads(Path(_os_path(path)).read_text(encoding="utf-8"))
    return validate_graph_scaling_config(raw, source_config=path)


def validate_graph_scaling_config(
        document: Mapping[str, Any],
        *,
        source_config: str | Path,
        ) -> GraphScalingConfig:
    """Validate one parsed closed graph-scaling TOML.

    Args:
        document: Resolved TOML mapping after parent config merge.
        source_config: Source TOML path for provenance and errors.

    Returns:
        Validated graph-scaling config.

    Assumptions:
        The document is a closed diagnostic root.

    Operations:
        Reject unknown keys and validate graph-scaling constants.

    Use case:
        Shared parser admission uses the same validator after resolving extends.
    """

    path = Path(source_config)
    raw = dict(document)
    if not isinstance(raw, Mapping):
        raise GraphScalingConfigError("graph-scaling config must be a TOML table")
    _require_exact_keys(raw, _ROOT_KEYS, "root")
    experiment = _require_table(raw, "experiment", "root")
    diagnostic = _require_table(raw, "diagnostic", "root")
    graph = _require_table(raw, "graph_scaling", "root")
    _require_exact_keys(experiment, _EXPERIMENT_KEYS, "experiment", optional={"name"})
    _require_exact_keys(diagnostic, _DIAGNOSTIC_KEYS, "diagnostic")
    _require_exact_keys(graph, _GRAPH_KEYS, "graph_scaling")
    if diagnostic["kind"] != "graph_scaling":
        raise GraphScalingConfigError("diagnostic.kind must be 'graph_scaling'")
    if experiment["device"] != "cuda":
        raise GraphScalingConfigError("experiment.device must be 'cuda'")
    seed = _require_uint64(experiment["seed"], "experiment.seed")
    name = experiment.get("name")
    if name is not None and not isinstance(name, str):
        raise GraphScalingConfigError("experiment.name must be a string")
    algorithm = graph["algorithm"]
    if algorithm not in _ALGORITHMS:
        raise GraphScalingConfigError(f"unsupported graph_scaling.algorithm: {algorithm!r}")
    active_fraction = _require_number(graph["active_fraction"], "graph_scaling.active_fraction")
    if not 0.0 < active_fraction <= 1.0:
        raise GraphScalingConfigError("graph_scaling.active_fraction must be in (0, 1]")
    if active_fraction not in (0.0625, 0.125, 0.25, 0.5, 1.0):
        raise GraphScalingConfigError(
                f"graph_scaling.active_fraction must be one of 0.0625, 0.125, 0.25, 0.5, 1.0; got {active_fraction}"
                )
    steps = _require_positive_int(graph["steps"], "graph_scaling.steps")
    batch_size = _require_positive_int(graph["batch_size"], "graph_scaling.batch_size")
    if _is_active_graph_protocol_path(path):
        if steps != 2048:
            raise GraphScalingConfigError("active graph-closed protocol configs require graph_scaling.steps = 2048")
        if batch_size != 256:
            raise GraphScalingConfigError("active graph-closed protocol configs require graph_scaling.batch_size = 256")
    return GraphScalingConfig(
            source_config=path,
            raw=raw,
            seed=seed,
            device="cuda",
            name=name,
            algorithm=algorithm,
            active_fraction=active_fraction,
            steps=steps,
            batch_size=batch_size,
            )


def _is_active_graph_protocol_path(path: Path) -> bool:
    """Return true for committed active graph-scaling diagnostic TOMLs."""

    protocol_root = (REPO_ROOT / "configs/diagnostics/graph_scaling").resolve()
    return path.resolve().is_relative_to(protocol_root)


def full_backward_step(
        model: _SixteenExpertModel,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        selected_experts: tuple[int, ...],
        ) -> StepResult:
    """Execute the full graph and update every expert.

    Args:
        model: CUDA expert model.
        inputs: CUDA FP32 input tensor.
        targets: CUDA FP32 target tensor.
        selected_experts: Selected experts. Recorded for parity.

    Returns:
        Step result with dense calculated FLOPs.
    """

    selected = _normalise_selected(selected_experts)
    return _dense_step(
            model,
            inputs,
            targets,
            update_experts=tuple(range(_EXPERT_COUNT)),
            selected_experts=selected,
            )


def mask_after_backward_step(
        model: _SixteenExpertModel,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        selected_experts: tuple[int, ...],
        ) -> StepResult:
    """Execute the full graph, then update only selected experts.

    Args:
        model: CUDA expert model.
        inputs: CUDA FP32 input tensor.
        targets: CUDA FP32 target tensor.
        selected_experts: Non-empty selected expert ids.

    Returns:
        Step result with dense forward and backward FLOPs.
    """

    selected = _normalise_selected(selected_experts)
    return _dense_step(
            model,
            inputs,
            targets,
            update_experts=selected,
            selected_experts=selected,
            )


def graph_closed_step(
        model: _SixteenExpertModel,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        selected_experts: tuple[int, ...],
        ) -> StepResult:
    """Execute and update only selected graph components.

    Args:
        model: CUDA expert model.
        inputs: CUDA FP32 input tensor.
        targets: CUDA FP32 target tensor.
        selected_experts: Non-empty selected expert ids.

    Returns:
        Step result with selected-expert calculated FLOPs.
    """

    selected = _normalise_selected(selected_experts)
    return _selected_step(model, inputs, targets, selected)


def _run_harness(config: GraphScalingConfig, result_dir: Path) -> dict[str, Any]:
    """Run the shared outer graph-scaling harness.

    Args:
        config: Validated graph-scaling config.
        result_dir: Existing result directory.

    Returns:
        Summary and measurement checks.
    """

    lifecycle: dict[str, Any] = {"stage": "setup", "started": False, "joined": False,
                                 "elapsed": None, "primary": None}
    try:
        return _run_harness_interval(config, result_dir, lifecycle)
    except Exception as exc:
        primary = lifecycle["primary"] or exc
        if primary is not exc:
            primary.add_note(f"Graph later processing failed: {exc!r}")
        primary.graph_failure_stage = lifecycle["stage"]
        primary.graph_interval_started = lifecycle["started"]
        primary.graph_join_succeeded = lifecycle["joined"]
        if lifecycle["joined"]:
            primary.graph_elapsed_seconds = lifecycle["elapsed"]
        if primary is exc:
            raise
        raise primary


def _run_harness_interval(config: GraphScalingConfig, result_dir: Path,
                          lifecycle: dict[str, Any]) -> dict[str, Any]:
    """Run the harness while recording the actual failure boundaries."""
    random.seed(derive_seed(config.seed, "python"))
    torch.random.default_generator.manual_seed(derive_seed(config.seed, "torch_cpu"))
    torch.cuda.manual_seed_all(derive_seed(config.seed, "torch_cuda"))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(derive_seed(config.seed, "model_initialisation"))
        model = _SixteenExpertModel().to("cuda")
    # These private consumer domains use no counters and are replayed for digests.
    input_generator = torch.Generator(device="cuda")
    target_generator = torch.Generator(device="cuda")
    input_generator.manual_seed(derive_seed(config.seed, "graph_input"))
    target_generator.manual_seed(derive_seed(config.seed, "graph_target"))
    selected_count = max(1, math.ceil(config.active_fraction * _EXPERT_COUNT))
    parameters = tuple(model.parameters())
    payload_bytes = checked_int64(
            config.steps * (4 + 2 * sum(p.numel() * p.element_size() for p in parameters))
            + 4 * config.batch_size * (_INPUT_DIM + _OUTPUT_DIM)
            + 4 * sum(p.numel() for p in parameters) + 12,
            "graph_snapshot_bytes",
            )
    available_bytes, _ = torch.cuda.mem_get_info()
    if payload_bytes > available_bytes:
        raise RuntimeError(f"graph snapshot preflight requires {payload_bytes} bytes, available {available_bytes} bytes")
    try:
        guard = _GraphGuard(parameters)
        snapshots = _GraphSnapshots(parameters, steps=config.steps, device="cuda")
        inputs = torch.empty((config.batch_size, _INPUT_DIM), device="cuda", dtype=torch.float32)
        targets = torch.empty((config.batch_size, _OUTPUT_DIM), device="cuda", dtype=torch.float32)
        complete_events = []
        section_events = []
        for _ in range(config.steps):
            boundaries = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
            complete_events.append((boundaries[0], boundaries[-1]))
            section_events.append({
                name: (boundaries[index], boundaries[index + 1])
                for index, name in enumerate(GRAPH_SCALING_SECTION_IDS)
            })
        for pair in complete_events:
            for event in pair:
                event.record()
        for sections in section_events:
            for pair in sections.values():
                for event in pair:
                    event.record()
        torch.cuda.current_stream().synchronize()
    except Exception as exc:
        raise RuntimeError(f"graph snapshot allocation failed for {payload_bytes} bytes; available {available_bytes} bytes: {exc}") from exc
    all_experts = tuple(range(_EXPERT_COUNT))
    results: list[StepResult | None] = [None] * config.steps
    completed = 0
    failure: Exception | None = None
    started = time.perf_counter()
    lifecycle["started"] = True
    lifecycle["stage"] = "training"
    try:
        for step in range(config.steps):
            selected = _selected_experts(config.seed, step, selected_count)
            complete_events[step][0].record()
            section_events[step]["forward"][0].record()
            inputs.normal_(mean=0.0, std=1.0, generator=input_generator)
            targets.normal_(mean=0.0, std=1.0, generator=target_generator)
            if config.algorithm == "graph_closed":
                result = _selected_step(model, inputs, targets, selected, snapshots=snapshots,
                                        snapshot_step=step, prepared_events=section_events[step], guard=guard)
            else:
                updated = all_experts if config.algorithm == "full_backward" else selected
                result = _dense_step(model, inputs, targets, update_experts=updated, selected_experts=selected,
                                     snapshots=snapshots, snapshot_step=step, prepared_events=section_events[step],
                                     guard=guard)
            complete_events[step][1].record()
            results[step] = result
            completed += 1
    except Exception as exc:
        failure = exc
        lifecycle["primary"] = exc
    try:
        torch.cuda.current_stream().synchronize()
    except Exception as exc:
        if failure is not None:
            failure.add_note(f"Graph final stream join failed: {exc!r}")
            raise failure
        raise
    lifecycle["joined"] = True
    confirmed, failed_step, reason = _read_graph_guard(guard)
    last_possible = completed if failure is not None else completed - 1
    if (confirmed < -1 or confirmed > last_possible
            or (reason and (failed_step != confirmed + 1 or failed_step > completed))):
        raise RuntimeError("graph numerical guard returned an inconsistent confirmed prefix")
    if not reason and confirmed < completed - 1:
        raise RuntimeError("graph numerical guard did not confirm all submitted steps")
    completed = min(completed, confirmed + 1)
    if reason:
        device_failure = RuntimeError(f"graph numerical failure at step {failed_step}: {reason}")
        if failure is None:
            failure = device_failure
            lifecycle["primary"] = failure
        else:
            failure.add_note(str(device_failure))
    if failure is None:
        lifecycle["stage"] = "output"
    try:
        wall_seconds = time.perf_counter() - started
        lifecycle["elapsed"] = wall_seconds
    except Exception as exc:
        wall_seconds = None
        if failure is not None:
            failure.add_note(f"Graph stop clock failed: {exc!r}")
    try:
        with Path(_os_path(result_dir / "steps.jsonl")).open("a", encoding="utf-8") as stream:
            for step in range(completed):
                result = results[step]
                assert result is not None
                elapsed_ms, section_gpu_ms, errors = _collect_graph_timing(step, complete_events[step], section_events[step])
                gradient_digest = hashlib.sha256()
                parameter_digest = hashlib.sha256()
                for index in range(len(parameters)):
                    if snapshots.gradient_present[step][index]:
                        _update_tensor_digest(gradient_digest, snapshots.gradients[index][step])
                    else:
                        gradient_digest.update(b"none")
                    _update_tensor_digest(parameter_digest, snapshots.parameters[index][step])
                row = {
                        "step": step,
                        "algorithm": config.algorithm,
                        "selected_experts": list(result.selected_experts),
                        "selected_expert_count": len(result.selected_experts),
                        "loss": float(snapshots.losses[step].cpu().item()),
                        "cuda_complete_step_ms": elapsed_ms,
                        "calculated_flops": result.step_flops,
                        "step_flops": result.step_flops,
                        "operation_flops": dict(result.operation_flops),
                        "section_flops": dict(result.section_flops),
                        "section_gpu_ms": section_gpu_ms,
                        "before_mask_digest": gradient_digest.hexdigest(),
                        "parameter_digest": parameter_digest.hexdigest(),
                        "measurement_facts": {
                                "gpu_time": errors[0]["observed"] if errors else {
                                        "cuda_complete_step_ms": elapsed_ms,
                                        **{f"section_gpu_ms.{name}": section_gpu_ms[name] for name in GRAPH_SCALING_SECTION_IDS},
                                        },
                        "flops": None,
                                },
                        }
                _persist_graph_step(stream, result_dir, row, config.algorithm)
    except Exception as flush_error:
        if failure is not None:
            failure.add_note(f"Graph prefix persistence failed: {flush_error!r}")
            failure.graph_elapsed_seconds = wall_seconds
            raise failure
        flush_error.graph_elapsed_seconds = wall_seconds
        flush_error.graph_failure_stage = "output"
        raise
    if failure is not None:
        failure.graph_elapsed_seconds = wall_seconds
        raise failure
    committed_rows = _read_committed_graph_rows(result_dir, config.algorithm)
    timing_errors = [_graph_timing_error(row["step"], row["measurement_facts"]["gpu_time"])
                     for row in committed_rows if row["cuda_complete_step_ms"] is None]
    flop_errors = [_graph_flop_error(row["step"]) for row in committed_rows]
    step_times_ms = [row["cuda_complete_step_ms"] for row in committed_rows if row["cuda_complete_step_ms"] is not None]
    input_digest = hashlib.sha256()
    target_digest = hashlib.sha256()
    schedule_digest = hashlib.sha256()
    try:
        replay_input_generator = torch.Generator(device="cuda")
        replay_target_generator = torch.Generator(device="cuda")
        replay_input_generator.manual_seed(derive_seed(config.seed, "graph_input"))
        replay_target_generator.manual_seed(derive_seed(config.seed, "graph_target"))
        for step in range(config.steps):
            replay_inputs = torch.empty(
                    (config.batch_size, _INPUT_DIM),
                    device="cuda",
                    dtype=torch.float32,
                    )
            replay_targets = torch.empty(
                    (config.batch_size, _OUTPUT_DIM),
                    device="cuda",
                    dtype=torch.float32,
                    )
            replay_inputs.normal_(mean=0.0, std=1.0, generator=replay_input_generator)
            replay_targets.normal_(mean=0.0, std=1.0, generator=replay_target_generator)
            selected = _selected_experts(config.seed, step, selected_count)
            _update_tensor_digest(input_digest, replay_inputs)
            _update_tensor_digest(target_digest, replay_targets)
            schedule_digest.update(json.dumps(selected).encode("utf-8"))
        final_parameter_digest = _parameter_digest(model)
    except Exception as exc:
        exc.graph_elapsed_seconds = wall_seconds
        exc.graph_failure_stage = "output"
        raise
    wall_total, wall_check = _graph_wall_result(wall_seconds, len(committed_rows), config.steps, "output")
    summary = {
            "format_version": "cat_graph_scaling_summary_v1",
            "algorithm": config.algorithm,
            "steps": config.steps,
            "batch_size": config.batch_size,
            "active_fraction": config.active_fraction,
            "selected_expert_count": selected_count,
            "expert_count": _EXPERT_COUNT,
            "wall_time_seconds": wall_total,
            "cuda_complete_step_ms_total": sum(step_times_ms) if not timing_errors else None,
            "cuda_complete_step_ms_mean": sum(step_times_ms) / len(step_times_ms) if not timing_errors else None,
            "calculated_flops": sum(row["step_flops"] for row in committed_rows),
            "input_digest": input_digest.hexdigest(),
            "target_digest": target_digest.hexdigest(),
            "active_schedule_digest": schedule_digest.hexdigest(),
            "final_parameter_digest": final_parameter_digest,
            "summary_scope": "complete",
            "completed_steps": len(committed_rows),
            }
    checks = {
            "format_version": "cat_graph_scaling_checks_v1",
            "cuda_required": True,
            "cuda_available": bool(torch.cuda.is_available()),
            "device": "cuda",
            "uses_ordinary_training": False,
            "uses_cat_estimator_state": False,
            "mask_after_backward_is_negative_control": config.algorithm == "mask_after_backward",
            "flops_follow_selected_experts": config.algorithm == "graph_closed",
            "dense_forward_backward_flops": config.algorithm in {
                    "full_backward",
                    "mask_after_backward",
                    },
            }
    summary["checks"] = {
            "quality": {"state": "not_applicable", "errors": []},
            "wall_time": wall_check,
            "gpu_time": {"state": "error" if timing_errors else "ok", "errors": timing_errors},
            "flops": {"state": "ok", "errors": []},
            "memory": {"state": "not_applicable", "errors": []},
            "resources": {"state": "not_applicable", "errors": []},
            }
    summary["execution_checks"] = checks
    return {"summary": summary, "checks": checks, "wall_seconds": wall_seconds,
            "prepared_identity": guard.prepared_identity}


def _require_expert_gradients(model: _SixteenExpertModel, expert_ids: Sequence[int]) -> None:
    """Require a gradient object for every parameter of each executed expert."""
    for expert_id in expert_ids:
        for name, parameter in model.experts[expert_id].named_parameters():
            if parameter.grad is None:
                raise RuntimeError(f"Missing gradient for expert {expert_id} parameter {name}")


def _dense_step(
        model: _SixteenExpertModel,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        *,
        update_experts: tuple[int, ...],
        selected_experts: tuple[int, ...],
        snapshots: _GraphSnapshots | None = None,
        snapshot_step: int = 0,
        prepared_events: dict[str, tuple[Any, Any]] | None = None,
        guard: _GraphGuard | None = None,
        ) -> StepResult:
    """Run dense forward and backward before applying a selected update.

    Args:
        model: CUDA expert model.
        inputs: CUDA FP32 input tensor.
        targets: CUDA FP32 target tensor.
        update_experts: Experts whose gradients are applied.
        selected_experts: Selected experts reported by the algorithm.

    Returns:
        Step result for dense-control algorithms.
    """

    model.zero_grad(set_to_none=True)
    section_events: dict[str, tuple[Any, Any]] = prepared_events if prepared_events is not None else {}
    if prepared_events is None:
        _record_section_start(section_events, "forward")
    outputs = model.forward_experts(inputs, tuple(range(_EXPERT_COUNT)))
    _record_section_end(section_events, "forward")
    _record_section_start(section_events, "loss")
    loss = torch.nn.functional.mse_loss(outputs, targets)
    if snapshots is not None:
        snapshots.stage_loss(snapshot_step, loss)
    _record_section_end(section_events, "loss")
    _record_section_start(section_events, "backward")
    loss.backward()
    _require_expert_gradients(model, range(_EXPERT_COUNT))
    if snapshots is not None:
        snapshots.stage_gradients(snapshot_step, snapshots.source_parameters)
    _record_section_end(section_events, "backward")
    before_mask_digest = _gradient_digest(model) if snapshots is None else ""
    _record_section_start(section_events, "apply_update")
    own_guard = guard is None
    if guard is None:
        guard = _GraphGuard(tuple(model.parameters()))
    guard.apply(model, loss, set(update_experts), snapshot_step)
    if own_guard:
        torch.cuda.current_stream().synchronize()
        _, failed_step, reason = _read_graph_guard(guard)
        if reason:
            raise RuntimeError(f"graph numerical failure at step {failed_step}: {reason}")
    if snapshots is not None:
        snapshots.stage_parameters(snapshot_step, snapshots.source_parameters)
    _record_section_end(section_events, "apply_update")
    ledger = _graph_flop_ledger(
            batch_size=inputs.shape[0],
            executed_experts=_EXPERT_COUNT,
            updated_experts=len(update_experts),
            )
    return StepResult(
            loss=float(loss.detach().cpu().item()) if snapshots is None else 0.0,
            selected_experts=selected_experts,
            before_mask_digest=before_mask_digest,
            parameter_digest=_parameter_digest(model) if snapshots is None else "",
            operation_flops=ledger.operation_flops,
            section_flops=ledger.section_flops,
            step_flops=ledger.step_flops,
            section_events=section_events,
            )


def _selected_step(
        model: _SixteenExpertModel,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        selected_experts: tuple[int, ...],
        *,
        snapshots: _GraphSnapshots | None = None,
        snapshot_step: int = 0,
        prepared_events: dict[str, tuple[Any, Any]] | None = None,
        guard: _GraphGuard | None = None,
        ) -> StepResult:
    """Run selected expert forward, backward, and update.

    Args:
        model: CUDA expert model.
        inputs: CUDA FP32 input tensor.
        targets: CUDA FP32 target tensor.
        selected_experts: Experts executed by the graph-closed algorithm.

    Returns:
        Step result for selected graph execution.
    """

    model.zero_grad(set_to_none=True)
    section_events: dict[str, tuple[Any, Any]] = prepared_events if prepared_events is not None else {}
    if prepared_events is None:
        _record_section_start(section_events, "forward")
    outputs = model.forward_experts(inputs, selected_experts)
    _record_section_end(section_events, "forward")
    _record_section_start(section_events, "loss")
    loss = torch.nn.functional.mse_loss(outputs, targets)
    if snapshots is not None:
        snapshots.stage_loss(snapshot_step, loss)
    _record_section_end(section_events, "loss")
    _record_section_start(section_events, "backward")
    loss.backward()
    _require_expert_gradients(model, selected_experts)
    if snapshots is not None:
        snapshots.stage_gradients(snapshot_step, snapshots.source_parameters)
    _record_section_end(section_events, "backward")
    before_mask_digest = _gradient_digest(model) if snapshots is None else ""
    _record_section_start(section_events, "apply_update")
    own_guard = guard is None
    if guard is None:
        guard = _GraphGuard(tuple(model.parameters()))
    guard.apply(model, loss, set(selected_experts), snapshot_step)
    if own_guard:
        torch.cuda.current_stream().synchronize()
        _, failed_step, reason = _read_graph_guard(guard)
        if reason:
            raise RuntimeError(f"graph numerical failure at step {failed_step}: {reason}")
    if snapshots is not None:
        snapshots.stage_parameters(snapshot_step, snapshots.source_parameters)
    _record_section_end(section_events, "apply_update")
    ledger = _graph_flop_ledger(
            batch_size=inputs.shape[0],
            executed_experts=len(selected_experts),
            updated_experts=len(selected_experts),
            )
    return StepResult(
            loss=float(loss.detach().cpu().item()) if snapshots is None else 0.0,
            selected_experts=selected_experts,
            before_mask_digest=before_mask_digest,
            parameter_digest=_parameter_digest(model) if snapshots is None else "",
            operation_flops=ledger.operation_flops,
            section_flops=ledger.section_flops,
            step_flops=ledger.step_flops,
            section_events=section_events,
            )


def _record_section_start(
        section_events: dict[str, tuple[Any, Any]],
        section: str,
        ) -> None:
    """Record the start CUDA event for one graph section.

    Args:
        section_events: Mutable section event mapping.
        section: Direct graph section id.

    Returns:
        None.
    """

    if section in section_events:
        start, end = section_events[section]
    else:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
    start.record()
    section_events[section] = (start, end)


def _record_section_end(
        section_events: Mapping[str, tuple[Any, Any]],
        section: str,
        ) -> None:
    """Record the end CUDA event for one graph section.

    Args:
        section_events: Section event mapping containing ``section``.
        section: Direct graph section id.

    Returns:
        None.
    """

    section_events[section][1].record()


def _collect_graph_timing(
        step: int,
        complete_events: tuple[Any, Any],
        section_events: Mapping[str, tuple[Any, Any]],
        ) -> tuple[float | None, dict[str, float | None], list[dict[str, Any]]]:
    """Read a confirmed step's events and retain raw values on measurement failure."""

    raw: dict[str, Any] = {}
    pairs = {"cuda_complete_step_ms": complete_events}
    pairs.update({f"section_gpu_ms.{name}": section_events.get(name) for name in GRAPH_SCALING_SECTION_IDS})
    for field, pair in pairs.items():
        try:
            if pair is None:
                raise ValueError("event pair is missing")
            value = float(pair[0].elapsed_time(pair[1]))
            raw[field] = value if math.isfinite(value) else str(value)
        except Exception as exc:
            raw[field] = f"{type(exc).__name__}: {exc}"
    valid = all(_finite_nonnegative_graph_number(value) for value in raw.values())
    complete = raw["cuda_complete_step_ms"]
    sections = {name: raw[f"section_gpu_ms.{name}"] for name in GRAPH_SCALING_SECTION_IDS}
    if valid:
        valid = abs(complete - sum(sections.values())) <= max(0.005, 0.01 * complete)
    if not valid:
        return None, {name: None for name in GRAPH_SCALING_SECTION_IDS}, [_graph_timing_error(step, raw)]
    return complete, sections, []


def _elapsed_section_events(
        section_events: Mapping[str, tuple[Any, Any]],
        ) -> dict[str, float]:
    """Read elapsed section times after complete-step synchronization.

    Args:
        section_events: CUDA event pairs by graph section.

    Returns:
        Finite non-negative elapsed milliseconds by section.
    """

    if set(section_events) != set(GRAPH_SCALING_SECTION_IDS):
        raise RuntimeError("graph section events have wrong keys")
    elapsed: dict[str, float] = {}
    for section in GRAPH_SCALING_SECTION_IDS:
        start, end = section_events[section]
        value = float(start.elapsed_time(end))
        if not math.isfinite(value) or value < 0.0:
            raise RuntimeError(f"invalid graph section time for {section}")
        elapsed[section] = value
    return elapsed


def _section_flops(batch_size: int, expert_count: int) -> dict[str, int | None]:
    """Calculate direct step FLOPs for the declared expert count.

    Args:
        batch_size: Positive batch size.
        expert_count: Number of experts executed.

    Returns:
        Calculated FLOPs by section.
    """

    return dict(
            _graph_flop_ledger(
                    batch_size=batch_size,
                    executed_experts=expert_count,
                    updated_experts=expert_count,
                    ).section_flops
            )


def _graph_flop_ledger(
        *,
        batch_size: int,
        executed_experts: int,
        updated_experts: int,
        ) -> GraphFlopLedger:
    """Calculate the direct graph-scaling FLOP ledger.

    Args:
        batch_size: Realised batch size.
        executed_experts: Number of experts in the executed graph.
        updated_experts: Number of experts whose gradients are applied.

    Returns:
        Operation, section, and step FLOPs for one diagnostic step.
    """

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if not 1 <= executed_experts <= _EXPERT_COUNT:
        raise ValueError("executed_experts must be in [1, 16]")
    if not 1 <= updated_experts <= executed_experts:
        raise ValueError("updated_experts must be in [1, executed_experts]")

    b = batch_size
    first_linear_matmul = linear_forward_flops(
            b,
            _INPUT_DIM,
            _HIDDEN_DIM,
            bias=False,
            ) * executed_experts
    first_linear_bias_add = b * _HIDDEN_DIM * executed_experts
    second_linear_matmul = linear_forward_flops(
            b,
            _HIDDEN_DIM,
            _OUTPUT_DIM,
            bias=False,
            ) * executed_experts
    second_linear_bias_add = b * _OUTPUT_DIM * executed_experts
    expert_output_mean = b * _OUTPUT_DIM * (max(executed_experts - 1, 0) + 1)
    mse_elements = b * _OUTPUT_DIM
    mse_loss = mse_elements * 2 + reduction_flops(mse_elements) + 1
    second_linear_input_adjoint = matrix_multiply_flops(
            b,
            _OUTPUT_DIM,
            _HIDDEN_DIM,
            ) * executed_experts
    second_linear_weight_gradient = matrix_multiply_flops(
            _HIDDEN_DIM,
            b,
            _OUTPUT_DIM,
            ) * executed_experts
    second_linear_bias_gradient = (
            _OUTPUT_DIM * reduction_flops(b) * executed_experts
            )
    mse_backward = checked_int64(3 * b * _OUTPUT_DIM, "graph_mse_backward_flops")
    expert_mean_backward = checked_int64(executed_experts * b * _OUTPUT_DIM, "graph_mean_backward_flops")
    first_linear_weight_gradient = matrix_multiply_flops(
            _INPUT_DIM,
            b,
            _HIDDEN_DIM,
            ) * executed_experts
    first_linear_bias_gradient = (
            _HIDDEN_DIM * reduction_flops(b) * executed_experts
            )
    coordinates_per_expert = (
            _INPUT_DIM * _HIDDEN_DIM
            + _HIDDEN_DIM
            + _HIDDEN_DIM * _OUTPUT_DIM
            + _OUTPUT_DIM
            )
    update = optimiser_section_flops(
            active_coordinates=coordinates_per_expert * updated_experts,
            dormant_coordinates=0,
            dormant_semantics="none",
            update_rule="sgd",
            )
    gelu_forward = checked_int64(9 * b * _HIDDEN_DIM * executed_experts, "graph_gelu_forward_flops")
    gelu_backward = checked_int64(11 * b * _HIDDEN_DIM * executed_experts, "graph_gelu_backward_flops")
    operation_flops = {
            "first_linear_matmul": first_linear_matmul,
            "first_linear_bias_add": first_linear_bias_add,
            "gelu_forward": gelu_forward,
            "second_linear_matmul": second_linear_matmul,
            "second_linear_bias_add": second_linear_bias_add,
            "expert_output_mean": expert_output_mean,
            "mse_loss": mse_loss,
            "second_linear_input_adjoint": second_linear_input_adjoint,
            "second_linear_weight_gradient": second_linear_weight_gradient,
            "second_linear_bias_gradient": second_linear_bias_gradient,
            "gelu_backward": gelu_backward,
            "mse_backward": mse_backward,
            "expert_mean_backward": expert_mean_backward,
            "first_linear_weight_gradient": first_linear_weight_gradient,
            "first_linear_bias_gradient": first_linear_bias_gradient,
            "sgd_parameter_update": update["apply_update"],
            }
    section_flops = {
            "forward": checked_int64(
                    first_linear_matmul + first_linear_bias_add + gelu_forward
                    + second_linear_matmul + second_linear_bias_add + expert_output_mean,
                    "graph_forward_flops",
                    ),
            "loss": checked_int64(mse_loss, "graph_loss_flops"),
            "backward": checked_int64(
                    second_linear_input_adjoint + second_linear_weight_gradient
                    + second_linear_bias_gradient + gelu_backward + mse_backward
                    + expert_mean_backward + first_linear_weight_gradient
                    + first_linear_bias_gradient,
                    "graph_backward_flops",
                    ),
            "apply_update": checked_int64(
                    update["apply_update"],
                    "graph_apply_update_flops",
                    ),
            }
    for name, value in operation_flops.items():
        if value is not None:
            checked_int64(value, f"graph_{name}_flops")
    step_flops = checked_int64(sum(section_flops.values()), "graph_step_flops")
    return GraphFlopLedger(
            operation_flops=operation_flops,
            section_flops=section_flops,
            step_flops=step_flops,
            )


def _selected_experts(root_seed: int, step: int, selected_count: int) -> tuple[int, ...]:
    """Return one deterministic selected expert set.

    Args:
        root_seed: Unsigned integer root seed.
        step: Zero-based step index.
        selected_count: Number of selected experts.

    Returns:
        Sorted expert id tuple.
    """

    generator = torch.Generator(device="cpu")
    generator.manual_seed(derive_seed(root_seed, "selector", step))
    permutation = torch.randperm(_EXPERT_COUNT, generator=generator).tolist()
    return tuple(sorted(int(expert_id) for expert_id in permutation[:selected_count]))


def _normalise_selected(selected_experts: tuple[int, ...]) -> tuple[int, ...]:
    """Validate and sort selected expert ids.

    Args:
        selected_experts: Expert id tuple.

    Returns:
        Sorted expert id tuple.
    """

    selected = tuple(sorted(int(expert_id) for expert_id in selected_experts))
    if not selected:
        raise ValueError("selected_experts must be non-empty")
    if len(set(selected)) != len(selected):
        raise ValueError("selected_experts must not contain duplicates")
    if selected[0] < 0 or selected[-1] >= _EXPERT_COUNT:
        raise ValueError("selected_experts contains an out-of-range id")
    return selected


def _gradient_digest(model: _SixteenExpertModel) -> str:
    """Hash the current gradient tensors.

    Args:
        model: Expert model after backward.

    Returns:
        SHA-256 digest of all gradient buffers and missing-gradient markers.
    """

    digest = hashlib.sha256()
    for parameter in model.parameters():
        if parameter.grad is None:
            digest.update(b"none")
        else:
            _update_tensor_digest(digest, parameter.grad)
    return digest.hexdigest()


def _parameter_digest(model: _SixteenExpertModel) -> str:
    """Hash the current parameter tensors.

    Args:
        model: Expert model.

    Returns:
        SHA-256 digest of all parameter buffers.
    """

    digest = hashlib.sha256()
    for parameter in model.parameters():
        _update_tensor_digest(digest, parameter)
    return digest.hexdigest()


def _update_tensor_digest(digest: Any, tensor: torch.Tensor) -> None:
    """Add a tensor payload to a digest.

    Args:
        digest: Hashlib SHA-256 object.
        tensor: Tensor to hash by value.

    Returns:
        None.
    """

    value = tensor.detach().cpu().contiguous()
    digest.update(str(tuple(value.shape)).encode("utf-8"))
    digest.update(str(value.dtype).encode("utf-8"))
    digest.update(value.numpy().tobytes())


def _require_cuda() -> None:
    """Fail loudly unless CUDA execution is available.

    Args:
        No inputs.

    Returns:
        None.
    """

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for graph-scaling validation")


def _require_exact_keys(
        table: Mapping[str, Any],
        allowed: frozenset[str],
        context: str,
        *,
        optional: set[str] | None = None,
        ) -> None:
    """Validate a closed TOML table.

    Args:
        table: TOML table mapping.
        allowed: Allowed keys.
        context: Human-readable table name.
        optional: Optional keys inside ``allowed``.

    Returns:
        None.
    """

    optionals = optional or set()
    required = allowed - optionals
    missing = sorted(required - set(table))
    extra = sorted(set(table) - allowed)
    if missing:
        raise GraphScalingConfigError(f"missing required key(s) in {context}: {missing}")
    if extra:
        raise GraphScalingConfigError(f"unknown key(s) in {context}: {extra}")


def _require_table(table: Mapping[str, Any], key: str, context: str) -> Mapping[str, Any]:
    """Return one required nested TOML table.

    Args:
        table: Parent TOML mapping.
        key: Required child key.
        context: Parent table name.

    Returns:
        Child TOML table.
    """

    value = table.get(key)
    if not isinstance(value, Mapping):
        raise GraphScalingConfigError(f"{context}.{key} must be a table")
    return value


def _require_uint64(value: Any, context: str) -> int:
    """Validate one unsigned 64-bit integer.

    Args:
        value: Candidate value.
        context: Human-readable field name.

    Returns:
        Integer value.
    """

    if not isinstance(value, int) or isinstance(value, bool):
        raise GraphScalingConfigError(f"{context} must be an integer")
    if value < 0 or value >= 2**64:
        raise GraphScalingConfigError(f"{context} must be in [0, 2^64)")
    return int(value)


def _require_positive_int(value: Any, context: str) -> int:
    """Validate one positive integer.

    Args:
        value: Candidate value.
        context: Human-readable field name.

    Returns:
        Integer value.
    """

    if not isinstance(value, int) or isinstance(value, bool):
        raise GraphScalingConfigError(f"{context} must be an integer")
    if value <= 0:
        raise GraphScalingConfigError(f"{context} must be positive")
    return int(value)


def _require_number(value: Any, context: str) -> float:
    """Validate one real number.

    Args:
        value: Candidate value.
        context: Human-readable field name.

    Returns:
        Float value.
    """

    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise GraphScalingConfigError(f"{context} must be a number")
    if not math.isfinite(float(value)):
        raise GraphScalingConfigError(f"{context} must be finite")
    return float(value)


def _serialise_toml(value: Mapping[str, Any]) -> str:
    """Serialise the closed config in stable TOML form.

    Args:
        value: Closed graph-scaling config mapping.

    Returns:
        UTF-8 TOML text.
    """

    lines: list[str] = []
    for table in ("diagnostic", "experiment", "graph_scaling"):
        lines.append(f"[{table}]")
        for key, item in sorted(value[table].items()):
            lines.append(f"{key} = {_toml_scalar(item)}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _toml_scalar(value: Any) -> str:
    """Serialise one scalar TOML value.

    Args:
        value: String, bool, int, or float.

    Returns:
        TOML scalar text.
    """

    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return repr(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("graph-scaling TOML values must be finite")
        return repr(value)
    raise TypeError(f"unsupported TOML scalar: {value!r}")


def _graph_identity(
        *,
        config: GraphScalingConfig,
        result_dir: Path,
        source_config: str | Path,
        ) -> dict[str, Any]:
    """Build the execution identity for one graph-scaling result.

    Args:
        config: Validated graph-scaling config.
        result_dir: Result directory containing ``resolved.toml``.
        source_config: Repository-relative source config path.

    Returns:
        JSON identity payload used for exact result reuse.
    """

    source_identity = collect_source_identity(repo_root=REPO_ROOT)
    revision = source_identity.get("git_commit")
    python_digest = source_identity.get("python_sources_sha256")
    if (not isinstance(revision, str) or not revision.strip()
            or not isinstance(python_digest, str) or len(python_digest) != 64
            or any(character not in "0123456789abcdef" for character in python_digest)):
        raise RuntimeError("graph source revision and Python source identity are required")
    return {
            "format_version": "cat_graph_identity_v1",
            "source_config": Path(source_config).as_posix(),
            "resolved_toml_sha256": _sha256_file(result_dir / "resolved.toml"),
            "algorithm": config.algorithm,
            "seed": config.seed,
            "device": config.device,
            "active_fraction": config.active_fraction,
            "steps": config.steps,
            "batch_size": config.batch_size,
            "expert_count": _EXPERT_COUNT,
            "input_dim": _INPUT_DIM,
            "hidden_dim": _HIDDEN_DIM,
            "output_dim": _OUTPUT_DIM,
            "learning_rate": _LEARNING_RATE,
            "harness_identity": _graph_harness_identity(),
            "source_identity": source_identity,
            "prepared_extension": _graph_prepared_identity(),
            "lockfile_identity": _graph_lockfile_identity(),
            "gpu_identity": _graph_gpu_identity(),
            "gpu_environment_identity": _graph_gpu_environment_identity(),
            }


def _graph_prepared_identity() -> dict[str, str]:
    """Return the validated prepared binary, manifest and build identity."""
    from cat.kernels.build import inspect_prepared_extension

    identity = inspect_prepared_extension()
    manifest = identity.binary_path.parent / "cat_lowrank_native.identity.json"
    return {
            "binary_path": str(identity.binary_path),
            "binary_sha256": identity.binary_sha256,
            "manifest_sha256": _sha256_file(manifest),
            "source_digest": identity.source_digest,
            "toolchain_digest": identity.toolchain_digest,
            "build_identity_digest": identity.build_identity_digest,
            }


def _graph_harness_identity() -> dict[str, Any]:
    """Return fixed graph harness identity values.

    Args:
        No inputs.

    Returns:
        Small mapping naming the direct harness and fixed model shape.
    """

    return {
            "module": "diagnostics.graph_scaling",
            "harness": "direct_graph_scaling",
            "model": "sixteen_expert_64_128_64",
            "step_functions": sorted(_ALGORITHMS),
            }


def _graph_lockfile_identity() -> dict[str, Any] | None:
    """Return lockfile identity when the repository lockfile exists.

    Args:
        No inputs.

    Returns:
        Repository lockfile path and SHA-256, or ``None``.
    """

    path = REPO_ROOT / "uv.lock"
    if not path.is_file():
        return None
    return {"path": "uv.lock", "sha256": _sha256_file(path)}


def _graph_gpu_identity() -> dict[str, Any] | None:
    """Return CUDA device identity when CUDA is available.

    Args:
        No inputs.

    Returns:
        CUDA identity mapping, or ``None`` in no-CUDA test environments.
    """

    if not torch.cuda.is_available():
        return None
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    return {
            "device_index": int(device),
            "name": props.name,
            "total_memory": int(props.total_memory),
            "major": int(props.major),
            "minor": int(props.minor),
            "torch_cuda": torch.version.cuda,
            }


def _graph_gpu_environment_identity() -> dict[str, str] | None:
    """Return GPU environment file identities when applicable files exist.

    Args:
        No inputs.

    Returns:
        Mapping from repository-relative GPU environment path to SHA-256.
    """

    paths: tuple[str, ...] = ()
    identity = {
            path: _sha256_file(REPO_ROOT / path)
            for path in paths
            if (REPO_ROOT / path).is_file()
            }
    return identity or None


def _status(
        config: GraphScalingConfig,
        *,
        state: str,
        result_dir: Path,
        failure_stage: FailureStage | None = None,
        failed_section: str | None = None,
        exception: BaseException | None = None,
        source_config: str | None = None,
        ) -> dict[str, Any]:
    """Build one graph-scaling status document.

    Args:
        config: Validated graph-scaling config.
        state: Running, completed, or failed.
        result_dir: Result directory.
        failure_stage: Canonical failure stage for failed status.
        failed_section: Canonical graph-scaling section for harness failures.
        exception: Failure exception to record.
        source_config: Optional repository-relative source path override.

    Returns:
        JSON status payload.
    """

    confirmed = -1
    if state != "running":
        confirmed = _committed_graph_prefix(result_dir, config.algorithm)
        if state == "completed" and confirmed != config.steps - 1:
            raise ExistingResultError("completed graph status does not match configured steps")
    return {
            "format": "cat_status",
            "state": state,
            "completed_global_step": (
                    confirmed
                    ),
            "failure_stage": failure_stage,
            "failed_section": failed_section,
            "exception_type": type(exception).__name__ if exception is not None else None,
            "exception_message": str(exception) if exception is not None else None,
            }


def _write_failed_status(
        *,
        config: GraphScalingConfig,
        result_dir: Path,
        exception: BaseException,
        failure_stage: FailureStage,
        failed_section: str | None,
        source_config: str | None = None,
        initial_creation_failed: bool = False,
        ) -> None:
    """Write one failed graph-scaling status document.

    Args:
        config: Validated graph-scaling config.
        result_dir: Result directory.
        exception: Exception that caused the failure.
        failure_stage: Canonical failure stage.
        failed_section: Canonical section when the harness failed.
        source_config: Optional repository-relative source path override.

    Returns:
        None.
    """

    try:
        if initial_creation_failed:
            payload = {
                    "format": "cat_status", "state": "failed", "completed_global_step": -1,
                    "failure_stage": failure_stage, "failed_section": failed_section,
                    "exception_type": type(exception).__name__, "exception_message": str(exception),
                    }
        else:
            _committed_graph_prefix(result_dir, config.algorithm)
            if _status_state(result_dir) == "failed":
                return
            payload = _status(
                    config, state="failed", result_dir=result_dir, failure_stage=failure_stage,
                    failed_section=failed_section, exception=exception, source_config=source_config,
                    )
        write_json_atomic(
                result_dir / "status.json",
                payload,
                )
    except Exception as finalisation_error:
        exception.add_note(f"Graph failure status finalisation failed: {finalisation_error!r}")


def _write_text(path: Path, value: str) -> None:
    """Write one UTF-8 text file.

    Args:
        path: Destination path.
        value: Text payload.

    Returns:
        None.
    """

    write_atomic(path, value.encode("utf-8"))


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    """Write one stable JSON file.

    Args:
        path: Destination path.
        value: JSON mapping.

    Returns:
        None.
    """

    write_json_atomic(path, value)


def _write_artifact_hashes(result_dir: Path) -> None:
    """Write flat artifact hash inventory.

    Args:
        result_dir: Result directory.

    Returns:
        None.
    """

    artifacts = []
    for relative in sorted(actual_relative_files(result_dir)):
        path = result_dir / relative
        if path.name == "artifact_hashes.json":
            continue
        artifacts.append(
                {
                    "path": path.relative_to(result_dir).as_posix(),
                    "byte_length": os.stat(_os_path(path)).st_size,
                    "sha256": _sha256_file(path),
                    }
                )
    _write_json(result_dir / "artifact_hashes.json", {"artifacts": artifacts})


def _sha256_file(path: Path) -> str:
    """Return the SHA-256 digest for one file.

    Args:
        path: File path.

    Returns:
        Hex digest.
    """

    return hashlib.sha256(Path(_os_path(path)).read_bytes()).hexdigest()


def _child_env() -> dict[str, str]:
    """Return worker environment with repository source importable.

    Args:
        No inputs.

    Returns:
        Environment mapping for subprocess execution.
    """

    child_env = dict(os.environ)
    repository_src = REPO_ROOT / "src"
    existing_pythonpath = child_env.get("PYTHONPATH")
    child_env["PYTHONPATH"] = (
            str(repository_src.resolve())
            if not existing_pythonpath
            else str(repository_src.resolve()) + os.pathsep + existing_pythonpath
            )
    return child_env


def _status_state(result_dir: Path) -> str | None:
    """Return the current graph-scaling status state when readable.

    Args:
        result_dir: Output directory path.

    Returns:
        Status state string or ``None``.
    """

    status_path = result_dir / "status.json"
    try:
        status = json.loads(Path(_os_path(status_path)).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    if not isinstance(status, Mapping):
        raise ExistingResultError("graph-scaling status must be an object")
    _validate_graph_status_payload(status, expected_algorithm=None)
    return status["state"]


def main(argv: Sequence[str] | None = None) -> int:
    """Run the private graph-scaling worker command.

    Args:
        argv: Optional argument vector after module name.

    Returns:
        Process exit code.
    """

    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 3 or args[0] != "_worker":
        raise SystemExit(
                "usage: python -m diagnostics.graph_scaling _worker "
                "<resolved.toml> <result_dir>"
                )
    identity_root = REPO_ROOT / "temp" / "runner_identity"
    relative = Path(args[2]).resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    key = hashlib.sha256(relative.encode("utf-8")).hexdigest()
    identity_path = identity_root / f"graph__{key}.json"
    if not identity_path.is_file():
        raise GraphScalingConfigError("graph worker identity sidecar is missing")
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    if identity.get("result_dir") != relative:
        raise GraphScalingConfigError("graph worker identity result directory mismatch")
    _run_graph_scaling_worker(
            resolved_path=Path(args[1]),
            result_dir=Path(args[2]),
            expected_resolved_sha256=identity["resolved_sha256"],
            source_config=identity["source_config"],
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
        "GraphScalingConfigError",
        "full_backward_step",
        "graph_closed_step",
        "load_graph_scaling_config",
        "mask_after_backward_step",
        "run_graph_scaling",
        "validate_graph_scaling_config",
        ]
