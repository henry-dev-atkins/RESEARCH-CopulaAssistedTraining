"""Exact SPEC v1.8 scientific-diagnostic and NSYS acceptance fixtures."""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from cat.flops import StepFlops
from cat.common import derive_seed
from cat.diagnostics import selected_mean_energy_fraction
from cat.kernels.build import ensure_lowrank_extension_loaded
from cat.step import CATStep
from experiments.metrics.base import gamma_alignment_components
from experiments.metrics.embedding_bytes import (
    EMBEDDING_COMPONENT_FIELDS,
    EmbeddingByteCounter,
)
from experiments.nsys_qualification import (
    NSYSQualificationRecorder,
    summarize_nsys_sqlite,
)
from experiments.outputs import ordinary_required_artifacts
from experiments.config import load_and_validate_config
from experiments.runner import (
    ConfigError,
    load_toml,
    resolve_extends,
    validate_resolved_config,
)
from experiments.measurements import UnifiedMeasurements
from experiments.training import (
    CANONICAL_SECTION_IDS,
    _record_selected_energy_metric_row,
)


def _cuda_count(value: int):
    import torch

    return torch.tensor(value, dtype=torch.int64, device="cuda")


def _cuda_selection(indices: list[int], *, capacity: int):
    import torch

    buffer = torch.full((capacity,), 999, dtype=torch.int64, device="cuda")
    if indices:
        buffer[: len(indices)] = torch.tensor(indices, dtype=torch.int64, device="cuda")
    return SimpleNamespace(
        active_indices=buffer,
        diagnostics=SimpleNamespace(active_count_device=_cuda_count(len(indices))),
    )


@pytest.mark.cuda
def test_selected_mean_energy_fraction_formula() -> None:
    import torch

    means = torch.tensor([1.0, -2.0, 3.0, -4.0], dtype=torch.float32, device="cuda")
    fraction, applicable = _native_energy(
        means.index_select(0, torch.tensor([1, 3], device="cuda")),
        means.index_select(0, torch.tensor([0, 2], device="cuda")),
    )
    assert fraction.item() == pytest.approx((4.0 + 16.0) / (1.0 + 4.0 + 9.0 + 16.0))
    assert bool(applicable.item())


@pytest.mark.cuda
def test_selected_mean_energy_fraction_zero_is_not_applicable() -> None:
    import torch

    means = torch.zeros(4, dtype=torch.float32, device="cuda")
    fraction, applicable = _native_energy(means[:1], means[1:])
    assert fraction.item() == 0.0
    assert not bool(applicable.item())


def _native_energy(selected: torch.Tensor, dormant: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the installed reducer on canonical counted streams with distinct guards."""
    ensure_lowrank_extension_loaded(".", os.environ["TORCH_EXTENSIONS_DIR"])
    return selected_mean_energy_fraction(
        torch.arange(selected.numel(), dtype=torch.int64, device=selected.device),
        _cuda_count(selected.numel()),
        selected,
        torch.arange(selected.numel() + dormant.numel(), dtype=torch.int64, device=selected.device),
        dormant,
        _cuda_count(dormant.numel()),
        torch.zeros((), dtype=torch.int32, device="cuda"),
        torch.zeros((), dtype=torch.int32, device="cuda"),
    )


def _assert_finite_scalar(value) -> None:
    import torch

    assert bool(torch.isfinite(value).item())


def _assert_real_reporting_boundary(
    monkeypatch,
    tmp_path,
    selected: list[float],
    dormant: list[float],
):
    import torch

    fraction, applicable = _native_energy(
        torch.tensor(selected, dtype=torch.float32, device="cuda"),
        torch.tensor(dormant, dtype=torch.float32, device="cuda"))
    assert fraction.item() == 0.0
    assert bool(torch.isfinite(fraction).item())
    _assert_finite_scalar(fraction)
    assert not bool(applicable.item())
    runtime = SimpleNamespace(
        selected_mean_energy_fraction_device=fraction,
        selected_mean_energy_fraction_applicable_device=applicable,
        _estimator=SimpleNamespace(
            report=lambda: {},
            dimension=1,
            fatal_estimator_status=None,
            pre_observation_state_digest_device=torch.zeros(
                4, dtype=torch.int64, device="cuda"
            ),
        ),
        active_schedule_digest="active-set",
    )
    runtime._selected_energy_telemetry = lambda: (
        runtime.selected_mean_energy_fraction_applicable_device,
        runtime.selected_mean_energy_fraction_device,
        runtime._estimator,
        SimpleNamespace(fatal_selector_status=None),
        SimpleNamespace(fatal_selector_status=None),
    )
    step = CATStep.__new__(CATStep)
    step._completed_step_device = torch.tensor(1, dtype=torch.int64, device="cuda")
    step._first_failed_step_device = torch.tensor(-1, dtype=torch.int64, device="cuda")
    step._host_failed_step = -1
    step._estimator = runtime._estimator
    step._selector = SimpleNamespace(fatal_selector_status=None)
    step._selected_mean_energy_fraction_device = fraction
    step._selected_mean_energy_fraction_applicable_device = applicable
    step._last_selection = SimpleNamespace(
        active_count=_cuda_count(1),
        dormant_count=_cuda_count(0),
        active_indices=torch.tensor([0], dtype=torch.int64, device="cuda"),
        diagnostics=SimpleNamespace(selected_variance_mass_device=torch.ones((), device="cuda")),
    )
    step._geometry = SimpleNamespace(
        forced_indices=(), candidate_indices=(0,), total_coordinates=1, units=()
    )
    step._options = SimpleNamespace(active_ratio=None, active_count=1)
    report = step.report()
    selection = report["selection"]
    assert selection["selected_mean_energy_fraction"] is None
    assert selection["selected_mean_energy_fraction_applicable"] is False
    assert selection["variance_mass_selected"] is None
    report_bytes = json.dumps(report, allow_nan=False).encode("utf-8")
    assert b"NaN" not in report_bytes and b"Infinity" not in report_bytes
    assert json.loads(report_bytes)["selection"]["selected_mean_energy_fraction"] is None

    staged: list[dict[str, object]] = []

    def stage(row: dict[str, object], **_kwargs: object) -> None:
        staged.append(row)

    recorder = SimpleNamespace(stage_diagnostic_metric_row=stage)
    selection_input = SimpleNamespace(
        active_indices=torch.tensor([0], dtype=torch.int64, device="cuda"),
        diagnostics=SimpleNamespace(selected_variance_mass_device=torch.ones((), device="cuda"),
                                    active_count_device=torch.tensor(1, device="cuda"))
    )
    _record_selected_energy_metric_row(
        recorder=recorder, runtime=runtime, step=0, selection=selection_input
    )
    assert len(staged) == 1
    assert staged[0]["row_type"] == "step_diagnostic"
    assert staged[0]["selected_mean_energy_fraction"] is None
    assert staged[0]["applicability"] == "deferred"
    assert staged[0]["validity"] == "deferred"
    assert staged[0]["reason"] is None


def test_selected_energy_row_omits_unavailable_non_gaussian_variance_mass() -> None:
    """Non-Gaussian estimator routes must not emit zero variance-mass telemetry."""

    staged: list[dict[str, object]] = []
    runtime = SimpleNamespace(
        selected_mean_energy_fraction_applicable_device=torch.tensor(False),
        selected_mean_energy_fraction_device=torch.tensor(0.0),
        _estimator=SimpleNamespace(
            variance_score_available=True,
            report=lambda: {},
            dimension=1,
            pre_observation_state_digest_device=torch.zeros(4, dtype=torch.int64),
            fatal_estimator_status=None,
        ),
        active_schedule_digest="active-set",
    )
    runtime._selected_energy_telemetry = lambda: (
        runtime.selected_mean_energy_fraction_applicable_device,
        runtime.selected_mean_energy_fraction_device,
        runtime._estimator,
        SimpleNamespace(fatal_selector_status=None),
        None,
    )

    def stage(row: dict[str, object], **_kwargs: object) -> None:
        staged.append(row)

    recorder = SimpleNamespace(stage_diagnostic_metric_row=stage)
    selection = SimpleNamespace(
        active_indices=torch.tensor([0]),
        diagnostics=SimpleNamespace(selected_variance_mass_device=torch.tensor(0.0), active_count_device=torch.tensor(1)),
        fatal_selector_status=None,
    )

    _record_selected_energy_metric_row(recorder=recorder, runtime=runtime, step=0, selection=selection)
    assert len(staged) == 1
    assert staged[0]["selected_mean_energy_fraction"] is None
    assert staged[0]["applicability"] == "deferred"
    assert staged[0]["validity"] == "deferred"
    assert staged[0]["reason"] is None
    assert staged[0]["variance_mass_selected"] is None
    assert staged[0]["variance_mass_applicability"] == "not_applicable"


def test_selected_energy_uses_deferred_recorder_submission_when_available() -> None:
    """Selected-energy diagnostics must not invoke the boundary recorder per step."""

    staged: list[dict[str, object]] = []

    def record_immediate(_row: dict[str, object]) -> None:
        raise AssertionError("selected-energy rows must use the deferred recorder path")

    runtime = SimpleNamespace(
        selected_mean_energy_fraction_applicable_device=torch.tensor(False),
        selected_mean_energy_fraction_device=torch.tensor(0.0),
        _estimator=SimpleNamespace(
            variance_score_available=True,
            report=lambda: {},
            dimension=1,
            pre_observation_state_digest_device=torch.zeros(4, dtype=torch.int64),
            fatal_estimator_status=None,
        ),
        active_schedule_digest="active-set",
    )
    runtime._selected_energy_telemetry = lambda: (
        runtime.selected_mean_energy_fraction_applicable_device,
        runtime.selected_mean_energy_fraction_device,
        runtime._estimator,
        SimpleNamespace(fatal_selector_status=None),
        None,
    )
    def stage(row: dict[str, object], **_kwargs: object) -> None:
        staged.append(row)

    recorder = SimpleNamespace(
        record_diagnostic_metric_row=record_immediate,
        stage_diagnostic_metric_row=stage,
    )
    selection = SimpleNamespace(
        active_indices=torch.tensor([0]),
        diagnostics=SimpleNamespace(selected_variance_mass_device=torch.tensor(0.0), active_count_device=torch.tensor(1)),
        fatal_selector_status=None,
    )

    _record_selected_energy_metric_row(recorder=recorder, runtime=runtime, step=0, selection=selection)

    assert len(staged) == 1
    assert staged[0]["completed_global_step"] == 1


def test_deferred_selected_energy_requires_pre_observation_estimator_identity() -> None:
    """Deferred diagnostic rows cannot fall back to a later host state summary."""
    runtime = SimpleNamespace(
        selected_mean_energy_fraction_applicable_device=torch.tensor(True),
        selected_mean_energy_fraction_device=torch.tensor(0.5),
        _estimator=SimpleNamespace(
            variance_score_available=True,
            report=lambda: {},
            dimension=1,
        ),
        active_schedule_digest="active-set",
    )
    runtime._selected_energy_telemetry = lambda: (
        runtime.selected_mean_energy_fraction_applicable_device,
        runtime.selected_mean_energy_fraction_device,
        runtime._estimator,
        None,
        None,
    )
    selection = SimpleNamespace(
        active_indices=torch.tensor([0]),
        diagnostics=SimpleNamespace(selected_variance_mass_device=torch.tensor(1.0)),
    )
    recorder = SimpleNamespace(
        record_diagnostic_metric_row=lambda _row: None,
        stage_diagnostic_metric_row=lambda _row, **_kwargs: None,
    )
    with pytest.raises(RuntimeError, match="pre-observation state digest"):
        _record_selected_energy_metric_row(
            recorder=recorder,
            runtime=runtime,
            step=0,
            selection=selection,
        )


@pytest.mark.cuda
def test_selected_mean_energy_fraction_zero_denominator_is_finite_unavailable(monkeypatch, tmp_path) -> None:
    _assert_real_reporting_boundary(monkeypatch, tmp_path, [0.0], [0.0])


@pytest.mark.cuda
def test_selected_mean_energy_fraction_nonfinite_selected_energy_is_finite_unavailable(monkeypatch, tmp_path) -> None:
    _assert_real_reporting_boundary(monkeypatch, tmp_path, [float("inf")], [0.0])


@pytest.mark.cuda
def test_selected_mean_energy_fraction_nonfinite_dormant_energy_is_finite_unavailable(monkeypatch, tmp_path) -> None:
    _assert_real_reporting_boundary(monkeypatch, tmp_path, [0.0], [float("nan")])


@pytest.mark.cuda
def test_selected_mean_energy_fraction_reporting_boundary_json_null_and_reason(monkeypatch, tmp_path) -> None:
    _assert_real_reporting_boundary(monkeypatch, tmp_path, [0.0], [0.0])


def test_gamma_alignment_uses_workbook_denominator() -> None:
    result = gamma_alignment_components([1.0, 1.0], [1.0, 3.0], [True, False])
    assert result == {
        "gamma_active_contribution": pytest.approx(0.5),
        "gamma_dormant_contribution": pytest.approx(1.5),
        "gamma_alignment": pytest.approx(2.0),
    }


def test_gamma_alignment_decomposes_into_active_and_dormant_terms() -> None:
    result = gamma_alignment_components(
        [1.0, 2.0, -1.0, 3.0],
        [1.0, -4.0, -1.0, 6.0],
        [True, False, True, False],
    )
    assert result["gamma_alignment"] == pytest.approx(
        result["gamma_active_contribution"] + result["gamma_dormant_contribution"]
    )


@pytest.mark.cuda
def test_selected_mean_energy_fraction_and_gamma_alignment_can_diverge() -> None:
    import torch

    high_energy_bad_direction = torch.tensor(
        [-10.0, 0.0, 0.0, 0.0], dtype=torch.float32, device="cuda"
    )
    lower_energy_good_direction = torch.tensor(
        [1.0, 1.0, 1.0, 1.0], dtype=torch.float32, device="cuda"
    )
    high_energy = _native_energy(high_energy_bad_direction[:1], high_energy_bad_direction[1:])[0].item()
    lower_energy = _native_energy(lower_energy_good_direction[:1], lower_energy_good_direction[1:])[0].item()
    bad_gamma = gamma_alignment_components(
        [1.0, 1.0, 1.0, 1.0],
        high_energy_bad_direction.detach().cpu().tolist(),
        [True, False, False, False],
    )["gamma_alignment"]
    good_gamma = gamma_alignment_components(
        [1.0, 1.0, 1.0, 1.0],
        lower_energy_good_direction.detach().cpu().tolist(),
        [True, False, False, False],
    )["gamma_alignment"]
    assert high_energy > lower_energy
    assert bad_gamma < good_gamma


def test_embedding_throughput_reconciles_algorithmic_bytes_and_section_time() -> None:
    counter = EmbeddingByteCounter()
    values = {
        "embedding_lookup_read_bytes": 10,
        "embedding_update_read_bytes": 20,
        "embedding_write_bytes": 30,
        "embedding_update_stream_bytes": 40,
        "embedding_index_bytes": 50,
        "embedding_metadata_bytes": 60,
    }
    for field, byte_count in values.items():
        counter.add(field, byte_count)
    summary = counter.summary(embedding_cuda_time_seconds=2.0)
    expected_total = sum(values.values())
    assert summary["embedding_total_traffic_bytes"] == expected_total
    assert summary["embedding_effective_throughput_bytes_per_second"] == pytest.approx(
        expected_total / 2.0
    )
    assert sum(int(summary[field]) for field in EMBEDDING_COMPONENT_FIELDS) == expected_total
    assert summary["component_sum_reconciles"] is True


def test_algorithmic_embedding_bytes_cannot_populate_hardware_bandwidth_claim() -> None:
    counter = EmbeddingByteCounter()
    counter.add("embedding_lookup_read_bytes", 128)
    summary = counter.summary(embedding_cuda_time_seconds=0.5)
    forbidden = {
        "hardware_bandwidth_bytes_per_second",
        "dram_bandwidth_bytes_per_second",
        "l2_bandwidth_bytes_per_second",
        "ncu_dram_throughput",
        "ncu_l2_throughput",
    }
    assert not (forbidden & set(summary))
    assert summary["embedding_effective_throughput_bytes_per_second"] == 256.0


def _temporal_configs(repository_root: Path) -> dict[int, list[object]]:
    root = repository_root / "configs" / "diagnostics" / "temporal_fill" / "linear_mnist"
    result: dict[int, list[object]] = {}
    for path in sorted(root.glob("*/seed*/experiment.toml")):
        config = load_and_validate_config(path)
        result.setdefault(config.experiment.seed, []).append(config)
    return result


def _active_schedule_contract_digest(config: object) -> str:
    cat = getattr(config, "cat")
    payload = {
        "protocol_id": getattr(config, "use_case").protocol_id,
        "seed": getattr(config, "experiment").seed,
        "selector": cat.selector,
        "active_ratio": cat.active_ratio,
        "warmup_steps": cat.warmup_steps,
        "schedule_child_seeds": [
            derive_seed(getattr(config, "experiment").seed, "selector", step)
            for step in range(64)
        ],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def test_temporal_estimator_active_schedule_digests_match(repository_root: Path) -> None:
    by_seed = _temporal_configs(repository_root)
    assert set(by_seed) == {0, 1, 2}
    for configs in by_seed.values():
        assert len(configs) == 6
        digests = {_active_schedule_contract_digest(config) for config in configs}
        assert len(digests) == 1
        for config in configs:
            assert config.training.epochs == 10
            assert config.training.max_steps == 0
            assert config.optimizer.learning_rate == 1.0
            assert config.optimizer.rule == "momentum"
            assert config.optimizer.momentum == 0.9
            assert config.optimizer.weight_decay == 0.0
            assert config.optimizer.weight_decay_mode == "none"
            assert config.optimizer.weight_decay_scope == "none"
            assert config.training.validation_max_batches == 0
            assert config.training.allow_tf32 is False
            assert config.training.grad_clip_norm == 0.0
            assert config.optimizer.grad_clip_scope == "none"
            assert config.training.weight_decay == 0.0
            assert config.optimizer.lr_schedule.kind == "constant"
            assert config.cat.closure == "None"
            assert config.cat.compute_level == "dense"
            assert config.cat.active_ratio == 0.1
            assert config.cat.warmup_steps == 32


def test_bounded_linear_mnist_lre_config_runs_post_warmup_sparse_step(repository_root: Path) -> None:
    """Bounded Linear-MNIST LRE config includes one post-warmup sparse step."""

    config = load_and_validate_config(
        repository_root / "configs/test-suite/linear_mnist/cat_ar0p1_lre_random_gradient_cpp/experiment.toml",
    )

    assert config.cat.warmup_steps == 32
    assert config.training.max_steps == 33
    assert config.training.max_steps > config.cat.warmup_steps
    assert config.cat.active_ratio == 0.1
    assert config.cat.estimator["name"] == "lowrank_diagonal"


class _FirewallRecorder:
    def begin_step(self, step: int) -> None:
        del step

    def end_step(self, step: int, *, outcome: str) -> None:
        del step, outcome

    def begin_section(self, section: str, step: int) -> None:
        del section, step

    def end_section(self, section: str, step: int, *, outcome: str) -> None:
        del section, step, outcome

    def record_completed_work(self, *, step: int, examples: int, tokens: int) -> None:
        del examples, tokens


class _FirewallRuntime:
    def __init__(self) -> None:
        self.estimator_input: object | None = None
        self.observation_input: object | None = None

    def begin_step(self, step: int) -> None:
        del step

    def select(self, step: int) -> str:
        del step
        return "selection"

    def write_exact_values(self, selection: str, exact: dict[str, object]) -> str:
        assert selection == "selection"
        assert exact["dense_full_gradient"] == "DIAGNOSTIC_FORBIDDEN"
        return "ACTIVE_ONLY"

    def estimate_dormant(self, selection: str, exact_active: str, *, step: int) -> str:
        del selection, step
        self.estimator_input = exact_active
        return "HISTORICAL_ESTIMATE"

    def commit_update(self, step: int) -> None:
        del step

    def observe_active(self, selection: str, exact_active: str, *, step: int) -> None:
        del selection, step
        self.observation_input = exact_active

    def end_step(self, step: int) -> None:
        del step


class _FirewallWorkload:
    dropout_modules: tuple[object, ...] = ()

    def __init__(self) -> None:
        self.applier_exact: object | None = None
        self.applier_estimate: object | None = None

    def data_to_device(self, batch: object, *, step: int) -> object:
        del step
        return batch

    def forward(self, selection: object, batch: object, *, step: int) -> str:
        del selection, batch, step
        return "prediction"

    def loss(self, prediction: object, batch: object, *, step: int) -> str:
        del prediction, batch, step
        return "loss"

    def acquire_exact(self, selection: object, loss: object, *, step: int) -> dict[str, object]:
        del selection, loss, step
        return {
            "active": "ACTIVE_ONLY",
            "dense_full_gradient": "DIAGNOSTIC_FORBIDDEN",
        }

    def prepare_optimizer_state(
        self, selection: object, exact_active: object, estimate: object, *, step: int
    ) -> None:
        del selection, exact_active, estimate, step

    def apply_update(
        self, selection: object, exact_active: object, estimate: object, *, step: int
    ) -> None:
        del selection, step
        self.applier_exact = exact_active
        self.applier_estimate = estimate


class _HostEvent:
    """Small deterministic event backend for recorder tests."""

    counter = 0

    def __init__(self) -> None:
        self.tick: int | None = None

    def record(self) -> None:
        """Record one deterministic tick."""

        self.tick = _HostEvent.counter
        _HostEvent.counter += 1

    def elapsed_time(self, other: "_HostEvent") -> float:
        """Return one deterministic elapsed value."""

        if self.tick is None or other.tick is None:
            return 0.0
        return float(other.tick - self.tick + 1)


def _ordinary_elapsed_ms(start: _HostEvent, end: _HostEvent) -> float:
    """Return fake elapsed time that preserves section-step reconciliation."""

    if start.tick is None or end.tick is None:
        return 0.0
    elapsed = end.tick - start.tick + 1
    if elapsed > 10:
        return 20.0
    return 2.0


@dataclass(frozen=True)
class _DataclassBatch:
    """Frozen object batch with tensor-like inputs."""

    inputs: object
    targets: object


class _DataclassRuntime:
    """Runtime that returns CAT selector diagnostics without device work."""

    def __init__(self) -> None:
        self._geometry = SimpleNamespace(total_coordinates=10)
        self.options = SimpleNamespace(warmup_steps=0)

    def begin_step(self, step: int) -> None:
        del step

    def select(self, step: int) -> object:
        del step
        diagnostics = SimpleNamespace(
            active_count_device=4,
            dormant_count_device=6,
            requested_candidate_count=3,
            forced_active_count=1,
            whole_unit_overshoot=0,
        )
        return SimpleNamespace(diagnostics=diagnostics)

    def write_exact_values(self, selection: object, exact: object) -> object:
        del selection
        return exact

    def estimate_dormant(self, selection: object, exact_active: object, *, step: int) -> object:
        del selection, exact_active, step
        return SimpleNamespace()

    def commit_update(self, step: int) -> None:
        del step

    def observe_active(self, selection: object, exact_active: object, *, step: int) -> None:
        del selection, exact_active, step

    def end_step(self, step: int) -> None:
        del step


class _DataclassWorkload:
    """Small workload that keeps dataclass batches intact."""

    dropout_modules: tuple[object, ...] = ()

    def __init__(self) -> None:
        self.metadata = {"planned_optimizer_steps": 1}
        self._geometry = SimpleNamespace(total_coordinates=10)
        self.provider_examples: list[int] = []

    def data_to_device(self, batch: object, *, step: int) -> object:
        del step
        return batch

    def forward(self, selection: object, batch: object, *, step: int) -> object:
        del selection, batch, step
        return object()

    def loss(self, prediction: object, batch: object, *, step: int) -> object:
        del prediction, batch, step
        return object()

    def acquire_exact(self, selection: object, loss: object, *, step: int) -> object:
        del selection, loss, step
        return object()

    def prepare_optimizer_state(
        self, selection: object, exact_active: object, estimate: object, *, step: int
    ) -> None:
        del selection, exact_active, estimate, step

    def apply_update(
        self, selection: object, exact_active: object, estimate: object, *, step: int
    ) -> None:
        del selection, exact_active, estimate, step

    def step_flops(
        self,
        *,
        step: int,
        examples: int,
        runtime: object | None,
        selection: object | None = None,
        estimate: object | None = None,
    ) -> StepFlops:
        del step, runtime, selection, estimate
        self.provider_examples.append(examples)
        sections = {section: 0 for section in CANONICAL_SECTION_IDS}
        return StepFlops(
            operation_flops={},
            operation_sections={},
            section_flops=sections,
            step_flops=0,
            physical_norm_flops=0,
        )




def test_aggregate_metric_capture_has_no_hot_step_host_read() -> None:
    capture_source = inspect.getsource(UnifiedMeasurements._capture_step_activity)
    activity_source = inspect.getsource(UnifiedMeasurements._activity_row_from_counts)

    for token in (".cpu(", ".item(", "tolist("):
        assert token not in capture_source
    assert "_aggregate_ids_selected" in activity_source




def test_temporal_fill_outputs_no_dormant_truth_artifact(repository_root: Path) -> None:
    forbidden_names = {
        "diagnostic_truth.jsonl",
        "dormant_truth.jsonl",
        "full_gradient_dormant_target.jsonl",
    }
    assert not (forbidden_names & set(ordinary_required_artifacts()))
    active_sources = [
        repository_root / "src" / "experiments" / "training.py",
        repository_root / "src" / "experiments" / "workloads" / "mnist.py",
        repository_root / "src" / "cat" / "cat.py",
        repository_root / "notebooks" / "studies" / "temporal_fill.ipynb",
    ]
    writers: list[str] = []
    for source in active_sources:
        paths = source.rglob("*") if source.is_dir() else (source,)
        for path in paths:
            if not path.is_file() or path.suffix not in {".py", ".ipynb"}:
                continue
            text = path.read_text(encoding="utf-8")
            for name in forbidden_names:
                if name in text:
                    writers.append(f"{path.relative_to(repository_root)}:{name}")
    assert writers == []


def test_nsys_fields_rejected_in_experiment_configs(repository_root: Path) -> None:
    source = (
        repository_root
        / "configs"
        / "test-suite"
        / "linear_mnist"
        / "baseline_torch"
        / "experiment.toml"
    )
    document = copy.deepcopy(resolve_extends(source, load_toml(source)))
    document["nsys"] = {"trace": ["cuda", "nvtx", "osrt"]}
    with pytest.raises(ConfigError, match="unknown key.*nsys"):
        validate_resolved_config(document, source_config=source)


def test_nsys_qualify_gpu_env_shape(repository_root: Path) -> None:
    archived = repository_root / "archive" / "gpu_environment_tasks" / "nsys" / "qualify.toml"
    if not archived.is_file():
        pytest.skip("archived Nsight qualification fixture is not part of the current repository")
    return
    document = load_toml(repository_root / "GPU_env" / "nsys" / "qualify.toml")
    assert set(document) == {"schema_version", "ops"}
    assert document["schema_version"] == "1.0"
    ops = document["ops"]
    assert set(ops) == {
        "task",
        "nsys_path",
        "trace",
        "sample",
        "cuda_memory_usage",
        "capture_range",
        "capture_range_end",
        "nvtx_capture",
        "force_overwrite",
        "export_sqlite",
        "output_root",
    }
    assert ops == {
        "task": "nsys_qualify",
        "nsys_path": "nsys",
        "trace": ("cuda", "nvtx", "osrt"),
        "sample": "none",
        "cuda_memory_usage": True,
        "capture_range": "nvtx",
        "capture_range_end": "stop",
        "nvtx_capture": "CAT_ROUTE_VALIDATION",
        "force_overwrite": True,
        "export_sqlite": True,
        "output_root": "GPU_env/nsys/qualification_artifacts",
    }


def _build_nsys_fixture(
    path: Path,
    *,
    include_sync: bool,
    include_kernels: bool = True,
    include_memcpy: bool = True,
    runtime_call: str | None = None,
    memcpy_section: str | None = None,
    memcpy_kind: str | None = None,
) -> None:
    connection = sqlite3.connect(path)
    try:
        connection.execute(
            "CREATE TABLE NVTX_EVENTS(start INTEGER, end INTEGER, text TEXT, globalTid INTEGER)"
        )
        connection.execute(
            "CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL("
            "start INTEGER, end INTEGER, deviceId INTEGER, name TEXT)"
        )
        connection.execute(
            "CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY("
            "start INTEGER, end INTEGER, deviceId INTEGER, bytes INTEGER, copyKind TEXT)"
        )
        connection.execute(
            "CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME("
            "start INTEGER, end INTEGER, name TEXT, globalTid INTEGER)"
        )
        connection.execute(
            "INSERT INTO NVTX_EVENTS VALUES(0, 1000000, 'CAT_ROUTE_VALIDATION', 7)"
        )
        connection.execute("INSERT INTO NVTX_EVENTS VALUES(100, 900000, 'CAT/STEP/0', 7)")
        for ordinal, section in enumerate(CANONICAL_SECTION_IDS):
            start = 1_000 + ordinal * 80_000
            end = start + 70_000
            connection.execute(
                "INSERT INTO NVTX_EVENTS VALUES(?, ?, ?, 7)",
                (start, end, f"CAT/SECTION/{section}"),
            )
            if include_kernels:
                connection.execute(
                    "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(?, ?, 0, ?)",
                    (start + 100, start + 200, f"kernel_{section}"),
                )
            if include_memcpy and section == "data_to_device":
                connection.execute(
                    "INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES(?, ?, 0, 256, 'HtoD')",
                    (start + 300, start + 400),
                )
            if section == memcpy_section:
                connection.execute(
                    "INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES(?, ?, 0, 128, ?)",
                    (start + 700, start + 800, memcpy_kind),
                )
            if include_sync and section == "forward":
                connection.execute(
                    "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(?, ?, "
                    "'cudaDeviceSynchronize', 7)",
                    (start + 500, start + 600),
                )
            if runtime_call is not None and section == "forward":
                connection.execute(
                    "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(?, ?, ?, 7)",
                    (start + 900, start + 1000, runtime_call),
                )
        connection.commit()
    finally:
        connection.close()


def test_nsys_summary_parses_canonical_ranges(tmp_path: Path) -> None:
    sqlite_path = tmp_path / "trace.sqlite"
    _build_nsys_fixture(sqlite_path, include_sync=False)
    summary = summarize_nsys_sqlite(sqlite_path)
    assert summary["outer_range_exactly_once"] is True
    assert summary["canonical_sections_parseable"] is True
    assert summary["canonical_section_sequences_complete"] is True
    assert summary["canonical_section_range_count"] == len(CANONICAL_SECTION_IDS)
    assert summary["single_device_observed"] is True
    assert summary["h2d_sites_reconciled"] is True
    assert summary["qualification_passed"] is True
    assert "scientific_measurement_products" not in summary


def test_nsys_attribution_without_kernel_activity_remains_unqualified(tmp_path: Path) -> None:
    """NSYS-ATTRIBUTION-001: host ranges cannot prove kernel attribution alone."""

    sqlite_path = tmp_path / "trace.sqlite"
    _build_nsys_fixture(
        sqlite_path,
        include_sync=False,
        include_kernels=False,
        include_memcpy=False,
    )

    summary = summarize_nsys_sqlite(sqlite_path)

    assert summary["cuda_activity_count"] == 0
    assert summary["qualification_passed"] is False
    assert "no_cuda_activity_observed" in summary["reasons"]


def test_nsys_attribution_requires_matching_worker_sections(tmp_path: Path) -> None:
    """NSYS-ATTRIBUTION-001: profiler and worker section evidence must agree."""

    sqlite_path = tmp_path / "trace.sqlite"
    trace_path = tmp_path / "section_trace.jsonl"
    _build_nsys_fixture(sqlite_path, include_sync=False)
    sections = list(CANONICAL_SECTION_IDS)
    sections[0], sections[1] = sections[1], sections[0]
    trace_path.write_text(
        "".join(
            json.dumps(
                {
                    "global_step": 0,
                    "section_id": section,
                    "section_outcome": "completed",
                }
            ) + "\n"
            for section in sections
        ),
        encoding="utf-8",
    )

    summary = summarize_nsys_sqlite(sqlite_path, section_trace_path=trace_path)

    assert summary["qualification_passed"] is False
    assert "worker_and_nsys_section_trace_mismatch" in summary["reasons"]


def test_nsys_detects_per_step_device_synchronize(tmp_path: Path) -> None:
    sqlite_path = tmp_path / "trace.sqlite"
    _build_nsys_fixture(sqlite_path, include_sync=True)
    summary = summarize_nsys_sqlite(sqlite_path)
    assert summary["qualification_passed"] is False
    assert summary["undeclared_per_step_synchronization_count"] == 1
    assert "undeclared_per_step_synchronization" in summary["reasons"]


@pytest.mark.parametrize(
    "api_name",
    (
        "cudaMalloc",
        "cudaMallocAsync",
        "cudaMallocManaged",
        "cudaHostAlloc",
        "cuMemAlloc",
        "cuMemAllocAsync",
        "cudaFree",
        "cudaFreeAsync",
        "cuMemFree",
        "cuMemFreeAsync",
    ),
)
def test_nsys_summary_rejects_undeclared_allocation_and_free_calls(
    tmp_path: Path,
    api_name: str,
) -> None:
    sqlite_path = tmp_path / "trace.sqlite"
    _build_nsys_fixture(sqlite_path, include_sync=False, runtime_call=api_name)
    summary = summarize_nsys_sqlite(sqlite_path)
    assert summary["qualification_passed"] is False
    assert summary["undeclared_allocator_free_call_count"] == 1
    assert "undeclared_allocator_or_free_call" in summary["reasons"]


@pytest.mark.parametrize(
    ("copy_kind", "reason"),
    (
        ("DtoH", "undeclared_d2h_transfer"),
        ("DeviceToHost", "undeclared_d2h_transfer"),
        ("DtoD", "undeclared_d2d_transfer"),
        ("DeviceToDevice", "undeclared_d2d_transfer"),
        ("mystery", "unknown_or_unclassified_transfer"),
        (None, "unknown_or_unclassified_transfer"),
    ),
)
def test_nsys_summary_rejects_undeclared_or_unknown_transfer_activity(
    tmp_path: Path,
    copy_kind: str | None,
    reason: str,
) -> None:
    sqlite_path = tmp_path / "trace.sqlite"
    _build_nsys_fixture(
        sqlite_path,
        include_sync=False,
        memcpy_section="forward",
        memcpy_kind=copy_kind,
    )
    summary = summarize_nsys_sqlite(sqlite_path)
    assert summary["qualification_passed"] is False
    assert summary["rejected_transfer_activity_count"] == 1
    assert reason in summary["reasons"]


def test_nsys_outputs_cannot_populate_timing_or_gpu_time_claims(tmp_path: Path) -> None:
    recorder = NSYSQualificationRecorder(tmp_path)
    recorder.section_trace.append(
        {
            "global_step": 0,
            "section_id": "forward",
            "section_outcome": "completed",
        }
    )
    summary = recorder.finalize(terminal_metadata=None, terminal_metrics={"speedup": 99.0})
    assert "scientific_measurement_products" not in summary
    retained = {path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*") if path.is_file()}
    assert retained == {"qualification_trace_summary.json", "section_trace.jsonl"}
    assert not any(path.startswith("timing/") or path.startswith("gpu_time/") for path in retained)


def test_no_two_product_measurement_language_remains(repository_root: Path) -> None:
    roots = (
        repository_root / "README.md",
        repository_root / "configs" / "README.md",
        repository_root / "GPU_env" / "README.md",
        repository_root / "src",
        repository_root / "scripts",
    )
    forbidden = (
        "two measurement products",
        "two-product measurement",
        "timing and flop-counting products",
        "timing and flop counting products",
    )
    hits: list[str] = []
    for root in roots:
        paths = root.rglob("*.py") if root.is_dir() else (root,)
        for path in paths:
            text = path.read_text(encoding="utf-8").lower()
            if any(phrase in text for phrase in forbidden):
                hits.append(path.relative_to(repository_root).as_posix())
    assert hits == []


def _active_flop_configs(repository_root: Path) -> list[Path]:
    paths: list[Path] = []
    for root in ("paper-suite", "test-suite", "diagnostics"):
        paths.extend((repository_root / "configs" / root).rglob("experiment.toml"))
    return sorted(paths)


def test_seed0_schema_configs_keep_one_seed0_experiment_toml(repository_root: Path) -> None:
    seed0 = [path for path in _active_flop_configs(repository_root) if "seed0" in path.parts]
    assert seed0
    for path in seed0:
        config = load_and_validate_config(path)
        assert config.experiment.seed == 0
        assert path.name == "experiment.toml"


def test_schema_configs_have_one_product_free_experiment_toml(repository_root: Path) -> None:
    flop_paths = _active_flop_configs(repository_root)
    assert flop_paths
    for path in flop_paths:
        config = load_and_validate_config(path)
        assert path.name == "experiment.toml"
        assert "measurement" not in config.raw
