"""Native full-control reference route tests."""

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cat.kernels.build import ensure_lowrank_extension_loaded
from cat.kernels.registration import require_registered_ops
from cat.optimisers.base import SparseUpdateApplier
from experiments.workloads._reference import (
    apply_native_full_control,
    _baseline_geometry,
    build_native_full_control_state,
)


pytestmark = pytest.mark.cuda


class _ConfigTable(dict[str, Any]):
    """Provide the mapping and attribute views used by resolved config records."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


def _load_native_sgd() -> None:
    """Load the native SGD operation required by the full-control route."""

    ensure_lowrank_extension_loaded(
        ".", os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions")
    )
    require_registered_ops(("compact_indexed_sgd_update_trusted_",))


def _config() -> SimpleNamespace:
    """Return the minimal resolved config fields used by native full control."""

    return SimpleNamespace(
        training=_ConfigTable(
            update_rule="sgd",
            learning_rate=0.1,
            weight_decay=0.0,
            grad_clip_norm=0.0,
            lr_schedule=_ConfigTable(kind="constant"),
        ),
        optimizer=_ConfigTable(
            weight_decay_mode="none",
            weight_decay_scope="none",
            grad_clip_scope="none",
        ),
        use_case=SimpleNamespace(
            name="native_full_control_test",
            protocol_id="native_full_control_test",
        ),
    )


def test_native_full_control_prepares_and_applies_exact_source_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prove native full control closes one exact-only guarded transaction."""

    _load_native_sgd()
    model = torch.nn.Linear(2, 1, bias=False, device="cuda")
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1.0, 3.0]], dtype=torch.float32, device="cuda"))
    config = _config()
    parameter_map = _baseline_geometry(model, config, model_name="tiny_linear")
    state = build_native_full_control_state(config, model, parameter_map)
    original = SparseUpdateApplier.apply_global_native_indexed
    calls: list[dict[str, Any]] = []

    def spy(
        self: SparseUpdateApplier,
        global_indices: Any,
        count_device: Any,
        values: Any,
        *,
        source: Any,
        semantics: Any,
        conditional_variance: Any | None = None,
        segment_descriptor: Any,
        segment_id: int,
    ) -> None:
        """Record source declarations before dispatching the real native call."""

        calls.append(
            {
                "source": source,
                "semantics": semantics,
                "segment_descriptor": segment_descriptor,
                "segment_id": segment_id,
            }
        )
        original(
            self,
            global_indices,
            count_device,
            values,
            source=source,
            semantics=semantics,
            conditional_variance=conditional_variance,
            segment_descriptor=segment_descriptor,
            segment_id=segment_id,
        )

    monkeypatch.setattr(SparseUpdateApplier, "apply_global_native_indexed", spy)

    apply_native_full_control(
        state,
        torch.tensor([2.0, -4.0], dtype=torch.float32, device="cuda"),
        completed_optimizer_steps=0,
        planned_optimizer_steps=4,
    )
    torch.cuda.synchronize()

    assert state.optimizer_applier._logical_step is None
    assert [call["source"] for call in calls] == ["exact"]
    assert calls[0]["semantics"] is None
    assert calls[0]["segment_descriptor"] is state.active_segment_descriptor
    torch.testing.assert_close(
        model.weight.detach().reshape(-1),
        torch.tensor([0.8, 3.4], dtype=torch.float32, device="cuda"),
    )


def test_native_full_control_keeps_partial_failure_without_rollback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A later parameter failure leaves the earlier native mutation visible."""

    _load_native_sgd()

    class TwoParameterModel(torch.nn.Module):
        """Small two-segment model for ordered native application."""

        def __init__(self) -> None:
            super().__init__()
            self.first = torch.nn.Linear(1, 1, bias=False, device="cuda")
            self.second = torch.nn.Linear(1, 1, bias=False, device="cuda")
            with torch.no_grad():
                self.first.weight.fill_(1.0)
                self.second.weight.fill_(2.0)

    model = TwoParameterModel().cuda()
    config = _config()
    geometry = _baseline_geometry(model, config, model_name="two_parameter")
    state = build_native_full_control_state(config, model, geometry)
    original = SparseUpdateApplier.apply_global_native_indexed

    def fail_after_first(
        self: SparseUpdateApplier,
        *args: Any,
        segment_id: int,
        **kwargs: Any,
    ) -> None:
        """Inject a device failure after the first segment has applied."""

        original(self, *args, segment_id=segment_id, **kwargs)
        if segment_id == 0:
            self.fatal_selector_status.fill_(81)

    monkeypatch.setattr(SparseUpdateApplier, "apply_global_native_indexed", fail_after_first)

    apply_native_full_control(
        state,
        torch.tensor([1.0, 1.0], dtype=torch.float32, device="cuda"),
        completed_optimizer_steps=0,
        planned_optimizer_steps=2,
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(model.first.weight, torch.tensor([[0.9]], device="cuda"))
    torch.testing.assert_close(model.second.weight, torch.tensor([[2.0]], device="cuda"))
    assert int(state.fatal_selector_status.item()) == 81
    assert state.optimizer_applier._logical_step is None


def test_native_dense_all_success_cuda() -> None:
    """Every successful device commit advances the confirmed prefix."""
    _load_native_sgd()
    require_registered_ops(("commit_cat_step_out",))
    model = torch.nn.Linear(1, 1, bias=False, device="cuda")
    config = _config()
    state = build_native_full_control_state(
        config, model, _baseline_geometry(model, config, model_name="linear")
    )
    for step in range(3):
        state.commit(step)
    torch.cuda.current_stream().synchronize()
    report = state.report()
    assert report["completed_global_step"] == 3
    assert report["first_failed_step"] == -1
    assert report["runtime_error"] is None
    assert report["estimator_error"] is None


@pytest.mark.parametrize("latch", ["fatal_selector_status", "fatal_estimator_status"])
def test_native_dense_first_failure_cuda(latch: str) -> None:
    """A failure at the first commit prevents all later commits advancing."""
    _load_native_sgd()
    require_registered_ops(("commit_cat_step_out",))
    model = torch.nn.Linear(1, 1, bias=False, device="cuda")
    config = _config()
    state = build_native_full_control_state(
        config, model, _baseline_geometry(model, config, model_name="linear")
    )
    getattr(state, latch).fill_(81)
    for step in range(3):
        state.commit(step)
    torch.cuda.current_stream().synchronize()
    report = state.report()
    assert report["completed_global_step"] == 0
    assert report["first_failed_step"] == 0
    assert report["runtime_error"] == (81 if latch == "fatal_selector_status" else None)
    assert report["estimator_error"] == (81 if latch == "fatal_estimator_status" else None)


@pytest.mark.parametrize("latch", ["fatal_selector_status", "fatal_estimator_status"])
def test_native_dense_confirmed_prefix_cuda(monkeypatch: pytest.MonkeyPatch, latch: str) -> None:
    """The real commit retains the prior prefix after a partial native update."""
    _load_native_sgd()
    require_registered_ops(("commit_cat_step_out",))
    model = torch.nn.Sequential(
        torch.nn.Linear(1, 1, bias=False, device="cuda"),
        torch.nn.Linear(1, 1, bias=False, device="cuda"),
    )
    with torch.no_grad():
        model[0].weight.fill_(1.0)
        model[1].weight.fill_(2.0)
    config = _config()
    state = build_native_full_control_state(config, model, _baseline_geometry(model, config, model_name="two"))
    values = torch.ones(2, dtype=torch.float32, device="cuda")
    apply_native_full_control(state, values, completed_optimizer_steps=0, planned_optimizer_steps=3)
    state.commit(0)
    original = SparseUpdateApplier.apply_global_native_indexed

    def fail_after_first(self, *args, segment_id, **kwargs):
        original(self, *args, segment_id=segment_id, **kwargs)
        if segment_id == 0:
            getattr(state, latch).fill_(81)

    monkeypatch.setattr(SparseUpdateApplier, "apply_global_native_indexed", fail_after_first)
    apply_native_full_control(state, values, completed_optimizer_steps=1, planned_optimizer_steps=3)
    state.commit(1)
    state.commit(2)
    torch.cuda.current_stream().synchronize()
    report = state.report()
    assert report["completed_global_step"] == 1
    assert report["first_failed_step"] == 1
    assert report["runtime_error" if latch == "fatal_selector_status" else "estimator_error"] == 81
    torch.testing.assert_close(model[0].weight, torch.tensor([[0.8]], device="cuda"))
    torch.testing.assert_close(model[1].weight, torch.tensor([[1.9]], device="cuda"))


def test_native_dense_checkpoint_failure_cuda(tmp_path) -> None:
    """A real recorder joins native failure before snapshot publication."""
    from experiments.measurements import UnifiedMeasurements
    from experiments.outputs import initial_ordinary_status, load_ordinary_status
    from experiments.runner import _finalize_worker_failure
    from experiments.training import run_training
    from tests.experiments.test_training_sections import _terminal_metadata, _Workload

    _load_native_sgd()
    require_registered_ops(("commit_cat_step_out",))
    model = torch.nn.Linear(1, 1, device="cuda")
    config = _config()
    state = build_native_full_control_state(config, model, _baseline_geometry(model, config, model_name="linear"))
    workload = _Workload(planned_steps=3)
    workload.model = model
    workload.native_control = state
    original = workload.apply_update

    def fail_update(selection, exact_active, estimate, *, step):
        result = original(selection, exact_active, estimate, step=step)
        if step == 1:
            state.fatal_selector_status.fill_(81)
        return result

    workload.apply_update = fail_update
    recorder = UnifiedMeasurements(tmp_path, event_capacity=3, workload=workload)
    snapshots = []
    with pytest.raises(RuntimeError, match="failed|confirmed") as failure:
        run_training(workload=workload, batches=[0, 1, 2], recorder=recorder,
                     planned_steps=3, terminal_metadata=_terminal_metadata(),
                     snapshot_after_steps={2: "checkpoint"},
                     snapshot_writer=lambda **kwargs: snapshots.append(kwargs))
    assert recorder._native_dense_confirmed == 1
    assert recorder._last_flushed_completed_step == 1
    _finalize_worker_failure(
        tmp_path, status=initial_ordinary_status(), exception=failure.value,
        completed_global_step=recorder._native_dense_confirmed - 1,
    )
    assert load_ordinary_status(tmp_path).completed_global_step == 0
    assert not (tmp_path / "cat_execution_report.json").exists()
    assert not snapshots
    assert not (tmp_path / "snapshots").exists()
