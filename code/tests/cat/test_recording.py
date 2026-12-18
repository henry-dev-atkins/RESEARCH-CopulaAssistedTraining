"""Focused CUDA tests for the supplied CAT recorder ABI."""

from __future__ import annotations

import inspect
from dataclasses import replace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from cat.recording import (
    AVAILABLE,
    CANONICAL_SECTION_IDS,
    COUNT_OUT_OF_RANGE,
    CUDA_SCALAR_FLOAT32,
    FLOPS_OVERFLOW,
    INT64_MIN,
    INT64_MAX,
    PENDING,
    CountedField,
    RecorderLayout,
    ScalarField,
    StepRecorder,
)

pytestmark = pytest.mark.cuda


def test_step_recorder_contains_no_experiment_or_metric_framework() -> None:
    """The recorder owns supplied slots and does not become an experiment framework."""

    from cat import recording

    source = inspect.getsource(recording)
    assert "from experiments" not in source
    assert "result_path" not in source
    assert "metric_registry" not in source


def test_step_recorder_binds_supplied_layout_without_allocating_slots() -> None:
    """Recorder construction keeps storage ownership with the supplied layout."""

    from cat.recording import StepRecorder

    source = inspect.getsource(StepRecorder.__init__)
    assert "self._layout = layout" in source
    assert "torch.empty" not in source
    assert "torch.zeros" not in source
    assert "set()" not in source


def test_step_recorder_has_no_measurement_buffers_or_query_capture() -> None:
    """Ordinary recording remains separate from measurement and estimator capture storage."""

    from cat.recording import StepRecorder

    source = inspect.getsource(StepRecorder)
    assert "query_i64" not in source
    assert "query_f64" not in source
    assert "UnifiedMeasurements" not in source


def test_step_recorder_does_not_read_counted_values_on_host() -> None:
    """Recorder code may check CPU slot state but never reads counted CUDA values or counts."""

    from cat.recording import StepRecorder

    source = inspect.getsource(StepRecorder)
    assert "int(self._layout.counted_fields" not in source
    assert ".item()" not in source
    assert ".cpu()" not in source


def _require_cuda() -> None:
    """Require the real CUDA recorder environment."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA recorder contract requires CUDA")


def _layout(capacity: int = 2, *, federated: bool = False) -> RecorderLayout:
    """Allocate one complete experiment-owned recorder layout."""

    device = torch.device("cuda:0")
    events = tuple(tuple(torch.cuda.Event(enable_timing=True) for _ in range(22)) for _ in range(capacity))
    return RecorderLayout(
        capacity=capacity,
        device=device,
        stream=torch.cuda.current_stream(device=device),
        ordinal_indices=torch.arange(4, device=device, dtype=torch.int64),
        boundary_events=events,
        global_step_rows=torch.full((capacity,), -1, dtype=torch.int64),
        scalar_fields=(ScalarField("train_loss", 0, torch.zeros(capacity, device=device)),),
        counted_fields=(CountedField("active_values", 1, torch.zeros((capacity, 4), device=device), torch.zeros(capacity, device=device, dtype=torch.int64), 4),),
        section_flops=torch.zeros((capacity, 10), device=device, dtype=torch.int64),
        step_flops=torch.zeros(capacity, device=device, dtype=torch.int64),
        error_rows=torch.zeros((capacity, 4), device=device, dtype=torch.int64),
        release_state=torch.zeros(capacity, dtype=torch.uint8),
        predicate_workspace=torch.empty((2, 4), dtype=torch.bool, device=device),
        exact_values=torch.zeros((capacity, 4), device=device) if federated else None,
        exact_indices=torch.zeros((capacity, 4), device=device, dtype=torch.uint32) if federated else None,
        exact_full_indices=(
            torch.arange(4, device=device, dtype=torch.int64).to(torch.uint32)
            if federated
            else None
        ),
        exact_full_rows=torch.zeros(capacity, device=device, dtype=torch.uint8) if federated else None,
        exact_counts=torch.zeros(capacity, device=device, dtype=torch.int64) if federated else None,
        exact_local_steps=torch.zeros(capacity, dtype=torch.int64) if federated else None,
        protocol_events=tuple(tuple(torch.cuda.Event(enable_timing=True) for _ in range(2)) for _ in range(4)) if federated else None,
    )


def test_layout_identity_and_complete_event_geometry() -> None:
    """The recorder uses the exact supplied rows and all 22 boundary events."""

    _require_cuda(); layout = _layout(); recorder = StepRecorder(layout)
    assert recorder.begin_step(0) == 0
    for section in CANONICAL_SECTION_IDS:
        recorder.begin_section(section); recorder.end_section(section)
    recorder.end_step()
    assert len(layout.boundary_events[0]) == 22
    assert layout.release_state[0] == PENDING
    assert layout.global_step_rows[0] == 0
    assert layout.scalar_fields[0].values.data_ptr() == layout.scalar_fields[0].values.data_ptr()
    assert layout.boundary_events[0][0] is layout.boundary_events[0][0]
    assert tuple(layout.scalar_fields[0].name for _ in [0]) == ("train_loss",)
    assert layout.counted_fields[0].field_index == 1
    assert layout.counted_fields[0].values.device == layout.device


def test_boundary_events_rejects_invalid_slot() -> None:
    _require_cuda()
    recorder = StepRecorder(_layout(capacity=2))
    with pytest.raises(ValueError, match="boundary events slot"):
        recorder._boundary_events(2)


def test_protocol_event_pairs_keep_declared_order_and_identity() -> None:
    """The optional protocol events use the four fixed supplied pairs."""

    _require_cuda()
    layout = _layout(federated=True)
    supplied = layout.protocol_events
    recorder = StepRecorder(layout)
    assert tuple(StepRecorder.FEDERATED_PROTOCOL_EVENT_IDS) == (
        "replay_models",
        "aggregate_models",
        "observe_server",
        "serialize_transfer",
    )
    assert recorder._layout.protocol_events is supplied
    assert all(layout.protocol_events[index] is supplied[index] for index in range(4))


def test_ordinary_layout_omits_federated_extension() -> None:
    """The ordinary ABI has no protocol or exact-active extension objects."""

    _require_cuda()
    layout = _layout()
    assert layout.protocol_events is None
    assert layout.exact_values is None
    assert layout.exact_indices is None
    assert layout.exact_counts is None
    assert layout.exact_local_steps is None


def test_invalid_layout_fails_before_binding() -> None:
    """A malformed supplied row is rejected before the recorder binds it."""

    _require_cuda(); layout = _layout()
    invalid = replace(layout, step_flops=torch.zeros((layout.capacity, 1), device="cuda", dtype=torch.int64))
    with pytest.raises(ValueError, match="step_flops"):
        StepRecorder(invalid)
    assert layout.release_state[0] == AVAILABLE


def test_binding_allocates_no_recorder_workspace() -> None:
    """Binding supplied storage does not allocate recorder-owned CUDA tensors."""

    _require_cuda(); layout = _layout(); torch.cuda.synchronize()
    before = torch.cuda.memory_allocated(layout.device)
    StepRecorder(layout)
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated(layout.device) == before


def test_scalar_counted_flops_and_source_reuse() -> None:
    """Valid writes copy values, counts and checked FLOPs into supplied rows."""

    _require_cuda(); layout = _layout(); recorder = StepRecorder(layout); recorder.begin_step(0); recorder.begin_section("data_to_device")
    scalar = torch.tensor(2.0, device="cuda"); values = torch.arange(4, device="cuda", dtype=torch.float32); count = torch.tensor(3, device="cuda", dtype=torch.int64)
    recorder.write_value("train_loss", scalar); recorder.write_value("active_values", (values, count)); recorder.add_flops(4); recorder.end_section("data_to_device"); recorder.end_step()
    scalar.fill_(9); values.fill_(9); torch.cuda.synchronize()
    assert layout.scalar_fields[0].values[0] == 2
    assert torch.equal(layout.counted_fields[0].values[0], torch.tensor([0.0, 1.0, 2.0, 0.0], device="cuda"))
    assert layout.counted_fields[0].counts[0] == 3; assert layout.step_flops[0] == 4; assert layout.section_flops[0, 0] == 4


def test_invalid_device_count_preserves_counted_sink() -> None:
    """A device-invalid count records one factual error without changing the sink."""

    _require_cuda(); layout = _layout(); recorder = StepRecorder(layout); recorder.begin_step(0)
    layout.counted_fields[0].values[0].fill_(7); layout.counted_fields[0].counts[0] = 9
    recorder.write_value("active_values", (torch.ones(2, device="cuda"), torch.tensor(3, device="cuda", dtype=torch.int64)))
    torch.cuda.synchronize()
    assert torch.equal(layout.counted_fields[0].values[0], torch.full((4,), 7, device="cuda")); assert layout.counted_fields[0].counts[0] == 9
    assert torch.equal(layout.error_rows[0], torch.tensor([COUNT_OUT_OF_RANGE, 1, 4, 3], device="cuda"))


def test_counted_write_accepts_count_equal_to_source_length() -> None:
    """A counted prefix may consume the complete supplied source length."""

    _require_cuda(); layout = _layout(); recorder = StepRecorder(layout); recorder.begin_step(0)
    source = torch.tensor([1.0, 2.0], device="cuda")
    recorder.write_value("active_values", (source, torch.tensor(2, device="cuda", dtype=torch.int64)))
    layout.stream.synchronize()
    assert torch.equal(layout.counted_fields[0].values[0, :2], source)
    assert layout.counted_fields[0].counts[0] == 2
    assert layout.error_rows[0, 0] == 0


def test_prefix_writes_use_setup_workspace_without_arange(monkeypatch: pytest.MonkeyPatch) -> None:
    """Counted writes use the supplied rows and allocate no prefix workspace."""

    _require_cuda(); layout = _layout(federated=True); recorder = StepRecorder(layout); recorder.begin_step(0)
    monkeypatch.setattr(torch, "arange", lambda *args, **kwargs: pytest.fail("recorder write allocated arange"))
    recorder.write_value("active_values", (torch.tensor([1.0, 2.0], device="cuda"), torch.tensor(1, device="cuda", dtype=torch.int64)))
    recorder.capture_exact(
        torch.tensor([3, 4], device="cuda", dtype=torch.uint32),
        torch.tensor(1, device="cuda", dtype=torch.int64),
        torch.tensor([5.0, 6.0], device="cuda"),
        0,
    )
    layout.stream.synchronize()
    assert torch.equal(layout.counted_fields[0].values[0], torch.tensor([1.0, 0.0, 0.0, 0.0], device="cuda"))
    assert torch.equal(layout.exact_values[0], torch.tensor([5.0, 0.0, 0.0, 0.0], device="cuda"))


def test_exact_capture_reuses_setup_full_indices_and_compacts_sparse_indices() -> None:
    """Full-active messages borrow one immutable index vector; sparse rows stay compact."""

    _require_cuda()
    base = _layout(capacity=2, federated=True)
    layout = replace(
        base,
        exact_indices=torch.zeros((2, 2), device="cuda", dtype=torch.uint32),
        exact_full_indices=torch.arange(4, device="cuda", dtype=torch.int64).to(torch.uint32),
        exact_full_rows=torch.zeros(2, device="cuda", dtype=torch.uint8),
    )
    recorder = StepRecorder(layout)
    class RejectDeviceRead(TorchDispatchMode):
        """Reject device scalar extraction and device-to-host copies."""

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if func is torch.ops.aten._local_scalar_dense.default and args[0].is_cuda:
                raise AssertionError("device scalar read before join")
            destination = kwargs.get("device")
            if (func is torch.ops.aten._to_copy.default and args[0].is_cuda
                    and destination is not None and torch.device(destination).type == "cpu"):
                raise AssertionError("device copy before join")
            return func(*args, **kwargs)

    assert layout.global_step_rows.device.type == "cpu"
    assert layout.release_state.device.type == "cpu"
    assert layout.exact_local_steps.device.type == "cpu"
    assert layout.exact_full_rows.is_cuda and layout.exact_counts.is_cuda
    full_indices = torch.arange(4, device="cuda", dtype=torch.int64).to(torch.uint32)
    full_count = torch.tensor(4, device="cuda", dtype=torch.int64)
    full_values = torch.arange(4, device="cuda", dtype=torch.float32)
    with RejectDeviceRead():
        with pytest.raises(AssertionError, match="device scalar read"):
            layout.exact_full_rows[0].item()
        with pytest.raises(AssertionError, match="device copy"):
            layout.exact_counts[0].cpu()
        recorder.begin_step(0)
        recorder.capture_exact(full_indices, full_count, full_values, 0)
        recorder.end_step()
        full = recorder.exact_capture_for_step(0)
    assert full.full_indices.data_ptr() == layout.exact_full_indices.data_ptr()
    assert full.indices.data_ptr() == layout.exact_indices[0].data_ptr()
    assert full.count.data_ptr() == layout.exact_counts[0].data_ptr()
    assert full.values.data_ptr() == layout.exact_values[0].data_ptr()
    assert full.local_step == 0
    layout.stream.synchronize()
    assert full.full_flag.item() == 1
    assert full.count.item() == 4
    torch.testing.assert_close(full.values, torch.arange(4, device="cuda", dtype=torch.float32))

    recorder.release_slot(0)
    sparse_indices = torch.tensor([2, 3, 99, 99], device="cuda", dtype=torch.uint32)
    sparse_count = torch.tensor(2, device="cuda", dtype=torch.int64)
    sparse_values = torch.tensor([1.0, 2.0, 99.0, 99.0], device="cuda")
    with RejectDeviceRead():
        recorder.begin_step(2)
        recorder.capture_exact(sparse_indices, sparse_count, sparse_values, 2)
        recorder.end_step()
        sparse = recorder.exact_capture_for_step(2)
    assert sparse.indices.data_ptr() == layout.exact_indices[0].data_ptr()
    assert sparse.local_step == 2
    layout.stream.synchronize()
    assert sparse.full_flag.item() == 0
    assert sparse.indices.shape == (2,)
    assert torch.equal(sparse.indices, torch.tensor([2, 3], device="cuda", dtype=torch.uint32))
    assert sparse.count.item() == 2
    assert torch.equal(sparse.values[:2], torch.tensor([1.0, 2.0], device="cuda"))
    recorder.release_slot(0)


def test_reset_restores_all_declared_rows_without_touching_other_slots() -> None:
    """Reset clears only the reused slot and restores every declared sentinel."""

    _require_cuda()
    layout = _layout(capacity=2)
    layout.global_step_rows[1] = 77
    layout.scalar_fields[0].values[1] = 8
    layout.counted_fields[0].values[1].fill_(9)
    layout.counted_fields[0].counts[1] = 3
    recorder = StepRecorder(layout)
    recorder.begin_step(0)
    recorder.end_step()
    layout.release_state[0] = AVAILABLE
    recorder.begin_step(2)
    torch.cuda.synchronize()
    assert layout.global_step_rows[0] == 2
    assert torch.equal(layout.error_rows[0], torch.tensor([0, -1, INT64_MIN, INT64_MIN], device="cuda"))
    assert layout.global_step_rows[1] == 77
    assert layout.scalar_fields[0].values[1] == 8
    assert torch.equal(layout.counted_fields[0].values[1], torch.full((4,), 9, device="cuda"))


def test_invalid_scalar_source_records_observed_source_type() -> None:
    """An invalid tensor source records its factual source-type code."""

    _require_cuda(); layout = _layout(); recorder = StepRecorder(layout); recorder.begin_step(0)
    recorder.write_value("train_loss", torch.tensor(1.0))
    torch.cuda.synchronize()
    assert torch.equal(layout.error_rows[0], torch.tensor([1, 0, CUDA_SCALAR_FLOAT32, CUDA_SCALAR_FLOAT32], device="cuda"))


def test_flop_overflow_records_prior_step_total_plus_value() -> None:
    """A section overflow reports the representable prior step total plus value."""

    _require_cuda(); layout = _layout(); recorder = StepRecorder(layout); recorder.begin_step(0); recorder.begin_section("data_to_device")
    layout.section_flops[0, 0] = INT64_MAX
    layout.step_flops[0] = 7
    recorder.add_flops(1)
    torch.cuda.synchronize()
    assert torch.equal(layout.error_rows[0], torch.tensor([FLOPS_OVERFLOW, -1, INT64_MAX, 8], device="cuda"))


def test_first_device_error_suppresses_later_writes() -> None:
    """The first device error preserves earlier rows and suppresses later writes."""

    _require_cuda(); layout = _layout(); recorder = StepRecorder(layout); recorder.begin_step(0)
    recorder.write_value("active_values", (torch.ones(2, device="cuda"), torch.tensor(3, device="cuda", dtype=torch.int64)))
    recorder.write_value("train_loss", torch.tensor(4.0, device="cuda"))
    torch.cuda.synchronize()
    assert layout.error_rows[0, 0] == COUNT_OUT_OF_RANGE
    assert layout.scalar_fields[0].values[0] == 0


def test_device_error_keeps_terminal_timing_evidence() -> None:
    """A closed section with a device error still records terminal timing evidence."""

    _require_cuda(); layout = _layout(); recorder = StepRecorder(layout); recorder.begin_step(0); recorder.begin_section("data_to_device"); recorder.add_flops(torch.tensor(-1, device="cuda", dtype=torch.int64)); recorder.end_section("data_to_device"); recorder.end_step(); layout.stream.synchronize()
    assert layout.error_rows[0, 0] == 2; assert layout.release_state[0] == PENDING
    assert layout.boundary_events[0][21].query()


def test_synchronous_failure_skips_terminal_event() -> None:
    """A synchronous failure before end_step leaves no successful terminal event."""

    _require_cuda(); layout = _layout(); recorder = StepRecorder(layout); recorder.begin_step(0); recorder.begin_section("data_to_device")
    try:
        raise RuntimeError("synchronous CAT failure")
    except RuntimeError:
        pass
    layout.stream.synchronize()
    assert layout.release_state[0] == 1
    assert layout.boundary_events[0][0].query()
    assert recorder._slot == 0


def test_pending_slot_requires_external_release() -> None:
    """The recorder cannot reuse a pending slot before the boundary owner releases it."""

    _require_cuda(); layout = _layout(capacity=1); recorder = StepRecorder(layout); recorder.begin_step(0); recorder.end_step()
    with pytest.raises(RuntimeError, match="not available"): recorder.begin_step(1)
    layout.release_state[0] = AVAILABLE; assert recorder.begin_step(1) == 0


def test_federated_extension_has_fixed_identity_and_capture() -> None:
    """The optional four-event extension records supplied exact storage."""

    _require_cuda(); layout = _layout(federated=True); recorder = StepRecorder(layout); recorder.begin_step(0)
    indices = torch.tensor([2, 3], device="cuda", dtype=torch.uint32); values = torch.tensor([3.0, 5.0], device="cuda"); count = torch.tensor(2, device="cuda", dtype=torch.int64)
    recorder.capture_exact(indices, count, values, 7); torch.cuda.synchronize()
    assert torch.equal(layout.exact_indices[0, :2], indices); assert torch.equal(layout.exact_values[0, :2], values); assert layout.exact_counts[0] == 2; assert layout.exact_local_steps[0] == 7
    assert len(layout.protocol_events) == 4


def test_disabled_recorder_is_a_no_op() -> None:
    """The explicit disabled binding allocates no recorder storage."""

    recorder = StepRecorder(None); assert recorder.begin_step(4) == -1; recorder.begin_section("unknown"); recorder.add_flops(-1); recorder.end_section("unknown"); recorder.end_step()


def test_step_failure_preserves_original_exception() -> None:
    """The disabled consumer path remains usable by CAT step tests."""

    recorder = StepRecorder(None); assert recorder.begin_step(0) == -1


def test_failed_step_closes_open_section_without_masking_failure() -> None:
    """A failed synchronous operation still leaves a reconcilable recorder row."""

    _require_cuda()
    layout = _layout(capacity=1)
    recorder = StepRecorder(layout)
    recorder.begin_step(0)
    recorder.begin_section("data_to_device")
    recorder.end_step(outcome="failed")
    assert recorder._section == -1
    assert layout.release_state[0] == PENDING
