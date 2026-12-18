"""Real-device checks for federated capture and barrier ownership.

These tests require a prepared native extension and an explicitly assigned GPU.
They use in-memory batches to isolate the protocol from data preparation.
"""

from dataclasses import replace
import hashlib
from pathlib import Path

import pytest
import torch

from experiments.config import load_and_validate_config
from experiments import outputs, runner, training
from experiments.workloads import federated
from cat.recording import PENDING
from torch.utils._python_dispatch import TorchDispatchMode


pytestmark = pytest.mark.cuda

_CONFIG = Path("configs/test-suite/federated_cifar10_resnet18/reference_condition/experiment.toml")


class _FourClientLoader:
    """Provide two real barrier boundaries without loading prepared data."""

    steps_per_epoch = 132
    physical_barriers = (128, 132)
    barrier_steps = (32, 33)
    vision_raw_data_identity = "test-device-fixture"
    client_ids = tuple(tuple(range(client, 4 * 4224, 4)) for client in range(4))

    def __len__(self):
        return self.steps_per_epoch

    def __iter__(self):
        inputs = torch.zeros((128, 3, 32, 32), dtype=torch.float32)
        targets = torch.zeros(128, dtype=torch.int64)
        for round_id, (first, end) in enumerate(((0, 32), (32, 33))):
            for client in range(4):
                for local_step in range(first, end):
                    yield federated.FederatedBatch(
                        inputs=inputs,
                        targets=targets,
                        example_ids=self.client_ids[client][local_step * 128:(local_step + 1) * 128],
                        client_id=client,
                        round_id=round_id,
                        local_successful_step=local_step,
                        epoch=0,
                        client_start=local_step == first,
                        client_end=local_step == end - 1,
                        barrier_after=client == 3 and local_step == end - 1,
                        epoch_end_barrier=round_id == 1 and client == 3 and local_step == end - 1,
                    )


@pytest.fixture
def device_workload(tmp_path, monkeypatch):
    """Build the real federated owners and their shared ordinary recorder."""
    if not torch.cuda.is_available():
        pytest.fail("Federated device contracts require CUDA and a prepared native extension.")
    config = load_and_validate_config(_CONFIG)
    assert config.training.epochs == 100
    config = replace(config, training=replace(config.training, max_steps=132))
    assert config.training.epochs == 100
    assert config.training.max_steps == 132
    loader = _FourClientLoader()
    federated._require_federated_config(config)
    federated._validate_shortened_federated_horizon(config, loader)
    assert federated.planned_steps(config, loader) == 132
    schedule = federated._federated_snapshot_schedule(config, loader)
    assert schedule == {128: "round_0", 132: "round_1"}
    assert federated.resolve_ordinary_event_capacity(config, 132, schedule) == 128
    evaluation = [(torch.zeros((128, 3, 32, 32)), torch.zeros(128, dtype=torch.int64))]
    monkeypatch.setattr(federated, "_build_federated_data", lambda _config: (loader, evaluation))
    allocator_before = (torch.cuda.memory_allocated(), torch.cuda.max_memory_allocated())
    workload = federated.build_federated_workload(
        config, recorder_factory=runner._ordinary_recorder_factory(config, tmp_path)
    )
    allocator_after = (torch.cuda.memory_allocated(), torch.cuda.max_memory_allocated())
    coordinator = next(
        cell.cell_contents
        for cell in workload.record_completed_cat_step.__closure__
        if isinstance(cell.cell_contents, federated._FederatedCoordinator)
    )
    recorder = workload.cat_step._recorder.recorder
    assert all(owner._recorder.recorder is recorder for owner in coordinator.live_steps.values())
    assert len({id(owner) for owner in coordinator.live_steps.values()}) == 4
    assert recorder._step_recorder._layout.capacity == 128
    assert workload.snapshot_after_steps == {128: "round_0", 132: "round_1"}
    recorder.workload = workload
    assert recorder.workload is workload
    workload.bind_recorder(recorder)
    return config, workload, coordinator, recorder, (allocator_before, allocator_after)


class _PayloadReadGuard(TorchDispatchMode):
    """Reject host reads of the recorder's borrowed device payloads."""

    def __init__(self, tensors):
        super().__init__()
        self.storage = {tensor.untyped_storage().data_ptr() for tensor in tensors}
        self.active = True

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        source = args[0] if args else None
        if self.active and isinstance(source, torch.Tensor):
            if source.untyped_storage().data_ptr() in self.storage:
                if func is torch.ops.aten._local_scalar_dense.default:
                    raise AssertionError("pre-barrier payload scalar read")
                if func is torch.ops.aten._to_copy.default:
                    device = kwargs.get("device")
                    if device is not None and torch.device(device).type == "cpu":
                        raise AssertionError("pre-barrier payload host copy")
        return func(*args, **kwargs)


class _PhaseDeviceOperations(TorchDispatchMode):
    """Observe Python-dispatched CUDA operations during protocol phases."""

    def __init__(self):
        super().__init__()
        self.phase = None
        self.operations = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}

        def has_cuda(value):
            if isinstance(value, torch.Tensor):
                return value.device.type == "cuda"
            if isinstance(value, (tuple, list)):
                return any(has_cuda(item) for item in value)
            if isinstance(value, dict):
                return any(has_cuda(item) for item in value.values())
            return False

        device = kwargs.get("device")
        if self.phase is not None and (has_cuda(args) or has_cuda(kwargs)
                                       or device is not None and torch.device(device).type == "cuda"):
            self.operations.append((self.phase, str(func), torch.cuda.current_stream().cuda_stream))
        return func(*args, **kwargs)


def _terminal_metadata(root):
    resolved = b"[use_case]\nprotocol_id = 'federated_cifar10_resnet18'\n"
    outputs.write_atomic(root / "resolved.toml", resolved)
    status = outputs.initial_ordinary_status()
    outputs.write_ordinary_status(root, status)
    return outputs.OrdinaryTerminalMetadata(
        status=status, seed=0, device="cuda",
        provenance={"source_config": _CONFIG.as_posix(),
                    "resolved_toml_sha256": hashlib.sha256(resolved).hexdigest()},
    )


def _run(workload, recorder, metadata):
    return training.run_training(
        workload=workload, batches=workload.train_loader, recorder=recorder,
        cat_step=workload.cat_step, terminal_metadata=metadata, planned_steps=132,
        snapshot_after_steps=workload.snapshot_after_steps,
        snapshot_writer=workload.snapshot_writer,
    )


def test_federated_device_prebarrier_capture_completion(device_workload, monkeypatch, record_property):
    """Retain and verify real exact captures across the 128-slot checkpoint."""
    _, workload, coordinator, recorder, setup_memory = device_workload
    layout = recorder._step_recorder._layout
    payloads = (layout.exact_counts, layout.exact_full_rows, layout.exact_indices,
                layout.exact_full_indices, layout.exact_values)
    pointers = tuple(tensor.data_ptr() for tensor in payloads)
    guard = _PayloadReadGuard(payloads)
    reference_values = torch.empty_like(layout.exact_values)
    reference_indices = torch.empty_like(layout.exact_indices)
    reference_counts = torch.empty_like(layout.exact_counts)
    full_indices = torch.arange(layout.exact_values.shape[1], device="cuda", dtype=torch.int64).to(torch.uint32)
    reference_memory = (torch.cuda.memory_allocated(), torch.cuda.max_memory_allocated())
    observed = {name: 0 for name in ("capture_exact", "exact_capture_for_step",
                "record_application", "record_completed_update", "_record_observed_payload",
                "_replay_shadow", "_replay_server_observation")}
    captures = []
    original_capture = recorder.capture_exact

    def capture(indices, count, values, local_step):
        slot = recorder._step_recorder._slot
        reference_values[slot, :values.numel()].copy_(values)
        reference_indices[slot, :min(indices.numel(), reference_indices.shape[1])].copy_(
            indices[:reference_indices.shape[1]])
        reference_counts[slot].copy_(count)
        observed["capture_exact"] += 1
        return original_capture(indices, count, values, local_step)

    monkeypatch.setattr(recorder, "capture_exact", capture)
    for owner, name in [(recorder, "exact_capture_for_step"), *(
        (coordinator, name) for name in observed if name not in {"capture_exact", "exact_capture_for_step"}
    )]:
        original = getattr(owner, name)

        def forwarding(*args, _original=original, _name=name, **kwargs):
            observed[_name] += 1
            return _original(*args, **kwargs)

        monkeypatch.setattr(owner, name, forwarding)

    original_barrier = coordinator._commit_barrier
    original_materialise = coordinator._materialise_shadow_replay_message
    original_step = training.CATTrainingStep.step
    original_snapshot = recorder.record_snapshot_completion
    memory = []

    def step(*args, **kwargs):
        guard.active = True
        return original_step(*args, **kwargs)

    def materialise(message):
        if guard.active:
            assert torch.cuda.current_stream().query()
            guard.active = False
        return original_materialise(message)

    def barrier(batch):
        expected = 128 if batch.round_id == 0 else 4
        pending = [message for messages in coordinator._pending_shadow_messages.values() for message in messages]
        assert len(pending) == expected
        assert len(coordinator._pending_server_observations) == expected
        assert len(coordinator._pending_payloads) == expected
        assert tuple(tensor.data_ptr() for tensor in payloads) == pointers
        slots = list(range(expected))
        assert all(int(layout.release_state[slot]) == PENDING for slot in slots)
        assert [int(layout.global_step_rows[slot]) for slot in slots] == list(
            range(0 if batch.round_id == 0 else 128, 128 if batch.round_id == 0 else 132)
        )
        identities = [(message["local_step"], message["capture"]) for message in pending]
        memory.append((torch.cuda.memory_allocated(), torch.cuda.max_memory_allocated()))
        result = original_barrier(batch)
        assert not guard.active
        assert torch.equal(layout.exact_full_indices, full_indices)
        for slot, (local_step, captured) in zip(slots, identities):
            count = int(captured.count.item())
            assert count == int(reference_counts[slot].item())
            assert captured.local_step == local_step
            assert captured.values.data_ptr() == layout.exact_values[slot].data_ptr()
            assert captured.indices.data_ptr() == layout.exact_indices[slot].data_ptr()
            assert torch.equal(captured.values[:count], reference_values[slot, :count])
            if batch.round_id == 0:
                assert count == layout.exact_values.shape[1]
                assert int(captured.full_flag.item()) == 1
                assert captured.full_indices.data_ptr() == layout.exact_full_indices.data_ptr()
            else:
                assert 0 < count < layout.exact_values.shape[1]
                assert int(captured.full_flag.item()) == 0
                assert torch.equal(captured.indices[:count], reference_indices[slot, :count])
        captures.append((batch.round_id, [value[0] for value in identities]))
        return result

    def snapshot(*args, **kwargs):
        result = original_snapshot(*args, **kwargs)
        if kwargs["completed_global_step"] == 128:
            assert recorder._last_flushed_completed_step == 128
            assert set(range(128)).issubset(recorder._flushed_step_rows)
            assert not recorder._step_slots
            assert all(int(value) != PENDING for value in layout.release_state)
            assert tuple(tensor.data_ptr() for tensor in payloads) == pointers
            memory.append((torch.cuda.memory_allocated(), torch.cuda.max_memory_allocated()))
        return result

    monkeypatch.setattr(training.CATTrainingStep, "step", step)
    monkeypatch.setattr(coordinator, "_materialise_shadow_replay_message", materialise)
    monkeypatch.setattr(coordinator, "_commit_barrier", barrier)
    monkeypatch.setattr(recorder, "record_snapshot_completion", snapshot)
    metadata = _terminal_metadata(recorder.result_dir)
    with guard:
        with pytest.raises(AssertionError, match="scalar read"):
            layout.exact_counts[0].item()
        with pytest.raises(AssertionError, match="host copy"):
            layout.exact_counts.cpu()
        _run(workload, recorder, metadata)
    assert captures == [(0, list(range(32)) * 4), (1, [32] * 4)]
    assert all(count >= 132 for count in observed.values())
    record_property("pretrajectory_before_and_after_builder_allocated_peak_bytes", repr(setup_memory))
    record_property("pretrajectory_after_reference_allocated_peak_bytes", repr(reference_memory))
    record_property("trajectory_queue_checkpoint_queue_allocated_peak_bytes", repr(memory))
    record_property("capture_storage_bytes", sum(t.numel() * t.element_size() for t in payloads))
    record_property("test_reference_storage_bytes", sum(
        t.numel() * t.element_size() for t in (reference_values, reference_indices, reference_counts, full_indices)
    ))


@pytest.mark.parametrize("failure", [None, "replay", "observe"])
def test_federated_device_current_stream_replay_and_rollback(device_workload, monkeypatch, record_property, failure):
    """Check real protocol event order and preserve the first committed barrier."""
    _, workload, coordinator, recorder, setup_memory = device_workload
    layout = recorder._step_recorder._layout
    metadata = _terminal_metadata(recorder.result_dir)
    original_phase = coordinator._measure_protocol_phase
    original_barrier = coordinator._commit_barrier
    original_writer = workload.snapshot_writer
    original_join = coordinator._synchronise_protocol_work_for_rollback
    original_restore = federated._load_flat_parameters
    phase_calls = []
    committed = []
    saved = {}
    joins = []
    restores = []
    replay_calls = []
    observe_calls = []
    device_operations = _PhaseDeviceOperations()
    injected = RuntimeError(f"injected {failure} failure")
    if failure is not None and not callable(getattr(torch.cuda, "_sleep", None)):
        pytest.fail("Pending-work rollback requires torch.cuda._sleep.")
    marker = torch.cuda.Event()
    marker_pending = []
    storage = (layout.exact_values, layout.exact_indices, layout.exact_counts,
               layout.exact_full_rows, layout.exact_full_indices)
    pointers = tuple(tensor.data_ptr() for tensor in storage)
    recorder_stream = layout.stream.cuda_stream

    def inject_pending_work():
        assert torch.cuda.current_stream().cuda_stream == recorder_stream
        torch.cuda._sleep(20_000_000)
        marker.record()
        assert not marker.query(), "rollback marker completed before injection"
        marker_pending.append(True)
        raise injected

    for client_id, owner in coordinator.shadow_steps.items():
        original_post = owner._post_acquisition

        def replay_post(step, *args, _client=client_id, _original=original_post, **kwargs):
            stream = torch.cuda.current_stream().cuda_stream
            assert stream == recorder_stream
            replay_calls.append((coordinator.current_batch.round_id, _client, step, stream))
            result = _original(step, *args, **kwargs)
            assert torch.cuda.current_stream().cuda_stream == stream
            if failure == "replay" and coordinator.current_batch.round_id == 1 and _client == 1:
                inject_pending_work()
            return result

        monkeypatch.setattr(owner, "_post_acquisition", replay_post)

    server = coordinator._server_estimator
    original_observe = server.observe

    def observe(*args, **kwargs):
        stream = torch.cuda.current_stream().cuda_stream
        assert stream == recorder_stream
        observe_calls.append((coordinator.current_batch.round_id, kwargs["step"], stream))
        result = original_observe(*args, **kwargs)
        assert torch.cuda.current_stream().cuda_stream == stream
        if failure == "observe" and coordinator.current_batch.round_id == 1:
            inject_pending_work()
        return result

    monkeypatch.setattr(server, "observe", observe)

    def phase(name, function, *args, **kwargs):
        stream = torch.cuda.current_stream().cuda_stream

        def operation(*inner_args, **inner_kwargs):
            assert torch.cuda.current_stream().cuda_stream == stream
            device_operations.phase = (coordinator.current_batch.round_id, name)
            try:
                return function(*inner_args, **inner_kwargs)
            finally:
                device_operations.phase = None

        try:
            return original_phase(name, operation, *args, **kwargs)
        finally:
            events = coordinator._protocol_phase_events[name]
            assert events
            assert events[-1] == recorder.protocol_events()[coordinator._PROTOCOL_PHASES.index(name)]
            phase_calls.append((coordinator.current_batch.round_id, name, stream, events[-1]))

    def barrier(batch):
        weights = coordinator._client_examples
        total = sum(weights.values())
        expected = torch.zeros_like(coordinator._pre_round_parameters, dtype=torch.float64)
        for client in range(4):
            expected.add_(coordinator._client_parameters[client].to(torch.float64) * weights[client])
        expected = (expected / total).to(torch.float32)
        result = original_barrier(batch)
        assert torch.equal(federated._flat_parameters(coordinator.server_model), expected)
        rows = coordinator.replay_parameter_digests[-4:]
        assert {row["client_id"] for row in rows} == set(range(4))
        assert all(row["equal"] and row["client_parameter_sha256"] == row["replay_parameter_sha256"]
                   for row in rows)
        calls = [entry for entry in phase_calls if entry[0] == batch.round_id]
        assert [entry[1] for entry in calls] == ["replay_models", "observe_server", "aggregate_models", "serialize_transfer"]
        assert len({entry[2] for entry in calls}) == 1
        for _, name, stream, _ in calls:
            operations = [entry for entry in device_operations.operations if entry[0] == (batch.round_id, name)]
            assert operations
            assert all(entry[2] == stream == recorder_stream for entry in operations)
        for _, _, _, (start, end) in calls:
            assert start.elapsed_time(end) >= 0
        for previous, following in zip(calls, calls[1:]):
            assert previous[3][1].elapsed_time(following[3][0]) >= 0
        assert tuple(tensor.data_ptr() for tensor in storage) == pointers
        count = int(server.observation_count_device.item())
        assert count == (128 if batch.round_id == 0 else 132)
        counts = federated._federated_phase_observation_counts(count, 128, becomes_partially_active=True)
        assert counts == {"warmup_observation_count": 128, "sparse_observation_count": count - 128}
        committed.append((batch.round_id, torch.cuda.memory_allocated(), torch.cuda.max_memory_allocated()))
        return result

    def writer(*args, **kwargs):
        result = original_writer(*args, **kwargs)
        if kwargs["global_step"] == 128:
            saved["files"] = {path: path.read_bytes() for path in (recorder.result_dir / "snapshots").rglob("*")
                              if path.is_file()}
            saved["server"] = federated._flat_parameters(coordinator.server_model).clone()
            saved["protocol_rows"] = tuple(coordinator.counter.protocol_work)
            saved["estimator"] = {name: getattr(server, name).detach().clone()
                                  for name in ("mu", "D", "U_storage", "factor_width", "observation_count_device")}
        return result

    def join():
        assert marker_pending == [True]
        result = original_join()
        assert marker.query()
        joins.append(True)
        return result

    def restore(*args, **kwargs):
        if marker_pending:
            assert joins == [True]
            assert marker.query()
            restores.append(True)
        return original_restore(*args, **kwargs)

    monkeypatch.setattr(coordinator, "_measure_protocol_phase", phase)
    monkeypatch.setattr(coordinator, "_commit_barrier", barrier)
    monkeypatch.setattr(coordinator, "_synchronise_protocol_work_for_rollback", join)
    monkeypatch.setattr(federated, "_load_flat_parameters", restore)
    monkeypatch.setattr(workload, "snapshot_writer", writer)

    with device_operations:
        if failure is None:
            _run(workload, recorder, metadata)
        else:
            with pytest.raises(RuntimeError) as caught:
                _run(workload, recorder, metadata)
    if failure is None:
        assert [round_id for round_id, _, _ in committed] == [0, 1]
        assert coordinator.completed_rounds == 2
        assert [(round_id, client, step) for round_id, client, step, _ in replay_calls] == (
            [(0, client, step) for client in range(4) for step in range(32)]
            + [(1, client, 32) for client in range(4)]
        )
        assert [(round_id, step) for round_id, step, _ in observe_calls] == (
            [(0, step) for step in range(128)] + [(1, step) for step in range(128, 132)]
        )
    else:
        if failure == "replay":
            assert "client_id=1" in str(caught.value)
            assert caught.value.__cause__ is injected
            assert (1, 1, 32, recorder_stream) in replay_calls
        else:
            assert caught.value is injected
            assert (1, 128, recorder_stream) in observe_calls
        assert marker_pending == [True]
        assert joins == [True]
        assert restores
        assert [round_id for round_id, _, _ in committed] == [0]
        assert coordinator.completed_rounds == 1
        assert tuple(coordinator.counter.protocol_work) == saved["protocol_rows"]
        assert torch.equal(federated._flat_parameters(coordinator.server_model), saved["server"])
        assert all(torch.equal(getattr(server, name), value) for name, value in saved["estimator"].items())
        assert int(server.observation_count_device.item()) == 128
        assert {path: path.read_bytes() for path in saved["files"]} == saved["files"]
        assert set((recorder.result_dir / "snapshots").rglob("*.pt")) == {
            path for path in saved["files"] if path.suffix == ".pt"
        }
        assert tuple(tensor.data_ptr() for tensor in storage) == pointers
    record_property("pretrajectory_before_and_after_builder_allocated_peak_bytes", repr(setup_memory))
    record_property("commit_allocated_and_peak_bytes", repr(committed))
    record_property("final_allocated_bytes", torch.cuda.memory_allocated())
    record_property("capture_storage_bytes", sum(t.numel() * t.element_size() for t in storage))
