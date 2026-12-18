"""Host checks for federated capture ownership and publication."""

import hashlib
import json
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from cat import recording
from cat.options import ConstantSchedule, OptimizerOptions
from experiments import outputs, training
from experiments.measurements import UnifiedMeasurements
from experiments.outputs import initial_ordinary_status, load_ordinary_status, write_ordinary_status
from experiments.workloads import federated
from experiments.workloads import _reference


class _Event:
    def __init__(self):
        self.records = 0

    def record(self):
        self.records += 1

    def synchronize(self):
        """Match the CUDA event boundary used by the connected host fixture."""
        return None

    def elapsed_time(self, other):
        """Return the deterministic host duration for two recorded events."""
        if not isinstance(other, _Event):
            raise TypeError("event duration requires an event")
        return 1.0


def _layout(capacity=128):
    events = tuple(tuple(_Event() for _ in range(22)) for _ in range(capacity))
    return recording.RecorderLayout(
        capacity=capacity, device=torch.device("cpu"), stream=None,
        ordinal_indices=torch.arange(4, dtype=torch.int64), boundary_events=events,
        global_step_rows=torch.full((capacity,), -1, dtype=torch.int64),
        scalar_fields=(), counted_fields=(),
        section_flops=torch.zeros((capacity, 10), dtype=torch.int64),
        step_flops=torch.zeros(capacity, dtype=torch.int64),
        error_rows=torch.zeros((capacity, 4), dtype=torch.int64),
        release_state=torch.zeros(capacity, dtype=torch.uint8),
        predicate_workspace=torch.empty((2, 4), dtype=torch.bool),
        exact_values=torch.zeros((capacity, 4), dtype=torch.float32),
        exact_indices=torch.zeros((capacity, 2), dtype=torch.uint32),
        exact_full_indices=torch.arange(4, dtype=torch.int64).to(torch.uint32),
        exact_full_rows=torch.zeros(capacity, dtype=torch.uint8),
        exact_counts=torch.zeros(capacity, dtype=torch.int64),
        exact_local_steps=torch.zeros(capacity, dtype=torch.int64),
        protocol_events=tuple((_Event(), _Event()) for _ in range(4)),
        estimate_events=tuple((_Event(), _Event()) for _ in range(capacity)),
        observe_events=tuple((_Event(), _Event()) for _ in range(capacity)),
    )


def test_cpu_layout_validation_rejects_cpu():
    with pytest.raises(ValueError, match="CUDA"):
        recording.StepRecorder(_layout(1))


def test_real_capture_physical_slots_and_lifetime(tmp_path, monkeypatch):
    layout = _layout()
    monkeypatch.setattr(recording, "_validate_layout", lambda layout: None)
    sink = recording.StepRecorder(layout)
    measurements = UnifiedMeasurements(tmp_path, event_capacity=128, event_factory=_Event,
                                       synchronizer=lambda: None, elapsed_ms=lambda a, b: 0.0)
    measurements._step_recorder = sink
    measurements.begin_trajectory()
    assert layout.global_step_rows.device.type == "cpu"
    assert layout.release_state.device.type == "cpu"
    assert layout.exact_local_steps.device.type == "cpu"
    with pytest.raises(RuntimeError, match="no row"):
        sink.exact_capture_for_step(0)
    for physical in range(128):
        assert measurements.begin_step(physical) == physical
        if physical == 0:
            with pytest.raises(RuntimeError, match="not closed"):
                sink.exact_capture_for_step(physical)
        local = physical % 32
        count = 4 if physical % 2 == 0 else 2
        indices = torch.arange(count, dtype=torch.int64).to(torch.uint32)
        measurements.capture_exact(indices, torch.tensor(count), torch.arange(count, dtype=torch.float32), local)
        for section in recording.CANONICAL_SECTION_IDS:
            measurements.begin_section(section, physical)
            measurements.end_section(section, physical, outcome="completed")
        measurements.end_step(physical, outcome="completed")
    assert layout.exact_local_steps[[0, 32, 64, 96]].tolist() == [0, 0, 0, 0]
    guarded_storage = (layout.exact_full_rows, layout.exact_counts, layout.exact_indices,
                       layout.exact_full_indices, layout.exact_values)
    originals = {name: getattr(torch.Tensor, name) for name in (
        "__int__", "__bool__", "__float__", "__index__", "item", "tolist", "cpu", "numpy", "to",
    )}

    def guarded(name):
        def read(tensor, *args, **kwargs):
            address = tensor.data_ptr()
            if any(storage.data_ptr() <= address < storage.data_ptr() + storage.numel() * storage.element_size()
                   for storage in guarded_storage):
                raise AssertionError("device payload read before barrier")
            return originals[name](tensor, *args, **kwargs)
        return read

    with monkeypatch.context() as guard:
        for name in originals:
            guard.setattr(torch.Tensor, name, guarded(name))
        for source in (layout.exact_full_rows[0], layout.exact_counts[0],
                       layout.exact_indices[0, 0], layout.exact_full_indices[0], layout.exact_values[0, 0]):
            for name in originals:
                with pytest.raises(AssertionError, match="device payload read"):
                    getattr(source, name)()
            with pytest.raises(AssertionError, match="device payload read"):
                source.to("cpu")
        captures = [measurements.exact_capture_for_step(step) for step in range(128)]
    assert len({capture.values.data_ptr() for capture in captures}) == 128
    with pytest.raises(RuntimeError, match="available"):
        sink.begin_step(128)
    with pytest.raises(RuntimeError, match="no row"):
        sink.exact_capture_for_step(128)
    assert captures[0].local_step == 0
    assert captures[0].full_flag.item() == 1 and captures[1].full_flag.item() == 0
    assert captures[0].full_indices.data_ptr() == layout.exact_full_indices.data_ptr()
    assert captures[1].indices.data_ptr() == layout.exact_indices[1].data_ptr()
    sink.release_slot(0)
    with pytest.raises(RuntimeError, match="not closed"):
        sink.exact_capture_for_step(0)
    assert sink.begin_step(128) == 0


def test_real_recorder_physical_and_local_identities(tmp_path, monkeypatch):
    """Four local step-zero transactions own four physical recorder rows."""
    layout = _layout(4)
    monkeypatch.setattr(recording, "_validate_layout", lambda layout: None)
    sink = recording.StepRecorder(layout)
    measurements = UnifiedMeasurements(tmp_path, event_capacity=4, event_factory=_Event,
                                       synchronizer=lambda: None, elapsed_ms=lambda a, b: 0.0)
    measurements._step_recorder = sink
    measurements.begin_trajectory()
    captured = []
    real_capture = recording.StepRecorder.capture_exact

    def observe_capture(self, *args):
        captured.append((self, args[-1]))
        return real_capture(self, *args)

    monkeypatch.setattr(recording.StepRecorder, "capture_exact", observe_capture)
    bindings = [federated._FederatedRecorderBinding(measurements, client_id=client)
                for client in range(4)]
    for client, binding in enumerate(bindings):
        binding.prepare(physical_step=client, client_id=client, local_step=0)
        assert binding.begin_step(0) == client
        binding.capture_exact(torch.tensor([0], dtype=torch.uint32), torch.tensor(1),
                              torch.tensor([float(client)]), 0)
        for section in recording.CANONICAL_SECTION_IDS:
            binding.begin_section(section, 0)
            binding.end_section(section, 0, outcome="completed")
        binding.end_step(0, outcome="completed")
    assert captured == [(sink, 0)] * 4
    assert layout.global_step_rows.tolist() == [0, 1, 2, 3]
    assert layout.exact_local_steps.tolist() == [0, 0, 0, 0]
    for slot in range(4):
        assert len(layout.protocol_events[slot]) == 2
        assert layout.protocol_events[slot][0] is not layout.protocol_events[slot][1]
        assert [event.records for event in layout.boundary_events[slot]] == [1] * 22
        assert [event.records for event in layout.protocol_events[slot]] == [0, 0]
    coordinator = federated._FederatedCoordinator.__new__(federated._FederatedCoordinator)
    coordinator.runtime = object()
    coordinator.shadow_step = object()
    coordinator.shadow_steps = {client: object() for client in range(4)}
    coordinator._recorder = measurements
    coordinator._pending_shadow_messages = {}
    payloads = (layout.exact_full_rows, layout.exact_counts, layout.exact_indices,
                layout.exact_full_indices, layout.exact_values)
    methods = ("__int__", "__bool__", "item", "tolist", "cpu", "numpy", "to")
    originals = {name: getattr(torch.Tensor, name) for name in methods}

    def guarded(name):
        def read(tensor, *args, **kwargs):
            address = tensor.data_ptr()
            if any(value.data_ptr() <= address < value.data_ptr() + value.numel() * value.element_size()
                   for value in payloads):
                raise AssertionError("device payload read before barrier")
            return originals[name](tensor, *args, **kwargs)
        return read

    with monkeypatch.context() as guard:
        for name in methods:
            guard.setattr(torch.Tensor, name, guarded(name))
        for payload in payloads:
            for name in methods:
                with pytest.raises(AssertionError, match="device payload read"):
                    getattr(payload, name)()
        captures = [measurements.exact_capture_for_step(step) for step in range(4)]
        for client in range(4):
            coordinator.current_batch = SimpleNamespace(client_id=client, local_successful_step=0)
            coordinator._replay_shadow(SimpleNamespace(active_indices=torch.tensor([0])),
                                       SimpleNamespace(values=torch.tensor([float(client)])), None,
                                       global_step=client)
    assert [capture.local_step for capture in captures] == [0] * 4
    for client in range(4):
        pending = coordinator._pending_shadow_messages[client][0]
        assert pending["capture"].values.data_ptr() == captures[client].values.data_ptr()
        materialised = coordinator._materialise_shadow_replay_message(pending)
        assert materialised["local_step"] == 0
        torch.testing.assert_close(materialised["exact_values"], torch.tensor([float(client)]))
    with pytest.raises((ValueError, RuntimeError)):
        bindings[0].prepare(physical_step=4, client_id=1, local_step=1)
    bindings[0].prepare(physical_step=4, client_id=0, local_step=1)
    with pytest.raises((ValueError, RuntimeError)):
        bindings[0].begin_step(0)
    with pytest.raises(RuntimeError, match="slot|available|unflushed"):
        bindings[0].begin_step(1)


def test_nonfederated_status_unchanged(tmp_path):
    """An ordinary status does not acquire federated protocol fields."""
    status = initial_ordinary_status()
    write_ordinary_status(tmp_path, status)
    before = (tmp_path / "status.json").read_bytes()
    payload = json.loads(before)
    assert "completed_round" not in payload
    assert "client_local_prefix" not in payload
    write_ordinary_status(tmp_path, load_ordinary_status(tmp_path))
    assert (tmp_path / "status.json").read_bytes() == before


@pytest.mark.parametrize(
    "change",
    [
        {"completed_round": -1, "client_local_prefix": {"0": 1, "1": 0, "2": 0, "3": 0}},
        {"completed_round": 0, "client_local_prefix": {"0": 0, "1": 0, "2": 0}},
        {"completed_round": 0, "client_local_prefix": {"0": -1, "1": 0, "2": 0, "3": 0}},
        {"completed_round": True, "client_local_prefix": {"0": 0, "1": 0, "2": 0, "3": 0}},
    ],
)
def test_federated_status_rejects_invalid_identity(tmp_path, change):
    """The real reader rejects contradictory or malformed client prefixes."""
    from experiments.outputs import ExistingResultError

    payload = {
        "format": "cat_status", "state": "failed", "completed_global_step": 0,
        "failure_stage": "training", "failed_section": None,
        "exception_type": "ValueError", "exception_message": "failed round",
        **change,
    }
    (tmp_path / "status.json").write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises((ExistingResultError, ValueError)):
        load_ordinary_status(tmp_path)


@pytest.mark.parametrize("state", ["running", "failed", "completed"])
def test_federated_status_round_trip(tmp_path, state):
    """The real status reader and writer retain every committed client prefix."""
    payload = {
        "format": "cat_status", "state": state, "completed_global_step": 5,
        "completed_round": 1,
        "client_local_prefix": {"0": 2, "1": 2, "2": 0, "3": 0},
        "failure_stage": "training" if state == "failed" else None,
        "failed_section": None,
        "exception_type": "ValueError" if state == "failed" else None,
        "exception_message": "failed round" if state == "failed" else None,
    }
    path = tmp_path / "status.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    status = load_ordinary_status(tmp_path)
    write_ordinary_status(tmp_path, status)
    assert json.loads(path.read_text(encoding="utf-8")) == payload


def _owner_bound_callbacks_fixture(monkeypatch):
    """Build and check public callback construction with host-only owners."""
    from cat.options import CATOptions

    class HostModel(torch.nn.Linear):
        def __init__(self):
            state = torch.random.get_rng_state()
            try:
                super().__init__(1, 2, bias=False)
            finally:
                torch.random.set_rng_state(state)

        def to(self, *args, **kwargs):
            return self

        def _cat_prepare_batch(self, batch, *, step):
            del step
            return batch

    class Selector:
        def __init__(self):
            self.steps = []
            self.fatal_selector_status = torch.zeros((), dtype=torch.int32)

        def selection_is_full_active(self, step):
            self.steps.append(step)
            return True

    config = SimpleNamespace(
        cat=SimpleNamespace(active_ratio=1.0, active_count=None, warmup_steps=0),
        experiment=SimpleNamespace(seed=1), training=SimpleNamespace(validation_max_batches=1),
        use_case=SimpleNamespace(protocol_id="federated_cifar10_resnet18"),
        federated=SimpleNamespace(serialization="indexed_fp32"),
    )
    test_identity = {"dataset": "CIFAR10", "manifest_sha256": "test-manifest",
                     "raw_sha256": {"test-raw": "test-digest"}}
    loader = SimpleNamespace(client_ids=((0,), (1,), (2,), (3,)), steps_per_epoch=4,
                             barrier_steps=(4,), vision_raw_data_identity=test_identity)
    options = CATOptions(
        seed=1,
        closure="None",
        compute_level="dense",
        active_ratio=1.0,
        planned_steps=1,
        optimizer=OptimizerOptions(
            rule="sgd",
            learning_rate=0.1,
            weight_decay=0.0,
            weight_decay_mode="none",
            weight_decay_scope="none",
            grad_clip_norm=0.0,
            grad_clip_scope="none",
            momentum=None,
            beta1=None,
            beta2=None,
            eps=None,
            lr_schedule=ConstantSchedule(),
        ),
    )
    builds = []
    forward_calls = []
    exact_calls = []
    geometries = {}

    def geometry(model, _config):
        value = SimpleNamespace(total_coordinates=2, candidate_indices=(0,), forced_indices=(1,))
        geometries[id(model)] = value
        return value

    def build_cat_step(model, **kwargs):
        owner = SimpleNamespace(model=model, callbacks=kwargs, selector=Selector(),
                                optimiser=object(), estimator=SimpleNamespace(
                                    fatal_estimator_status=torch.zeros((), dtype=torch.int32)))
        owner._selection_is_full_active = owner.selector.selection_is_full_active
        owner._submitted_state = lambda: (getattr(owner, "last_selection", None),
                                          getattr(owner, "last_estimate", None))
        owner._fatal_status_tensors = lambda: (
            owner.selector.fatal_selector_status,
            owner.estimator.fatal_estimator_status,
        )
        owner._optimiser_for_callbacks = lambda: owner.optimiser
        builds.append(owner)
        return owner

    def forward(model, inputs, state, **kwargs):
        forward_calls.append((model, state))
        return model(inputs)

    def exact(**kwargs):
        exact_calls.append((kwargs["model"], kwargs["geometry"], kwargs["state"]))
        kwargs["exact_out"].fill_(1.0)

    original_arange = torch.arange
    original_to = torch.Tensor.to

    def host_arange(*args, **kwargs):
        if str(kwargs.get("device")) == "cuda":
            kwargs["device"] = "cpu"
        return original_arange(*args, **kwargs)

    def host_to(tensor, *args, **kwargs):
        if str(kwargs.get("device")) == "cuda":
            kwargs["device"] = "cpu"
        return original_to(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.random, "fork_rng", lambda **kwargs: nullcontext())
    monkeypatch.setattr(torch, "manual_seed", lambda seed: None)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda seed: None)
    monkeypatch.setattr(torch, "arange", host_arange)
    monkeypatch.setattr(torch.Tensor, "to", host_to)
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda tensor: tensor)
    monkeypatch.setattr(federated, "CIFAR10ResNet18", HostModel)
    monkeypatch.setattr(federated, "_require_federated_config", lambda value: None)
    monkeypatch.setattr(federated, "require_cuda_config", lambda *args: None)
    monkeypatch.setattr(_reference, "seed_process", lambda value: None)
    monkeypatch.setattr(federated, "build_federated_partitions", lambda value: None)
    monkeypatch.setattr(federated, "_build_federated_data", lambda value: (loader, ()))
    monkeypatch.setattr(federated, "_validate_shortened_federated_horizon", lambda *args: None)
    monkeypatch.setattr(federated, "planned_steps", lambda *args: 4)
    monkeypatch.setattr(federated, "_federated_snapshot_schedule", lambda *args: {})
    monkeypatch.setattr(federated, "resolve_ordinary_event_capacity", lambda *args: 4)
    monkeypatch.setattr(federated, "_build_cifar_geometry", geometry)
    monkeypatch.setattr(federated, "ensure_lowrank_extension_loaded", lambda *args: None)
    monkeypatch.setattr(federated, "estimator_options", lambda *args, **kwargs: SimpleNamespace(name="zero"))
    monkeypatch.setattr(federated, "public_cat_options", lambda value: (options, None, None, None))
    monkeypatch.setattr(_reference, "public_cat_options", lambda value: (options, None, None, None))
    monkeypatch.setattr(_reference, "build_cat_step", build_cat_step)
    monkeypatch.setattr(federated, "_allocate_cifar10_cudnn_workspace", lambda *args: (None, {}))
    monkeypatch.setattr(federated, "_forward_resnet18_with_exact_sources", forward)
    monkeypatch.setattr(federated, "_acquire_federated_selected_exact", exact)
    monkeypatch.setattr(federated, "_model_applier_provenance", lambda *args: {})
    monkeypatch.setattr(federated, "scientific_snapshot_writer", lambda **kwargs: None)
    monkeypatch.setattr(federated._FederatedCoordinator, "before_message", lambda *args, **kwargs: None)

    workload = federated.build_federated_workload(config)
    assert workload.metadata["vision_raw_data_identity"] is test_identity
    live = []
    for client in range(4):
        batch = federated.FederatedBatch(
            inputs=torch.ones((1, 1)), targets=torch.tensor([client % 2]), example_ids=(client,),
            client_id=client, round_id=0, local_successful_step=0, epoch=0,
            client_start=True, client_end=True, barrier_after=client == 3, epoch_end_barrier=client == 3,
        )
        owner = workload.cat_step_for_batch(batch)
        live.append(owner)
        callbacks = owner.callbacks
        prepared = owner.model._cat_prepare_batch(batch, step=0)
        active = torch.tensor([0, 1])
        count = torch.tensor(2)
        prediction = owner.model(prepared, active_indices=active, active_count=count, global_step=0, recorder=None)
        loss = callbacks["loss_fn"](prediction, prepared, recorder=None)
        assert torch.equal(forward_calls[-1][1]["target"], prepared.targets)
        output = torch.empty(2)
        callbacks["exact_values_fn"](prepared, prediction, loss, active_indices=active,
                                     active_count=count, exact_out=output, global_step=0, recorder=None)
        assert torch.equal(output, torch.ones(2))

    assert len({id(owner) for owner in live}) == 4
    assert len({id(owner.model.wrapped) for owner in live}) == 4
    assert [model for model, _ in forward_calls] == [owner.model.wrapped for owner in live]
    assert [item[0] for item in exact_calls] == [owner.model.wrapped for owner in live]
    assert [item[1] for item in exact_calls] == [geometries[id(owner.model.wrapped)] for owner in live]
    assert len({id(state) for _, state in forward_calls}) == 4
    assert [state for _, state in forward_calls] == [item[2] for item in exact_calls]
    assert all(owner.selector.steps == [0] for owner in live)
    assert all(owner in builds for owner in live)
    return workload, live


def test_owner_bound_callbacks_and_section_routing(monkeypatch):
    """The public callback construction binds each live owner to its own model."""
    _owner_bound_callbacks_fixture(monkeypatch)


def test_federated_prebarrier_capture_and_completion_forbid_payload_reads(tmp_path, monkeypatch):
    """The real completion route retains device-shaped payloads without host reads."""
    workload, owners = _owner_bound_callbacks_fixture(monkeypatch)
    coordinator = next(cell.cell_contents for cell in workload.record_completed_cat_step.__closure__
                       if isinstance(cell.cell_contents, federated._FederatedCoordinator))
    layout = _layout(4)
    monkeypatch.setattr(recording, "_validate_layout", lambda value: None)
    sink = recording.StepRecorder(layout)
    measurements = UnifiedMeasurements(tmp_path, event_capacity=4, event_factory=_Event,
                                       synchronizer=lambda: None, elapsed_ms=lambda a, b: 0.0)
    measurements._step_recorder = sink
    measurements.begin_trajectory()
    coordinator._recorder = measurements
    coordinator._server_estimator = object()
    bindings = [federated._FederatedRecorderBinding(measurements, client_id=client) for client in range(4)]
    reached = []
    for name in ("record_application", "record_completed_update", "_record_observed_payload",
                 "_replay_shadow", "_replay_server_observation"):
        original = getattr(coordinator, name)

        def forwarding(*args, _original=original, _name=name, **kwargs):
            """Record a real coordinator boundary and delegate to it."""
            reached.append(_name)
            return _original(*args, **kwargs)

        monkeypatch.setattr(coordinator, name, forwarding)
    payloads = (layout.exact_full_rows, layout.exact_counts, layout.exact_indices,
                layout.exact_full_indices, layout.exact_values)
    methods = ("__int__", "__bool__", "item", "tolist", "cpu", "numpy", "to")
    originals = {name: getattr(torch.Tensor, name) for name in methods}

    def guarded(name):
        """Reject scalar and host-copy reads of borrowed payload storage."""
        def read(tensor, *args, **kwargs):
            address = tensor.data_ptr()
            if any(value.data_ptr() <= address < value.data_ptr() + value.numel() * value.element_size()
                   for value in payloads):
                raise AssertionError("device payload read before barrier")
            return originals[name](tensor, *args, **kwargs)
        return read

    with monkeypatch.context() as guard:
        for name in methods:
            guard.setattr(torch.Tensor, name, guarded(name))
        for payload in payloads:
            for name in methods:
                with pytest.raises(AssertionError, match="device payload read"):
                    getattr(payload, name)()
        for client, binding in enumerate(bindings):
            batch = SimpleNamespace(client_id=client, round_id=0, local_successful_step=0,
                                    example_ids=(client,), client_end=False, barrier_after=False)
            coordinator.current_batch = batch
            coordinator.runtime = owners[client]
            coordinator._client_examples[client] = 0
            owners[client].last_selection = SimpleNamespace()
            owners[client].last_estimate = None
            owners[client].selector.clear_selection_context = lambda: None
            binding.prepare(physical_step=client, client_id=client, local_step=0)
            assert binding.begin_step(0) == client
            count = 4 if client % 2 == 0 else 2
            binding.capture_exact(torch.arange(count).to(torch.uint32), torch.tensor(count),
                                  torch.full((count,), float(client)), 0)
            for section in recording.CANONICAL_SECTION_IDS:
                binding.begin_section(section, 0)
                binding.end_section(section, 0, outcome="completed")
            binding.end_step(0, outcome="completed")
            workload.record_completed_cat_step(step=client, recorder=measurements)
    assert reached == [name for _ in range(4) for name in (
        "record_application", "record_completed_update", "_record_observed_payload",
        "_replay_shadow", "_replay_server_observation")]
    assert len(coordinator._pending_payloads) == 4
    assert len(coordinator._pending_server_observations) == 4
    for client in range(4):
        message = coordinator._pending_shadow_messages[client][0]
        materialised = coordinator._materialise_shadow_replay_message(message)
        assert materialised["local_step"] == 0
        assert materialised["exact_values"].tolist() == [float(client)] * (4 if client % 2 == 0 else 2)
    with pytest.raises(RuntimeError, match="available"):
        sink.begin_step(4)


def _run_dense_connected(root, monkeypatch, *, failure_step=None, failure_boundary=None, distinct_facts=False,
                         coordinator_setup=None, event_factory=_Event, binding_observer=None, workload_metadata=None):
    """Run real host transactions, coordinator, recorder and terminal writer."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    root.mkdir()
    resolved = b'[use_case]\nprotocol_id = "federated_cifar10_resnet18"\n'
    outputs.write_atomic(root / "resolved.toml", resolved)
    digest = hashlib.sha256(resolved).hexdigest()
    identity = {"test": "federated-host"}
    status = outputs.initial_ordinary_status()
    outputs.write_ordinary_status(root, status)
    metadata = outputs.OrdinaryTerminalMetadata(
        status=status, seed=0, device="cuda",
        provenance={"format_version": "cat_provenance_v1p8", "source_config": "host.toml",
                    "resolved_toml_sha256": digest, "execution_identity": identity},
    )
    config = SimpleNamespace(use_case=SimpleNamespace(protocol_id="federated_cifar10_resnet18"), cat=None,
                             source_config=Path("host.toml"))

    def model():
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            result = torch.nn.Sequential(torch.nn.Linear(1, 1, bias=False), torch.nn.BatchNorm1d(1))
        result.eval()
        return result

    live = model()
    shadows = {client: model() for client in range(4)}
    for shadow in shadows.values():
        shadow.load_state_dict(live.state_dict())

    class ShadowOptimiser:
        def __init__(self, client, owner):
            self.client = client
            self.owner = owner

        def apply_full(self, values, *, step, planned_steps):
            del step, planned_steps
            if failure_boundary == "replay" and coordinator_setup is None and coordinator.current_round == 1 and self.client == 1:
                reached.append("replay")
                raise injected
            current = federated._flat_parameters(self.owner)
            federated._load_flat_parameters(self.owner, current - 0.1 * values)

    shadow_optimisers = {client: ShadowOptimiser(client, shadow) for client, shadow in shadows.items()}
    coordinator = federated._FederatedCoordinator(
        config=config, model=live, shadow_model=shadows[0], runtime=None,
        server_estimator=None, optimiser=None, shadow_optimiser=shadow_optimisers[0],
        live_applier=None, shadow_step=None, shadow_steps={client: None for client in range(4)},
        shadow_models=shadows, shadow_optimisers=shadow_optimisers, planned_optimizer_steps=4,
    )
    injected = RuntimeError(f"injected {failure_boundary} failure" if failure_boundary else "injected client update failure")
    reached = []
    if failure_boundary in {"aggregate_models", "serialize_transfer"}:
        measure = coordinator._measure_protocol_phase

        def measure_with_failure(phase, operation, *args, **kwargs):
            if coordinator.current_round == 1 and phase == failure_boundary:
                reached.append(phase)
                raise injected
            return measure(phase, operation, *args, **kwargs)

        monkeypatch.setattr(coordinator, "_measure_protocol_phase", measure_with_failure)
    elif failure_boundary == "digest":
        digest_tensor = federated._tensor_sha256

        def digest_with_failure(tensor):
            if coordinator.current_round == 1:
                reached.append("digest")
                raise injected
            return digest_tensor(tensor)

        monkeypatch.setattr(federated, "_tensor_sha256", digest_with_failure)
    elif failure_boundary == "checkpoint":
        checkpoint = coordinator.counter.checkpoint

        def checkpoint_with_failure(*args, **kwargs):
            if coordinator.current_round == 1:
                reached.append("checkpoint")
                raise injected
            return checkpoint(*args, **kwargs)

        monkeypatch.setattr(coordinator.counter, "checkpoint", checkpoint_with_failure)

    def prepare(batch, *, step):
        coordinator.before_message(batch, global_step=step)
        return batch

    def forward(selection, batch, *, step):
        return live(batch.inputs)

    def loss(prediction, batch, *, step):
        return (prediction - batch.targets).square().mean()

    def acquire(selection, loss_value, *, step):
        gradients = torch.autograd.grad(loss_value, tuple(live.parameters()))
        return torch.cat([gradient.reshape(-1) for gradient in gradients])

    def apply(selection, exact_active, estimate, *, step):
        if step == failure_step:
            reached.append(step)
            raise injected
        coordinator.record_application(selection=selection, exact_active=exact_active,
                                       estimate=estimate, global_step=step)
        current = federated._flat_parameters(live)
        federated._load_flat_parameters(live, current - 0.1 * exact_active)
        coordinator.record_completed_update(selection=selection, exact_active=exact_active,
                                            estimate=estimate, global_step=step)
        return SimpleNamespace(successful_commit=True)

    def evaluate():
        summary = coordinator.finalise()
        with torch.no_grad():
            prediction = live(torch.ones((1, 1)))
            accuracy = float((prediction < 0).float().mean())
            cross_entropy = float(torch.nn.functional.binary_cross_entropy_with_logits(
                prediction, torch.zeros_like(prediction)))
        return {"validation_accuracy": accuracy, "validation_cross_entropy": cross_entropy,
                "_federated_bytes_summary": summary,
                "_federated_protocol_work_rows": summary["protocol_work"],
                "_federated_training_step_rows": tuple(coordinator.training_step_rows)}

    def evaluate_snapshots(*, result_dir, **kwargs):
        index = json.loads((result_dir / "snapshots" / "index.json").read_text(encoding="utf-8"))
        rows = []
        for entry in index["snapshots"]:
            saved = torch.load(result_dir / entry["path"], map_location="cpu", weights_only=True)
            evaluated = model()
            evaluated.load_state_dict(saved["model_state"])
            with torch.no_grad():
                prediction = evaluated(torch.ones((1, 1)))
                accuracy = float((prediction < 0).float().mean())
                cross_entropy = float(torch.nn.functional.binary_cross_entropy_with_logits(
                    prediction, torch.zeros_like(prediction)))
            rows.append({
                "completed_global_step": entry["completed_global_step"],
                "checkpoint_id": entry["checkpoint_id"],
                "snapshot_path": entry["path"], "snapshot_sha256": entry["sha256"],
                "cumulative_training_wall_time_seconds_at_checkpoint":
                    entry["cumulative_training_wall_time_seconds_at_checkpoint"],
                "checkpoint_validation_accuracy": accuracy,
                "checkpoint_validation_cross_entropy": cross_entropy,
            })
        return {"_checkpoint_metric_rows": rows}

    def bind_recorder(recorder):
        coordinator.bind_protocol_events(recorder)
        if binding_observer is not None:
            binding_observer(coordinator, recorder)

    workload = SimpleNamespace(
        model=live, metadata=dict(workload_metadata) if workload_metadata is not None else {},
        data_to_device=prepare, forward=forward, loss=loss,
        acquire_exact=acquire, prepare_optimizer_state=lambda *args, **kwargs: None,
        apply_update=apply, evaluator=evaluate, completed_work_counts=lambda batch: (len(batch.example_ids), 0),
        evaluate_after_training_range=evaluate_snapshots,
        bind_recorder=bind_recorder,
        cat_step_for_batch=None,
        _model_provenance={"class": type(live).__qualname__, "parameters": ["0.weight"], "groups": [0]},
        federated_evidence=coordinator.evidence,
        federated_snapshot_confirm=coordinator.confirm_snapshot,
        federated_snapshot_rollback=coordinator.rollback_snapshot,
    )
    if distinct_facts:
        from cat.flops import StepFlops

        def step_flops(*, step, **kwargs):
            """Return distinct calculated facts for each physical transaction."""
            del kwargs
            sections = {name: step + 1 for name in recording.CANONICAL_SECTION_IDS}
            operations = {f"test_{name}": value for name, value in sections.items()}
            return StepFlops(operations, {f"test_{name}": name for name in sections},
                             sections, sum(sections.values()), 0)

        workload.step_flops = step_flops
        record_flops = UnifiedMeasurements.record_calculated_step_flops

        def record_distinct_activity(self, *, step, **kwargs):
            """Stage independently recognisable physical activity before FLOP recording."""
            active = step % 3 + 1
            self._step_activity[step] = {
                "cat_warmup_step": False, "requested_active_count": active,
                "realised_active_coordinate_count": active, "realised_dormant_coordinate_count": 3 - active,
                "realised_forced_coordinate_count": 0, "realised_candidate_coordinate_count": 3,
                "realised_selected_candidate_coordinate_count": active, "functional_active_ratio": active / 3,
            }
            return record_flops(self, step=step, **kwargs)

        monkeypatch.setattr(UnifiedMeasurements, "record_calculated_step_flops", record_distinct_activity)
    recorder = UnifiedMeasurements(root, event_capacity=4, config=config, workload=workload,
                                   federated_bytes_required=True, event_factory=event_factory,
                                   synchronizer=lambda: None, elapsed_ms=lambda *_: 1.0)
    bind_recorder(recorder)
    if coordinator_setup is not None:
        coordinator_setup(coordinator, injected, reached)
    batches = [
        federated.FederatedBatch(
            inputs=torch.ones((1, 1)), targets=torch.zeros((1, 1)), example_ids=(client,),
            client_id=client, round_id=round_id, local_successful_step=round_id, epoch=0,
            client_start=True, client_end=True, barrier_after=client == 1, epoch_end_barrier=round_id == 1 and client == 1,
        )
        for round_id in range(2) for client in range(2)
    ]
    from cat.options import ConstantSchedule, OptimizerOptions
    from experiments.workloads import scientific_snapshot_writer

    options = OptimizerOptions(rule="sgd", learning_rate=0.1, weight_decay=0.0,
                               weight_decay_mode="none", weight_decay_scope="none",
                               grad_clip_norm=0.0, grad_clip_scope="none", momentum=None,
                               beta1=None, beta2=None, eps=None, lr_schedule=ConstantSchedule())
    monkeypatch.setattr(_reference, "optimizer_options", lambda value: options)
    writer = scientific_snapshot_writer(config=config, model=live, planned_optimizer_steps=4,
                                        name_prefix="federated", evaluation_role_prefix="federated_barrier")
    saved_snapshots = []

    def snapshot_writer(**kwargs):
        if failure_boundary == "snapshot" and kwargs["global_step"] == 4:
            reached.append("snapshot")
            raise injected
        entry = writer(**kwargs)
        saved_snapshots.append((root / entry["path"], (root / entry["path"]).read_bytes()))
        return entry

    workload.snapshot_after_steps = {2: "round_0", 4: "round_1"}
    workload.snapshot_writer = snapshot_writer
    if failure_step is None and failure_boundary is None:
        training.run_training(workload=workload, batches=batches, recorder=recorder,
                              terminal_metadata=metadata, planned_steps=4,
                              snapshot_after_steps=workload.snapshot_after_steps, snapshot_writer=snapshot_writer)
    else:
        from experiments import runner

        workload.train_loader = batches
        monkeypatch.setattr(runner, "_verify_worker_resolved_input", lambda *args: status)
        monkeypatch.setattr(runner, "load_toml", lambda *args: {})
        monkeypatch.setattr(runner, "validate_resolved_config", lambda *args, **kwargs: config)
        monkeypatch.setattr(runner, "_is_heldout_gradient", lambda *args: False)
        monkeypatch.setattr(runner, "_load_bindings", lambda *args: {})
        monkeypatch.setattr(runner, "_ordinary_terminal_metadata", lambda *args: metadata)
        monkeypatch.setattr(_reference, "seed_process", lambda *args: None)
        monkeypatch.setattr(runner, "_preflight_lowrank_memory_fit", lambda *args: None)
        monkeypatch.setattr(runner, "_preflight_native_cuda_runtime", lambda *args: None)
        monkeypatch.setattr(runner, "_ordinary_recorder_factory", lambda *args: None)
        monkeypatch.setattr(runner, "_ordinary_event_capacity", lambda *args: 4)
        monkeypatch.setattr(runner, "_build_workload", lambda *args, **kwargs: workload)
        monkeypatch.setattr(runner, "_ordinary_rng_record", lambda *args: {})
        monkeypatch.setattr(runner, "_training_batches", lambda *args: batches)
        monkeypatch.setattr(runner, "_close_workload_data_loaders", lambda *args: None)
        monkeypatch.setattr(training, "_planned_optimizer_steps", lambda *args: 4)
        original_init = UnifiedMeasurements.__init__

        def host_init(self, *args, **kwargs):
            kwargs.update(event_factory=event_factory, synchronizer=lambda: None, elapsed_ms=lambda *_: 1.0)
            original_init(self, *args, **kwargs)

        monkeypatch.setattr(UnifiedMeasurements, "__init__", host_init)
        with pytest.raises(RuntimeError, match="injected .* failure") as caught:
            runner.run_worker(resolved_toml=root / "resolved.toml", result_dir=root, evidence_mode="canonical")
        assert caught.value is injected
        assert reached == [failure_step if failure_boundary is None else failure_boundary]
        expected_snapshots = 0 if failure_step is not None and failure_step < 2 else 1
        assert len(saved_snapshots) == expected_snapshots
        for path, original in saved_snapshots:
            assert path.read_bytes() == original
    return coordinator, digest, identity


def test_federated_host_committed_snapshot_identity(tmp_path, monkeypatch):
    """Match committed host snapshots to metrics and unchanged result reuse."""
    root = tmp_path / "result"
    coordinator, digest, identity = _run_dense_connected(root, monkeypatch)
    index = json.loads((root / "snapshots" / "index.json").read_text(encoding="utf-8"))
    snapshots = index["snapshots"]
    assert [row["completed_global_step"] for row in snapshots] == [2, 4]
    metrics = [json.loads(line) for line in (root / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    checkpoints = [row for row in metrics if row.get("row_type") == "checkpoint"]
    assert [(row["checkpoint_id"], row["snapshot_path"], row["snapshot_sha256"]) for row in checkpoints] == [
        (row["checkpoint_id"], row["path"], row["sha256"]) for row in snapshots
    ]
    assert coordinator.completed_rounds == 2
    assert outputs.load_ordinary_status(root).state == "completed"
    required = outputs.ordinary_required_artifacts(snapshots=True, federated_bytes=True)
    assert outputs.verify_ordinary_reusable_or_block(root, expected_digest=digest,
        expected_execution_identity=identity, required_artifacts=required) == root


def test_federated_completed_rows_join_physical_activity_and_flops(tmp_path, monkeypatch):
    """Completed local rows keep facts from their distinct physical steps."""
    root = tmp_path / "result"
    _run_dense_connected(root, monkeypatch, distinct_facts=True)
    rows = [json.loads(line) for line in (root / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    local = [row for row in rows if row["row_type"] == "training_step"]
    assert [(row["client_id"], row["local_step"]) for row in local] == [(0, 0), (1, 0), (0, 1), (1, 1)]
    assert [row["record_ordinal"] for row in rows] == list(range(6))
    assert [row["realised_active_coordinate_count"] for row in local] == [1, 2, 3, 1]
    assert [row["step_flops"] for row in local] == [10, 20, 30, 40]
    assert outputs.load_ordinary_status(root).state == "completed"


@pytest.mark.parametrize("failure_step", [1, 3])
def test_federated_failed_rows_keep_physical_activity_and_flops(tmp_path, monkeypatch, failure_step):
    """Failure rows retain only confirmed physical activity and FLOPs."""
    root = tmp_path / "failed"
    _run_dense_connected(root, monkeypatch, failure_step=failure_step, distinct_facts=True)
    rows = [json.loads(line) for line in (root / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    local = [row for row in rows if row["row_type"] == "training_step"]
    assert [row["record_ordinal"] for row in rows] == ([0] if failure_step == 1 else [0, 1, 2, 3])
    assert [(row["client_id"], row["local_step"]) for row in local] == (
        [(0, 0)] if failure_step == 1 else [(0, 0), (1, 0), (0, 1)]
    )
    assert [row["realised_active_coordinate_count"] for row in local] == ([1] if failure_step == 1 else [1, 2, 3])
    assert [row["step_flops"] for row in local] == ([10] if failure_step == 1 else [10, 20, 30])
    status = outputs.load_ordinary_status(root)
    assert status.exception_message == "injected client update failure"
    assert status.completed_round == (-1 if failure_step == 1 else 0)


@pytest.mark.parametrize(("route", "failure"), [("dense", None), ("cat", None),
                                              ("cat", "replay"), ("cat", "observe")])
def test_federated_protocol_phases_use_current_stream(tmp_path, monkeypatch, route, failure):
    """Real barrier phases and replay dispatch use one nonoverlapping stream."""
    timeline = []
    current = ["current"]
    probe = {}
    labels = {}
    bindings = []
    bound_pairs = []
    recorded_bindings = []
    replay_checks = []
    live_checks = []
    live_reports = []
    replay_injections = []

    class Stream:
        """Represent stream routing without invoking CUDA."""
        def __init__(self, name):
            self.name = name

        def synchronize(self):
            timeline.append(("join", self.name))

        def wait_stream(self, other):
            timeline.append(("wait", self.name, other.name))

    main = Stream("current")
    streams = {client: Stream(f"replay{client}") for client in range(4)}
    server = Stream("server")

    @contextmanager
    def stream_context(stream):
        previous = current[0]
        current[0] = stream.name
        try:
            yield
        finally:
            current[0] = previous

    class Event:
        """Record the current fake stream at both timing boundaries."""
        def record(self):
            if self in labels:
                phase, boundary, recorder = labels[self]
                assert bindings[-1] is recorder
                assert any(self is event for pair in probe["coordinator"]._protocol_events for event in pair)
                recorded_bindings.append(recorder)
                timeline.append((phase, boundary, current[0]))

        def synchronize(self):
            return None

        def elapsed_time(self, other):
            return 1.0

    class Owner:
        """Provide the public replay failure check to the barrier."""
        _recorder = None

        def __init__(self, client):
            self.client = client

        def check_replay_device_failure(self, step):
            timeline.append(("check", step, current[0]))
            round_id = probe["coordinator"].current_round
            replay_checks.append((round_id, self.client, step))
            if failure == "replay" and round_id == 1 and self.client == 1:
                replay_injections.append((round_id, self.client, step))
                probe["reached"].append("replay")
                raise probe["injected"]

        _check_replay_device_failure = check_replay_device_failure

    class LiveOwner:
        """Report completed client-local steps and record live replay checks."""
        def __init__(self, client):
            self.client = client

        def report(self):
            rows = probe["coordinator"].training_step_rows
            completed = max((row["local_step"] for row in rows if row["client_id"] == self.client), default=-1)
            live_reports.append((probe["coordinator"].current_round, self.client, completed))
            return {"completed_global_step": completed, "first_failed_step": -1,
                    "runtime_error": None, "estimator_error": None}

        def check_replay_device_failure(self, step):
            live_checks.append((probe["coordinator"].current_round, self.client, step))

        _check_replay_device_failure = check_replay_device_failure

    def observe_binding(coordinator, recorder):
        """Track the real recorder-owned event pairs after each binding."""
        pairs = recorder.protocol_events()
        assert all(actual is expected for actual_pair, expected_pair in zip(coordinator._protocol_events, pairs)
                   for actual, expected in zip(actual_pair, expected_pair))
        assert len(pairs) == len(coordinator._PROTOCOL_PHASES) == 4
        probe["coordinator"] = coordinator
        bindings.append(recorder)
        bound_pairs.append(pairs)
        for phase, pair in zip(coordinator._PROTOCOL_PHASES, pairs):
            for boundary, event in zip(("start", "end"), pair):
                labels[event] = (phase, boundary, recorder)

    def setup(coordinator, injected, reached):
        """Instrument the real barrier while replacing device-only operations."""
        probe.update(coordinator=coordinator, injected=injected, reached=reached)
        original_commit = coordinator._commit_barrier
        original_measure = coordinator._measure_protocol_phase

        def measure(phase, function, *args, **kwargs):
            def operation(*inner_args, **inner_kwargs):
                timeline.append((phase, "operation", current[0]))
                return function(*inner_args, **inner_kwargs)
            return original_measure(phase, operation, *args, **kwargs)

        def replay(owner, messages, **kwargs):
            timeline.append(("replay", messages[0]["local_step"], current[0]))

        def observe():
            timeline.append(("observe", "operation", current[0]))
            if failure == "observe" and coordinator.current_round == 1:
                reached.append("observe")
                raise injected

        def commit(batch):
            with monkeypatch.context() as device:
                device.setattr(torch.cuda, "is_available", lambda: True)
                device.setattr(torch.cuda, "current_stream", lambda **kwargs: main)
                device.setattr(torch.cuda, "stream", stream_context)
                device.setattr(federated, "replay_exact_updates", replay)
                device.setattr(coordinator, "_measure_protocol_phase", measure)
                if route == "cat":
                    device.setattr(coordinator, "runtime", object())
                    device.setattr(coordinator, "live_steps", {client: LiveOwner(client) for client in range(4)}, raising=False)
                    device.setattr(coordinator, "shadow_steps", {client: Owner(client) for client in range(4)})
                    device.setattr(coordinator, "_replay_streams", streams, raising=False)
                    device.setattr(coordinator, "_server_observation_stream", server, raising=False)
                    device.setattr(coordinator, "_observe_pending_server_messages", observe)
                    coordinator._pending_shadow_messages = {}
                    for client in (0, 1):
                        capture = SimpleNamespace(count=torch.tensor(1), full_flag=torch.tensor(1),
                            indices=torch.tensor([0], dtype=torch.uint32),
                            full_indices=torch.tensor([0], dtype=torch.uint32), values=torch.tensor([1.0]))
                        coordinator._pending_shadow_messages[client] = [
                            {"local_step": batch.local_successful_step, "capture": capture}]
                return original_commit(batch)

        monkeypatch.setattr(coordinator, "_commit_barrier", commit)

    root = tmp_path / "result"
    _run_dense_connected(root, monkeypatch, coordinator_setup=setup, failure_boundary=failure,
                         event_factory=Event, binding_observer=observe_binding)
    assert len(bindings) == (2 if failure is not None else 1)
    if failure is not None:
        assert bindings[0] is not bindings[1]
        assert all(first is not second for first_pair, second_pair in zip(bound_pairs[0], bound_pairs[1])
                   for first, second in zip(first_pair, second_pair))
    assert recorded_bindings and all(recorder is bindings[-1] for recorder in recorded_bindings)
    for event in timeline:
        if len(event) == 3 and event[1] in {"start", "end", "operation"}:
            assert event[2] == "current"
        if event[0] == "replay":
            assert event[2] == "current"
    phases = [event for event in timeline if len(event) == 3 and event[1] in {"start", "end"}]
    assert [(phase, boundary) for phase, boundary, _ in phases[:8]] == [
        (phase, boundary)
        for phase in ("replay_models", "observe_server", "aggregate_models", "serialize_transfer")
        for boundary in ("start", "end")
    ]
    if route == "cat":
        assert live_reports == [(round_id, client, round_id if client < 2 else -1)
                                for round_id in (0, 1) for client in range(4)]
        assert live_checks == [(round_id, client, round_id) for round_id in (0, 1) for client in (0, 1)]
        assert replay_checks == [(round_id, client, round_id) for round_id in (0, 1) for client in (0, 1)]
    assert replay_injections == ([(1, 1, 1)] if failure == "replay" else [])
    if failure is not None:
        target = "replay_models" if failure == "replay" else "observe_server"
        assert (target, "start", "current") in phases[8:]
        assert (target, "end", "current") in phases[8:]
    assert all(phases[index][1] == "start" and phases[index + 1][1] == "end"
               and phases[index][0] == phases[index + 1][0]
               for index in range(0, len(phases), 2))
    assert sum(event[0] == "replay" for event in timeline) == (4 if route == "cat" else 0)
    if failure is not None:
        status = outputs.load_ordinary_status(root)
        assert status.state == "failed" and status.completed_round == 0
        assert status.exception_message == f"injected {failure} failure"
        rows = [json.loads(line) for line in (root / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
        assert [row["round_id"] for row in rows if row["row_type"] == "protocol_work"] == [0]


def test_federated_inapplicable_flops_connected_publication(tmp_path, monkeypatch):
    """Carry the public builder's FLOP applicability through publication and reuse."""
    from experiments import measurements

    with monkeypatch.context() as builder_patch:
        built, _ = _owner_bound_callbacks_fixture(builder_patch)
        applicable = built.metadata["flops_applicable"]
        assert applicable is False

    completion_results = []
    applicability_results = []
    reuse_results = []
    complete = measurements.finalize_ordinary_completed_result
    check_applicability = UnifiedMeasurements._flops_applicable
    verify_reuse = outputs.verify_ordinary_reusable_or_block

    def observe_completion(*args, **kwargs):
        """Delegate terminal publication and retain its returned status."""
        result = complete(*args, **kwargs)
        completion_results.append(result)
        return result

    def observe_applicability(self, private):
        """Record applicability for the connected workload."""
        result = check_applicability(self, private)
        if self.workload.metadata.get("flops_applicable") is False:
            applicability_results.append(result)
        return result

    def observe_reuse(*args, **kwargs):
        """Delegate the real verifier and retain its returned path."""
        result = verify_reuse(*args, **kwargs)
        reuse_results.append(result)
        return result

    monkeypatch.setattr(measurements, "finalize_ordinary_completed_result", observe_completion)
    monkeypatch.setattr(UnifiedMeasurements, "_flops_applicable", observe_applicability)
    monkeypatch.setattr(outputs, "verify_ordinary_reusable_or_block", observe_reuse)
    root = tmp_path / "result"
    coordinator, digest, identity = _run_dense_connected(
        root, monkeypatch, workload_metadata={"flops_applicable": applicable}
    )
    assert len(completion_results) == 1 and completion_results[0].state == "completed"
    assert applicability_results and all(value is False for value in applicability_results)
    status = outputs.load_ordinary_status(root)
    assert status.state == "completed" and status.completed_round == 1
    assert len(coordinator.counter.protocol_work) == 2

    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    flops = summary["flops"]
    assert flops["flops_applicable"] is False and flops["reason"] == "not_applicable"
    for field in ("training_flops", "model_training_flops", "optimizer_flops",
                  "cat_estimator_flops", "physical_norm_flops"):
        assert field in flops and flops[field] is None
    assert summary["checks"]["flops"]["state"] == "not_applicable"
    assert summary["checks"]["flops"]["errors"] == []

    rows = [json.loads(line) for line in (root / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    local = [row for row in rows if row["row_type"] == "training_step"]
    protocol = [row for row in rows if row["row_type"] == "protocol_work"]
    assert len(local) == 4 and [row["round_id"] for row in protocol] == [0, 1]
    assert [row["record_ordinal"] for row in rows] == list(range(6))
    for row in rows:
        for field in ("step_flops", "training_flops", "model_training_flops", "optimizer_flops",
                      "cat_estimator_flops", "physical_norm_flops", "section_flops", "flops"):
            assert row.get(field) is None
    for row in protocol:
        assert row["flops"] is None and row["payload_bytes"] > 0
        assert set(row["phase_wall_time_ms"]) == {
            "replay_models", "aggregate_models", "observe_server", "serialize_transfer"
        }
        assert all(value >= 0 for value in row["phase_wall_time_ms"].values())

    metrics = [json.loads(line) for line in (root / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    checkpoints = [row for row in metrics if row.get("row_type") == "checkpoint"]
    assert {row.get("checkpoint_id") for row in checkpoints} >= {"round_0", "round_1"}
    assert all("cumulative_training_flops_at_checkpoint" not in row for row in checkpoints)
    required = outputs.ordinary_required_artifacts(snapshots=True, federated_bytes=True)
    assert outputs.verify_ordinary_reusable_or_block(
        root, expected_digest=digest, expected_execution_identity=identity, required_artifacts=required
    ) == root
    assert reuse_results == [root]


def test_federated_completed_publication_and_reuse(tmp_path, monkeypatch):
    """Publish and reuse two real host rounds with repeated local ordinals."""
    root = tmp_path / "result"
    coordinator, digest, identity = _run_dense_connected(root, monkeypatch)
    status = outputs.load_ordinary_status(root)
    assert status.state == "completed"
    assert status.completed_global_step == 5
    assert status.completed_round == 1
    assert status.client_local_prefix == {"0": 2, "1": 2, "2": 0, "3": 0}
    rows = [json.loads(line) for line in (root / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    local = [row for row in rows if row["row_type"] == "training_step"]
    assert [(row["record_ordinal"], row["client_id"], row["local_step"]) for row in local] == [
        (0, 0, 0), (1, 1, 0), (3, 0, 1), (4, 1, 1),
    ]
    assert len(coordinator.replay_parameter_digests) == 8
    required = outputs.ordinary_required_artifacts(snapshots=True, federated_bytes=True)
    assert outputs.verify_ordinary_reusable_or_block(root, expected_digest=digest,
        expected_execution_identity=identity, required_artifacts=required) == root


def test_federated_positive_protocol_error_connected_publication_and_reuse(tmp_path, monkeypatch):
    """Keep a positive protocol observation and its independent error through the real coordinator."""
    def setup(coordinator, _injected, _reached):
        record = coordinator.counter.record_protocol_work

        def record_with_error(**kwargs):
            kwargs["gpu_time_ms"] = 4.0
            kwargs["phase_gpu_ms"] = {name: 1.0 for name in kwargs["phase_wall_time_ms"]}
            kwargs["gpu_time_error"] = "injected timing error"
            record(**kwargs)

        monkeypatch.setattr(coordinator.counter, "record_protocol_work", record_with_error)

    def bind(_coordinator, recorder):
        def elapsed(start, end):
            return 10.0 if any(start is events[0] and end is events[-1]
                               for events in recorder._boundary_events) else 1.0
        recorder._elapsed = elapsed

    root = tmp_path / "result"
    coordinator, digest, identity = _run_dense_connected(root, monkeypatch, coordinator_setup=setup,
                                                         binding_observer=bind)
    assert all(row["gpu_time_ms"] == 4.0 and row["gpu_time_error"] == "injected timing error"
               for row in coordinator.counter.protocol_work)
    summary = json.loads((root / "summary.json").read_text())
    assert summary["local_training_gpu_time_ms"] is not None
    assert summary["protocol_gpu_time_ms"] is None
    assert summary["training_gpu_time_ms"] is None
    assert summary["checks"]["gpu_time"]["state"] == "error"
    assert "injected timing error" in summary["protocol_gpu_time_errors"]
    required = outputs.ordinary_required_artifacts(snapshots=True, federated_bytes=True)
    assert outputs.verify_ordinary_reusable_or_block(root, expected_digest=digest,
        expected_execution_identity=identity, required_artifacts=required) == root
    summary["checks"]["gpu_time"] = {"state": "ok", "errors": []}
    outputs.write_atomic(root / "summary.json", json.dumps(summary).encode())
    with pytest.raises(outputs.ExistingResultError):
        outputs.verify_ordinary_reusable_or_block(root, expected_digest=digest,
            expected_execution_identity=identity, required_artifacts=required)


@pytest.mark.parametrize("field,value", [(field, value) for field in ("step", "section")
                                         for value in (-1.0, float("nan"), float("inf"), float("-inf"))] +
                                        [("reconcile", 20.0), ("combined", -1.0)])
def test_federated_dense_failure_confirmed_timing_errors(tmp_path, monkeypatch, field, value):
    """Keep confirmed dense timing observations and reject reuse after failure."""
    def bind(_coordinator, recorder):
        def elapsed(start, end):
            boundaries = recorder._boundary_events[0]
            if start is boundaries[0] and end is boundaries[-1 if field in ("step", "reconcile", "combined") else 1]:
                return value
            if field == "combined" and start is boundaries[0] and end is boundaries[1]:
                return value
            return 10.0 if any(start is events[0] and end is events[-1]
                               for events in recorder._boundary_events) else 1.0
        recorder._elapsed = elapsed

    root = tmp_path / "failed"
    _, digest, identity = _run_dense_connected(root, monkeypatch, failure_step=3, binding_observer=bind)
    status = outputs.load_ordinary_status(root)
    assert status.state == "failed" and status.exception_message == "injected client update failure"
    summary = json.loads((root / "summary.json").read_text(), parse_constant=lambda x: pytest.fail(x))
    assert "federated_client_reports" not in summary.get("execution_checks", {})
    assert set(summary["checks"]) == {"quality", "wall_time", "gpu_time", "flops", "memory", "resources"}
    assert summary["checks"]["gpu_time"]["state"] == "error"
    assert summary["local_training_gpu_time_ms"] is None
    rows = [json.loads(line, parse_constant=lambda x: pytest.fail(x))
            for line in (root / "steps.jsonl").read_text().splitlines()]
    assert len(rows) == 4
    first = next(row for row in rows if row["row_type"] == "training_step")
    errors = summary["checks"]["gpu_time"]["errors"]
    if field == "reconcile":
        assert first["step_gpu_ms"] == 20.0 and not first["section_sum_reconciles"]
        assert any(error["code"] == "section_sum_reconciliation_failed" and error["global_step"] == 0
                   for error in errors)
    else:
        targets = ["step_gpu_ms", f"section_gpu_ms.{recording.CANONICAL_SECTION_IDS[0]}"] if field == "combined" else [
            "step_gpu_ms" if field == "step" else f"section_gpu_ms.{recording.CANONICAL_SECTION_IDS[0]}"]
        for target in targets:
            actual = first["step_gpu_ms"] if target == "step_gpu_ms" else first["section_gpu_ms"][recording.CANONICAL_SECTION_IDS[0]]
            assert actual == -1.0 if value == -1.0 else actual is None
            expected = value if value == -1.0 else str(value)
            assert any(error["global_step"] == 0 and error["field"] == target and error["observed"] == expected
                       and set(error) == {"code", "global_step", "field", "expected", "observed", "message"}
                       for error in errors)
    required = outputs.ordinary_required_artifacts(snapshots=True, federated_bytes=True)
    with pytest.raises(outputs.ExistingResultError):
        outputs.verify_ordinary_reusable_or_block(root, expected_digest=digest,
            expected_execution_identity=identity, required_artifacts=required)


_PROTOCOL_TIMING_CASES = ["explicit", "unavailable", "total_negative", "total_nan", "total_inf", "total_neg_inf",
                          "phase_negative", "phase_nan", "phase_inf", "phase_neg_inf", "reconcile"]


def _protocol_timing_arguments(kwargs, case):
    """Inject host observations into the real counter at its recording boundary."""
    kwargs["gpu_time_ms"] = 4.0
    kwargs["phase_gpu_ms"] = {name: 1.0 for name in kwargs["phase_wall_time_ms"]}
    kwargs["gpu_time_error"] = None
    if case == "explicit":
        kwargs["gpu_time_error"] = "injected timing error"
    elif case == "unavailable":
        kwargs["gpu_time_ms"] = None
    elif case.startswith("total_"):
        kwargs["gpu_time_ms"] = {"negative": -1.0, "nan": float("nan"), "inf": float("inf"),
                                  "neg_inf": float("-inf")}[case[6:]]
    elif case.startswith("phase_"):
        kwargs["phase_gpu_ms"]["aggregate_models"] = {"negative": -1.0, "nan": float("nan"),
            "inf": float("inf"), "neg_inf": float("-inf")}[case[6:]]
    elif case == "reconcile":
        kwargs["gpu_time_ms"] = 5.0
    return kwargs


@pytest.mark.parametrize("case", _PROTOCOL_TIMING_CASES + ["combined_local"])
def test_dense_failed_committed_protocol_timing_errors(tmp_path, monkeypatch, case):
    """Keep real committed protocol counter errors across a later dense failure."""
    def setup(coordinator, _injected, _reached):
        record = coordinator.counter.record_protocol_work

        def record_timing(**kwargs):
            record(**_protocol_timing_arguments(kwargs, "explicit" if case == "combined_local" else case))

        monkeypatch.setattr(coordinator.counter, "record_protocol_work", record_timing)

    def bind(_coordinator, recorder):
        def elapsed(start, end):
            if case == "combined_local" and start is recorder._boundary_events[0][0] and end is recorder._boundary_events[0][-1]:
                return -1.0
            return 10.0 if any(start is events[0] and end is events[-1]
                               for events in recorder._boundary_events) else 1.0
        recorder._elapsed = elapsed

    root = tmp_path / "result"
    coordinator, digest, identity = _run_dense_connected(root, monkeypatch, failure_step=3,
                                                         coordinator_setup=setup, binding_observer=bind)
    protocol = coordinator.counter.protocol_work[0]
    assert protocol["round_id"] == 0 and protocol["gpu_time_error"]
    rows = [json.loads(line, parse_constant=lambda x: pytest.fail(x))
            for line in (root / "steps.jsonl").read_text().splitlines()]
    assert [row for row in rows if row["row_type"] == "protocol_work"] == [protocol]
    summary = json.loads((root / "summary.json").read_text(), parse_constant=lambda x: pytest.fail(x))
    assert "federated_client_reports" not in summary.get("execution_checks", {})
    assert (summary["local_training_gpu_time_ms"] is None) == (case == "combined_local")
    assert summary["protocol_gpu_time_ms"] is None and summary["training_gpu_time_ms"] is None
    errors = summary["checks"]["gpu_time"]["errors"]
    assert any(protocol["gpu_time_error"] in str(error) and
               set(error) == {"code", "global_step", "field", "expected", "observed", "message"}
               for error in errors)
    if case == "combined_local":
        assert any(error["global_step"] == 0 and error["field"] == "step_gpu_ms" and error["observed"] == -1.0
                   for error in errors)
    assert outputs.load_ordinary_status(root).exception_message == "injected client update failure"
    with pytest.raises(outputs.ExistingResultError):
        outputs.verify_ordinary_reusable_or_block(root, expected_digest=digest, expected_execution_identity=identity,
            required_artifacts=outputs.ordinary_required_artifacts(snapshots=True, federated_bytes=True))


def test_failed_uncommitted_protocol_error_is_excluded(tmp_path, monkeypatch):
    """A second barrier rollback excludes its uncommitted protocol timing error."""
    def setup(coordinator, _injected, _reached):
        record = coordinator.counter.record_protocol_work
        def record_timing(**kwargs):
            case = "valid" if kwargs["round_id"] == 0 else "explicit"
            record(**_protocol_timing_arguments(kwargs, case))
        monkeypatch.setattr(coordinator.counter, "record_protocol_work", record_timing)

    def bind(_coordinator, recorder):
        recorder._elapsed = lambda start, end: 10.0 if any(
            start is events[0] and end is events[-1] for events in recorder._boundary_events) else 1.0

    root = tmp_path / "result"
    coordinator, _, _ = _run_dense_connected(root, monkeypatch, failure_boundary="checkpoint",
                                             coordinator_setup=setup, binding_observer=bind)
    assert len(coordinator.counter.protocol_work) == 1
    assert coordinator.counter.protocol_work[0]["gpu_time_error"] is None
    rows = [json.loads(line) for line in (root / "steps.jsonl").read_text().splitlines()]
    assert [row["round_id"] for row in rows if row["row_type"] == "protocol_work"] == [0]
    assert not (root / "summary.json").exists()


@pytest.mark.parametrize("damage", ["missing", "duplicate", "unordered", "unequal", "false_equal", "prefix"])
def test_federated_reuse_rejects_invalid_identity(tmp_path, monkeypatch, damage):
    """Real reuse rejects damaged replay identities and leaves the result intact."""
    root = tmp_path / "result"
    _, digest, identity = _run_dense_connected(root, monkeypatch)
    required = outputs.ordinary_required_artifacts(snapshots=True, federated_bytes=True)
    assert outputs.verify_ordinary_reusable_or_block(root, expected_digest=digest,
        expected_execution_identity=identity, required_artifacts=required) == root
    path = root / "federated_bytes" / "summary.json"
    original = path.read_bytes()
    summary = json.loads(original)
    rows = summary["replay_parameter_digests"]
    if damage == "missing":
        rows.pop()
    elif damage == "duplicate":
        rows[1] = dict(rows[0])
    elif damage == "unordered":
        rows[0], rows[1] = rows[1], rows[0]
    elif damage == "unequal":
        rows[0]["equal"] = False
    elif damage == "false_equal":
        rows[0]["replay_parameter_sha256"] = "0" * 64
        rows[0]["equal"] = True
    else:
        rows[0]["client_local_prefix"] = -1
    try:
        path.write_text(json.dumps(summary), encoding="utf-8")
        damaged = path.read_bytes()
        with pytest.raises(outputs.ExistingResultError):
            outputs.verify_ordinary_reusable_or_block(root, expected_digest=digest,
                expected_execution_identity=identity, required_artifacts=required)
        assert path.read_bytes() == damaged
    finally:
        path.write_bytes(original)
    assert path.read_bytes() == original


@pytest.mark.parametrize("failure_step", [0, 1, 2, 3])
def test_failed_round_keeps_committed_prefix(tmp_path, monkeypatch, failure_step):
    """Real worker failure keeps the prior barrier and confirmed local rows."""
    root = tmp_path / "failed"
    def bind(_coordinator, recorder):
        recorder._elapsed = lambda start, end: 10.0 if any(
            start is events[0] and end is events[-1] for events in recorder._boundary_events) else 1.0

    coordinator, _, _ = _run_dense_connected(root, monkeypatch, failure_step=failure_step, binding_observer=bind)
    status = outputs.load_ordinary_status(root)
    assert status.state == "failed"
    before_first_barrier = failure_step < 2
    assert status.completed_global_step == (-1 if before_first_barrier else 2)
    assert status.completed_round == (-1 if before_first_barrier else 0)
    assert status.client_local_prefix == (
        {"0": 0, "1": 0, "2": 0, "3": 0} if before_first_barrier
        else {"0": 1, "1": 1, "2": 0, "3": 0}
    )
    assert status.exception_message == "injected client update failure"
    rows = [json.loads(line) for line in (root / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    local = [row for row in rows if row["row_type"] == "training_step"]
    expected = [] if before_first_barrier else [(0, 0, 0), (1, 1, 0)]
    if failure_step == 1:
        expected.append((0, 0, 0))
    if failure_step == 3:
        expected.append((3, 0, 1))
    assert [(row["record_ordinal"], row["client_id"], row["local_step"]) for row in local] == expected
    assert coordinator.completed_rounds == (0 if before_first_barrier else 1)
    if before_first_barrier:
        assert not (root / "summary.json").exists()
    else:
        summary = json.loads((root / "summary.json").read_text())
        assert summary["checks"]["gpu_time"]["state"] == "error"
        assert any("cuda_events_unavailable" in str(error) for error in summary["checks"]["gpu_time"]["errors"])


def test_failed_dense_valid_committed_protocol_has_no_summary(tmp_path, monkeypatch):
    """Valid committed timing alone does not create a failed summary."""
    def setup(coordinator, _injected, _reached):
        record = coordinator.counter.record_protocol_work
        def record_valid(**kwargs):
            record(**_protocol_timing_arguments(kwargs, "valid"))
        monkeypatch.setattr(coordinator.counter, "record_protocol_work", record_valid)

    def bind(_coordinator, recorder):
        recorder._elapsed = lambda start, end: 10.0 if any(
            start is events[0] and end is events[-1] for events in recorder._boundary_events) else 1.0

    root = tmp_path / "result"
    coordinator, digest, identity = _run_dense_connected(root, monkeypatch, failure_step=3,
                                                         coordinator_setup=setup, binding_observer=bind)
    assert coordinator.counter.protocol_work[0]["gpu_time_ms"] == 4.0
    assert coordinator.counter.protocol_work[0]["gpu_time_error"] is None
    assert not (root / "summary.json").exists()
    with pytest.raises(outputs.ExistingResultError):
        outputs.verify_ordinary_reusable_or_block(root, expected_digest=digest, expected_execution_identity=identity,
            required_artifacts=outputs.ordinary_required_artifacts(snapshots=True, federated_bytes=True))


@pytest.mark.parametrize("boundary", ["replay", "digest", "aggregate_models", "serialize_transfer", "checkpoint", "snapshot"])
def test_replay_aggregation_serialisation_and_snapshot_failures(tmp_path, monkeypatch, boundary):
    """A reached downstream failure preserves its primary cause and prior snapshot."""
    root = tmp_path / "failed"
    coordinator, _, _ = _run_dense_connected(root, monkeypatch, failure_boundary=boundary)
    status = outputs.load_ordinary_status(root)
    assert status.state == "failed"
    assert status.exception_message == f"injected {boundary} failure"
    assert status.completed_global_step == 2
    assert status.completed_round == 0
    assert status.client_local_prefix == {"0": 1, "1": 1, "2": 0, "3": 0}
    assert coordinator.completed_rounds == 1
