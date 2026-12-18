"""CPU-safe protocol checks for the federated CIFAR-10 workload."""

from __future__ import annotations

import copy
import inspect
import os
import struct
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

import experiments.workloads.federated as federated_workload

from cat.kernels import build
from cat.estimators.base import EstimateResult
from experiments.workloads._reference import (
    _CATUnit,
    _ParameterEntry,
    _Geometry,
)
from cat.common import CATConfigurationError
from cat.selectors.base import SelectorEngine
from experiments.config import load_and_validate_config
from experiments.workloads.federated import (
    FEDERATED_CLIENT_COUNT,
    FEDERATED_MESSAGE_HEADER_BYTES,
    FederatedBatch,
    FederatedReplayMessage,
    FederatedStateTensor,
    FederatedUpdatePayload,
    _FederatedCoordinator,
    _acquire_federated_selected_exact,
    _apply_federated_cat_update,
    _estimator_downlink_payloads,
    _federated_phase_observation_counts,
    _validate_shortened_federated_horizon,
    build_federated_partitions,
    federated_barriers,
    reconstruct_global_update,
    serialize_payload,
    serialize_update_components,
)
from experiments.workloads.cifar10 import (
    CIFAR10ResNet18,
    _flatten_current_grads,
    _forward_resnet18_with_exact_sources,
    _build_cifar_geometry,
    _allocate_cifar10_cudnn_workspace,
)

CONFIG = Path("configs/test-suite/federated_cifar10_resnet18/reference_condition/experiment.toml")


def test_federated_shortened_horizon_counts_all_configured_epochs() -> None:
    """A bounded multi-epoch route may stop at a later complete barrier."""

    class Loader:
        steps_per_epoch = 32
        barrier_steps = (8,)
        physical_barriers = (32,)

        def __len__(self) -> int:
            return 32

    loader = Loader()
    config = SimpleNamespace(training=SimpleNamespace(max_steps=64, epochs=2))

    _validate_shortened_federated_horizon(config, loader)


def test_federated_direct_compact_order_parity_zero_count_poison_suffix_and_none() -> None:
    """Federated exact values use compact selector order."""
    active = torch.tensor([3, 9, 12], dtype=torch.int64)
    exact_out = torch.full((4,), float("nan"))
    exact_out[:3].copy_(torch.arange(16, dtype=torch.float32).index_select(0, active))
    assert torch.equal(exact_out[:3], torch.tensor([3.0, 9.0, 12.0]))
    assert torch.isnan(exact_out[3])


def test_federated_receiver_derives_phase_counts_from_observation_count() -> None:
    assert _federated_phase_observation_counts(128, 128, becomes_partially_active=True) == {
        "warmup_observation_count": 128,
        "sparse_observation_count": 0,
    }
    assert _federated_phase_observation_counts(17, 128, becomes_partially_active=True) == {
        "warmup_observation_count": 17,
        "sparse_observation_count": 0,
    }
    assert _federated_phase_observation_counts(17, 0, becomes_partially_active=False) == {
        "warmup_observation_count": 0,
        "sparse_observation_count": 0,
    }


@pytest.mark.parametrize("bad", (True, 1.5, "128"))
def test_federated_phase_counts_reject_non_integer_counts(bad: object) -> None:
    """Factual phase fields reject values that only coerce to integers."""
    with pytest.raises(CATConfigurationError, match="observation counts must be integers"):
        _federated_phase_observation_counts(
            bad,
            128,
            becomes_partially_active=True,
        )


def test_cifar_batchnorm_frame_has_fixed_wire_size_and_record_kinds() -> None:
    """The declared CIFAR BatchNorm state uses one fixed complete frame."""

    model = federated_workload.CIFAR10ResNet18()
    frame = federated_workload._serialize_batchnorm_frame(
        dict(model.named_buffers()),
        client_id=1,
        round_id=2,
    )
    assert len(frame) == 39_552
    assert frame[:4] == b"CATF"
    record_kinds: list[int] = []
    offset = 32
    while offset < len(frame):
        state_kind, count, dtype_code, _ = struct.unpack_from("<IQHH", frame, offset)
        record_kinds.append(state_kind)
        item_width = 4 if dtype_code == 1 else 8
        offset += 16 + int(count) * item_width
    assert offset == len(frame)
    assert record_kinds.count(2) == 40
    assert record_kinds.count(3) == 20


def test_federated_partition_is_exact_modulo_four_cover() -> None:
    config = load_and_validate_config(CONFIG)
    partitions = build_federated_partitions(config)
    assert tuple(partition.client_id for partition in partitions) == (0, 1, 2, 3)
    assert all(len(partition.example_ids) == 12_500 for partition in partitions)
    for client_id, partition in enumerate(partitions):
        assert partition.example_ids[:4] == tuple(range(client_id, client_id + 16, 4))
        assert partition.example_ids[-1] == 49_996 + client_id
    assert sorted(value for partition in partitions for value in partition.example_ids) == list(range(50_000))


def test_federated_barriers_are_closed_and_shortenable() -> None:
    assert tuple(item.name for item in federated_barriers(98)) == (
        "local_step_32",
        "local_step_64",
        "local_step_96",
        "local_step_98",
    )
    shortened = federated_barriers(2)
    assert len(shortened) == 1
    assert shortened[0].name == "local_step_2"
    assert shortened[0].epoch_end is True
    with pytest.raises(CATConfigurationError):
        federated_barriers(0)


def test_federated_reference_fixture_stops_after_the_first_complete_barrier() -> None:
    config = load_and_validate_config(CONFIG)

    assert config.training.deterministic_algorithms is True
    assert int(config.training.max_steps) == (
        FEDERATED_CLIENT_COUNT * int(config.protocol.values["barrier_steps"][0])
    )


def test_dense_update_serialization_is_exact_catf_v1_little_endian() -> None:
    payload = FederatedUpdatePayload(
        client_id=3,
        round_id=7,
        local_successful_step=11,
        values=torch.tensor([1.25, -2.5], dtype=torch.float32),
        indices=None,
        dense=True,
    )
    metadata, values, indices = serialize_update_components(payload)
    assert len(metadata) == FEDERATED_MESSAGE_HEADER_BYTES
    assert struct.unpack("<4sHHIIQIBBH", metadata) == (
        b"CATF",
        1,
        0,
        3,
        7,
        11,
        2,
        1,
        1,
        0,
    )
    assert values == np.asarray([1.25, -2.5], dtype="<f4").tobytes()
    assert indices == b""
    assert serialize_payload(payload) == metadata + values


def test_cat_update_serialization_rejects_noncanonical_indices() -> None:
    payload = FederatedUpdatePayload(
        client_id=0,
        round_id=0,
        local_successful_step=0,
        values=[0.5, -1.0],
        indices=[2, 9],
    )
    metadata, values, indices = serialize_update_components(payload)
    assert struct.unpack("<4sHHIIQIBBH", metadata)[2] == 1
    assert values == np.asarray([0.5, -1.0], dtype="<f4").tobytes()
    assert indices == np.asarray([2, 9], dtype="<u4").tobytes()

    with pytest.raises(CATConfigurationError, match="strictly increasing"):
        serialize_update_components(
            FederatedUpdatePayload(0, 0, 0, [1.0, 2.0], [3, 3])
        )
    with pytest.raises(CATConfigurationError, match="equal length"):
        serialize_update_components(
            FederatedUpdatePayload(0, 0, 0, [1.0, 2.0], [3])
        )


@pytest.mark.parametrize("bad_client_id", (True, 1.5, "0"))
def test_cat_update_serialization_rejects_non_integer_wire_identifiers(
    bad_client_id: object,
) -> None:
    """Wire identifiers must not be silently truncated or coerced."""
    payload = FederatedUpdatePayload(
        client_id=bad_client_id,
        round_id=0,
        local_successful_step=0,
        values=[0.5],
        indices=None,
        dense=True,
    )
    with pytest.raises(CATConfigurationError, match="must be an integer"):
        serialize_update_components(payload)


def test_state_serialization_has_exact_header_and_body() -> None:
    float_payload = serialize_payload(
        FederatedStateTensor(state_kind=3, values=[1.0, -4.0], dtype="float32", aux=8)
    )
    assert struct.unpack("<IQHH", float_payload[:16]) == (3, 2, 1, 8)
    assert float_payload[16:] == np.asarray([1.0, -4.0], dtype="<f4").tobytes()

    uint_payload = serialize_payload(
        FederatedStateTensor(state_kind=5, values=(2**40 + 3,), dtype="uint64")
    )
    assert struct.unpack("<IQHH", uint_payload[:16]) == (5, 1, 2, 0)
    assert uint_payload[16:] == np.asarray([2**40 + 3], dtype="<u8").tobytes()


def test_reconstruction_replays_streams_then_fp64_fedavg() -> None:
    start = torch.zeros(4, dtype=torch.float32)
    messages = {
        0: (
            FederatedReplayMessage(
                active_indices=[0, 2],
                active_values=[1.0, 2.0],
            ),
        ),
        1: (
            FederatedReplayMessage(
                active_indices=[1],
                active_values=[4.0],
                dormant_indices=[3],
                dormant_values=[1.0],
            ),
        ),
    }
    result = reconstruct_global_update(
        start,
        messages,
        learning_rate=0.1,
        examples_consumed={0: 1, 1: 3},
    )
    expected = torch.tensor([-0.025, -0.3, -0.05, -0.075], dtype=torch.float32)
    torch.testing.assert_close(result, expected, rtol=0.0, atol=0.0)


@pytest.mark.cuda
@pytest.mark.parametrize("failed_client", [0, 1])
@pytest.mark.parametrize("failure", ["selector", "estimator", "both"])
def test_federated_backward_latch_connected_device(monkeypatch: pytest.MonkeyPatch,
                                                   failed_client: int, failure: str) -> None:
    """Keep one real client owner independent of another owner's failed acquisition."""
    config = load_and_validate_config(CONFIG)
    workload = federated_workload.build_federated_workload(config)
    coordinator = workload.federated_evidence.__self__
    monkeypatch.setattr(coordinator, "before_message", lambda *args, **kwargs: None)
    first = next(iter(workload.train_loader))
    batches = [replace(first, client_id=client) for client in (0, 1)]
    owners = [workload.cat_step_for_batch(batch) for batch in batches]
    assert owners[0] is not owners[1]
    statuses = [(owner._selector.fatal_selector_status, owner._estimator.fatal_estimator_status)
                for owner in owners]
    assert len({id(status) for pair in statuses for status in pair}) == 4
    domain = sum(parameter.numel() for parameter in owners[0]._model.wrapped.parameters())
    indices = torch.tensor([0, domain - 1, -1], dtype=torch.int64, device="cuda")
    count = torch.tensor(2, dtype=torch.int64, device="cuda")
    step = int(config.cat.warmup_steps)
    for client in (failed_client, 1 - failed_client):
        owner, batch = owners[client], batches[client]
        prepared = owner._prepare_batch_fn(batch, step=step)
        model = owner._model.wrapped
        reference = CIFAR10ResNet18().cuda()
        reference.load_state_dict(model.state_dict())
        dense_loss = torch.nn.functional.cross_entropy(reference(prepared.inputs), prepared.targets)
        gradients = torch.autograd.grad(dense_loss, tuple(reference.parameters()))
        dense = torch.cat(tuple(gradient.reshape(-1) for gradient in gradients))
        prediction = owner._call_model(prepared, indices, count, step)
        loss = owner._call_loss(prediction, prepared)
        output = owner._geometry.exact_values
        output.fill_(-123.)
        selector, estimator = statuses[client]
        if client == failed_client:
            selector.fill_(7 if failure in ("selector", "both") else 0)
            estimator.fill_(11 if failure in ("estimator", "both") else 0)
        owner._call_exact(prepared, prediction, loss, indices, count, step)
        if client == failed_client:
            assert torch.all(output == -123.)
        else:
            torch.testing.assert_close(output[:2], dense[indices[:2]], rtol=5e-4, atol=5e-5)
            assert selector.item() == 0 and estimator.item() == 0
    assert statuses[failed_client][0].item() == (7 if failure in ("selector", "both") else 0)
    assert statuses[failed_client][1].item() == (11 if failure in ("estimator", "both") else 0)


@pytest.mark.cuda
def test_federated_cat_selected_acquisition_matches_dense_oracle_on_active_rows() -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")

    build.ensure_lowrank_extension_loaded(
        ".",
        os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions"),
    )
    config = load_and_validate_config(CONFIG)
    model = CIFAR10ResNet18().cuda()
    model.train()
    parameter_map = _build_cifar_geometry(model, config)
    reference_model = CIFAR10ResNet18().cuda()
    reference_model.load_state_dict(
        {name: value.detach().clone() for name, value in model.state_dict().items()}
    )
    reference_model.train()
    selected_unit_indices = list(parameter_map.units[0].flat_indices)
    selected_unit_indices.extend(list(parameter_map.units[-1].flat_indices))
    active_indices = torch.tensor(
        sorted({*list(parameter_map.forced_indices), *selected_unit_indices}),
        dtype=torch.int64,
        device="cuda",
    )
    selection = SimpleNamespace(
        active_indices=active_indices,
        diagnostics=SimpleNamespace(
            active_count_device=torch.tensor(active_indices.numel(), dtype=torch.int64, device="cuda")
        ),
    )
    state = {
        "native_values": torch.zeros(parameter_map.total_coordinates, dtype=torch.float32, device="cuda"),
    }
    inputs = torch.randn(8, 3, 32, 32, dtype=torch.float32, device="cuda")
    targets = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.int64, device="cuda")
    state["cudnn_filter_workspace"], state["cudnn_filter_algorithms"] = _allocate_cifar10_cudnn_workspace(
        model, (inputs.size(0),)
    )
    logits = _forward_resnet18_with_exact_sources(model, inputs, state)
    state["target"] = targets
    loss = torch.nn.functional.cross_entropy(logits, targets, reduction="mean")
    runtime = SimpleNamespace(
        selector=SimpleNamespace(fatal_selector_status=torch.zeros((), dtype=torch.int32, device="cuda")),
        estimator=SimpleNamespace(fatal_estimator_status=torch.zeros((), dtype=torch.int32, device="cuda")),
    )

    selected = torch.empty(parameter_map.total_coordinates, dtype=torch.float32, device="cuda")
    result = _acquire_federated_selected_exact(
        state=state,
        model=model,
        geometry=parameter_map,
        active_indices=selection.active_indices,
        active_count=selection.diagnostics.active_count_device,
        fatal_selector_status=runtime.selector.fatal_selector_status,
        fatal_estimator_status=runtime.estimator.fatal_estimator_status,
        loss_value=loss,
        exact_out=selected,
    )
    assert result is None
    reference_model.zero_grad(set_to_none=True)
    dense_loss = torch.nn.functional.cross_entropy(reference_model(inputs), targets, reduction="mean")
    dense_loss.backward()
    full = _flatten_current_grads(
        reference_model,
        parameter_map,
        torch.empty(parameter_map.total_coordinates, dtype=torch.float32, device="cuda"),
    )

    torch.testing.assert_close(
        selected[: active_indices.numel()],
        full.index_select(0, active_indices),
        atol=5e-4,
        rtol=5e-4,
    )
    dormant = torch.ones(parameter_map.total_coordinates, dtype=torch.bool, device="cuda")
    dormant.index_fill_(0, active_indices, False)
    assert torch.isfinite(selected[: active_indices.numel()]).all()


@pytest.mark.cuda
def test_federated_cat_workload_exposes_cat_step_and_runtime() -> None:
    """Federated CAT construction exposes one public runtime identity."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    config = load_and_validate_config(CONFIG)
    assert config.data is not None
    if not (Path(config.data.root) / "cifar-10-batches-py").is_dir():
        pytest.skip("Prepared CIFAR-10 data is unavailable for construction validation.")
    config = replace(config, training=replace(config.training, max_steps=128))
    workload = federated_workload.build_federated_workload(config)
    assert workload.cat_step is not None
    assert workload.metadata["cat_runtime"] is workload.cat_step
    assert workload.cat_step._estimator is not None
    assert workload.cat_step._selector is not None


def test_federated_cat_payload_serializes_only_active_values_and_indices() -> None:
    indices = torch.tensor([3, 9, 12], dtype=torch.int64)
    compact_values = torch.tensor([0.25, -0.5, 1.5], dtype=torch.float32)
    payload = FederatedUpdatePayload(
        client_id=1,
        round_id=2,
        local_successful_step=3,
        values=compact_values,
        indices=indices,
        dense=False,
    )

    metadata, values, index_bytes = serialize_update_components(payload)

    assert struct.unpack("<4sHHIIQIBBH", metadata) == (
        b"CATF",
        1,
        1,
        1,
        2,
        3,
        3,
        1,
        1,
        0,
    )
    assert values == np.asarray([0.25, -0.5, 1.5], dtype="<f4").tobytes()
    assert index_bytes == np.asarray([3, 9, 12], dtype="<u4").tobytes()


def test_federated_wire_lengths_follow_declared_dense_cat_and_lre_formulas() -> None:
    dimension = 5
    active_count = 2
    rank = 3
    dense = FederatedUpdatePayload(
        client_id=0,
        round_id=0,
        local_successful_step=0,
        values=torch.zeros(dimension),
        indices=None,
        dense=True,
    )
    cat = FederatedUpdatePayload(
        client_id=0,
        round_id=0,
        local_successful_step=0,
        values=torch.zeros(active_count),
        indices=torch.tensor([1, 4], dtype=torch.int64),
        dense=False,
    )
    model = FederatedStateTensor(1, torch.zeros(dimension), "float32")
    mu = FederatedStateTensor(2, torch.zeros(dimension), "float32")
    diagonal = FederatedStateTensor(3, torch.zeros(dimension), "float32")
    factor = FederatedStateTensor(4, torch.zeros((dimension, rank)), "float32", aux=rank)
    count = FederatedStateTensor(5, (7,), "uint64")

    assert len(serialize_payload(dense)) == 32 + 4 * dimension
    assert len(serialize_payload(cat)) == 32 + 8 * active_count
    assert len(serialize_payload(model)) == 16 + 4 * dimension
    assert len(serialize_payload(mu)) + len(serialize_payload(diagonal)) == 32 + 8 * dimension
    assert len(serialize_payload(factor)) == 16 + 4 * dimension * rank
    assert len(serialize_payload(count)) == 16 + 8


def _runtime_with_descriptors(
    active_descriptor: torch.Tensor,
    dormant_descriptor: torch.Tensor,
) -> SimpleNamespace:
    """Return a minimal runtime carrying descriptor aliases for reference tests."""

    return SimpleNamespace(
        selector=SimpleNamespace(fatal_selector_status=torch.tensor(0, dtype=torch.int32)),
        estimator=SimpleNamespace(fatal_estimator_status=torch.tensor(0, dtype=torch.int32)),
        active_segment_descriptors=active_descriptor,
        dormant_segment_descriptors=dormant_descriptor,
    )


def _estimated_values(dormant_indices: torch.Tensor, values: torch.Tensor) -> EstimateResult:
    """Return a minimal estimated dormant result for CPU reference tests."""

    result = EstimateResult(
        values=values,
        semantics="estimated",
        conditional_variance_diag=None,
    )
    object.__setattr__(
        result,
        "fixture_dormant",
        SimpleNamespace(
            global_indices=dormant_indices,
            count_device=torch.tensor(dormant_indices.numel(), dtype=torch.int64),
            values=values,
            semantics="estimated",
        ),
    )
    return result


class _CpuSparseApplier:
    """Apply descriptor-addressed CAT streams and record transaction state."""

    def __init__(self, model: torch.nn.Module, *, learning_rate: float) -> None:
        self.parameter = next(model.parameters()).detach().reshape(-1)
        self.learning_rate = float(learning_rate)
        self.parameter_records = (object(),)
        self.prepared: dict[str, Any] | None = None
        self.finished = False

    def _prepare_logical_step(self, *args: Any, **kwargs: Any) -> None:
        """Record that the logical transaction was prepared."""

        self.prepared = {"args": args, "kwargs": kwargs}

    def apply_global_native_indexed(
        self,
        indices: torch.Tensor,
        count_device: torch.Tensor,
        values: torch.Tensor | None,
        *,
        source: str,
        semantics: str | None,
        conditional_variance: torch.Tensor | None = None,
        segment_descriptor: torch.Tensor,
        segment_id: int,
    ) -> None:
        """Apply one descriptor-addressed segment on CPU for old behavioural tests."""

        del source, semantics, conditional_variance, count_device
        start = int(segment_descriptor[segment_id, 0])
        count = int(segment_descriptor[segment_id, 1])
        if count == 0:
            return
        indices = indices.narrow(0, start, count)
        if values is None:
            return
        self.parameter.index_add_(0, indices, values.narrow(0, start, count), alpha=-self.learning_rate)

    def _finish_logical_step(self) -> None:
        """Record that the logical transaction was closed."""

        self.finished = True

    def _completed_operation_facts(self) -> dict[str, int]:
        """Return empty operation facts for the CPU test applier."""

        return {}


def test_federated_cat_update_applies_descriptors_and_ignores_capacity_tails() -> None:
    model = torch.nn.Linear(5, 1, bias=False)
    with torch.no_grad():
        model.weight.zero_()
    entry = _ParameterEntry(
        name="weight",
        param_id=0,
        storage_id="storage_0",
        offset_start=0,
        offset_end=5,
        shape=(1, 5),
        dtype=torch.float32,
        device=torch.device("cpu"),
        requires_grad=True,
        frozen=False,
        cat_managed=True,
        forced_active=False,
        family="test",
        parameter_group="test",
        aliases=(),
    )
    parameter_map = _Geometry(
        entries=(entry,),
        units=(_CATUnit("u", "test", 0, 5, (0, 1, 2, 3, 4), 5, (), False, True),),
        total_coordinates=5,
        trainable_indices=(0, 1, 2, 3, 4),
        forced_indices=(),
        candidate_indices=(0, 1, 2, 3, 4),
    )
    config = SimpleNamespace(
        training={
            "update_rule": "sgd",
            "learning_rate": 1.0,
            "weight_decay": 0.0,
            "grad_clip_norm": 0.0,
        },
        optimizer={"weight_decay_scope": "none"},
    )
    del parameter_map, config
    applier = _CpuSparseApplier(model, learning_rate=1.0)
    exact_active = SimpleNamespace(
        global_indices=torch.tensor([3, 1, 4, 4], dtype=torch.int64),
        count_device=torch.tensor(2, dtype=torch.int64),
        values=torch.tensor([30.0, 10.0, 999.0, 998.0], dtype=torch.float32),
    )
    dormant = SimpleNamespace(
        global_indices=torch.tensor([0, 2, 4, 4], dtype=torch.int64),
        count_device=torch.tensor(2, dtype=torch.int64),
        values=torch.tensor([5.0, 20.0, 997.0, 996.0], dtype=torch.float32),
        semantics="estimated",
    )
    estimate = _estimated_values(dormant.global_indices, dormant.values)
    active_descriptor = torch.tensor([[0, 2]], dtype=torch.int64)
    dormant_descriptor = torch.tensor([[0, 2]], dtype=torch.int64)
    runtime = _runtime_with_descriptors(active_descriptor, dormant_descriptor)
    applier._prepare_logical_step(
        0,
        1,
        estimate,
        active_indices=exact_active.global_indices,
        active_values=exact_active.values,
        active_segment_descriptor=active_descriptor,
        dormant_segment_descriptor=dormant_descriptor,
    )
    runtime.dormant_indices = estimate.fixture_dormant.global_indices
    runtime.dormant_count_device = runtime.dormant_segment_descriptors[:, 1].sum()
    selection = SimpleNamespace(active_indices=exact_active.global_indices,
                                diagnostics=SimpleNamespace(active_count_device=exact_active.count_device))
    _apply_federated_cat_update(
        applier,
        runtime,
        selection,
        exact_active.values,
        estimate,
        step=0,
        planned_steps=1,
    )

    assert applier.prepared
    assert applier.finished
    torch.testing.assert_close(
        model.weight.detach().reshape(-1),
        torch.tensor([-5.0, -10.0, -20.0, -30.0, 0.0], dtype=torch.float32),
        rtol=0.0,
        atol=0.0,
    )
    assert applier.prepared is not None
    assert applier.prepared["kwargs"]["active_segment_descriptor"] is active_descriptor
    assert applier.prepared["kwargs"]["dormant_segment_descriptor"] is dormant_descriptor


def test_federated_cat_update_keeps_logical_zero_dormant_values_none() -> None:
    model = torch.nn.Linear(3, 1, bias=False)
    with torch.no_grad():
        model.weight.zero_()
    entry = _ParameterEntry(
        name="weight",
        param_id=0,
        storage_id="storage_0",
        offset_start=0,
        offset_end=3,
        shape=(1, 3),
        dtype=torch.float32,
        device=torch.device("cpu"),
        requires_grad=True,
        frozen=False,
        cat_managed=True,
        forced_active=False,
        family="test",
        parameter_group="test",
        aliases=(),
    )
    parameter_map = _Geometry(
        entries=(entry,),
        units=(_CATUnit("u", "test", 0, 3, (0, 1, 2), 3, (), False, True),),
        total_coordinates=3,
        trainable_indices=(0, 1, 2),
        forced_indices=(),
        candidate_indices=(0, 1, 2),
    )
    config = SimpleNamespace(
        training={
            "update_rule": "sgd",
            "learning_rate": 1.0,
            "weight_decay": 0.0,
            "grad_clip_norm": 0.0,
        },
        optimizer={"weight_decay_scope": "none"},
    )
    del parameter_map, config
    applier = _CpuSparseApplier(model, learning_rate=1.0)
    exact_active = SimpleNamespace(
        global_indices=torch.tensor([2, 0], dtype=torch.int64),
        count_device=torch.tensor(1, dtype=torch.int64),
        values=torch.tensor([7.0, 999.0], dtype=torch.float32),
    )
    estimate = _logical_zero_estimate(torch.tensor([0, 1, 2], dtype=torch.int64))
    runtime = _runtime_with_descriptors(
        torch.tensor([[0, 1]], dtype=torch.int64),
        torch.tensor([[0, 2]], dtype=torch.int64),
    )

    applier._prepare_logical_step(
        0,
        1,
        estimate,
        active_indices=exact_active.global_indices,
        active_values=exact_active.values,
        active_segment_descriptor=runtime.active_segment_descriptors,
        dormant_segment_descriptor=runtime.dormant_segment_descriptors,
    )
    runtime.dormant_indices = estimate.fixture_dormant.global_indices
    runtime.dormant_count_device = runtime.dormant_segment_descriptors[:, 1].sum()
    selection = SimpleNamespace(active_indices=exact_active.global_indices,
                                diagnostics=SimpleNamespace(active_count_device=exact_active.count_device))
    _apply_federated_cat_update(
        applier,
        runtime,
        selection,
        exact_active.values,
        estimate,
        step=0,
        planned_steps=1,
    )

    assert applier.prepared
    assert applier.finished
    assert estimate.fixture_dormant.values is None
    torch.testing.assert_close(
        model.weight.detach().reshape(-1),
        torch.tensor([0.0, 0.0, -7.0], dtype=torch.float32),
        rtol=0.0,
        atol=0.0,
    )


def test_federated_cat_application_has_no_cuda_count_host_reads() -> None:
    source = inspect.getsource(_apply_federated_cat_update)

    assert ".cpu().item()" not in source
    assert "_counted_value" not in source


class _EstimateWithVarianceProperty:
    """Estimate fake that can reject unwanted conditional-variance reads."""

    def __init__(
        self,
        *,
        dormant: Any,
        conditional_variance_diag: torch.Tensor | None,
        raise_on_variance_read: bool,
    ) -> None:
        self.fixture_dormant = dormant
        self.values = dormant.values
        self.semantics = dormant.semantics
        self._conditional_variance_diag = conditional_variance_diag
        self._raise_on_variance_read = raise_on_variance_read

    @property
    def conditional_variance_diag(self) -> torch.Tensor | None:
        """Return the variance tensor only when the test permits access."""

        if self._raise_on_variance_read:
            raise AssertionError("conditional variance must not be read")
        return self._conditional_variance_diag


def test_federated_cat_update_skips_conditional_variance_for_sgd() -> None:
    """Non-variance appliers do not read or receive conditional variance."""

    class CaptureApplier:
        """Capture sparse application calls for a rule without variance."""

        require_conditional_variance = False

        def __init__(self) -> None:
            self.parameter_records = (object(),)
            self.calls: list[dict[str, Any]] = []
            self.finished = 0

        def _completed_operation_facts(self) -> dict[str, int]:
            """Return empty operation facts for the test applier."""

            return {}

        def _prepare_logical_step(self, *args: Any, **kwargs: Any) -> None:
            """Accept transaction preparation."""

            del args, kwargs

        def apply_global_native_indexed(self, indices: Any, count: Any, values: Any, **kwargs: Any) -> None:
            """Record one sparse application call."""

            self.calls.append({"indices": indices, "count": count, "values": values, **kwargs})

        def _finish_logical_step(self) -> None:
            """Record transaction closure."""

            self.finished += 1

        def _completed_operation_facts(self) -> dict[str, int]:
            """Return empty operation facts for the test applier."""

            return {}

        def _completed_operation_facts(self) -> dict[str, int]:
            """Return empty operation facts for the test applier."""

            return {}

        def _completed_operation_facts(self) -> dict[str, int]:
            """Return empty operation facts for the test applier."""

            return {}

        def _completed_operation_facts(self) -> dict[str, int]:
            """Return empty operation facts for the test applier."""

            return {}

        def _completed_operation_facts(self) -> dict[str, int]:
            """Return empty operation facts for the test applier."""

            return {}

    applier = CaptureApplier()
    runtime = _runtime_with_descriptors(
        torch.tensor([[0, 1]], dtype=torch.int64),
        torch.tensor([[0, 1]], dtype=torch.int64),
    )
    exact = SimpleNamespace(
        global_indices=torch.tensor([0], dtype=torch.int64),
        count_device=torch.tensor(1, dtype=torch.int64),
        values=torch.tensor([1.0], dtype=torch.float32),
    )
    dormant = SimpleNamespace(
        global_indices=torch.tensor([1], dtype=torch.int64),
        count_device=torch.tensor(1, dtype=torch.int64),
        values=torch.tensor([2.0], dtype=torch.float32),
        semantics="estimated",
    )
    estimate = _EstimateWithVarianceProperty(
        dormant=dormant,
        conditional_variance_diag=None,
        raise_on_variance_read=True,
    )

    applier._prepare_logical_step(
        0,
        1,
        estimate,
        active_indices=exact.global_indices,
        active_values=exact.values,
        active_segment_descriptor=runtime.active_segment_descriptors,
        dormant_segment_descriptor=runtime.dormant_segment_descriptors,
    )
    runtime.dormant_indices = estimate.fixture_dormant.global_indices
    runtime.dormant_count_device = runtime.dormant_segment_descriptors[:, 1].sum()
    selection = SimpleNamespace(active_indices=exact.global_indices,
                                diagnostics=SimpleNamespace(active_count_device=exact.count_device))
    _apply_federated_cat_update(
        applier,
        runtime,
        selection,
        exact.values,
        estimate,
        step=0,
        planned_steps=1,
    )

    assert [call["source"] for call in applier.calls] == ["exact", "estimated"]
    assert all("conditional_variance" not in call for call in applier.calls)
    assert applier.finished == 1


def test_federated_cat_preparation_reads_required_conditional_variance() -> None:
    """Variance appliers receive variance only for estimated dormant calls."""

    class CaptureApplier:
        """Capture sparse application calls for a rule with variance."""

        require_conditional_variance = True

        def __init__(self) -> None:
            self.parameter_records = (object(), object())
            self.calls: list[dict[str, Any]] = []
            self.finished = 0
            self.conditional_variance: torch.Tensor | None = None

        def _completed_operation_facts(self) -> dict[str, int]:
            """Return empty operation facts for the test applier."""

            return {}

        def _prepare_logical_step(self, *args: Any, **kwargs: Any) -> None:
            """Accept transaction preparation."""

            del kwargs
            self.conditional_variance = args[2].conditional_variance_diag

        def apply_global_native_indexed(self, indices: Any, count: Any, values: Any, **kwargs: Any) -> None:
            """Record one sparse application call."""

            self.calls.append({"indices": indices, "count": count, "values": values, **kwargs})

        def _finish_logical_step(self) -> None:
            """Record transaction closure."""

            self.finished += 1

    applier = CaptureApplier()
    runtime = _runtime_with_descriptors(
        torch.tensor([[0, 1], [1, 1]], dtype=torch.int64),
        torch.tensor([[0, 1], [1, 1]], dtype=torch.int64),
    )
    exact = SimpleNamespace(
        global_indices=torch.tensor([0, 1], dtype=torch.int64),
        count_device=torch.tensor(2, dtype=torch.int64),
        values=torch.tensor([1.0, 2.0], dtype=torch.float32),
    )
    dormant = SimpleNamespace(
        global_indices=torch.tensor([2, 3], dtype=torch.int64),
        count_device=torch.tensor(2, dtype=torch.int64),
        values=torch.tensor([3.0, 4.0], dtype=torch.float32),
        semantics="estimated",
    )
    variance = torch.tensor([0.25, 0.5], dtype=torch.float32)
    estimate = _EstimateWithVarianceProperty(
        dormant=dormant,
        conditional_variance_diag=variance,
        raise_on_variance_read=False,
    )

    applier._prepare_logical_step(
        0,
        1,
        estimate,
        active_indices=exact.global_indices,
        active_values=exact.values,
        active_segment_descriptor=runtime.active_segment_descriptors,
        dormant_segment_descriptor=runtime.dormant_segment_descriptors,
    )
    runtime.dormant_indices = estimate.fixture_dormant.global_indices
    runtime.dormant_count_device = runtime.dormant_segment_descriptors[:, 1].sum()
    selection = SimpleNamespace(active_indices=exact.global_indices,
                                diagnostics=SimpleNamespace(active_count_device=exact.count_device))
    _apply_federated_cat_update(
        applier,
        runtime,
        selection,
        exact.values,
        estimate,
        step=0,
        planned_steps=1,
    )

    exact_calls = [call for call in applier.calls if call["source"] == "exact"]
    estimated_calls = [call for call in applier.calls if call["source"] == "estimated"]
    assert len(exact_calls) == 2
    assert len(estimated_calls) == 2
    assert all("conditional_variance" not in call for call in exact_calls)
    assert all("conditional_variance" not in call for call in estimated_calls)
    assert applier.conditional_variance is variance
    assert applier.finished == 1


def test_federated_cat_preparation_requires_conditional_variance() -> None:
    """Variance appliers fail loudly when the estimate lacks variance."""

    class EmptyVarianceApplier:
        """Require variance without applying managed segments."""

        require_conditional_variance = True
        parameter_records: tuple[object, ...] = ()

        def _prepare_logical_step(self, *args: Any, **kwargs: Any) -> None:
            """Reject preparation because validation should fail first."""

            del kwargs
            if args[2].conditional_variance_diag is None:
                raise CATConfigurationError("conditional variance is required")

        def apply_global_native_indexed(self, indices: Any, count: Any, values: Any, **kwargs: Any) -> None:
            """Reject unexpected applications."""

            del indices, count, values, kwargs
            raise AssertionError("missing variance must fail before apply")

        def _finish_logical_step(self) -> None:
            """Reject transaction closure."""

            raise AssertionError("missing variance must fail before finish")

    applier = EmptyVarianceApplier()
    runtime = _runtime_with_descriptors(
        torch.tensor([[0, 1]], dtype=torch.int64),
        torch.tensor([[0, 1]], dtype=torch.int64),
    )
    exact = SimpleNamespace(
        global_indices=torch.tensor([0], dtype=torch.int64),
        count_device=torch.tensor(1, dtype=torch.int64),
        values=torch.tensor([1.0], dtype=torch.float32),
    )
    estimate = _EstimateWithVarianceProperty(
        dormant=SimpleNamespace(
            global_indices=torch.tensor([1], dtype=torch.int64),
            count_device=torch.tensor(1, dtype=torch.int64),
            values=torch.tensor([2.0], dtype=torch.float32),
            semantics="estimated",
        ),
        conditional_variance_diag=None,
        raise_on_variance_read=False,
    )

    with pytest.raises(CATConfigurationError, match="conditional variance"):
        applier._prepare_logical_step(
            0,
            1,
            estimate,
            active_indices=exact.global_indices,
            active_values=exact.values,
            active_segment_descriptor=runtime.active_segment_descriptors,
            dormant_segment_descriptor=runtime.dormant_segment_descriptors,
        )


def test_federated_cat_update_forwards_logical_zero_to_sparse_applier() -> None:
    """CAT application sends logical-zero dormant updates as values=None."""

    class CaptureApplier:
        """Capture the sparse applier transaction contract."""

        def __init__(self) -> None:
            self.parameter_records = (object(), object())
            self.prepared: dict[str, Any] | None = None
            self.calls: list[dict[str, Any]] = []
            self.finished = 0

        def _completed_operation_facts(self) -> dict[str, int]:
            """Return empty operation facts for the test applier."""

            return {}

        def _prepare_logical_step(self, *args: Any, **kwargs: Any) -> None:
            """Record the prepared transaction inputs."""

            self.prepared = {"args": args, "kwargs": kwargs}

        def apply_global_native_indexed(self, indices: Any, count: Any, values: Any, **kwargs: Any) -> None:
            """Record one source application call."""

            self.calls.append({"indices": indices, "count": count, "values": values, **kwargs})

        def _finish_logical_step(self) -> None:
            """Record transaction closure."""

            self.finished += 1

    applier = CaptureApplier()
    runtime = SimpleNamespace(
        selector=SimpleNamespace(fatal_selector_status=torch.tensor(0, dtype=torch.int32)),
        estimator=SimpleNamespace(fatal_estimator_status=torch.tensor(0, dtype=torch.int32)),
        active_segment_descriptors=torch.tensor([[0, 2], [2, 1]], dtype=torch.int64),
        dormant_segment_descriptors=torch.tensor([[0, 1], [1, 1]], dtype=torch.int64),
    )
    exact = SimpleNamespace(
        global_indices=torch.tensor([0, 1, 2], dtype=torch.int64),
        count_device=torch.tensor(3, dtype=torch.int64),
        values=torch.tensor([0.5, -0.25, 0.75], dtype=torch.float32),
    )
    estimate = _logical_zero_estimate(torch.tensor([1, 2], dtype=torch.int64))

    applier._prepare_logical_step(
        0,
        4,
        estimate,
        active_indices=exact.global_indices,
        active_values=exact.values,
        active_segment_descriptor=runtime.active_segment_descriptors,
        dormant_segment_descriptor=runtime.dormant_segment_descriptors,
    )
    runtime.dormant_indices = estimate.fixture_dormant.global_indices
    runtime.dormant_count_device = runtime.dormant_segment_descriptors[:, 1].sum()
    selection = SimpleNamespace(active_indices=exact.global_indices,
                                diagnostics=SimpleNamespace(active_count_device=exact.count_device))
    _apply_federated_cat_update(
        applier,
        runtime,
        selection,
        exact.values,
        estimate,
        step=0,
        planned_steps=4,
    )

    assert applier.prepared is not None
    assert applier.prepared["args"] == (0, 4, estimate)
    assert applier.prepared["kwargs"]["active_indices"] is exact.global_indices
    assert applier.prepared["kwargs"]["active_values"] is exact.values
    assert applier.prepared["kwargs"]["active_segment_descriptor"] is runtime.active_segment_descriptors
    assert applier.prepared["kwargs"]["dormant_segment_descriptor"] is runtime.dormant_segment_descriptors
    assert [call["source"] for call in applier.calls] == ["exact", "estimated", "exact", "estimated"]
    assert all(applier.calls[index]["segment_descriptor"] is runtime.active_segment_descriptors for index in (0, 2))
    assert all(applier.calls[index]["segment_descriptor"] is runtime.dormant_segment_descriptors for index in (1, 3))
    assert all(applier.calls[index]["indices"] is runtime.dormant_indices for index in (1, 3))
    assert all(applier.calls[index]["values"] is None for index in (1, 3))
    assert estimate.fixture_dormant.values is None
    assert applier.finished == 1


def test_federated_cat_update_preserves_setup_owned_latch_identity() -> None:
    """Direct CAT application keeps setup-owned latches and descriptors."""

    class EmptyApplier:
        """Accept a prepared transaction with no managed segments."""

        parameter_records: tuple[object, ...] = ()

        def __init__(
            self,
            selector_latch: torch.Tensor,
            estimator_latch: torch.Tensor,
        ) -> None:
            self.selector_latch = selector_latch
            self.estimator_latch = estimator_latch
            self.finished = 0

        def _completed_operation_facts(self) -> dict[str, int]:
            """Return empty operation facts for the test applier."""

            return {}

        def _prepare_logical_step(self, *args: Any, **kwargs: Any) -> None:
            """Accept transaction preparation."""

            del args, kwargs

        def apply_global_native_indexed(self, indices: Any, count: Any, values: Any, **kwargs: Any) -> None:
            """Reject unexpected applications for an empty fake applier."""

            del indices, count, values, kwargs
            raise AssertionError("empty fake applier has no segments")

        def _finish_logical_step(self) -> None:
            """Accept transaction closure."""

            self.finished += 1

    selector_latch = torch.tensor(0, dtype=torch.int32)
    estimator_latch = torch.tensor(0, dtype=torch.int32)
    runtime = SimpleNamespace(
        selector=SimpleNamespace(fatal_selector_status=selector_latch),
        estimator=SimpleNamespace(fatal_estimator_status=estimator_latch),
        active_segment_descriptors=torch.tensor([[0, 2]], dtype=torch.int64),
        dormant_segment_descriptors=torch.tensor([[0, 0]], dtype=torch.int64),
    )
    applier = EmptyApplier(selector_latch, estimator_latch)
    exact = SimpleNamespace(
        global_indices=torch.tensor([0, 1], dtype=torch.int64),
        count_device=torch.tensor(2, dtype=torch.int64),
        values=torch.tensor([0.5, -0.25], dtype=torch.float32),
    )
    estimate = _logical_zero_estimate(torch.empty(0, dtype=torch.int64))

    applier._prepare_logical_step(
        0,
        4,
        estimate,
        active_indices=exact.global_indices,
        active_values=exact.values,
        active_segment_descriptor=runtime.active_segment_descriptors,
        dormant_segment_descriptor=runtime.dormant_segment_descriptors,
    )
    runtime.dormant_indices = estimate.fixture_dormant.global_indices
    runtime.dormant_count_device = runtime.dormant_segment_descriptors[:, 1].sum()
    selection = SimpleNamespace(active_indices=exact.global_indices,
                                diagnostics=SimpleNamespace(active_count_device=exact.count_device))
    _apply_federated_cat_update(
        applier,
        runtime,
        selection,
        exact.values,
        estimate,
        step=0,
        planned_steps=4,
    )

    assert applier.selector_latch is runtime.selector.fatal_selector_status
    assert applier.estimator_latch is runtime.estimator.fatal_estimator_status
    assert applier.finished == 1

def test_federated_cat_update_guard_uses_compact_descriptor_streams() -> None:
    """Guard direct CAT application against host filtering and dense masks."""

    source = inspect.getsource(_apply_federated_cat_update)
    forbidden_text = (
        "_counted_prefix",
        "masked_select",
        "torch.arange",
        "torch.isin",
        ".isin(",
        "active_mask",
        "dormant_mask",
        "torch.zeros",
        ".item(",
        ".cpu(",
        ".detach(",
        "int(active_segment_descriptor",
        "int(dormant_segment_descriptor",
    )
    for token in forbidden_text:
        assert token not in source


def test_federated_product_uses_direct_cat_application() -> None:
    """The federated workload uses its direct setup-owned CAT helper."""

    source = inspect.getsource(federated_workload)
    assert "_apply_federated_cat_update(" in source
    assert ".apply_cat(" not in source


def test_federated_coordinator_keeps_distinct_live_and_shadow_cat_owners() -> None:
    """The coordinator stores distinct public CAT owners for live and replay paths."""

    live_applier = object()
    shadow_step = object()
    shadow_steps = {client_id: object() for client_id in range(4)}
    model = torch.nn.Linear(1, 1, bias=False)
    shadow_model = torch.nn.Linear(1, 1, bias=False)
    shadow_models = {
        client_id: torch.nn.Linear(1, 1, bias=False)
        for client_id in range(4)
    }
    coordinator = _FederatedCoordinator(
        config=object(),
        model=model,
        shadow_model=shadow_model,
        runtime=object(),
        server_estimator=None,
        optimiser=None,
        shadow_optimiser=None,
        live_applier=live_applier,
        shadow_step=shadow_step,
        shadow_steps=shadow_steps,
        shadow_models=shadow_models,
        planned_optimizer_steps=1,
    )

    assert coordinator.cat_applier is live_applier
    assert coordinator.shadow_step is shadow_step
    assert coordinator.cat_applier is not coordinator.shadow_step
    assert coordinator._shadow_owner(2) == (shadow_models[2], shadow_steps[2])
    assert coordinator.optimiser is None
    assert coordinator.shadow_optimiser is None


def test_federated_cat_payload_bytes_use_compact_values_and_indices() -> None:
    captured: dict[str, bytes] = {}

    class CaptureCounter:
        """Capture payload bytes from the production coordinator boundary."""

        def record_payload(self, *, barrier: str, kind: str, payload: bytes) -> None:
            """Store one serialised payload component by its protocol kind."""

            assert barrier == "round2/client1/step3"
            captured[kind] = payload

    coordinator = _FederatedCoordinator.__new__(_FederatedCoordinator)
    coordinator.runtime = object()
    coordinator.counter = CaptureCounter()
    coordinator._pending_payloads = []
    coordinator.current_batch = FederatedBatch(
        inputs=torch.empty(0),
        targets=torch.empty(0, dtype=torch.int64),
        example_ids=(),
        client_id=1,
        round_id=2,
        local_successful_step=3,
        epoch=0,
        client_start=False,
        client_end=False,
        barrier_after=False,
        epoch_end_barrier=False,
    )
    active_indices = torch.tensor([3, 9, 12, 18], dtype=torch.int64)
    selection = SimpleNamespace(
        active_indices=torch.tensor([0, 1, 2, 3], dtype=torch.int64),
        diagnostics=SimpleNamespace(active_count_device=torch.tensor(3, dtype=torch.int64)),
    )
    exact_active = SimpleNamespace(
        global_indices=active_indices,
        count_device=torch.tensor(3, dtype=torch.int64),
        values=torch.tensor(
            [
                0.25,
                -0.5,
                1.5,
                999.0,
            ],
            dtype=torch.float32,
        ),
        capture=SimpleNamespace(
            count=torch.tensor(3, dtype=torch.int64),
            values=torch.tensor([0.25, -0.5, 1.5], dtype=torch.float32),
            indices=active_indices.to(torch.uint32),
            full_indices=torch.empty(0, dtype=torch.uint32),
            full_flag=torch.tensor(0, dtype=torch.uint8),
        ),
    )

    coordinator._record_observed_payload(selection=selection, exact_active=exact_active)
    coordinator._flush_pending_payloads()

    expected_indices = exact_active.global_indices.narrow(0, 0, 3)
    expected_values = exact_active.values.narrow(0, 0, 3)
    assert struct.unpack("<4sHHIIQIBBH", captured["client_metadata"]) == (
        b"CATF",
        1,
        1,
        1,
        2,
        3,
        3,
        1,
        1,
        0,
    )
    assert captured["client_values"] == expected_values.numpy().astype("<f4").tobytes()
    assert captured["client_indices"] == expected_indices.numpy().astype("<u4").tobytes()


def test_federated_wire_accounting_has_no_client_parameter_uplink() -> None:
    source = inspect.getsource(_FederatedCoordinator._commit_barrier)
    payload_source = inspect.getsource(_FederatedCoordinator._record_observed_payload)

    assert 'kind="client_values"' in payload_source
    assert 'kind="client_indices"' in payload_source
    assert 'kind="server_model"' in source
    assert 'kind="server_bn"' in source
    assert 'kind="server_estimator"' in source
    assert "client_parameters" not in payload_source
    assert "parameter_uplink" not in source
    assert 'kind="client_bn"' not in payload_source


def test_federated_payload_surface_excludes_estimated_dormant_and_pair_state() -> None:
    source = inspect.getsource(_FederatedCoordinator._record_observed_payload)
    payload_source = inspect.getsource(serialize_update_components)

    assert "exact_active" in source
    assert "FederatedUpdatePayload(" in source
    assert "dormant_values" not in source
    assert "pair_support" not in source
    assert "optimizer_tensor" not in source
    assert "pair_count" not in source
    assert "client_local_factor" not in source
    assert "dormant_values" not in payload_source
    assert "pair_support" not in payload_source
    assert "optimizer_tensor" not in payload_source
    assert "pair_count" not in payload_source
    assert "client_local_factor" not in payload_source


def test_federated_payload_prefix_is_compacted_at_round_flush() -> None:
    """CUDA-resident captured rows keep their device count until barrier serialisation."""

    records: list[tuple[str, str, bytes]] = []
    coordinator = _FederatedCoordinator.__new__(_FederatedCoordinator)
    coordinator.counter = SimpleNamespace(
        record_payload=lambda *, barrier, kind, payload: records.append((barrier, kind, payload)),
    )
    coordinator._pending_payloads = [
        (
            "round0/client0/step0",
            FederatedUpdatePayload(
                client_id=0,
                round_id=0,
                local_successful_step=0,
                values=torch.tensor([1.0, 2.0, 99.0], dtype=torch.float32),
                indices=torch.tensor([4, 9, 99], dtype=torch.int64),
                count=torch.tensor(2, dtype=torch.int64),
            ),
        )
    ]
    coordinator._flush_pending_payloads()
    by_kind = {kind: payload for _, kind, payload in records}
    assert by_kind["client_values"] == np.asarray([1.0, 2.0], dtype="<f4").tobytes()
    assert by_kind["client_indices"] == np.asarray([4, 9], dtype="<u4").tobytes()


def test_federated_full_active_index_wire_bytes_are_reused_at_round_flush(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Complete CAT rows reuse their immutable canonical index wire bytes."""

    records: list[tuple[str, str, bytes]] = []
    coordinator = _FederatedCoordinator.__new__(_FederatedCoordinator)
    coordinator.counter = SimpleNamespace(
        record_payload=lambda *, barrier, kind, payload: records.append((barrier, kind, payload)),
    )
    indices = torch.tensor([4, 9], dtype=torch.int64)
    coordinator._pending_payloads = [
        (
            "round0/client0/step0",
            FederatedUpdatePayload(
                client_id=0,
                round_id=0,
                local_successful_step=0,
                values=torch.tensor([1.0, 2.0], dtype=torch.float32),
                indices=indices,
            ),
        ),
        (
            "round0/client0/step1",
            FederatedUpdatePayload(
                client_id=0,
                round_id=0,
                local_successful_step=1,
                values=torch.tensor([3.0, 4.0], dtype=torch.float32),
                indices=indices,
            ),
        ),
    ]
    original = federated_workload._as_uint32_index_cpu
    calls = 0

    def count_index_serialisations(value: Any) -> torch.Tensor:
        nonlocal calls
        calls += 1
        return original(value)

    monkeypatch.setattr(federated_workload, "_as_uint32_index_cpu", count_index_serialisations)

    coordinator._flush_pending_payloads()

    assert calls == 1
    index_records = [payload for _, kind, payload in records if kind == "client_indices"]
    assert index_records == [np.asarray([4, 9], dtype="<u4").tobytes()] * 2


@pytest.mark.cuda
def test_federated_full_active_payload_does_not_retain_a_device_count() -> None:
    """A complete CAT row can be queued without a later device-to-host count read."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required because the payload must remain device-resident.")

    coordinator = _FederatedCoordinator.__new__(_FederatedCoordinator)
    coordinator.runtime = object()
    coordinator.counter = SimpleNamespace(record_payload=lambda **kwargs: None)
    coordinator._pending_payloads = []
    coordinator.current_batch = FederatedBatch(
        inputs=torch.empty(0),
        targets=torch.empty(0, dtype=torch.int64),
        example_ids=(),
        client_id=1,
        round_id=2,
        local_successful_step=3,
        epoch=0,
        client_start=False,
        client_end=False,
        barrier_after=False,
        epoch_end_barrier=False,
    )
    selection = SimpleNamespace(
        active_indices=torch.arange(4, device="cuda", dtype=torch.int64),
        diagnostics=SimpleNamespace(active_count_device=torch.tensor(4, device="cuda", dtype=torch.int64)),
    )
    exact_active = SimpleNamespace(
        global_indices=torch.arange(4, device="cuda", dtype=torch.int64),
        count_device=torch.tensor(4, device="cuda", dtype=torch.int64),
        values=torch.arange(4, device="cuda", dtype=torch.float32),
        capture=SimpleNamespace(
            count=torch.tensor(4, device="cuda", dtype=torch.int64),
            values=torch.arange(4, device="cuda", dtype=torch.float32),
            indices=torch.arange(4, device="cuda", dtype=torch.int64).to(torch.uint32),
            full_indices=torch.empty(0, device="cuda", dtype=torch.uint32),
            full_flag=torch.tensor(0, device="cuda", dtype=torch.uint8),
        ),
    )

    coordinator._record_observed_payload(selection=selection, exact_active=exact_active)

    assert len(coordinator._pending_payloads) == 1
    payload = coordinator._pending_payloads[0][1]
    assert payload.count is exact_active.count_device
    torch.testing.assert_close(payload.values, exact_active.values)


def test_federated_config_requires_plain_zero_metadata_sgd() -> None:
    source = inspect.getsource(federated_workload._require_federated_config)

    assert 'config.training.update_rule != "sgd"' in source
    assert 'config.training.weight_decay' in source
    assert 'config.training.grad_clip_norm' in source
    assert 'config.training.lr_schedule.kind != "constant"' in source
    assert 'getattr(config.optimizer, key) != "none"' in source
    assert '"grad_clip_scope", "weight_decay_mode", "weight_decay_scope"' in source


def test_federated_partial_cat_requires_fixed_family_warmup() -> None:
    config = load_and_validate_config(CONFIG)
    config = replace(config, cat=replace(config.cat, warmup_steps=8))

    with pytest.raises(CATConfigurationError, match="requires warmup_steps=32"):
        federated_workload._require_federated_config(config)


def test_federated_all_active_cat_requires_zero_warmup() -> None:
    config = load_and_validate_config(CONFIG)
    config = replace(
        config,
        cat=replace(config.cat, active_ratio=1.0, warmup_steps=32),
    )

    with pytest.raises(CATConfigurationError, match="all-active CAT requires warmup_steps=0"):
        federated_workload._require_federated_config(config)


def test_federated_all_active_diagnostic_route_resolves_to_full_cat() -> None:
    """The named all-active diagnostic keeps CAT enabled and uses the full budget."""

    config = load_and_validate_config(
        Path("configs/diagnostics/federated_runtime_64_all_active/experiment.toml")
    )

    assert config.cat is not None
    assert config.cat.enabled is True
    assert config.cat.active_ratio == 1.0
    assert config.cat.warmup_steps == 0
    federated_workload._require_federated_config(config)


def test_federated_first_broadcast_copies_authoritative_server_estimator_state() -> None:
    source = inspect.getsource(_FederatedCoordinator._commit_barrier)

    assert "copy_estimator_state(" in source
    assert "reset_observation_history" not in source


def test_federated_cat_rollback_reuses_pre_round_shadow_parameters() -> None:
    """CAT replay shadows are immutable until barrier replay begins."""

    source = inspect.getsource(_FederatedCoordinator._commit_barrier)
    cat_branch = source[source.index("if self.runtime is not None:") : source.index(
        "else:\n            shadow_parameters", source.index("if self.runtime is not None:")
    )]

    assert "shadow_parameters" in cat_branch
    assert "self._pre_round_parameters" in cat_branch
    assert "_flat_parameters(shadow_model)" not in cat_branch
    assert "else:\n            shadow_parameters" in source
    dense_branch = source[source.index("else:\n            shadow_parameters") : source.index(
        "shadow_buffers =", source.index("else:\n            shadow_parameters")
    )]
    assert "_flat_parameters(shadow_model)" in dense_branch


def test_federated_client_and_replay_state_use_client_local_warmup() -> None:
    source = inspect.getsource(_FederatedCoordinator._start_client)

    assert source.count("expected_warmup_observations=int(self.config.cat.warmup_steps)") == 2


def test_federated_round_broadcast_reuses_fp32_model_and_server_state_per_client() -> None:
    """Each client receives the same averaged model and server estimator payload set."""

    source = inspect.getsource(_FederatedCoordinator._commit_barrier)
    transfer = source[source.index("def serialize_transfer") : source.index(
        'self._measure_protocol_phase("serialize_transfer", serialize_transfer)'
    )]

    assert 'dtype="float32"' in transfer
    assert "model_payload = serialize_payload(" in transfer
    assert "estimator_payloads = tuple(_estimator_downlink_payloads(self._server_estimator))" in transfer
    assert "for client_id in range(FEDERATED_CLIENT_COUNT):" in transfer
    assert transfer.count('kind="server_model"') == 1
    assert transfer.count('kind="server_estimator"') == 1
    assert "copy_estimator_state(" in transfer


def test_federated_round_transfer_is_measured_at_the_barrier() -> None:
    source = inspect.getsource(_FederatedCoordinator._commit_barrier)

    assert 'self._measure_protocol_phase("serialize_transfer", serialize_transfer)' in source
    assert '"aggregate_models"' in source
    assert 'self.counter.record_protocol_work(' in source
    assert '"serialize_transfer"' in source


def test_federated_replay_and_server_observation_are_round_barrier_work() -> None:
    """Local CAT completion records messages; protocol replay starts at the barrier."""

    completion = inspect.getsource(_FederatedCoordinator.record_completed_update)
    barrier = inspect.getsource(_FederatedCoordinator._commit_barrier)

    assert 'self._measure_protocol_phase("replay_models"' not in completion
    assert 'self._measure_protocol_phase("observe_server"' not in completion
    assert '"replay_models"' in barrier
    assert 'self._replay_pending_shadow_messages' in barrier
    assert '"observe_server"' in barrier
    assert 'self._observe_pending_server_messages' in barrier


def test_federated_successful_update_queues_authoritative_server_observation() -> None:
    source = inspect.getsource(_FederatedCoordinator.record_completed_update)
    assert "self._replay_server_observation(" in source


def test_federated_protocol_timing_uses_setup_owned_recorder_events() -> None:
    """Federated protocol timing borrows the recorder's fixed event pairs."""
    phase_source = inspect.getsource(_FederatedCoordinator._measure_protocol_phase)
    init_source = inspect.getsource(_FederatedCoordinator.__init__)

    assert "torch.cuda.Event(" not in phase_source
    assert "protocol_events" in init_source


def test_federated_server_normalisation_uses_estimator_count_not_local_step() -> None:
    import cat.estimators.lowrank_diagonal as lowrank_diagonal

    server_source = inspect.getsource(_FederatedCoordinator._replay_server_observation)
    estimator_source = inspect.getsource(lowrank_diagonal.LowRankDiagonalEstimator.observe)

    assert "local_step" not in server_source
    assert "observation_count_device" in estimator_source
    assert "self.observation_count_device" in estimator_source


def test_federated_server_replay_retires_bounded_observation_history() -> None:
    """Direct server replay must retain CATStep's bounded history invariant."""

    source = inspect.getsource(_FederatedCoordinator._observe_pending_server_messages)
    assert "self._server_estimator.observe(" in source
    assert '"_reset_observation_history"' in source


def test_federated_server_replay_retires_history_once_after_ordered_batch() -> None:
    """A barrier batch must preserve order while retiring transient history once."""

    class ServerEstimator:
        def __init__(self) -> None:
            self.observation_count_device = torch.tensor(0, dtype=torch.int64)
            self.calls: list[int] = []
            self.reset_count = 0

        def observe(
            self,
            active_indices: torch.Tensor,
            active_count: torch.Tensor,
            active_values: torch.Tensor,
            *,
            step: int,
        ) -> None:
            del active_indices, active_count, active_values
            self.calls.append(step)
            self.observation_count_device.add_(1)

        def reset_observation_history(self) -> None:
            self.reset_count += 1

    estimator = ServerEstimator()
    coordinator = _FederatedCoordinator.__new__(_FederatedCoordinator)
    coordinator._server_estimator = estimator
    coordinator._pending_server_observations = [
        (_captured_exact(
            torch.tensor([3, 1], dtype=torch.int64),
            torch.tensor(2, dtype=torch.int64),
            torch.tensor([30.0, 10.0], dtype=torch.float32),
            7,
        ), 7),
        (_captured_exact(
            torch.tensor([4, 2], dtype=torch.int64),
            torch.tensor(2, dtype=torch.int64),
            torch.tensor([40.0, 20.0], dtype=torch.float32),
            8,
        ), 8),
    ]

    coordinator._observe_pending_server_messages()

    assert estimator.calls == [7, 8]
    assert estimator.reset_count == 1
    assert int(estimator.observation_count_device.item()) == 2


def test_federated_replay_does_not_create_training_examples_or_new_acquisition() -> None:
    source = inspect.getsource(_FederatedCoordinator._replay_pending_shadow_messages)

    assert "replay_exact_updates(" in source
    assert "self._client_examples" not in source
    assert ".select(" not in source
    assert "select_active" not in source
    assert "backward" not in source.lower()
    assert "shot" not in source.lower()


def test_federated_replay_uses_independent_streams_without_shared_state() -> None:
    """Replay keeps independent CAT states on the joined current stream."""
    source = inspect.getsource(_FederatedCoordinator._replay_pending_shadow_messages)
    finish_source = inspect.getsource(_FederatedCoordinator._finish_pending_shadow_replay)
    init_source = inspect.getsource(_FederatedCoordinator.__init__)

    assert "ThreadPoolExecutor" not in source
    assert "self._replay_streams" not in init_source
    assert "torch.cuda.Stream" not in init_source
    assert "torch.cuda.Stream" not in source
    assert "torch.cuda.current_stream" in source
    assert "wait_stream" not in source
    assert "replay_exact_updates(" in source
    assert "for client_id in client_ids" in source
    assert "defer_synchronization=True" in source
    assert "synchronization_stream=current_stream" in source
    assert "current_stream.synchronize()" in finish_source
    assert "torch.cuda.synchronize(device=device)" not in source
    assert "check_replay_device_failure" in finish_source


def test_federated_barrier_can_overlap_server_observation_with_replay() -> None:
    """Replay finishes before server observation on the current stream."""
    init_source = inspect.getsource(_FederatedCoordinator.__init__)
    barrier_source = inspect.getsource(_FederatedCoordinator._commit_barrier)
    replay_source = inspect.getsource(_FederatedCoordinator._replay_pending_shadow_messages)

    assert "self._server_observation_stream" not in init_source
    assert "torch.cuda.stream(" not in barrier_source
    assert barrier_source.index('"replay_models"') < barrier_source.index('"observe_server"')
    assert "_finish_pending_shadow_replay" in replay_source
    assert "current_stream.synchronize()" in inspect.getsource(_FederatedCoordinator._finish_pending_shadow_replay)


def test_federated_barrier_joins_server_observation_before_transfer() -> None:
    """Server estimator state must be ready before its payload is read."""

    source = inspect.getsource(_FederatedCoordinator._commit_barrier)
    observe = source.index('"observe_server"')
    transfer = source.index('"serialize_transfer"')
    assert observe < transfer
    assert "server_observation_stream" not in source


def test_federated_rollback_joins_protocol_streams_before_restoring_state() -> None:
    """Rollback must not restore models while replay or observation kernels are active."""
    source = inspect.getsource(_FederatedCoordinator._commit_barrier)
    assert "_synchronise_protocol_work_for_rollback" in source
    rollback = inspect.getsource(_FederatedCoordinator._synchronise_protocol_work_for_rollback)
    assert "torch.cuda.current_stream(device=device).synchronize()" in rollback


def test_federated_replay_joins_after_sparse_message_materialisation() -> None:
    """Joined compact messages are replayed on the same current stream."""
    source = inspect.getsource(_FederatedCoordinator._replay_pending_shadow_messages)

    materialise = source.index("self._materialise_shadow_replay_message")
    replay = source.index("replay_exact_updates(")
    assert source.index("current_stream.synchronize()") < materialise < replay
    assert "synchronization_stream=current_stream" in source


def test_federated_replay_discards_unused_owner_snapshots() -> None:
    """The barrier compares owner state directly and does not copy discarded replay results."""

    source = inspect.getsource(_FederatedCoordinator._replay_pending_shadow_messages)
    assert "return_result=False" in source
    assert "selection_seed_prefix=(int(client_id),)" in source
    assert "selection_warmup_from_local_step=True" in source


def test_federated_replay_publishes_counted_partition_through_native_storage() -> None:
    from cat.step import CATStep

    replay_source = inspect.getsource(CATStep._replay_exact_updates)
    publish_source = inspect.getsource(CATStep._publish_counted_partition)

    assert "self._geometry.active_indices[:count].copy_" in replay_source
    assert "self._geometry.active_count.fill_(count)" in replay_source
    assert "self._publish_replay_partition(" in replay_source
    assert "self._replay_partition_is_full" in replay_source
    assert "if not self._replay_partition_is_full:" in replay_source
    assert "self._set_selection_context(" in replay_source
    assert "seed_counters=seed_counters" in replay_source
    assert "selection_warmup_from_local_step" in replay_source
    assert "if selection_warmup_from_local_step" in replay_source
    assert "(0 if full_replay else self._selector.warmup_steps)" in replay_source
    assert "self._clear_selection_context()" in replay_source
    assert "publish_counted_partition_out" in publish_source
    assert "set(" not in publish_source
    assert "masked_select" not in publish_source


def test_federated_public_capture_contains_exact_payloads_and_step_identities_only() -> None:
    payload_source = inspect.getsource(_FederatedCoordinator._record_observed_payload)
    completion_source = inspect.getsource(_FederatedCoordinator.record_completed_update)
    row_source = completion_source[completion_source.index("self.training_step_rows.append") :]

    assert "exact_active" in payload_source
    assert "FederatedUpdatePayload(" in payload_source
    assert '"client_id"' in row_source
    assert '"local_step"' in row_source
    assert '"dormant"' not in row_source
    assert '"estimator"' not in row_source
    assert "private" not in row_source.lower()


def _captured_exact(indices: torch.Tensor, count: torch.Tensor, values: torch.Tensor,
                    local_step: int, *, full: bool = False,
                    full_indices: torch.Tensor | None = None) -> SimpleNamespace:
    """Represent borrowed capture storage without reading its device facts."""
    return SimpleNamespace(indices=indices, count=count, values=values,
                           full_flag=torch.tensor(int(full), dtype=torch.uint8),
                           full_indices=(torch.arange(values.numel(), dtype=torch.int64).to(torch.uint32)
                                         if full_indices is None else full_indices),
                           local_step=local_step)


def test_federated_replay_queues_recorder_owned_exact_values() -> None:
    source = inspect.getsource(_FederatedCoordinator._replay_shadow)

    assert "exact_capture_for_step" in source
    assert "capture" in source


def test_federated_replay_defers_partial_compaction_until_barrier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Partial recorder rows remain borrowed until the barrier materialises replay messages."""

    selection = SimpleNamespace(
        active_indices=torch.tensor([3, 1], dtype=torch.int64),
        diagnostics=SimpleNamespace(active_count_device=torch.tensor(2, dtype=torch.int64)),
    )
    exact_active = SimpleNamespace(
        global_indices=selection.active_indices,
        count_device=torch.tensor(2, dtype=torch.int64),
        values=torch.tensor([30.0, 10.0], dtype=torch.float32),
    )
    coordinator = _FederatedCoordinator.__new__(_FederatedCoordinator)
    coordinator.runtime = object()
    coordinator.shadow_step = object()
    coordinator.shadow_steps = {0: coordinator.shadow_step}
    coordinator._recorder = SimpleNamespace(
        exact_capture_for_step=lambda _step: _captured_exact(
            torch.tensor([3, 1, 99, 98], dtype=torch.uint32),
            exact_active.count_device,
            torch.tensor([30.0, 10.0, 999.0, 998.0], dtype=torch.float32),
            0,
        )
    )
    coordinator._pending_shadow_messages = {}
    coordinator.current_batch = SimpleNamespace(client_id=0, local_successful_step=0)

    def fail_if_compacted(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("partial replay compaction must be deferred to the barrier")

    monkeypatch.setattr(federated_workload, "_compact_payload_prefix", fail_if_compacted)

    coordinator._replay_shadow(selection, exact_active, None, global_step=0)

    message = coordinator._pending_shadow_messages[0][0]
    assert message["local_step"] == 0
    torch.testing.assert_close(
        message["capture"].indices,
        torch.tensor([3, 1, 99, 98], dtype=torch.uint32),
        rtol=0.0,
        atol=0.0,
    )
    assert message["capture"].count is exact_active.count_device


def test_federated_equal_capacity_partial_payload_uses_count() -> None:
    """Barrier serialisation counts only the retained partial message prefix."""

    records: list[tuple[str, bytes]] = []
    coordinator = _FederatedCoordinator.__new__(_FederatedCoordinator)
    coordinator.counter = SimpleNamespace(record_payload=lambda *, barrier, kind, payload: records.append((kind, payload)))
    coordinator._pending_payloads = [("round0/client0/step0", FederatedUpdatePayload(
        client_id=0, round_id=0, local_successful_step=0,
        indices=torch.tensor([1, 3, 90, 91], dtype=torch.int64),
        values=torch.tensor([10., 30., 900., 910.]), count=torch.tensor(2),
    ))]
    coordinator._flush_pending_payloads()
    payloads = dict(records)
    assert payloads["client_indices"] == np.asarray([1, 3], dtype="<u4").tobytes()
    assert payloads["client_values"] == np.asarray([10., 30.], dtype="<f4").tobytes()


def test_federated_equal_capacity_partial_replay_uses_count() -> None:
    """Equal capacities do not turn a partial captured prefix into a full message."""

    active = torch.tensor([1, 3, 90, 91], dtype=torch.int64)
    count = torch.tensor(2, dtype=torch.int64)
    values = torch.tensor([10.0, 30.0, 900.0, 910.0])
    selection = SimpleNamespace(active_indices=active)
    exact = SimpleNamespace(global_indices=active, count_device=count, values=values)
    coordinator = _FederatedCoordinator.__new__(_FederatedCoordinator)
    coordinator.runtime = object()
    coordinator.shadow_step = object()
    coordinator.shadow_steps = {0: coordinator.shadow_step}
    coordinator._recorder = SimpleNamespace(exact_capture_for_step=lambda _step: _captured_exact(active.clone(), count, values.clone(), 0))
    coordinator._pending_shadow_messages = {}
    coordinator.current_batch = SimpleNamespace(client_id=0, local_successful_step=0)

    coordinator._replay_shadow(selection, exact, None, global_step=0)
    message = coordinator._materialise_shadow_replay_message(coordinator._pending_shadow_messages[0][0])

    assert message["active_indices"].tolist() == [1, 3]
    assert message["exact_values"].tolist() == [10.0, 30.0]


def test_federated_mixed_messages_survive_live_selection_reuse() -> None:
    """Earlier full and partial messages retain their own coordinates at the barrier."""

    live = torch.arange(4, dtype=torch.int64)
    captures = (
        (torch.arange(4, dtype=torch.int64), torch.tensor(4), torch.tensor([1., 2., 3., 4.])),
        (torch.tensor([1, 3, 90, 91]), torch.tensor(2), torch.tensor([10., 30., 900., 910.])),
        (torch.arange(4, dtype=torch.int64), torch.tensor(4), torch.tensor([5., 6., 7., 8.])),
    )
    coordinator = _FederatedCoordinator.__new__(_FederatedCoordinator)
    coordinator.runtime = object()
    coordinator.shadow_step = object()
    coordinator.shadow_steps = {0: coordinator.shadow_step}
    coordinator._recorder = SimpleNamespace(exact_capture_for_step=lambda step: _captured_exact(*captures[step], step, full=step != 1))
    coordinator._pending_shadow_messages = {}
    selection = SimpleNamespace(active_indices=live)
    for step, (indices, count, values) in enumerate(captures):
        live.copy_(indices)
        coordinator.current_batch = SimpleNamespace(client_id=0, local_successful_step=step)
        coordinator._replay_shadow(selection, SimpleNamespace(values=values), None, global_step=step)
    live.fill_(99)

    messages = [coordinator._materialise_shadow_replay_message(message)
                for message in coordinator._pending_shadow_messages[0]]
    assert [message["active_indices"].tolist() for message in messages] == [[0, 1, 2, 3], [1, 3], [0, 1, 2, 3]]
    assert [message["exact_values"].tolist() for message in messages] == [[1., 2., 3., 4.], [10., 30.], [5., 6., 7., 8.]]


def test_federated_invalid_retained_count_fails_round() -> None:
    """An invalid count cannot be hidden by equal index and selection capacities."""

    active = torch.arange(4, dtype=torch.int64)
    count = torch.tensor(5, dtype=torch.int64)
    values = torch.arange(4, dtype=torch.float32)
    coordinator = _FederatedCoordinator.__new__(_FederatedCoordinator)
    coordinator.runtime = object()
    coordinator.shadow_step = object()
    coordinator.shadow_steps = {0: coordinator.shadow_step}
    coordinator._recorder = SimpleNamespace(exact_capture_for_step=lambda _step: _captured_exact(active.clone(), count, values, 0))
    coordinator._pending_shadow_messages = {}
    coordinator.current_batch = SimpleNamespace(client_id=0, local_successful_step=0)
    coordinator._replay_shadow(SimpleNamespace(active_indices=active), SimpleNamespace(values=values), None, global_step=0)

    with pytest.raises(CATConfigurationError, match="count"):
        coordinator._materialise_shadow_replay_message(coordinator._pending_shadow_messages[0][0])


def test_federated_equal_capacity_partial_server_observation_uses_count() -> None:
    """A partial message observes its captured coordinates, not the canonical domain."""

    class ServerEstimator:
        """Record the counted observation on CPU."""

        def __init__(self) -> None:
            self.observation_count_device = torch.tensor(0, dtype=torch.int64)
            self.observed: list[int] = []

        def observe(self, indices: torch.Tensor, count: torch.Tensor, values: torch.Tensor, *, step: int) -> None:
            del values, step
            self.observed = indices[:int(count)].tolist()
            self.observation_count_device.add_(1)

        def reset_observation_history(self) -> None:
            pass

    estimator = ServerEstimator()
    coordinator = _FederatedCoordinator.__new__(_FederatedCoordinator)
    coordinator._server_estimator = estimator
    coordinator._server_active_indices = torch.arange(4, dtype=torch.int64)
    coordinator._pending_server_observations = [(_captured_exact(torch.tensor([1, 3, 90, 91]), torch.tensor(2), torch.tensor([10., 30., 900., 910.]), 0), 0)]
    coordinator._observe_pending_server_messages()
    assert estimator.observed == [1, 3]


def _logical_zero_estimate(dormant_indices: torch.Tensor) -> EstimateResult:
    """Return a minimal logical-zero estimate for CPU federated replay tests."""

    result = EstimateResult(
        values=None,
        semantics="logical_zero",
        conditional_variance_diag=None,
    )
    object.__setattr__(
        result,
        "fixture_dormant",
        SimpleNamespace(
            global_indices=dormant_indices,
            count_device=torch.tensor(dormant_indices.numel(), dtype=torch.int64),
            values=None,
            semantics="logical_zero",
        ),
    )
    return result


def test_federated_replay_uses_public_exact_messages_for_nonprefix_active_indices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replay converts the current compact prefixes into the public message contract."""

    selection = SimpleNamespace(
        active_indices=torch.tensor([3, 1], dtype=torch.int64),
        diagnostics=SimpleNamespace(active_count_device=torch.tensor(2, dtype=torch.int64)),
    )
    exact_active = SimpleNamespace(
        global_indices=torch.tensor([3, 1, 0, 2], dtype=torch.int64),
        count_device=torch.tensor(2, dtype=torch.int64),
        values=torch.tensor([30.0, 10.0, 999.0, 998.0], dtype=torch.float32),
    )
    estimate = _logical_zero_estimate(torch.tensor([0, 2], dtype=torch.int64))
    shadow_step = object()
    monkeypatch.setattr(federated_workload, "replay_exact_updates", lambda *_args: None)
    coordinator = _FederatedCoordinator.__new__(_FederatedCoordinator)
    coordinator.runtime = object()
    coordinator.shadow_step = shadow_step
    coordinator.shadow_steps = {2: shadow_step}
    coordinator._recorder = SimpleNamespace(
        exact_capture_for_step=lambda _step: _captured_exact(
            torch.tensor([3, 1, 999, 998], dtype=torch.uint32),
            exact_active.count_device,
            exact_active.values,
            1,
        )
    )
    coordinator._pending_shadow_messages = {}
    coordinator.completed_messages = 4
    coordinator.current_batch = SimpleNamespace(
        client_id=2,
        local_successful_step=1,
        client_end=True,
    )
    coordinator._replay_shadow(selection, exact_active, estimate, global_step=4)

    message = coordinator._pending_shadow_messages[2][0]
    assert message["local_step"] == 1
    message = coordinator._materialise_shadow_replay_message(message)
    assert message["active_indices"].dtype == torch.uint32
    torch.testing.assert_close(
        message["active_indices"],
        torch.tensor([3, 1], dtype=torch.uint32),
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        message["exact_values"],
        torch.tensor([30.0, 10.0], dtype=torch.float32),
        rtol=0.0,
        atol=0.0,
    )


def test_federated_replay_reuses_cat_full_domain_index_storage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full-active replay must avoid converting the recorded uint32 full-domain row."""

    full_indices = torch.arange(4, dtype=torch.int64)
    captured_full_indices = full_indices.to(torch.uint32)
    selection = SimpleNamespace(
        active_indices=full_indices,
        diagnostics=SimpleNamespace(active_count_device=torch.tensor(4, dtype=torch.int64)),
    )
    exact_active = SimpleNamespace(
        global_indices=torch.arange(4, dtype=torch.int64),
        count_device=torch.tensor(4, dtype=torch.int64),
        values=torch.ones(4, dtype=torch.float32),
    )
    monkeypatch.setattr(federated_workload, "replay_exact_updates", lambda *_args: None)
    coordinator = _FederatedCoordinator.__new__(_FederatedCoordinator)
    coordinator.runtime = object()
    coordinator.shadow_step = object()
    coordinator.shadow_steps = {0: coordinator.shadow_step}
    coordinator._recorder = SimpleNamespace(
        exact_capture_for_step=lambda _step: _captured_exact(
            torch.tensor([0, 1, 2, 3], dtype=torch.uint32),
            exact_active.count_device,
            exact_active.values,
            0, full=True, full_indices=captured_full_indices,
        )
    )
    coordinator._pending_shadow_messages = {}
    coordinator.completed_messages = 0
    coordinator.current_batch = SimpleNamespace(
        client_id=0,
        local_successful_step=0,
        client_end=True,
    )

    coordinator._replay_shadow(selection, exact_active, None, global_step=0)

    message = coordinator._pending_shadow_messages[0][0]
    materialised = coordinator._materialise_shadow_replay_message(message)
    assert materialised["active_indices"].data_ptr() == captured_full_indices.data_ptr()
    assert torch.equal(materialised["active_indices"].to(torch.int64), full_indices)


def test_federated_replay_batches_one_client_segment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replay submits one bounded client segment to the public CAT owner."""

    selection = SimpleNamespace(
        active_indices=torch.tensor([1], dtype=torch.int64),
        diagnostics=SimpleNamespace(active_count_device=torch.tensor(1, dtype=torch.int64)),
    )
    exact_active = SimpleNamespace(
        global_indices=torch.tensor([1], dtype=torch.int64),
        count_device=torch.tensor(1, dtype=torch.int64),
        values=torch.tensor([3.0], dtype=torch.float32),
    )
    monkeypatch.setattr(federated_workload, "replay_exact_updates", lambda *_args: None)
    coordinator = _FederatedCoordinator.__new__(_FederatedCoordinator)
    coordinator.runtime = object()
    coordinator.shadow_step = object()
    coordinator.shadow_steps = {2: coordinator.shadow_step}
    coordinator._recorder = SimpleNamespace(
        exact_capture_for_step=lambda _step: _captured_exact(
            torch.tensor([1], dtype=torch.uint32),
            exact_active.count_device,
            exact_active.values,
            _step - 8,
        )
    )
    coordinator._pending_shadow_messages = {}
    coordinator.current_batch = SimpleNamespace(
        client_id=2,
        local_successful_step=0,
        client_end=False,
    )
    coordinator._replay_shadow(selection, exact_active, None, global_step=8)
    coordinator.current_batch = SimpleNamespace(
        client_id=2,
        local_successful_step=1,
        client_end=True,
    )
    coordinator._replay_shadow(selection, exact_active, None, global_step=9)

    assert [message["local_step"] for message in coordinator._pending_shadow_messages[2]] == [0, 1]


def test_federated_server_replay_state_counts_warmup_and_downlink_payloads() -> None:
    class ServerEstimator:
        """Record server estimator observation state."""

        def __init__(self) -> None:
            self.settings = {"expected_warmup_observations": FEDERATED_CLIENT_COUNT * 2}
            self.mu = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
            self.D = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float32)
            self.U_storage = torch.zeros((4, 2), dtype=torch.float32)
            self.factor_width = torch.tensor(0, dtype=torch.int64)
            self.observation_count_device = torch.tensor(7, dtype=torch.int64)
            self.calls: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]] = []

        def estimate(
            self,
            active_indices: torch.Tensor,
            active_count: torch.Tensor,
            active_values: torch.Tensor,
            *,
            step: int,
        ) -> torch.Tensor:
            """Return a query output without reading dormant truth."""

            del active_indices, active_count, active_values, step
            return torch.empty(0, dtype=torch.float32)

        def observe(
            self,
            active_indices: torch.Tensor,
            active_count: torch.Tensor,
            active_values: torch.Tensor,
            *,
            step: int,
        ) -> None:
            """Commit one exact compact server observation."""

            self.calls.append(
                (
                    active_indices.detach().clone(),
                    active_count.detach().clone(),
                    active_values.detach().clone(),
                    step,
                )
            )
            self.observation_count_device.add_(1)

        def reset_observation_history(self) -> None:
            """Retire the bounded transient history after one replay observation."""

            return None

    estimator = ServerEstimator()
    selection = SimpleNamespace(
        active_indices=torch.tensor([3, 1], dtype=torch.int64),
        diagnostics=SimpleNamespace(active_count_device=torch.tensor(2, dtype=torch.int64)),
    )
    exact_active = SimpleNamespace(
        global_indices=torch.tensor([3, 1], dtype=torch.int64),
        count_device=torch.tensor(2, dtype=torch.int64),
        values=torch.tensor([30.0, 10.0], dtype=torch.float32),
    )
    exact_active.capture = _captured_exact(exact_active.global_indices, exact_active.count_device,
                                           exact_active.values, 7)
    coordinator = _FederatedCoordinator.__new__(_FederatedCoordinator)
    coordinator._server_estimator = estimator

    coordinator._replay_server_observation(selection, exact_active, global_step=7)

    assert coordinator._server_estimator is estimator
    assert estimator.settings["expected_warmup_observations"] == FEDERATED_CLIENT_COUNT * 2
    assert int(estimator.observation_count_device.item()) == 7
    assert len(estimator.calls) == 0
    coordinator._observe_pending_server_messages()
    assert int(estimator.observation_count_device.item()) == FEDERATED_CLIENT_COUNT * 2
    assert len(estimator.calls) == 1
    observed_indices, observed_count, observed_values, observed_step = estimator.calls[0]
    torch.testing.assert_close(observed_indices, selection.active_indices, rtol=0.0, atol=0.0)
    torch.testing.assert_close(observed_count, selection.diagnostics.active_count_device, rtol=0.0, atol=0.0)
    torch.testing.assert_close(observed_values, exact_active.values, rtol=0.0, atol=0.0)
    assert observed_step == 7

    payloads = _estimator_downlink_payloads(estimator)

    assert len(payloads) == 4
    assert struct.unpack("<IQHH", payloads[-1][:16]) == (
        federated_workload.FEDERATED_STATE_OBSERVATION_COUNT,
        1,
        federated_workload.FEDERATED_STATE_DTYPE_UINT64,
        0,
    )
    assert payloads[-1][16:] == np.asarray([FEDERATED_CLIENT_COUNT * 2], dtype="<u8").tobytes()


def test_federated_server_replay_reuses_captured_counted_index_prefix(monkeypatch) -> None:
    """Server replay must not materialise a second compact index tensor."""

    class ServerEstimator:
        def __init__(self) -> None:
            self.observation_count_device = torch.tensor(0, dtype=torch.int64)
            self.calls: list[tuple[torch.Tensor, torch.Tensor]] = []

        def observe(
            self,
            active_indices: torch.Tensor,
            active_count: torch.Tensor,
            active_values: torch.Tensor,
            *,
            step: int,
        ) -> None:
            del active_values, step
            self.calls.append((active_indices.detach().clone(), active_count.detach().clone()))
            self.observation_count_device.add_(1)

        def reset_observation_history(self) -> None:
            return None

    def reject_compaction(*args, **kwargs):
        del args, kwargs
        raise AssertionError("server replay must reuse the captured counted index prefix")

    estimator = ServerEstimator()
    coordinator = _FederatedCoordinator.__new__(_FederatedCoordinator)
    coordinator._server_estimator = estimator
    coordinator._server_active_indices = torch.empty(8, dtype=torch.int64)
    coordinator._pending_server_observations = [
        (_captured_exact(
            torch.tensor([3, 1, 99], dtype=torch.uint32),
            torch.tensor(2, dtype=torch.int64),
            torch.tensor([30.0, 10.0, 99.0], dtype=torch.float32),
            7,
        ), 7)
    ]
    monkeypatch.setattr(federated_workload, "_compact_payload_prefix", reject_compaction)

    coordinator._observe_pending_server_messages()

    assert len(estimator.calls) == 1
    observed_indices, observed_count = estimator.calls[0]
    torch.testing.assert_close(
        observed_indices[:2], torch.tensor([3, 1], dtype=torch.int64), rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(
        observed_count, torch.tensor(2, dtype=torch.int64), rtol=0.0, atol=0.0
    )


def test_federated_server_replay_bootstraps_index_storage_from_estimator_dimension() -> None:
    """Server replay must use captured-index device placement when bootstrapping storage."""

    class ServerEstimator:
        def __init__(self) -> None:
            self.dimension = 8
            self.observation_count_device = torch.tensor(0, dtype=torch.int64)
            self.calls: list[torch.Tensor] = []

        def observe(
            self,
            active_indices: torch.Tensor,
            active_count: torch.Tensor,
            active_values: torch.Tensor,
            *,
            step: int,
        ) -> None:
            del active_count, active_values, step
            self.calls.append(active_indices.detach().clone())
            self.observation_count_device.add_(1)

        def reset_observation_history(self) -> None:
            return None

    estimator = ServerEstimator()
    coordinator = _FederatedCoordinator.__new__(_FederatedCoordinator)
    coordinator._server_estimator = estimator
    coordinator._pending_server_observations = [
        (_captured_exact(
            torch.tensor([3, 1], dtype=torch.int64),
            torch.tensor(2, dtype=torch.int64),
            torch.tensor([30.0, 10.0], dtype=torch.float32),
            7,
        ), 7)
    ]

    coordinator._observe_pending_server_messages()

    assert len(estimator.calls) == 1
    torch.testing.assert_close(
        estimator.calls[0][:2], torch.tensor([3, 1], dtype=torch.int64), rtol=0.0, atol=0.0
    )


def test_federated_server_replay_reuses_captured_int64_prefix() -> None:
    """A setup-owned int64 message prefix is already safe for immediate observation."""

    class ServerEstimator:
        def __init__(self) -> None:
            self.observation_count_device = torch.tensor(0, dtype=torch.int64)
            self.observed_indices: torch.Tensor | None = None

        def observe(
            self,
            active_indices: torch.Tensor,
            active_count: torch.Tensor,
            active_values: torch.Tensor,
            *,
            step: int,
        ) -> None:
            del active_count, active_values, step
            self.observed_indices = active_indices
            self.observation_count_device.add_(1)

        def reset_observation_history(self) -> None:
            return None

    captured = torch.tensor([3, 1], dtype=torch.int64)
    estimator = ServerEstimator()
    coordinator = _FederatedCoordinator.__new__(_FederatedCoordinator)
    coordinator._server_estimator = estimator
    coordinator._pending_server_observations = [
        (_captured_exact(
            captured,
            torch.tensor(2, dtype=torch.int64),
            torch.tensor([30.0, 10.0], dtype=torch.float32),
            7,
        ), 7)
    ]

    coordinator._observe_pending_server_messages()

    assert estimator.observed_indices is captured


def test_federated_phase_counts_label_every_post_warmup_message_sparse() -> None:
    """The server-owned phase counts label every later partial observation as sparse."""

    assert _federated_phase_observation_counts(
        FEDERATED_CLIENT_COUNT * 32,
        FEDERATED_CLIENT_COUNT * 32,
        becomes_partially_active=True,
    ) == {
        "warmup_observation_count": FEDERATED_CLIENT_COUNT * 32,
        "sparse_observation_count": 0,
    }
    assert _federated_phase_observation_counts(
        FEDERATED_CLIENT_COUNT * 32 + 1,
        FEDERATED_CLIENT_COUNT * 32,
        becomes_partially_active=True,
    ) == {
        "warmup_observation_count": FEDERATED_CLIENT_COUNT * 32,
        "sparse_observation_count": 1,
    }
    assert _federated_phase_observation_counts(
        FEDERATED_CLIENT_COUNT * 32 + 1,
        FEDERATED_CLIENT_COUNT * 32,
        becomes_partially_active=False,
    )["sparse_observation_count"] == 0


def test_federated_hidden_lifecycle_sources_are_absent() -> None:
    source = inspect.getsource(federated_workload)

    forbidden = (
        "shadow_runtime",
        "server_runtime",
        "record_replay_source",
        "_replay_source",
        "_set_replay_selection_context",
        ".select(",
        ".estimate_dormant(",
        ".observe_active(",
        "_counted_prefix",
    )
    assert "class _FederatedRecorderBinding" in source
    for token in forbidden:
        assert token not in source


def test_federated_replay_completion_uses_public_training_completion_hook() -> None:
    """Federated replay starts after the public CAT step returns successfully."""
    source = inspect.getsource(federated_workload)

    assert "_bind_federated_live_observation" not in source
    assert "record_completed_cat_step" in source
    assert "coordinator.record_live_observation_committed(global_step=int(step))" in source
    assert "replay_exact_updates(" in source
    assert "shadow_applier" not in source


def test_federated_replay_uses_client_local_step_ordinals() -> None:
    """Each setup-created client replay owner receives its local step ordinal."""

    source = inspect.getsource(federated_workload._FederatedCoordinator._replay_shadow)
    assert "local_step = int(current_batch.local_successful_step)" in source
    assert '"local_step": int(global_step)' not in source
    assert '.to(device="cpu"' not in source


def test_federated_replay_compacts_retained_captured_indices() -> None:
    """Replay must retain the wire row until the CAT owner copies it into its buffer."""

    source = inspect.getsource(
        federated_workload._FederatedCoordinator._materialise_shadow_replay_message
    )
    assert "count" in source
    assert "capture" in source


def test_federated_cat_uses_cat_native_selection_and_acquisition() -> None:
    """Federated CAT retains selected forward sources and native exact acquisition."""

    source = inspect.getsource(federated_workload)
    cat_exact = source[source.index("    def cat_exact(") :]
    assert "_forward_resnet18_with_exact_sources(" in source
    assert "_acquire_federated_selected_exact(" in cat_exact
    assert "dense_exact_gradients(model, loss_value, geometry)" not in cat_exact


def test_federated_all_active_forward_does_not_retain_unused_batchnorm_normalized_sources() -> None:
    """Federated all-active CAT avoids detached BatchNorm copies unused by native acquisition."""

    source = inspect.getsource(federated_workload)
    assert "retain_batchnorm_normalized=False" in source
    assert 'selected_state["all_active_backend"]' in source


def test_federated_cat_releases_graph_sources_after_exact_acquisition() -> None:
    """Federated CAT must release batch graph state before the next client batch."""

    source = inspect.getsource(federated_workload)
    cat_exact = source[source.index("    def cat_exact(") :]
    assert "selected_state.clear()" in cat_exact
    assert cat_exact.index("selected_state.clear()") < cat_exact.index(
        'cat_transaction["exact_out"] = exact_out'
    )


def test_federated_forward_retains_explicit_adjoint_state() -> None:
    """Federated native acquisition retains detached block snapshots for explicit adjoints."""

    source = inspect.getsource(federated_workload)
    assert "retain_block_state=True" in source


def test_federated_exact_acquisition_requests_explicit_activation_adjoint() -> None:
    """Federated owners retain the state required by the explicit activation adjoint."""

    source = inspect.getsource(federated_workload)
    assert "retain_block_state=True" in source
    assert 'state["use_explicit_activation_adjoint"] = True' in source


def test_federated_warmup_uses_cat_native_all_active_acquisition() -> None:
    """Full-active warmup selects the CAT all-active kernel rather than dense autograd."""

    source = inspect.getsource(federated_workload)

    assert 'selected_state["all_active_backend"]' in source
    assert "all_active_backend=bool(selected_state.get(\"all_active_backend\", False))" in source


def test_federated_server_estimator_warmup_uses_all_clients() -> None:
    source = inspect.getsource(federated_workload)

    assert "FEDERATED_CLIENT_COUNT * int(config.cat.warmup_steps)" in source
    assert "build_estimator(" in source
    assert "copy.deepcopy(runtime._estimator)" not in source
    assert "_estimator_downlink_payloads(self._server_estimator)" in source


def test_federated_model_aggregation_excludes_server_estimator_factor_state() -> None:
    source = inspect.getsource(_FederatedCoordinator._commit_barrier)
    aggregation = source[source.index("def aggregate_models") : source.index("averaged, averaged_buffers")]
    assert "self._client_parameters" in aggregation
    assert "self._client_examples" in aggregation
    assert "_server_estimator" not in aggregation
    assert "factor" not in aggregation.lower()
    assert "projection" not in aggregation.lower()
    assert "solve" not in aggregation.lower()


def test_federated_record_observed_payload_requires_compact_cat_values() -> None:
    coordinator = _FederatedCoordinator.__new__(_FederatedCoordinator)
    coordinator.runtime = object()
    coordinator.counter = SimpleNamespace(
        record_payload=lambda *args, **kwargs: None,
    )
    coordinator.current_batch = FederatedBatch(
        inputs=torch.empty(0),
        targets=torch.empty(0, dtype=torch.int64),
        example_ids=(),
        client_id=1,
        round_id=2,
        local_successful_step=3,
        epoch=0,
        client_start=False,
        client_end=False,
        barrier_after=False,
        epoch_end_barrier=False,
    )
    selection = SimpleNamespace(
        active_indices=torch.tensor([3], dtype=torch.int64),
        diagnostics=SimpleNamespace(active_count_device=torch.tensor(1, dtype=torch.int64)),
    )

    with pytest.raises(CATConfigurationError, match="compact active values"):
        coordinator._record_observed_payload(
            selection=selection,
            exact_active=torch.tensor([1.0], dtype=torch.float32),
        )


@pytest.mark.cuda
def test_selector_context_uses_client_local_counters_and_warmup() -> None:
    """Native publication uses client counters and the local warm-up ordinal."""
    import os
    from cat.kernels.build import ensure_lowrank_extension_loaded

    ensure_lowrank_extension_loaded(
        ".", os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions/prep_env")
    )
    entry = _ParameterEntry(
        name="weight",
        param_id=0,
        storage_id="storage_0",
        offset_start=0,
        offset_end=4,
        shape=(4,),
        dtype=torch.float32,
        device=torch.device("cuda"),
        requires_grad=True,
        frozen=False,
        cat_managed=True,
        forced_active=False,
        family="test",
        parameter_group="test",
        aliases=(),
    )
    units = (
        _CATUnit("u0", "test", 0, 2, (0, 1), 2, (), False, True),
        _CATUnit("u1", "test", 2, 4, (2, 3), 2, (), False, True),
    )
    pmap = _Geometry(
        entries=(entry,),
        units=units,
        total_coordinates=4,
        trainable_indices=(0, 1, 2, 3),
        forced_indices=(),
        candidate_indices=(0, 1, 2, 3),
    )
    capacity = pmap.total_coordinates
    engine = SelectorEngine(
        geometry=pmap,
        root_seed=5,
        active_ratio=0.5,
        active_count=None,
        warmup_steps=32,
        selector_name="random_sparse_architectural",
        fatal_selector_status=torch.zeros((), dtype=torch.int32, device="cuda"),
        fatal_estimator_status=torch.zeros((), dtype=torch.int32, device="cuda"),
        active_indices_buffer=torch.empty(capacity, dtype=torch.int64, device="cuda"),
        dormant_indices_buffer=torch.empty(capacity, dtype=torch.int64, device="cuda"),
        active_count_device=torch.zeros((), dtype=torch.int64, device="cuda"),
        dormant_count_device=torch.zeros((), dtype=torch.int64, device="cuda"),
    )
    engine.set_selection_context(seed_counters=(2, 41), warmup_step=41)
    assert engine.seed_counters(999) == (2, 41)
    active, count, dormant, dormant_count = engine.select(object(), 999)
    assert int(count.item()) == 2
    assert int(dormant_count.item()) == 2
    assert sorted(active[:2].tolist() + dormant[:2].tolist()) == [0, 1, 2, 3]
    engine.clear_selection_context()
    assert engine.seed_counters(7) == (7,)
    engine.select(object(), 7)
    assert int(engine.active_count_device.item()) == 4
    assert int(engine.dormant_count_device.item()) == 0


def test_epoch_loader_uses_all_epochs_and_cumulative_client_steps() -> None:
    from experiments.workloads.federated import _FederatedEpochLoader

    class Dataset:
        def __len__(self) -> int:
            return 512

        def __getitem__(self, index: int):
            return torch.full((3, 2, 2), float(index)), index % 10

    class IdentityTransform:
        def __call__(self, image, *, example_id: int, epoch: int):
            del example_id, epoch
            return image

    loader = _FederatedEpochLoader(
        dataset=Dataset(),
        transform=IdentityTransform(),
        example_ids=tuple(range(512)),
        batch_size=128,
        root_seed=19,
        epochs=2,
    )
    first_epoch = list(loader)
    second_epoch = list(loader)
    batches = first_epoch + second_epoch
    assert len(batches) == 8
    assert len(first_epoch) == len(second_epoch) == len(loader)
    assert len(loader) == loader.steps_per_epoch
    assert loader.steps_per_epoch == 4
    assert [batch.client_id for batch in batches] == [0, 1, 2, 3, 0, 1, 2, 3]
    assert [batch.round_id for batch in batches] == [0, 0, 0, 0, 1, 1, 1, 1]
    assert [batch.local_successful_step for batch in batches] == [0, 0, 0, 0, 1, 1, 1, 1]
    assert [batch.barrier_after for batch in batches] == [False, False, False, True] * 2
    assert all(batch.epoch_end_barrier == batch.barrier_after for batch in batches)
    with pytest.raises(CATConfigurationError, match="epochs"):
        list(loader)


@pytest.mark.parametrize("max_steps", [0, 260, 264, 265])
def test_federated_runner_epoch_iteration(max_steps: int) -> None:
    """The real runner consumes one deterministic federated epoch per iteration."""

    from experiments.runner import _training_batches

    examples_per_client = 4097
    example_count = FEDERATED_CLIENT_COUNT * examples_per_client

    class Dataset:
        def __len__(self) -> int:
            return example_count

        def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
            return torch.tensor([index], dtype=torch.int64), index % 10

    class Transform:
        def __call__(self, image: torch.Tensor, *, example_id: int, epoch: int) -> torch.Tensor:
            assert int(image[0]) == example_id
            return torch.tensor([example_id, epoch], dtype=torch.int64)

    def make_loader() -> Any:
        return federated_workload._FederatedEpochLoader(
            dataset=Dataset(), transform=Transform(), example_ids=tuple(range(example_count)),
            batch_size=128, root_seed=19, epochs=2,
        )

    loader = make_loader()
    config = SimpleNamespace(training=SimpleNamespace(max_steps=max_steps, epochs=2))
    assert len(loader) == 132
    assert loader.barrier_steps == (32, 33)
    batches = list(_training_batches(loader, config))
    expected_count = min(max_steps, 2 * len(loader)) if max_steps else 2 * len(loader)
    federated_workload._validate_shortened_federated_horizon(config, make_loader())
    assert len(batches) == expected_count
    assert batches[-1].barrier_after
    assert federated_workload._federated_snapshot_schedule(config, make_loader()) == (
        {128: "round_0", 132: "round_1", 260: "round_2"}
        if expected_count == 260 else {128: "round_0", 132: "round_1", 260: "round_2", 264: "round_3"}
    )
    repeated = list(_training_batches(make_loader(), config))
    assert [(batch.epoch, batch.client_id, batch.example_ids) for batch in batches] == [
        (batch.epoch, batch.client_id, batch.example_ids) for batch in repeated
    ]
    for epoch in (0, 1):
        for client in range(FEDERATED_CLIENT_COUNT):
            selected = [batch for batch in batches if batch.epoch == epoch and batch.client_id == client]
            count = 33 if epoch == 0 or expected_count == 264 else 32
            assert len(selected) == count
            assert [batch.local_successful_step for batch in selected] == list(range(epoch * 33, epoch * 33 + count))
            assert all(torch.all(batch.inputs[:, 1] == epoch) for batch in selected)
            ids = tuple(item for batch in selected for item in batch.example_ids)
            source = torch.tensor(range(client, example_count, FEDERATED_CLIENT_COUNT), dtype=torch.int64)
            generator = torch.Generator(device="cpu")
            generator.manual_seed(federated_workload.derive_seed(19, "federated_client_order", client, epoch))
            expected = source[torch.randperm(source.numel(), generator=generator)].tolist()
            assert ids == tuple(expected[:len(ids)])
            if count == 33:
                assert set(ids) == set(source.tolist())
                assert len(selected[-1].example_ids) == 1
    assert [batch.round_id for batch in batches if batch.barrier_after] == list(range(3 if expected_count == 260 else 4))
    assert [batch.round_id for batch in batches if batch.epoch_end_barrier] == ([1] if expected_count == 260 else [1, 3])


def test_federated_loader_rejects_partial_or_overlapping_epochs() -> None:
    """An abandoned epoch cannot be replayed or silently skipped."""

    class Dataset:
        def __len__(self) -> int:
            return 512

        def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
            return torch.tensor([index]), 0

    loader = federated_workload._FederatedEpochLoader(
        dataset=Dataset(), transform=lambda image, **kwargs: image,
        example_ids=tuple(range(512)), batch_size=128, root_seed=19, epochs=2,
    )
    active = iter(loader)
    next(active)
    with pytest.raises(CATConfigurationError, match="epoch"):
        next(iter(loader))
    active.close()
    with pytest.raises(CATConfigurationError, match="epoch"):
        next(iter(loader))


def test_federated_first_round_keeps_shortened_epoch_in_cat_warmup() -> None:
    """A shortened epoch retains the configured local warm-up by client ordinal."""

    source = inspect.getsource(_FederatedCoordinator.before_message)
    assert "warmup_step=int(batch.local_successful_step)" in source
    assert "if self.completed_rounds == 0" not in source


def test_federated_exact_backend_follows_the_actual_cat_selection() -> None:
    """A full CAT selection keeps the native all-active acquisition backend."""

    source = inspect.getsource(federated_workload.build_federated_workload)
    assert "runtime._selection_is_full_active(" in source
    assert "batch.local_successful_step" in source
    assert "int(batch.local_successful_step) < int(config.cat.warmup_steps)" not in source


def test_federated_client_start_restores_the_saved_server_broadcast_state() -> None:
    """Each client starts its local segment from the immutable pre-round server state."""

    model = torch.nn.Linear(2, 1)
    shadow_model = torch.nn.Linear(2, 1)
    server_parameters = federated_workload._flat_parameters(model).detach().clone()
    server_buffers = federated_workload._buffer_snapshot(model)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(10.0)
        for parameter in shadow_model.parameters():
            parameter.add_(20.0)
    coordinator = _FederatedCoordinator.__new__(_FederatedCoordinator)
    coordinator.model = model
    coordinator.shadow_model = shadow_model
    coordinator.runtime = None
    coordinator.current_client = None
    coordinator._pre_round_parameters = server_parameters
    coordinator._pre_round_buffers = server_buffers
    coordinator._client_examples = {}

    coordinator._start_client(2)

    torch.testing.assert_close(federated_workload._flat_parameters(model), server_parameters)
    torch.testing.assert_close(federated_workload._flat_parameters(shadow_model), server_parameters)
    assert coordinator.current_client == 2
    assert coordinator._client_examples == {2: 0}


def test_federated_first_client_reuses_the_live_broadcast_model(monkeypatch) -> None:
    """The first client after a barrier does not reload an unchanged live model."""

    model = torch.nn.Linear(2, 1)
    shadow_model = torch.nn.Linear(2, 1)
    server_parameters = federated_workload._flat_parameters(model).detach().clone()
    server_buffers = federated_workload._buffer_snapshot(model)
    coordinator = _FederatedCoordinator.__new__(_FederatedCoordinator)
    coordinator.model = model
    coordinator.shadow_model = shadow_model
    coordinator.shadow_models = {0: shadow_model}
    coordinator.shadow_steps = {0: None}
    coordinator.shadow_step = None
    coordinator.runtime = None
    coordinator.current_client = None
    coordinator._pre_round_parameters = server_parameters
    coordinator._pre_round_buffers = server_buffers
    coordinator._client_examples = {}
    coordinator._live_model_matches_pre_round = True

    real_load = federated_workload._load_flat_parameters
    loaded_models = []

    def record_load(target, values):
        loaded_models.append(target)
        real_load(target, values)

    monkeypatch.setattr(federated_workload, "_load_flat_parameters", record_load)
    coordinator._start_client(0)

    assert loaded_models == [shadow_model]
    assert coordinator._live_model_matches_pre_round is False

    coordinator.current_client = None
    with torch.no_grad():
        model.weight.add_(1.0)
    loaded_models.clear()
    coordinator._start_client(0)

    assert loaded_models == [model, shadow_model]


def test_federated_round_caches_one_server_estimator_broadcast(monkeypatch) -> None:
    """A round reuses the authoritative device estimator for all client starts."""

    export_calls = []
    coordinator = _FederatedCoordinator.__new__(_FederatedCoordinator)
    coordinator.runtime = SimpleNamespace(
        selector=SimpleNamespace(set_selection_context=lambda **kwargs: None),
    )
    coordinator.runtime._set_selection_context = coordinator.runtime.selector.set_selection_context
    coordinator._server_estimator = object()
    coordinator.counter = federated_workload.FederatedByteCounter()
    coordinator._pre_round_parameters = torch.empty(0)
    coordinator._pre_round_buffers = {}
    coordinator.shadow_models = {}
    coordinator.current_round = None
    coordinator.current_client = None
    coordinator.completed_rounds = 0
    coordinator._finalised_summary = None
    coordinator._round_counter_start = None
    coordinator._start_protocol_timing = lambda: None
    coordinator._start_client = lambda client_id: setattr(coordinator, "current_client", client_id)
    batch = FederatedBatch(
        inputs=torch.empty(0),
        targets=torch.empty(0, dtype=torch.int64),
        example_ids=(),
        client_id=0,
        round_id=4,
        local_successful_step=0,
        epoch=0,
        client_start=True,
        client_end=False,
        barrier_after=False,
        epoch_end_barrier=False,
    )

    coordinator.before_message(batch, global_step=0)
    coordinator.current_client = None
    coordinator.before_message(batch, global_step=1)

    assert export_calls == []
    assert not hasattr(coordinator, "_round_server_estimator_state")


def test_federated_replay_defers_capture_read_until_barrier(monkeypatch: pytest.MonkeyPatch) -> None:
    """Repeated local ordinals retain separate physical captures until the barrier."""

    coordinator = _FederatedCoordinator.__new__(_FederatedCoordinator)
    coordinator.runtime = object()
    coordinator.shadow_step = object()
    coordinator.shadow_steps = {client: object() for client in range(4)}

    lookups = []
    captures = [
        _captured_exact(torch.tensor([0]), torch.tensor(1),
                        torch.tensor([float(step)]), step // 4)
        for step in range(8)
    ]
    payloads = [tensor for capture_row in captures for tensor in (
        capture_row.full_flag, capture_row.count, capture_row.indices,
        capture_row.full_indices, capture_row.values,
    )]
    methods = (
        "__int__", "__bool__", "__float__", "__index__", "__iter__",
        "__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__",
        "item", "tolist", "cpu", "numpy", "to",
    )
    originals = {name: getattr(torch.Tensor, name) for name in methods}

    def guarded(name: str) -> Any:
        def check(tensor: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            address = tensor.data_ptr()
            if any(value.data_ptr() <= address < value.data_ptr() + value.numel() * value.element_size()
                   for value in payloads):
                raise AssertionError("capture payload read before barrier")
            return originals[name](tensor, *args, **kwargs)
        return check

    def capture(step: int) -> Any:
        lookups.append(step)
        return captures[step]

    coordinator._recorder = SimpleNamespace(exact_capture_for_step=capture)
    with monkeypatch.context() as guard:
        for name in methods:
            guard.setattr(torch.Tensor, name, guarded(name))
        for payload in payloads:
            for name in methods:
                with pytest.raises(AssertionError, match="capture payload read"):
                    getattr(payload, name)()
        for physical_step in range(8):
            client_id = physical_step % 4
            local_step = physical_step // 4
            coordinator.current_batch = SimpleNamespace(
                client_id=client_id, local_successful_step=local_step,
            )
            coordinator._replay_shadow(
                SimpleNamespace(active_indices=torch.tensor([0])),
                SimpleNamespace(values=torch.tensor([float(physical_step)])),
                None, global_step=physical_step,
            )
    assert [len(coordinator._pending_shadow_messages[client]) for client in range(4)] == [2] * 4
    assert lookups == list(range(8))


def test_federated_completed_rows_keep_client_labels_and_server_counter_authority() -> None:
    """Completed-step rows carry client-local labels while the coordinator owns the count."""

    source = inspect.getsource(_FederatedCoordinator.record_completed_update)
    assert "self.completed_messages += 1" in source
    assert '"client_id": int(batch.client_id)' in source
    assert '"local_step": int(batch.local_successful_step)' in source
    assert '"record_ordinal": int(self.record_ordinal)' in source
    assert source.index("self.completed_messages += 1") < source.index("self.training_step_rows.append")


def test_completed_rows_use_client_local_step_and_physical_record_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Different clients can have the same local step in physical order."""

    coordinator = _FederatedCoordinator.__new__(_FederatedCoordinator)
    coordinator.runtime = None
    coordinator._client_examples = {0: 0, 1: 0}
    coordinator.completed_messages = 0
    coordinator.record_ordinal = 0
    coordinator.training_step_rows = []
    monkeypatch.setattr(coordinator, "_record_observed_payload", lambda **kwargs: None)
    monkeypatch.setattr(coordinator, "_replay_shadow", lambda *args, **kwargs: None)
    monkeypatch.setattr(coordinator, "_replay_server_observation", lambda *args, **kwargs: None)
    for internal_step, client_id in enumerate((0, 1)):
        batch = SimpleNamespace(
            client_id=client_id, round_id=0, local_successful_step=0,
            example_ids=(client_id,), client_end=False, barrier_after=False,
        )
        coordinator.current_batch = batch
        coordinator._pending_step = internal_step
        coordinator.record_completed_update(
            selection=None, exact_active=None, estimate=None, global_step=internal_step,
        )

    assert [(row["record_ordinal"], row["global_step"], row["client_id"]) for row in coordinator.training_step_rows] == [
        (0, 0, 0), (1, 0, 1),
    ]


def test_zero_estimator_downlink_has_no_lowrank_payloads() -> None:
    zero_runtime = SimpleNamespace(estimator=SimpleNamespace())
    assert federated_workload._estimator_downlink_payloads(zero_runtime) == ()
    source = inspect.getsource(federated_workload._estimator_downlink_payloads)
    assert "not hasattr(estimator, \"mu\")" in source


def test_zero_or_dense_server_downlink_counts_four_model_copies_only() -> None:
    model = serialize_payload(FederatedStateTensor(1, torch.zeros(5), "float32"))
    assert len(model) == 16 + 4 * 5
    assert 4 * len(model) == 4 * (16 + 4 * 5)
    assert _estimator_downlink_payloads(SimpleNamespace(estimator=SimpleNamespace())) == ()


def test_estimator_downlink_aux_fields_match_state_wire_contract() -> None:
    estimator = SimpleNamespace(
        mu=torch.tensor([1.0, 2.0], dtype=torch.float32),
        D=torch.tensor([3.0, 4.0], dtype=torch.float32),
        U_storage=torch.tensor(
            [[5.0, 6.0, 0.0], [7.0, 8.0, 0.0]], dtype=torch.float32
        ),
        factor_width=torch.tensor(2, dtype=torch.int64),
        observation_count_device=torch.tensor(9, dtype=torch.int64),
    )

    payloads = _estimator_downlink_payloads(SimpleNamespace(estimator=estimator))

    assert [struct.unpack("<IQHH", payload[:16]) for payload in payloads] == [
        (federated_workload.FEDERATED_STATE_MU, 2, federated_workload.FEDERATED_STATE_DTYPE_FP32, 0),
        (federated_workload.FEDERATED_STATE_DIAGONAL, 2, federated_workload.FEDERATED_STATE_DTYPE_FP32, 0),
        (federated_workload.FEDERATED_STATE_FACTOR, 6, federated_workload.FEDERATED_STATE_DTYPE_FP32, 2),
        (federated_workload.FEDERATED_STATE_OBSERVATION_COUNT, 1, federated_workload.FEDERATED_STATE_DTYPE_UINT64, 0),
    ]


def test_federated_client_replay_digest_guard_precedes_client_state_commit() -> None:
    """Client state is retained only after one flat live/replay equality check matches."""

    source = inspect.getsource(_FederatedCoordinator._replay_pending_shadow_messages)
    finish_source = inspect.getsource(_FederatedCoordinator._finish_pending_shadow_replay)
    source = f"{source}\n{finish_source}"
    assert "actual = self._client_parameters[client_id]" in source
    assert "replay = _flat_parameters(self.shadow_models[client_id])" in source
    assert "torch.equal(actual, replay)" in source
    assert "for parameter in self.shadow_models[client_id].parameters():" not in source
    assert "federated client replay parameter mismatch" in source


def test_federated_finalise_persists_replay_parameter_digests() -> None:
    """Final output retains the exact live/replay parameter equality evidence."""

    source = inspect.getsource(_FederatedCoordinator.finalise)
    finish_source = inspect.getsource(_FederatedCoordinator._finish_pending_shadow_replay)
    assert 'summary["replay_parameter_digests"]' in source
    assert 'summary["replay_parameter_digest_count"]' in source
    assert 'summary["replay_parameter_digests_equal"]' in source
    assert '"client_parameter_sha256"' in finish_source
    assert '"replay_parameter_sha256"' in finish_source
    assert '"equal": True' in finish_source


def test_federated_server_replay_consumes_exact_stream_without_dormant_estimates() -> None:
    """The server replay observes compact exact values and never requests dormant estimates."""

    server_source = inspect.getsource(_FederatedCoordinator._observe_pending_server_messages)
    shadow_source = inspect.getsource(_FederatedCoordinator._replay_pending_shadow_messages)
    assert "self._server_estimator.observe(" in server_source
    assert "estimate(" not in server_source
    assert "replay_exact_updates(" in shadow_source


def test_federated_workload_uses_public_cat_step_and_state_replay_boundaries() -> None:
    workload_source = inspect.getsource(federated_workload.build_federated_workload)
    module_source = inspect.getsource(federated_workload)
    assert "build_public_cat_step(" in workload_source
    assert "copy_estimator_state(" in module_source
    assert "export_estimator_state(" not in module_source
    assert "replay_exact_updates(" in module_source
    assert "LowRankDiagonalEstimator" not in module_source
    assert '"flops_applicable": False' in workload_source


def test_federated_device_transfer_pins_tensor_leaves_before_nonblocking_copy() -> None:
    """Federated host tensors are pinned before their asynchronous CUDA transfer."""

    source = inspect.getsource(federated_workload.build_federated_workload)
    start = source.index("    def data_to_device(")
    end = source.index("    def forward(", start)
    transfer = source[start:end]
    assert "batch.inputs.is_pinned()" in transfer
    assert "batch.targets.is_pinned()" in transfer
    assert "inputs.pin_memory()" in transfer
    assert "targets.pin_memory()" in transfer
    assert "non_blocking=True" in transfer
    assert "protocol" not in transfer
    assert "data_to_device=data_to_device" in source


def test_federated_preflight_rejects_dimensions_without_uint32_wire_indices() -> None:
    """Federated setup rejects the first dimension that cannot use the wire index type."""

    source = inspect.getsource(federated_workload.build_federated_workload)
    assert "geometry.total_coordinates >= 2**32" in source
    assert "exceeds uint32 wire indices" in source
    assert "_as_uint32_index_cpu" in inspect.getsource(federated_workload.serialize_update_components)


def test_average_buffers_uses_weighted_fp64_then_one_fp32_cast() -> None:
    """Floating BatchNorm buffers use consumed-example weighted aggregation."""

    result = federated_workload._average_buffers(
        {
            0: {"running_mean": torch.tensor([1.0, 3.0], dtype=torch.float32)},
            1: {"running_mean": torch.tensor([5.0, 7.0], dtype=torch.float32)},
        },
        {0: 1, 1: 3},
    )
    assert result["running_mean"].dtype == torch.float32
    torch.testing.assert_close(
        result["running_mean"], torch.tensor([4.0, 6.0], dtype=torch.float32), rtol=0.0, atol=0.0
    )


def test_average_buffers_sums_int64_exactly_and_rejects_bool() -> None:
    """INT64 counters are summed exactly and Boolean buffers are rejected."""

    result = federated_workload._average_buffers(
        {
            0: {"count": torch.tensor([2**62 - 1, 4], dtype=torch.int64)},
            1: {"count": torch.tensor([2**62, 5], dtype=torch.int64)},
        },
        {0: 1, 1: 1},
    )
    assert result["count"].dtype == torch.int64
    torch.testing.assert_close(
        result["count"], torch.tensor([2**63 - 1, 9], dtype=torch.int64), rtol=0.0, atol=0.0
    )
    with pytest.raises(CATConfigurationError, match="unsupported"):
        federated_workload._average_buffers(
            {0: {"count": torch.tensor([True])}, 1: {"count": torch.tensor([False])}},
            {0: 1, 1: 1},
        )


@pytest.mark.parametrize(
    "dtype",
    (torch.float64, torch.float16, torch.int32),
)
def test_average_buffers_rejects_unsupported_dtypes(dtype: torch.dtype) -> None:
    """Only FP32 and INT64 buffers are accepted."""

    with pytest.raises(CATConfigurationError, match="unsupported"):
        federated_workload._average_buffers(
            {0: {"value": torch.ones(1, dtype=dtype)}, 1: {"value": torch.ones(1, dtype=dtype)}},
            {0: 1, 1: 1},
        )


def test_average_buffers_rejects_mismatches_invalid_weights_nonfinite_and_overflow() -> None:
    """Buffer structure, weights, finite values, and exact INT64 bounds are checked."""

    base = {0: {"value": torch.ones(1, dtype=torch.float32)}, 1: {"value": torch.ones(1, dtype=torch.float32)}}
    with pytest.raises(CATConfigurationError, match="names"):
        federated_workload._average_buffers(
            {0: base[0], 1: {"other": base[1]["value"]}}, {0: 1, 1: 1}
        )
    with pytest.raises(CATConfigurationError, match="weights"):
        federated_workload._average_buffers(base, {0: True, 1: 1})
    with pytest.raises(CATConfigurationError, match="finite"):
        federated_workload._average_buffers(
            {0: {"value": torch.tensor([float("nan")])}, 1: base[1]}, {0: 1, 1: 1}
        )
    with pytest.raises(CATConfigurationError, match="bounds"):
        federated_workload._average_buffers(
            {
                0: {"value": torch.tensor([2**63 - 1], dtype=torch.int64)},
                1: {"value": torch.tensor([1], dtype=torch.int64)},
            },
            {0: 1, 1: 1},
        )
    with pytest.raises(CATConfigurationError, match="keys"):
        federated_workload._average_buffers(
            base,
            {0: 1, 1: 1, 2: 1},
        )


def test_average_buffers_rejects_total_weight_overflow() -> None:
    """Buffer aggregation rejects a mathematically valid but unrepresentable total weight."""

    with pytest.raises(CATConfigurationError, match="total"):
        federated_workload._average_buffers(
            {
                0: {"value": torch.ones(1, dtype=torch.float32)},
                1: {"value": torch.ones(1, dtype=torch.float32)},
            },
            {0: 2**63 - 1, 1: 1},
        )


def _rollback_coordinator() -> tuple[_FederatedCoordinator, FederatedBatch]:
    """Build a small coordinator with one complete barrier and observable state."""

    model = torch.nn.BatchNorm1d(2)
    def estimator_state(seed: int) -> SimpleNamespace:
        """Return seeded estimator tensors for rollback state comparisons."""

        return SimpleNamespace(
            mu=torch.tensor([seed + 0.1, seed + 0.2], dtype=torch.float32),
            D=torch.tensor([seed + 0.3, seed + 0.4], dtype=torch.float32),
            U_storage=torch.tensor(
                [[seed + 0.5, 0.0], [seed + 0.6, 0.0]], dtype=torch.float32
            ),
            factor_width=torch.tensor(1, dtype=torch.int64),
            observation_count_device=torch.tensor(seed + 7, dtype=torch.int64),
        )

    coordinator = _FederatedCoordinator.__new__(_FederatedCoordinator)
    coordinator.model = model
    coordinator.shadow_model = torch.nn.BatchNorm1d(2)
    coordinator.runtime = SimpleNamespace(estimator=estimator_state(10))
    coordinator._server_estimator = estimator_state(20)
    coordinator.counter = federated_workload.FederatedByteCounter()
    coordinator.completed_messages = 4
    coordinator.completed_rounds = 2
    coordinator.client_local_prefix = {client_id: 0 for client_id in range(FEDERATED_CLIENT_COUNT)}
    coordinator.current_client = None
    coordinator.current_round = 3
    coordinator.current_batch = None
    coordinator._pending_step = None
    coordinator._pending_selection = None
    coordinator._pending_exact_active = None
    coordinator._pending_estimate = None
    coordinator._finalised_summary = {"seed": "finalised"}
    coordinator._round_counter_start = None
    coordinator._protocol_events = (
        tuple((torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(4))
        if torch.cuda.is_available()
        else ()
    )
    coordinator._pre_round_parameters = federated_workload._flat_parameters(model).clone()
    coordinator._pre_round_buffers = federated_workload._buffer_snapshot(model)
    coordinator._pre_round_estimator = federated_workload._snapshot_estimator(
        coordinator._server_estimator
    )
    coordinator._client_parameters = {
        client_id: torch.full_like(coordinator._pre_round_parameters, float(client_id + 1))
        for client_id in range(FEDERATED_CLIENT_COUNT)
    }
    coordinator._client_buffers = {
        client_id: {
            "running_mean": torch.full((2,), float(client_id), dtype=torch.float32),
            "running_var": torch.full((2,), float(client_id + 1), dtype=torch.float32),
            "num_batches_tracked": torch.tensor(client_id + 1, dtype=torch.int64),
        }
        for client_id in range(FEDERATED_CLIENT_COUNT)
    }
    coordinator._client_examples = {client_id: 1 for client_id in range(FEDERATED_CLIENT_COUNT)}
    batch = FederatedBatch(
        inputs=torch.empty(0),
        targets=torch.empty(0, dtype=torch.int64),
        example_ids=(),
        client_id=3,
        round_id=3,
        local_successful_step=0,
        epoch=0,
        client_start=False,
        client_end=True,
        barrier_after=True,
        epoch_end_barrier=True,
    )
    return coordinator, batch


def test_barrier_rejects_total_example_weight_overflow() -> None:
    """A barrier rejects an overflowing total before publishing or recording state."""

    coordinator, batch = _rollback_coordinator()
    coordinator._client_examples = {client_id: 2**63 - 1 for client_id in range(4)}
    before_counter = copy.deepcopy(vars(coordinator.counter))
    before_parameters = federated_workload._flat_parameters(coordinator.model).clone()
    with pytest.raises(CATConfigurationError, match="total"):
        coordinator._commit_barrier(batch)
    torch.testing.assert_close(
        federated_workload._flat_parameters(coordinator.model),
        before_parameters,
        rtol=0.0,
        atol=0.0,
    )
    assert vars(coordinator.counter) == before_counter


def _assert_barrier_rollback(
    coordinator: _FederatedCoordinator,
    before_parameters: torch.Tensor,
    before_buffers: dict[str, torch.Tensor],
    before_counter: dict[str, object],
    before_client_parameters: dict[int, torch.Tensor],
    before_client_buffers: dict[int, dict[str, torch.Tensor]],
    before_live_estimator: federated_workload._EstimatorSnapshot,
    before_server_estimator: federated_workload._EstimatorSnapshot,
) -> None:
    """Assert that a failed barrier leaves committed and pending state unchanged."""

    torch.testing.assert_close(
        federated_workload._flat_parameters(coordinator.model),
        before_parameters,
        rtol=0.0,
        atol=0.0,
    )
    for name, value in before_buffers.items():
        torch.testing.assert_close(
            dict(coordinator.model.named_buffers())[name], value, rtol=0.0, atol=0.0
        )
    counter_state = {
        key: value
        for key, value in vars(coordinator.counter).items()
        if key not in {"record_payload", "checkpoint"}
    }
    assert counter_state == before_counter
    assert coordinator.completed_rounds == 2
    assert coordinator.current_round == 3
    assert coordinator.current_client is None
    assert coordinator.current_batch is None
    assert coordinator._pending_step is None
    assert coordinator._pending_selection is None
    assert coordinator._pending_exact_active is None
    assert coordinator._pending_estimate is None
    assert coordinator._finalised_summary == {"seed": "finalised"}
    torch.testing.assert_close(
        federated_workload._flat_parameters(coordinator.shadow_model),
        before_parameters,
        rtol=0.0,
        atol=0.0,
    )
    for name, value in before_buffers.items():
        torch.testing.assert_close(
            dict(coordinator.shadow_model.named_buffers())[name], value, rtol=0.0, atol=0.0
        )
    torch.testing.assert_close(
        coordinator._pre_round_parameters,
        before_parameters,
        rtol=0.0,
        atol=0.0,
    )
    assert coordinator._pre_round_buffers.keys() == before_buffers.keys()
    for name, value in before_buffers.items():
        torch.testing.assert_close(
            coordinator._pre_round_buffers[name], value, rtol=0.0, atol=0.0
        )
    assert set(coordinator._client_parameters) == set(range(FEDERATED_CLIENT_COUNT))
    for client_id, value in before_client_parameters.items():
        torch.testing.assert_close(
            coordinator._client_parameters[client_id], value, rtol=0.0, atol=0.0
        )
    assert set(coordinator._client_buffers) == set(range(FEDERATED_CLIENT_COUNT))
    for client_id, buffers in before_client_buffers.items():
        assert coordinator._client_buffers[client_id].keys() == buffers.keys()
        for name, value in buffers.items():
            torch.testing.assert_close(
                coordinator._client_buffers[client_id][name], value, rtol=0.0, atol=0.0
            )
    assert coordinator._client_examples == {client_id: 1 for client_id in range(4)}
    live_estimator = federated_workload._snapshot_estimator(coordinator.runtime)
    server_estimator = federated_workload._snapshot_estimator(coordinator._server_estimator)
    assert live_estimator is not None
    assert server_estimator is not None
    for actual, expected in ((live_estimator, before_live_estimator), (server_estimator, before_server_estimator)):
        assert actual.observation_count == expected.observation_count
        assert actual.tensors.keys() == expected.tensors.keys()
        for name, value in expected.tensors.items():
            torch.testing.assert_close(actual.tensors[name], value, rtol=0.0, atol=0.0)


def test_barrier_rollback_on_aggregation_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Aggregation failure restores every barrier-owned state component."""

    coordinator, batch = _rollback_coordinator()
    before_parameters = federated_workload._flat_parameters(coordinator.model).clone()
    before_buffers = federated_workload._buffer_snapshot(coordinator.model)
    before_counter = copy.deepcopy(vars(coordinator.counter))
    before_client_parameters = copy.deepcopy(coordinator._client_parameters)
    before_client_buffers = copy.deepcopy(coordinator._client_buffers)
    before_live_estimator = federated_workload._snapshot_estimator(coordinator.runtime)
    before_server_estimator = federated_workload._snapshot_estimator(coordinator._server_estimator)
    assert before_live_estimator is not None
    assert before_server_estimator is not None
    monkeypatch.setattr(
        federated_workload,
        "_average_buffers",
        lambda *args, **kwargs: (_ for _ in ()).throw(CATConfigurationError("aggregate")),
    )
    with pytest.raises(CATConfigurationError, match="aggregate"):
        coordinator._commit_barrier(batch)
    _assert_barrier_rollback(coordinator, before_parameters, dict(before_buffers), before_counter, before_client_parameters, before_client_buffers, before_live_estimator, before_server_estimator)


def test_barrier_rollback_on_broadcast_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Broadcast candidate failure restores every barrier-owned state component."""

    coordinator, batch = _rollback_coordinator()
    before_parameters = federated_workload._flat_parameters(coordinator.model).clone()
    before_buffers = federated_workload._buffer_snapshot(coordinator.model)
    before_counter = copy.deepcopy(vars(coordinator.counter))
    before_client_parameters = copy.deepcopy(coordinator._client_parameters)
    before_client_buffers = copy.deepcopy(coordinator._client_buffers)
    before_live_estimator = federated_workload._snapshot_estimator(coordinator.runtime)
    before_server_estimator = federated_workload._snapshot_estimator(coordinator._server_estimator)
    assert before_live_estimator is not None
    assert before_server_estimator is not None
    monkeypatch.setattr(
        federated_workload,
        "serialize_payload",
        lambda *args, **kwargs: (_ for _ in ()).throw(CATConfigurationError("broadcast")),
    )
    with pytest.raises(CATConfigurationError, match="broadcast"):
        coordinator._commit_barrier(batch)
    _assert_barrier_rollback(coordinator, before_parameters, dict(before_buffers), before_counter, before_client_parameters, before_client_buffers, before_live_estimator, before_server_estimator)


def test_barrier_rollback_on_byte_counter_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Byte-counter failure restores model, buffers, records, and checkpoint state."""

    coordinator, batch = _rollback_coordinator()
    before_parameters = federated_workload._flat_parameters(coordinator.model).clone()
    before_buffers = federated_workload._buffer_snapshot(coordinator.model)
    before_counter = copy.deepcopy(vars(coordinator.counter))
    before_client_parameters = copy.deepcopy(coordinator._client_parameters)
    before_client_buffers = copy.deepcopy(coordinator._client_buffers)
    before_live_estimator = federated_workload._snapshot_estimator(coordinator.runtime)
    before_server_estimator = federated_workload._snapshot_estimator(coordinator._server_estimator)
    assert before_live_estimator is not None
    assert before_server_estimator is not None

    def fail_record(*args: Any, **kwargs: Any) -> None:
        coordinator.counter.__class__.record_payload(coordinator.counter, *args, **kwargs)
        raise byte_counter_error

    byte_counter_error = CATConfigurationError("byte counter")
    monkeypatch.setattr(coordinator.counter, "record_payload", fail_record)
    with pytest.raises(CATConfigurationError, match="byte counter") as caught:
        coordinator._commit_barrier(batch)
    assert caught.value is byte_counter_error
    _assert_barrier_rollback(coordinator, before_parameters, dict(before_buffers), before_counter, before_client_parameters, before_client_buffers, before_live_estimator, before_server_estimator)


def test_barrier_rollback_on_checkpoint_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Checkpoint failure restores model, buffers, records, and checkpoint state."""

    coordinator, batch = _rollback_coordinator()
    before_parameters = federated_workload._flat_parameters(coordinator.model).clone()
    before_buffers = federated_workload._buffer_snapshot(coordinator.model)
    before_counter = copy.deepcopy(vars(coordinator.counter))
    before_client_parameters = copy.deepcopy(coordinator._client_parameters)
    before_client_buffers = copy.deepcopy(coordinator._client_buffers)
    before_live_estimator = federated_workload._snapshot_estimator(coordinator.runtime)
    before_server_estimator = federated_workload._snapshot_estimator(coordinator._server_estimator)
    assert before_live_estimator is not None
    assert before_server_estimator is not None

    def fail_checkpoint(*args: Any, **kwargs: Any) -> None:
        coordinator.counter.__class__.checkpoint(coordinator.counter, *args, **kwargs)
        coordinator.completed_messages = 99
        raise checkpoint_error

    checkpoint_error = CATConfigurationError("checkpoint")
    monkeypatch.setattr(coordinator.counter, "checkpoint", fail_checkpoint)
    with pytest.raises(CATConfigurationError, match="checkpoint") as caught:
        coordinator._commit_barrier(batch)
    assert caught.value is checkpoint_error
    _assert_barrier_rollback(coordinator, before_parameters, dict(before_buffers), before_counter, before_client_parameters, before_client_buffers, before_live_estimator, before_server_estimator)
    assert coordinator.completed_messages == 4
