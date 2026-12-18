"""Strict metric and accounting helper behaviour."""

from __future__ import annotations

import inspect
import math
from hashlib import sha256

import pytest

import experiments.metrics.federated_bytes as federated_bytes
from experiments.metrics.evidence import _json_scalar, _lowrank_health
from experiments.metrics.base import (
    ScalarMetric,
    gamma_alignment_components,
    mann_whitney_auc,
    matthews_correlation,
    ndcg_at_10,
    perplexity,
    pooled_conditional_error,
)
from experiments.metrics.embedding_bytes import EmbeddingByteCounter
from experiments.metrics.federated_bytes import FederatedByteCounter
from experiments.metrics.memory import MemorySummary, collect_memory_summary, resident_tensor_storage_bytes
from cat.estimators.base import EstimateResult
from cat.step import CATStep
from experiments.metrics.quantum_shots import QuantumShotCounter
from experiments.workloads import wikitext2


def test_learned_evidence_rejects_non_string_mapping_keys() -> None:
    """Learned evidence must reject keys that could collide after string conversion."""
    with pytest.raises(ValueError, match="mapping keys must be strings"):
        _json_scalar({1: "integer", "1": "string"})


def test_scalar_metric_validates_direct_construction() -> None:
    """Metric records reject malformed values before publication."""

    assert ScalarMetric("accuracy", 0.5, "fraction", True, step=1).value == 0.5
    with pytest.raises(ValueError, match="finite float"):
        ScalarMetric("accuracy", float("nan"), "fraction", True)
    with pytest.raises(ValueError, match="higher_is_better"):
        ScalarMetric("accuracy", 0.5, "fraction", 1)  # type: ignore[arg-type]


def test_wikitext_perplexity_retains_unclipped_nll_contract() -> None:
    assert perplexity(2.0) == pytest.approx(math.exp(2.0))
    assert perplexity(25.0) == pytest.approx(math.exp(20.0))
    source = inspect.getsource(wikitext2._evaluate_language_model)
    assert '"validation_nll": validation_nll' in source
    assert 'math.exp(min(validation_nll, 20.0))' in source


def test_federated_byte_counter_uses_serialized_buffer_lengths_and_digests() -> None:
    counter = FederatedByteCounter()
    payload = b"serialized-buffer"
    counter.record_payload(barrier="round0/client0", kind="client_values", payload=payload)

    row = counter.summary()["barriers"][0]
    assert row["payload_bytes"] == len(payload)
    assert row["payload_sha256"] == sha256(payload).hexdigest()


def test_federated_byte_counter_hashes_each_payload_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One payload digest is reused for the barrier and typed digest rows."""

    calls = 0
    original_sha256 = federated_bytes.sha256

    def counted_sha256(payload: bytes) -> object:
        nonlocal calls
        calls += 1
        return original_sha256(payload)

    monkeypatch.setattr(federated_bytes, "sha256", counted_sha256)
    FederatedByteCounter().record_payload(
        barrier="round0/server",
        kind="server_model",
        payload=b"serialized-buffer",
    )

    assert calls == 1


def test_embedding_byte_counter_has_only_factual_component_counters() -> None:
    counter = EmbeddingByteCounter()
    counter.add("embedding_lookup_read_bytes", 10)
    counter.add("embedding_write_bytes", 20)
    counter.add("embedding_metadata_bytes", 3)

    summary = counter.summary(embedding_cuda_time_seconds=None)

    assert summary["embedding_total_traffic_bytes"] == 33
    assert summary["component_sum_reconciles"] is True
    assert set(summary) == {
        "format_version",
        "embedding_lookup_read_bytes",
        "embedding_update_read_bytes",
        "embedding_write_bytes",
        "embedding_update_stream_bytes",
        "embedding_index_bytes",
        "embedding_metadata_bytes",
        "embedding_total_traffic_bytes",
        "embedding_cuda_time_seconds",
        "embedding_cuda_time_raw_classification",
        "embedding_effective_throughput_bytes_per_second",
        "embedding_peak_effective_throughput_bytes_per_second",
        "embedding_q95_effective_throughput_bytes_per_second",
        "embedding_throughput_reason",
        "component_sum_reconciles",
        "checkpoints",
    }
    with pytest.raises(ValueError, match="unknown embedding byte counter"):
        counter.add("workbook_selected_embedding_read_write_bytes", 1)
    with pytest.raises(AttributeError):
        counter.embedding_lookup_read_bytes = 999


def test_quantum_shot_counter_exposes_read_only_totals() -> None:
    counter = QuantumShotCounter(shots_per_expectation=8)
    counter.record(purpose="base_loss", example_count=2)

    with pytest.raises(AttributeError):
        counter.workbook_shifted_evaluations = 999
    with pytest.raises(TypeError):
        counter.circuit_evaluations["base_loss"] = 999
    with pytest.raises(AttributeError):
        counter.segments.append({})

    counter.clear_segments()
    assert counter.segments == ()


def test_federated_byte_counter_rejects_direct_total_replacement() -> None:
    counter = FederatedByteCounter()
    with pytest.raises(AttributeError):
        counter.client_value_bytes = 10
    counter.record_payload(barrier="round0/client0", kind="client_values", payload=b"x")
    assert counter.client_value_bytes == 1
    with pytest.raises(TypeError):
        counter.by_kind["client_values"] = 999
    with pytest.raises(AttributeError):
        counter.barriers.append({})


def test_lowrank_evidence_consumers_use_named_slot_maps() -> None:
    """LowRank evidence reads canonical telemetry names instead of raw ABI indices."""

    health_source = inspect.getsource(_lowrank_health)
    assert "LOWRANK_OBSERVE_I64_SLOTS" in health_source
    assert "LOWRANK_OBSERVE_F64_SLOTS" in health_source
    assert "LOWRANK_QUERY_I64_SLOTS" in health_source


def test_binary_and_ranking_metrics_are_factual_reducers() -> None:
    assert matthews_correlation(
        true_positive=8,
        true_negative=9,
        false_positive=1,
        false_negative=2,
    ) == pytest.approx(0.7035264706814485)
    assert mann_whitney_auc([0.7, 0.5], [0.5, 0.2]) == pytest.approx(0.875)

    ndcg, excluded = ndcg_at_10(
        [
            (1, 1, 0.9),
            (1, 0, 0.8),
            (2, 0, 0.7),
        ]
    )
    assert ndcg == pytest.approx(1.0)
    assert excluded == 1

    assert pooled_conditional_error([2.0, 4.0], [1.0, 7.0]) == {
        "conditional_mse": 5.0,
        "conditional_mae": 2.0,
        "conditional_bias": -1.0,
    }


def test_embedding_bytes_reconcile_components_and_time() -> None:
    counter = EmbeddingByteCounter()
    counter.add("embedding_lookup_read_bytes", 10)
    counter.add("embedding_update_read_bytes", 20)
    counter.add("embedding_write_bytes", 30)
    counter.add("embedding_update_stream_bytes", 40)
    counter.add("embedding_index_bytes", 50)
    counter.add("embedding_metadata_bytes", 60)
    counter.record_completed_step(
        embedding_total_traffic_bytes=100,
        embedding_cuda_time_seconds=2.0,
    )
    counter.record_completed_step(
        embedding_total_traffic_bytes=300,
        embedding_cuda_time_seconds=3.0,
    )
    checkpoint = counter.checkpoint(
        checkpoint_id="epoch1",
        completed_steps=2,
        embedding_cuda_time_seconds=2.0,
    )

    summary = counter.summary(embedding_cuda_time_seconds=2.0)

    assert checkpoint["embedding_total_traffic_bytes"] == 210
    assert summary["embedding_total_traffic_bytes"] == 210
    assert summary["embedding_lookup_read_bytes"] == 10
    assert summary["embedding_update_read_bytes"] == 20
    assert summary["embedding_update_stream_bytes"] == 40
    assert summary["embedding_cuda_time_seconds"] == 2.0
    assert summary["embedding_effective_throughput_bytes_per_second"] == 105.0
    assert summary["embedding_peak_effective_throughput_bytes_per_second"] == 100.0
    assert summary["embedding_q95_effective_throughput_bytes_per_second"] == pytest.approx(97.5)
    assert summary["component_sum_reconciles"] is True
    assert summary["checkpoints"] == (checkpoint,)

    with pytest.raises(ValueError, match="unknown embedding byte counter"):
        counter.add("allocator_bytes", 1)


def test_gamma_alignment_uses_workbook_denominator_and_allows_wide_values() -> None:
    assert gamma_alignment_components([0.0, 0.0], [10.0, -10.0], [True, False]) == {
        "gamma_active_contribution": 0.0,
        "gamma_dormant_contribution": 0.0,
        "gamma_alignment": 0.0,
    }

    positive = gamma_alignment_components([1.0, 1.0], [1.0, 3.0], [True, False])
    assert positive["gamma_active_contribution"] == pytest.approx(0.5)
    assert positive["gamma_dormant_contribution"] == pytest.approx(1.5)
    assert positive["gamma_alignment"] == pytest.approx(2.0)

    negative = gamma_alignment_components([1.0, 1.0], [1.0, -3.0], [True, False])
    assert negative["gamma_alignment"] == pytest.approx(-1.0)


def test_special_resource_accountants_preserve_separate_denominators() -> None:
    quantum = QuantumShotCounter(shots_per_expectation=1_000)
    quantum.record(purpose="base_loss", example_count=3)
    quantum.record_host_probability_transfer(scalar_count=1, byte_count=8)
    quantum.record_probability_clamp()
    quantum.record(purpose="gradient_acquisition", example_count=4)
    quantum.record_workbook_gradient(selected_count=2, steps=2)
    quantum.record(purpose="validation", example_count=5)
    segment = quantum.record_segment(
        segment="post_warmup",
        first_step=10,
        last_step=11,
        selected_count=2,
        completed_steps=2,
    )
    checkpoint = quantum.checkpoint(
        checkpoint_id="epoch1",
        completed_steps=2,
        selected_count=2,
    )
    quantum_summary = quantum.summary()

    assert quantum_summary["quantum_base_loss_circuit_evaluations"] == 3
    assert quantum_summary["quantum_base_loss_shots"] == 3_000
    assert quantum_summary["quantum_gradient_acquisition_circuit_evaluations"] == 4
    assert quantum_summary["quantum_gradient_acquisition_shots"] == 4_000
    assert quantum_summary["quantum_validation_circuit_evaluations"] == 5
    assert quantum_summary["quantum_validation_shots"] == 5_000
    assert quantum_summary["quantum_total_circuit_evaluations"] == 12
    assert quantum_summary["quantum_total_shots"] == 12_000
    assert quantum_summary["quantum_shots"] == 12_000
    assert quantum_summary["circuit_evaluations"] == 12
    assert quantum_summary["quantum_probability_scalar_transfer_count"] == 1
    assert quantum_summary["quantum_probability_scalar_transfer_bytes"] == 8
    assert quantum_summary["quantum_probability_pre_binomial_clamp_count"] == 1
    assert quantum_summary["workbook_shifted_evaluations"] == 8
    assert quantum_summary["workbook_gradient_acquisition_shots"] == 8_000
    assert quantum_summary["workbook_cumulative_gradient_acquisition_shots"] == 8_000
    assert quantum_summary["workbook_gradient_acquisition_selected_count"] == 4
    assert quantum_summary["workbook_gradient_acquisition_completed_steps"] == 2

    with pytest.raises(ValueError, match="recorded operations"):
        quantum.record_segment(
            segment="fabricated",
            first_step=12,
            last_step=13,
            selected_count=2,
            completed_steps=2,
            cumulative_gradient_acquisition_shots_at_segment_end=12_000,
        )
    with pytest.raises(ValueError, match="recorded operations"):
        quantum.checkpoint(checkpoint_id="fabricated", completed_steps=1, selected_count=4)
    assert quantum_summary["shot_reconciliation_passed"] is True
    assert quantum_summary["workbook_gradient_reconciliation_passed"] is True
    assert quantum_summary["quantum_shot_segments"] == (segment,)
    assert quantum_summary["checkpoints"] == (checkpoint,)
    assert checkpoint["workbook_cumulative_gradient_acquisition_shots"] == 8_000
    assert segment == {
        "segment": "post_warmup",
        "first_step": 10,
        "last_step": 11,
        "step_count": 2,
        "selected_count": 2,
        "shifted_evaluations_per_step": 4,
        "gradient_acquisition_shots_per_step": 4_000,
        "cumulative_gradient_acquisition_shots_at_segment_end": 8_000,
    }
    assert segment["gradient_acquisition_shots_per_step"] == 4_000.0

    with pytest.raises(ValueError, match="unknown quantum shot purpose"):
        quantum.record(purpose="optimizer_state", example_count=1)

    federated = FederatedByteCounter()
    federated.record_payload(barrier="round0/client0", kind="client_values", payload=b"abc")
    federated.record_payload(barrier="round0/client0", kind="client_indices", payload=b"de")
    federated.record_payload(barrier="round0/client0", kind="client_metadata", payload=b"f")
    federated.record_payload(barrier="round0/server", kind="server_model", payload=b"ghij")
    federated.record_payload(barrier="round0/server", kind="server_estimator", payload=b"klmno")
    federated_checkpoint = federated.checkpoint(
        checkpoint_id="round0",
        completed_rounds=1,
        completed_steps=4,
    )
    federated_summary = federated.summary()

    assert federated_summary["client_value_bytes"] == 3
    assert federated_summary["client_index_bytes"] == 2
    assert federated_summary["client_metadata_bytes"] == 1
    assert federated_summary["server_model_bytes"] == 4
    assert federated_summary["server_estimator_bytes"] == 5
    assert federated_summary["federated_payload_bytes"] == 15
    assert federated_summary["cumulative_client_message_count"] == 1
    assert federated_summary["cumulative_model_downlink_copy_count"] == 1
    assert federated_summary["cumulative_estimator_state_tensor_count"] == 1
    assert federated_summary["component_sum_reconciles"] is True
    assert federated_summary["serialization_buffer_reconciles"] is True
    assert federated_summary["checkpoints"] == (federated_checkpoint,)
    assert federated_checkpoint["federated_payload_bytes"] == 15
    assert "optimizer_state_bytes" not in federated_summary

    federated.record_protocol_work(
        round_id=0,
        completed_steps=4,
        record_ordinal=0,
        payload_bytes=15,
        replay_message_count=1,
        wall_time_ms=2.5,
        gpu_time_ms=None,
        gpu_time_error="cuda_events_unavailable",
        phase_wall_time_ms={
            "replay_models": 0.5,
            "aggregate_models": 0.5,
            "observe_server": 0.5,
            "serialize_transfer": 1.0,
        },
        phase_gpu_ms={},
    )
    assert federated.summary()["protocol_work"] == (
        {
            "row_type": "protocol_work",
            "record_ordinal": 0,
            "round_id": 0,
            "completed_steps": 4,
            "payload_bytes": 15,
            "replay_message_count": 1,
            "wall_time_ms": 2.5,
            "gpu_time_ms": None,
            "gpu_time_error": "cuda_events_unavailable; gpu_time_ms=unavailable",
            "phase_wall_time_ms": {
                "replay_models": 0.5,
                "aggregate_models": 0.5,
                "observe_server": 0.5,
                "serialize_transfer": 1.0,
            },
            "phase_gpu_ms": {},
            "flops": None,
            "direct_resources": {"payload_bytes": 15},
        },
    )

    with pytest.raises(ValueError, match="unknown federated payload kind"):
        federated.record_payload(
            barrier="round0/client0",
            kind="optimizer_state",
            payload=b"bad",
        )


def test_quantum_segment_end_shots_are_cumulative_workbook_shots() -> None:
    quantum = QuantumShotCounter(shots_per_expectation=1_000)
    quantum.record_workbook_gradient(selected_count=2, steps=2)
    first_segment = quantum.record_segment(
        segment="cat_warmup",
        first_step=0,
        last_step=1,
        selected_count=2,
        completed_steps=2,
    )
    quantum.record_workbook_gradient(selected_count=3, steps=1)
    second_segment = quantum.record_segment(
        segment="sparse",
        first_step=2,
        last_step=2,
        selected_count=3,
        completed_steps=1,
    )

    assert first_segment["step_count"] == 2
    assert first_segment["shifted_evaluations_per_step"] == 4
    assert first_segment["gradient_acquisition_shots_per_step"] == 4_000
    assert (
        first_segment["cumulative_gradient_acquisition_shots_at_segment_end"]
        == 8_000
    )
    assert second_segment == {
        "segment": "sparse",
        "first_step": 2,
        "last_step": 2,
        "step_count": 1,
        "selected_count": 3,
        "shifted_evaluations_per_step": 6,
        "gradient_acquisition_shots_per_step": 6_000,
        "cumulative_gradient_acquisition_shots_at_segment_end": 14_000,
    }


def test_quantum_segments_accept_prefixes_after_full_trajectory_accounting() -> None:
    """Segment publication validates each prefix against its recorded operation range."""

    quantum = QuantumShotCounter(shots_per_expectation=1_000)
    quantum.record_workbook_gradient(selected_count=2, steps=2)
    quantum.record_workbook_gradient(selected_count=3, steps=1)

    first_segment = quantum.record_segment(
        segment="cat_warmup",
        first_step=0,
        last_step=1,
        selected_count=2,
        completed_steps=2,
        cumulative_gradient_acquisition_shots_at_segment_end=8_000,
    )
    second_segment = quantum.record_segment(
        segment="sparse",
        first_step=2,
        last_step=2,
        selected_count=3,
        completed_steps=1,
        cumulative_gradient_acquisition_shots_at_segment_end=14_000,
    )

    assert first_segment["cumulative_gradient_acquisition_shots_at_segment_end"] == 8_000
    assert second_segment["cumulative_gradient_acquisition_shots_at_segment_end"] == 14_000


def test_resource_accountants_finalise_until_reset() -> None:
    embedding = EmbeddingByteCounter()
    embedding.finalise(embedding_cuda_time_seconds=None)
    with pytest.raises(RuntimeError, match="finalised"):
        embedding.add("embedding_lookup_read_bytes", 1)
    embedding.reset()
    embedding.add("embedding_lookup_read_bytes", 1)

    quantum = QuantumShotCounter(shots_per_expectation=1)
    quantum.finalise()
    with pytest.raises(RuntimeError, match="finalised"):
        quantum.record(purpose="base_loss", example_count=1)
    quantum.reset()
    quantum.record(purpose="base_loss", example_count=1)

    federated = FederatedByteCounter()
    federated.finalise()
    with pytest.raises(RuntimeError, match="finalised"):
        federated.record_payload(barrier="round0/client0", kind="client_values", payload=b"x")
    federated.reset()
    federated.record_payload(barrier="round0/client0", kind="client_values", payload=b"x")


def test_memory_summary_rejects_fabricated_or_unknown_values() -> None:
    summary = collect_memory_summary(
        peak_cuda_allocated_bytes=100,
        update_stream_logical_bytes=None,
    )

    assert summary.peak_cuda_allocated_bytes == 100
    assert summary.update_stream_logical_bytes is None
    assert summary.peak_cuda_reserved_bytes is None

    with pytest.raises(ValueError, match="unknown memory summary fields"):
        collect_memory_summary(non_spec_bytes=1)
    with pytest.raises(ValueError, match="non-negative integer"):
        collect_memory_summary(peak_cuda_allocated_bytes=-1)


@pytest.mark.parametrize("value", [-1, True, 1.5])
def test_memory_summary_constructor_rejects_invalid_byte_counts(value: object) -> None:
    """Direct record construction cannot bypass byte-count validation."""

    with pytest.raises(ValueError, match="non-negative integer byte count"):
        MemorySummary(value, None, None, None, None, None)


def test_resident_tensor_storage_bytes_counts_aliases_once_and_omits_zero_sentinel() -> None:
    """Resident bytes use storage capacity and do not invent a Zero value tensor."""

    import torch

    values = torch.empty(8, dtype=torch.float32)
    alias = values.view(2, 4)
    active_indices = torch.empty(8, dtype=torch.int64)

    assert resident_tensor_storage_bytes((values, alias, active_indices)) == (
        values.untyped_storage().nbytes() + active_indices.untyped_storage().nbytes()
    )
    assert resident_tensor_storage_bytes((values, active_indices)) == (
        values.untyped_storage().nbytes() + active_indices.untyped_storage().nbytes()
    )


def test_memory_accounting_keeps_logical_resident_transfer_and_hardware_spaces_separate() -> None:
    """Memory summaries name logical and resident storage without claiming transfer or hardware traffic."""

    import inspect
    from experiments.metrics import memory

    field_names = set(memory.MemorySummary.__dataclass_fields__)
    assert "update_stream_logical_bytes" in field_names
    assert "update_stream_resident_bytes" in field_names
    assert not any("transfer" in name or "cache" in name or "controller" in name for name in field_names)
    source = inspect.getsource(memory.resident_tensor_storage_bytes).lower()
    assert "explicit transfer payloads" in source
    assert "cache" not in source
    assert "controller" not in source


def test_cat_step_resident_stream_omits_zero_estimate_storage() -> None:
    """The CAT stream exposes borrowed operands and no Zero dormant value buffer."""

    import torch

    step = object.__new__(CATStep)
    exact = torch.empty(4, dtype=torch.float32)
    active = torch.empty(4, dtype=torch.int64)
    dormant = torch.empty(4, dtype=torch.int64)
    step._geometry = type("Geometry", (), {"exact_values": exact})()
    step._last_selection = type(
        "Selection",
        (),
        {"active_indices": active, "dormant_indices": dormant},
    )()
    zero = EstimateResult(values=None, semantics="logical_zero", conditional_variance_diag=None)

    assert tuple(tensor.data_ptr() for tensor in step._resident_update_stream_tensors(zero)) == (
        active.data_ptr(), dormant.data_ptr(), exact.data_ptr()
    )

    values = torch.empty(4, dtype=torch.float32)
    estimated = EstimateResult(values=values, semantics="estimated", conditional_variance_diag=None)
    assert tuple(tensor.data_ptr() for tensor in step._resident_update_stream_tensors(estimated)) == (
        active.data_ptr(), dormant.data_ptr(), exact.data_ptr(), values.data_ptr()
    )

@pytest.mark.parametrize("rate", [0.0, 100.0])
def test_embedding_single_step_q95(rate: float) -> None:
    """Report one valid completed-step rate and reject invalid later timing."""
    counter = EmbeddingByteCounter()
    assert counter.summary(embedding_cuda_time_seconds=1.0)[
        "embedding_q95_effective_throughput_bytes_per_second"
    ] is None
    counter.record_completed_step(embedding_total_traffic_bytes=int(rate), embedding_cuda_time_seconds=1.0)
    summary = counter.summary(embedding_cuda_time_seconds=1.0)
    assert summary["embedding_peak_effective_throughput_bytes_per_second"] == rate
    assert summary["embedding_q95_effective_throughput_bytes_per_second"] == rate
    counter.record_completed_step(embedding_total_traffic_bytes=10, embedding_cuda_time_seconds=1.0)
    assert counter.summary(embedding_cuda_time_seconds=2.0)[
        "embedding_q95_effective_throughput_bytes_per_second"
    ] == pytest.approx(min(rate, 10.0) + 0.95 * abs(rate - 10.0))
    counter.record_completed_step(embedding_total_traffic_bytes=10, embedding_cuda_time_seconds=0.0)
    invalid = counter.summary(embedding_cuda_time_seconds=2.0)
    assert invalid["embedding_peak_effective_throughput_bytes_per_second"] is None
    assert invalid["embedding_q95_effective_throughput_bytes_per_second"] is None


@pytest.mark.parametrize("rates", [(0.0, 1.0), (2.0, 5.0, 11.0), (3.0, 3.0, 3.0)])
def test_embedding_q95_matches_inclusive_convention(rates: tuple[float, ...]) -> None:
    """Stable interpolation matches inclusive quantiles for ordinary values."""
    from statistics import quantiles
    counter = EmbeddingByteCounter()
    counter.completed_step_throughputs.extend(rates)
    summary = counter.summary(embedding_cuda_time_seconds=1.0)
    assert summary["embedding_q95_effective_throughput_bytes_per_second"] == pytest.approx(
        quantiles(rates, n=20, method="inclusive")[18]
    )


def test_embedding_q95_remains_finite_for_large_finite_rates() -> None:
    """An inclusive quantile cannot overflow for finite nonnegative inputs."""
    counter = EmbeddingByteCounter()
    counter.completed_step_throughputs.extend((1e308, 1e308))
    summary = counter.summary(embedding_cuda_time_seconds=1.0)
    assert summary["embedding_q95_effective_throughput_bytes_per_second"] == 1e308
