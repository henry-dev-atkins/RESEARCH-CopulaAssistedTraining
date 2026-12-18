"""Exact synthetic-binary VQC120 protocol checks."""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cat.common import derive_seed
from experiments.workloads.quantum_vqc_120 import (
    VQC120Batch,
    VQC120Model,
    VQC120StatevectorShotBackend,
    build_vqc120_split,
    initial_vqc120_parameters,
    sample_vqc120_outcomes,
    selected_vqc120_parameter_shift_gradient,
    vqc120_seed128,
    z_expectations_from_counts,
)
from experiments.config import load_and_validate_config
from experiments.config import UseCaseConfig
from cat.common import CATConfigurationError
from experiments.metrics.quantum_shots import QuantumShotCounter
from experiments.workloads.quantum import (
    _selection_for_quantum_helper,
    _build_quantum_geometry,
    build_quantum_workload,
    build_synthetic_binary_vqc120,
)


def test_vqc120_all_active_guard_accepts_declared_config() -> None:
    """The VQC120 guard accepts the declared all-active and sparse ratios."""
    from experiments.workloads.quantum import _require_vqc120_config

    config = load_and_validate_config(
        "configs/paper-suite/synthetic_binary_vqc120/"
        "cat_all_active_lre_random_sparse_architectural_gradient_dense/seed0/experiment.toml"
    )
    for ratio in (0.05, 0.10, 1.0):
        _require_vqc120_config(replace(config, cat=replace(config.cat, active_count=None, active_ratio=ratio)))
    for ratio in (0.0, -0.1, 1.01):
        with pytest.raises(CATConfigurationError):
            _require_vqc120_config(replace(config, cat=replace(config.cat, active_count=None, active_ratio=ratio)))


def _vqc120_host_workload(monkeypatch, *, completed_step: int, baseline: bool = False):
    """Build the actual evaluator with host-only construction boundaries."""
    import os
    import subprocess
    import threading
    import experiments.workloads.quantum as quantum

    def forbidden(*args, **kwargs):
        raise AssertionError("host test reached a prohibited process or CUDA boundary")

    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(threading.Thread, "start", forbidden)
    monkeypatch.setattr(os, "kill", forbidden)
    monkeypatch.setattr(torch.cuda, "is_available", forbidden)
    monkeypatch.setattr(quantum, "VQC120Model", lambda **kwargs: torch.nn.Linear(2, 1))
    monkeypatch.setattr(quantum, "_build_quantum_geometry", lambda *args: None)
    monkeypatch.setattr(quantum, "_baseline_geometry", lambda *args, **kwargs: None)
    monkeypatch.setattr(quantum, "scientific_snapshot_writer", lambda **kwargs: None)
    monkeypatch.setattr(quantum, "_model_applier_provenance", lambda *args: {})
    monkeypatch.setattr(quantum, "_model_reference_provenance", lambda *args: {})
    monkeypatch.setattr(quantum, "ReferenceOptimiser", lambda *args, **kwargs: SimpleNamespace(_apply_full=lambda *args, **kwargs: None))
    counter = QuantumShotCounter(shots_per_expectation=1000)
    backend = SimpleNamespace(counter=counter, evidence=lambda: {
        "format_version": "cat_vqc120_shot_evidence_v1",
        "evaluation_count": counter.summary()["quantum_total_circuit_evaluations"],
        "seed_digest_sha256": "0" * 64,
        "outcome_count_digest_sha256": "0" * 64,
    })
    monkeypatch.setattr(quantum, "_QuantumShotAccountant", lambda **kwargs: counter)
    monkeypatch.setattr(quantum, "VQC120StatevectorShotBackend", lambda **kwargs: backend)
    cat_step = SimpleNamespace(
        optimiser=object(),
        report=lambda: {"completed_global_step": completed_step},
    )

    def build_cat_step(**kwargs):
        kwargs["setup_bindings"]["cat_optimiser"] = cat_step.optimiser
        return cat_step

    monkeypatch.setattr(quantum, "build_public_cat_step", build_cat_step)
    checkpoints = []
    monkeypatch.setattr(
        quantum, "_evaluate_vqc120",
        lambda *args, **kwargs: checkpoints.append(kwargs["checkpoint"]) or {"validation_accuracy": 0.5, "validation_bce": 0.7},
    )
    name = "full_parameter_shift" if baseline else "cat_ar0p05_zero_random_sparse_architectural_gradient_dense"
    config = load_and_validate_config(
        f"configs/paper-suite/synthetic_binary_vqc120/{name}/seed0/experiment.toml"
    )
    workload = quantum.build_quantum_workload(config)
    return workload, counter, checkpoints


@pytest.mark.parametrize("completed_step", [-1, 0])
def test_vqc120_completed_step_evidence_uses_committed_owner(monkeypatch, completed_step: int) -> None:
    """Validation and shot facts use committed CAT steps."""
    workload, counter, checkpoints = _vqc120_host_workload(monkeypatch, completed_step=completed_step)
    if completed_step == 0:
        counter.record_workbook_gradient(selected_count=120)
    result = workload.evaluator()
    count = completed_step + 1
    assert checkpoints == [count]
    checkpoint = result["_quantum_shots_summary"]["checkpoints"][0]
    assert checkpoint["checkpoint_id"] == f"completed_step_{count}"
    assert checkpoint["completed_steps"] == count
    if completed_step == 0:
        baseline, baseline_counter, baseline_checkpoints = _vqc120_host_workload(
            monkeypatch, completed_step=-1, baseline=True,
        )
        baseline.apply_update(None, None, None, step=0)
        baseline_counter.record_workbook_gradient(selected_count=120)
        baseline_result = baseline.evaluator()
        assert baseline_checkpoints == [1]
        assert baseline_result["_quantum_shots_summary"]["checkpoints"][0]["completed_steps"] == 1


def test_vqc120_uncommitted_acquisition_blocks_completed_evidence(monkeypatch) -> None:
    """An acquired but uncommitted update cannot publish a completed checkpoint."""
    workload, counter, checkpoints = _vqc120_host_workload(monkeypatch, completed_step=-1)
    counter.record(purpose="gradient_acquisition", example_count=2)
    counter.record_workbook_gradient(selected_count=1)
    before = counter.summary()
    with pytest.raises(RuntimeError, match="completion"):
        workload.evaluator()
    assert checkpoints == []
    assert counter.summary() == before
    assert counter.checkpoints == ()
    counter.record(purpose="base_loss", example_count=1)


def _vqc120_real_completion(config_path: str, *, learned: bool, monkeypatch) -> None:
    """Exercise one real full-active CAT transaction and its validation facts."""
    import experiments.workloads.quantum as quantum
    import experiments.workloads.quantum_vqc_120 as vqc120
    from cat.estimators.lowrank_diagonal import LowRankDiagonalEstimator
    from cat.estimators.zero import ZeroEstimator

    config = load_and_validate_config(config_path)
    config = replace(config, training=replace(config.training, max_steps=1, validation_max_batches=1))
    checkpoints: list[int] = []
    evaluate = quantum._evaluate_vqc120

    def record_checkpoint(*args, **kwargs):
        checkpoints.append(kwargs["checkpoint"])
        return evaluate(*args, **kwargs)

    monkeypatch.setattr(quantum, "_evaluate_vqc120", record_checkpoint)
    workload = build_quantum_workload(config)
    cat_step = workload.cat_step
    assert cat_step is not None
    assert isinstance(cat_step._estimator, LowRankDiagonalEstimator if learned else ZeroEstimator)
    before = workload.model.w.detach().clone()
    batch = workload.data_to_device(next(iter(workload.train_loader)), step=0)
    assert len(batch.stable_example_ids) == 32
    cat_step.step(batch, global_step=0)
    report = cat_step.report()
    assert report["completed_global_step"] == 0
    assert report["first_failed_step"] == -1
    assert report["selection"]["active_coordinate_count"] == 120
    assert not torch.equal(before, workload.model.w.detach())
    if learned:
        assert report["estimator"]["observation_count"] == 1
    validation_ids = next(iter(workload.evaluation_loader)).stable_example_ids
    assert len(validation_ids) == 32
    assert len(set(validation_ids)) == 32
    sampled: list[tuple[int, int]] = []
    original_sample = vqc120.sample_vqc120_outcomes

    def record_sample(probabilities, *, seed128: int, shots: int):
        """Record validation sampler inputs and return the real sampled outcomes."""
        sampled.append((seed128, shots))
        return original_sample(probabilities, seed128=seed128, shots=shots)

    monkeypatch.setattr(vqc120, "sample_vqc120_outcomes", record_sample)
    result = workload.evaluator()
    assert checkpoints == [1]
    expected_seeds = [
        int.from_bytes(
            hashlib.sha256(
                derive_seed(config.experiment.seed, "vqc_shots", 120, 1, 1, stable_id, 0, 0, 0)
                .to_bytes(8, "little", signed=False)
            ).digest()[:16],
            "little",
        )
        for stable_id in validation_ids
    ]
    assert sampled == [(seed, 1_000) for seed in expected_seeds]
    shots = result["_quantum_shots_summary"]
    checkpoint = shots["checkpoints"][0]
    assert checkpoint["checkpoint_id"] == "completed_step_1"
    assert checkpoint["completed_steps"] == 1
    assert shots["workbook_gradient_acquisition_completed_steps"] == 1
    assert shots["workbook_gradient_acquisition_shots"] == 240_000
    assert shots["quantum_base_loss_circuit_evaluations"] == 32
    assert shots["quantum_gradient_acquisition_circuit_evaluations"] == 7_680
    assert shots["quantum_validation_circuit_evaluations"] == 32
    assert shots["quantum_total_circuit_evaluations"] == 7_744
    assert shots["quantum_total_shots"] == 7_744_000


@pytest.mark.cuda
def test_vqc120_real_all_active_completion(monkeypatch) -> None:
    """The declared all-active LRE route commits and reports one real step."""
    _vqc120_real_completion(
        "configs/paper-suite/synthetic_binary_vqc120/"
        "cat_all_active_lre_random_sparse_architectural_gradient_dense/seed0/experiment.toml",
        learned=True,
        monkeypatch=monkeypatch,
    )


@pytest.mark.cuda
def test_vqc120_real_zero_completion(monkeypatch) -> None:
    """The Zero CAT warm-up route commits and reports one real step."""
    _vqc120_real_completion(
        "configs/paper-suite/synthetic_binary_vqc120/"
        "cat_ar0p05_zero_random_sparse_architectural_gradient_dense/seed0/experiment.toml",
        learned=False,
        monkeypatch=monkeypatch,
    )


class _PoisonHostRead:
    """Raise if selected device indices or counts are copied to the host."""

    def __getitem__(self, key: object) -> "_PoisonHostRead":
        """Reject slicing used by tensor host-copy paths."""

        del key
        raise AssertionError("selected device indices must not be copied to host")

    def detach(self) -> "_PoisonHostRead":
        """Reject detach used before tensor host-copy paths."""

        raise AssertionError("selected device counts must not be copied to host")


def test_vqc120_data_matches_independent_pcg64_reference() -> None:
    observed = build_vqc120_split(17)
    rng = np.random.Generator(np.random.PCG64(derive_seed(17, "vqc_data", 120, 0)))
    class0 = rng.standard_normal((500, 2)) + np.asarray((-1.0, -1.0))
    class1 = rng.standard_normal((500, 2)) + np.asarray((1.0, 1.0))
    inputs = np.concatenate((class0, class1), axis=0)
    split_rng = np.random.Generator(np.random.PCG64(derive_seed(17, "vqc_data", 120, 1)))
    permutation = split_rng.permutation(1_000)
    train = inputs[permutation[:800]]
    minimum = train.min(axis=0)
    maximum = train.max(axis=0)
    expected_train = 2.0 * math.pi * (train - minimum) / (maximum - minimum) - math.pi
    expected_validation = (
        2.0
        * math.pi
        * (inputs[permutation[800:]] - minimum)
        / (maximum - minimum)
        - math.pi
    )

    assert observed.permutation == tuple(int(value) for value in permutation)
    np.testing.assert_array_equal(observed.train_inputs.numpy(), expected_train.astype(np.float32))
    np.testing.assert_array_equal(
        observed.validation_inputs.numpy(), expected_validation.astype(np.float32)
    )
    assert observed.train_source_ids == tuple(int(value) for value in permutation[:800])
    assert observed.validation_source_ids == tuple(int(value) for value in permutation[800:])
    assert observed.train_min == tuple(float(value) for value in minimum)
    assert observed.train_max == tuple(float(value) for value in maximum)
    assert observed.train_targets.tolist() == [float(source_id >= 500) for source_id in observed.train_source_ids]
    assert observed.validation_targets.tolist() == [
        float(source_id >= 500) for source_id in observed.validation_source_ids
    ]
    assert observed.train_inputs.min(dim=0).values.tolist() == pytest.approx([-math.pi, -math.pi], abs=1e-6)
    assert observed.train_inputs.max(dim=0).values.tolist() == pytest.approx([math.pi, math.pi], abs=1e-6)
    # Validation is explicitly not clipped to the training range.
    assert bool((observed.validation_inputs.abs() > math.pi).any()) == bool(
        (np.abs(expected_validation) > math.pi).any()
    )


def test_vqc120_data_and_initialisation_have_private_replayable_streams() -> None:
    first = build_vqc120_split(4)
    second = build_vqc120_split(4)
    other = build_vqc120_split(5)
    assert first.permutation_sha256 == second.permutation_sha256
    assert first.train_transformed_sha256 == second.train_transformed_sha256
    assert first.validation_transformed_sha256 == second.validation_transformed_sha256
    assert first.permutation_sha256 != other.permutation_sha256

    parameters = initial_vqc120_parameters(4)
    reference_rng = np.random.Generator(
        np.random.PCG64(derive_seed(4, "vqc_initialisation", 120))
    )
    reference = reference_rng.uniform(-math.pi, math.pi, size=(10, 6, 2)).astype(np.float32)
    np.testing.assert_array_equal(parameters, reference)
    assert parameters.shape == (10, 6, 2)
    assert parameters.dtype == np.float32
    assert float(parameters.min()) >= -math.pi
    assert float(parameters.max()) < math.pi


def test_vqc120_seed128_matches_closed_hash_construction() -> None:
    child = derive_seed(9, "vqc_shots", 120, 0, 12, 777, 1, 43, 0)
    expected = int.from_bytes(hashlib.sha256(struct.pack("<Q", child)).digest()[:16], "little")
    assert vqc120_seed128(
        9,
        phase_code=0,
        checkpoint_or_step=12,
        stable_example_id=777,
        eval_kind=1,
        parameter_id=43,
        sign_code=0,
    ) == expected
    assert expected != vqc120_seed128(
        9,
        phase_code=0,
        checkpoint_or_step=12,
        stable_example_id=777,
        eval_kind=1,
        parameter_id=43,
        sign_code=1,
    )


def test_categorical_outcomes_are_shared_across_all_six_z_readouts() -> None:
    probabilities = np.zeros(64, dtype=np.float64)
    probabilities[0] = 0.25
    probabilities[63] = 0.75
    first_outcomes, first_counts = sample_vqc120_outcomes(probabilities, seed128=123)
    second_outcomes, second_counts = sample_vqc120_outcomes(probabilities, seed128=123)
    np.testing.assert_array_equal(first_outcomes, second_outcomes)
    np.testing.assert_array_equal(first_counts, second_counts)
    assert int(first_counts.sum()) == 1_000
    z = z_expectations_from_counts(first_counts)
    # Outcomes 0 and 63 set every qubit identically, proving one shared shot set.
    np.testing.assert_array_equal(z, np.repeat(z[0], 6))
    assert z[0] == pytest.approx((int(first_counts[0]) - int(first_counts[63])) / 1_000)


@pytest.mark.parametrize(
    ("probabilities", "error", "match"),
    (
        (np.full(64, np.nan), CATConfigurationError, "finite"),
        (np.zeros(64), CATConfigurationError, "non-positive"),
        (np.array([1.0 - 1.0e-12, -1.0e-12] + [0.0] * 62), None, None),
        (np.array([1.0 + 1.0e-6, -1.0e-6] + [0.0] * 62), CATConfigurationError, "negative"),
        (np.full(64, 1.0 / 63.0), CATConfigurationError, "unit mass"),
    ),
)
def test_vqc120_sampling_enforces_finite_non_negative_unit_mass(
    probabilities: np.ndarray,
    error: type[Exception] | None,
    match: str | None,
) -> None:
    if error is None:
        _, counts = sample_vqc120_outcomes(probabilities, seed128=7, shots=32)
        assert int(counts.sum()) == 32
    else:
        with pytest.raises(error, match=match):
            sample_vqc120_outcomes(probabilities, seed128=7, shots=32)


class _FakeVQC120Backend:
    def __init__(self) -> None:
        self.counter = QuantumShotCounter(shots_per_expectation=1_000)
        self.calls: list[tuple[int | None, int]] = []
        self.batch_calls: list[tuple[tuple[int, int, int], ...]] = []

    def sampled_probability(self, model, inputs, **kwargs):
        del model, inputs
        self.calls.append((kwargs["shifted_parameter"], kwargs["sign_code"]))
        return 0.1 if kwargs["sign_code"] == 0 else 0.5

    def sampled_shifted_probabilities(self, model, inputs, evaluations, **kwargs):
        del model, inputs, kwargs
        evaluations = tuple(evaluations)
        self.batch_calls.append(evaluations)
        self.calls.extend((parameter_index, sign_code) for _, parameter_index, sign_code in evaluations)
        return tuple(0.1 if sign_code == 0 else 0.5 for _, _, sign_code in evaluations)


def test_vqc120_selected_gradient_uses_declared_bce_chain_and_batch_mean() -> None:
    backend = _FakeVQC120Backend()
    model = SimpleNamespace(device=torch.device("cpu"))
    batch = VQC120Batch(
        inputs=torch.tensor([[0.0, 0.0], [1.0, -1.0]], dtype=torch.float32),
        targets=torch.tensor([1.0, 0.0], dtype=torch.float32),
        stable_example_ids=(5, 8),
    )
    base = torch.tensor([0.25, 0.75], dtype=torch.float32)
    gradient = selected_vqc120_parameter_shift_gradient(
        model,  # type: ignore[arg-type]
        backend,  # type: ignore[arg-type]
        batch,
        base,
        (7,),
        global_step=3,
    )
    # coeffs are -4 and +4; identical shift derivative 0.2 cancels in the mean.
    assert gradient[7].item() == pytest.approx(0.0, abs=1e-7)
    assert bool(torch.isfinite(gradient[7]))
    assert not bool(torch.isfinite(gradient[torch.arange(120) != 7]).any())
    assert backend.calls == [(7, 0), (7, 1), (7, 0), (7, 1)]
    assert backend.counter.summary()["workbook_gradient_acquisition_shots"] == 2_000


def test_vqc120_selected_gradient_uses_one_ordered_shift_batch() -> None:
    backend = _FakeVQC120Backend()
    model = SimpleNamespace(device=torch.device("cpu"))
    batch = VQC120Batch(
        inputs=torch.tensor([[0.0, 0.0], [1.0, -1.0]], dtype=torch.float32),
        targets=torch.tensor([1.0, 0.0], dtype=torch.float32),
        stable_example_ids=(5, 8),
    )
    selected_vqc120_parameter_shift_gradient(
        model,  # type: ignore[arg-type]
        backend,  # type: ignore[arg-type]
        batch,
        torch.tensor([0.25, 0.75], dtype=torch.float32),
        (7, 3),
        global_step=3,
    )

    assert len(backend.batch_calls) == 1
    assert backend.batch_calls[0] == (
        (0, 7, 0), (0, 7, 1), (1, 7, 0), (1, 7, 1),
        (0, 3, 0), (0, 3, 1), (1, 3, 0), (1, 3, 1),
    )


def test_vqc120_direct_compact_order_parity_zero_count_poison_suffix_and_none() -> None:
    backend = _FakeVQC120Backend()
    model = SimpleNamespace(device=torch.device("cpu"))
    batch = VQC120Batch(
        inputs=torch.tensor([[0.0, 0.0]], dtype=torch.float32),
        targets=torch.tensor([1.0], dtype=torch.float32),
        stable_example_ids=(5,),
    )
    base = torch.tensor([0.25], dtype=torch.float32)
    exact_out = torch.full((4,), float("nan"), dtype=torch.float32)
    selected_vqc120_parameter_shift_gradient(
        model,  # type: ignore[arg-type]
        backend,  # type: ignore[arg-type]
        batch,
        base,
        (9, 3, 12),
        global_step=3,
        exact_out=exact_out,
    )

    assert bool(torch.isfinite(exact_out[:3]).all())
    assert torch.equal(exact_out[:3], torch.full((3,), -0.8))
    assert bool(torch.isnan(exact_out[3]))
    assert backend.calls == [(9, 0), (9, 1), (3, 0), (3, 1), (12, 0), (12, 1)]

    zero_backend = _FakeVQC120Backend()
    zero_out = torch.full((4,), float("nan"), dtype=torch.float32)
    result = selected_vqc120_parameter_shift_gradient(
        model,  # type: ignore[arg-type]
        zero_backend,  # type: ignore[arg-type]
        batch,
        base,
        (),
        global_step=3,
        exact_out=zero_out,
    )
    assert result is None
    assert bool(torch.isnan(zero_out).all())
    assert zero_backend.calls == []


@pytest.mark.cuda
def test_vqc120_backend_is_genuine_cuda_complex64_and_normalised() -> None:
    model = VQC120Model(root_seed=3)
    counter = QuantumShotCounter(shots_per_expectation=1_000)
    backend = VQC120StatevectorShotBackend(root_seed=3, counter=counter)
    inputs = torch.tensor([0.25, -0.5], dtype=torch.float32, device="cuda")
    probabilities = backend.probability_vector(model, inputs)
    assert backend._state.dtype == torch.complex64
    assert probabilities.device.type == "cuda"
    assert probabilities.dtype == torch.float32
    assert probabilities.sum().item() == pytest.approx(1.0, abs=1e-7)


@pytest.mark.cuda
def test_vqc120_batched_shifts_match_single_statevector() -> None:
    """Batched shifted circuits preserve the single-state probabilities."""
    model = VQC120Model(root_seed=3)
    backend = VQC120StatevectorShotBackend(
        root_seed=3,
        counter=QuantumShotCounter(shots_per_expectation=1_000),
    )
    inputs = torch.tensor([0.25, -0.5], dtype=torch.float32, device="cuda")
    batched = backend._probability_vectors(
        model,
        inputs.unsqueeze(0).expand(2, -1),
        torch.tensor([7, 7], dtype=torch.int64, device="cuda"),
        torch.tensor([0, 1], dtype=torch.int64, device="cuda"),
    )
    for row, sign_code in enumerate((0, 1)):
        expected = backend.probability_vector(
            model,
            inputs,
            shifted_parameter=7,
            sign_code=sign_code,
        )
        torch.testing.assert_close(batched[row], expected, rtol=1e-5, atol=1e-6)


def test_vqc120_public_data_builder_and_geometry_are_concrete() -> None:
    (train, validation) = build_synthetic_binary_vqc120(2)
    assert train[0].shape == (800, 2)
    assert validation[0].shape == (200, 2)

    model = VQC120Model.__new__(VQC120Model)
    torch.nn.Module.__init__(model)
    model.w = torch.nn.Parameter(torch.zeros((10, 6, 2), dtype=torch.float32))
    config = load_and_validate_config(
        "configs/test-suite/synthetic_binary_vqc120/reference_condition/experiment.toml",
    )
    geometry = _build_quantum_geometry(model, config)
    assert geometry.total_coordinates == 120
    assert tuple(entry.name for entry in geometry.entries) == ("w",)
    assert len(geometry.units) == 120
    assert geometry.units[0].flat_indices == (0,)
    assert geometry.units[-1].flat_indices == (119,)
    assert geometry.metadata["coordinate_order"] == "w[layer,qubit,Ry_before_Rz]"


@pytest.mark.cuda
def test_vqc120_cat_step_does_not_copy_selected_indices_to_host() -> None:
    """CAT VQC120 exact acquisition uses selected unit metadata, not device index copies."""

    model = SimpleNamespace(device=torch.device("cpu"))
    map_model = VQC120Model.__new__(VQC120Model)
    torch.nn.Module.__init__(map_model)
    map_model.w = torch.nn.Parameter(torch.zeros((10, 6, 2), dtype=torch.float32))
    config = SimpleNamespace(
        use_case=UseCaseConfig(
            name="synthetic_binary_vqc120",
            protocol_id="synthetic_binary_vqc120_v3",
        ),
        cat={"selector": {"unit": "quantum_parameter"}},
    )
    geometry = _build_quantum_geometry(map_model, config)
    selection = SimpleNamespace(
        active_indices=_PoisonHostRead(),
        diagnostics=SimpleNamespace(
            active_count_device=_PoisonHostRead(),
            is_full_active=False,
            unit_ids=tuple(unit.unit_id for unit in geometry.units),
            selected_unit_ids=("quantum_parameter:7",),
        ),
    )
    selected = _selection_for_quantum_helper(
        selection,
        geometry=geometry,
        step=0,
    )
    exact = selected_vqc120_parameter_shift_gradient(
        model,  # type: ignore[arg-type]
        _FakeVQC120Backend(),  # type: ignore[arg-type]
        VQC120Batch(
            inputs=torch.tensor([[0.0, 0.0]], dtype=torch.float32),
            targets=torch.tensor([1.0], dtype=torch.float32),
            stable_example_ids=(0,),
        ),
        torch.tensor([0.25], dtype=torch.float32),
        selected,
        global_step=0,
    )

    assert selected == (7,)
    assert bool(torch.isfinite(exact[7]))
    assert not bool(torch.isfinite(exact[torch.arange(120) != 7]).any())


def test_vqc120_workload_rejects_cpu_instead_of_falling_back() -> None:
    if torch.cuda.is_available():
        pytest.skip("CPU rejection is specific to a non-CUDA host")
    config = load_and_validate_config(
        "configs/test-suite/synthetic_binary_vqc120/reference_condition/experiment.toml",
    )
    with pytest.raises(CATConfigurationError, match="requires CUDA"):
        build_quantum_workload(config)
