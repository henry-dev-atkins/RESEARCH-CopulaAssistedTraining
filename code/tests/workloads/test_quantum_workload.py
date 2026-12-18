"""VQC252 CUDA statevector, shot accounting, and shortened lifecycle tests."""

from __future__ import annotations

import itertools
import inspect
import json
import math
import numpy as np
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest
import torch

from experiments.config import DataSubsetConfig, UseCaseConfig, load_and_validate_config
from experiments.runner import serialize_resolved_toml_utf8
from experiments.workloads.quantum import VQC252_ENCODING_PARAMETERS
from experiments.workloads.quantum import VQC252Batch, VQC252Model, VQC252StatevectorShotBackend, VQC252_PARAMETER_COUNT, _selected_index_tuple, derive_seed, selected_parameter_shift_gradient, vqc252_sampled_bce_and_selected_parameter_shift
from experiments.metrics.quantum_shots import QuantumShotCounter


def test_quantum_shot_counter_rejects_boolean_and_fractional_counts() -> None:
    counter = QuantumShotCounter(shots_per_expectation=32)

    with pytest.raises(TypeError, match="exact integer"):
        counter.record(purpose="base_loss", example_count=True)
    with pytest.raises(TypeError, match="exact integer"):
        counter.record(purpose="base_loss", example_count=1.5)
    with pytest.raises(TypeError, match="exact integer"):
        counter.record_workbook_gradient(selected_count=1.5)
    with pytest.raises(TypeError, match="exact integer"):
        counter.record_host_probability_transfer(scalar_count=True, byte_count=0)
    with pytest.raises(TypeError, match="exact integer"):
        counter.record_probability_clamp(count=1.5)
import experiments.workloads.quantum as quantum_workload
from experiments.outputs import (
    OrdinaryTerminalMetadata,
    initial_ordinary_status,
    load_ordinary_status,
    ordinary_required_artifacts,
    reserve_result_directory,
    result_path,
    sha256_bytes,
    write_atomic,
)
from experiments.measurements import UnifiedMeasurements
from experiments.training import run_training
from experiments.workloads.quantum import (
    VQC252_VINE_WINDOW_STARTS,
    _selection_for_quantum_helper,
    _build_twomoons_split,
    _build_quantum_geometry,
    build_quantum_workload,
)
from experiments.workloads.quantum_vqc_120 import VQC120_LAYERS, VQC120_PARAMETER_COUNT, VQC120_QUBITS, VQC120_SHOTS, VQC120StatevectorShotBackend, initial_vqc120_parameters, sample_vqc120_outcomes, z_expectations_from_counts
from cat.estimators.vine_copula import VineCopulaEstimator

pytestmark = pytest.mark.cuda

VQC_CONFIG = Path("configs/test-suite/quantum_vqc/reference_condition/experiment.toml")
VQC_PAPER_CONFIG = Path(
    "configs/paper-suite/quantum_vqc/cat_ar0p1_gaussian_lre_random_sparse_architectural_quantum_parameter_gradient_dense/seed0/experiment.toml"
)
VQC_FULL_CONTROL_CONFIG = Path(
    "configs/test-suite/quantum_vqc/full_control/experiment.toml"
)
VQC_BASELINE_CONFIG = Path(
    "configs/paper-suite/quantum_vqc/baseline_full_parameter_shift/seed0/experiment.toml"
)
VQC_ZERO_PAPER_CONFIG = Path(
    "configs/paper-suite/quantum_vqc/cat_ar0p1_zero_random_sparse_architectural_quantum_parameter_gradient_dense/seed0/experiment.toml"
)
VQC_ALL_ACTIVE_PAPER_CONFIG = Path(
    "configs/paper-suite/quantum_vqc/cat_ar1p0_gaussian_lre_random_sparse_architectural_quantum_parameter_gradient_dense/seed0/experiment.toml"
)
VQC_VINE_RANDOM_SPARSE_CONFIG = Path(
    "configs/test-suite/non_gaussian/quantum_vqc_vine_252/reference_condition/experiment.toml"
)
VQC_VINE_PAPER_CONFIG = Path(
    "configs/paper-suite/quantum_vqc_vine_252/cat_ar0p1_vine_copula_random_sparse_architectural_vqc_vine_window_gradient_dense/seed0/experiment.toml"
)
VQC_VINE_GAUSSIAN_PAPER_CONFIG = Path(
    "configs/paper-suite/quantum_vqc_vine_252/cat_ar0p1_gaussian_lre_random_sparse_architectural_vqc_vine_window_gradient_dense/seed0/experiment.toml"
)
NON_GAUSSIAN_VQC_VINE_CONFIG = Path(
    "configs/test-suite/non_gaussian/quantum_vqc_vine_252/reference_condition/experiment.toml"
)
SYNTHETIC_BINARY_VQC120_CONFIG = Path(
    "configs/test-suite/synthetic_binary_vqc120/reference_condition/experiment.toml"
)
VQC120_BASELINE_CONFIG = Path(
    "configs/paper-suite/synthetic_binary_vqc120/full_parameter_shift/seed0/experiment.toml"
)


def test_vqc120_initialisation_uses_pinned_private_pcg64_draw() -> None:
    root_seed = 23
    expected_rng = np.random.Generator(
        np.random.PCG64(derive_seed(root_seed, "vqc_initialisation", 120))
    )
    expected = expected_rng.uniform(-math.pi, math.pi, size=(10, 6, 2)).astype(np.float32)
    actual = initial_vqc120_parameters(root_seed)
    assert actual.shape == (10, 6, 2)
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(actual, expected)
    source = inspect.getsource(initial_vqc120_parameters)
    assert "np.random.Generator" in source
    assert "torch." not in source
    assert "np.random.seed" not in source


def test_vqc120_circuit_has_exact_feature_and_alternating_entangler_schedule() -> None:
    source = inspect.getsource(VQC120StatevectorShotBackend.probability_vector)

    assert (VQC120_LAYERS, VQC120_QUBITS, VQC120_PARAMETER_COUNT) == (10, 6, 120)
    assert "(qubit + 1) * inputs[0]" in source
    assert "(qubit + 1) * inputs[1]" in source
    assert "for angle_slot, gate in ((0, self._apply_ry), (1, self._apply_rz))" in source
    assert "gate(qubit, angle)" in source
    assert "if layer % 2 == 0:" in source
    assert "range(VQC120_QUBITS - 1)" in source
    assert "range(VQC120_QUBITS - 1, 0, -1)" in source


def test_vqc120_readout_uses_one_shared_probability_sample_for_all_z_values() -> None:
    probabilities = np.zeros(64, dtype=np.float64)
    probabilities[21] = 1.0
    outcomes, counts = sample_vqc120_outcomes(probabilities, seed128=7, shots=VQC120_SHOTS)
    expectations = z_expectations_from_counts(counts)
    source = inspect.getsource(VQC120StatevectorShotBackend.sampled_probability)

    assert outcomes.shape == (VQC120_SHOTS,)
    assert int(counts.sum()) == VQC120_SHOTS
    assert np.array_equal(expectations, np.array([-1.0, 1.0, -1.0, 1.0, -1.0, 1.0]))
    assert "to(dtype=torch.float64).cpu().numpy()" in source
    assert "sample_vqc120_outcomes(host, seed128=seed, shots=self.shots)" in source
    assert "z_expectations_from_counts(counts)" in source
    assert "six" not in source.lower()


def test_vine_estimator_keeps_families_and_refits_parameters_online() -> None:
    observe_source = inspect.getsource(VineCopulaEstimator.observe)
    refit_source = inspect.getsource(VineCopulaEstimator._refit)

    assert "self._refit()" in observe_source
    assert "initial = previous is None" in refit_source
    assert "if initial:" in refit_source
    assert "fitted = _select_family(u, v)" in refit_source
    assert "parameter_fit = _fit_parameter(u, v, tree1_families[edge])" in refit_source
    assert "tree1_families[edge], tree1_parameters[edge] = fitted" in refit_source


def test_vqc120_quantum_path_records_synchronisation_copy_and_shot_costs() -> None:
    source = inspect.getsource(VQC120StatevectorShotBackend.sampled_probability)

    assert "torch.cuda.current_stream(device=probabilities.device).synchronize()" in source
    assert "self.counter.record_host_probability_transfer(scalar_count=64, byte_count=64 * 8)" in source
    assert "sample_vqc120_outcomes(host, seed128=seed, shots=self.shots)" in source
    assert "self.counter.record(purpose=purpose, example_count=1)" in source
    assert "self.evaluation_count += 1" in source


def test_vqc252_quantum_path_records_synchronisation_copy_and_host_shot_work() -> None:
    source = inspect.getsource(VQC252StatevectorShotBackend.sampled_shifted_probabilities)

    assert "torch.cuda.current_stream(device=raw_tensor.device).synchronize()" in source
    assert "raw_tensor.detach().to(dtype=torch.float64).cpu().tolist()" in source
    assert "self.counter.record_host_probability_transfer(" in source
    assert "derive_seed(" in source
    assert "np.random.Generator(np.random.PCG64(shot_seed))" in source
    assert "rng.binomial(n=self.shots, p=p1_host)" in source


def test_vqc252_statevector_reuses_precomputed_cnot_permutations() -> None:
    source = inspect.getsource(VQC252StatevectorShotBackend)

    assert "self._cnot_permutations" in source
    assert "state.copy_(state.index_select(-1, permutation))" in source
    assert "for index in range(VQC252_STATE_SIZE)" not in inspect.getsource(
        VQC252StatevectorShotBackend._apply_cnot_batch
    )


def test_vqc252_batch_gates_reuse_precomputed_qubit_pairs() -> None:
    source = inspect.getsource(VQC252StatevectorShotBackend)

    assert "self._pair_indices" in source
    assert "state.index_select(-1, pair_indices)" in source


@pytest.mark.cuda
def test_vqc252_cnot_permutations_match_scalar_state_swaps() -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    backend = VQC252StatevectorShotBackend(
        root_seed=0,
        counter=QuantumShotCounter(shots_per_expectation=1),
        shots=1,
    )
    state = torch.arange(2 * 64, device="cuda", dtype=torch.float32).reshape(2, 64)
    for control, target in ((0, 1), (1, 0), (2, 5), (5, 2)):
        actual = state.clone()
        backend._apply_cnot_batch(actual, control, target)
        expected = state.clone()
        for index in range(64):
            if ((index >> control) & 1) and not ((index >> target) & 1):
                other = index | (1 << target)
                expected[:, index], expected[:, other] = (
                    state[:, other],
                    state[:, index],
                )
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)


def test_vqc252_flat_order_and_quantum_parameter_units() -> None:
    model = VQC252Model(root_seed=11)
    config = SimpleNamespace(
        use_case=UseCaseConfig(name="twomoons_vqc252", protocol_id="twomoons_vqc252_v3"),
        cat={"selector": {"unit": "quantum_parameter"}},
    )

    names = [name for name, _ in model.named_parameters()]
    geometry = _build_quantum_geometry(model, config)

    assert names == ["encoding_weight", "layer_angle"]
    assert tuple(model.encoding_weight.shape) == (6, 2)
    assert tuple(model.layer_angle.shape) == (20, 6, 2)
    assert geometry.total_coordinates == VQC252_PARAMETER_COUNT
    assert geometry.entries[0].name == "encoding_weight"
    assert geometry.entries[0].offset_start == 0
    assert geometry.entries[0].offset_end == 12
    assert geometry.entries[1].name == "layer_angle"
    assert geometry.entries[1].offset_start == 12
    assert geometry.entries[1].offset_end == 252
    assert len(geometry.units) == 252
    assert all(type(unit).__name__ == "_NaturalUnit" for unit in geometry.units)
    assert all(unit.coordinate_cost == 1 for unit in geometry.units)
    assert geometry.units[0].flat_indices == (0,)
    assert geometry.units[12].flat_indices == (12,)
    assert geometry.units[-1].flat_indices == (251,)


def test_vqc252_vine_window_order_is_allowlisted_only() -> None:
    model = VQC252Model(root_seed=12)
    config = SimpleNamespace(
        use_case=UseCaseConfig(name="quantum_vqc_vine_252", protocol_id="quantum_vqc_vine_252"),
        cat={"selector": {"unit": "vqc_vine_window"}},
    )

    geometry = _build_quantum_geometry(model, config)

    assert [unit.flat_indices[0] for unit in geometry.units] == list(VQC252_VINE_WINDOW_STARTS)
    assert geometry.units[-1].flat_indices == tuple(range(226, 252))


def test_quantum_vine_branch_uses_windows_without_vine_estimator_state() -> None:
    """The quantum-vine protocol owns parameter windows, not online vine state."""

    source = inspect.getsource(quantum_workload)
    assert "VineCopulaEstimator" not in source
    assert "vine_copula" not in source
    assert "vqc_vine_window" in source
    assert "config.use_case.protocol_id == \"quantum_vqc_vine_252\"" in source


def test_quantum_workload_exposes_spec_required_names() -> None:
    source = inspect.getsource(quantum_workload)

    assert quantum_workload._QuantumShotAccountant is QuantumShotCounter
    assert (
        quantum_workload.vqc252_sampled_bce_and_selected_parameter_shift
        is vqc252_sampled_bce_and_selected_parameter_shift
    )
    assert "_QuantumShotAccountant" not in quantum_workload.__all__
    assert "_quantum_parameter_units" not in quantum_workload.__all__
    assert "_AnalyticVQCCircuitBackend" not in quantum_workload.__all__
    assert "vqc252_sampled_bce_and_selected_parameter_shift" in quantum_workload.__all__
    assert "shot_counter = _QuantumShotAccountant(" in source
    assert "shot_counter = QuantumShotCounter(" not in source
    assert "class _QuantumShotAccountant" not in source
    assert quantum_workload.vqc252_sampled_bce_and_selected_parameter_shift.__module__ == (
        "experiments.workloads.quantum"
    )
    assert "def vqc252_sampled_bce_and_selected_parameter_shift" in source


def test_quantum_quality_contract_uses_accuracy_primary_and_bce_secondary() -> None:
    """Quantum evaluation keeps BCE as an accompanying metric while ratios use accuracy."""

    source = inspect.getsource(quantum_workload)
    assert '"validation_accuracy": correct / len(probabilities)' in source
    assert '"validation_bce": bce' in source
    assert 'accuracy = float(metrics["validation_accuracy"])' in source
    assert 'accuracy = float(metrics["validation_bce"])' not in source


def test_isolated_vqc252_basis_and_gate_operations_use_declared_lsb_order() -> None:
    model = VQC252Model(root_seed=13)
    with torch.no_grad():
        model.encoding_weight.zero_()
        model.layer_angle.zero_()
    counter = QuantumShotCounter(shots_per_expectation=32)
    backend = VQC252StatevectorShotBackend(root_seed=13, counter=counter, shots=32)

    backend._state.zero_()
    backend._state[0] = 1.0 + 0.0j
    backend._apply_ry(0, torch.tensor(math.pi, dtype=torch.float32, device="cuda"))
    probabilities = backend._state.abs().square()
    assert probabilities[1].item() == pytest.approx(1.0, abs=1e-6)

    backend._state.zero_()
    backend._state[0] = 1.0 + 0.0j
    backend._apply_ry(1, torch.tensor(math.pi, dtype=torch.float32, device="cuda"))
    probabilities = backend._state.abs().square()
    assert probabilities[2].item() == pytest.approx(1.0, abs=1e-6)
    assert probabilities.index_select(0, torch.arange(1, 64, 2, device="cuda")).sum().item() == pytest.approx(0.0, abs=1e-6)

    backend._state.zero_()
    backend._state[1] = 1.0 + 0.0j
    backend._apply_cnot(0, 1)
    assert backend._state.abs().square()[3].item() == pytest.approx(1.0, abs=1e-6)

    backend._state.zero_()
    backend._state[2] = 1.0 + 0.0j
    backend._apply_cnot(1, 0)
    assert backend._state.abs().square()[3].item() == pytest.approx(1.0, abs=1e-6)


def test_full_vqc252_circuit_readout_matches_independent_reference() -> None:
    model = VQC252Model(root_seed=13)
    counter = QuantumShotCounter(shots_per_expectation=32)
    backend = VQC252StatevectorShotBackend(root_seed=13, counter=counter, shots=32)
    inputs = torch.tensor([0.25, -0.5], dtype=torch.float32, device="cuda")

    observed = backend.probability(model, inputs).item()
    expected = _reference_full_vqc252_probability(
        inputs=(0.25, -0.5),
        encoding_weight=model.encoding_weight.detach().cpu().reshape(-1).tolist(),
        layer_angle=model.layer_angle.detach().cpu().reshape(-1).tolist(),
    )

    assert observed == pytest.approx(expected, abs=1e-5)


def test_vqc252_sampled_probability_leaves_statevector_detached() -> None:
    model = VQC252Model(root_seed=13)
    counter = QuantumShotCounter(shots_per_expectation=32)
    backend = VQC252StatevectorShotBackend(root_seed=13, counter=counter, shots=32)
    inputs = torch.tensor([0.25, -0.5], dtype=torch.float32, device="cuda")

    sampled = backend.sampled_probability(
        model,
        inputs,
        global_step=0,
        example_draw_id=0,
        purpose="base_loss",
    )

    assert 0.0 < sampled < 1.0
    assert all(parameter.dtype == torch.float32 and not parameter.is_complex() for parameter in model.parameters())
    assert backend._state.dtype == torch.complex64
    assert all(parameter.untyped_storage().data_ptr() != backend._state.untyped_storage().data_ptr()
               for parameter in model.parameters())
    assert backend._state.requires_grad is False
    assert backend._state.grad_fn is None


def test_vqc252_batch_loss_is_mean_sampled_binary_cross_entropy() -> None:
    probabilities = torch.tensor([0.25, 0.75], dtype=torch.float32, device="cuda")
    targets = torch.tensor([1.0, 0.0], dtype=torch.float32, device="cuda")

    loss = quantum_workload._sampled_bce(probabilities, targets)
    expected = -0.5 * (math.log(0.25) + math.log(0.25))

    assert loss.item() == pytest.approx(expected, abs=1e-6)


def test_vqc252_sampled_probability_repeated_calls_do_not_grow_cuda_allocation_materially() -> None:
    model = VQC252Model(root_seed=13)
    counter = QuantumShotCounter(shots_per_expectation=32)
    backend = VQC252StatevectorShotBackend(root_seed=13, counter=counter, shots=32)
    inputs = torch.tensor([0.25, -0.5], dtype=torch.float32, device="cuda")

    torch.cuda.synchronize()
    backend.sampled_probability(
        model,
        inputs,
        global_step=0,
        example_draw_id=0,
        purpose="base_loss",
    )
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    for draw_id in range(1, 9):
        backend.sampled_probability(
            model,
            inputs,
            global_step=0,
            example_draw_id=draw_id,
            purpose="base_loss",
        )
    torch.cuda.synchronize()
    after = torch.cuda.memory_allocated()

    assert backend._state.requires_grad is False
    assert backend._state.grad_fn is None
    assert after - before <= 4 * 1024 * 1024


def test_vqc252_batched_shifted_sampled_probabilities_match_scalar_calls() -> None:
    model = VQC252Model(root_seed=15)
    scalar_counter = QuantumShotCounter(shots_per_expectation=32)
    batch_counter = QuantumShotCounter(shots_per_expectation=32)
    scalar_backend = VQC252StatevectorShotBackend(root_seed=15, counter=scalar_counter, shots=32)
    batch_backend = VQC252StatevectorShotBackend(root_seed=15, counter=batch_counter, shots=32)
    inputs = torch.tensor([0.125, -0.375], dtype=torch.float32, device="cuda")
    slots = (1, VQC252_ENCODING_PARAMETERS + 1, VQC252_PARAMETER_COUNT)
    codes = (1, 2, 1)

    scalar = tuple(
        scalar_backend.sampled_probability(
            model,
            inputs,
            global_step=2,
            example_draw_id=9,
            purpose="gradient_acquisition",
            parameter_slot=slot,
            shift_code=code,
        )
        for slot, code in zip(slots, codes)
    )
    batched = batch_backend.sampled_shifted_probabilities(
        model,
        inputs,
        global_step=2,
        example_draw_id=9,
        purpose="gradient_acquisition",
        parameter_slots=slots,
        shift_codes=codes,
    )

    assert batched == scalar


@pytest.mark.cuda
def test_vqc252_batched_examples_match_scalar_calls_and_accounting() -> None:
    model = VQC252Model(root_seed=17)
    scalar_counter = QuantumShotCounter(shots_per_expectation=16)
    batch_counter = QuantumShotCounter(shots_per_expectation=16)
    scalar_backend = VQC252StatevectorShotBackend(root_seed=17, counter=scalar_counter, shots=16)
    batch_backend = VQC252StatevectorShotBackend(root_seed=17, counter=batch_counter, shots=16)
    inputs = torch.tensor(((0.125, -0.375), (-0.5, 0.75)), dtype=torch.float32, device="cuda")
    slots = (1, VQC252_PARAMETER_COUNT)
    codes = (1, 2)
    draw_ids = (9, 10)

    scalar = tuple(
        tuple(
            scalar_backend.sampled_shifted_probabilities(
                model,
                inputs[row],
                global_step=2,
                example_draw_id=draw_ids[row],
                purpose="gradient_acquisition",
                parameter_slots=slots,
                shift_codes=codes,
            )
        )
        for row in range(2)
    )
    batched = batch_backend.sampled_shifted_probabilities_batch(
        model,
        inputs,
        global_step=2,
        example_draw_ids=draw_ids,
        purpose="gradient_acquisition",
        parameter_slots=slots,
        shift_codes=codes,
    )

    assert batched == scalar
    scalar_summary = scalar_counter.summary()
    batch_summary = batch_counter.summary()
    assert batch_summary["quantum_gradient_acquisition_circuit_evaluations"] == scalar_summary[
        "quantum_gradient_acquisition_circuit_evaluations"
    ]
    assert batch_summary["quantum_probability_scalar_transfer_count"] == scalar_summary[
        "quantum_probability_scalar_transfer_count"
    ]


@pytest.mark.cuda
def test_vqc252_batched_exact_shifted_probabilities_match_scalar() -> None:
    """Batched parameter shifts preserve the scalar ±pi/2 gate-angle contract."""
    model = VQC252Model(root_seed=19)
    backend = VQC252StatevectorShotBackend(
        root_seed=19,
        counter=QuantumShotCounter(shots_per_expectation=16),
        shots=16,
    )
    inputs = torch.tensor(((0.125, -0.375), (-0.5, 0.75)), dtype=torch.float32, device="cuda")
    slots = (1, VQC252_PARAMETER_COUNT)
    codes = (1, 2)

    scalar = torch.stack(
        tuple(
            backend._shifted_probabilities(
                model,
                inputs[row],
                parameter_slots=slots,
                shift_codes=codes,
            )
            for row in range(int(inputs.shape[0]))
        )
    )
    batched = backend._shifted_probabilities_batch(
        model,
        inputs,
        parameter_slots=slots,
        shift_codes=codes,
    )

    torch.testing.assert_close(batched, scalar, rtol=1e-5, atol=1e-6)


def test_vqc252_sampled_probability_clips_shot_result_to_declared_bounds() -> None:
    source = inspect.getsource(VQC252StatevectorShotBackend.sampled_shifted_probabilities)
    assert "min(1.0 - 1.0e-6, max(1.0e-6, sampled_probability))" in source


def test_vqc252_batched_shifted_sampled_probabilities_match_scalar_accounting() -> None:
    model = VQC252Model(root_seed=16)
    scalar_counter = QuantumShotCounter(shots_per_expectation=8)
    batch_counter = QuantumShotCounter(shots_per_expectation=8)
    scalar_backend = VQC252StatevectorShotBackend(root_seed=16, counter=scalar_counter, shots=8)
    batch_backend = VQC252StatevectorShotBackend(root_seed=16, counter=batch_counter, shots=8)
    inputs = torch.tensor([-0.5, 0.75], dtype=torch.float32, device="cuda")
    slots = (2, 14, 252)
    codes = (2, 1, 2)

    for slot, code in zip(slots, codes):
        scalar_backend.sampled_probability(
            model,
            inputs,
            global_step=4,
            example_draw_id=11,
            purpose="gradient_acquisition",
            parameter_slot=slot,
            shift_code=code,
        )
    batch_backend.sampled_shifted_probabilities(
        model,
        inputs,
        global_step=4,
        example_draw_id=11,
        purpose="gradient_acquisition",
        parameter_slots=slots,
        shift_codes=codes,
    )

    scalar = scalar_counter.summary()
    batched = batch_counter.summary()
    assert batched["quantum_gradient_acquisition_circuit_evaluations"] == scalar[
        "quantum_gradient_acquisition_circuit_evaluations"
    ]
    assert batched["quantum_gradient_acquisition_shots"] == scalar[
        "quantum_gradient_acquisition_shots"
    ]
    assert batched["quantum_probability_scalar_transfer_count"] == scalar[
        "quantum_probability_scalar_transfer_count"
    ]
    assert batched["quantum_probability_scalar_transfer_bytes"] == scalar[
        "quantum_probability_scalar_transfer_bytes"
    ]
    assert batched["quantum_probability_pre_binomial_clamp_count"] == scalar[
        "quantum_probability_pre_binomial_clamp_count"
    ]
    assert batch_backend._state.requires_grad is False
    assert batch_backend._state.grad_fn is None
    assert batch_backend._batch_state.requires_grad is False
    assert batch_backend._batch_state.grad_fn is None


def _reference_full_vqc252_probability(
    *,
    inputs: tuple[float, float],
    encoding_weight: list[float],
    layer_angle: list[float],
) -> float:
    state = [0.0j for _ in range(64)]
    state[0] = 1.0 + 0.0j

    def apply_ry(qubit: int, angle: float) -> None:
        c = math.cos(angle * 0.5)
        s = math.sin(angle * 0.5)
        for zero_index in range(64):
            if (zero_index >> qubit) & 1:
                continue
            one_index = zero_index | (1 << qubit)
            a0 = state[zero_index]
            a1 = state[one_index]
            state[zero_index] = c * a0 - s * a1
            state[one_index] = s * a0 + c * a1

    def apply_rz(qubit: int, angle: float) -> None:
        phase0 = complex(math.cos(-0.5 * angle), math.sin(-0.5 * angle))
        phase1 = complex(math.cos(0.5 * angle), math.sin(0.5 * angle))
        for index in range(64):
            state[index] *= phase1 if ((index >> qubit) & 1) else phase0

    def apply_cnot(control: int, target: int) -> None:
        for index in range(64):
            if ((index >> control) & 1) and not ((index >> target) & 1):
                other = index | (1 << target)
                state[index], state[other] = state[other], state[index]

    for qubit in range(6):
        for feature in range(2):
            apply_ry(qubit, encoding_weight[qubit * 2 + feature] * inputs[feature])
    for layer in range(20):
        for qubit in range(6):
            offset = layer * 12 + qubit * 2
            apply_ry(qubit, layer_angle[offset])
            apply_rz(qubit, layer_angle[offset + 1])
        if layer % 2 == 0:
            for control in range(5):
                apply_cnot(control, control + 1)
        else:
            for control in range(5, 0, -1):
                apply_cnot(control, control - 1)
    return sum(abs(state[index]) ** 2 for index in range(1, 64, 2))


class _NoopRecorder:
    def begin_trajectory(self) -> None:
        """Accept the public training-loop trajectory boundary."""

    def end_trajectory(self, *, outcome: str) -> None:
        """Accept the public training-loop trajectory outcome."""

        del outcome

    def begin_step(self, step: int) -> None:
        del step

    def end_step(self, step: int, *, outcome: str) -> None:
        del step, outcome

    def begin_section(self, section: str, step: int) -> None:
        del section, step

    def end_section(self, section: str, step: int, *, outcome: str) -> None:
        del section, step, outcome

    def record_completed_work(self, *, step: int, examples: int, tokens: int) -> None:
        del step, examples, tokens

    def record_language_activity(self, workload: object, batch: object, *, selection: object, global_step: int) -> None:
        del workload, batch, selection, global_step

    def record_completed_cat_step(self, *, step: int, examples: int, step_flops_provider: object) -> None:
        del step, examples, step_flops_provider

    def abort_active_ranges(self) -> None:
        pass


class _DiagnosticMetricRecorder(_NoopRecorder):
    """Collect diagnostic metric rows emitted by direct step transactions."""

    def __init__(self) -> None:
        self.rows: list[dict[str, object]] = []

    def record_diagnostic_metric_row(self, row: dict[str, object]) -> None:
        """Store one metric row snapshot without mutating the caller row."""

        self.rows.append(dict(row))


def _shortened_vine_cat(config: object) -> object:
    """Return a short VQC vine CAT config for real quantum workload tests."""

    return replace(config.cat, warmup_steps=2)


def _select_with_quantum_unit_ids(runtime: object) -> None:
    """Attach selected quantum unit IDs to the runtime selector result."""

    select = runtime.select

    def select_with_unit_ids(step: int) -> object:
        """Return the runtime selection with explicit quantum unit diagnostics."""

        selection = select(step)
        diagnostics = SimpleNamespace(**vars(selection.diagnostics))
        diagnostics.aggregate_ids_selected = ("quantum_parameter:0",)
        diagnostics.selected_unit_ids = ("quantum_parameter:0",)
        diagnostics.unit_ids = tuple(
            f"quantum_parameter:{index}"
            for index in range(VQC252_PARAMETER_COUNT)
        )
        object.__setattr__(selection, "diagnostics", diagnostics)
        return selection

    runtime.select = select_with_unit_ids


class _PoisonHostRead:
    """Raise if selected device indices or counts are copied to the host."""

    def __getitem__(self, key: object) -> "_PoisonHostRead":
        """Reject slicing used by tensor host-copy paths."""

        del key
        raise AssertionError("selected device indices must not be copied to host")

    def detach(self) -> "_PoisonHostRead":
        """Reject detach used before tensor host-copy paths."""

        raise AssertionError("selected device counts must not be copied to host")


def test_vqc252_step_transaction_records_last_completed_step_after_success() -> None:
    config = load_and_validate_config(VQC_CONFIG)
    config = replace(
        config,
        data=replace(
            config.data,
            batch_size=1,
            eval_batch_size=1,
            subset=DataSubsetConfig(
                    train_examples=1,
                val_examples=1,
                selection="first_after_seeded_shuffle",
            ),
        ),
        training=replace(
            config.training,
            epochs=1,
            max_steps=1,
            validation_max_batches=1,
        ),
        cat=replace(config.cat, active_count=1, active_ratio=None, warmup_steps=2),
    )
    workload = build_quantum_workload(config)
    cat_step = workload.cat_step
    assert cat_step is not None
    batch = next(iter(workload.train_loader))

    cat_step.step(batch, global_step=0)
    metrics = workload.evaluator()
    summary = metrics["_quantum_shots_summary"]

    assert summary["workbook_gradient_acquisition_completed_steps"] == 1
    assert summary["checkpoints"][0]["completed_steps"] == 1
    assert summary["quantum_shot_segments"][0]["last_step"] == 0
    assert cat_step.report()["completed_global_step"] == 0
    assert int(cat_step._estimator.observation_count_device.item()) == 1


def test_vqc252_full_control_workload_builds_without_cat_runtime() -> None:
    config = load_and_validate_config(VQC_FULL_CONTROL_CONFIG)
    workload = build_quantum_workload(config)

    assert config.raw["CAT"] == {"enabled": False}
    assert config.cat is None
    assert config.control.kind == "full_exact"
    assert workload.cat_step is None
    assert workload.metadata["route_id"] == "twomoons_vqc252__full_exact"
    assert sum(parameter.numel() for parameter in workload.model.parameters()) == VQC252_PARAMETER_COUNT


def test_vqc120_full_control_workload_builds_without_cat_runtime() -> None:
    """The VQC120 baseline uses the declared one-parameter no-decay geometry."""

    config = load_and_validate_config(VQC120_BASELINE_CONFIG)
    workload = build_quantum_workload(config)

    assert config.cat is None
    assert config.control.kind == "baseline_torch"
    assert workload.cat_step is None
    assert workload.metadata["route_id"] == "synthetic_binary_vqc120__baseline_torch"
    assert sum(parameter.numel() for parameter in workload.model.parameters()) == VQC120_PARAMETER_COUNT


def test_vqc252_full_control_labels_only_the_initial_matched_segment() -> None:
    """The dense control labels its first ten completed updates without CAT warmup state."""

    config = load_and_validate_config(VQC_BASELINE_CONFIG)
    assert config.raw["CAT"] == {"enabled": False}
    assert "selector" not in config.raw["CAT"]
    assert "warmup_steps" not in config.raw["CAT"]

    config = replace(
        config,
        data=replace(
            config.data,
            batch_size=1,
            eval_batch_size=1,
            subset=DataSubsetConfig(
                train_examples=2,
                val_examples=1,
                selection="first_after_seeded_shuffle",
            ),
        ),
        training=replace(
            config.training,
            epochs=2,
            max_steps=2,
            validation_max_batches=1,
        ),
    )
    workload = build_quantum_workload(config)
    for step, batch in enumerate(itertools.islice(workload.train_loader, 2)):
        device_batch = workload.data_to_device(batch, step=step)
        prediction = workload.forward(None, device_batch, step=step)
        loss = workload.loss(prediction, device_batch, step=step)
        exact = workload.acquire_exact(None, loss, step=step)
        workload.prepare_optimizer_state(None, exact, None, step=step)
        workload.apply_update(None, exact, None, step=step)

    segments = workload.evaluator()["_quantum_shots_summary"]["quantum_shot_segments"]
    assert segments[0]["segment"] == "initial"
    assert segments[0]["first_step"] == 0
    assert segments[0]["last_step"] == 1
    assert segments[0]["step_count"] == 2


def test_vqc252_zero_and_lre_share_same_seed_active_schedule_bytes() -> None:
    """Estimator choice cannot alter a same-seed quantum active schedule."""

    zero = build_quantum_workload(load_and_validate_config(VQC_ZERO_PAPER_CONFIG))
    lre = build_quantum_workload(load_and_validate_config(VQC_PAPER_CONFIG))
    zero_schedule = zero.cat_step._cat_selection_schedule_host
    lre_schedule = lre.cat_step._cat_selection_schedule_host
    assert zero_schedule is not None
    assert lre_schedule is not None

    def schedule_bytes(schedule: tuple[tuple[int, ...], ...]) -> bytes:
        return b"".join(
            len(row).to_bytes(4, "little")
            + np.asarray(row, dtype=np.int64).tobytes()
            for row in schedule
        )

    assert schedule_bytes(zero_schedule) == schedule_bytes(lre_schedule)


def test_vqc252_all_active_schedule_is_ordered_full_domain_and_excludes_score_selectors() -> None:
    """The all-active VQC schedule is the full ordered domain and has no variance selector base."""

    config = load_and_validate_config(VQC_ALL_ACTIVE_PAPER_CONFIG)
    workload = build_quantum_workload(config)
    assert workload.cat_step is not None
    schedule = workload.cat_step._cat_selection_schedule_host
    assert schedule is not None
    expected = tuple(range(VQC252_PARAMETER_COUNT))
    assert len(schedule) == int(workload.metadata["planned_optimizer_steps"])
    assert all(row == expected for row in schedule)

    quantum_configs = Path("configs/paper-suite/quantum_vqc").rglob("experiment.toml")
    assert all(
        'name = "max_var"' not in path.read_text(encoding="utf-8")
        and 'name = "min_var"' not in path.read_text(encoding="utf-8")
        for path in quantum_configs
    )


def test_vqc252_paper_zero_max_steps_resolves_full_optimizer_horizon() -> None:
    """VQC252 paper configs keep max_steps=0 and plan 100 retained-batch epochs."""

    for path in (VQC_PAPER_CONFIG, VQC_VINE_PAPER_CONFIG):
        config = load_and_validate_config(path)
        workload = build_quantum_workload(config)

        assert config.training.max_steps == 0
        assert workload.metadata["planned_optimizer_steps"] == 2500


def test_vqc252_reference_training_contract_is_exact() -> None:
    config = load_and_validate_config(VQC_CONFIG)
    assert config.data is not None
    assert config.data.batch_size == 32
    assert config.training.epochs == 100
    assert config.optimizer.rule == "sgd"
    assert config.optimizer.learning_rate == 0.01
    assert config.optimizer.weight_decay == 0.0
    assert config.optimizer.grad_clip_norm == 0.0
    assert config.optimizer.grad_clip_scope == "none"
    assert config.optimizer.weight_decay_mode == "none"
    assert config.optimizer.weight_decay_scope == "none"
    assert config.optimizer.lr_schedule.kind == "constant"
    assert config.training.precision.policy == "fp32"


def test_twomoons_split_matches_raw_draw_order_and_fixed_validation_partition() -> None:
    """The VQC252 split is raw protocol data with one persisted 800/200 permutation."""

    root_seed = 13
    split = _build_twomoons_split(root_seed)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(derive_seed(root_seed, "vqc_data"))
    theta0 = torch.rand(500, generator=generator, dtype=torch.float32) * math.pi
    theta1 = torch.rand(500, generator=generator, dtype=torch.float32) * math.pi
    expected_inputs = torch.cat(
        (
            torch.stack((torch.cos(theta0), torch.sin(theta0)), dim=1),
            torch.stack((1.0 - torch.cos(theta1), 0.5 - torch.sin(theta1)), dim=1),
        ),
        dim=0,
    )
    expected_targets = torch.cat((torch.zeros(500), torch.ones(500))).to(dtype=torch.float32)
    expected_inputs = expected_inputs + torch.randn(
        expected_inputs.shape, generator=generator, dtype=torch.float32
    ) * 0.1
    expected_order = torch.randperm(1000, generator=generator)
    expected_inputs = expected_inputs.index_select(0, expected_order)
    expected_targets = expected_targets.index_select(0, expected_order)

    assert torch.equal(split.train_inputs, expected_inputs[:800])
    assert torch.equal(split.validation_inputs, expected_inputs[800:])
    assert torch.equal(split.train_targets, expected_targets[:800])
    assert torch.equal(split.validation_targets, expected_targets[800:])
    assert set(split.train_source_ids).isdisjoint(split.validation_source_ids)
    assert sorted((*split.train_source_ids, *split.validation_source_ids)) == list(range(1000))


def test_vqc252_positive_validation_batches_emit_validation_metrics() -> None:
    """VQC252 validation emits metric keys when validation batches are configured."""

    config = load_and_validate_config(VQC_CONFIG)
    workload = build_quantum_workload(config)
    metrics = workload.evaluator()

    assert config.training.validation_max_batches > 0
    assert "validation_accuracy" in metrics
    assert "validation_bce" in metrics


@pytest.mark.parametrize(
    ("quantum", "message"),
    (
        (
            {
                "backend": "statevector",
                "shots_per_expectation": 1000,
                "parameter_shift": True,
            },
            "vqc252_statevector_shots",
        ),
        (
            {
                "backend": "vqc252_statevector_shots",
                "shots_per_expectation": 999,
                "parameter_shift": True,
            },
            "shots_per_expectation=1000",
        ),
        (
            {
                "backend": "vqc252_statevector_shots",
                "shots_per_expectation": "1000",
                "parameter_shift": True,
            },
            "shots_per_expectation=1000",
        ),
        (
            {
                "backend": "vqc252_statevector_shots",
                "shots_per_expectation": 1000,
                "parameter_shift": False,
            },
            "parameter_shift=true",
        ),
    ),
)
def test_vqc252_workload_rejects_wrong_quantum_shot_abi_before_model_build(
    monkeypatch: pytest.MonkeyPatch,
    quantum: dict[str, object],
    message: str,
) -> None:
    loaded = load_and_validate_config(VQC_CONFIG)
    config = replace(loaded, quantum=replace(loaded.quantum, **quantum))

    def fail_model_build(*args: object, **kwargs: object) -> object:
        del args, kwargs
        raise AssertionError("model build must not run before quantum ABI rejection")

    monkeypatch.setattr(quantum_workload, "VQC252Model", fail_model_build)

    with pytest.raises(quantum_workload.CATConfigurationError, match=message):
        build_quantum_workload(config)


def test_vqc252_workload_accepts_ratio_only_active_budget_before_model_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = load_and_validate_config(VQC_CONFIG)
    cat = replace(config.cat, active_count=None, active_ratio=0.125)
    config = replace(config, cat=cat)

    def stop_after_validation(*args: object, **kwargs: object) -> object:
        del args, kwargs
        raise RuntimeError("validation accepted ratio-only budget")

    monkeypatch.setattr(quantum_workload, "VQC252Model", stop_after_validation)

    with pytest.raises(RuntimeError, match="validation accepted ratio-only budget"):
        build_quantum_workload(config)

    assert quantum_workload._configured_selected_count(config) == math.ceil(
        0.125 * VQC252_PARAMETER_COUNT
    )


def test_vqc252_workload_accepts_full_count_budget_before_model_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = load_and_validate_config(VQC_CONFIG)
    config = replace(
        config,
        cat=replace(config.cat, active_count=VQC252_PARAMETER_COUNT, active_ratio=None),
    )

    def stop_after_validation(*args: object, **kwargs: object) -> object:
        del args, kwargs
        raise RuntimeError("validation accepted full-count budget")

    monkeypatch.setattr(quantum_workload, "VQC252Model", stop_after_validation)

    with pytest.raises(RuntimeError, match="validation accepted full-count budget"):
        build_quantum_workload(config)

    assert quantum_workload._configured_selected_count(config) == VQC252_PARAMETER_COUNT


def test_vqc252_step_transaction_runtime_summary_exercises_selection_estimation_update_observation() -> None:
    config = load_and_validate_config(VQC_CONFIG)
    config = replace(
        config,
        data=replace(
            config.data,
            batch_size=1,
            eval_batch_size=1,
            subset=DataSubsetConfig(
                train_examples=3,
                val_examples=1,
                selection="first_after_seeded_shuffle",
            ),
        ),
        training=replace(
            config.training,
            epochs=1,
            max_steps=3,
            validation_max_batches=1,
        ),
        cat=replace(config.cat, active_count=1, active_ratio=None, warmup_steps=2),
    )
    workload = build_quantum_workload(config)
    cat_step = workload.cat_step
    assert cat_step is not None
    observation_before = int(cat_step._estimator.observation_count_device.item())

    batches = iter(workload.train_loader)
    cat_step.step(next(batches), global_step=0)
    cat_step.step(next(batches), global_step=1)
    result = cat_step.step(next(batches), global_step=2)

    observation_after = int(cat_step._estimator.observation_count_device.item())

    assert int(cat_step._last_selection.active_count.item()) > 0
    assert int(cat_step._last_selection.dormant_count.item()) > 0
    assert result.global_step == 2
    assert cat_step._last_estimate.semantics == "estimated"
    assert cat_step._last_estimate.values is not None
    assert observation_after > observation_before
    assert cat_step.report()["completed_global_step"] == 2


def test_vqc252_direct_compact_order_parity_zero_count_poison_suffix_and_none() -> None:
    """CAT VQC252 exact acquisition uses selected unit metadata, not device index copies."""

    model = SimpleNamespace(device=torch.device("cuda"))
    map_model = VQC252Model.__new__(VQC252Model)
    torch.nn.Module.__init__(map_model)
    map_model.encoding_weight = torch.nn.Parameter(torch.zeros((6, 2), dtype=torch.float32))
    map_model.layer_angle = torch.nn.Parameter(torch.zeros((20, 6, 2), dtype=torch.float32))
    config = SimpleNamespace(
        use_case=UseCaseConfig(
            name="quantum_vqc_vine_252",
            protocol_id="quantum_vqc_vine_252",
        ),
        cat={"selector": {"unit": "vqc_vine_window"}},
    )
    selection = SimpleNamespace(
        active_indices=_PoisonHostRead(),
        diagnostics=SimpleNamespace(
            active_count_device=_PoisonHostRead(),
            is_full_active=False,
            selected_unit_ids=("vqc_vine_window:0",),
            selected_unit_mask_device=_PoisonHostRead(),
            unit_ids=tuple(
                f"vqc_vine_window:{start}"
                for start in VQC252_VINE_WINDOW_STARTS
            ),
        ),
    )
    selected = _selection_for_quantum_helper(
        selection,
        geometry=_build_quantum_geometry(map_model, config),
        step=0,
    )
    exact = selected_parameter_shift_gradient(
        model,  # type: ignore[arg-type]
        _FakeBackend(),  # type: ignore[arg-type]
        VQC252Batch(
            inputs=torch.tensor([[2.0, 3.0]], dtype=torch.float32, device="cuda"),
            targets=torch.tensor([1.0], dtype=torch.float32, device="cuda"),
            example_draw_ids=(0,),
        ),
        torch.tensor([0.25], dtype=torch.float32, device="cuda"),
        selected,
        global_step=0,
    )

    assert selected == tuple(range(26))
    assert exact.is_cuda
    assert torch.count_nonzero(exact).item() == 26
    poisoned = quantum_workload._poison_dormant_quantum_source(exact, selected)
    active = torch.tensor(selected, dtype=torch.int64, device="cuda")
    dormant = torch.tensor(
        tuple(index for index in range(VQC252_PARAMETER_COUNT) if index not in selected),
        dtype=torch.int64,
        device="cuda",
    )

    assert bool(torch.isfinite(poisoned.index_select(0, active)).all().detach().cpu().item())
    assert not bool(torch.isfinite(poisoned.index_select(0, dormant)).any().detach().cpu().item())


def test_quantum_schedule_is_generated_in_cat_setup_and_workload_generators_are_retired() -> None:
    """Quantum schedule rows are private CAT setup state, with no workload generator bridge."""

    source = inspect.getsource(quantum_workload)
    assert "_selected_quantum_coordinates" in source
    assert "_cat_selection_schedule_host" not in source
    assert "_vqc120_selection_schedule" not in source
    assert "_vqc252_selection_schedule" not in source


def test_vqc252_vine_schedule_has_256_step_warmup_and_new_permutations() -> None:
    config = load_and_validate_config(VQC_VINE_PAPER_CONFIG)
    assert "schedule" not in config.cat.selector
    config = replace(
        config,
        cat=replace(config.cat, warmup_steps=256),
        training=replace(config.training, max_steps=276),
    )
    workload = build_quantum_workload(config)
    assert workload.cat_step is not None
    schedule = workload.cat_step._cat_selection_schedule_host
    assert schedule is not None
    full = tuple(range(VQC252_PARAMETER_COUNT))
    assert all(tuple(row) == full for row in schedule[:256])
    first_group = tuple(schedule[256:266])
    second_group = tuple(schedule[266:276])
    expected_windows = {
        tuple(range(start, min(start + 26, VQC252_PARAMETER_COUNT)))
        for start in VQC252_VINE_WINDOW_STARTS
    }
    assert set(first_group) == expected_windows
    assert set(second_group) == expected_windows
    assert first_group != second_group
    source = inspect.getsource(__import__("cat.step", fromlist=["_private_quantum_schedule"])._private_quantum_schedule)
    assert 'derive_seed(int(options.seed), "selector", *counters)' in source
    assert "group += 1" in source
    assert "estimator" not in source
    assert "variance" not in source


def test_vqc252_training_forward_uses_batched_base_probability_path() -> None:
    """Training and CAT-forward must share the batched statevector route."""

    source = inspect.getsource(quantum_workload.build_quantum_workload)
    assert source.count("_sample_unshifted_batch(") >= 2
    assert source.count("backend.sampled_probability(") == 0


def test_vqc252_validation_uses_one_unshifted_sample_without_parameter_shifts() -> None:
    source = inspect.getsource(quantum_workload._evaluate)
    config = load_and_validate_config(VQC_VINE_PAPER_CONFIG)
    assert "backend.sampled_probability" in source
    assert 'purpose="validation"' in source
    assert "selected_parameter_shift_gradient" not in source
    assert "for row, example_draw_id" in source
    assert config.quantum.shots_per_expectation == 1_000


def test_shot_seed_purpose_codes_and_private_binomial_streams_are_deterministic() -> None:
    model = VQC252Model(root_seed=14)
    first_counter = QuantumShotCounter(shots_per_expectation=32)
    second_counter = QuantumShotCounter(shots_per_expectation=32)
    first = VQC252StatevectorShotBackend(root_seed=14, counter=first_counter, shots=32)
    second = VQC252StatevectorShotBackend(root_seed=14, counter=second_counter, shots=32)
    inputs = torch.tensor([0.25, -0.5], dtype=torch.float32, device="cuda")

    first_probability = first.sampled_probability(
        model,
        inputs,
        global_step=3,
        example_draw_id=7,
        purpose="base_loss",
    )
    second_probability = second.sampled_probability(
        model,
        inputs,
        global_step=3,
        example_draw_id=7,
        purpose="base_loss",
    )

    assert first_probability == second_probability
    assert derive_seed(14, "vqc_shots", 3, 7, 0, 0, 0) != derive_seed(
        14,
        "vqc_shots",
        3,
        7,
        1,
        1,
        1,
    )
    summary = first_counter.summary()
    assert summary["quantum_base_loss_circuit_evaluations"] == 1
    assert summary["quantum_probability_scalar_transfer_count"] == 1
    assert summary["quantum_probability_scalar_transfer_bytes"] == 8


def test_vqc252_shot_seed_counters_are_non_negative_and_seed_is_63_bit() -> None:
    """Shot stream counters use the unsigned ABI and return the declared seed range."""

    for global_step in (0, 3, 255):
        for example_draw_id in (0, 7):
            for purpose_code in (0, 1, 2):
                for parameter_slot in (0, 1, VQC252_PARAMETER_COUNT):
                    for shift_code in (0, 1, 2):
                        seed = derive_seed(
                            14,
                            "vqc_shots",
                            global_step,
                            example_draw_id,
                            purpose_code,
                            parameter_slot,
                            shift_code,
                        )
                        assert 0 <= seed < 2**63


def test_vqc252_binomial_sampling_matches_private_seeded_pcg64_oracle() -> None:
    """One shot call uses the declared 63-bit seed and one local NumPy generator."""

    model = VQC252Model(root_seed=14)
    counter = QuantumShotCounter(shots_per_expectation=32)
    backend = VQC252StatevectorShotBackend(root_seed=14, counter=counter, shots=32)
    inputs = torch.tensor([0.25, -0.5], dtype=torch.float32, device="cuda")
    backend._shifted_probabilities = lambda *args, **kwargs: torch.tensor([0.5], device="cuda")

    actual = backend.sampled_probability(
        model,
        inputs,
        global_step=3,
        example_draw_id=7,
        purpose="base_loss",
    )
    seed = derive_seed(14, "vqc_shots", 3, 7, 0, 0, 0)
    expected = np.random.Generator(np.random.PCG64(seed)).binomial(32, 0.5) / 32
    assert actual == expected


class _FakeBackend:
    def __init__(self) -> None:
        self.counter = QuantumShotCounter(shots_per_expectation=1_000)
        self.calls: list[tuple[int, int]] = []
        self.batch_calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def sampled_probability(self, *args, **kwargs) -> float:
        del args
        self.calls.append((kwargs["parameter_slot"], kwargs["shift_code"]))
        if kwargs["shift_code"] == 1:
            return 0.10
        if kwargs["shift_code"] == 2:
            return 0.50
        return 0.25

    def sampled_shifted_probabilities(self, *args, **kwargs) -> tuple[float, ...]:
        del args
        slots = tuple(int(value) for value in kwargs["parameter_slots"])
        codes = tuple(int(value) for value in kwargs["shift_codes"])
        self.batch_calls.append((slots, codes))
        return tuple(0.10 if code == 1 else 0.50 for code in codes)

    def sampled_shifted_probabilities_batch(self, *args, **kwargs) -> tuple[tuple[float, ...], ...]:
        del args
        slots = tuple(int(value) for value in kwargs["parameter_slots"])
        codes = tuple(int(value) for value in kwargs["shift_codes"])
        self.batch_calls.append((slots, codes))
        return tuple(
            tuple(0.10 if code == 1 else 0.50 for code in codes)
            for _ in kwargs["example_draw_ids"]
        )


def test_selected_parameter_shift_uses_batch_and_preserves_encoding_chain_factor() -> None:
    backend = _FakeBackend()
    model = SimpleNamespace(device=torch.device("cuda"))
    batch = VQC252Batch(
        inputs=torch.tensor([[2.0, 3.0]], dtype=torch.float32, device="cuda"),
        targets=torch.tensor([1.0], dtype=torch.float32, device="cuda"),
        example_draw_ids=(0,),
    )
    base_probabilities = torch.tensor([0.25], dtype=torch.float32, device="cuda")

    gradient = selected_parameter_shift_gradient(
        model,  # type: ignore[arg-type]
        backend,  # type: ignore[arg-type]
        batch,
        base_probabilities,
        (0,),
        global_step=0,
    )

    assert gradient[0].item() == pytest.approx(-1.6, abs=1e-6)
    assert backend.calls == []
    assert backend.batch_calls == [((1, 1), (1, 2))]
    assert backend.counter.summary()["workbook_gradient_acquisition_shots"] == 2_000


def test_vqc252_parameter_shift_uses_both_gate_angle_offsets() -> None:
    source = inspect.getsource(VQC252StatevectorShotBackend.probability)
    assert "sign * (math.pi / 2.0)" in source
    assert "angle = angle + sign * (math.pi / 2.0)" in source


def test_selected_parameter_shift_averages_each_example_and_parameter_derivative() -> None:
    class TwoExampleBackend:
        def __init__(self) -> None:
            self.counter = QuantumShotCounter(shots_per_expectation=1_000)

        def sampled_shifted_probabilities(self, *args, **kwargs) -> tuple[float, ...]:
            del args
            offset = 0.0 if kwargs["example_draw_id"] == 0 else 0.1
            return (0.10 + offset, 0.50 + offset)

        def sampled_shifted_probabilities_batch(self, *args, **kwargs) -> tuple[tuple[float, ...], ...]:
            del args
            return tuple(
                ((0.10 + (0.0 if draw_id == 0 else 0.1)), (0.50 + (0.0 if draw_id == 0 else 0.1)))
                for draw_id in kwargs["example_draw_ids"]
            )

    backend = TwoExampleBackend()
    model = SimpleNamespace(device=torch.device("cuda"))
    batch = VQC252Batch(
        inputs=torch.tensor([[2.0, 3.0], [2.0, 3.0]], dtype=torch.float32, device="cuda"),
        targets=torch.tensor([1.0, 1.0], dtype=torch.float32, device="cuda"),
        example_draw_ids=(0, 1),
    )
    gradient = selected_parameter_shift_gradient(
        model,  # type: ignore[arg-type]
        backend,  # type: ignore[arg-type]
        batch,
        torch.tensor([0.25, 0.25], dtype=torch.float32, device="cuda"),
        (12,),
        global_step=0,
    )

    assert gradient[12].item() == pytest.approx(-0.8, abs=1e-6)


def test_selected_parameter_shift_uses_explicit_probability_derivative_formula() -> None:
    source = inspect.getsource(selected_parameter_shift_gradient)
    assert "0.5 * (shifted[offset + 1] - shifted[offset])" in source
    assert "inputs.index_select(0, encoding_features)" in source
    assert "autograd" not in source.lower()
    assert "cosine" not in source.lower()


def test_quantum_selection_and_gradient_sources_do_not_copy_step_metadata_to_host() -> None:
    """Guard the resolver and VQC252 gradient sources against host scalar reads."""

    guarded_sources = (
        inspect.getsource(_selected_index_tuple),
        inspect.getsource(_selection_for_quantum_helper),
        inspect.getsource(selected_parameter_shift_gradient),
    )

    for source in guarded_sources:
        assert ".detach().cpu().item()" not in source
        assert ".cpu().item()" not in source
        assert ".detach().cpu().tolist()" not in source
        assert ".cpu().tolist()" not in source


def test_synthetic_binary_vqc120_workload_marks_flops_not_applicable() -> None:
    """VQC120 declares shots as its direct resource and no training FLOP claim."""
    config = load_and_validate_config(SYNTHETIC_BINARY_VQC120_CONFIG)
    workload = build_quantum_workload(config)

    assert workload.metadata["flops_applicable"] is False


def test_synthetic_binary_vqc120_rejects_empty_sparse_budget_before_model_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = load_and_validate_config(SYNTHETIC_BINARY_VQC120_CONFIG)
    config = replace(config, cat=replace(config.cat, active_count=0, active_ratio=0.0))

    def fail_model_build(*args: object, **kwargs: object) -> object:
        del args, kwargs
        raise AssertionError("model build must not run before sparse-budget validation")

    monkeypatch.setattr(quantum_workload, "VQC120Model", fail_model_build)

    with pytest.raises(quantum_workload.CATConfigurationError, match="VQC120 requires a valid quantum parameter selection"):
        build_quantum_workload(config)


def test_quantum_workload_result_path_uses_stem_digest_child(
    repository_root: Path,
) -> None:
    """Direct quantum workload result paths use the shared child-name contract."""

    config = load_and_validate_config(NON_GAUSSIAN_VQC_VINE_CONFIG)
    digest = sha256_bytes(serialize_resolved_toml_utf8(config.raw))
    path = result_path(
        repository_root / "temp" / "tests" / "vqc252_workload_path",
        source_config=NON_GAUSSIAN_VQC_VINE_CONFIG,
        resolved_toml_sha256=digest,
    )

    assert path.name == f"experiment__{digest[:16]}"


def test_cat_enabled_shortened_vqc252_run_writes_runtime_lifecycle_and_real_quantum_shots(
    repository_root: Path,
) -> None:
    output_root = (
        repository_root
        / "temp"
        / "tests"
        / "vqc252_workload_tests"
        / f"r_{uuid4().hex[:8]}"
    )
    output_root.mkdir(parents=True, exist_ok=True)
    config = load_and_validate_config(VQC_VINE_GAUSSIAN_PAPER_CONFIG)
    config = replace(
        config,
        cat=_shortened_vine_cat(config),
        data=replace(
            config.data,
            batch_size=1,
            eval_batch_size=1,
            subset=DataSubsetConfig(
                train_examples=3,
                val_examples=1,
                selection="first_after_seeded_shuffle",
            ),
        ),
        training=replace(config.training, max_steps=3, validation_max_batches=1),
    )
    config.raw["CAT"]["warmup_steps"] = 2
    expected_shots = int(config.quantum.shots_per_expectation)
    resolved = serialize_resolved_toml_utf8(config.raw)
    digest = sha256_bytes(resolved)
    destination = result_path(
        output_root,
        source_config=VQC_VINE_GAUSSIAN_PAPER_CONFIG,
        resolved_toml_sha256=digest,
    )
    assert destination.name == "experiment__" + digest[:16]

    reserve_result_directory(destination)
    write_atomic(destination / "resolved.toml", resolved)
    status = initial_ordinary_status(
    )
    metadata = OrdinaryTerminalMetadata(
        status=status,
        seed=config.experiment.seed,
        device=config.experiment.device,
        provenance={
            "format_version": "cat_provenance_v1",
            "source_config": VQC_VINE_GAUSSIAN_PAPER_CONFIG.as_posix(),
            "resolved_toml_sha256": digest,
            "execution_identity": {
                "cuda": torch.cuda.get_device_name(),
                "pytest": "P005I-C11",
            },
        },
    )

    def recorder_factory(workload: Any) -> UnifiedMeasurements:
        return UnifiedMeasurements(
            destination,
            event_capacity=int(config.training.max_steps),
            config=config,
            workload=workload,
        )

    workload = build_quantum_workload(config, recorder_factory=recorder_factory)
    recorder = workload.cat_step._recorder
    assert recorder is not None
    recorder.workload = workload
    run_training(
        workload=workload,
            batches=itertools.islice(workload.train_loader, int(config.training.max_steps)),
        recorder=recorder,
        cat_step=workload.cat_step,
        terminal_metadata=metadata,
            planned_steps=int(config.training.max_steps),
    )

    required = {
        *ordinary_required_artifacts(),
        "shots/summary.json",
        "provenance.json",
    }
    assert required <= {
        path.relative_to(destination).as_posix()
        for path in destination.rglob("*")
        if path.is_file()
    }
    status = load_ordinary_status(destination)
    summary = json.loads((destination / "summary.json").read_text(encoding="utf-8"))
    shots = json.loads((destination / "shots" / "summary.json").read_text(encoding="utf-8"))
    steps = [
        json.loads(line)
        for line in (destination / "steps.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    metrics = [
        json.loads(line)
        for line in (destination / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    final_metric = metrics[-1]

    assert status.state == "completed"
    assert summary["trajectory_kind"] == "ordinary_training"
    assert summary["checks"]["quality"]["state"] == "ok"
    assert summary["checks"]["resources"]["state"] == "ok"
    assert summary["flops"]["flops_applicable"] is False
    assert summary["flops"]["training_flops"] is None
    assert summary["checks"]["flops"]["state"] == "not_applicable"
    assert all(
        "cumulative_training_flops_at_checkpoint" not in row
        for row in metrics
    )
    assert not (destination / "timing").exists()
    assert not (destination / "cat_runtime").exists()
    assert summary["completed_training_steps"] == 3
    warmup_rows = [row for row in steps if row["cat_warmup_step"] is True]
    sparse_rows = [
        row
        for row in steps
        if row["cat_warmup_step"] is False
        and int(row["realised_active_coordinate_count"]) < VQC252_PARAMETER_COUNT
        and int(row["realised_dormant_coordinate_count"]) > 0
    ]
    assert len(steps) == 3
    assert steps[-1]["global_step"] == 2
    assert len(warmup_rows) == 2
    assert all(int(row["realised_active_coordinate_count"]) == VQC252_PARAMETER_COUNT for row in warmup_rows)
    assert all(int(row["realised_dormant_coordinate_count"]) == 0 for row in warmup_rows)
    assert len(sparse_rows) >= 1
    assert workload.cat_step is not None
    assert int(workload.cat_step._estimator.fatal_estimator_status.item()) == 0
    assert int(workload.cat_step._estimator.observation_count_device.item()) >= 3
    assert shots["shots_per_expectation"] == expected_shots
    assert shots["workbook_gradient_acquisition_completed_steps"] == 3
    assert shots["workbook_gradient_acquisition_selected_count"] >= VQC252_PARAMETER_COUNT * 2
    assert shots["workbook_shifted_evaluations"] == (
        2 * shots["workbook_gradient_acquisition_selected_count"]
    )
    assert shots["workbook_gradient_acquisition_shots"] == (
        shots["workbook_shifted_evaluations"] * expected_shots
    )
    assert shots["quantum_gradient_acquisition_circuit_evaluations"] == (
        2 * 1 * VQC252_PARAMETER_COUNT * 2 + 2 * 1 * 26
    )
    assert shots["quantum_base_loss_circuit_evaluations"] == 3
    assert shots["quantum_base_loss_shots"] == 3 * expected_shots
    assert shots["quantum_gradient_acquisition_shots"] == 1_060 * expected_shots
    assert shots["quantum_total_shots"] == shots["quantum_total_circuit_evaluations"] * expected_shots
    assert shots["quantum_probability_scalar_transfer_count"] == shots["quantum_total_circuit_evaluations"]
    assert shots["quantum_probability_scalar_transfer_bytes"] == (
        8 * shots["quantum_probability_scalar_transfer_count"]
    )
    assert shots["shot_reconciliation_passed"] is True
    assert shots["workbook_gradient_reconciliation_passed"] is True
    assert shots["component_sum_reconciles"] is True
    assert shots["quantum_shot_segments"] == [
        {
            "segment": "cat_warmup",
            "first_step": 0,
            "last_step": 1,
            "step_count": 2,
            "selected_count": VQC252_PARAMETER_COUNT,
            "shifted_evaluations_per_step": 2 * VQC252_PARAMETER_COUNT,
            "gradient_acquisition_shots_per_step": 2 * VQC252_PARAMETER_COUNT * expected_shots,
            "cumulative_gradient_acquisition_shots_at_segment_end": (
                4 * VQC252_PARAMETER_COUNT * expected_shots
            ),
        },
        {
            "segment": "sparse",
            "first_step": 2,
            "last_step": 2,
            "step_count": 1,
            "selected_count": 26,
            "shifted_evaluations_per_step": 52,
            "gradient_acquisition_shots_per_step": 52_000,
            "cumulative_gradient_acquisition_shots_at_segment_end": (
                shots["workbook_gradient_acquisition_shots"]
            ),
        },
    ]
    assert shots["checkpoints"][0]["completed_steps"] == 3
    assert final_metric["resolved_toml_sha256"] == digest
    assert "val_acc_per_workbook_gradient_shot" not in final_metric
    assert "val_acc_per_physical_total_shot" not in final_metric


def test_cat_enabled_shortened_vqc252_vine_run_writes_epoch_shot_checkpoints(
    repository_root: Path,
) -> None:
    """VQC252 vine writes post-warmup epoch metric rows joined to shot checkpoints."""

    output_root = (
        repository_root
        / "temp"
        / "tests"
        / "vqc252_vine_checkpoint_tests"
        / f"r_{uuid4().hex[:8]}"
    )
    output_root.mkdir(parents=True, exist_ok=True)
    config = load_and_validate_config(VQC_VINE_GAUSSIAN_PAPER_CONFIG)
    config = replace(
        config,
        cat=_shortened_vine_cat(config),
        data=replace(
            config.data,
            batch_size=1,
            eval_batch_size=1,
            subset=DataSubsetConfig(
                train_examples=1,
                val_examples=1,
                selection="first_after_seeded_shuffle",
            ),
        ),
        training=replace(config.training, max_steps=4, validation_max_batches=1),
    )
    config.raw["CAT"]["warmup_steps"] = 2
    expected_shots = int(config.quantum.shots_per_expectation)
    resolved = serialize_resolved_toml_utf8(config.raw)
    digest = sha256_bytes(resolved)
    destination = result_path(
        output_root,
        source_config=VQC_VINE_GAUSSIAN_PAPER_CONFIG,
        resolved_toml_sha256=digest,
    )
    reserve_result_directory(destination)
    write_atomic(destination / "resolved.toml", resolved)
    status = initial_ordinary_status(
    )
    metadata = OrdinaryTerminalMetadata(
        status=status,
        seed=config.experiment.seed,
        device=config.experiment.device,
        provenance={
            "format_version": "cat_provenance_v1",
            "source_config": VQC_VINE_GAUSSIAN_PAPER_CONFIG.as_posix(),
            "resolved_toml_sha256": digest,
            "execution_identity": {
                "cuda": torch.cuda.get_device_name(),
                "pytest": "WS012__P002",
            },
        },
    )

    def recorder_factory(workload: Any) -> UnifiedMeasurements:
        return UnifiedMeasurements(
            destination,
            event_capacity=int(config.training.max_steps),
            config=config,
            workload=workload,
        )

    workload = build_quantum_workload(config, recorder_factory=recorder_factory)
    recorder = workload.cat_step._recorder
    assert recorder is not None
    recorder.workload = workload
    run_training(
        workload=workload,
        batches=itertools.chain.from_iterable(iter(workload.train_loader) for _ in range(4)),
        recorder=recorder,
        cat_step=workload.cat_step,
        terminal_metadata=metadata,
            planned_steps=int(config.training.max_steps),
    )

    metrics = [
        json.loads(line)
        for line in (destination / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    shots = json.loads((destination / "shots" / "summary.json").read_text(encoding="utf-8"))
    checkpoint_rows = [
        row
        for row in metrics
        if str(row.get("checkpoint_id", "")).startswith("epoch_")
    ]
    shot_by_id = {
        row["checkpoint_id"]: row
        for row in shots["checkpoints"]
        if str(row["checkpoint_id"]).startswith("epoch_")
    }

    assert [row["checkpoint_id"] for row in checkpoint_rows] == ["epoch_3", "epoch_4"]
    assert set(shot_by_id) == {"epoch_3", "epoch_4"}
    for row in checkpoint_rows:
        shot_row = shot_by_id[row["checkpoint_id"]]
        assert row["completed_global_step"] == shot_row["completed_steps"]
        assert row["validation_accuracy"] >= 0.0
        assert row["validation_bce"] >= 0.0
        assert row["workbook_cumulative_gradient_acquisition_shots"] == shot_row[
            "workbook_cumulative_gradient_acquisition_shots"
        ]
        assert row["quantum_total_shots"] == shot_row["quantum_total_shots"]
        assert row["quantum_total_circuit_evaluations"] == shot_row[
            "quantum_total_circuit_evaluations"
        ]
        assert "val_acc_per_workbook_gradient_shot" not in row
        assert "val_acc_per_physical_total_shot" not in row
    assert all(
        row["quantum_total_shots"]
        == row["quantum_total_circuit_evaluations"] * expected_shots
        for row in shot_by_id.values()
    )


def test_vqc252_shot_segments_extend_after_intermediate_epoch_checkpoint() -> None:
    """Final VQC252 segment evidence covers steps after an epoch checkpoint."""

    config = load_and_validate_config(VQC_VINE_GAUSSIAN_PAPER_CONFIG)
    config = replace(
        config,
        cat=_shortened_vine_cat(config),
        data=replace(
            config.data,
            batch_size=1,
            eval_batch_size=1,
            subset=DataSubsetConfig(
                train_examples=1,
                val_examples=1,
                selection="first_after_seeded_shuffle",
            ),
        ),
        training=replace(config.training, max_steps=4, validation_max_batches=1),
    )
    recorder = _DiagnosticMetricRecorder()
    workload = build_quantum_workload(
        config,
        recorder_factory=lambda _model: recorder,
    )
    run_training(
        workload=workload,
        batches=itertools.chain.from_iterable(iter(workload.train_loader) for _ in range(4)),
        recorder=recorder,
        cat_step=workload.cat_step,
        planned_steps=4,
    )

    first_checkpoint = dict(recorder.rows[0])
    metrics = workload.evaluator()
    shots = metrics["_quantum_shots_summary"]
    epoch_checkpoints = [
        row
        for row in shots["checkpoints"]
        if str(row["checkpoint_id"]).startswith("epoch_")
    ]

    assert first_checkpoint["checkpoint_id"] == "epoch_3"
    assert first_checkpoint["completed_global_step"] == 3
    assert epoch_checkpoints[0]["completed_steps"] == 3
    assert epoch_checkpoints[0]["workbook_cumulative_gradient_acquisition_shots"] == (
        first_checkpoint["workbook_cumulative_gradient_acquisition_shots"]
    )
    assert shots["quantum_shot_segments"][-1]["segment"] == "sparse"
    assert shots["quantum_shot_segments"][-1]["last_step"] == 3
    assert shots["quantum_shot_segments"][-1][
        "cumulative_gradient_acquisition_shots_at_segment_end"
    ] == shots["workbook_gradient_acquisition_shots"]


def test_quantum_geometry_has_no_discarded_digest_work() -> None:
    """Quantum geometry builders must not compute an identity digest they discard."""
    import inspect as inspect_module
    from experiments.workloads import quantum

    assert "_digest" not in inspect_module.getsource(quantum._build_quantum_geometry)
    assert "_digest" not in inspect_module.getsource(quantum._build_vqc120_geometry)


def test_shortened_vqc252_config_path_runs_real_training_and_writes_quantum_shots(
    repository_root: Path,
) -> None:
    test_cat_enabled_shortened_vqc252_run_writes_runtime_lifecycle_and_real_quantum_shots(
        repository_root
    )
