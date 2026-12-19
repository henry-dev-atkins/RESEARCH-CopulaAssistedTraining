"""Exact synthetic-binary six-qubit VQC120 data, shots, and gradients."""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np
import torch
from torch import nn

from cat.common import CATConfigurationError, derive_seed
ShotPurpose = Literal["base_loss", "gradient_acquisition", "validation"]

VQC120_QUBITS = 6
VQC120_LAYERS = 10
VQC120_PARAMETER_COUNT = 120
VQC120_STATE_SIZE = 64
VQC120_SHOTS = 1_000
VQC120_TRAIN_ROWS = 800
VQC120_VALIDATION_ROWS = 200
VQC120_TOTAL_ROWS = 1_000
VQC120_PROBABILITY_MASS_TOLERANCE = 1.0e-6
VQC120_PROBABILITY_NEGATIVE_TOLERANCE = 1.0e-10


@dataclass(frozen=True)
class VQC120Split:
    """Immutable generated split plus the required provenance evidence."""

    train_inputs: torch.Tensor
    train_targets: torch.Tensor
    validation_inputs: torch.Tensor
    validation_targets: torch.Tensor
    train_source_ids: tuple[int, ...]
    validation_source_ids: tuple[int, ...]
    train_min: tuple[float, float]
    train_max: tuple[float, float]
    permutation: tuple[int, ...]
    permutation_sha256: str
    train_transformed_sha256: str
    validation_transformed_sha256: str


@dataclass(frozen=True)
class VQC120Batch:
    """One VQC120 batch with stable source-example identities."""

    inputs: torch.Tensor
    targets: torch.Tensor
    stable_example_ids: tuple[int, ...]


def build_vqc120_split(root_seed: int) -> VQC120Split:
    """Generate the exact PCG64 two-Gaussian split and train-only scaling."""

    data_rng = np.random.Generator(
        np.random.PCG64(derive_seed(int(root_seed), "vqc_data", 120, 0))
    )
    class0 = data_rng.standard_normal((500, 2))
    class0 += np.asarray((-1.0, -1.0), dtype=np.float64)
    class1 = data_rng.standard_normal((500, 2))
    class1 += np.asarray((1.0, 1.0), dtype=np.float64)
    inputs = np.concatenate((class0, class1), axis=0)
    targets = np.concatenate(
        (np.zeros(500, dtype=np.float64), np.ones(500, dtype=np.float64)), axis=0
    )
    split_rng = np.random.Generator(
        np.random.PCG64(derive_seed(int(root_seed), "vqc_data", 120, 1))
    )
    permutation = np.asarray(split_rng.permutation(VQC120_TOTAL_ROWS), dtype=np.int64)
    train_ids = permutation[:VQC120_TRAIN_ROWS]
    validation_ids = permutation[VQC120_TRAIN_ROWS:]
    train_raw = np.ascontiguousarray(inputs[train_ids], dtype=np.float64)
    validation_raw = np.ascontiguousarray(inputs[validation_ids], dtype=np.float64)
    train_min = train_raw.min(axis=0)
    train_max = train_raw.max(axis=0)
    span = train_max - train_min
    train_scaled = _scale_with_train_extrema(train_raw, train_min, span)
    validation_scaled = _scale_with_train_extrema(validation_raw, train_min, span)
    return VQC120Split(
        train_inputs=torch.from_numpy(train_scaled.astype(np.float32, copy=True)),
        train_targets=torch.from_numpy(targets[train_ids].astype(np.float32, copy=True)),
        validation_inputs=torch.from_numpy(validation_scaled.astype(np.float32, copy=True)),
        validation_targets=torch.from_numpy(
            targets[validation_ids].astype(np.float32, copy=True)
        ),
        train_source_ids=tuple(int(value) for value in train_ids.tolist()),
        validation_source_ids=tuple(int(value) for value in validation_ids.tolist()),
        train_min=tuple(float(value) for value in train_min),
        train_max=tuple(float(value) for value in train_max),
        permutation=tuple(int(value) for value in permutation.tolist()),
        permutation_sha256=_sha256_array(permutation, "<u4"),
        train_transformed_sha256=_sha256_array(train_scaled, "<f8"),
        validation_transformed_sha256=_sha256_array(validation_scaled, "<f8"),
    )


def initial_vqc120_parameters(root_seed: int) -> np.ndarray:
    """Draw ``w[10,6,2]`` once in FP64 and cast exactly once to FP32."""

    rng = np.random.Generator(
        np.random.PCG64(derive_seed(int(root_seed), "vqc_initialisation", 120))
    )
    return rng.uniform(-math.pi, math.pi, size=(10, 6, 2)).astype(np.float32)


def vqc120_seed128(
    root_seed: int,
    *,
    phase_code: int,
    checkpoint_or_step: int,
    stable_example_id: int,
    eval_kind: int,
    parameter_id: int,
    sign_code: int,
) -> int:
    """Return the exact 128-bit PCG64 seed from the closed shot ABI."""

    child = derive_seed(
        int(root_seed),
        "vqc_shots",
        120,
        int(phase_code),
        int(checkpoint_or_step),
        int(stable_example_id),
        int(eval_kind),
        int(parameter_id),
        int(sign_code),
    )
    return int.from_bytes(hashlib.sha256(struct.pack("<Q", child)).digest()[:16], "little")


def sample_vqc120_outcomes(
    probabilities: np.ndarray | Sequence[float],
    *,
    seed128: int,
    shots: int = VQC120_SHOTS,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw ordered categorical outcomes and return their 64-bin count vector."""

    values = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if values.shape != (VQC120_STATE_SIZE,) or not np.isfinite(values).all():
        raise CATConfigurationError("VQC120 probabilities must be 64 finite FP64 values")
    total = float(values.sum())
    if total <= 0.0:
        raise CATConfigurationError("VQC120 probability vector has non-positive mass")
    if abs(total - 1.0) > VQC120_PROBABILITY_MASS_TOLERANCE:
        raise CATConfigurationError("VQC120 probability vector does not have unit mass")
    if float(values.min()) < -VQC120_PROBABILITY_NEGATIVE_TOLERANCE:
        raise CATConfigurationError("VQC120 probability vector contains negative mass")
    values = np.clip(values, 0.0, None)
    values /= values.sum()
    rng = np.random.Generator(np.random.PCG64(int(seed128)))
    outcomes = np.asarray(
        rng.choice(VQC120_STATE_SIZE, size=int(shots), replace=True, p=values),
        dtype=np.uint8,
    )
    counts = np.bincount(outcomes, minlength=VQC120_STATE_SIZE).astype(np.uint32)
    return outcomes, counts


def z_expectations_from_counts(counts: np.ndarray | Sequence[int]) -> np.ndarray:
    """Estimate all six Z expectations from one shared outcome-count vector."""

    values = np.asarray(counts, dtype=np.int64).reshape(-1)
    if values.shape != (VQC120_STATE_SIZE,) or np.any(values < 0):
        raise CATConfigurationError("VQC120 outcome counts must be 64 non-negative integers")
    shots = int(values.sum())
    if shots <= 0:
        raise CATConfigurationError("VQC120 outcome counts are empty")
    basis = np.arange(VQC120_STATE_SIZE, dtype=np.uint8)
    output = np.empty(VQC120_QUBITS, dtype=np.float64)
    for qubit in range(VQC120_QUBITS):
        signs = 1.0 - 2.0 * ((basis >> qubit) & 1).astype(np.float64)
        output[qubit] = float(np.dot(values.astype(np.float64), signs) / shots)
    return output


class VQC120Model(nn.Module):
    """Six-qubit, ten-layer model whose only trainable tensor is ``w``."""

    def __init__(self, *, root_seed: int, device: str | torch.device = "cuda") -> None:
        """Initialise the VQC120Model from the supplied arguments."""
        super().__init__()
        device_value = torch.device(device)
        if device_value.type != "cuda" or not torch.cuda.is_available():
            raise CATConfigurationError("VQC120Model requires CUDA; CPU fallback is unsupported")
        parameters = torch.from_numpy(initial_vqc120_parameters(root_seed)).to(device_value)
        self.w = nn.Parameter(parameters)
        self.device = device_value

    def flat_parameters(self) -> torch.Tensor:
        """Return the flat parameters result for the supplied inputs."""
        return self.w.reshape(-1)


class VQC120StatevectorShotBackend:
    """Genuine complex64 CUDA statevector plus the declared host categorical draw."""

    def __init__(
        self,
        *,
        root_seed: int,
        counter: Any,
        shots: int = VQC120_SHOTS,
        device: str | torch.device = "cuda",
    ) -> None:
        """Initialise the VQC120StatevectorShotBackend from the supplied arguments."""
        self.root_seed = int(root_seed)
        self.counter = counter
        self.shots = int(shots)
        self.device = torch.device(device)
        if self.shots != VQC120_SHOTS:
            raise CATConfigurationError("VQC120 requires exactly 1,000 shots per evaluation")
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise CATConfigurationError("VQC120 statevector backend requires CUDA")
        self._state = torch.zeros(VQC120_STATE_SIZE, dtype=torch.complex64, device=self.device)
        self._zero_indices = tuple(
            torch.tensor(
                [index for index in range(VQC120_STATE_SIZE) if not ((index >> q) & 1)],
                dtype=torch.int64,
                device=self.device,
            )
            for q in range(VQC120_QUBITS)
        )
        self._cnot_pairs = {
            (control, target): (
                torch.tensor(
                    [
                        index
                        for index in range(VQC120_STATE_SIZE)
                        if ((index >> control) & 1) and not ((index >> target) & 1)
                    ],
                    dtype=torch.int64,
                    device=self.device,
                ),
                None,
            )
            for control, target in (
                *((index, index + 1) for index in range(VQC120_QUBITS - 1)),
                *((index, index - 1) for index in range(VQC120_QUBITS - 1, 0, -1)),
            )
        }
        self._cnot_pairs = {
            key: (left, left | (1 << key[1]))
            for key, (left, _) in self._cnot_pairs.items()
        }
        self._seed_digest = hashlib.sha256()
        self._outcome_count_digest = hashlib.sha256()
        self.evaluation_count = 0

    def sampled_probability(
        self,
        model: VQC120Model,
        inputs: torch.Tensor,
        *,
        phase_code: Literal[0, 1],
        checkpoint_or_step: int,
        stable_example_id: int,
        purpose: ShotPurpose,
        shifted_parameter: int | None = None,
        sign_code: Literal[0, 1] = 0,
    ) -> float:
        """Run one circuit, transfer all probabilities, and draw shared shots."""

        if phase_code not in (0, 1):
            raise CATConfigurationError("VQC120 phase_code must be 0 or 1")
        if shifted_parameter is None:
            eval_kind = 0
            parameter_id = 0
            if sign_code != 0:
                raise CATConfigurationError("unshifted VQC120 evaluation requires sign_code=0")
        else:
            eval_kind = 1
            parameter_id = int(shifted_parameter)
            if not 0 <= parameter_id < VQC120_PARAMETER_COUNT:
                raise CATConfigurationError("VQC120 shifted parameter is outside [0, 120)")
            if sign_code not in (0, 1):
                raise CATConfigurationError("VQC120 shifted sign_code must be 0 or 1")
        probabilities = self.probability_vector(
            model,
            inputs,
            shifted_parameter=shifted_parameter,
            sign_code=sign_code,
        )
        torch.cuda.current_stream(device=probabilities.device).synchronize()
        host = probabilities.detach().to(dtype=torch.float64).cpu().numpy()
        self.counter.record_host_probability_transfer(scalar_count=64, byte_count=64 * 8)
        seed = vqc120_seed128(
            self.root_seed,
            phase_code=int(phase_code),
            checkpoint_or_step=int(checkpoint_or_step),
            stable_example_id=int(stable_example_id),
            eval_kind=eval_kind,
            parameter_id=parameter_id,
            sign_code=int(sign_code),
        )
        _, counts = sample_vqc120_outcomes(host, seed128=seed, shots=self.shots)
        z_values = z_expectations_from_counts(counts)
        probability = (1.0 - float(z_values.mean())) / 2.0
        probability = min(1.0 - 1.0e-6, max(1.0e-6, probability))
        self.counter.record(purpose=purpose, example_count=1)
        self._seed_digest.update(int(seed).to_bytes(16, "little", signed=False))
        self._outcome_count_digest.update(np.asarray(counts, dtype="<u4").tobytes())
        self.evaluation_count += 1
        return probability

    def probability_vector(
        self,
        model: VQC120Model,
        inputs: torch.Tensor,
        *,
        shifted_parameter: int | None = None,
        sign_code: int = 0,
    ) -> torch.Tensor:
        """Return the normalized 64-outcome CUDA probability vector."""

        if not isinstance(model, VQC120Model):
            raise CATConfigurationError("VQC120 backend requires VQC120Model")
        if inputs.device.type != "cuda" or inputs.dtype != torch.float32 or tuple(inputs.shape) != (2,):
            raise CATConfigurationError("VQC120 inputs must be one CUDA FP32 feature pair")
        shift = 0.0 if shifted_parameter is None else (-math.pi / 2.0 if sign_code == 0 else math.pi / 2.0)
        with torch.no_grad():
            self._state.zero_()
            self._state[0] = 1.0 + 0.0j
            for qubit in range(VQC120_QUBITS):
                self._apply_ry(qubit, (qubit + 1) * inputs[0])
                self._apply_rz(qubit, (qubit + 1) * inputs[1])
            for layer in range(VQC120_LAYERS):
                for qubit in range(VQC120_QUBITS):
                    for angle_slot, gate in ((0, self._apply_ry), (1, self._apply_rz)):
                        flat = layer * 12 + qubit * 2 + angle_slot
                        angle = model.w[layer, qubit, angle_slot]
                        if flat == shifted_parameter:
                            angle = angle + shift
                        gate(qubit, angle)
                if layer % 2 == 0:
                    for control in range(VQC120_QUBITS - 1):
                        self._apply_cnot(control, control + 1)
                else:
                    for control in range(VQC120_QUBITS - 1, 0, -1):
                        self._apply_cnot(control, control - 1)
            probabilities = self._state.abs().square()
            probabilities.div_(probabilities.sum())
            correction_index = int(torch.argmax(probabilities))
            probabilities[correction_index].add_(1.0 - probabilities.sum())
            return probabilities

    def sampled_shifted_probabilities(
        self,
        model: VQC120Model,
        inputs: torch.Tensor,
        evaluations: Sequence[tuple[int, int, int]],
        *,
        phase_code: Literal[0, 1],
        checkpoint_or_step: int,
        stable_example_ids: Sequence[int],
        purpose: ShotPurpose,
    ) -> tuple[float, ...]:
        """Evaluate ordered parameter shifts in one CUDA state batch."""

        if not isinstance(model, VQC120Model):
            raise CATConfigurationError("VQC120 backend requires VQC120Model")
        if phase_code not in (0, 1):
            raise CATConfigurationError("VQC120 phase_code must be 0 or 1")
        if inputs.device.type != "cuda" or inputs.dtype != torch.float32 or inputs.ndim != 2 or inputs.shape[1] != 2:
            raise CATConfigurationError("VQC120 batch inputs must be CUDA FP32 pairs")
        if len(stable_example_ids) != int(inputs.shape[0]):
            raise CATConfigurationError("VQC120 stable example IDs must match batch inputs")
        ordered = tuple(evaluations)
        if not ordered:
            return ()
        if any(
            len(item) != 3
            or type(item[0]) is not int
            or type(item[1]) is not int
            or type(item[2]) is not int
            or not 0 <= item[0] < int(inputs.shape[0])
            or not 0 <= item[1] < VQC120_PARAMETER_COUNT
            or item[2] not in (0, 1)
            for item in ordered
        ):
            raise CATConfigurationError("VQC120 shifted evaluations are malformed")
        device = inputs.device
        row_ids = torch.tensor([item[0] for item in ordered], dtype=torch.int64, device=device)
        parameter_ids = torch.tensor([item[1] for item in ordered], dtype=torch.int64, device=device)
        sign_ids = torch.tensor([item[2] for item in ordered], dtype=torch.int64, device=device)
        evaluation_inputs = inputs.index_select(0, row_ids)
        probabilities = self._probability_vectors(
            model,
            evaluation_inputs,
            parameter_ids,
            sign_ids,
        )
        torch.cuda.current_stream(device=device).synchronize()
        host_probabilities = probabilities.detach().to(dtype=torch.float64).cpu().numpy()
        sampled: list[float] = []
        for row, (_, parameter_id, sign_code) in enumerate(ordered):
            self.counter.record_host_probability_transfer(scalar_count=64, byte_count=64 * 8)
            seed = vqc120_seed128(
                self.root_seed,
                phase_code=int(phase_code),
                checkpoint_or_step=int(checkpoint_or_step),
                stable_example_id=int(stable_example_ids[ordered[row][0]]),
                eval_kind=1,
                parameter_id=int(parameter_id),
                sign_code=int(sign_code),
            )
            _, counts = sample_vqc120_outcomes(host_probabilities[row], seed128=seed, shots=self.shots)
            z_values = z_expectations_from_counts(counts)
            probability = (1.0 - float(z_values.mean())) / 2.0
            sampled.append(min(1.0 - 1.0e-6, max(1.0e-6, probability)))
            self.counter.record(purpose=purpose, example_count=1)
            self._seed_digest.update(int(seed).to_bytes(16, "little", signed=False))
            self._outcome_count_digest.update(np.asarray(counts, dtype="<u4").tobytes())
            self.evaluation_count += 1
        return tuple(sampled)

    def _probability_vectors(
        self,
        model: VQC120Model,
        inputs: torch.Tensor,
        parameter_ids: torch.Tensor,
        sign_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Return shifted probability rows for one CUDA batch."""

        count = int(inputs.shape[0])
        state = torch.zeros((count, VQC120_STATE_SIZE), dtype=torch.complex64, device=inputs.device)
        state[:, 0] = 1.0 + 0.0j
        shift_values = torch.where(
            sign_ids == 0,
            torch.full((), -math.pi / 2.0, dtype=torch.float32, device=inputs.device),
            torch.full((), math.pi / 2.0, dtype=torch.float32, device=inputs.device),
        )
        zero_shift = torch.zeros((), dtype=torch.float32, device=inputs.device)
        for qubit in range(VQC120_QUBITS):
            self._apply_ry_state(state, qubit, (qubit + 1) * inputs[:, 0])
            self._apply_rz_state(state, qubit, (qubit + 1) * inputs[:, 1])
        for layer in range(VQC120_LAYERS):
            for qubit in range(VQC120_QUBITS):
                for angle_slot, gate in ((0, self._apply_ry_state), (1, self._apply_rz_state)):
                    flat = layer * 12 + qubit * 2 + angle_slot
                    shift = torch.where(parameter_ids == flat, shift_values, zero_shift)
                    gate(state, qubit, model.w[layer, qubit, angle_slot] + shift)
            if layer % 2 == 0:
                for control in range(VQC120_QUBITS - 1):
                    self._apply_cnot_state(state, control, control + 1)
            else:
                for control in range(VQC120_QUBITS - 1, 0, -1):
                    self._apply_cnot_state(state, control, control - 1)
        probabilities = state.abs().square()
        probabilities.div_(probabilities.sum(dim=1, keepdim=True))
        correction_indices = torch.argmax(probabilities, dim=1, keepdim=True)
        corrections = 1.0 - probabilities.sum(dim=1, keepdim=True)
        probabilities.scatter_add_(1, correction_indices, corrections)
        return probabilities

    def evidence(self) -> dict[str, Any]:
        """Return the evidence result for the supplied inputs."""
        return {
            "format_version": "cat_vqc120_shot_evidence_v1",
            "evaluation_count": self.evaluation_count,
            "seed_digest_sha256": self._seed_digest.hexdigest(),
            "outcome_count_digest_sha256": self._outcome_count_digest.hexdigest(),
        }

    def _apply_ry(self, qubit: int, angle: torch.Tensor) -> None:
        """Apply ry to the supplied state."""
        self._apply_ry_state(self._state, qubit, angle)

    def _apply_ry_state(self, state: torch.Tensor, qubit: int, angle: torch.Tensor) -> None:
        """Apply ry to a single state or a batch of states."""
        zero = self._zero_indices[qubit]
        one = zero | (1 << qubit)
        dimension = 1 if state.ndim == 2 else 0
        a0 = state.index_select(dimension, zero).clone()
        a1 = state.index_select(dimension, one).clone()
        c = torch.cos(angle * 0.5).to(torch.complex64)
        s = torch.sin(angle * 0.5).to(torch.complex64)
        if state.ndim == 2:
            c = c.unsqueeze(1)
            s = s.unsqueeze(1)
        state.index_copy_(dimension, zero, c * a0 - s * a1)
        state.index_copy_(dimension, one, s * a0 + c * a1)

    def _apply_rz(self, qubit: int, angle: torch.Tensor) -> None:
        """Apply rz to the supplied state."""
        self._apply_rz_state(self._state, qubit, angle)

    def _apply_rz_state(self, state: torch.Tensor, qubit: int, angle: torch.Tensor) -> None:
        """Apply rz to a single state or a batch of states."""
        zero = self._zero_indices[qubit]
        one = zero | (1 << qubit)
        phase0 = torch.exp((-0.5j * angle).to(torch.complex64))
        phase1 = torch.exp((0.5j * angle).to(torch.complex64))
        if state.ndim == 2:
            phase0 = phase0.unsqueeze(1)
            phase1 = phase1.unsqueeze(1)
        dimension = 1 if state.ndim == 2 else 0
        state.index_copy_(dimension, zero, state.index_select(dimension, zero) * phase0)
        state.index_copy_(dimension, one, state.index_select(dimension, one) * phase1)

    def _apply_cnot(self, control: int, target: int) -> None:
        """Apply cnot to the supplied state."""
        self._apply_cnot_state(self._state, control, target)

    def _apply_cnot_state(self, state: torch.Tensor, control: int, target: int) -> None:
        """Apply cnot to a single state or a batch of states."""
        left, right = self._cnot_pairs[(control, target)]
        dimension = 1 if state.ndim == 2 else 0
        left_values = state.index_select(dimension, left).clone()
        right_values = state.index_select(dimension, right).clone()
        state.index_copy_(dimension, left, right_values)
        state.index_copy_(dimension, right, left_values)


def selected_vqc120_parameter_shift_gradient(
    model: VQC120Model,
    backend: VQC120StatevectorShotBackend,
    batch: VQC120Batch,
    base_probabilities: torch.Tensor,
    selected_indices: Sequence[int] | Any,
    *,
    global_step: int,
    exact_out: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Acquire the exact specified stochastic batch gradient for active parameters."""

    selected = _selected_index_tuple(selected_indices)
    if not selected:
        return None if exact_out is not None else torch.zeros(VQC120_PARAMETER_COUNT, dtype=torch.float32, device=model.device)
    if any(not 0 <= parameter_index < VQC120_PARAMETER_COUNT for parameter_index in selected):
        raise CATConfigurationError("selected VQC120 parameter is outside [0, 120)")
    labels = batch.targets.to(device=model.device, dtype=torch.float32)
    coefficients = (base_probabilities - labels) / (
        base_probabilities * (1.0 - base_probabilities)
    )
    if exact_out is not None:
        gradient = exact_out
    elif selected_indices is None:
        gradient = torch.empty(VQC120_PARAMETER_COUNT, dtype=torch.float32, device=model.device)
        gradient.zero_()
    else:
        gradient = torch.full(
            (VQC120_PARAMETER_COUNT,),
            float("nan"),
            dtype=torch.float32,
            device=model.device,
        )
    evaluations = tuple(
        (row, parameter_index, sign_code)
        for parameter_index in selected
        for row in range(len(batch.stable_example_ids))
        for sign_code in (0, 1)
    )
    probabilities = backend.sampled_shifted_probabilities(
        model,
        batch.inputs,
        evaluations,
        phase_code=0,
        checkpoint_or_step=global_step,
        stable_example_ids=batch.stable_example_ids,
        purpose="gradient_acquisition",
    )
    position = 0
    for output_position, parameter_index in enumerate(selected):
        total = torch.zeros((), dtype=torch.float32, device=model.device)
        for row in range(len(batch.stable_example_ids)):
            p_minus = probabilities[position]
            p_plus = probabilities[position + 1]
            position += 2
            total = total + coefficients[row] * (0.5 * (p_plus - p_minus))
        gradient[output_position if exact_out is not None else parameter_index] = total / len(batch.stable_example_ids)
    backend.counter.record_workbook_gradient(selected_count=len(selected), steps=1)
    return None if exact_out is not None else gradient


def _selected_index_tuple(selected_indices: Any) -> tuple[int, ...]:
    """Resolve selected VQC120 parameters at the quantum helper boundary."""

    if selected_indices is None:
        return tuple(range(VQC120_PARAMETER_COUNT))
    if hasattr(selected_indices, "active_indices") and hasattr(selected_indices, "diagnostics"):
        raise CATConfigurationError("VQC120 selected indices must be a host integer sequence.")
    if isinstance(selected_indices, torch.Tensor):
        if selected_indices.ndim != 1 or selected_indices.dtype != torch.int64:
            raise CATConfigurationError("VQC120 selected indices must be an int64 vector.")
        return tuple(int(value) for value in selected_indices)
    try:
        selected = tuple(selected_indices)
    except TypeError as exc:
        raise CATConfigurationError(
            "VQC120 selected indices must be a host integer sequence."
        ) from exc
    if any(type(value) is not int for value in selected):
        raise CATConfigurationError("VQC120 selected indices must contain only host integers.")
    return selected


def _scale_with_train_extrema(values: np.ndarray, minimum: np.ndarray, span: np.ndarray) -> np.ndarray:
    """Implement the scale with train extrema operation for the supplied inputs."""
    output = np.zeros_like(values, dtype=np.float64)
    nonzero = span > 0.0
    output[:, nonzero] = 2.0 * math.pi * (
        values[:, nonzero] - minimum[nonzero]
    ) / span[nonzero] - math.pi
    return np.ascontiguousarray(output, dtype=np.float64)


def _sha256_array(value: np.ndarray, dtype: str) -> str:
    """Implement the sha256 array operation for the supplied inputs."""
    return hashlib.sha256(np.asarray(value, dtype=dtype, order="C").tobytes(order="C")).hexdigest()


__all__ = [
    "VQC120Batch",
    "VQC120Model",
    "VQC120Split",
    "VQC120StatevectorShotBackend",
    "VQC120_LAYERS",
    "VQC120_PARAMETER_COUNT",
    "VQC120_QUBITS",
    "VQC120_SHOTS",
    "build_vqc120_split",
    "initial_vqc120_parameters",
    "sample_vqc120_outcomes",
    "selected_vqc120_parameter_shift_gradient",
    "vqc120_seed128",
    "z_expectations_from_counts",
]
