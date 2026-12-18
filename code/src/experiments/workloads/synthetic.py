"""Generated-gradient, heavy-tail, and vine-d8 workloads."""

from __future__ import annotations

import hashlib
import json
import math
import struct
from collections.abc import Mapping
from dataclasses import dataclass, is_dataclass
from typing import Any, Literal

from cat.common import CATConfigurationError, derive_seed, numpy_generator
from cat.options import AnalyticGaussianOptions, EstimatorOptions
from cat.flops import (
    build_partial_step_flops,
    build_step_flops,
    lowrank_conditional_query_flops,
    lowrank_observation_projection_flops,
    require_lowrank_flop_facts,
    optimiser_section_flops,
)
from cat.distributions.vine import VineCopulaDistribution
from experiments.config import SYNTHETIC_HORIZON

from . import (
    Workload,
    _StepResult,
    _empty_update_result,
    lowrank_memory_metadata_record,
    scientific_snapshot_writer,
    nn,
    torch,
)
from ._reference import (
    _CATUnit,
    _Geometry,
    _model_applier_provenance,
    _sgd_closure_provenance,
    build_public_cat_step,
    estimator_options,
    _finalise_geometry,
)

GeneratorLaw = Literal[
    "variance_only",
    "quadratic_rank4",
    "weak_toeplitz",
    "student_t_copula",
]
_SYNTHETIC_DIMENSION = 64
_STUDENT_DF = 5
_UNIFORM_CLIP = 1e-6


def lowrank_memory_metadata(config: Any) -> Any:
    """Return the lowrank memory metadata result for the supplied inputs."""
    protocol_id = config.use_case.protocol_id
    model = getattr(config, "model", None)
    if protocol_id == "synthetic_binary_vqc120":
        count = int(config.protocol.values["parameter_count"])
    elif protocol_id.startswith("synthetic_gradient_") or protocol_id == "synthetic_heavy_tail_copula":
        count = int(model.input_dim if model is not None and model.input_dim is not None else _SYNTHETIC_DIMENSION)
    elif protocol_id == "vine_d8_synthetic":
        count = 8
    else:
        raise CATConfigurationError("LowRank memory preflight requires workload memory metadata")
    return lowrank_memory_metadata_record(
        config,
        parameter_count=count,
        metadata_source="experiments.workloads.synthetic.lowrank_memory_metadata",
    )
_GENERATED_PROTOCOLS: dict[str, GeneratorLaw] = {
    "synthetic_gradient_variance": "variance_only",
    "synthetic_gradient_quadratic": "quadratic_rank4",
    "synthetic_gradient_toeplitz": "weak_toeplitz",
    "synthetic_heavy_tail_copula": "student_t_copula",
}


class SyntheticUpdateTarget64(nn.Module):
    """One seeded contiguous CUDA FP32 parameter for the d=64 update state."""

    def __init__(self, *, root_seed: int, device: torch.device) -> None:
        """Initialise ``theta[64]`` from a private model-initialisation stream."""

        super().__init__()
        generator = torch.Generator(device=device)
        generator.manual_seed(derive_seed(root_seed, "model_initialisation"))
        bound = 1.0 / math.sqrt(_SYNTHETIC_DIMENSION)
        theta = torch.empty(
            _SYNTHETIC_DIMENSION,
            dtype=torch.float32,
            device=device,
        )
        with torch.no_grad():
            theta.uniform_(-bound, bound, generator=generator)
        self.theta = nn.Parameter(theta)


@dataclass(frozen=True)
class GeneratedGradientBatch:
    """One exact generated update and its immutable step identity."""

    step: int
    gradient: torch.Tensor
    generator_law: GeneratorLaw


@dataclass(frozen=True)
class _ParameterUnit:
    """One natural unit mapped to complete flat parameter indices."""

    unit_id: int
    unit_kind: str
    parameter_names: tuple[str, ...]
    flat_indices: tuple[int, ...]


def generate_gradient(
    *,
    root_seed: int,
    step: int,
    law: GeneratorLaw,
) -> GeneratedGradientBatch:
    """Draw one exact d=64 update from the declared covariance law."""

    if law == "student_t_copula":
        return GeneratedGradientBatch(
            step=step,
            gradient=generate_student_t_truth(root_seed=root_seed, step=step),
            generator_law=law,
        )

    import numpy as np

    if law == "variance_only":
        rng = _numpy_rng(root_seed, "synthetic_update", 0, step, 0)
        base = rng.standard_normal(_SYNTHETIC_DIMENSION, dtype=np.float64)
        scale = np.sqrt(np.linspace(0.25, 4.0, _SYNTHETIC_DIMENSION, dtype=np.float64))
        gradient = scale * base
    elif law == "quadratic_rank4":
        latent_rng = _numpy_rng(root_seed, "synthetic_update", 1, step, 1)
        residual_rng = _numpy_rng(root_seed, "synthetic_update", 1, step, 2)
        z = latent_rng.standard_normal(4, dtype=np.float64)
        residual = residual_rng.standard_normal(_SYNTHETIC_DIMENSION, dtype=np.float64)
        rows = np.arange(1, _SYNTHETIC_DIMENSION + 1, dtype=np.float64)[:, None]
        cols = np.arange(1, 5, dtype=np.float64)[None, :]
        basis = 0.5 * np.cos(rows * cols * math.pi / 65.0)
        gradient = basis @ z + 0.1 * residual
    elif law == "weak_toeplitz":
        rng = _numpy_rng(root_seed, "synthetic_update", 2, step, 0)
        base = rng.standard_normal(_SYNTHETIC_DIMENSION, dtype=np.float64)
        gradient = np.empty(_SYNTHETIC_DIMENSION, dtype=np.float64)
        gradient[0] = base[0]
        innovation_scale = math.sqrt(0.96)
        for index in range(1, _SYNTHETIC_DIMENSION):
            gradient[index] = 0.2 * gradient[index - 1] + innovation_scale * base[index]
    else:
        raise ValueError(f"unsupported generated-gradient law: {law!r}")

    return GeneratedGradientBatch(
        step=step,
        gradient=torch.as_tensor(gradient, dtype=torch.float32),
        generator_law=law,
    )


def generate_student_t_truth(*, root_seed: int, step: int) -> torch.Tensor:
    """Draw the fixed heavy-tail conditional-estimation truth vector."""

    import numpy as np
    from scipy import stats

    rng = _student_truth_rng(root_seed, step)
    correlation = np.fromfunction(
        lambda i, j: 0.7 ** np.abs(i - j),
        (_SYNTHETIC_DIMENSION, _SYNTHETIC_DIMENSION),
        dtype=np.float64,
    )
    factor = np.linalg.cholesky(correlation)
    normal = rng.standard_normal(_SYNTHETIC_DIMENSION, dtype=np.float64)
    chi_square = float(rng.chisquare(_STUDENT_DF))
    z = factor @ normal * math.sqrt(_STUDENT_DF / chi_square)
    uniforms = np.clip(stats.t.cdf(z, df=_STUDENT_DF), _UNIFORM_CLIP, 1.0 - _UNIFORM_CLIP)
    values = np.empty(_SYNTHETIC_DIMENSION, dtype=np.float64)
    student_coordinates = np.arange(_SYNTHETIC_DIMENSION) % 4 == 0
    normal_coordinates = np.arange(_SYNTHETIC_DIMENSION) % 4 == 1
    mixture_coordinates = np.arange(_SYNTHETIC_DIMENSION) % 4 == 2
    normal_margin_coordinates = np.arange(_SYNTHETIC_DIMENSION) % 4 == 3
    values[student_coordinates] = stats.t.ppf(uniforms[student_coordinates], df=3)
    values[normal_coordinates] = (
        np.exp(0.5 * stats.norm.ppf(uniforms[normal_coordinates])) - math.exp(0.125)
    )
    values[normal_margin_coordinates] = stats.norm.ppf(uniforms[normal_margin_coordinates])
    values[mixture_coordinates] = np.asarray(
        [_mixture_normal_ppf(float(probability)) for probability in uniforms[mixture_coordinates]],
        dtype=np.float64,
    )
    return torch.as_tensor(values, dtype=torch.float32)


def generate_vine_d8_truth(*, root_seed: int, step: int) -> torch.Tensor:
    """Draw one d=8 vector from the immutable depth-two vine truth."""

    import numpy as np
    from scipy import stats

    distribution = VineCopulaDistribution()
    tree1_families = (
        "gaussian", "student_t", "independence", "gaussian",
        "student_t", "gaussian", "student_t",
    )
    tree1_parameters = (0.65, -0.55, 0.0, 0.45, 0.35, -0.40, 0.50)
    tree2_families = (
        "student_t", "gaussian", "independence", "student_t",
        "gaussian", "independence",
    )
    tree2_parameters = (0.40, -0.35, 0.0, -0.30, 0.25, 0.0)
    rng = _numpy_rng(root_seed, "vine_truth", step)
    draws = np.clip(rng.random(8, dtype=np.float64), _UNIFORM_CLIP, 1.0 - _UNIFORM_CLIP)
    uniforms = np.empty(8, dtype=np.float64)
    uniforms[0] = draws[0]
    uniforms[1] = float(
        distribution.inverse_h_function(
            draws[1], uniforms[0], family=tree1_families[0], parameters=tree1_parameters[0]
        )
    )
    for index in range(2, 8):
        conditioned_left = distribution.h_function(
            uniforms[index - 2],
            uniforms[index - 1],
            family=tree1_families[index - 2],
            parameters=tree1_parameters[index - 2],
        )
        tree2_value = distribution.inverse_h_function(
            draws[index],
            conditioned_left,
            family=tree2_families[index - 2],
            parameters=tree2_parameters[index - 2],
        )
        uniforms[index] = float(
            distribution.inverse_h_function(
                tree2_value,
                uniforms[index - 1],
                family=tree1_families[index - 1],
                parameters=tree1_parameters[index - 1],
            )
        )
    values = stats.norm.ppf(np.clip(uniforms, _UNIFORM_CLIP, 1.0 - _UNIFORM_CLIP))
    if not np.isfinite(values).all():
        raise RuntimeError("vine-d8 truth generator produced non-finite values")
    return torch.as_tensor(values, dtype=torch.float32)


def _build_synthetic_geometry(model: nn.Module, config: Any) -> _Geometry:
    """Emit the immutable _Geometry for generated and graph-closed protocols."""

    units = tuple(
        _CATUnit(
            unit_id=f"flat_parameter_{index}",
            family="flat_parameter",
            flat_start=index,
            flat_stop=index + 1,
            flat_indices=(index,),
            coordinate_cost=1,
            closure_dependencies=(),
            forced_active=False,
            sparsify_enabled=True,
            native_capabilities=("generated_exact_values",),
        )
        for index in range(_SYNTHETIC_DIMENSION)
    )
    return _finalise_geometry(
        model=model,
        config=config,
        model_name="SyntheticUpdateTarget64",
        surface="flat_parameter",
        units=units,
        forced_indices=(),
        metadata={"split_units": True, "dimension": _SYNTHETIC_DIMENSION},
    )


def build_generated_gradient_workload(config: Any, *, recorder_factory: Any | None = None) -> Workload:
    """Build one variance, quadratic, Toeplitz, or heavy-tail diagnostic."""

    _require_cuda_config(config)
    law = _generated_law_for_config(config)
    root_seed = _root_seed(config)
    max_steps = _configured_steps(config)
    model = SyntheticUpdateTarget64(
        root_seed=root_seed,
        device=_torch_device(config),
    )
    learning_rate = _learning_rate(config, default=0.01)
    estimator_override = None
    if config.cat is not None and str(config.cat.estimator["name"]) == "known_law_conditional":
        estimator_override = EstimatorOptions(
            name="known_law_conditional",
            analytic_gaussian=_analytic_gaussian_options_for_law(law),
        )
    batches = tuple(
        generate_gradient(root_seed=root_seed, step=step, law=law)
        for step in range(max_steps)
    )
    current_batch: dict[str, GeneratedGradientBatch] = {}
    domain_size = torch.tensor(model.theta.numel(), dtype=torch.int64, device=model.theta.device)

    def data_to_device(batch: GeneratedGradientBatch, *, step: int) -> GeneratedGradientBatch:
        """Return the data to device result for the supplied inputs."""
        if batch.step != step:
            raise RuntimeError("synthetic generated-gradient step order mismatch")
        device_batch = GeneratedGradientBatch(
            step=batch.step,
            gradient=batch.gradient.to(device=model.theta.device, non_blocking=False),
            generator_law=batch.generator_law,
        )
        current_batch["value"] = device_batch
        return device_batch

    def forward(selection: Any, batch: GeneratedGradientBatch, *, step: int) -> None:
        """Run the module forward operation for the supplied inputs."""
        del selection, batch, step
        return None

    def loss(prediction: None, batch: GeneratedGradientBatch, *, step: int) -> None:
        """Return the loss result for the supplied inputs."""
        del prediction, batch, step
        return None

    def acquire_exact(
        selection: Any,
        loss_value: Any,
        *,
        step: int,
        exact_out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Return the acquire exact result for the supplied inputs."""
        del loss_value, step
        if config.cat is None:
            return current_batch["value"].gradient
        raise CATConfigurationError("synthetic CAT exact acquisition is owned by CATStep.step.")

    def cat_forward(
        batch: GeneratedGradientBatch,
        *,
        active_indices: torch.Tensor,
        active_count: torch.Tensor,
        step: int,
    ) -> None:
        """Return no fake prediction through the direct CAT boundary."""

        del active_indices, active_count, step
        current_batch["value"] = GeneratedGradientBatch(
            step=batch.step,
            gradient=batch.gradient.to(device=model.theta.device, non_blocking=False),
            generator_law=batch.generator_law,
        )
        return None

    def cat_exact(
        loss_value: Any,
        *,
        active_indices: torch.Tensor,
        active_count: torch.Tensor,
        exact_out: torch.Tensor,
        step: int,
    ) -> None:
        """Write generated active values into the compact CAT output."""
        del loss_value
        torch.ops.CAT.compact_indexed_values_copy_out(
            current_batch["value"].gradient,
            active_indices,
            active_count,
            domain_size,
            exact_out,
            cat_setup["cat_fatal_selector_status"],
            cat_setup["cat_first_failed_step_device"],
            step,
        )

    def prepare_optimizer_state(selection: Any, exact_active: Any, estimate: Any, *, step: int) -> None:
        """Return the prepare optimizer state result for the supplied inputs."""
        del exact_active, estimate, step

    def apply_update(selection: Any, exact_active: Any, estimate: Any, *, step: int) -> _StepResult:
        """Apply update to the supplied state."""
        del selection, estimate, step
        if config.cat is not None:
            raise CATConfigurationError(
                "generated-gradient CAT updates must use Workload.cat_step.step."
            )
        with torch.no_grad():
            model.theta.sub_(learning_rate * exact_active.to(device=model.theta.device))
        return _empty_update_result()

    def completed_work_counts(batch: GeneratedGradientBatch) -> tuple[int, int]:
        """Count one generated-gradient transaction for throughput and FLOPs."""

        if not isinstance(batch, GeneratedGradientBatch):
            raise TypeError("generated-gradient work-count input must be GeneratedGradientBatch")
        return 1, 0

    metadata = {
        "protocol_id": _protocol_id(config),
        "generator_law": law,
        "generator_id": _generator_id(law),
        "generator_formula_version": "student_t_copula_nu5_v1"
        if law == "student_t_copula"
        else f"{law}_v1",
        "generator_degrees_of_freedom": _STUDENT_DF if law == "student_t_copula" else None,
        "uniform_clip": _UNIFORM_CLIP if law == "student_t_copula" else None,
        "variance_score_available": law != "student_t_copula",
        "generator_stream_digest": _stable_digest(
            {
                "root_seed": root_seed,
                "law": law,
                "steps": max_steps,
                "stream_domain": "student_truth" if law == "student_t_copula" else "synthetic_update",
            }
        ),
        "generator_covariance_digest": _stable_digest(_generated_covariance_identity(law)),
        "initial_parameter_state_digest": _tensor_digest(model.theta.detach()),
        "rng": {
            "child_stream_domains": (
                "student_truth" if law == "student_t_copula" else "synthetic_update",
            ),
        },
    }
    if law != "student_t_copula":
        metadata.update({
            "generator_stream_digest": _generated_stream_digest(batches),
            "generator_stream_steps": len(batches),
            "generator_stream_encoding": "cat_synthetic_stream_fp32_le_v1",
            "generator_covariance_digest": _generated_covariance_digest(law),
            "generator_covariance_encoding": "cat_synthetic_covariance_fp64_le_v1",
        })
    cat_setup: dict[str, Any] = {}
    cat_step = None
    if config.cat is not None:
        cat_step = build_public_cat_step(
            config=config,
            model=model,
            forward_fn=cat_forward,
            loss_fn=loss,
            exact_fn=cat_exact,
            planned_steps=max_steps,
            recorder_factory=recorder_factory,
            estimator_override=estimator_override,
            setup_bindings=cat_setup,
        )

    def step_flops(
        *,
        geometry: Any | None = None,
        coordinate_count: int | None = None,
        unit_ids: tuple[str, ...] = (),
        step: int,
        examples: int,
        runtime: Any | None,
        selection: Any | None,
        estimate: Any | None,
        flop_facts: Mapping[str, Any] | None = None,
    ) -> Any:
        """Count only the direct generated-update, CAT, and optimiser work."""

        del geometry, unit_ids, examples
        total = int(coordinate_count if coordinate_count is not None else _SYNTHETIC_DIMENSION)
        diagnostics = getattr(selection, "diagnostics", None)
        activity_unknown = runtime is not None and (
            diagnostics is None
            or getattr(diagnostics, "active_count_device", None) is None
            or getattr(diagnostics, "dormant_count_device", None) is None
        )
        if runtime is None:
            dense = True
        else:
            report = runtime.report()
            selection_report = report.get("selection") if isinstance(report, Mapping) else None
            dormant_count = (
                selection_report.get("dormant_coordinate_count")
                if isinstance(selection_report, Mapping) else None
            )
            if type(dormant_count) is not int or dormant_count < 0:
                raise RuntimeError("CAT report must expose a nonnegative dormant coordinate count")
            dense = dormant_count == 0
        if activity_unknown:
            dense = False
        if dense:
            active = total
        else:
            active_device = getattr(diagnostics, "active_count_device", None)
            if activity_unknown:
                operations = {
                    "generated_gradient_exact_values": 0,
                    "generated_gradient_estimator_query": 0,
                    "generated_gradient_estimator_observe": 0,
                }
                operation_sections = {
                    "generated_gradient_exact_values": "exact_values",
                    "generated_gradient_estimator_query": "estimate_dormant",
                    "generated_gradient_estimator_observe": "observe_active",
                }
                return build_partial_step_flops(
                    operation_flops=operations,
                    operation_sections=operation_sections,
                    complete_sections=(
                        "data_to_device",
                        "select_active",
                        "forward",
                        "loss",
                        "exact_values",
                        "prepare_exact_values",
                        "estimate_dormant",
                        "observe_active",
                    ),
                    missing_components=(
                        (
                            "generated_gradient_optimiser_prepare",
                            "optimizer_state",
                            "active-count facts are unavailable",
                        ),
                        (
                            "generated_gradient_apply_update",
                            "apply_update",
                            "active-count facts are unavailable",
                        ),
                    ),
            physical_norm_flops=(
                0 if float(
                    config.training.get("grad_clip_norm", 0.0)
                    if isinstance(config.training, Mapping)
                    else getattr(config.training, "grad_clip_norm", 0.0)
                ) <= 0 else None
            ),
                )
            active = (
                int(active_device.detach().cpu().item())
                if hasattr(active_device, "detach")
                else int(active_device)
            )
        dormant = total - active

        if runtime is not None:
            runtime_options = getattr(getattr(runtime, "estimator", None), "options", None)
            estimator_name = str(getattr(runtime_options, "name", "zero"))
        elif config.cat is None:
            estimator_name = "zero"
        else:
            estimator_name = str(getattr(estimator_options(config), "name", "zero"))
        query = 0
        observe = 0
        if estimator_name == "lowrank_diagonal":
            options = estimator_options(config)
            lowrank = options.lowrank
            psd_options = options.psd
            diagnostics = getattr(selection, "diagnostics", None)
            query_facts = getattr(diagnostics, "lre_query_facts", None)
            observe_facts = getattr(diagnostics, "lre_observe_facts", None)
            if observe_facts is None:
                observe_facts = getattr(estimate, "lre_observe_facts", None)
            if query_facts is None:
                query_facts = getattr(estimate, "lre_query_facts", None)
            if flop_facts is not None:
                query_facts = {**dict(query_facts or {}), **dict(flop_facts)}
            require_lowrank_flop_facts(active=active, dormant=dormant, rank=int(lowrank.r_max),
                                       observe=observe_facts, query=query_facts)
            query_facts = dict(query_facts or {})
            query = lowrank_conditional_query_flops(
                active=active,
                dormant=dormant,
                rank=int(lowrank.r_max),
                request_mean=True,
                request_conditional_variance=bool(lowrank.write_conditional_variance),
                request_conditional_trace=bool(lowrank.write_conditional_trace),
                request_unconditional_norm=bool(lowrank.write_unconditional_variance),
                request_unconditional_trace=bool(lowrank.write_unconditional_trace),
                request_gain=bool(lowrank.write_rb_gain),
                projection_ridge=float(lowrank.projection_ridge) != 0.0,
                rescue_count=int(query_facts.get("rescue_count", 0) or 0),
                eigen_floor_rescue_count=int(query_facts.get("eigen_floor_rescue_count", 0) or 0),
                jitter_retry_count=int(query_facts.get("jitter_retry_count", 0) or 0),
                rescue_arithmetic_flops=query_facts.get("rescue_arithmetic_flops"),
                psd_jitter_used_last=query_facts.get("psd_jitter_used_last"),
                jitter_initial=getattr(psd_options, "jitter_initial", None),
                jitter_multiplier=getattr(psd_options, "jitter_multiplier", None),
                jitter_max=getattr(psd_options, "jitter_max", None),
                active_diagonal_clamp_count=int(query_facts.get("active_diagonal_clamp_count", 0) or 0),
                conditional_variance_roundoff_clamp_count=int(
                    query_facts.get("conditional_variance_roundoff_clamp_count", 0) or 0
                ),
            )
            observe = lowrank_observation_projection_flops(
                active=active,
                dimension=total,
                rank=int(lowrank.r_max),
                retained_rank=observe_facts.get("retained_rank"),
                projection_count=int(observe_facts["projection_count"]),
                rank_truncation_step_count=int(observe_facts.get("rank_truncation_step_count", 0) or 0),
                diagonal_projection_counts=observe_facts.get("diagonal_projection_counts"),
            )

        dormant_semantics = "none" if dormant == 0 else "estimated" if estimator_name != "zero" else "logical_zero"
        optimiser = optimiser_section_flops(
            active_coordinates=active,
            dormant_coordinates=dormant,
            dormant_semantics=dormant_semantics,
            update_rule=str(config.optimizer.rule),
            adam_group_count=1 if str(config.optimizer.rule) in {"adamw", "conditional_adam"} else 0,
        )
        operations = {
            "generated_gradient_exact_values": 0,
            "generated_gradient_estimator_query": query,
            "generated_gradient_optimiser_prepare": optimiser["optimizer_state"],
            "generated_gradient_apply_update": optimiser["apply_update"],
            "generated_gradient_estimator_observe": observe,
        }
        operation_sections = {
            "generated_gradient_exact_values": "exact_values",
            "generated_gradient_estimator_query": "estimate_dormant",
            "generated_gradient_optimiser_prepare": "optimizer_state",
            "generated_gradient_apply_update": "apply_update",
            "generated_gradient_estimator_observe": "observe_active",
        }
        sections = {
            "data_to_device": 0,
            "select_active": 0,
            "forward": 0,
            "loss": 0,
            "exact_values": 0,
            "prepare_exact_values": 0,
            "estimate_dormant": query,
            "optimizer_state": optimiser["optimizer_state"],
            "apply_update": optimiser["apply_update"],
            "observe_active": observe,
        }
        return build_step_flops(
            operation_flops=operations,
            operation_sections=operation_sections,
            section_flops=sections,
            physical_norm_flops=0,
        )

    snapshot_schedule = (
        _heavy_tail_snapshot_schedule(max_steps)
        if _protocol_id(config) == "synthetic_heavy_tail_copula"
        else {}
    )
    return Workload(
        model=model,
        train_loader=batches,
        evaluation_loader=None,
        data_to_device=data_to_device,
        forward=forward,
        loss=loss,
        acquire_exact=acquire_exact,
        prepare_optimizer_state=prepare_optimizer_state,
        apply_update=apply_update,
        evaluator=None,
        cat_step=cat_step,
        cat_recorder=cat_setup.get("cat_recorder"),
        _model_provenance=(
            _model_applier_provenance(model, cat_setup["cat_optimiser"]) if cat_step is not None
            else _sgd_closure_provenance(model, (("theta", model.theta),), learning_rate)
        ),
        completed_work_counts=completed_work_counts,
        step_flops=step_flops,
        snapshot_after_steps=snapshot_schedule,
        snapshot_writer=(
            scientific_snapshot_writer(
                config=config, model=model, runtime_getter=lambda: cat_step,
                planned_optimizer_steps=max_steps, name_prefix="evaluation",
                evaluation_role_prefix="evaluation",
            )
            if snapshot_schedule else None
        ),
        metadata={
            **metadata,
            "cat_runtime": cat_step,
            "flops_applicable": _protocol_id(config) != "synthetic_heavy_tail_copula",
        },
    )


def build_student_t_copula_diagnostic_workload(
    config: Any, *, recorder_factory: Any | None = None
) -> Workload:
    """Build the dedicated Student heavy-tail direct-update workload."""

    if config.use_case.protocol_id != "synthetic_heavy_tail_copula":
        raise ConfigError("Student diagnostic requires synthetic_heavy_tail_copula")
    if config.training.loss != "direct_generated_update":
        raise ConfigError("Student diagnostic requires direct_generated_update")
    return build_generated_gradient_workload(config, recorder_factory=recorder_factory)


def build_vine_d8_workload(config: Any, *, recorder_factory: Any | None = None) -> Workload:
    """Build the fixed seven-condition vine-d8 diagnostic surface."""

    _require_cuda_config(config)
    if _protocol_id(config) != "vine_d8_synthetic":
        raise ValueError("build_vine_d8_workload requires vine_d8_synthetic")
    root_seed = _root_seed(config)
    max_steps = _configured_steps(config)
    device = _torch_device(config)
    model = nn.Linear(8, 1, bias=False, device=device, dtype=torch.float32)
    generator = torch.Generator(device=device)
    generator.manual_seed(derive_seed(root_seed, "model_initialisation"))
    with torch.no_grad():
        bound = 1.0 / math.sqrt(8)
        model.weight.uniform_(-bound, bound, generator=generator)
    runtime = None
    learning_rate = _learning_rate(config, default=0.01)
    batches = tuple(
        GeneratedGradientBatch(
            step=step,
            gradient=generate_vine_d8_truth(root_seed=root_seed, step=step),
            generator_law="student_t_copula",
        )
        for step in range(max_steps)
    )
    current_batch: dict[str, GeneratedGradientBatch] = {}
    domain_size = torch.tensor(model.weight.numel(), dtype=torch.int64, device=model.weight.device)

    def data_to_device(batch: GeneratedGradientBatch, *, step: int) -> GeneratedGradientBatch:
        """Return the data to device result for the supplied inputs."""
        if batch.step != step:
            raise RuntimeError("vine-d8 generated step order mismatch")
        device_batch = GeneratedGradientBatch(
            step=batch.step,
            gradient=batch.gradient.to(device=model.weight.device, non_blocking=False),
            generator_law=batch.generator_law,
        )
        current_batch["value"] = device_batch
        return device_batch

    def forward(selection: Any, batch: GeneratedGradientBatch, *, step: int) -> None:
        """Run the module forward operation for the supplied inputs."""
        del selection, batch, step
        return None

    def loss(prediction: None, batch: GeneratedGradientBatch, *, step: int) -> None:
        """Return the loss result for the supplied inputs."""
        del prediction, batch, step
        return None

    def acquire_exact(
        selection: Any,
        loss_value: Any,
        *,
        step: int,
        exact_out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Return the acquire exact result for the supplied inputs."""
        del loss_value, step
        if runtime is None:
            return current_batch["value"].gradient
        raise CATConfigurationError("vine-d8 CAT exact acquisition is owned by CATStep.step.")

    def cat_forward(
        batch: GeneratedGradientBatch,
        *,
        active_indices: torch.Tensor,
        active_count: torch.Tensor,
        step: int,
    ) -> None:
        """Return no fake prediction through the direct CAT boundary."""

        del active_indices, active_count, step
        current_batch["value"] = GeneratedGradientBatch(
            step=batch.step,
            gradient=batch.gradient.to(device=model.weight.device, non_blocking=False),
            generator_law=batch.generator_law,
        )
        return None

    def cat_exact(
        loss_value: Any,
        *,
        active_indices: torch.Tensor,
        active_count: torch.Tensor,
        exact_out: torch.Tensor,
        step: int,
    ) -> None:
        """Return the vine-d8 exact source through the direct CAT boundary."""
        del loss_value
        torch.ops.CAT.compact_indexed_values_copy_out(
            current_batch["value"].gradient,
            active_indices,
            active_count,
            domain_size,
            exact_out,
            cat_setup["cat_fatal_selector_status"],
            cat_setup["cat_first_failed_step_device"],
            step,
        )

    def prepare_optimizer_state(selection: Any, exact_active: Any, estimate: Any, *, step: int) -> None:
        """Return the prepare optimizer state result for the supplied inputs."""
        del selection, exact_active, estimate, step

    def apply_update(selection: Any, exact_active: Any, estimate: Any, *, step: int) -> _StepResult:
        """Apply update to the supplied state."""
        with torch.no_grad():
            if runtime is None:
                del selection, estimate, step
                model.weight.view(-1).sub_(learning_rate * current_batch["value"].gradient)
                return _empty_update_result()
        del selection, exact_active, estimate, step
        raise CATConfigurationError("vine-d8 CAT updates are owned by CATStep.")

    cat_setup: dict[str, Any] = {}
    cat_step = None
    if config.cat is not None:
        cat_step = build_public_cat_step(
            config=config,
            model=model,
            forward_fn=cat_forward,
            loss_fn=loss,
            exact_fn=cat_exact,
            planned_steps=max_steps,
            recorder_factory=recorder_factory,
            setup_bindings=cat_setup,
        )
        runtime = cat_step
    return Workload(
        model=model,
        train_loader=batches,
        evaluation_loader=None,
        data_to_device=data_to_device,
        forward=forward,
        loss=loss,
        acquire_exact=acquire_exact,
        prepare_optimizer_state=prepare_optimizer_state,
        apply_update=apply_update,
        evaluator=None,
        cat_step=cat_step,
        cat_recorder=cat_setup.get("cat_recorder"),
        _model_provenance=(
            _model_applier_provenance(model, cat_setup["cat_optimiser"]) if cat_step is not None
            else _sgd_closure_provenance(model, (("weight", model.weight),), learning_rate)
        ),
        metadata={
            "protocol_id": "vine_d8_synthetic",
            "dataset": "GeneratedVineUpdate8",
            "flops_applicable": False,
            "generator_law": "fixed_depth_two_vine_d8_v1",
            "generator_id": "fixed_depth_two_vine_d8_v1",
            "generator_stream_digest": _stable_digest(
                {
                    "root_seed": root_seed,
                    "law": "fixed_depth_two_vine_d8_v1",
                    "steps": max_steps,
                    "stream_domain": "vine_truth",
                }
            ),
            "generator_covariance_digest": _stable_digest(
                {
                    "law": "fixed_depth_two_vine_d8_v1",
                    "dimension": 8,
                    "tree_depth": 2,
                    "marginal": "standard_normal",
                }
            ),
            "initial_parameter_state_digest": _tensor_digest(model.weight.detach()),
            "truth_revealed_after_application_only": True,
            "evaluation_steps": (255, 511, 767, 1023, 1279, 1535, 1791, 2047, 2303),
            "rng": {"child_stream_domains": ("vine_truth",)},
            "cat_runtime": runtime,
        },
    )


def _synthetic_dormant_values(
    runtime: Any,
    estimate: Any,
    dormant_update_buffer: torch.Tensor,
) -> torch.Tensor | None:
    """Return the estimator-owned dormant value alias for diagnostic inspection."""

    del runtime, dormant_update_buffer
    dormant = getattr(estimate, "dormant", None)
    if dormant is not None:
        return dormant.values
    if estimate.values is None:
        return None
    return estimate.values


def _generated_law_for_config(config: Any) -> GeneratorLaw:
    """Implement the generated law for config operation for the supplied inputs."""
    protocol_id = _protocol_id(config)
    try:
        return _GENERATED_PROTOCOLS[protocol_id]
    except KeyError as exc:
        raise ValueError(f"unsupported synthetic generated-gradient protocol: {protocol_id!r}") from exc


def _generator_id(law: GeneratorLaw) -> str:
    """Implement the generator id operation for the supplied inputs."""
    return "student_t_copula_nu5_v1" if law == "student_t_copula" else f"{law}_v1"


def _generated_stream_digest(batches: tuple[GeneratedGradientBatch, ...]) -> str:
    """Hash the planned ordered CPU FP32 vectors with their dimensions."""
    digest = hashlib.sha256(b"cat_synthetic_stream_fp32_le_v1\0")
    digest.update(struct.pack("<QQ", _SYNTHETIC_DIMENSION, len(batches)))
    for batch in batches:
        gradient = batch.gradient
        if gradient.device.type != "cpu" or gradient.dtype != torch.float32 or gradient.shape != (_SYNTHETIC_DIMENSION,):
            raise ValueError("generated stream requires CPU FP32 vectors of dimension 64")
        digest.update(struct.pack("<64f", *gradient.tolist()))
    return digest.hexdigest()


def _generated_covariance_digest(law: GeneratorLaw) -> str:
    """Hash the immutable known-law covariance as row-major little-endian FP64."""
    covariance = _analytic_gaussian_options_for_law(law).covariance
    digest = hashlib.sha256(b"cat_synthetic_covariance_fp64_le_v1\0")
    digest.update(struct.pack("<QQ", _SYNTHETIC_DIMENSION, _SYNTHETIC_DIMENSION))
    for row in covariance:
        digest.update(struct.pack("<64d", *row))
    return digest.hexdigest()


def _generated_covariance_identity(law: GeneratorLaw) -> Mapping[str, Any]:
    """Implement the generated covariance identity operation for the supplied inputs."""
    if law == "variance_only":
        return {
            "law": law,
            "dimension": _SYNTHETIC_DIMENSION,
            "diagonal_variance_min": 0.25,
            "diagonal_variance_max": 4.0,
        }
    if law == "quadratic_rank4":
        return {
            "law": law,
            "dimension": _SYNTHETIC_DIMENSION,
            "rank": 4,
            "basis": "0.5*cos((i+1)*(j+1)*pi/65)",
            "residual_variance": 0.01,
        }
    if law == "weak_toeplitz":
        return {
            "law": law,
            "dimension": _SYNTHETIC_DIMENSION,
            "ar1": 0.2,
            "innovation_variance": 0.96,
        }
    return {
        "law": law,
        "dimension": _SYNTHETIC_DIMENSION,
        "correlation": "toeplitz_0.7_abs_lag",
        "degrees_of_freedom": _STUDENT_DF,
        "marginal_cycle": ("student_t_df3", "lognormal_centered", "normal_mixture", "normal"),
    }


def _analytic_gaussian_options_for_law(law: GeneratorLaw) -> AnalyticGaussianOptions:
    """Return the immutable analytical covariance used by a Gaussian generator."""

    zero_mean = (0.0,) * _SYNTHETIC_DIMENSION
    if law == "variance_only":
        variances = tuple(
            0.25 + (4.0 - 0.25) * index / (_SYNTHETIC_DIMENSION - 1)
            for index in range(_SYNTHETIC_DIMENSION)
        )
        covariance = tuple(
            tuple(variances[row] if row == column else 0.0 for column in range(_SYNTHETIC_DIMENSION))
            for row in range(_SYNTHETIC_DIMENSION)
        )
    elif law == "quadratic_rank4":
        basis = tuple(
            tuple(
                0.5 * math.cos((row + 1) * (column + 1) * math.pi / 65.0)
                for column in range(4)
            )
            for row in range(_SYNTHETIC_DIMENSION)
        )
        covariance = tuple(
            tuple(
                sum(basis[row][rank] * basis[column][rank] for rank in range(4))
                + (0.01 if row == column else 0.0)
                for column in range(_SYNTHETIC_DIMENSION)
            )
            for row in range(_SYNTHETIC_DIMENSION)
        )
    elif law == "weak_toeplitz":
        covariance = tuple(
            tuple(0.2 ** abs(row - column) for column in range(_SYNTHETIC_DIMENSION))
            for row in range(_SYNTHETIC_DIMENSION)
        )
    else:
        raise CATConfigurationError(
            "known_law_conditional requires an analytical Gaussian synthetic generator law"
        )
    return AnalyticGaussianOptions(mean=zero_mean, covariance=covariance)


def _stable_digest(payload: Mapping[str, Any]) -> str:
    """Implement the stable digest operation for the supplied inputs."""
    from experiments.outputs import _strict_identity_value

    return hashlib.sha256(
        json.dumps(_strict_identity_value(payload), sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _tensor_digest(tensor: torch.Tensor) -> str:
    """Implement the tensor digest operation for the supplied inputs."""
    value = tensor.detach().contiguous().cpu()
    digest = hashlib.sha256()
    digest.update(str(tuple(value.shape)).encode("utf-8"))
    digest.update(str(value.dtype).encode("utf-8"))
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _derive_seed(root_seed: int, domain: str, *counters: int) -> int:
    """Use the repository-wide CAT_SEED ABI for synthetic stochastic domains."""

    return derive_seed(int(root_seed), domain, *map(int, counters))


def _uint64_le(value: int) -> bytes:
    """Implement the uint64 le operation for the supplied inputs."""
    integer = int(value)
    if integer < 0 or integer >= 2**64:
        raise ValueError(f"seed counter out of uint64 range: {value!r}")
    return integer.to_bytes(8, "little", signed=False)


def _numpy_rng(root_seed: int, domain: str, *counters: int) -> Any:
    """Implement the numpy rng operation for the supplied inputs."""
    return numpy_generator(root_seed, domain, *counters)


def _student_truth_rng(root_seed: int, step: int) -> Any:
    """Implement the student truth rng operation for the supplied inputs."""
    import numpy as np

    seed64 = _derive_seed(root_seed, "student_truth", step)
    seed128 = int.from_bytes(hashlib.sha256(_uint64_le(seed64)).digest()[:16], "little")
    return np.random.Generator(np.random.PCG64(seed128))


def _normal_cdf(value: float, *, mean: float = 0.0, std: float = 1.0) -> float:
    """Implement the normal cdf operation for the supplied inputs."""
    return 0.5 * (1.0 + math.erf((value - mean) / (std * math.sqrt(2.0))))


def _normal_ppf(probability: float) -> float:
    """Implement the normal ppf operation for the supplied inputs."""
    return _bisect_ppf(probability, _normal_cdf, lower=-8.0, upper=8.0, iterations=96)


def _mixture_normal_ppf(probability: float) -> float:
    """Implement the mixture normal ppf operation for the supplied inputs."""
    def cdf(value: float) -> float:
        """Return the cdf result for the supplied inputs."""
        return 0.5 * _normal_cdf(value, mean=-2.0, std=0.5) + 0.5 * _normal_cdf(
            value,
            mean=2.0,
            std=0.5,
        )

    return _bisect_ppf(probability, cdf, lower=-8.0, upper=8.0, iterations=48)


def _bisect_ppf(
    probability: float,
    cdf: Any,
    *,
    lower: float,
    upper: float,
    iterations: int,
) -> float:
    """Implement the bisect ppf operation for the supplied inputs."""
    if not 0.0 < probability < 1.0:
        raise ValueError(f"probability must be in (0, 1), got {probability!r}")
    lo = lower
    hi = upper
    for _ in range(iterations):
        mid = (lo + hi) / 2.0
        if cdf(mid) >= probability:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2.0


def _require_cuda_config(config: Any) -> None:
    """Implement the require cuda config operation for the supplied inputs."""
    device = getattr(_mapping_or_object_attr(config, "experiment"), "device", None)
    if device is None:
        experiment = _mapping_attr(config, "experiment")
        device = experiment.get("device") if experiment is not None else None
    if device != "cuda":
        raise RuntimeError(f"unsupported device {device!r}; synthetic workloads require CUDA")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for synthetic workloads; CPU fallback is unsupported")


def _torch_device(config: Any) -> torch.device:
    """Implement the torch device operation for the supplied inputs."""
    _require_cuda_config(config)
    return torch.device("cuda")


def _protocol_id(config: Any) -> str:
    """Implement the protocol id operation for the supplied inputs."""
    use_case_object = getattr(config, "use_case", None)
    protocol_id = getattr(use_case_object, "protocol_id", None)
    if isinstance(protocol_id, str):
        return protocol_id
    use_case = _mapping_attr(config, "use_case")
    if use_case is None or not isinstance(use_case.get("protocol_id"), str):
        raise ValueError("synthetic workload requires use_case.protocol_id")
    return use_case["protocol_id"]


def _root_seed(config: Any) -> int:
    """Implement the root seed operation for the supplied inputs."""
    experiment = _mapping_attr(config, "experiment")
    if experiment is not None and "seed" in experiment:
        return int(experiment["seed"])
    experiment_object = _mapping_or_object_attr(config, "experiment")
    if hasattr(experiment_object, "seed"):
        return int(experiment_object.seed)
    raise ValueError("synthetic workload requires experiment.seed")


def _active_ratio(config: Any) -> float:
    """Implement the active ratio operation for the supplied inputs."""
    cat = getattr(config, "cat", None)
    if cat is not None and getattr(cat, "active_ratio", None) is not None:
        return float(cat.active_ratio)
    raw = _mapping_attr(config, "raw")
    if raw is not None:
        name = str(raw.get("experiment", {}).get("name", ""))
        for ratio_text, ratio in (
            ("1of16", 1.0 / 16.0),
            ("1of8", 1.0 / 8.0),
            ("1of4", 1.0 / 4.0),
            ("1of2", 1.0 / 2.0),
            ("1of1", 1.0),
        ):
            if ratio_text in name:
                return ratio
    raise ValueError("synthetic workload requires CAT.active_ratio")


def _heavy_tail_snapshot_schedule(steps: int) -> dict[int, str]:
    """Return declared evaluation prefixes reached by this trajectory."""
    return {step: f"step_{step}" for step in range(256, steps + 1, 256)}


def _configured_steps(config: Any, *, default: int | None = None) -> int:
    """Resolve the one-epoch generated stream prefix."""
    training = _mapping_attr(config, "training")
    if training is None or training.get("epochs") != 1:
        raise ValueError("generated streams require exactly one epoch")
    resolved_horizon = getattr(config, "synthetic_horizon", None)
    if resolved_horizon is None:
        resolved_horizon = SYNTHETIC_HORIZON if default is None else default
    if type(resolved_horizon) is not int or resolved_horizon <= 0:
        raise ValueError("synthetic_horizon must be a positive integer")
    max_steps = training.get("max_steps", 0)
    if type(max_steps) is not int or max_steps < 0:
        raise ValueError("generated stream max_steps must be a non-negative integer")
    return min(max_steps, resolved_horizon) if max_steps else resolved_horizon


def _learning_rate(config: Any, *, default: float) -> float:
    """Implement the learning rate operation for the supplied inputs."""
    training = _mapping_attr(config, "training")
    if training is None:
        return default
    return float(training.get("learning_rate", default))


def _mapping_attr(config: Any, name: str) -> Mapping[str, Any] | None:
    """Implement the mapping attr operation for the supplied inputs."""
    value = getattr(config, name, None)
    if isinstance(value, Mapping):
        return value
    if is_dataclass(value):
        return vars(value)
    return None


def _mapping_or_object_attr(config: Any, name: str) -> Any:
    """Implement the mapping or object attr operation for the supplied inputs."""
    return getattr(config, name, None)


heavy_tail_snapshot_schedule = _heavy_tail_snapshot_schedule
configured_steps = _configured_steps
