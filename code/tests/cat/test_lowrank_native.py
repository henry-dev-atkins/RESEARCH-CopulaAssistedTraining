"""Native lowrank registration, workspace and no-fallback tests."""

from __future__ import annotations

import ast
import inspect
import math
import os
import tempfile
import sys
from pathlib import Path

import pytest
import torch

from cat.estimators.lowrank_diagonal import (
    LOWRANK_OBSERVE_F64_SLOTS,
    LOWRANK_OBSERVE_I64_SLOTS,
    LOWRANK_QUERY_F64_SLOTS,
    LOWRANK_QUERY_I64_SLOTS,
    LOWRANK_QUERY_JITTER_RETRY_FACT_SLOT,
    LowRankDiagonalEstimator,
)
from cat.kernels import build
from cat.kernels.registration import require_registered_ops
from cat.common import CATConfigurationError, CATSetupError
from cat.estimators.base import _EstimatorRuntime
from cat.options import EstimatorOptions, LowRankOptions, PSDOptions


pytestmark = pytest.mark.cuda


def _load_native() -> None:
    build.ensure_lowrank_extension_loaded(
        ".",
        os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions"),
    )


def _settings() -> dict[str, object]:
    return {
        "device": "cuda",
        "r_max": 1,
        "source_root": ".",
        "extension_build_dir": os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions"),
        "expected_warmup_observations": 0,
        "observation_history_capacity": 4,
    }


def _estimator(d: int = 8, **settings: object) -> LowRankDiagonalEstimator:
    merged = _settings()
    merged.update(settings)
    conditional_trace = bool(
        merged.get("write_conditional_trace", merged.get("write_conditional_variance", False))
    )
    unconditional_trace = bool(
        merged.get(
            "write_unconditional_trace",
            bool(merged.get("write_unconditional_variance", False)) and conditional_trace,
        )
    )
    rb_gain = bool(merged.get("write_rb_gain", conditional_trace and unconditional_trace))
    lowrank_names = {
        "r_max", "residual_abs_tol", "residual_rel_tol", "eig_tol", "eig_abs_tol",
        "projection_ridge", "reference_atol", "reference_rtol", "symmetry_atol",
        "expected_warmup_observations", "observation_history_capacity", "active_set_regime",
        "write_conditional_variance", "write_unconditional_variance",
        "write_conditional_trace", "write_unconditional_trace", "write_rb_gain",
    }
    psd_names = {
        "on_failure", "jitter_initial", "jitter_multiplier", "jitter_max", "d_min", "d_max",
        "condition_warn", "condition_fail", "solve_clamp_fraction_warn",
        "solve_clamp_fraction_fail", "cond_var_abs_tol", "cond_var_rel_tol",
        "project_small_matrices",
    }
    lowrank = LowRankOptions(**{name: value for name, value in merged.items() if name in lowrank_names})
    psd = PSDOptions(**{name: value for name, value in merged.items() if name in psd_names})
    runtime = _EstimatorRuntime(
        device=torch.device(str(merged["device"])),
        source_root=str(merged["source_root"]),
        extension_build_dir=str(merged["extension_build_dir"]),
        expected_warmup_observations=int(merged["expected_warmup_observations"]),
        warmup_steps_configured=(
            None
            if merged.get("warmup_steps_configured") is None
            else int(merged["warmup_steps_configured"])
        ),
        observation_history_capacity=int(merged["observation_history_capacity"]),
        active_set_regime=str(merged.get("active_set_regime", "may_be_partial")),
        conditional_variance=bool(merged.get("write_conditional_variance", False)),
        unconditional_variance=bool(merged.get("write_unconditional_variance", False)),
        conditional_trace=conditional_trace,
        unconditional_trace=unconditional_trace,
        gain=rb_gain,
        write_conditional_variance=bool(merged.get("write_conditional_variance", False)),
        write_unconditional_variance=bool(merged.get("write_unconditional_variance", False)),
        write_conditional_trace=conditional_trace,
        write_unconditional_trace=unconditional_trace,
        write_rb_gain=rb_gain,
    )
    return LowRankDiagonalEstimator(
        d,
        options=EstimatorOptions(name="lowrank_diagonal", lowrank=lowrank, psd=psd),
        runtime=runtime,
    )


def _count(value: int) -> torch.Tensor:
    return torch.tensor(value, dtype=torch.int64, device="cuda")


def _capacity_indices(prefix: list[int]) -> torch.Tensor:
    values = torch.arange(8, dtype=torch.int64, device="cuda")
    values[: len(prefix)] = torch.tensor(prefix, dtype=torch.int64, device="cuda")
    return values


def _capacity_values(prefix: list[float]) -> torch.Tensor:
    values = torch.zeros(8, dtype=torch.float32, device="cuda")
    values[: len(prefix)] = torch.tensor(prefix, dtype=torch.float32, device="cuda")
    return values


@pytest.mark.parametrize("dimension, rank", [(1, 0), (3, 1), (5, 2)])
def test_infeasible_lowrank_core_geometry_is_rejected_before_native_setup(
    monkeypatch: pytest.MonkeyPatch, dimension: int, rank: int
) -> None:
    """Reject fixed-width core geometries that cannot satisfy the native contract."""
    native_setup_called = False

    def fail_if_native_setup_is_called(*args: object, **kwargs: object) -> None:
        nonlocal native_setup_called
        native_setup_called = True
        raise AssertionError("native setup must not run for infeasible geometry")

    monkeypatch.setattr(build, "ensure_lowrank_extension_loaded", fail_if_native_setup_is_called)
    with pytest.raises(
        CATConfigurationError,
        match=r"(dimension > 1|2\*r_max \+ 1 < dimension)",
    ):
        _estimator(d=dimension, r_max=rank)
    assert not native_setup_called


def test_minimal_lowrank_core_geometry_is_constructible() -> None:
    """Keep the nearest valid geometry available without changing the fixed core width."""
    estimator = _estimator(d=2, r_max=0)

    assert estimator.dimension == 2
    assert estimator.r_max == 0


def test_rank32_nonzero_mean_query_keeps_required_psd_checks_with_bounded_cost() -> None:
    """The real sparse rank-32 query must keep PSD checks without serial-query cost."""
    _load_native()
    dimension = 7_850
    active_count = 785
    estimator = _estimator(
        d=dimension,
        r_max=32,
        expected_warmup_observations=32,
        observation_history_capacity=32,
    )
    estimator.D.fill_(1.0)
    estimator.U_storage.normal_(mean=0.0, std=0.01)
    estimator.factor_width.fill_(32)
    active = torch.arange(dimension, dtype=torch.int64, device="cuda")
    dormant = torch.arange(dimension, dtype=torch.int64, device="cuda")
    dormant[: dimension - active_count] += active_count
    active_count_device = _count(active_count)
    dormant_count_device = _count(dimension - active_count)
    exact = torch.randn(dimension, dtype=torch.float32, device="cuda")
    torch.cuda.synchronize()

    estimator.estimate(
        active,
        active_count_device,
        dormant,
        dormant_count_device,
        exact,
        step=0,
    )
    torch.cuda.synchronize()
    timings: list[float] = []
    for _ in range(3):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        estimator.estimate(
            active,
            active_count_device,
            dormant,
            dormant_count_device,
            exact,
            step=0,
        )
        end.record()
        end.synchronize()
        timings.append(float(start.elapsed_time(end)))

    assert int(estimator.fatal_estimator_status.item()) == 0
    assert int(estimator.query_i64[LOWRANK_QUERY_I64_SLOTS["solve_metrics_applicable"]].item()) == 1
    assert torch.isfinite(estimator.mean_out).all()
    assert min(timings) < 50.0


def test_compact_indexed_copy_reads_only_the_counted_prefix() -> None:
    """Poisoned suffix indices and source values are outside the native read set."""
    _load_native()
    source = torch.tensor([10.0, 20.0, 30.0, 40.0], dtype=torch.float32, device="cuda")
    indices = torch.tensor([2, -91, -92, -93], dtype=torch.int64, device="cuda")
    values_out = torch.full_like(source, -7.0)
    status = torch.zeros((), dtype=torch.int32, device="cuda")
    first_failed_step = torch.full((), -1, dtype=torch.int64, device="cuda")

    torch.ops.CAT.compact_indexed_values_copy_out(
        source,
        indices,
        _count(1),
        _count(4),
        values_out,
        status,
        first_failed_step,
        12,
    )
    torch.cuda.synchronize()

    assert int(status.item()) == 0
    assert int(first_failed_step.item()) == -1
    torch.testing.assert_close(values_out, torch.tensor([30.0, -7.0, -7.0, -7.0], device="cuda"))


def test_compact_indexed_copy_reports_invalid_counted_index_on_device() -> None:
    """Invalid counted metadata sets the device status and first failed step without host reads."""
    _load_native()
    source = torch.tensor([10.0, 20.0, 30.0, 40.0], dtype=torch.float32, device="cuda")
    indices = torch.tensor([2, 4, -92, -93], dtype=torch.int64, device="cuda")
    values_out = torch.full_like(source, -7.0)
    status = torch.zeros((), dtype=torch.int32, device="cuda")
    first_failed_step = torch.full((), -1, dtype=torch.int64, device="cuda")

    torch.ops.CAT.compact_indexed_values_copy_out(
        source,
        indices,
        _count(2),
        _count(4),
        values_out,
        status,
        first_failed_step,
        19,
    )
    torch.cuda.synchronize()

    assert int(status.item()) == 4
    assert int(first_failed_step.item()) == 19
    assert torch.all(values_out == -7.0)


def test_adam_prepare_writes_only_step_and_group_denominators() -> None:
    """Adam preparation advances persistent scalar state and writes per-parameter denominators."""
    _load_native()
    step = torch.zeros(3, dtype=torch.float64, device="cuda")
    group_membership = torch.tensor([0, 1, 0], dtype=torch.int64, device="cuda")
    denominators = torch.zeros((3, 2), dtype=torch.float64, device="cuda")
    fatal_selector_status = torch.zeros((), dtype=torch.int32, device="cuda")
    fatal_estimator_status = torch.zeros((), dtype=torch.int32, device="cuda")

    torch.ops.CAT.adam_prepare_step_(
        step,
        group_membership,
        2,
        0.9,
        0.99,
        denominators,
        0,
        fatal_selector_status,
        fatal_estimator_status,
    )
    torch.cuda.synchronize()

    expected = torch.tensor(
        [[0.1, 0.01], [0.1, 0.01], [0.1, 0.01]], dtype=torch.float64, device="cuda"
    )
    torch.testing.assert_close(step, torch.ones(3, dtype=torch.float64, device="cuda"))
    torch.testing.assert_close(denominators, expected)
    assert int(fatal_selector_status.item()) == 0
    assert int(fatal_estimator_status.item()) == 0


def test_indexed_adam_processes_only_its_counted_parameter_segment() -> None:
    """Indexed Adam uses the segment offset and count, then leaves time and other coordinates alone."""
    _load_native()
    param = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32, device="cuda")
    exp_avg = torch.zeros(4, dtype=torch.float32, device="cuda")
    exp_avg_sq = torch.zeros(4, dtype=torch.float32, device="cuda")
    step = torch.ones((), dtype=torch.float64, device="cuda")
    denominators = torch.tensor([0.1, 0.01], dtype=torch.float64, device="cuda")
    global_indices = torch.tensor([10, 12, -91, -92], dtype=torch.int64, device="cuda")
    update = torch.tensor([99.0, 2.0, float("nan"), float("nan")], dtype=torch.float32, device="cuda")
    clip_scale = torch.ones((), dtype=torch.float64, device="cuda")
    fatal_selector_status = torch.zeros((), dtype=torch.int32, device="cuda")
    fatal_estimator_status = torch.zeros((), dtype=torch.int32, device="cuda")
    segment_descriptor = torch.tensor([[1, 1], [0, 0]], dtype=torch.int64, device="cuda")

    torch.ops.CAT.compact_indexed_adamw_update_trusted_(
        param,
        exp_avg,
        exp_avg_sq,
        step,
        denominators,
        global_indices,
        update,
        10,
        14,
        0.1,
        0.0,
        0.9,
        0.99,
        1.0e-8,
        clip_scale,
        fatal_selector_status,
        fatal_estimator_status,
        segment_descriptor,
        0,
        False,
    )
    torch.cuda.synchronize()

    assert int(fatal_selector_status.item()) == 0
    assert int(fatal_estimator_status.item()) == 0
    torch.testing.assert_close(param, torch.tensor([1.0, 2.0, 2.9, 4.0], device="cuda"), atol=1.0e-6, rtol=0.0)
    torch.testing.assert_close(exp_avg, torch.tensor([0.0, 0.0, 0.2, 0.0], device="cuda"))
    torch.testing.assert_close(exp_avg_sq, torch.tensor([0.0, 0.0, 0.04, 0.0], device="cuda"))
    assert float(step.item()) == 1.0


def _set_query_state(estimator: LowRankDiagonalEstimator, *, clamp_one_active: bool = False) -> None:
    with torch.no_grad():
        estimator.mu.zero_()
        estimator.D.fill_(2.0)
        if clamp_one_active:
            estimator.D[0] = 0.5
        estimator.U_storage.fill_(0.0)
        estimator.U_storage[:, 0] = torch.linspace(0.05, 0.4, 8, dtype=torch.float32, device="cuda")
        estimator.factor_width.fill_(1)


def _direct_query(
    estimator: LowRankDiagonalEstimator,
    *,
    solve_clamp_fraction_warn: float = 0.1,
    solve_clamp_fraction_fail: float = 1.0,
    solve_failure_policy: int = 0,
    d_min: float = 1.0,
    jitter_max: float = 1.0,
    condition_fail: float = 1.0e12,
    write_mean: bool = True,
    write_conditional_variance: bool = False,
    write_unconditional_variance: bool = False,
    write_conditional_trace: bool = False,
    write_unconditional_trace: bool = False,
    write_rb_gain: bool = False,
    step: int = 0,
    active_count: int = 4,
    dormant_count: int = 4,
    g_a_override: torch.Tensor | None = None,
    tensor_overrides: dict[str, torch.Tensor] | None = None,
    symmetry_atol: float = 1.0e-5,
    reference_rtol: float = 1.0e-4,
) -> None:
    tensors = tensor_overrides or {}

    def get(name: str, default: torch.Tensor) -> torch.Tensor:
        return tensors.get(name, default)
    A = _capacity_indices([0, 1, 2, 3])
    S = _capacity_indices([4, 5, 6, 7])
    torch.ops.CAT.lowrank_posterior_compact_values_out(
        get("D", estimator.D),
        get("U_storage", estimator.U_storage),
        get("mu", estimator.mu),
        get("factor_width", estimator.factor_width),
        get("A", A),
        get("active_count", _count(active_count)),
        get("S", S),
        get("dormant_count", _count(dormant_count)),
        (
            get("g_A", g_a_override)
            if g_a_override is not None
            else (
                get(
                    "g_A",
                    torch.arange(8, dtype=torch.float32, device="cuda")
                    if write_mean
                    else estimator.zero_length_query_output,
                )
            )
        ),
        0.0,
        d_min,
        10.0,
        symmetry_atol,
        reference_rtol,
        solve_failure_policy,
        1.0e-6,
        10.0,
        jitter_max,
        1.0e8,
        condition_fail,
        solve_clamp_fraction_warn,
        solve_clamp_fraction_fail,
        1.0e-6,
        1.0e-5,
        True,
        write_mean,
        write_conditional_variance,
        write_unconditional_variance,
        write_conditional_trace,
        write_unconditional_trace,
        write_rb_gain,
        get("mean_out", estimator.mean_out if write_mean else estimator.zero_length_query_output),
        get("conditional_out", estimator.conditional_out if estimator.conditional_out.numel() else estimator.zero_length_query_output),
        get("unconditional_out", estimator.unconditional_out if estimator.unconditional_out.numel() else estimator.zero_length_query_output),
        get("query_i64", estimator.query_i64),
        get("query_f64", estimator.query_f64),
        get("fatal_selector_status", estimator.fatal_selector_status),
        get("fatal_estimator_status", estimator.fatal_estimator_status),
        get("query_operation_facts", estimator.query_operation_facts),
        get("query_flops", estimator.query_flops),
        get("query_measurement_error", estimator.query_measurement_error),
        get("query_first_failed_step", estimator.query_first_failed_step),
        step,
        get("algorithm_workspace", estimator.query_workspace),
        get("solver_workspace", estimator.query_solver_workspace),
    )
    torch.cuda.synchronize()


@pytest.fixture(scope="session")
def symmetry_kernels():
    """Compile bindings to the production query kernels in an isolated build directory."""
    from torch.utils.cpp_extension import load_inline

    root = Path(os.environ["TORCH_EXTENSIONS_DIR"]).resolve()
    if not root.is_relative_to((Path(__file__).resolve().parents[2] / "temp").resolve()):
        raise ValueError("TORCH_EXTENSIONS_DIR must be inside repository temp")
    build_dir = Path(tempfile.mkdtemp(prefix="symmetry_test_extension_", dir=root))
    build._prepare_native_build_environment()
    _, cuda_flags = build._release_optimisation_flags()
    source_path = (Path(__file__).resolve().parents[2] / "src/cat/kernels/cuda/estimation.cu").as_posix()
    cuda_source = r'''
#include "SOURCE_PATH"

void symmetry(at::Tensor matrix, at::Tensor selector, at::Tensor status,
              at::Tensor facts, at::Tensor error, double atol, double rtol) {
  auto dormant_count = at::full({}, matrix.size(0),
                                matrix.options().dtype(at::kLong));
  cat::lowrank::validate_and_symmetrise_query_matrix_kernel<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>(
      matrix.data_ptr<double>(), selector.data_ptr<int>(), status.data_ptr<int>(),
      dormant_count.data_ptr<long long>(), atol, rtol,
      reinterpret_cast<long long*>(facts.data_ptr<int64_t>()),
      reinterpret_cast<long long*>(error.data_ptr<int64_t>()), matrix.size(0));
}

void builder(at::Tensor D, at::Tensor U, at::Tensor mu, at::Tensor A,
             at::Tensor active_count, at::Tensor dormant_count, at::Tensor g,
             at::Tensor matrix, at::Tensor rhs, at::Tensor qi, at::Tensor qf,
             at::Tensor facts, at::Tensor error, at::Tensor selector, at::Tensor status) {
  const auto rank = U.size(1);
  cat::lowrank::build_small_system_kernel<<<rank * (rank + 1), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      D.data_ptr<float>(), U.data_ptr<float>(), mu.data_ptr<float>(),
      reinterpret_cast<const long long*>(A.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(active_count.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(dormant_count.data_ptr<int64_t>()),
      g.data_ptr<float>(), true, 0.0, 1.0, 10.0, 0.1, 1.0,
      matrix.data_ptr<double>(), rhs.data_ptr<double>(),
      reinterpret_cast<long long*>(qi.data_ptr<int64_t>()), qf.data_ptr<double>(),
      reinterpret_cast<long long*>(facts.data_ptr<int64_t>()),
      reinterpret_cast<long long*>(error.data_ptr<int64_t>()),
      selector.data_ptr<int>(), status.data_ptr<int>(), rank);
}
'''.replace("SOURCE_PATH", source_path)
    return load_inline(
        name="cat_symmetry_test_kernels",
        cpp_sources="""
void symmetry(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, double, double);
void builder(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor,
             at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor,
             at::Tensor, at::Tensor, at::Tensor);
""",
        cuda_sources=cuda_source,
        functions=["symmetry", "builder"],
        extra_cuda_cflags=cuda_flags,
        extra_ldflags=build._cusolver_link_flags(),
        build_directory=str(build_dir),
        with_cuda=True,
    )


def _symmetry_reference(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute CUDA norms for finite matrices bounded by 1e200, up to order three."""
    assert matrix.device.type == "cuda" and matrix.dtype == torch.float64
    assert matrix.ndim == 2 and matrix.shape[0] == matrix.shape[1] and matrix.shape[0] <= 3
    assert torch.isfinite(matrix).all().item()
    assert (matrix.abs().max() <= 1.0e200).item()
    difference = matrix - matrix.T
    assert torch.isfinite(difference).all().item()
    matrix_scale = matrix.abs().max()
    residual_scale = difference.abs().max()
    safe_matrix_scale = torch.where(matrix_scale == 0, torch.ones_like(matrix_scale), matrix_scale)
    safe_residual_scale = torch.where(residual_scale == 0, torch.ones_like(residual_scale), residual_scale)
    norm = matrix_scale * torch.linalg.vector_norm(matrix / safe_matrix_scale)
    residual = residual_scale * torch.linalg.vector_norm(difference / safe_residual_scale)
    assert torch.isfinite(norm).item() and torch.isfinite(residual).item()
    return residual, norm


@pytest.mark.parametrize(
    "values,atol,rtol,passes",
    [
        ([[0.0, 1.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], 2.0, 0.0, True),
        ([[0.0, 1.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], math.nextafter(2.0, 0.0), 0.0, False),
        ([[0.0, 1.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], math.nextafter(2.0, math.inf), 0.0, True),
        ([[0.0, 0.0], [0.0, 0.0]], 0.0, 0.0, True),
        ([[100.0, 1.0], [0.0, 100.0]], 0.0, 0.02, True),
        ([[0.0, 0.5, 0.5], [0.0, 0.0, 0.5], [0.0, 0.0, 0.0]], 0.75, 0.0, False),
        ([[1.0, 0.25, 2.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], 0.5, 0.0, False),
        ([[1.0, 2.0], [2.0, 4.0]], 0.0, 0.0, True),
        ([[1.0e150, 1.0e-150], [1.0e-150, 1.0e-150]], 0.0, 0.0, True),
        ([[0.0, 1.0e-200], [0.0, 0.0]], 1.0e-200, 0.0, False),
        ([[1.0e200, 1.0e190], [0.0, 1.0e200]], 0.0, 2.0e-10, True),
    ],
)
def test_symmetry_whole_matrix_reference(symmetry_kernels, values, atol, rtol, passes) -> None:
    """The production kernel classifies the original matrix and preserves rejection bytes."""
    original = torch.tensor(values, dtype=torch.float64, device="cuda")
    residual, norm = _symmetry_reference(original)
    threshold = atol + rtol * norm
    assert torch.isfinite(threshold).item()
    assert bool((residual <= threshold).item()) is passes
    matrix = original.clone()
    selector = torch.zeros((), dtype=torch.int32, device="cuda")
    status = torch.zeros_like(selector)
    facts = torch.zeros(64, dtype=torch.int64, device="cuda")
    error = torch.zeros((), dtype=torch.int64, device="cuda")
    symmetry_kernels.symmetry(matrix, selector, status, facts, error, atol, rtol)
    torch.cuda.synchronize()
    assert status.item() == (0 if passes else 34)
    assert facts[10].item() == int(passes)
    if passes:
        torch.testing.assert_close(matrix, 0.5 * (original + original.T), rtol=0.0, atol=0.0)
    else:
        assert torch.equal(matrix.view(torch.int64), original.view(torch.int64))


@pytest.mark.parametrize("position", ((0, 0), (0, 1)))
@pytest.mark.parametrize("bits", (0x7FF8000000000042, 0x7FF0000000000000, -0x0010000000000000))
def test_symmetry_nonfinite_rejected_without_mutation(symmetry_kernels, position, bits) -> None:
    """Reject every nonfinite position without changing any original bit."""
    matrix = torch.zeros((2, 2), dtype=torch.float64, device="cuda")
    matrix.view(torch.int64)[position] = bits
    before = matrix.clone()
    selector = torch.zeros((), dtype=torch.int32, device="cuda")
    status = torch.zeros_like(selector)
    facts = torch.zeros(64, dtype=torch.int64, device="cuda")
    error = torch.zeros((), dtype=torch.int64, device="cuda")
    symmetry_kernels.symmetry(matrix, selector, status, facts, error, 1.0, 1.0)
    torch.cuda.synchronize()
    assert status.item() == 34
    assert facts[10].item() == 0
    assert torch.equal(matrix.view(torch.int64), before.view(torch.int64))


@pytest.mark.parametrize(
    "case,atol_factor,rtol,passes",
    [("mixed", 0, 0.0, False), ("mixed", 1, 0.0, False),
     ("mixed", 2, 0.0, True), ("opposite_max", 0, 1.0, False),
     ("opposite_max", 0, 4.0, True), ("tiny_average", 8, 0.0, True),
     ("positive_max", 0, 0.0, True), ("negative_max", 0, 0.0, True)],
)
def test_symmetry_finite_extreme_range(symmetry_kernels, case, atol_factor, rtol, passes) -> None:
    """Check analytic classifications and exact outputs at FP64 extremes."""
    maximum = sys.float_info.max
    unit = math.ulp(0.0)
    examples = {
        "mixed": [[maximum, unit], [0.0, 0.0]],
        "opposite_max": [[0.0, maximum], [-maximum, 0.0]],
        "tiny_average": [[0.0, 3 * unit], [-unit, 0.0]],
        "positive_max": [[0.0, maximum], [maximum, 0.0]],
        "negative_max": [[0.0, -maximum], [-maximum, 0.0]],
    }
    matrix = torch.tensor(examples[case], dtype=torch.float64, device="cuda")
    before = matrix.clone()
    selector = torch.zeros((), dtype=torch.int32, device="cuda")
    status = torch.zeros_like(selector)
    facts = torch.zeros(64, dtype=torch.int64, device="cuda")
    error = torch.zeros((), dtype=torch.int64, device="cuda")
    symmetry_kernels.symmetry(matrix, selector, status, facts, error, atol_factor * unit, rtol)
    torch.cuda.synchronize()
    assert status.item() == (0 if passes else 34)
    assert facts[10].item() == int(passes)
    if not passes:
        assert torch.equal(matrix.view(torch.int64), before.view(torch.int64))
    else:
        expected = before.clone()
        if case in ("mixed", "opposite_max"):
            expected[0, 1] = expected[1, 0] = 0.0
        elif case == "tiny_average":
            expected[0, 1] = expected[1, 0] = unit
        assert torch.equal(matrix.view(torch.int64), expected.view(torch.int64))


@pytest.mark.parametrize("selector_status,estimator_status", [(7, 0), (0, 73), (7, 73)])
def test_symmetry_preexisting_status_preserves_matrix(symmetry_kernels, selector_status, estimator_status) -> None:
    """Existing selector and estimator failures prevent all symmetry writes."""
    matrix = torch.tensor([[1.0, 1.0], [0.0, 1.0]], dtype=torch.float64, device="cuda")
    before = matrix.clone()
    selector = torch.tensor(selector_status, dtype=torch.int32, device="cuda")
    status = torch.tensor(estimator_status, dtype=torch.int32, device="cuda")
    facts = torch.zeros(64, dtype=torch.int64, device="cuda")
    error = torch.zeros((), dtype=torch.int64, device="cuda")
    symmetry_kernels.symmetry(matrix, selector, status, facts, error, 0.0, 0.0)
    torch.cuda.synchronize()
    assert selector.item() == selector_status
    assert status.item() == estimator_status
    assert facts[10].item() == 0
    assert torch.equal(matrix.view(torch.int64), before.view(torch.int64))


def test_symmetry_connected_query_preserves_committed_covariance(symmetry_kernels) -> None:
    """The real builder supplies the same rejected matrix to the native query."""
    estimator = _estimator(r_max=2, symmetry_atol=0.0, reference_rtol=0.0)
    estimator.D.fill_(3.0)
    estimator.mu.zero_()
    estimator.U_storage.zero_()
    estimator.U_storage[0] = torch.tensor([1.1, 1.2], device="cuda")
    estimator.factor_width.fill_(2)
    matrix = torch.empty((2, 2), dtype=torch.float64, device="cuda")
    rhs = torch.empty(2, dtype=torch.float64, device="cuda")
    selector = torch.zeros_like(estimator.fatal_selector_status)
    status = torch.zeros_like(estimator.fatal_estimator_status)
    facts = torch.zeros_like(estimator.query_operation_facts)
    error = torch.zeros_like(estimator.query_measurement_error)
    active = _capacity_indices([0])
    dormant = _capacity_indices([1, 2, 3, 4, 5, 6, 7])
    symmetry_kernels.builder(estimator.D, estimator.U_storage, estimator.mu, active,
                             _count(1), _count(7), torch.arange(8, dtype=torch.float32, device="cuda"),
                             matrix, rhs, torch.zeros_like(estimator.query_i64),
                             torch.zeros_like(estimator.query_f64), facts, error, selector, status)
    torch.cuda.synchronize()
    assert status.item() == 0
    raw = matrix.clone()
    residual, norm = _symmetry_reference(raw)
    assert torch.isfinite(norm).item() and torch.isfinite(residual).item() and residual.item() > 0.0
    committed = {name: getattr(estimator, name).clone() for name in ("D", "U_storage", "factor_width", "mu")}
    assert estimator.query_first_failed_step.item() == -1
    _direct_query(estimator, active_count=1, dormant_count=7, symmetry_atol=0.0, reference_rtol=0.0,
                  step=13, tensor_overrides={"A": active, "S": dormant})
    assert estimator.fatal_estimator_status.item() == 34
    assert estimator.query_first_failed_step.item() == 13
    assert estimator.query_operation_facts[:4].tolist() == [1, 7, 2, 0]
    assert estimator.query_operation_facts[10].item() == 0
    actual = estimator.query_solver_workspace[:32].view(torch.float64).reshape(2, 2)
    assert torch.equal(actual.view(torch.int64), raw.view(torch.int64))
    for name, before in committed.items():
        assert torch.equal(getattr(estimator, name).reshape(-1).view(torch.uint8),
                           before.reshape(-1).view(torch.uint8)), name
    estimator.fatal_estimator_status.fill_(73)
    _direct_query(estimator, active_count=1, dormant_count=7, symmetry_atol=0.0, reference_rtol=0.0,
                  step=14, tensor_overrides={"A": active, "S": dormant})
    assert estimator.fatal_estimator_status.item() == 73
    assert estimator.query_first_failed_step.item() == 13
    assert estimator.query_operation_facts[10].item() == 0
    for name, before in committed.items():
        assert torch.equal(getattr(estimator, name).reshape(-1).view(torch.uint8),
                           before.reshape(-1).view(torch.uint8)), name


@pytest.mark.parametrize("case", ("mean", "all", "empty", "zero_rank", "rescue"))
def test_symmetry_query_flops_match_spec(case: str) -> None:
    """Count real query branches using the fixed symmetry and trace ledger."""
    if case == "rescue":
        estimator = _estimator(r_max=3)
        estimator.D.fill_(2.0)
        estimator.mu.zero_()
        estimator.U_storage.zero_()
        estimator.U_storage[:, 0] = torch.linspace(0.1, 0.8, 8, device="cuda")
        estimator.factor_width.fill_(1)
        committed = {name: getattr(estimator, name).clone()
                     for name in ("D", "mu", "U_storage", "factor_width")}
        active = _capacity_indices([0, 1, 2, 3])
        dormant = torch.arange(8, dtype=torch.int64, device="cuda")
        dormant[:4] = torch.tensor([4, 5, 6, 7], dtype=torch.int64, device="cuda")
        active_count = _count(4)
        dormant_count = _count(4)
        empty = estimator.zero_length_query_output
        torch.ops.CAT.lowrank_posterior_compact_values_out(
            estimator.D, estimator.U_storage, estimator.mu, estimator.factor_width,
            active, active_count, dormant, dormant_count,
            torch.arange(8, dtype=torch.float32, device="cuda"),
            0.0, 1.0, 10.0, 1.0e-5, 1.0e-4, 1,
            100.0, 10.0, 100.0, 1.0, 1.05,
            0.1, 1.0, 1.0e-6, 1.0e-5, True,
            True, False, False, False, False, False,
            estimator.mean_out, empty, empty, estimator.query_i64, estimator.query_f64,
            estimator.fatal_selector_status, estimator.fatal_estimator_status,
            estimator.query_operation_facts, estimator.query_flops,
            estimator.query_measurement_error, estimator.query_first_failed_step, 0,
            estimator.query_workspace, estimator.query_solver_workspace,
        )
        torch.cuda.synchronize()
        facts = estimator.query_operation_facts.cpu().tolist()
        assert facts[1:4] == [4, 3, 1]
        assert facts[9:16] == [1, 1, 2, 2, 3, 0, 0]
        assert estimator.fatal_estimator_status.item() == 0
        assert estimator.query_measurement_error.cpu().tolist() == [0, 0, 0, 0]
        assert estimator.query_f64[2].item() == 100.0
        # The accepted candidate uses one jitter retry. The condition estimate
        # contributes one realised arithmetic FLOP fact.
        from cat.flops import lowrank_conditional_query_flops

        expected = lowrank_conditional_query_flops(
            active=4,
            dormant=4,
            rank=3,
            request_mean=True,
            rescue_count=1,
            eigen_floor_rescue_count=0,
            jitter_retry_count=1,
            rescue_arithmetic_flops=1,
            jitter_initial=1.0e-4,
            jitter_multiplier=10.0,
            jitter_max=100.0,
            psd_jitter_used_last=1.0e-4,
        )
        assert estimator.query_flops.item() == expected
        for name, before in committed.items():
            assert torch.equal(getattr(estimator, name), before)
        return
    request_all = case in {"all", "zero_rank"}
    rank = 0 if case == "zero_rank" else 2
    estimator = _estimator(r_max=rank, write_conditional_variance=request_all,
                           write_unconditional_variance=request_all,
                           write_conditional_trace=request_all,
                           write_unconditional_trace=request_all, write_rb_gain=request_all)
    estimator.D.fill_(2.0)
    estimator.mu.zero_()
    estimator.U_storage.zero_()
    if rank:
        estimator.U_storage[:, 0] = torch.linspace(0.05, 0.4, 8, device="cuda")
        estimator.factor_width.fill_(1)
    _direct_query(estimator, write_conditional_variance=request_all,
                  write_unconditional_variance=request_all,
                  write_conditional_trace=request_all,
                  write_unconditional_trace=request_all, write_rb_gain=request_all,
                  active_count=8 if case == "empty" else 4,
                  dormant_count=0 if case == "empty" else 4)
    assert estimator.fatal_estimator_status.item() == 0
    assert estimator.query_operation_facts[10].item() == int(rank > 0 and case != "empty")
    assert estimator.query_operation_facts[11].item() == int(rank > 0 and case != "empty")
    assert estimator.query_measurement_error.cpu().tolist() == [0, 0, 0, 0]
    expected = {"mean": 111, "all": 186, "empty": 0, "zero_rank": 7}
    assert estimator.query_flops.item() == expected[case]


@pytest.mark.parametrize(
    "case,conditional_trace,unconditional_trace,gain,dormant,expected",
    [
        ("none", False, False, False, 4, 0),
        ("conditional", True, False, False, 4, 3),
        ("unconditional", False, True, False, 4, 3),
        ("both", True, True, False, 4, 6),
        ("both_gain", True, True, True, 4, 7),
        ("single", True, True, True, 1, 1),
        ("empty", True, True, True, 0, 0),
        ("failed", True, True, True, 4, 0),
    ],
    ids=lambda value: value if isinstance(value, str) else None,
)
def test_zero_rank_query_trace_flops(
    case, conditional_trace, unconditional_trace, gain, dormant, expected
) -> None:
    """Count only executed trace reductions and gain for a rank-zero query."""
    from cat.flops import lowrank_conditional_query_flops

    estimator = _estimator(
        r_max=0, write_conditional_variance=True, write_unconditional_variance=True,
        write_conditional_trace=conditional_trace, write_unconditional_trace=unconditional_trace,
        write_rb_gain=gain,
    )
    estimator.D.fill_(2.0)
    estimator.mu.copy_(torch.arange(8, dtype=torch.float32, device="cuda"))
    estimator.mean_out.fill_(-7.0)
    estimator.conditional_out.fill_(-7.0)
    estimator.unconditional_out.fill_(-7.0)
    if case == "failed":
        estimator.fatal_estimator_status.fill_(73)
    active = 8 - dormant
    _direct_query(
        estimator, active_count=active, dormant_count=dormant,
        write_conditional_variance=True, write_unconditional_variance=True,
        write_conditional_trace=conditional_trace, write_unconditional_trace=unconditional_trace,
        write_rb_gain=gain,
        tensor_overrides={"A": _capacity_indices(list(range(active))),
                          "S": _capacity_indices(list(range(active, 8)))},
    )
    failed = case == "failed"
    assert estimator.fatal_estimator_status.item() == (73 if failed else 0)
    assert estimator.query_measurement_error.cpu().tolist() == [0, 0, 0, 0]
    facts = estimator.query_operation_facts.cpu().tolist()
    assert facts[:4] == [active, dormant, 0, int(dormant > 0 and not failed)]
    assert facts[9:18] == [0] * 9
    if dormant and not failed:
        assert (facts[21] > 0) is conditional_trace
        assert (facts[22] > 0) is unconditional_trace
        assert (facts[23] > 0) is gain
        assert torch.equal(estimator.mean_out[:dormant], estimator.mu[active:])
        assert torch.equal(estimator.conditional_out[:dormant], estimator.D[active:])
        assert torch.equal(estimator.unconditional_out[:dormant], estimator.D[active:])
    else:
        assert facts[21:24] == [0, 0, 0]
        assert torch.all(estimator.mean_out == -7.0).item()
        assert torch.all(estimator.conditional_out == -7.0).item()
        assert torch.all(estimator.unconditional_out == -7.0).item()
    trace = 2.0 * dormant if dormant and not failed else 0.0
    for field, requested in (("conditional_variance_trace_last", conditional_trace),
                             ("unconditional_variance_trace_last", unconditional_trace)):
        assert estimator.query_f64[LOWRANK_QUERY_F64_SLOTS[field]].item() == (trace if requested else 0.0)
    assert estimator.query_f64[LOWRANK_QUERY_F64_SLOTS["rb_gain_proxy_last"]].item() == 0.0
    if not failed:
        assert lowrank_conditional_query_flops(
            active=active, dormant=dormant, rank=0,
            request_conditional_variance=True, request_conditional_trace=conditional_trace,
            request_unconditional_norm=True, request_unconditional_trace=unconditional_trace,
            request_gain=gain,
        ) == expected
    assert estimator.query_flops.item() == expected


def _direct_observe(
    estimator: LowRankDiagonalEstimator,
    *,
    mu: torch.Tensor | None = None,
    diagonal: torch.Tensor | None = None,
    g_a: torch.Tensor | None = None,
    observe_i64: torch.Tensor | None = None,
    tensor_overrides: dict[str, torch.Tensor] | None = None,
) -> None:
    """Call the registered observation op without Python-side ABI checks."""
    d = estimator.dimension
    tensors = tensor_overrides or {}

    def get(name: str, default: torch.Tensor) -> torch.Tensor:
        return tensors.get(name, default)
    torch.ops.CAT.lowrank_observe_active_compact_out(
        get("mu", estimator.mu if mu is None else mu),
        get("D", estimator.D if diagonal is None else diagonal),
        get("U_storage", estimator.U_storage),
        get("factor_width", estimator.factor_width),
        get("observation_count", estimator.observation_count_device),
        get("observe_i64", estimator.observe_i64 if observe_i64 is None else observe_i64),
        get("observe_f64", estimator.observe_f64),
        get("history_count", estimator.history_count),
        get("history_pending_index", estimator.history_pending_index),
        get("history_epoch", estimator.history_epoch),
        get("history_sequence_base", estimator.history_sequence_base),
        get("history_sequence", estimator.history_sequence),
        get("history_negative_rows", estimator.history_negative_rows),
        get("rank_projection_block_fidelity", estimator.rank_projection_block_fidelity),
        get("fatal_selector_status", estimator.fatal_selector_status),
        get("fatal_estimator_status", estimator.fatal_estimator_status),
        get("A", torch.arange(d, dtype=torch.int64, device="cuda")),
        get("active_count", _count(d)),
        get("g_A", torch.arange(d, dtype=torch.float32, device="cuda") if g_a is None else g_a),
        estimator.expected_warmup_observations_device,
        estimator.r_max,
        1.0e12,
        1.0e-6,
        1.0e-8,
        1.0e-4,
        1.0e-4,
        get("observe_operation_facts", estimator.observe_operation_facts),
        get("observe_flops", estimator.observe_flops),
        get("observe_measurement_error", estimator.observe_measurement_error),
        get("observe_first_failed_step", estimator.observe_first_failed_step),
        0,
        get("algorithm_workspace", estimator.observation_workspace),
        get("solver_workspace", estimator.signed_core_workspace),
    )


def _writable_snapshot(estimator: LowRankDiagonalEstimator) -> dict[str, torch.Tensor]:
    return {
        name: getattr(estimator, name).clone()
        for name in (
            "mu",
            "D",
            "U_storage",
            "factor_width",
            "observation_count_device",
            "observe_i64",
            "observe_f64",
            "rank_projection_block_fidelity",
            "fatal_selector_status",
            "fatal_estimator_status",
            "observation_workspace",
            "signed_core_workspace",
            "mean_out",
            "conditional_out",
            "unconditional_out",
            "query_i64",
            "query_f64",
            "query_workspace",
            "query_solver_workspace",
        )
    }


def _assert_snapshot_unchanged(
    estimator: LowRankDiagonalEstimator, snapshot: dict[str, torch.Tensor]
) -> None:
    torch.cuda.synchronize()
    for name, before in snapshot.items():
        assert torch.equal(getattr(estimator, name), before), name


def _overlapping_views(
    lhs: torch.Tensor, rhs: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return two aligned views sharing one backing allocation and its snapshot."""
    assert lhs.numel() > 0 and rhs.numel() > 0
    bytes_required = max(lhs.numel() * lhs.element_size(), rhs.numel() * rhs.element_size())
    backing = torch.empty(bytes_required, dtype=torch.uint8, device=lhs.device)

    def view_like(template: torch.Tensor) -> torch.Tensor:
        byte_count = template.numel() * template.element_size()
        return backing[:byte_count].view(template.dtype).reshape(template.shape)

    return view_like(lhs), view_like(rhs), backing, backing.clone()


def _observation_overlap_tensors(estimator: LowRankDiagonalEstimator) -> dict[str, torch.Tensor]:
    return {
        "mu": estimator.mu,
        "D": estimator.D,
        "U_storage": estimator.U_storage,
        "factor_width": estimator.factor_width,
        "observation_count": estimator.observation_count_device,
        "observe_i64": estimator.observe_i64,
        "observe_f64": estimator.observe_f64,
        "rank_projection_block_fidelity": estimator.rank_projection_block_fidelity,
        "fatal_selector_status": estimator.fatal_selector_status,
        "fatal_estimator_status": estimator.fatal_estimator_status,
        "algorithm_workspace": estimator.observation_workspace,
        "solver_workspace": estimator.signed_core_workspace,
    }


def _posterior_overlap_tensors(estimator: LowRankDiagonalEstimator) -> dict[str, torch.Tensor]:
    return {
        "D": estimator.D,
        "U_storage": estimator.U_storage,
        "mu": estimator.mu,
        "factor_width": estimator.factor_width,
        "mean_out": estimator.mean_out,
        "conditional_out": estimator.conditional_out,
        "unconditional_out": estimator.unconditional_out,
        "query_i64": estimator.query_i64,
        "query_f64": estimator.query_f64,
        "fatal_selector_status": estimator.fatal_selector_status,
        "fatal_estimator_status": estimator.fatal_estimator_status,
        "algorithm_workspace": estimator.query_workspace,
        "solver_workspace": estimator.query_solver_workspace,
    }


def test_lowrank_observation_rejects_complete_writable_overlap_matrix() -> None:
    estimator = _estimator()
    tensors = _observation_overlap_tensors(estimator)
    names = tuple(tensors)
    for index, lhs_name in enumerate(names):
        for rhs_name in names[index + 1 :]:
            lhs = tensors[lhs_name]
            rhs = tensors[rhs_name]
            if lhs.numel() == 0 or rhs.numel() == 0:
                continue
            lhs_view, rhs_view, backing, before = _overlapping_views(lhs, rhs)
            snapshot = _writable_snapshot(estimator)
            with pytest.raises(RuntimeError, match="overlaps"):
                _direct_observe(
                    estimator,
                    tensor_overrides={lhs_name: lhs_view, rhs_name: rhs_view},
                )
            assert torch.equal(backing, before)
            _assert_snapshot_unchanged(estimator, snapshot)


def test_lowrank_observation_rejects_scalar_and_capacity_shapes_directly() -> None:
    estimator = _estimator()
    with pytest.raises(RuntimeError, match="factor_width"):
        _direct_observe(
            estimator,
            tensor_overrides={"factor_width": torch.ones(1, dtype=torch.int32, device="cuda")},
        )
    with pytest.raises(RuntimeError, match="g_A must have exact shape"):
        _direct_observe(estimator, g_a=torch.empty(0, dtype=torch.float32, device="cuda"))
    with pytest.raises(RuntimeError, match="g_A must have exact shape"):
        _direct_observe(
            estimator,
            g_a=torch.empty(estimator.dimension + 1, dtype=torch.float32, device="cuda"),
        )


def test_lowrank_observation_rejects_second_cuda_device_directly() -> None:
    if torch.cuda.device_count() < 2:
        pytest.skip("requires a second CUDA device")
    estimator = _estimator()
    with pytest.raises(RuntimeError, match="different device"):
        _direct_observe(
            estimator,
            g_a=torch.empty(estimator.dimension, dtype=torch.float32, device="cuda:1"),
        )


def test_lowrank_posterior_rejects_complete_writable_overlap_matrix() -> None:
    estimator = _estimator(write_conditional_variance=True, write_unconditional_variance=True)
    _set_query_state(estimator)
    tensors = _posterior_overlap_tensors(estimator)
    names = tuple(tensors)
    for index, lhs_name in enumerate(names):
        for rhs_name in names[index + 1 :]:
            lhs = tensors[lhs_name]
            rhs = tensors[rhs_name]
            if lhs.numel() == 0 or rhs.numel() == 0:
                continue
            lhs_view, rhs_view, backing, before = _overlapping_views(lhs, rhs)
            snapshot = _writable_snapshot(estimator)
            with pytest.raises(RuntimeError, match="overlaps"):
                _direct_query(
                    estimator,
                    write_conditional_variance=True,
                    write_unconditional_variance=True,
                    tensor_overrides={lhs_name: lhs_view, rhs_name: rhs_view},
                )
            assert torch.equal(backing, before)
            _assert_snapshot_unchanged(estimator, snapshot)


def test_lowrank_posterior_rejects_cpu_and_second_device_directly() -> None:
    estimator = _estimator()
    with pytest.raises(RuntimeError, match="g_A must be a CUDA tensor"):
        _direct_query(estimator, g_a_override=torch.empty(estimator.dimension, dtype=torch.float32))
    if torch.cuda.device_count() >= 2:
        with pytest.raises(RuntimeError, match="different device"):
            _direct_query(
                estimator,
                g_a_override=torch.empty(estimator.dimension, dtype=torch.float32, device="cuda:1"),
            )


def _cov(estimator: LowRankDiagonalEstimator) -> torch.Tensor:
    width = int(estimator.factor_width.item())
    U = estimator.U_storage[:, :width]
    return torch.diag(estimator.D.double()) + U.double() @ U.double().T


def test_lowrank_state_types_and_marginal_variance_match_declared_state() -> None:
    """Committed low-rank state keeps FP32 non-negative D and derives its diagonal variance."""
    estimator = _estimator(r_max=2)
    estimator.D.copy_(torch.tensor([0.25, 0.5, 1.0, 2.0, 0.75, 1.25, 0.125, 0.875], device="cuda"))
    estimator.U_storage[:, 0] = torch.linspace(0.1, 0.8, 8, device="cuda")
    estimator.U_storage[:, 1] = torch.linspace(-0.2, 0.5, 8, device="cuda")
    estimator.factor_width.fill_(2)
    object.__setattr__(estimator.runtime, "fatal_selector_status", estimator.fatal_selector_status)

    variance = estimator._variance()
    torch.cuda.synchronize()

    assert estimator.D.dtype == torch.float32
    assert estimator.U_storage.dtype == torch.float32
    assert torch.all(estimator.D >= 0)
    expected = estimator.D + estimator.U_storage.square().sum(dim=1)
    torch.testing.assert_close(variance, expected)
    covariance = torch.diag(estimator.D) + estimator.U_storage @ estimator.U_storage.T
    assert torch.isfinite(covariance).all()
    assert torch.linalg.eigvalsh(covariance).min().item() >= -1.0e-6


def test_lowrank_fresh_state_starts_zeroed_before_observation() -> None:
    """A fresh estimator has no observations, mean, factors or warm-up observations."""
    estimator = _estimator(r_max=2)

    assert estimator.observation_count_device.item() == 0
    assert torch.count_nonzero(estimator.mu).item() == 0
    assert torch.count_nonzero(estimator.U_storage).item() == 0
    assert estimator.factor_width.item() == 0
    assert estimator.expected_warmup_observations_device.item() == 0
    assert torch.count_nonzero(estimator.observe_i64).item() == 0
    assert torch.count_nonzero(estimator.observe_f64).item() == 0


def test_lowrank_observation_preserves_pre_observation_state_token() -> None:
    """The device token identifies the committed state before each observation."""

    estimator = _estimator(r_max=2)
    active = torch.arange(8, dtype=torch.int64, device="cuda")
    values = torch.linspace(-1.0, 1.0, 8, dtype=torch.float32, device="cuda")
    initial = estimator.state_digest_device.clone()

    estimator.observe(active, _count(8), values, step=0)
    torch.cuda.synchronize()
    after_first = estimator.state_digest_device.clone()
    torch.testing.assert_close(estimator.pre_observation_state_digest_device, initial)
    assert not torch.equal(after_first, initial)

    estimator.observe(active, _count(8), values.roll(1), step=1)
    torch.cuda.synchronize()
    torch.testing.assert_close(estimator.pre_observation_state_digest_device, after_first)
    assert not torch.equal(estimator.state_digest_device, after_first)

    altered = _estimator(r_max=2)
    altered.observe(active, _count(8), values, step=0)
    torch.cuda.synchronize()
    before_mutation = altered.state_digest_device.clone()
    altered.U_storage[0, 0] = 1.0
    torch.ops.CAT.lowrank_state_token_out(
        altered.state_token,
        altered.previous_state_token,
        altered.mu,
        altered.D,
        altered.U_storage,
        altered.token_partials,
        altered.observation_count_device,
        altered.factor_width,
        altered.observe_i64,
        altered.observe_f64,
        _count(8),
        altered.fatal_selector_status,
        altered.fatal_estimator_status,
        1,
        True,
    )
    torch.cuda.synchronize()
    assert not torch.equal(altered.state_digest_device, before_mutation)


def test_lowrank_rmax_zero_retains_no_factors_after_observation() -> None:
    """A zero factor budget cannot retain a projected factor."""
    estimator = _estimator(r_max=0)
    active = torch.arange(8, dtype=torch.int64, device="cuda")
    estimator.observe(active, _count(8), torch.arange(8, dtype=torch.float32, device="cuda"), step=0)
    torch.cuda.synchronize()

    assert estimator.factor_width.item() == 0
    assert estimator.U_storage.numel() == 0


def test_lowrank_observe_uses_one_fp32_innovation_and_fp64_population_coefficients() -> None:
    """The committed two-observation state follows the fixed mixed-precision recurrence."""
    estimator = _estimator(d=32, r_max=8, expected_warmup_observations=2)
    full = torch.arange(32, dtype=torch.int64, device="cuda")
    first = torch.linspace(-2.75, 3.5, 32, dtype=torch.float32, device="cuda")
    second = first.roll(1) + 0.125

    estimator.observe(full, _count(32), first, step=0)
    estimator.observe(full, _count(32), second, step=1)
    torch.cuda.synchronize()

    expected_mu = (first.double() + second.double()) / 2.0
    centred_first = first.double() - expected_mu
    centred_second = second.double() - expected_mu
    expected_cov = (centred_first[:, None] @ centred_first[None, :] +
                    centred_second[:, None] @ centred_second[None, :]) / 2.0
    torch.testing.assert_close(estimator.mu.double(), expected_mu, rtol=0.0, atol=1.0e-6)
    torch.testing.assert_close(_cov(estimator), expected_cov, rtol=3.0e-5, atol=3.0e-6)
    assert estimator.observation_count_device.item() == 2
    assert estimator.observe_i64[LOWRANK_OBSERVE_I64_SLOTS["warmup_observation_count"]].item() == 2
    assert estimator.observe_i64[LOWRANK_OBSERVE_I64_SLOTS["sparse_observation_count"]].item() == 0


def test_lowrank_three_full_observations_preserve_rank_two_covariance() -> None:
    """The signed-core product must retain the cross-term from the prior factor."""

    estimator = _estimator(d=8, r_max=2, expected_warmup_observations=3)
    full = torch.arange(8, dtype=torch.int64, device="cuda")
    observations = torch.tensor(
        [
            [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            [1.0, 3.0, -2.0, 4.0, 0.5, -1.5, 2.5, -3.5],
            [2.5, -0.5, 3.5, -2.5, 1.5, 4.5, -1.0, 0.25],
        ],
        dtype=torch.float32,
        device="cuda",
    )
    for step, values in enumerate(observations):
        estimator.observe(full, _count(8), values, step=step)
    torch.cuda.synchronize()

    expected_mean = observations.double().mean(dim=0)
    centred = observations.double() - expected_mean
    expected_covariance = centred.T @ centred / observations.shape[0]
    torch.testing.assert_close(estimator.mu.double(), expected_mean, rtol=0.0, atol=2.0e-6)
    torch.testing.assert_close(_cov(estimator), expected_covariance, rtol=2.0e-4, atol=2.0e-5)
    assert bool(estimator.rank_projection_block_fidelity.item())
    assert int(estimator.fatal_estimator_status.item()) == 0


def test_first_observation_commits_mean_and_zero_covariance_state() -> None:
    """The first successful observation commits its value with zero population covariance."""

    estimator = _estimator(d=8, r_max=2)
    active = torch.arange(8, dtype=torch.int64, device="cuda")
    observation = torch.linspace(-3.0, 4.0, 8, dtype=torch.float32, device="cuda")
    estimator.observe(active, _count(8), observation, step=0)
    torch.cuda.synchronize()

    torch.testing.assert_close(estimator.mu, observation, rtol=0.0, atol=0.0)
    assert estimator.observation_count_device.item() == 1
    assert estimator.factor_width.item() == 0
    assert torch.count_nonzero(estimator.D).item() == 0
    assert torch.count_nonzero(estimator.U_storage).item() == 0


def test_lowrank_fresh_report_decodes_zero_and_inapplicable_metrics() -> None:
    """Fresh report telemetry preserves zero counters, false applicability and fidelity."""
    report = _estimator(r_max=2, warmup_steps_configured=0).report()
    for name in (
        "projection_SS_residual_fro_last",
        "projection_SS_residual_fro_max",
        "projection_marginal_residual_last",
        "projection_marginal_residual_max",
    ):
        assert report[name] == 0.0
    assert report["rank_projection_block_fidelity"] is True
    for name in (
        "psd_rescue_count",
        "psd_eigen_floor_rescue_count",
        "psd_condition_warning_count",
        "solve_clamp_fraction_warning_count",
        "conditional_solve_call_count",
        "conditional_variance_call_count",
        "rb_gain_roundoff_clamp_count_total",
        "negative_signed_core_eigenvalue_count_last",
        "negative_roundoff_zero_count_last",
        "tie_boundary_drop_direction_count_last",
        "diagonal_projection_coordinate_count_total",
    ):
        assert report[name] == 0
    for name in (
        "solve_metrics_applicable",
        "conditional_variance_metrics_applicable",
        "unconditional_variance_metrics_applicable",
        "conditional_trace_metrics_applicable",
        "unconditional_trace_metrics_applicable",
        "rb_gain_metrics_applicable",
        "rb_gain_fraction_applicable",
    ):
        assert report[name] is False
    assert report["solve_clamp_fraction_fidelity"] is True
    for name in (
        "conditional_query_semantics_code_last",
        "conditional_trace_semantics_code_last",
        "rb_gain_semantics_code_last",
    ):
        assert report[name] == 0
    assert report["fatal_estimator_status"] == 0
    assert report["initial_state"] == "zero_no_prior"
    assert report["covariance_normalization"] == "population"
    assert report["covariance_update_policy"] == "cumulative_normalized_active_block"
    assert report["covariance_projection_policy"] == "signed_core_qr_eigh_psd"


def test_lowrank_report_exposes_runtime_accounting_contract() -> None:
    """Fresh LRE reports expose every required runtime state and accounting field."""

    report = _estimator(r_max=2, warmup_steps_configured=0).report()
    zero_integer_fields = (
        "effective_rank_final",
        "observation_count",
        "warmup_observation_count",
        "sparse_observation_count",
        "projection_count",
        "rank_truncation_step_count",
        "signed_core_input_width_last",
        "positive_core_rank_last",
        "discarded_positive_eigenvalue_count_last",
        "threshold_discarded_positive_eigenvalue_count_last",
        "rank_discarded_positive_eigenvalue_count_last",
        "post_cast_zero_direction_count_last",
    )
    for name in zero_integer_fields:
        assert name in report
        assert report[name] == 0

    zero_float_fields = (
        "raw_target_trace_last",
        "committed_trace_last",
        "diagonal_mass_final",
        "factor_mass_final",
        "diagonal_projection_mass_last",
        "diagonal_projection_mass_max",
    )
    for name in zero_float_fields:
        assert name in report
        assert report[name] == 0.0

    for name in (
        "projection_AA_residual_fro_last",
        "projection_AA_residual_fro_max",
        "projection_AS_residual_fro_last",
        "projection_AS_residual_fro_max",
        "projection_SS_residual_fro_last",
        "projection_SS_residual_fro_max",
        "projection_marginal_residual_last",
        "projection_marginal_residual_max",
    ):
        assert name in report


def _partial_raw_target(
    mu: torch.Tensor,
    D: torch.Tensor,
    U: torch.Tensor,
    width: int,
    observation_count: int,
    active: torch.Tensor,
    values: torch.Tensor,
) -> torch.Tensor:
    n_plus = observation_count + 1
    alpha = observation_count / n_plus
    kappa = observation_count / (n_plus * n_plus)
    raw_D = D.double().clone()
    raw_D[active] *= alpha
    W = torch.zeros((8, 3), dtype=torch.float64, device="cuda")
    W[:, 0] = U[:, 0].double() if width > 0 else 0.0
    W[active, 1] = U.index_select(0, active)[:, 0].double() if width > 0 else 0.0
    W[active, 2] = values[: active.numel()].double() - mu.index_select(0, active).double()
    J = torch.diag(torch.tensor([1.0, -(1.0 - alpha), kappa], dtype=torch.float64, device="cuda"))
    return torch.diag(raw_D) + W @ J @ W.T


def test_lowrank_workspace_queries_match_native_capacity_guards() -> None:
    observe = build.query_workspace_sizes("lowrank_observe_active_compact_out", d=7850, r_max=16, device="cuda")
    native = torch.ops.CAT.lowrank_observe_workspace_sizes(7850, 16, torch.cuda.current_device())
    native_solver_minimum = torch.ops.CAT.lowrank_observe_workspace_sizes(34, 16, torch.cuda.current_device())
    assert observe["algorithm_workspace_bytes"] == native[0]
    assert observe["solver_workspace_bytes"] == native[1]
    assert native[0] > 2_677_248
    assert native[1] > 195_328

    posterior = build.query_workspace_sizes(
        "lowrank_posterior_compact_values_out",
        d=7850,
        r_max=16,
        device="cuda",
        write_mean=True,
        write_conditional_variance=False,
        write_unconditional_variance=False,
        write_conditional_trace=False,
        write_unconditional_trace=False,
        write_rb_gain=False,
    )
    assert posterior["algorithm_workspace_bytes"] == 256
    assert posterior["solver_workspace_bytes"] == native_solver_minimum[1]
    assert posterior["solver_workspace_bytes"] < native[1]

    conditional = build.query_workspace_sizes(
        "lowrank_posterior_compact_values_out",
        d=7850,
        r_max=16,
        device="cuda",
        write_mean=True,
        write_conditional_variance=True,
        write_unconditional_variance=True,
        write_conditional_trace=False,
        write_unconditional_trace=False,
        write_rb_gain=False,
    )
    assert conditional["algorithm_workspace_bytes"] == 1_004_800
    assert conditional["solver_workspace_bytes"] == native_solver_minimum[1]

    zero_observe = build.query_workspace_sizes("lowrank_observe_active_compact_out", d=8, r_max=0, device="cuda")
    native_zero = torch.ops.CAT.lowrank_observe_workspace_sizes(8, 0, torch.cuda.current_device())
    assert zero_observe["algorithm_workspace_bytes"] == native_zero[0]
    assert zero_observe["solver_workspace_bytes"] == native_zero[1]

    zero_posterior = build.query_workspace_sizes(
        "lowrank_posterior_compact_values_out",
        d=8,
        r_max=0,
        device="cuda",
        write_mean=False,
        write_conditional_variance=False,
        write_unconditional_variance=True,
        write_conditional_trace=False,
        write_unconditional_trace=False,
        write_rb_gain=False,
    )
    assert zero_posterior["algorithm_workspace_bytes"] == 256
    assert zero_posterior["solver_workspace_bytes"] == 256


def test_lowrank_default_query_buffers_do_not_allocate_unconditional_variance() -> None:
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()

    estimator = _estimator()
    torch.cuda.synchronize()

    assert estimator.unconditional_out.numel() == 0
    assert estimator.workspace_queries["posterior"]["algorithm_workspace_bytes"] == 256
    assert torch.cuda.max_memory_allocated() - baseline < 64 * 1024 * 1024


def test_lowrank_posterior_enforces_write_mean_g_a_shape() -> None:
    estimator = _estimator()
    _set_query_state(estimator)

    with pytest.raises(RuntimeError, match="g_A"):
        _direct_query(
            estimator,
            write_mean=False,
            g_a_override=torch.arange(8, device="cuda", dtype=torch.float32),
        )
    with pytest.raises(RuntimeError, match="g_A"):
        _direct_query(estimator, write_mean=True, g_a_override=estimator.zero_length_query_output)


def test_lowrank_observation_enforces_exact_g_a_shape() -> None:
    estimator = _estimator()
    with pytest.raises(RuntimeError, match="g_A"):
        estimator.observe(_capacity_indices([1, 4, 6]), _count(3), torch.ones(3, device="cuda"), step=0)


def test_lowrank_observation_rejects_invalid_abi_without_mutating_sentinels() -> None:
    estimator = _estimator()
    with torch.no_grad():
        for tensor in _writable_snapshot(estimator):
            getattr(estimator, tensor).fill_(17)
    snapshot = _writable_snapshot(estimator)

    with pytest.raises(RuntimeError, match="g_A must be a CUDA tensor"):
        _direct_observe(estimator, g_a=torch.ones(estimator.dimension, dtype=torch.float32))
    _assert_snapshot_unchanged(estimator, snapshot)

    with pytest.raises(RuntimeError, match="g_A must have exact shape"):
        _direct_observe(estimator, g_a=estimator.mu[: estimator.dimension - 1])
    _assert_snapshot_unchanged(estimator, snapshot)

    backing = torch.empty(estimator.dimension + 1, dtype=torch.float32, device="cuda")
    with pytest.raises(RuntimeError, match="mu overlaps D"):
        _direct_observe(
            estimator,
            mu=backing[: estimator.dimension],
            diagonal=backing[1:],
        )
    _assert_snapshot_unchanged(estimator, snapshot)


def test_lowrank_observation_rejects_offset_workspace_overlap_without_launch() -> None:
    estimator = _estimator()
    snapshot = _writable_snapshot(estimator)
    overlapping_i64 = estimator.observation_workspace[: 22 * 8].view(torch.int64)

    with pytest.raises(RuntimeError, match="observe_i64 overlaps algorithm_workspace"):
        _direct_observe(estimator, observe_i64=overlapping_i64)
    _assert_snapshot_unchanged(estimator, snapshot)


def test_lowrank_posterior_rejects_offset_output_overlap_without_launch() -> None:
    estimator = _estimator()
    snapshot = _writable_snapshot(estimator)
    backing = torch.empty(estimator.dimension + 1, dtype=torch.float32, device="cuda")
    backing_snapshot = backing.clone()
    original = estimator.mean_out
    estimator.mean_out = backing[: estimator.dimension]
    try:
        with pytest.raises(RuntimeError, match="mu overlaps mean_out"):
            _direct_query(
                estimator,
                tensor_overrides={"mu": backing[1 : estimator.dimension + 1]},
            )
        assert torch.equal(backing, backing_snapshot)
    finally:
        estimator.mean_out = original
    _assert_snapshot_unchanged(estimator, snapshot)


def test_lowrank_posterior_rejects_output_output_overlap_without_launch() -> None:
    estimator = _estimator()
    _set_query_state(estimator)
    snapshot = _writable_snapshot(estimator)
    backing = torch.empty(estimator.dimension + 1, dtype=torch.float32, device="cuda")
    backing.fill_(23.0)
    before = backing.clone()

    with pytest.raises(RuntimeError, match="mean_out overlaps conditional_out"):
        _direct_query(
            estimator,
            write_conditional_variance=True,
            tensor_overrides={
                "mean_out": backing[: estimator.dimension],
                "conditional_out": backing[1:],
            },
        )
    assert torch.equal(backing, before)
    _assert_snapshot_unchanged(estimator, snapshot)


def test_lowrank_native_accepts_both_mean_buffer_modes() -> None:
    estimator = _estimator()
    _set_query_state(estimator)
    _direct_query(estimator, write_mean=True)
    _direct_query(estimator, write_mean=False)


def test_lowrank_observation_rejects_cpu_tensor_before_launch() -> None:
    estimator = _estimator()
    snapshot = _writable_snapshot(estimator)
    with pytest.raises(RuntimeError, match="g_A must be a CUDA tensor"):
        _direct_observe(estimator, g_a=torch.zeros(estimator.dimension, dtype=torch.float32))
    _assert_snapshot_unchanged(estimator, snapshot)


def test_lowrank_rb_gain_fraction_starts_unavailable() -> None:
    estimator = _estimator()

    assert int(estimator.query_i64[LOWRANK_QUERY_I64_SLOTS["rb_gain_fraction_applicable"]].item()) == 0


def test_lowrank_psd_failure_defaults_to_rescue() -> None:
    estimator = _estimator(
        r_max=2,
        write_conditional_variance=True,
        write_unconditional_variance=False,
        projection_ridge=0.0,
        condition_warn=1.0,
        condition_fail=1.0e308,
        jitter_initial=1.0e-6,
        jitter_max=1.0e-6,
    )
    with torch.no_grad():
        estimator.mu.zero_()
        estimator.D.fill_(1.0)
        estimator.U_storage[:, 0] = torch.linspace(0.1, 0.8, 8, dtype=torch.float32, device="cuda")
        estimator.U_storage[:, 1] = torch.linspace(0.8, 0.1, 8, dtype=torch.float32, device="cuda")
        estimator.factor_width.fill_(2)

    _direct_query(
        estimator,
        solve_failure_policy=1,
        d_min=0.0,
        jitter_max=100.0,
        condition_fail=1.1,
        write_mean=True,
        write_conditional_variance=True,
    )

    assert int(estimator.fatal_estimator_status.item()) == 0
    assert int(estimator.query_i64[LOWRANK_QUERY_I64_SLOTS["psd_rescue_count"]].item()) > 0
    accepted_condition = float(
        estimator.query_f64[LOWRANK_QUERY_F64_SLOTS["psd_condition_M_last"]].item()
    )
    assert torch.isfinite(torch.tensor(accepted_condition))
    assert accepted_condition <= 1.1
    facts = estimator.query_operation_facts.detach().cpu()
    assert int(facts[LOWRANK_QUERY_JITTER_RETRY_FACT_SLOT].item()) > 0
    assert int(facts[13].item()) == int(facts[LOWRANK_QUERY_JITTER_RETRY_FACT_SLOT].item()) * 2
    assert estimator.report()["conditional_query_semantics_label"] == "regularised_surrogate"


def test_lowrank_query_keeps_identity_for_zero_factor_suffix_columns() -> None:
    """A retained rank prefix must leave fixed-width zero suffix columns as an identity solve."""
    _load_native()
    estimator = _estimator(d=8, r_max=2)
    _set_query_state(estimator)

    _direct_query(estimator, d_min=1.0, condition_fail=1.0e12, write_mean=True)

    assert int(estimator.fatal_estimator_status.item()) == 0
    active_u = estimator.U_storage[:4].double()
    active_d_inverse = torch.diag(1.0 / estimator.D[:4].double())
    matrix = torch.eye(2, device="cuda", dtype=torch.float64)
    matrix += active_u.transpose(0, 1) @ active_d_inverse @ active_u
    rhs = estimator.U_storage[:4].double().transpose(0, 1) @ (
        (torch.arange(4, device="cuda", dtype=torch.float64) - estimator.mu[:4].double())
        / estimator.D[:4].double()
    )
    expected = estimator.mu[4:].double() + estimator.U_storage[4:].double() @ torch.linalg.solve(matrix, rhs)
    torch.testing.assert_close(estimator.mean_out[:4], expected.float(), atol=1.0e-6, rtol=1.0e-6)


def test_lowrank_rescue_continues_after_initial_condition_estimate_failure() -> None:
    """An initial condition-eigensolve failure must enter the configured rescue path."""

    source = Path("src/cat/kernels/cuda/estimation.cu").read_text(encoding="utf-8")
    start = source.index("    double candidate_condition = CUDART_INF;")
    end = source.index("    if (factorised) {", start)
    initial_condition_branch = source[start:end]

    assert "*initial_condition_info" in initial_condition_branch
    assert "candidate_condition = CUDART_INF" in initial_condition_branch
    assert "candidate_condition = spectral_condition(" in initial_condition_branch
    assert "const bool factorised = cholesky_factor(inverse, eigen_work, r_max);" in initial_condition_branch
    assert initial_condition_branch.index("candidate_condition = spectral_condition(") < initial_condition_branch.index(
        "const bool factorised = cholesky_factor"
    )


def test_lowrank_unregularised_label_requires_an_unrescued_solve() -> None:
    estimator = _estimator(
        r_max=2,
        projection_ridge=0.0,
        d_min=0.0,
        write_conditional_variance=True,
        write_unconditional_variance=False,
    )
    _set_query_state(estimator)
    _direct_query(estimator, write_mean=True, write_conditional_variance=True)
    torch.cuda.synchronize()

    assert int(estimator.fatal_estimator_status.item()) == 0
    assert int(estimator.query_i64[LOWRANK_QUERY_I64_SLOTS["psd_rescue_count"]].item()) == 0
    for field in (
        "psd_jitter_used_last",
        "psd_jitter_used_max",
        "psd_eigen_floor_last",
        "psd_eigen_floor_max",
    ):
        assert float(estimator.query_f64[LOWRANK_QUERY_F64_SLOTS[field]].item()) == 0.0
    assert estimator.report()["conditional_query_semantics_label"] == "unregularised"


def test_lowrank_semantics_label_requires_an_executed_solve() -> None:
    """A configured ridge cannot label an all-active query that executes no conditional solve."""

    estimator = _estimator(r_max=1, projection_ridge=0.25, active_set_regime="always_all_active")
    _set_query_state(estimator)
    indices = torch.arange(8, dtype=torch.int64, device="cuda")
    count = torch.tensor(8, dtype=torch.int64, device="cuda")
    estimator.estimate(
        indices,
        count,
        indices,
        torch.tensor(0, dtype=torch.int64, device="cuda"),
        torch.arange(8, dtype=torch.float32, device="cuda"),
        step=0,
    )
    torch.cuda.synchronize()

    report = estimator.report()
    assert int(report["conditional_solve_call_count"]) == 0
    assert report["solve_metrics_applicable"] is False
    for name in (
        "psd_condition_M_last",
        "psd_jitter_used_last",
        "psd_eigen_floor_last",
        "solve_active_diagonal_clamp_abs_max",
        "solve_active_diagonal_clamp_fraction_max",
    ):
        assert report[name] is None
    assert report["conditional_query_semantics_label"] == "not_applicable"


def test_lowrank_unregularised_claim_gates_are_all_clear() -> None:
    estimator = _estimator(
        r_max=2,
        projection_ridge=0.0,
        d_min=0.0,
        write_conditional_variance=True,
        write_unconditional_variance=True,
        write_conditional_trace=True,
        write_unconditional_trace=True,
        write_rb_gain=True,
    )
    _set_query_state(estimator)
    _direct_query(
        estimator,
        write_mean=True,
        write_conditional_variance=True,
        write_unconditional_variance=True,
        write_conditional_trace=True,
        write_unconditional_trace=True,
        write_rb_gain=True,
    )
    torch.cuda.synchronize()

    assert int(estimator.fatal_estimator_status.item()) == 0
    assert int(estimator.query_i64[LOWRANK_QUERY_I64_SLOTS["psd_rescue_count"]].item()) == 0
    assert int(estimator.query_i64[LOWRANK_QUERY_I64_SLOTS["solve_active_diagonal_clamp_count_total"]].item()) == 0
    assert int(estimator.query_i64[LOWRANK_QUERY_I64_SLOTS["solve_conditional_variance_roundoff_clamp_count_total"]].item()) == 0
    report = estimator.report()
    for name in (
        "psd_jitter_used_last",
        "psd_jitter_used_max",
        "psd_eigen_floor_last",
        "psd_eigen_floor_max",
    ):
        assert float(report[name]) == 0.0
    assert report["conditional_query_semantics_label"] == "unregularised"
    assert report["conditional_trace_semantics_label"] == "unregularised"
    assert report["rb_gain_semantics_label"] == "unregularised"
    assert report["conditional_query_semantics_code_last"] == 1
    assert report["conditional_trace_semantics_code_last"] == 1
    assert report["rb_gain_semantics_code_last"] == 1


def test_lowrank_query_records_latest_accepted_solve_telemetry() -> None:
    estimator = _estimator(
        r_max=2,
        projection_ridge=0.0,
        d_min=0.0,
        write_conditional_variance=True,
        write_unconditional_variance=False,
    )
    _set_query_state(estimator)
    _direct_query(estimator, write_mean=True, write_conditional_variance=True)
    torch.cuda.synchronize()

    assert int(estimator.query_i64[LOWRANK_QUERY_I64_SLOTS["conditional_solve_call_count"]].item()) == 1
    assert int(estimator.query_i64[LOWRANK_QUERY_I64_SLOTS["conditional_variance_call_count"]].item()) == 1
    assert int(estimator.query_i64[LOWRANK_QUERY_I64_SLOTS["solve_metrics_applicable"]].item()) == 1
    condition = float(estimator.query_f64[LOWRANK_QUERY_F64_SLOTS["psd_condition_M_last"]].item())
    assert torch.isfinite(torch.tensor(condition))
    assert float(estimator.query_f64[LOWRANK_QUERY_F64_SLOTS["psd_jitter_used_last"]].item()) == 0.0
    minimum = float(estimator.query_f64[LOWRANK_QUERY_F64_SLOTS["psd_min_cond_var_last"]].item())
    assert torch.isfinite(torch.tensor(minimum))


def test_lowrank_estimate_fail_policy_sets_native_fatal_status() -> None:
    estimator = _estimator(
        r_max=2,
        write_conditional_variance=True,
        write_unconditional_variance=False,
        projection_ridge=0.0,
        solve_failure_policy=0,
        condition_warn=1.0,
        condition_fail=1.1,
        jitter_initial=1.0e-6,
        jitter_max=100.0,
    )
    with torch.no_grad():
        estimator.mu.zero_()
        estimator.D.fill_(1.0)
        estimator.U_storage[:, 0] = torch.linspace(0.1, 0.8, 8, dtype=torch.float32, device="cuda")
        estimator.U_storage[:, 1] = torch.linspace(0.8, 0.1, 8, dtype=torch.float32, device="cuda")
        estimator.factor_width.fill_(2)

    snapshot = {
        name: getattr(estimator, name).clone()
        for name in ("mu", "D", "U_storage", "factor_width", "observation_count_device")
    }
    estimator.estimate(
        _capacity_indices([0, 1, 2, 3]),
        _count(4),
        _capacity_indices([4, 5, 6, 7]),
        _count(4),
        torch.arange(8, dtype=torch.float32, device="cuda"),
        step=0,
    )
    torch.cuda.synchronize()

    assert int(estimator.fatal_estimator_status.item()) == 36
    torch.cuda.synchronize()
    for name, before in snapshot.items():
        assert torch.equal(getattr(estimator, name), before), name


def test_lowrank_posterior_native_guard_requires_aligned_solver_workspace() -> None:
    d = 7850
    r_max = 16
    estimator = _estimator(
        d=d,
        r_max=r_max,
        write_unconditional_variance=False,
    )
    plan = build.query_workspace_sizes(
        "lowrank_posterior_compact_values_out",
        d=d,
        r_max=r_max,
        device="cuda",
        write_mean=True,
        write_conditional_variance=False,
        write_unconditional_variance=False,
        write_conditional_trace=False,
        write_unconditional_trace=False,
        write_rb_gain=False,
    )
    assert plan["solver_workspace_bytes"] == torch.ops.CAT.lowrank_observe_workspace_sizes(
        2 * r_max + 2, r_max, torch.cuda.current_device()
    )[1]
    assert (4 * r_max * r_max + 3 * r_max) * 8 == 8576

    A = torch.arange(d, dtype=torch.int64, device="cuda")
    S = torch.empty(d, dtype=torch.int64, device="cuda")
    raw_solver_workspace = torch.empty(8576, dtype=torch.uint8, device="cuda")

    with pytest.raises(RuntimeError, match="solver_workspace has insufficient capacity"):
        torch.ops.CAT.lowrank_posterior_compact_values_out(
            estimator.D,
            estimator.U_storage,
            estimator.mu,
            estimator.factor_width,
            A,
            _count(d),
            S,
            _count(0),
            torch.arange(d, dtype=torch.float32, device="cuda"),
            0.0,
            1.0,
            10.0,
            1.0e-5,
            1.0e-4,
            0,
            1.0e-6,
            10.0,
            1.0,
            1.0e8,
            1.0e12,
            0.1,
            1.0,
            1.0e-6,
            1.0e-5,
            True,
            True,
            False,
            False,
            False,
            False,
            False,
            estimator.mean_out,
            estimator.zero_length_query_output,
            estimator.zero_length_query_output,
            estimator.query_i64,
            estimator.query_f64,
            estimator.fatal_selector_status,
            estimator.fatal_estimator_status,
            estimator.query_operation_facts,
            estimator.query_flops,
            estimator.query_measurement_error,
            estimator.query_first_failed_step,
            0,
            estimator.query_workspace,
            raw_solver_workspace,
        )

    torch.ops.CAT.lowrank_posterior_compact_values_out(
        estimator.D,
        estimator.U_storage,
        estimator.mu,
        estimator.factor_width,
        A,
        _count(d),
        S,
        _count(0),
        torch.arange(d, dtype=torch.float32, device="cuda"),
        0.0,
        1.0,
        10.0,
        1.0e-5,
        1.0e-4,
        0,
        1.0e-6,
        10.0,
        1.0,
        1.0e8,
        1.0e12,
        0.1,
        1.0,
        1.0e-6,
        1.0e-5,
        True,
        True,
        False,
        False,
        False,
        False,
        False,
        estimator.mean_out,
        estimator.zero_length_query_output,
        estimator.zero_length_query_output,
        estimator.query_i64,
        estimator.query_f64,
        estimator.fatal_selector_status,
        estimator.fatal_estimator_status,
        estimator.query_operation_facts,
        estimator.query_flops,
        estimator.query_measurement_error,
        estimator.query_first_failed_step,
        0,
        estimator.query_workspace,
        estimator.query_solver_workspace,
    )
    torch.cuda.synchronize()


def test_lowrank_posterior_rejects_short_compact_g_A_active_values() -> None:
    estimator = _estimator(write_conditional_variance=True, write_unconditional_variance=True)
    _set_query_state(estimator)
    A = _capacity_indices([1, 4, 6])
    S = _capacity_indices([0, 2, 3, 5, 7])

    with pytest.raises(RuntimeError, match="g_A must have exact shape"):
        estimator.estimate(
            A,
            _count(3),
            S,
            _count(5),
            torch.tensor([10.0, 20.0], dtype=torch.float32, device="cuda"),
            step=0,
        )


def test_lowrank_observation_rejects_short_compact_g_A_active_values() -> None:
    estimator = _estimator()
    A = _capacity_indices([1, 4, 6])

    with pytest.raises(RuntimeError, match="g_A must have exact shape"):
        estimator.observe(
            A,
            _count(3),
            torch.tensor([10.0, 20.0], dtype=torch.float32, device="cuda"),
            step=0,
        )


@pytest.mark.parametrize(
                        ("attribute", "width", "error"),
                        (
                            ("observe_i64", len(LOWRANK_OBSERVE_I64_SLOTS) - 1, "observe_i64 must have exact shape"),
                            ("observe_i64", len(LOWRANK_OBSERVE_I64_SLOTS) + 1, "observe_i64 must have exact shape"),
                            ("observe_f64", len(LOWRANK_OBSERVE_F64_SLOTS) - 1, "observe_f64 must have exact shape"),
                            ("observe_f64", len(LOWRANK_OBSERVE_F64_SLOTS) + 1, "observe_f64 must have exact shape"),
                            ),
                        )
def test_lowrank_observation_rejects_noncanonical_telemetry_lengths(
                                                                    attribute: str,
                                                                    width: int,
                                                                    error: str,
                                                                    ) -> None:
    """Native observation accepts only the canonical telemetry ABI lengths."""

    estimator = _estimator()
    dtype = torch.int64 if attribute == "observe_i64" else torch.float64
    setattr(estimator, attribute, torch.zeros(width, dtype=dtype, device="cuda"))

    with pytest.raises(RuntimeError, match=error):
        estimator.observe(
                        _capacity_indices([1, 4, 6]),
                        _count(3),
                        torch.tensor([10.0, 20.0, 30.0], dtype=torch.float32, device="cuda"),
                        step=0,
                        )


def test_native_registration_schemas_and_workspace_queries(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    original = build.query_workspace_sizes

    def _record(operation: str, **kwargs):
        calls.append(operation)
        return original(operation, **kwargs)

    monkeypatch.setattr(build, "query_workspace_sizes", _record)
    estimator = _estimator()
    require_registered_ops(
        (
            "lowrank_observe_workspace_sizes",
            "lowrank_observe_active_compact_out",
            "lowrank_posterior_compact_values_out",
        )
    )
    assert calls == ["lowrank_observe_active_compact_out", "lowrank_posterior_compact_values_out"]
    assert estimator.observation_workspace.is_cuda
    assert estimator.query_workspace.is_cuda
    schema = str(torch._C._dispatch_find_schema_or_throw("CAT::lowrank_observe_workspace_sizes", "").schema())
    assert schema == "CAT::lowrank_observe_workspace_sizes(int d, int r_max, int device_index) -> int[]"


def test_observation_path_does_not_launch_a_posterior_query(repository_root) -> None:
    """Observation commits through its native operation without a second Woodbury query."""
    source = (repository_root / "src" / "cat" / "estimators" / "lowrank_diagonal.py").read_text(
        encoding="utf-8"
    )
    observe = source.split("    def observe(", 1)[1].split("    def estimate(", 1)[0]
    assert "lowrank_observe_active_compact_out" in observe
    assert "lowrank_posterior_compact_values_out" not in observe


def test_lowrank_per_step_paths_do_not_copy_estimator_state_to_cpu(repository_root) -> None:
    """The observe and estimate paths keep estimator state on the device."""
    source = (repository_root / "src" / "cat" / "estimators" / "lowrank_diagonal.py").read_text(
        encoding="utf-8"
    )
    estimate = source.split("    def estimate(", 1)[1].split("    def observe(", 1)[0]
    observe = source.split("    def observe(", 1)[1].split("    def report(", 1)[0]
    assert ".cpu(" not in estimate
    assert ".cpu(" not in observe
    assert ".detach()" not in estimate
    assert ".detach()" not in observe


def test_lowrank_observe_has_no_deferred_projection_state(repository_root) -> None:
    """The public observation path submits one immediate native projection operation."""
    source = (repository_root / "src" / "cat" / "estimators" / "lowrank_diagonal.py").read_text(
        encoding="utf-8"
    )
    observe = source.split("    def observe(", 1)[1].split("    def variance(", 1)[0]
    assert observe.count("lowrank_observe_active_compact_out") == 1
    assert "projection_interval" not in observe
    assert "raw_target" not in observe


def test_missing_registration_fails_loudly(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing dispatcher schema must fail the real registration check."""
    original = torch._C._dispatch_find_schema_or_throw

    def lookup(name: str, overload: str):
        """Hide only the required observation schema."""
        if name == "CAT::lowrank_observe_active_compact_out":
            raise RuntimeError("schema absent")
        return original(name, overload)

    monkeypatch.setattr(torch._C, "_dispatch_find_schema_or_throw", lookup)
    with pytest.raises(CATSetupError, match="torch.ops.CAT.lowrank_observe_active_compact_out"):
        require_registered_ops(("lowrank_observe_active_compact_out",))


def test_lowrank_estimator_does_not_call_python_linalg(monkeypatch: pytest.MonkeyPatch) -> None:
    estimator = _estimator()
    A = torch.arange(8, dtype=torch.int64, device="cuda")
    S = torch.arange(8, dtype=torch.int64, device="cuda")
    n_A = torch.tensor(8, dtype=torch.int64, device="cuda")
    n_S = torch.tensor(0, dtype=torch.int64, device="cuda")
    g_A = torch.arange(8, dtype=torch.float32, device="cuda")

    class _ForbiddenLinalg:
        def __getattr__(self, name: str) -> object:
            raise AssertionError(f"torch.linalg fallback called: {name}")

    monkeypatch.setattr(torch, "linalg", _ForbiddenLinalg())
    estimator.observe(A, n_A, g_A, step=0)
    result = estimator.estimate(A, n_A, S, n_S, g_A, step=1)
    torch.cuda.synchronize()
    assert result.values.data_ptr() == estimator.mean_out.data_ptr()


def test_lowrank_observe_reports_real_block_residuals_and_fidelity() -> None:
    estimator = _estimator(residual_abs_tol=1.0e-12, residual_rel_tol=1.0e-12)
    full = torch.arange(8, dtype=torch.int64, device="cuda")
    n_full = _count(8)
    first = torch.linspace(-1.0, 1.0, 8, dtype=torch.float32, device="cuda")
    second = first.roll(1) + 0.25
    estimator.observe(full, n_full, first, step=0)
    estimator.observe(full, n_full, second, step=1)
    torch.cuda.synchronize()
    before = (
        estimator.mu.clone(),
        estimator.D.clone(),
        estimator.U_storage.clone(),
        int(estimator.factor_width.item()),
        int(estimator.observation_count_device.item()),
    )

    active = torch.tensor([0, 2, 4, 6], dtype=torch.int64, device="cuda")
    A = _capacity_indices([0, 2, 4, 6])
    n_A = _count(4)
    values = _capacity_values([1.5, -0.75, 0.5, 2.0])
    raw = _partial_raw_target(*before, active, values)
    estimator.observe(A, n_A, values, step=2)
    torch.cuda.synchronize()
    committed = _cov(estimator)
    inactive = torch.tensor([1, 3, 5, 7], dtype=torch.int64, device="cuda")

    expected_raw_aa = torch.linalg.matrix_norm(raw.index_select(0, active).index_select(1, active)).item()
    expected_raw_as = torch.linalg.matrix_norm(raw.index_select(0, active).index_select(1, inactive)).item()
    expected_raw_ss = torch.linalg.matrix_norm(raw.index_select(0, inactive).index_select(1, inactive)).item()
    residual = raw - committed
    expected_residual_aa = torch.linalg.matrix_norm(
        residual.index_select(0, active).index_select(1, active)
    ).item()
    expected_residual_as = torch.linalg.matrix_norm(
        residual.index_select(0, active).index_select(1, inactive)
    ).item()
    expected_residual_ss = torch.linalg.matrix_norm(
        residual.index_select(0, inactive).index_select(1, inactive)
    ).item()

    observe_f64 = estimator.observe_f64.detach().cpu()
    assert observe_f64[2].item() == pytest.approx(expected_raw_aa, rel=1e-4, abs=1e-5)
    assert observe_f64[3].item() == pytest.approx(expected_raw_as, rel=1e-4, abs=1e-5)
    assert observe_f64[4].item() == pytest.approx(expected_raw_ss, rel=1e-4, abs=1e-5)
    assert observe_f64[5].item() == pytest.approx(expected_residual_aa, rel=1e-4, abs=1e-5)
    assert observe_f64[7].item() == pytest.approx(expected_residual_as, rel=1e-4, abs=1e-5)
    assert observe_f64[9].item() == pytest.approx(expected_residual_ss, rel=1e-4, abs=1e-5)
    assert observe_f64[5].item() > 0.0
    assert observe_f64[7].item() > 0.0
    assert observe_f64[9].item() > 0.0
    assert int(estimator.rank_projection_block_fidelity.item()) == 0
    assert int(estimator.fatal_estimator_status.item()) == 0
    assert int(estimator.observation_count_device.item()) == 3
    assert int(estimator.history_count.item()) == 3


def test_lowrank_observe_delays_cancellation_clamp_until_validation() -> None:
    """An exact repeated full observation remains valid after residual cancellation."""

    estimator = _estimator(residual_abs_tol=1.0e-4, residual_rel_tol=0.0)
    full = torch.arange(8, dtype=torch.int64, device="cuda")
    values = torch.tensor(
        [100.0, -200.0, 300.0, -400.0, 500.0, -600.0, 700.0, -800.0],
        dtype=torch.float32,
        device="cuda",
    )
    estimator.observe(full, _count(8), values, step=0)
    estimator.observe(full, _count(8), values, step=1)
    torch.cuda.synchronize()

    assert int(estimator.fatal_estimator_status.item()) == 0
    assert int(estimator.observation_count_device.item()) == 2
    assert float(estimator.observe_f64[LOWRANK_OBSERVE_F64_SLOTS["projection_AA_residual_fro_last"]].item()) == pytest.approx(0.0, abs=1.0e-5)
    assert float(estimator.observe_f64[LOWRANK_OBSERVE_F64_SLOTS["projection_AS_residual_fro_last"]].item()) == pytest.approx(0.0, abs=1.0e-5)
    assert float(estimator.observe_f64[LOWRANK_OBSERVE_F64_SLOTS["projection_SS_residual_fro_last"]].item()) == pytest.approx(0.0, abs=1.0e-5)


def test_lowrank_observe_counts_post_cast_zero_direction() -> None:
    estimator = _estimator(eig_tol=0.0, eig_abs_tol=0.0)
    A = torch.arange(8, dtype=torch.int64, device="cuda")
    n_A = _count(8)
    estimator.observe(A, n_A, torch.zeros(8, dtype=torch.float32, device="cuda"), step=0)
    torch.cuda.synchronize()
    assert estimator.fatal_estimator_status.item() == 0
    assert estimator.observation_count_device.item() == 1
    assert estimator.observe_i64[LOWRANK_OBSERVE_I64_SLOTS["projection_count"]].item() == 1
    tiny = torch.zeros(8, dtype=torch.float32, device="cuda")
    tiny[0] = torch.nextafter(
        torch.tensor(0.0, dtype=torch.float32, device="cuda"),
        torch.tensor(1.0, dtype=torch.float32, device="cuda"),
    )
    estimator.observe(A, n_A, tiny, step=1)
    torch.cuda.synchronize()

    assert estimator.fatal_estimator_status.item() == 0
    assert estimator.observation_count_device.item() == 2
    assert estimator.observe_i64[LOWRANK_OBSERVE_I64_SLOTS["projection_count"]].item() == 2
    observe_i64 = estimator.observe_i64.detach().cpu()
    assert observe_i64[16].item() == 1
    assert observe_i64[17].item() == 1
    assert observe_i64[10].item() == observe_i64[12].item() + observe_i64[14].item() + observe_i64[16].item()
    assert int(estimator.factor_width.item()) == 0
    assert torch.count_nonzero(estimator.U_storage).item() == 0


def test_lowrank_observe_rejects_nonzero_inactive_suffix_columns() -> None:
    estimator = _estimator(r_max=2)
    A = torch.arange(8, dtype=torch.int64, device="cuda")
    estimator.observe(A, _count(8), torch.arange(8, dtype=torch.float32, device="cuda"), step=0)
    torch.cuda.synchronize()
    with torch.no_grad():
        estimator.factor_width.fill_(1)
        estimator.U_storage[:, 1] = 0.0
        estimator.U_storage[3, 1] = 1.0
    before = estimator.observation_count_device.clone()

    estimator.observe(A, _count(8), torch.arange(8, dtype=torch.float32, device="cuda") + 1.0, step=1)
    torch.cuda.synchronize()

    assert int(estimator.fatal_estimator_status.item()) == 5
    assert torch.equal(estimator.observation_count_device, before)


def test_lowrank_observe_records_first_failure_receipt() -> None:
    estimator = _estimator(r_max=2)
    A = torch.arange(8, dtype=torch.int64, device="cuda")
    values = torch.arange(8, dtype=torch.float32, device="cuda")
    estimator.observe(A, _count(8), values, step=0)
    torch.cuda.synchronize()
    with torch.no_grad():
        estimator.factor_width.fill_(1)
        estimator.U_storage[:, 1] = 0.0
        estimator.U_storage[3, 1] = 1.0

    estimator.observe(A, _count(8), values + 1.0, step=7)
    torch.cuda.synchronize()
    facts = estimator.observe_operation_facts.detach().cpu()

    assert int(estimator.fatal_estimator_status.item()) == 5
    assert int(estimator.observe_first_failed_step.item()) == 7
    assert int(estimator.observe_flops.item()) == 0
    assert facts.tolist()[:6] == [8, 0, 1, 5, 1, 0]
    assert int(facts[29].item()) == 3

    estimator.observe(A, _count(8), values + 2.0, step=8)
    torch.cuda.synchronize()
    assert int(estimator.observe_first_failed_step.item()) == 7


def test_lowrank_observe_preserves_failure_receipt_after_latched_status() -> None:
    """A later guarded observation must not erase the first native failure details."""
    estimator = _estimator(r_max=2)
    with torch.no_grad():
        estimator.fatal_estimator_status.fill_(11)
        estimator.observe_operation_facts[6] = 16
        estimator.observe_operation_facts[7] = 123
        estimator.observe_operation_facts[8] = 0x3FF0000000000000

    A = torch.arange(8, dtype=torch.int64, device="cuda")
    values = torch.arange(8, dtype=torch.float32, device="cuda")
    estimator.observe(A, _count(8), values, step=124)
    torch.cuda.synchronize()

    facts = estimator.observe_operation_facts.detach().cpu()
    assert int(estimator.fatal_estimator_status.item()) == 11
    assert facts[6].item() == 16
    assert facts[7].item() == 123
    assert facts[8].item() == 0x3FF0000000000000


def test_lowrank_failed_candidate_does_not_commit_fit_or_projection_state() -> None:
    """A rejected candidate changes only failure telemetry and the fatal latch."""
    estimator = _estimator(r_max=2)
    A = torch.arange(8, dtype=torch.int64, device="cuda")
    values = torch.arange(8, dtype=torch.float32, device="cuda")
    estimator.observe(A, _count(8), values, step=0)
    torch.cuda.synchronize()
    with torch.no_grad():
        estimator.factor_width.fill_(1)
        estimator.U_storage[:, 1] = 0.0
        estimator.U_storage[3, 1] = 1.0
    before = _writable_snapshot(estimator)

    estimator.observe(A, _count(8), values + 1.0, step=7)
    torch.cuda.synchronize()

    for name, expected in before.items():
        if name in {"fatal_estimator_status", "observation_workspace", "signed_core_workspace"}:
            continue
        assert torch.equal(getattr(estimator, name), expected), name
    assert int(estimator.fatal_estimator_status.item()) == 5


def test_lowrank_query_records_fixed_receipt_header() -> None:
    estimator = _estimator(r_max=2)
    _set_query_state(estimator)
    A = _capacity_indices([0, 1, 2, 3])
    S = _capacity_indices([4, 5, 6, 7])
    values = torch.arange(8, dtype=torch.float32, device="cuda")

    estimator.estimate(A, _count(4), S, _count(4), values, step=3)
    torch.cuda.synchronize()
    facts = estimator.query_operation_facts.detach().cpu()
    assert facts.tolist()[:9] == [4, 4, 2, 1, 1, 0, 0, 0, 0]
    assert int(estimator.query_first_failed_step.item()) == -1

    with torch.no_grad():
        estimator.U_storage[:, 1] = 0.0
        estimator.U_storage[3, 1] = 1.0
    estimator.estimate(A, _count(4), S, _count(4), values, step=4)
    torch.cuda.synchronize()
    facts = estimator.query_operation_facts.detach().cpu()
    assert int(estimator.fatal_estimator_status.item()) == 5
    assert facts.tolist()[:9] == [4, 4, 2, 0, 1, 0, 0, 0, 0]
    assert int(estimator.query_first_failed_step.item()) == 4


def test_lowrank_query_rejects_negative_step_at_native_boundary() -> None:
    estimator = _estimator()
    _set_query_state(estimator)
    with pytest.raises(RuntimeError, match="global_step must be nonnegative"):
        _direct_query(estimator, step=-1)


def test_lowrank_query_zero_dormant_work_is_a_no_op() -> None:
    estimator = _estimator()
    _set_query_state(estimator)
    estimator.mean_out.fill_(17.0)
    _direct_query(estimator, active_count=8, dormant_count=0)
    facts = estimator.query_operation_facts.detach().cpu()
    assert facts.tolist()[:4] == [8, 0, 1, 0]
    assert int(estimator.query_first_failed_step.item()) == -1
    assert torch.all(estimator.mean_out == 17.0)


def test_lowrank_estimate_rejects_nonzero_inactive_suffix_columns() -> None:
    estimator = _estimator(
        r_max=2,
        write_conditional_variance=True,
        write_unconditional_variance=True,
    )
    with torch.no_grad():
        estimator.mu.zero_()
        estimator.D.fill_(1.0)
        estimator.U_storage.zero_()
        estimator.U_storage[:, 0] = torch.linspace(0.05, 0.4, 8, dtype=torch.float32, device="cuda")
        estimator.U_storage[3, 1] = 1.0
        estimator.factor_width.fill_(1)
    A = _capacity_indices([0, 1, 2, 3])
    S = _capacity_indices([4, 5, 6, 7])
    estimator.mean_out.fill_(-11.0)
    estimator.conditional_out.fill_(-22.0)
    estimator.unconditional_out.fill_(-33.0)

    estimator.estimate(
        A,
        _count(4),
        S,
        _count(4),
        torch.arange(8, dtype=torch.float32, device="cuda"),
        step=0,
    )
    torch.cuda.synchronize()

    assert int(estimator.fatal_estimator_status.item()) == 5
    assert torch.all(estimator.mean_out == -11.0)
    assert torch.all(estimator.conditional_out == -22.0)
    assert torch.all(estimator.unconditional_out == -33.0)


def test_lowrank_observe_drops_full_boundary_tie_group() -> None:
    estimator = _estimator(d=4, r_max=1, eig_tol=1.0e-6, eig_abs_tol=1.0e-8)
    A = torch.arange(4, dtype=torch.int64, device="cuda")
    with torch.no_grad():
        estimator.mu.zero_()
        estimator.D.zero_()
        estimator.U_storage.zero_()
        estimator.U_storage[0, 0] = 1.0
        estimator.factor_width.fill_(1)
        estimator.observation_count_device.fill_(1)
    value = torch.tensor([0.0, 1.4142135, 0.0, 0.0], dtype=torch.float32, device="cuda")

    estimator.observe(A, _count(4), value, step=1)
    torch.cuda.synchronize()

    assert int(estimator.fatal_estimator_status.item()) == 0
    assert int(estimator.factor_width.item()) == 0
    assert int(estimator.observe_i64[18].item()) == 2
    assert int(estimator.observe_i64[14].item()) >= 2


def test_lowrank_observe_fixes_non_tied_and_tied_eigenvector_signs() -> None:
    """Projected factor signs use the largest component and the first index on ties."""
    estimator = _estimator(d=4, r_max=1, eig_tol=0.0, eig_abs_tol=0.0)
    active = torch.arange(4, dtype=torch.int64, device="cuda")
    estimator.observe(active, _count(4), torch.zeros(4, dtype=torch.float32, device="cuda"), step=0)
    estimator.observe(
        active,
        _count(4),
        torch.tensor([0.0, -2.0, 1.0, 0.0], dtype=torch.float32, device="cuda"),
        step=1,
    )
    torch.cuda.synchronize()
    assert estimator.factor_width.item() == 1
    assert estimator.U_storage[1, 0].item() > 0.0

    estimator = _estimator(d=4, r_max=1, eig_tol=0.0, eig_abs_tol=0.0)
    estimator.observe(active, _count(4), torch.zeros(4, dtype=torch.float32, device="cuda"), step=0)
    estimator.observe(
        active,
        _count(4),
        torch.tensor([-1.0, -1.0, 0.0, 0.0], dtype=torch.float32, device="cuda"),
        step=1,
    )
    torch.cuda.synchronize()
    assert estimator.factor_width.item() == 1
    assert estimator.U_storage[0, 0].item() > 0.0


def test_lowrank_committed_state_has_finite_bounded_psd_components() -> None:
    """A real observation sequence leaves finite factors and bounded non-negative D."""
    estimator = _estimator(d=8, r_max=2)
    active = torch.arange(8, dtype=torch.int64, device="cuda")
    estimator.observe(active, _count(8), torch.linspace(-2.0, 2.0, 8, device="cuda"), step=0)
    estimator.observe(active, _count(8), torch.linspace(2.0, -2.0, 8, device="cuda"), step=1)
    torch.cuda.synchronize()

    assert torch.isfinite(estimator.D).all()
    assert torch.isfinite(estimator.U_storage).all()
    assert torch.all(estimator.D >= 0.0)
    assert torch.all(estimator.D <= estimator.options.psd.d_max)


def test_lowrank_posterior_kernel_does_not_regress_to_single_thread_launch(
    repository_root,
) -> None:
    source = (repository_root / "src" / "cat" / "kernels" / "cuda" / "estimation.cu").read_text(
        encoding="utf-8"
    )

    assert "posterior_kernel<<<1, 1" not in source
    assert "posterior_output_kernel<<<output_blocks, kThreads" in source
    assert "no_dormant" in source


def test_lowrank_posterior_small_system_follows_specified_fp64_operand_order(repository_root) -> None:
    """The Woodbury system forms d_inv times each FP64 operand before the U product."""

    source = (repository_root / "src/cat/kernels/cuda/estimation.cu").read_text(encoding="utf-8")
    assert "value += u_row * (u_col * inv_d);" in source
    assert "value += u_row * (static_cast<double>(h) * inv_d);" in source
    assert "build_small_system_kernel" in source
    assert "solve_small_system_kernel" in source


def test_lowrank_posterior_inverse_backward_substitution_uses_forward_solution(repository_root) -> None:
    """The inverse reconstruction must use each column's forward-solved right-hand side."""

    source = (repository_root / "src/cat/kernels/cuda/estimation.cu").read_text(encoding="utf-8")
    inverse_block = source[
        source.index("  if (needs_inverse) {") :
        source.index("  for (long long row = 0; row < r_max; ++row) {\n    if (!isfinite(solution[row]))")
    ]
    assert "x -= inverse[k * r_max + row] * rhs[k];" in inverse_block
    assert "rhs[row] = x / inverse[row * r_max + row];" in inverse_block
    assert "matrix[row * r_max + col] = rhs[row];" in inverse_block
    assert "x -= inverse[k * r_max + row] * matrix[k * r_max + col];" not in inverse_block


def test_lowrank_observe_kernel_uses_staged_parallel_launches(repository_root) -> None:
    source = (repository_root / "src" / "cat" / "kernels" / "cuda" / "observation.cu").read_text(
        encoding="utf-8"
    )

    assert "observe_kernel<<<1, 1" not in source
    assert "build_observation_candidate_kernel<<<row_blocks, kThreads" in source
    assert "commit_projected_candidate_kernel<<<row_blocks, kThreads" in source
    assert "gram[row * k + col] = value" in source
    assert "offdiag(V^T B V)" in source
    assert "diagonalisation_error_sq += value" in source
    assert "diagonalisation_error_sq += transformed * transformed" not in source


def test_lowrank_observe_residual_reduction_uses_the_wider_native_launch(repository_root) -> None:
    """The high-volume residual scan uses a wider CAT-owned CUDA reduction block."""

    source = (repository_root / "src" / "cat" / "kernels" / "cuda" / "observation.cu").read_text(
        encoding="utf-8"
    )
    residual_kernel = source[
        source.index("__global__ void block_residual_reduction_kernel") :
        source.index("__global__ void finalise_block_residual_kernel")
    ]
    assert "__shared__ double partial[kResidualThreads];" in residual_kernel
    launcher = source[source.index("void launch_lowrank_observe_active_compact_out") :]
    assert "block_residual_reduction_kernel<<<static_cast<unsigned int>(residual_items), kResidualThreads" in launcher
    assert "candidate_aa_sq = candidate_lowrank_fro_sq" in source
    assert "candidate_aa_sq < -candidate_aa_allowance" in source


def test_lowrank_observe_residual_reduction_mirrors_symmetric_gram_entries(repository_root) -> None:
    """Raw and candidate Gram blocks must reuse symmetric entries during residual reduction."""

    source = (repository_root / "src" / "cat" / "kernels" / "cuda" / "observation.cu").read_text(
        encoding="utf-8"
    )
    assert "write_symmetric_residual_item" in source
    assert "if (left > right)" in source
    assert "value += static_cast<double>(Q[basis * d + row]) * coefficients" in source
    assert "const float cast_value = static_cast<float>(value);" in source


def test_lowrank_observe_does_not_clear_fully_written_qr_input(repository_root) -> None:
    """The candidate kernel writes every QR input element before the solver launch."""

    source = (repository_root / "src" / "cat" / "kernels" / "cuda" / "observation.cu").read_text(
        encoding="utf-8"
    )
    launcher = source[source.index("void launch_lowrank_observe_active_compact_out") :]
    candidate = source[
        source.index("__global__ void build_observation_candidate_kernel") :
        source.index("__global__ void form_signed_core_kernel")
    ]
    assert "cudaMemsetAsync(ws.W" not in launcher
    assert "W[col * d + row] = value;" in candidate
    assert "W[(r_max + col) * d + row] = value;" in candidate
    assert "W[2 * r_max * d + row] = innovation;" in candidate


def test_observation_membership_clear_and_population_share_one_kernel(repository_root) -> None:
    """Membership clearing and scattered active entries are prepared in one ordered kernel."""
    source = (repository_root / "src" / "cat" / "kernels" / "cuda" / "observation.cu").read_text(
        encoding="utf-8"
    )
    start = source.index("__global__ void prepare_observation_active_kernel")
    end = source.index("__global__ void validate_observation_header_kernel")
    kernel = source[start:end]
    assert "active_membership[row] = 0;" in kernel
    assert "active_membership[index] = 1;" in kernel
    assert "active_position[index] = static_cast<int>(row);" in kernel
    assert "if (row >= n_A)" in kernel


def test_partial_observation_launches_combined_membership_preparation(repository_root) -> None:
    """Partial observations launch the combined membership preparation after header checks."""
    source = (repository_root / "src" / "cat" / "kernels" / "cuda" / "observation.cu").read_text(
        encoding="utf-8"
    )
    launcher = source[source.index("void launch_lowrank_observe_active_compact_out") :]
    header_call = launcher.index("validate_observation_header_kernel<<<1, 1, 0, stream")
    prepare_call = launcher.index("prepare_observation_active_kernel<<<row_blocks, kThreads")
    assert header_call < prepare_call
    candidate = source[
        source.index("__global__ void build_observation_candidate_kernel") :
        source.index("__global__ void form_signed_core_kernel")
    ]
    assert "const long long* A" in candidate
    assert "if (A[row] != row)" in candidate
    assert "if (!finite_float(g_A[row]))" in candidate


def test_scattered_active_observation_is_repeatable() -> None:
    """A scattered active set must produce the same covariance on repeated runs."""
    active = torch.tensor([1, 257, 513, 769], dtype=torch.int64, device="cuda")
    values = torch.tensor([0.25, -0.5, 0.75, -1.0], dtype=torch.float32, device="cuda")
    active_capacity = torch.zeros(1024, dtype=torch.int64, device="cuda")
    active_capacity[: active.numel()] = active
    value_capacity = torch.zeros(1024, dtype=torch.float32, device="cuda")
    value_capacity[: values.numel()] = values
    results = []
    for _ in range(2):
        estimator = _estimator(d=1024, r_max=2)
        estimator.D.fill_(0.5)
        estimator.U_storage[:, 0] = 0.01
        estimator.U_storage[:, 1] = -0.02
        estimator.factor_width.fill_(2)
        estimator.observe(active_capacity, _count(active.numel()), value_capacity, step=3)
        torch.cuda.synchronize()
        assert estimator.fatal_estimator_status.item() == 0
        results.append(_cov(estimator).clone())
    torch.testing.assert_close(results[0], results[1], rtol=0.0, atol=0.0)


def test_repeated_sparse_observations_preserve_membership_results() -> None:
    """Repeated sparse updates must remain deterministic across the full update sequence."""
    observations = (
        ([1, 257, 513, 769], [0.25, -0.5, 0.75, -1.0]),
        ([3, 259, 515, 771], [-0.2, 0.4, -0.6, 0.8]),
        ([5, 261, 517, 773], [0.1, -0.3, 0.5, -0.7]),
    )
    active_capacity = torch.zeros(1024, dtype=torch.int64, device="cuda")
    value_capacity = torch.zeros(1024, dtype=torch.float32, device="cuda")
    results = []
    for _ in range(2):
        estimator = _estimator(d=1024, r_max=2)
        estimator.D.fill_(0.5)
        estimator.U_storage[:, 0] = 0.01
        estimator.U_storage[:, 1] = -0.02
        estimator.factor_width.fill_(2)
        for step, (active_list, value_list) in enumerate(observations, start=3):
            active = torch.tensor(active_list, dtype=torch.int64, device="cuda")
            values = torch.tensor(value_list, dtype=torch.float32, device="cuda")
            active_capacity.zero_()
            active_capacity[: active.numel()] = active
            value_capacity.zero_()
            value_capacity[: values.numel()] = values
            estimator.observe(active_capacity, _count(active.numel()), value_capacity, step=step)
        torch.cuda.synchronize()
        assert estimator.fatal_estimator_status.item() == 0
        results.append(_cov(estimator).clone())
    torch.testing.assert_close(results[0], results[1], rtol=0.0, atol=0.0)


def test_full_active_observation_remains_a_stable_control() -> None:
    """The full-active path must remain valid while sparse membership is repaired."""
    estimator = _estimator(d=32, r_max=2)
    estimator.D.fill_(0.5)
    estimator.U_storage[:, 0] = 0.01
    estimator.U_storage[:, 1] = -0.02
    estimator.factor_width.fill_(2)
    active = torch.arange(32, dtype=torch.int64, device="cuda")
    values = torch.linspace(-0.5, 0.5, 32, device="cuda")
    estimator.observe(active, _count(32), values, step=3)
    torch.cuda.synchronize()
    assert estimator.fatal_estimator_status.item() == 0
    assert estimator.observation_count_device.item() == 1
    assert torch.isfinite(_cov(estimator)).all().item()


def test_lowrank_report_preserves_maxima_and_totals() -> None:
    estimator = _estimator(d=8, r_max=2, expected_warmup_observations=2)
    active = torch.arange(8, dtype=torch.int64, device="cuda")
    estimator.observe(active, _count(8), torch.linspace(-1.0, 1.0, 8, device="cuda"), step=0)
    estimator.observe(active, _count(8), torch.linspace(1.0, -1.0, 8, device="cuda"), step=1)
    torch.cuda.synchronize()

    first = estimator.report()
    second = estimator.report()
    persistent = {
        key: value
        for key, value in first.items()
        if key.endswith("_max") or key.endswith("_total")
    }
    assert persistent
    for key, value in persistent.items():
        assert second[key] == value, key


def test_lowrank_observe_telemetry_separates_last_from_max(repository_root) -> None:
    """Observation telemetry overwrites latest values while retaining maxima."""
    source = (repository_root / "src" / "cat" / "kernels" / "cuda" / "observation.cu").read_text(
        encoding="utf-8"
    )
    assert "observe_f64[kProjectionAAResidualFroLast] = aa_residual_fro;" in source
    assert "fmax(observe_f64[kProjectionAAResidualFroMax], aa_residual_fro)" in source
    assert "observe_f64[kProjectionMarginalResidualLast] = marginal_residual;" in source
    assert "fmax(observe_f64[kProjectionMarginalResidualMax], marginal_residual)" in source
    assert "observe_f64[kDiagonalProjectionMassLast] = diagonal_projection_mass;" in source
    assert "fmax(observe_f64[kDiagonalProjectionMassMax], diagonal_projection_mass)" in source
    assert "observe_i64[kProjectionCount] += 1;" in source
    assert "observe_i64[kPostCastZeroDirectionCountTotal] += post_cast_zero;" in source
    assert "observe_i64[kDiagonalProjectionCoordinateCountTotal] += diagonal_projection_count;" in source


def test_lowrank_metadata_reduces_negative_diagonal_projection_count_and_mass(repository_root) -> None:
    """Metadata reduction counts negative remainders and sums their magnitude."""

    source = (repository_root / "src/cat/kernels/cuda/observation.cu").read_text(encoding="utf-8")
    finaliser = source[source.index("__global__ void finalise_candidate_metadata_kernel") :]
    assert "long long diagonal_projection_count = 0;" in finaliser
    assert "double diagonal_projection_mass = 0.0;" in finaliser
    assert "if (remainder < 0.0)" in finaliser
    assert "diagonal_projection_count += 1;" in finaliser
    assert "diagonal_projection_mass += -remainder;" in finaliser
    assert "meta[kMetaDiagonalProjectionCount] =" in finaliser
    assert "meta[kMetaDiagonalProjectionMass] =" in finaliser
    candidate = source[
        source.index("__global__ void form_projected_candidate_kernel") :
        source.index("__global__ void compact_post_cast_candidate_kernel")
    ]
    assert "const double final_D = fmax(remainder, 0.0);" in candidate
    assert "if (!isfinite(raw_marginal_value) || !isfinite(factor_mass_row) || !isfinite(remainder))" in candidate
    assert candidate.index("const double final_D = fmax(remainder, 0.0);") > candidate.index(
        "if (!isfinite(raw_marginal_value) || !isfinite(factor_mass_row) || !isfinite(remainder))"
    )


def test_lowrank_metadata_reduces_committed_diagonal_minimum_and_maximum_in_fp64(repository_root) -> None:
    """Finalisation computes diagonal extrema from committed FP32 values widened to FP64."""

    source = (repository_root / "src/cat/kernels/cuda/observation.cu").read_text(encoding="utf-8")
    finaliser = source[source.index("__global__ void finalise_candidate_metadata_kernel") :]
    assert "double diagonal_min = partials != nullptr ? CUDART_INF : static_cast<double>(candidate_D[0]);" in finaliser
    assert "diagonal_min = fmin(diagonal_min, static_cast<double>(candidate_D[row]));" in finaliser
    assert "diagonal_max = fmax(diagonal_max, static_cast<double>(candidate_D[row]));" in finaliser
    assert "meta[kMetaDiagonalMin] = diagonal_min;" in finaliser
    assert "meta[kMetaDiagonalMax] = diagonal_max;" in finaliser


def test_lowrank_observe_uses_fixed_library_qr_and_fp64_eigenpairs(repository_root) -> None:
    """Production projection uses the fixed CUDA library numerical route."""
    source = (repository_root / "src/cat/kernels/cuda/observation.cu").read_text(encoding="utf-8")
    for name in ("cusolverDnSgeqrf(", "cusolverDnSorgqr(", "cusolverDnDsyevd("):
        assert name in source
    assert "const int qr_width" not in source
    assert "active_count.item<int64_t>()" not in source
    assert "for (int sweep" not in source
    assert "W[row * k + col] -= projection" not in source
def test_lowrank_observe_exposes_explicit_projection_pipeline_stages(repository_root) -> None:
    """The native operator keeps QR, projection, residual and commit stages explicit."""

    source = (repository_root / "src/cat/kernels/cuda/observation.cu").read_text(encoding="utf-8")
    stages = (
        "build_observation_candidate_kernel<<<",
        "form_signed_core_kernel<<<",
        "project_core_kernel<<<",
        "finalise_block_residual_kernel<<<",
        "commit_projected_candidate_kernel<<<",
    )
    positions = [source.index(stage) for stage in stages]
    assert positions == sorted(positions)


def test_lowrank_metadata_scan_owns_candidate_residual_row_sums(repository_root) -> None:
    """Candidate residual row terms are reduced during the existing metadata scan."""

    source = (repository_root / "src" / "cat" / "kernels" / "cuda" / "observation.cu").read_text(
        encoding="utf-8"
    )
    metadata_rows = source[
        source.index("__global__ void finalise_candidate_metadata_rows_kernel") :
        source.index("__global__ void finalise_candidate_metadata_kernel")
    ]
    assert "candidate_active_sq" in metadata_rows
    assert "partials[offset + 10]" in metadata_rows
    assert "partials[offset + 13]" in metadata_rows
    assert "reduce_candidate_residual_rows_kernel<<<" not in source


def test_lowrank_metadata_partials_do_not_overlap_raw_diagonal_workspace(repository_root) -> None:
    """Metadata row reductions must use storage separate from raw diagonal values."""

    source = (repository_root / "src" / "cat" / "kernels" / "cuda" / "observation.cu").read_text(
        encoding="utf-8"
    )
    assert "double* row_partials;" in source
    assert "ws.row_partials + 10" in source
    assert "active_count.data_ptr<int64_t>()), ws.row_partials," in source
    assert "ws.raw_D + 10" not in source


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("rank", [0, 2])
def test_library_projection_matches_dense_signed_reference(partial: bool, rank: int) -> None:
    """Full and partial native projections agree with the small dense reference."""
    estimator = _estimator(r_max=rank, eig_abs_tol=1e-7, eig_tol=1e-6)
    estimator.D.fill_(0.5)
    estimator.observation_count_device.fill_(3)
    if rank:
        estimator.U_storage[:, 0] = torch.linspace(-0.4, 0.5, 8, device="cuda")
        estimator.U_storage[:, 1] = torch.tensor([0.2, -0.1] * 4, device="cuda")
        estimator.factor_width.fill_(rank)
    active = [0, 2, 4, 6] if partial else list(range(8))
    values = _capacity_values([0.8, -0.6, 0.2, 1.1] if partial else
                              (estimator.U_storage[:, 0].tolist() if rank else [0.5] * 8))
    indices = _capacity_indices(active)
    old_D = estimator.D.double().clone()
    old_U = estimator.U_storage.double().clone()
    active_tensor = torch.tensor(active, device="cuda")
    innovation = torch.zeros(8, dtype=torch.float64, device="cuda")
    innovation[active_tensor] = values[:len(active)].double()
    raw_D = old_D.clone()
    raw_D[active_tensor] *= 0.75
    selected_U = torch.zeros_like(old_U)
    selected_U[active_tensor] = old_U[active_tensor]
    lowrank = old_U @ old_U.T - 0.25 * (selected_U @ selected_U.T)
    lowrank += 3.0 / 16.0 * innovation[:, None] @ innovation[None, :]
    eigenvalues, eigenvectors = torch.linalg.eigh(lowrank)
    keep = eigenvalues > max(1e-7, 1e-6 * eigenvalues[-1].item())
    kept = torch.nonzero(keep).flatten()[-rank:] if rank else torch.empty(0, dtype=torch.int64, device="cuda")
    projected = (eigenvectors[:, kept] * eigenvalues[kept]) @ eigenvectors[:, kept].T
    diagonal = (raw_D + torch.diagonal(lowrank) - torch.diagonal(projected)).clamp_min(0.0)
    expected = projected + torch.diag(diagonal)
    addresses = estimator.observation_workspace.data_ptr(), estimator.signed_core_workspace.data_ptr()
    estimator.observe(indices, _count(len(active)), values, step=3)
    torch.cuda.synchronize()
    assert estimator.fatal_estimator_status.item() == 0
    torch.testing.assert_close(_cov(estimator), expected, rtol=3e-5, atol=3e-6)
    assert estimator.observation_count_device.item() == 4
    width = int(estimator.factor_width.item())
    assert width <= rank
    assert torch.count_nonzero(estimator.U_storage[:, width:]).item() == 0
    assert addresses == (estimator.observation_workspace.data_ptr(), estimator.signed_core_workspace.data_ptr())
    if rank and partial:
        assert estimator.observe_i64[6].item() > 0
    if not partial:
        assert estimator.observe_i64[6].item() == 0
        assert width == rank


def test_multistage_full_and_partial_observations_match_signed_reference() -> None:
    """Cumulative full and partial observations preserve the declared covariance recurrence."""
    rank = 2
    estimator = _estimator(r_max=rank, eig_abs_tol=1e-7, eig_tol=1e-6)
    estimator.D.fill_(0.5)
    estimator.observation_count_device.fill_(3)
    estimator.U_storage[:, 0] = torch.linspace(-0.4, 0.5, 8, device="cuda")
    estimator.U_storage[:, 1] = torch.tensor([0.2, -0.1] * 4, device="cuda")
    estimator.factor_width.fill_(rank)

    diagonal_state = estimator.D.double().clone()
    factor_state = estimator.U_storage.double().clone()
    covariance = torch.diag(diagonal_state) + factor_state @ factor_state.T
    mean = estimator.mu.double().clone()
    observations = (
        (list(range(8)), [0.6, -0.2, 0.9, -0.7, 0.3, 1.1, -0.4, 0.8]),
        ([0, 2, 4, 6], [0.7, -0.5, 0.4, 0.9]),
        ([1, 3, 5, 7], [-0.8, 0.2, 0.6, -0.3]),
    )

    for step, (active, value_list) in enumerate(observations, start=3):
        active_tensor = torch.tensor(active, dtype=torch.int64, device="cuda")
        values = torch.tensor(value_list, dtype=torch.float32, device="cuda")
        old_count = step
        alpha = old_count / float(old_count + 1)
        kappa = old_count / float(old_count + 1) ** 2
        innovation = torch.zeros(8, dtype=torch.float64, device="cuda")
        innovation[active_tensor] = values.double() - mean[active_tensor]
        selected_factor = torch.zeros_like(factor_state)
        selected_factor[active_tensor] = factor_state[active_tensor]
        raw_D = diagonal_state.clone()
        lowrank = factor_state @ factor_state.T
        if len(active) == 8:
            raw_D = alpha * diagonal_state
            lowrank = alpha * lowrank
        else:
            active_mask = torch.zeros(8, dtype=torch.bool, device="cuda")
            active_mask[active_tensor] = True
            raw_D[active_tensor] *= alpha
            lowrank -= (1.0 - alpha) * (selected_factor @ selected_factor.T)
        lowrank += kappa * innovation[:, None] @ innovation[None, :]
        mean = mean + innovation / float(old_count + 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(lowrank)
        keep = eigenvalues > max(1e-7, 1e-6 * eigenvalues[-1].item())
        kept = torch.nonzero(keep).flatten()[-rank:]
        projected = (eigenvectors[:, kept] * eigenvalues[kept]) @ eigenvectors[:, kept].T
        diagonal = (raw_D + torch.diagonal(lowrank) - torch.diagonal(projected)).clamp_min(0.0)
        covariance = projected + torch.diag(diagonal)
        diagonal_state = diagonal
        factor_state = torch.zeros((8, rank), dtype=torch.float64, device="cuda")
        if kept.numel():
            factor_state[:, :kept.numel()] = eigenvectors[:, kept] * torch.sqrt(eigenvalues[kept])

        estimator.observe(
            _capacity_indices(active), _count(len(active)), _capacity_values(value_list), step=step
        )
        torch.cuda.synchronize()
        assert estimator.fatal_estimator_status.item() == 0
        torch.testing.assert_close(estimator.mu.double(), mean, rtol=0.0, atol=2e-6)
        torch.testing.assert_close(_cov(estimator), covariance, rtol=4e-5, atol=5e-6)


@pytest.mark.parametrize("failure", ["candidate", "metadata", "history", "preset", "input", "candidate_nonfinite", "counter_overflow", "new_health_nan"])
def test_invalid_candidate_preserves_complete_committed_publication(failure: str) -> None:
    """Late candidate or metadata rejection preserves every committed byte."""
    estimator = _estimator(r_max=0, d_max=1.0)
    estimator.observation_count_device.fill_(1)
    estimator.D.fill_(0.25)
    if failure == "metadata":
        estimator.observe_f64[0] = float("nan")
    elif failure == "history":
        estimator.history_sequence_base.fill_(torch.iinfo(torch.int64).max)
        estimator.history_count.fill_(1)
    elif failure == "preset":
        estimator.fatal_estimator_status.fill_(73)
    elif failure == "counter_overflow":
        estimator.observe_i64[2] = torch.iinfo(torch.int64).max
    elif failure == "new_health_nan":
        estimator.observe_f64[18] = float("nan")
    names = ("mu", "D", "U_storage", "factor_width", "observation_count_device",
             "observe_i64", "observe_f64", "rank_projection_block_fidelity", "history_count",
             "history_epoch", "history_sequence_base", "history_sequence", "history_negative_rows")
    before = {name: getattr(estimator, name).reshape(-1).view(torch.uint8).clone() for name in names}
    values = torch.full((8,), 4.0 if failure == "candidate" else 0.25, device="cuda")
    if failure == "input":
        values[0] = float("nan")
    elif failure == "candidate_nonfinite":
        values.fill_(torch.finfo(torch.float32).max)
    estimator.observe(torch.arange(8, device="cuda"), _count(8), values, step=9)
    torch.cuda.synchronize()
    assert estimator.fatal_estimator_status.item() != 0
    if failure == "preset":
        assert estimator.fatal_estimator_status.item() == 73
    for name, saved in before.items():
        current = getattr(estimator, name).reshape(-1).view(torch.uint8)
        if name == "observe_i64":
            saved_without_failure_stage = torch.cat((saved[: 6 * 8], saved[7 * 8 :]))
            current_without_failure_stage = torch.cat((current[: 6 * 8], current[7 * 8 :]))
            assert torch.equal(current_without_failure_stage, saved_without_failure_stage), name
            assert getattr(estimator, "observe_i64")[6].item() in {0, 2, 3, 4, 5, 6, 7, 8, 9}
            continue
        assert torch.equal(current, saved), name
    assert estimator.history_pending_index.item() == -1
    assert estimator.observe_first_failed_step.item() == 9
    assert estimator.observe_operation_facts[29].item() == 3


def test_lowrank_variance_does_not_read_factor_width_on_host(repository_root) -> None:
    source = (repository_root / "src" / "cat" / "estimators" / "lowrank_diagonal.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(source)
    variance_source = next(
        ast.get_source_segment(source, node)
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "_variance"
    )

    assert "factor_width.detach().cpu().item()" not in variance_source


def test_lowrank_variance_source_lives_in_lowrank_lane(repository_root) -> None:
    lowrank_cpp = (repository_root / "src" / "cat" / "kernels" / "cpp" / "bindings.cpp").read_text(
        encoding="utf-8"
    )
    lowrank_cu = (repository_root / "src" / "cat" / "kernels" / "cuda" / "estimation.cu").read_text(
        encoding="utf-8"
    )

    assert "lowrank_variance_out" in lowrank_cpp
    assert "lowrank_variance_kernel" in lowrank_cu
    assert "variance.cpp" not in build._CAT_NATIVE_SOURCES
    assert "variance.cu" not in build._CAT_NATIVE_SOURCES


def test_lowrank_query_source_uses_spec_psd_status_codes(repository_root) -> None:
    source = (repository_root / "src" / "cat" / "kernels" / "cuda" / "estimation.cu").read_text(
        encoding="utf-8"
    )

    assert "kStatusSymmetryFailure = 34" in source
    assert "kStatusNoFactorisation = 35" in source
    assert "kStatusIllConditioned = 36" in source
    assert "kStatusNonfiniteSolution = 37" in source
    assert "fatal_estimator_status = kStatusNonfiniteSolution" in source
    assert "scalbn(residual_norm" in source
    assert "const double average = (signbit(lhs) != signbit(rhs_sym)" in source
    assert "set_first_error(fatal_estimator_status, 38)" in source


def test_lowrank_observation_report_names_failure_stage(repository_root) -> None:
    """The observation report must expose a named numerical failure stage."""

    source = (repository_root / "src" / "cat" / "estimators" / "lowrank_diagonal.py").read_text(
        encoding="utf-8"
    )
    assert "LOWRANK_OBSERVE_FAILURE_STAGE_NAMES" in source
    assert '"observe_failure_stage"' in source
    assert '"observe_failure_row"' in source
    assert '"observe_failure_candidate_diagonal"' in source
    assert '"observe_failure_raw_marginal"' in source
    assert '"observe_failure_factor_mass"' in source


def test_lowrank_estimate_uses_cuda_native_linear_algebra() -> None:
    """The estimator query delegates linear algebra to the CUDA distribution lane."""

    source = inspect.getsource(LowRankDiagonalEstimator.estimate)
    assert "self.distribution.conditional(" in source
    assert "torch.linalg" not in source
    assert ".cpu()" not in source
    assert "query_solver_workspace=self.query_solver_workspace" in source


def test_lowrank_estimator_exposes_clamp_telemetry_slots() -> None:
    estimator = _estimator()

    assert int(estimator.query_i64[LOWRANK_QUERY_I64_SLOTS["solve_clamp_fraction_fidelity"]].item()) == 1
    report = estimator.report()
    assert "solve_clamp_fraction_fidelity" in report
    assert "solve_active_diagonal_clamp_count_total" in report
    assert "solve_active_diagonal_clamp_abs_max" in report
    assert "solve_active_diagonal_clamp_fraction_max" in report
    assert "solve_clamp_fraction_warning_count" in report
    assert "solve_conditional_variance_roundoff_clamp_count_total" in report


def test_lowrank_semantic_labels_use_closed_vocabulary() -> None:
    estimator = _estimator()
    estimator.query_i64[LOWRANK_QUERY_I64_SLOTS["conditional_query_semantics_code_last"]] = 1
    estimator.query_i64[LOWRANK_QUERY_I64_SLOTS["conditional_trace_semantics_code_last"]] = 2
    estimator.query_i64[LOWRANK_QUERY_I64_SLOTS["rb_gain_semantics_code_last"]] = 0

    report = estimator.report()
    assert report["conditional_query_semantics_label"] == "unregularised"
    assert report["conditional_trace_semantics_label"] == "regularised_surrogate"
    assert report["rb_gain_semantics_label"] == "not_applicable"


@pytest.mark.parametrize("rank", [0, 2])
@pytest.mark.parametrize("partial", [False, True])
def test_observation_health_facts_equal_committed_storage(rank: int, partial: bool) -> None:
    """Native health facts describe storage precision after full or sparse updates."""
    estimator = _estimator(r_max=rank, expected_warmup_observations=2)
    indices = torch.arange(8, dtype=torch.int64, device="cuda")
    for step in range(2):
        estimator.observe(indices, _count(8), torch.arange(8, device="cuda", dtype=torch.float32) * (step + 1), step=step)
    active = indices.clone()
    if partial:
        active[:3] = torch.tensor([0, 2, 4], device="cuda")
    estimator.observe(active, _count(3 if partial else 8), torch.linspace(-1, 1, 8, device="cuda"), step=2)
    torch.cuda.synchronize()
    assert estimator.fatal_estimator_status.item() == 0
    diagonal = estimator.D.double()
    factor = estimator.U_storage.double()
    expected = (diagonal.sum(), factor.square().sum(), diagonal.min(), diagonal.max())
    actual = estimator.observe_f64[15:19]
    torch.testing.assert_close(actual, torch.stack(expected), rtol=1e-12, atol=1e-12)
    assert estimator.report()["diagonal_mass_final"] == actual[0].item()


def test_lowrank_metadata_committed_trace_sums_diagonal_and_factor_mass(repository_root) -> None:
    """Committed trace metadata uses the stored diagonal plus factor mass."""

    source = (repository_root / "src/cat/kernels/cuda/observation.cu").read_text(encoding="utf-8")
    finaliser = source[source.index("__global__ void finalise_candidate_metadata_kernel") :]
    assert "const double committed = static_cast<double>(candidate_D[row]) + factor_mass;" in finaliser
    assert "committed_trace += committed;" in finaliser
    assert "meta[kMetaCommittedTrace] = committed_trace;" in finaliser


def test_lowrank_mean_only_query_leaves_trace_and_gain_semantics_zero() -> None:
    estimator = _estimator(write_unconditional_variance=False)
    _set_query_state(estimator)

    _direct_query(estimator, write_mean=True)

    assert int(estimator.fatal_estimator_status.item()) == 0
    assert int(estimator.query_i64[LOWRANK_QUERY_I64_SLOTS["conditional_query_semantics_code_last"]].item()) == 1
    assert int(estimator.query_i64[LOWRANK_QUERY_I64_SLOTS["conditional_trace_semantics_code_last"]].item()) == 0
    assert int(estimator.query_i64[LOWRANK_QUERY_I64_SLOTS["rb_gain_semantics_code_last"]].item()) == 0
    facts = estimator.query_operation_facts.detach().cpu().tolist()
    assert facts[16] == 1
    assert facts[17] == 0
    assert facts[18] == 1
    assert facts[19] == 0
    assert int(estimator.query_i64[LOWRANK_QUERY_I64_SLOTS["conditional_variance_call_count"]].item()) == 0
    report = estimator.report()
    assert report["conditional_variance_metrics_applicable"] is False
    assert report["psd_min_cond_var_last"] is None
    assert report["conditional_variance_trace_last"] is None
    assert report["rb_gain_fraction_last"] is None


def test_lowrank_variance_only_query_does_not_read_g_a() -> None:
    """Conditional variance still solves the active system without a mean-gradient buffer."""
    estimator = _estimator(write_conditional_variance=True, write_unconditional_variance=False)
    _set_query_state(estimator)

    _direct_query(
        estimator,
        write_mean=False,
        write_conditional_variance=True,
        g_a_override=estimator.zero_length_query_output,
    )

    assert int(estimator.fatal_estimator_status.item()) == 0
    assert int(estimator.query_i64[LOWRANK_QUERY_I64_SLOTS["conditional_solve_call_count"]].item()) == 1
    assert int(estimator.query_i64[LOWRANK_QUERY_I64_SLOTS["conditional_variance_call_count"]].item()) == 1
    assert estimator.conditional_out.isfinite().all()
    facts = estimator.query_operation_facts.detach().cpu().tolist()
    assert facts[16] == 0
    assert facts[17] == estimator.r_max


def test_lowrank_unconditional_only_query_skips_active_system_and_g_a() -> None:
    """Unconditional variance uses committed state only and does not read active observations."""
    estimator = _estimator(
        r_max=2,
        write_unconditional_variance=True,
        write_conditional_variance=False,
    )
    _set_query_state(estimator)
    state = {
        name: getattr(estimator, name).clone()
        for name in ("mu", "D", "U_storage", "factor_width")
    }

    _direct_query(
        estimator,
        write_mean=False,
        write_conditional_variance=False,
        write_unconditional_variance=True,
        g_a_override=estimator.zero_length_query_output,
    )

    assert int(estimator.fatal_estimator_status.item()) == 0
    assert int(estimator.query_i64[LOWRANK_QUERY_I64_SLOTS["conditional_solve_call_count"]].item()) == 0
    facts = estimator.query_operation_facts.detach().cpu().tolist()
    assert facts[9:19] == [0] * 10
    assert facts[19] == 4
    expected = estimator.D + estimator.U_storage[:, : estimator.factor_width.item()].square().sum(dim=1)
    torch.testing.assert_close(estimator.unconditional_out[:4], expected[4:8])
    for name, before in state.items():
        assert torch.equal(getattr(estimator, name), before), name


def test_lowrank_trace_only_query_leaves_gain_semantics_zero() -> None:
    estimator = _estimator(write_conditional_trace=True, write_unconditional_variance=False)
    _set_query_state(estimator)

    _direct_query(estimator, write_mean=False, write_conditional_trace=True)

    assert int(estimator.fatal_estimator_status.item()) == 0
    assert int(estimator.query_i64[LOWRANK_QUERY_I64_SLOTS["conditional_query_semantics_code_last"]].item()) == 1
    assert int(estimator.query_i64[LOWRANK_QUERY_I64_SLOTS["conditional_trace_semantics_code_last"]].item()) == 1
    assert int(estimator.query_i64[LOWRANK_QUERY_I64_SLOTS["rb_gain_semantics_code_last"]].item()) == 0


def test_lowrank_rb_gain_sets_gain_semantics_only_when_requested() -> None:
    estimator = _estimator(
        write_conditional_trace=True,
        write_unconditional_trace=True,
        write_rb_gain=True,
        write_unconditional_variance=False,
    )
    _set_query_state(estimator)

    _direct_query(
        estimator,
        write_mean=False,
        write_conditional_trace=True,
        write_unconditional_trace=True,
        write_rb_gain=True,
    )

    assert int(estimator.fatal_estimator_status.item()) == 0
    assert int(estimator.query_i64[LOWRANK_QUERY_I64_SLOTS["conditional_query_semantics_code_last"]].item()) == 1
    assert int(estimator.query_i64[LOWRANK_QUERY_I64_SLOTS["conditional_trace_semantics_code_last"]].item()) == 1
    assert int(estimator.query_i64[LOWRANK_QUERY_I64_SLOTS["rb_gain_semantics_code_last"]].item()) == 1


def test_lowrank_clamp_warning_uses_warn_open_fail_closed_interval() -> None:
    at_warn = _estimator(write_unconditional_variance=False)
    _set_query_state(at_warn, clamp_one_active=True)
    _direct_query(at_warn, solve_clamp_fraction_warn=0.25, solve_clamp_fraction_fail=0.5)
    assert int(at_warn.query_i64[LOWRANK_QUERY_I64_SLOTS["solve_clamp_fraction_warning_count"]].item()) == 0
    assert int(at_warn.query_i64[LOWRANK_QUERY_I64_SLOTS["solve_clamp_fraction_fidelity"]].item()) == 1
    assert float(at_warn.query_f64[LOWRANK_QUERY_F64_SLOTS["solve_active_diagonal_clamp_fraction_max"]].item()) == pytest.approx(0.25)

    inside_warning = _estimator(write_unconditional_variance=False)
    _set_query_state(inside_warning, clamp_one_active=True)
    _direct_query(inside_warning, solve_clamp_fraction_warn=0.2, solve_clamp_fraction_fail=0.25)
    assert int(inside_warning.query_i64[LOWRANK_QUERY_I64_SLOTS["solve_clamp_fraction_warning_count"]].item()) == 1
    assert int(inside_warning.query_i64[LOWRANK_QUERY_I64_SLOTS["solve_clamp_fraction_fidelity"]].item()) == 1

    above_fail = _estimator(write_unconditional_variance=False)
    _set_query_state(above_fail, clamp_one_active=True)
    _direct_query(above_fail, solve_clamp_fraction_warn=0.1, solve_clamp_fraction_fail=0.2)
    assert int(above_fail.query_i64[LOWRANK_QUERY_I64_SLOTS["solve_clamp_fraction_warning_count"]].item()) == 0
    assert int(above_fail.query_i64[LOWRANK_QUERY_I64_SLOTS["solve_clamp_fraction_fidelity"]].item()) == 0
