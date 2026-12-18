"""Native query operation-fact ledger checks."""

from __future__ import annotations

import os
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from uuid import uuid4

import pytest
import torch

from cat.estimators.base import _EstimatorRuntime
from cat.estimators.lowrank_diagonal import LOWRANK_QUERY_OPERATION_FACTS, LowRankDiagonalEstimator
from cat.kernels import build
from cat.options import EstimatorOptions, LowRankOptions, PSDOptions


pytestmark = pytest.mark.cuda


def _query_test_source(repo: Path) -> Path:
    """Select an existing current or captured source for the test-only binding."""

    current = (repo / "src/cat/kernels/cuda/estimation.cu").resolve()
    selected = os.environ.get("CAT_RESCUE_TEST_SOURCE")
    if selected is None:
        return current
    path = Path(selected)
    if not selected or not path.is_absolute():
        raise ValueError("CAT_RESCUE_TEST_SOURCE must be an absolute path")
    path = path.resolve()
    if not path.is_file() or (path != current and not path.is_relative_to((repo / "temp").resolve())):
        raise ValueError("CAT_RESCUE_TEST_SOURCE must be current source or a captured source in temp")
    return path


def test_query_test_source_rejects_invalid_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    """The source selector rejects empty, relative and missing paths."""

    repo = Path(__file__).resolve().parents[2]
    monkeypatch.delenv("CAT_RESCUE_TEST_SOURCE", raising=False)
    assert _query_test_source(repo) == (repo / "src/cat/kernels/cuda/estimation.cu").resolve()
    for value in ("", "relative.cu", str(repo / "temp" / "missing-rescue-source.cu")):
        monkeypatch.setenv("CAT_RESCUE_TEST_SOURCE", value)
        with pytest.raises(ValueError, match="CAT_RESCUE_TEST_SOURCE"):
            _query_test_source(repo)


@pytest.fixture(scope="module")
def query_ledger_kernel() -> object:
    """Build a test binding to the actual ledger kernel from this test's source tree."""

    from torch.utils.cpp_extension import load_inline

    abi = os.environ.get("CAT_QUERY_LEDGER_TEST_ABI")
    if abi is None:
        abi = {29: "before", 30: "after"}[LOWRANK_QUERY_OPERATION_FACTS]
    if abi not in {"before", "after"}:
        raise ValueError("CAT_QUERY_LEDGER_TEST_ABI must be before or after")
    repo = Path(__file__).resolve().parents[2]
    root = Path(os.environ["TORCH_EXTENSIONS_DIR"]).resolve()
    if not root.is_relative_to((repo / "temp").resolve()):
        raise ValueError("TORCH_EXTENSIONS_DIR must be inside repository temp")
    build_id = uuid4().hex
    directory = root / f"query_cholesky_ledger_{build_id}"
    directory.mkdir(parents=True, exist_ok=False)
    build._prepare_native_build_environment()
    _, flags = build._release_optimisation_flags()
    source_path = _query_test_source(repo).as_posix()
    cuda_source = r'''
#include "SOURCE_PATH"

void query_ledger(at::Tensor facts, at::Tensor output, at::Tensor error, bool ridge) {
  RIDGE_CHECK
  cat::lowrank::record_query_flops_kernel<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const long long*>(facts.data_ptr<int64_t>()),
      reinterpret_cast<long long*>(output.data_ptr<int64_t>()),
      reinterpret_cast<long long*>(error.data_ptr<int64_t>()) RIDGE_ARGUMENT);
}
'''.replace("SOURCE_PATH", source_path)
    cuda_source = cuda_source.replace(
            "RIDGE_CHECK", 'TORCH_CHECK(!ridge, "before ABI does not support ridge");' if abi == "before" else ""
            ).replace("RIDGE_ARGUMENT", "" if abi == "before" else ", ridge")
    cpp_sources = "void query_ledger(at::Tensor, at::Tensor, at::Tensor, bool);"
    functions = ["query_ledger"]
    if abi == "after":
        cuda_source += r'''
__global__ void test_spectral_condition_kernel(double* candidate, double* work,
    double* vectors, double* eigenvalues, long long n, long long* facts,
    long long* error, double* result) {
  *result = cat::lowrank::spectral_condition(candidate, work, vectors, eigenvalues, n, facts, error);
}
void test_spectral_condition(at::Tensor candidate, at::Tensor work, at::Tensor vectors,
    at::Tensor eigenvalues, at::Tensor facts, at::Tensor error, at::Tensor result) {
  test_spectral_condition_kernel<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>(
      candidate.data_ptr<double>(), work.data_ptr<double>(), vectors.data_ptr<double>(),
      eigenvalues.data_ptr<double>(), candidate.size(0),
      reinterpret_cast<long long*>(facts.data_ptr<int64_t>()),
      reinterpret_cast<long long*>(error.data_ptr<int64_t>()), result.data_ptr<double>());
}
__global__ void test_jacobi_kernel(double* matrix, double* vectors, double* eigenvalues,
    long long n, long long* facts, long long* error, long long* converged) {
  *converged = cat::lowrank::jacobi_eigh(matrix, vectors, eigenvalues, n, facts, error);
}
void test_jacobi(at::Tensor matrix, at::Tensor vectors, at::Tensor eigenvalues,
    at::Tensor facts, at::Tensor error, at::Tensor converged) {
  test_jacobi_kernel<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>(
      matrix.data_ptr<double>(), vectors.data_ptr<double>(), eigenvalues.data_ptr<double>(),
      matrix.size(0), reinterpret_cast<long long*>(facts.data_ptr<int64_t>()),
      reinterpret_cast<long long*>(error.data_ptr<int64_t>()),
      reinterpret_cast<long long*>(converged.data_ptr<int64_t>()));
}
__global__ void test_failed_factorisation_retry_kernel(double* candidate, double* factor,
    double* work, double* vectors, double* eigenvalues, long long* facts,
    long long* error, long long* outcomes, double* condition) {
  outcomes[0] = cat::lowrank::cholesky_factor(candidate, factor, 2);
  candidate[0] += 2.0;
  candidate[3] += 2.0;
  *condition = cat::lowrank::spectral_condition(candidate, work, vectors, eigenvalues, 2, facts, error);
  outcomes[1] = cat::lowrank::cholesky_factor(candidate, factor, 2);
}
void test_failed_factorisation_retry(at::Tensor candidate, at::Tensor factor,
    at::Tensor work, at::Tensor vectors, at::Tensor eigenvalues, at::Tensor facts,
    at::Tensor error, at::Tensor outcomes, at::Tensor condition) {
  test_failed_factorisation_retry_kernel<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>(
      candidate.data_ptr<double>(), factor.data_ptr<double>(), work.data_ptr<double>(),
      vectors.data_ptr<double>(), eigenvalues.data_ptr<double>(),
      reinterpret_cast<long long*>(facts.data_ptr<int64_t>()),
      reinterpret_cast<long long*>(error.data_ptr<int64_t>()),
      reinterpret_cast<long long*>(outcomes.data_ptr<int64_t>()), condition.data_ptr<double>());
}
void test_solve_rescue(at::Tensor matrix, at::Tensor rhs, at::Tensor solution,
    at::Tensor inverse, at::Tensor work, at::Tensor vectors, at::Tensor eigenvalues,
    at::Tensor info, at::Tensor dormant, at::Tensor selector_status,
    at::Tensor estimator_status, at::Tensor query_i64, at::Tensor query_f64,
    at::Tensor facts, at::Tensor error, double jitter_initial, double jitter_multiplier,
    double jitter_max, double condition_fail, bool floor_enabled, bool needs_inverse) {
  cat::lowrank::solve_small_system_kernel<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>(
      matrix.data_ptr<double>(), rhs.data_ptr<double>(), solution.data_ptr<double>(),
      inverse.data_ptr<double>(), work.data_ptr<double>(), vectors.data_ptr<double>(),
      eigenvalues.data_ptr<double>(), info.data_ptr<int>(),
      reinterpret_cast<const long long*>(dormant.data_ptr<int64_t>()),
      selector_status.data_ptr<int>(), estimator_status.data_ptr<int>(),
      0.0, 0.0, 1, jitter_initial, jitter_multiplier, jitter_max, 100.0, condition_fail,
      floor_enabled, reinterpret_cast<long long*>(query_i64.data_ptr<int64_t>()),
      query_f64.data_ptr<double>(), reinterpret_cast<long long*>(facts.data_ptr<int64_t>()),
      reinterpret_cast<long long*>(error.data_ptr<int64_t>()), 2, true, needs_inverse);
}
'''
        cpp_sources += " void test_spectral_condition(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor);"
        cpp_sources += " void test_jacobi(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor);"
        cpp_sources += " void test_failed_factorisation_retry(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor);"
        cpp_sources += " void test_solve_rescue(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, double, double, double, double, bool, bool);"
        functions.extend(["test_spectral_condition", "test_jacobi", "test_failed_factorisation_retry", "test_solve_rescue"])
    return load_inline(
            name=f"cat_query_cholesky_ledger_test_{build_id}",
            cpp_sources=cpp_sources,
            cuda_sources=cuda_source,
            functions=functions,
            extra_cuda_cflags=flags,
            extra_ldflags=build._cusolver_link_flags(),
            build_directory=str(directory),
            with_cuda=True,
            )


def _spectral_receipt(kernel: object, matrix: list[list[float]], initial: int = 0,
                      initial_error: tuple[int, int, int, int] = (0, 0, 0, 0)) -> tuple[int, list[int], float, torch.Tensor]:
    candidate = torch.tensor(matrix, dtype=torch.float64, device="cuda")
    work = torch.empty_like(candidate)
    vectors = torch.empty_like(candidate)
    eigenvalues = torch.empty(candidate.shape[0], dtype=torch.float64, device="cuda")
    facts = torch.zeros(30, dtype=torch.int64, device="cuda")
    facts[29] = initial
    error = torch.tensor(initial_error, dtype=torch.int64, device="cuda")
    result = torch.empty((), dtype=torch.float64, device="cuda")
    kernel.test_spectral_condition(candidate, work, vectors, eigenvalues, facts, error, result)
    torch.cuda.synchronize()
    return int(facts[29].item()), error.cpu().tolist(), float(result.item()), eigenvalues.cpu()


def test_query_rescue_jacobi_counts_actual_rotations(query_ledger_kernel: object) -> None:
    assert os.environ.get("CAT_QUERY_LEDGER_TEST_ABI") == "after"
    diagonal = _spectral_receipt(query_ledger_kernel, [[2.0, 0.0], [0.0, 1.0]])
    one_rotation = _spectral_receipt(query_ledger_kernel, [[2.0, 1.0], [1.0, 2.0]])
    no_ratio = _spectral_receipt(query_ledger_kernel, [[0.0, 0.0], [0.0, 1.0]])
    repeated = _spectral_receipt(query_ledger_kernel, [[2.0, 1.0], [1.0, 2.0]], 29)
    assert diagonal[:3] == (1, [0, 0, 0, 0], 2.0)
    assert one_rotation[:3] == (29, [0, 0, 0, 0], 3.0)
    assert no_ratio[0:2] == (0, [0, 0, 0, 0])
    assert repeated[:3] == (58, [0, 0, 0, 0], 3.0)
    multiple = _spectral_receipt(query_ledger_kernel, [[4.0, 1.0, 0.5], [1.0, 3.0, 0.25], [0.5, 0.25, 2.0]])
    assert multiple[1] == [0, 0, 0, 0]
    assert multiple[0] > 41 and (multiple[0] - 1) % 40 == 0
    matrix = torch.tensor([[2.0, 1.0], [1.0, 2.0]], dtype=torch.float64, device="cuda")
    vectors = torch.empty_like(matrix)
    eigenvalues = torch.empty(2, dtype=torch.float64, device="cuda")
    facts = torch.zeros(30, dtype=torch.int64, device="cuda")
    error = torch.zeros(4, dtype=torch.int64, device="cuda")
    converged = torch.zeros((), dtype=torch.int64, device="cuda")
    query_ledger_kernel.test_jacobi(matrix, vectors, eigenvalues, facts, error, converged)
    torch.cuda.synchronize()
    assert int(converged.item()) == 1
    assert int(facts[29].item()) == 28
    assert error.cpu().tolist() == [0, 0, 0, 0]


def test_query_failed_factorisation_then_successful_retry(query_ledger_kernel: object) -> None:
    """Exercise the actual factorisation and condition routines across a failed initial matrix."""

    assert os.environ.get("CAT_QUERY_LEDGER_TEST_ABI") == "after"
    candidate = torch.tensor([[-1.0, 0.0], [0.0, 2.0]], dtype=torch.float64, device="cuda")
    factor = torch.empty_like(candidate)
    work = torch.empty_like(candidate)
    vectors = torch.empty_like(candidate)
    eigenvalues = torch.empty(2, dtype=torch.float64, device="cuda")
    facts = torch.zeros(30, dtype=torch.int64, device="cuda")
    error = torch.zeros(4, dtype=torch.int64, device="cuda")
    outcomes = torch.empty(2, dtype=torch.int64, device="cuda")
    condition = torch.empty((), dtype=torch.float64, device="cuda")
    query_ledger_kernel.test_failed_factorisation_retry(
        candidate, factor, work, vectors, eigenvalues, facts, error, outcomes, condition)
    torch.cuda.synchronize()
    assert outcomes.cpu().tolist() == [0, 1]
    assert float(condition.item()) == 4.0
    assert int(facts[29].item()) == 1
    assert error.cpu().tolist() == [0, 0, 0, 0]
    torch.testing.assert_close(factor, torch.tensor([[1.0, 0.0], [0.0, 2.0]],
                                                   dtype=torch.float64, device="cuda"))


@pytest.mark.parametrize("floor_only", [False, True], ids=["jitter", "floor"])
def test_solve_kernel_rescue_after_failed_initial_factorisation(
        query_ledger_kernel: object, floor_only: bool) -> None:
    """Exercise the production solve kernel with a controlled indefinite input matrix."""

    assert os.environ.get("CAT_QUERY_LEDGER_TEST_ABI") == "after"
    matrix = torch.tensor([[-1.0, 0.0], [0.0, 2.0]], dtype=torch.float64, device="cuda")
    rhs = torch.ones(2, dtype=torch.float64, device="cuda")
    solution = torch.empty_like(rhs)
    inverse = torch.empty_like(matrix)
    work = torch.empty_like(matrix)
    vectors = torch.empty_like(matrix)
    eigenvalues = torch.tensor([-1.0, 2.0], dtype=torch.float64, device="cuda")
    info = torch.zeros((), dtype=torch.int32, device="cuda")
    dormant = torch.ones((), dtype=torch.int64, device="cuda")
    selector_status = torch.zeros((), dtype=torch.int32, device="cuda")
    estimator_status = torch.zeros((), dtype=torch.int32, device="cuda")
    query_i64 = torch.zeros(32, dtype=torch.int64, device="cuda")
    query_f64 = torch.zeros(32, dtype=torch.float64, device="cuda")
    facts = torch.zeros(30, dtype=torch.int64, device="cuda")
    error = torch.zeros(4, dtype=torch.int64, device="cuda")
    query_ledger_kernel.test_solve_rescue(
        matrix, rhs, solution, inverse, work, vectors, eigenvalues, info, dormant,
        selector_status, estimator_status, query_i64, query_f64, facts, error,
        2.0, 10.0, 0.0 if floor_only else 2.0, 100.0, True, False)
    torch.cuda.synchronize()
    assert int(estimator_status.item()) == 0
    assert error.cpu().tolist() == [0, 0, 0, 0]
    assert facts[11:17].cpu().tolist() == ([2, 1, 0, 1, 1, 1] if floor_only else [2, 1, 2, 0, 0, 1])
    assert int(facts[28].item()) == (0 if floor_only else 1)
    assert int(facts[29].item()) == (2 if floor_only else 1)
    assert int(query_i64[10].item()) == 1
    assert float(query_f64[2].item()) == (0.0 if floor_only else 2.0)
    expected = [0.5, 0.5] if floor_only else [1.0, 0.25]
    torch.testing.assert_close(solution, torch.tensor(expected, dtype=torch.float64, device="cuda"))


def _run_solve_rescue(kernel: object, diagonal: tuple[float, float], *, initial: float,
                      maximum: float, floor_enabled: bool, rhs_value: float = 1.0,
                      needs_inverse: bool = False) -> tuple[torch.Tensor, ...]:
    """Run the production solve kernel with controlled two-dimensional inputs."""

    matrix = torch.diag(torch.tensor(diagonal, dtype=torch.float64, device="cuda"))
    rhs = torch.full((2,), rhs_value, dtype=torch.float64, device="cuda")
    solution = torch.empty_like(rhs)
    inverse, work, vectors = (torch.empty_like(matrix) for _ in range(3))
    eigenvalues = torch.tensor(diagonal, dtype=torch.float64, device="cuda")
    info = torch.zeros((), dtype=torch.int32, device="cuda")
    dormant = torch.ones((), dtype=torch.int64, device="cuda")
    selector = torch.zeros((), dtype=torch.int32, device="cuda")
    status = torch.zeros((), dtype=torch.int32, device="cuda")
    query_i64 = torch.zeros(32, dtype=torch.int64, device="cuda")
    query_i64[1], query_i64[15] = 1, 1
    query_f64 = torch.zeros(32, dtype=torch.float64, device="cuda")
    facts = torch.zeros(30, dtype=torch.int64, device="cuda")
    error = torch.zeros(4, dtype=torch.int64, device="cuda")
    kernel.test_solve_rescue(matrix, rhs, solution, inverse, work, vectors, eigenvalues, info,
                             dormant, selector, status, query_i64, query_f64, facts, error,
                             initial, 10.0, maximum, 100.0, floor_enabled, needs_inverse)
    torch.cuda.synchronize()
    return status, query_i64, query_f64, facts, error, solution


@pytest.mark.parametrize("diagonal,initial,maximum,floor,expected", [
    ((1.0, 2.0), 0.5, 0.5, True, (0, 0, 0, 0.0, 0.0, 2.0, 1)),
    ((-1.0, 2.0), 2.0, 2.0, True, (1, 0, 1, 2.0, 0.0, 4.0, 2)),
    ((-1.0, 2.0), 0.5, 0.5, True, (1, 1, 1, 0.0, 0.5, 4.0, 2)),
    ((-1.0, 2.0), 2.0, 0.0, True, (1, 1, 0, 0.0, 2.0, 1.0, 2)),
])
def test_solve_rescue_accepted_jitter_and_floor_facts(
        query_ledger_kernel: object, diagonal: tuple[float, float], initial: float,
        maximum: float, floor: bool, expected: tuple[int, int, int, float, float, float, int]) -> None:
    """Publish the accepted candidate while retaining actual retry work."""

    status, qi, qf, facts, error, _ = _run_solve_rescue(
        query_ledger_kernel, diagonal, initial=initial, maximum=maximum, floor_enabled=floor)
    rescue, floor_count, retries, jitter, eigen_floor, condition, semantics = expected
    assert int(status.item()) == 0
    assert error.cpu().tolist() == [0, 0, 0, 0]
    assert (int(qi[10].item()), int(qi[11].item()), int(facts[28].item())) == (rescue, floor_count, retries)
    assert (float(qf[2].item()), float(qf[4].item()), float(qf[0].item())) == (jitter, eigen_floor, condition)
    assert int(qi[15].item()) == semantics
    if not rescue:
        expected_facts, expected_work = [1, 1, 0, 0, 0, 1], 0
    elif not floor_count:
        expected_facts, expected_work = [2, 1, 2, 0, 0, 1], 1
    elif retries:
        expected_facts, expected_work = [3, 1, 2, 1, 1, 1], 2
    else:
        expected_facts, expected_work = [2, 1, 0, 1, 1, 1], 2
    assert facts[11:17].cpu().tolist() == expected_facts
    assert int(facts[29].item()) == expected_work


def test_solve_failed_rescue_does_not_publish_accepted_facts(query_ledger_kernel: object) -> None:
    """A failed solve records retry work but no accepted rescue or magnitude."""

    status, qi, qf, facts, error, _ = _run_solve_rescue(
        query_ledger_kernel, (-1.0, 2.0), initial=0.5, maximum=0.5, floor_enabled=False)
    assert int(status.item()) == 35
    assert error.cpu().tolist() == [0, 0, 0, 0]
    assert (int(qi[10].item()), int(qi[11].item()), int(facts[28].item())) == (0, 0, 1)
    assert (float(qf[2].item()), float(qf[4].item())) == (0.0, 0.0)
    assert int(qi[15].item()) == 1
    assert facts[11:17].cpu().tolist() == [2, 0, 2, 0, 0, 0]
    assert int(facts[29].item()) == 0


@pytest.mark.parametrize("inverse", [False, True], ids=["solution", "inverse"])
def test_solve_nonfinite_outputs_retains_accepted_factorisation_facts(
        query_ledger_kernel: object, inverse: bool) -> None:
    """Accepted-factorisation telemetry survives a later nonfinite output."""

    diagonal = (1e-320, 1e-320) if inverse else (1.0, 2.0)
    status, qi, qf, facts, error, _ = _run_solve_rescue(
        query_ledger_kernel, diagonal, initial=0.5, maximum=0.5, floor_enabled=True,
        rhs_value=0.0 if inverse else float("inf"), needs_inverse=inverse)
    assert int(status.item()) == 37
    assert error.cpu().tolist() == [0, 0, 0, 0]
    assert (int(qi[10].item()), int(qi[11].item())) == (0, 0)
    assert (float(qf[2].item()), float(qf[4].item())) == (0.0, 0.0)
    assert float(qf[0].item()) == (1.0 if inverse else 2.0)
    assert facts[11:17].cpu().tolist() == [1, 1, 0, 0, 0, 1]
    assert int(facts[29].item()) == 0
    if inverse:
        assert torch.isfinite(_).all().item()


def test_query_rescue_jacobi_fact_overflow_preserves_science(query_ledger_kernel: object) -> None:
    assert os.environ.get("CAT_QUERY_LEDGER_TEST_ABI") == "after"
    matrix = [[2.0, 1.0], [1.0, 2.0]]
    baseline = _spectral_receipt(query_ledger_kernel, matrix)
    overflow = _spectral_receipt(query_ledger_kernel, matrix, 2**63 - 2)
    assert overflow[1][0] == 3
    assert overflow[2] == baseline[2]
    assert torch.equal(overflow[3], baseline[3])
    first_error = (3, 7, 5, 6)
    retained = _spectral_receipt(query_ledger_kernel, matrix, 2**63 - 2, first_error)
    assert retained[1] == list(first_error)
    assert retained[2] == baseline[2]
    assert torch.equal(retained[3], baseline[3])


@pytest.mark.parametrize("active", [0, 2])
@pytest.mark.parametrize("dormant", [1, 3])
@pytest.mark.parametrize("rank", [0, 1, 2])
@pytest.mark.parametrize("ridge", [False, True])
@pytest.mark.parametrize("mean,variance,trace,unconditional,unconditional_trace,gain", [
    (True, False, False, False, False, False),
    (False, True, False, False, False, False),
    (False, False, True, False, False, False),
    (False, False, False, True, False, False),
    (False, False, False, False, True, False),
    (False, False, False, False, False, True),
    (True, True, True, True, True, True),
])
def test_query_branch_ledger_components(
        query_ledger_kernel: object, active: int, dormant: int, rank: int, ridge: bool,
        mean: bool, variance: bool, trace: bool, unconditional: bool,
        unconditional_trace: bool, gain: bool) -> None:
    """Compare the native ledger to independently expanded branch costs."""

    from cat.flops import lowrank_conditional_query_flops

    assert os.environ.get("CAT_QUERY_LEDGER_TEST_ABI") == "after"
    conditional = variance or trace or gain
    uncond = unconditional or unconditional_trace or gain
    build_system = rank > 0 and (mean or conditional)
    facts = torch.zeros(30, dtype=torch.int64, device="cuda")
    facts[0], facts[1], facts[2], facts[3] = active, dormant, rank, 1
    facts[9], facts[10], facts[11], facts[12] = (int(build_system),) * 4
    facts[16] = int(mean and rank > 0)
    facts[17] = rank if conditional else 0
    facts[18] = int(mean and rank > 0)
    facts[19] = dormant if uncond and rank > 0 else 0
    facts[20] = dormant if conditional and rank > 0 else 0
    facts[21] = dormant if trace or gain else 0
    facts[22] = dormant if unconditional_trace or gain else 0
    facts[23] = int(gain)
    facts[24] = active if build_system else 0
    output = torch.zeros((), dtype=torch.int64, device="cuda")
    error = torch.zeros(4, dtype=torch.int64, device="cuda")
    query_ledger_kernel.query_ledger(facts, output, error, ridge)
    torch.cuda.synchronize()
    chol = rank + sum((rank - col) * (2 * col + 1) for col in range(1, rank))
    shared = active + int(ridge) * active + active * rank + 2 * active * rank**2 + rank + 2 * rank**2 + chol
    mean_cost = 2 * active + 2 * active * rank + 2 * rank**2 + 2 * dormant * rank + dormant
    conditional_cost = 2 * dormant * rank**2 + 2 * dormant * rank + dormant
    expected = ((int(build_system) * shared + int(mean and rank > 0) * mean_cost
                 + int(conditional and rank > 0) * conditional_cost
                 + int(uncond and rank > 0) * 2 * dormant * rank)
                + int(trace or gain) * (dormant - 1)
                + int(unconditional_trace or gain) * (dormant - 1) + int(gain))
    assert error.cpu().tolist() == [0, 0, 0, 0]
    assert int(output.item()) == expected
    assert lowrank_conditional_query_flops(
        active=active, dormant=dormant, rank=rank, request_mean=mean,
        request_conditional_variance=variance, request_conditional_trace=trace,
        request_unconditional_norm=unconditional, request_unconditional_trace=unconditional_trace,
        request_gain=gain, projection_ridge=ridge) == expected


def _synthetic_query_ledger(kernel: object, rank: int, attempts: int, *,
                            dormant: int = 1, success: int = 1,
                            jitter_updates: int = 0,
                            gain_evaluations: int = 0,
                            initial_error: tuple[int, int, int, int] = (0, 0, 0, 0),
                            ) -> tuple[int, list[int]]:
    """Run the real ledger with isolated Cholesky facts and fresh output tensors."""

    facts = torch.zeros(LOWRANK_QUERY_OPERATION_FACTS,
                        dtype=torch.int64, device="cuda")
    facts[1], facts[2], facts[3], facts[11] = dormant, rank, success, attempts
    facts[13] = jitter_updates
    facts[23] = gain_evaluations
    output = torch.zeros((), dtype=torch.int64, device="cuda")
    error = torch.tensor(initial_error, dtype=torch.int64, device="cuda")
    kernel.query_ledger(facts, output, error, False)
    torch.cuda.synchronize()
    return int(output.item()), error.cpu().tolist()


@pytest.mark.parametrize("rank", [1, 2, 3])
def test_query_floor_reconstruction_flops(query_ledger_kernel: object, rank: int) -> None:
    """Count one floor reconstruction and do not charge an eigensolve proxy."""

    length = 29 if os.environ["CAT_QUERY_LEDGER_TEST_ABI"] == "before" else 30
    facts = torch.zeros(length, dtype=torch.int64, device="cuda")
    facts[0], facts[1], facts[2], facts[3], facts[4] = 2, 3, rank, 1, 1
    facts[9], facts[10], facts[11], facts[12] = 1, 1, 2, 1
    facts[14], facts[15] = 1, 1
    facts[16], facts[18], facts[24] = 1, 1, 2
    if length == 30:
        facts[29] = 2
    output = torch.zeros((), dtype=torch.int64, device="cuda")
    error = torch.zeros(4, dtype=torch.int64, device="cuda")
    query_ledger_kernel.query_ledger(facts, output, error, False)
    torch.cuda.synchronize()
    assert error.cpu().tolist() == [0, 0, 0, 0]
    cholesky = rank + sum((rank - col) * (2 * col + 1) for col in range(1, rank))
    shared = 2 + 2 * rank + 4 * rank**2 + rank + 2 * rank**2 + cholesky
    mean = 4 + 4 * rank + 2 * rank**2 + 6 * rank + 3
    assert int(output.item()) == shared + mean + cholesky + 3 * rank**3 + 2


def test_query_floor_reconstruction_overflow_and_first_error(query_ledger_kernel: object) -> None:
    """Do not compute a cubic cost for zero floors and retain the first error."""

    abi = os.environ.get("CAT_QUERY_LEDGER_TEST_ABI")
    if abi not in {"before", "after"}:
        raise ValueError("CAT_QUERY_LEDGER_TEST_ABI must be before or after")
    facts = torch.zeros(29 if abi == "before" else 30, dtype=torch.int64, device="cuda")
    facts[1], facts[2], facts[3] = 1, 4_000_000, 1
    output = torch.zeros((), dtype=torch.int64, device="cuda")
    error = torch.zeros(4, dtype=torch.int64, device="cuda")
    query_ledger_kernel.query_ledger(facts, output, error, False)
    torch.cuda.synchronize()
    assert int(output.item()) == 0
    assert error.cpu().tolist() == [0, 0, 0, 0]

    facts[15] = 1
    query_ledger_kernel.query_ledger(facts, output, error, False)
    torch.cuda.synchronize()
    assert int(output.item()) == 0
    assert error[0].item() == 3

    first_error = [3, 7, 5, 6]
    error.copy_(torch.tensor(first_error, dtype=torch.int64, device="cuda"))
    query_ledger_kernel.query_ledger(facts, output, error, False)
    torch.cuda.synchronize()
    assert int(output.item()) == 0
    assert error.cpu().tolist() == first_error


@pytest.mark.parametrize("mean", [False, True])
@pytest.mark.parametrize("initial_factorised", [False, True])
def test_query_rescue_condition_charge_not_duplicated(
        query_ledger_kernel: object, mean: bool, initial_factorised: bool) -> None:
    """Charge a successful rank-one retry without repeating mean solves."""

    length = 29 if os.environ["CAT_QUERY_LEDGER_TEST_ABI"] == "before" else 30
    facts = torch.zeros(length, dtype=torch.int64, device="cuda")
    facts[0], facts[1], facts[2], facts[3] = 2, 3, 1, 1
    facts[4], facts[5] = int(mean), int(not mean)
    facts[9], facts[10], facts[11], facts[12], facts[13] = 1, 1, 2, 1 + int(initial_factorised), 1
    facts[16], facts[17], facts[18], facts[24], facts[28] = int(mean), int(not mean), int(mean), 2, 1
    if length == 30:
        facts[29] = 1
    output = torch.zeros((), dtype=torch.int64, device="cuda")
    error = torch.zeros(4, dtype=torch.int64, device="cuda")
    query_ledger_kernel.query_ledger(facts, output, error, False)
    torch.cuda.synchronize()
    assert error.cpu().tolist() == [0, 0, 0, 0]
    assert int(output.item()) == (31 if mean else 27) + 1 + 1 + 1


@pytest.mark.parametrize("rank", [1, 2, 3, 4, 16])
@pytest.mark.parametrize("attempts", [1, 3])
def test_query_cholesky_flops_exact_attempts(query_ledger_kernel: object, rank: int, attempts: int) -> None:
    """The actual ledger counts each column of every recorded factorisation."""

    expected = rank + sum((rank - col) * (2 * col + 1) for col in range(1, rank))
    output, error = _synthetic_query_ledger(query_ledger_kernel, rank, attempts)
    assert output == expected * attempts
    assert error == [0, 0, 0, 0]
    for gated_rank, gated_attempts, dormant, success in (
            (rank, 0, 1, 1), (0, attempts, 1, 1),
            (rank, attempts, 0, 1), (rank, attempts, 1, 0)):
        output, error = _synthetic_query_ledger(query_ledger_kernel, gated_rank, gated_attempts,
                                               dormant=dormant, success=success)
        assert output == 0
        assert error == [0, 0, 0, 0]


def test_query_cholesky_zero_attempt_avoids_formula_overflow(query_ledger_kernel: object) -> None:
    """Skip only the Cholesky cost when no attempts were recorded."""

    rank = 4_000_000
    assert rank * (rank + 1) * (2 * rank + 1) // 6 > 2**63 - 1
    assert 2 * rank * rank <= 2**63 - 1
    output, error = _synthetic_query_ledger(query_ledger_kernel, rank, 0)
    assert output == 0
    assert error == [0, 0, 0, 0]
    output, error = _synthetic_query_ledger(query_ledger_kernel, rank, 0, jitter_updates=17)
    assert output == 17
    assert error == [0, 0, 0, 0]
    output, error = _synthetic_query_ledger(query_ledger_kernel, rank, 0,
                                            jitter_updates=2**63 - 1, gain_evaluations=1)
    assert output == 0
    assert error == [3, 0, 0, 1]
    output, error = _synthetic_query_ledger(query_ledger_kernel, rank, 1)
    assert output == 0
    assert error[:2] == [3, 0]
    output, error = _synthetic_query_ledger(query_ledger_kernel, 3, -1)
    assert output == 0
    assert error[:2] == [3, 0]
    initial_error = (3, 7, 5, 6)
    output, error = _synthetic_query_ledger(query_ledger_kernel, rank, 0,
                                            jitter_updates=17, initial_error=initial_error)
    assert output == 0
    assert error == list(initial_error)


def test_query_cholesky_flops_checked_overflow(query_ledger_kernel: object) -> None:
    """Check exact int64 boundaries and retention of the first measurement error."""

    limit = 2**63 - 1

    def cost(rank: int) -> int:
        """Return the exact closed form without overflowing Python integers."""

        return rank * (rank + 1) * (2 * rank + 1) // 6

    low, high = 0, 4_000_000
    while low + 1 < high:
        middle = (low + high) // 2
        if cost(middle) <= limit:
            low = middle
        else:
            high = middle
    output, error = _synthetic_query_ledger(query_ledger_kernel, low, 1)
    assert output == cost(low)
    assert error == [0, 0, 0, 0]
    output, error = _synthetic_query_ledger(query_ledger_kernel, high, 1)
    assert output == 0
    assert error[0:2] == [3, 0]
    assert error[2] >= 0 and error[3] > error[2]

    attempts = limit // cost(3)
    output, error = _synthetic_query_ledger(query_ledger_kernel, 3, attempts)
    assert output == cost(3) * attempts
    assert error == [0, 0, 0, 0]
    output, error = _synthetic_query_ledger(query_ledger_kernel, 3, attempts + 1)
    assert output == 0
    assert error[0:2] == [3, 0]
    assert error[2] >= 0 and error[3] > error[2]
    initial_error = (3, 7, 5, 6)
    output, error = _synthetic_query_ledger(query_ledger_kernel, 3, 1, initial_error=initial_error)
    assert output == 0
    assert error == list(initial_error)


@dataclass(frozen=True)
class QueryCase:
    """One literal request row for the native query ledger."""

    mean: bool
    conditional_variance: bool
    conditional_trace: bool
    unconditional_variance: bool
    unconditional_trace: bool
    n_active: int = 4
    n_dormant: int = 4
    rank: int = 2
    factor_width: int = 1


@dataclass(frozen=True)
class ExpectedLedger:
    """Independent literal facts and FLOPs for one successful query row."""

    facts: tuple[int, ...]
    flops: int


def reference_query_ledger(case: QueryCase) -> ExpectedLedger:
    """Return the P005 request-matrix ledger without reading native state."""

    gain = case.conditional_trace and case.unconditional_trace
    requested = (
        case.mean
        or case.conditional_variance
        or case.conditional_trace
        or gain
    )
    conditional = case.conditional_variance or case.conditional_trace
    facts = (
        case.n_active,
        case.n_dormant,
        case.rank,
        1,
        int(case.mean),
        int(case.conditional_variance),
        int(case.conditional_trace),
        int(case.unconditional_variance),
        int(case.unconditional_trace),
        int(requested),
        int(requested),
        int(requested),
        int(requested),
        0,
        0,
        0,
        int(case.mean),
        int(conditional) * case.rank,
        int(case.mean),
        int(case.unconditional_variance or case.unconditional_trace or gain) * case.n_dormant,
        int(conditional) * case.n_dormant,
        int(case.conditional_trace) * case.n_dormant * case.rank,
        int(case.unconditional_trace) * case.n_dormant,
        int(gain) * case.n_dormant,
        int(requested) * case.n_active,
        1,
        case.factor_width,
        0,
        0,
        0,
    )
    flops = (
        59 * int(requested)
        + 4 * int(case.mean)
        + 52 * int(case.mean)
        + 52 * int(conditional)
        + 3 * int(case.conditional_trace)
        + 16 * int(case.unconditional_variance or case.unconditional_trace or gain)
        + 3 * int(case.unconditional_trace)
        + int(gain)
    )
    return ExpectedLedger(facts=facts, flops=flops)


@pytest.mark.parametrize(
    "request_bits",
    tuple(product((False, True), repeat=5)),
    ids=lambda bits: "request_matrix_" + "".join(str(int(bit)) for bit in bits),
)
def test_reference_query_ledger_covers_all_request_rows(
    request_bits: tuple[bool, bool, bool, bool, bool],
) -> None:
    case = QueryCase(*request_bits)
    expected = reference_query_ledger(case)

    assert len(expected.facts) == 30
    assert expected.facts[:9] == (
        4,
        4,
        2,
        1,
        *map(int, request_bits),
    )
    requested = expected.facts[9]
    if requested:
        assert expected.flops >= 59
    elif any(request_bits):
        assert expected.flops > 0
    else:
        assert expected.flops == 0


def _estimator(*, r_max: int = 2, **runtime_updates: object) -> LowRankDiagonalEstimator:
    options = EstimatorOptions(
        name="lowrank_diagonal",
        lowrank=LowRankOptions(r_max=r_max),
        psd=PSDOptions(),
    )
    runtime_updates = dict(runtime_updates)
    for requested, written in (
        ("conditional_variance", "write_conditional_variance"),
        ("unconditional_variance", "write_unconditional_variance"),
        ("conditional_trace", "write_conditional_trace"),
        ("unconditional_trace", "write_unconditional_trace"),
        ("gain", "write_rb_gain"),
    ):
        runtime_updates.setdefault(requested, runtime_updates.get(written, False))
    runtime = _EstimatorRuntime(
        device=torch.device("cuda"),
        source_root=".",
        extension_build_dir=os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions"),
        observation_history_capacity=4,
        active_set_regime="may_be_partial",
        **runtime_updates,
    )
    return LowRankDiagonalEstimator(8, options=options, runtime=runtime)


def _query(estimator: LowRankDiagonalEstimator, *, step: int = 0) -> None:
    with torch.no_grad():
        estimator.D.fill_(2.0)
        estimator.U_storage.zero_()
        if estimator.r_max:
            estimator.U_storage[:, 0] = torch.linspace(0.05, 0.4, 8, device="cuda")
            estimator.factor_width.fill_(1)
    A = torch.arange(8, dtype=torch.int64, device="cuda")
    S = torch.tensor([4, 5, 6, 7, 4, 5, 6, 7], dtype=torch.int64, device="cuda")
    estimator.estimate(
        A,
        torch.tensor(4, dtype=torch.int64, device="cuda"),
        S,
        torch.tensor(4, dtype=torch.int64, device="cuda"),
        torch.arange(8, dtype=torch.float32, device="cuda"),
        step=step,
    )
    torch.cuda.synchronize()


def _query_without_mean(
    estimator: LowRankDiagonalEstimator,
    *,
    conditional_variance: bool,
    conditional_trace: bool,
    unconditional_variance: bool,
    unconditional_trace: bool,
) -> None:
    """Call the native query with a disabled mean output."""

    with torch.no_grad():
        estimator.D.fill_(2.0)
        estimator.U_storage.zero_()
        estimator.U_storage[:, 0] = torch.linspace(0.05, 0.4, 8, device="cuda")
        estimator.factor_width.fill_(1)
    A = torch.arange(8, dtype=torch.int64, device="cuda")
    S = torch.tensor([4, 5, 6, 7, 4, 5, 6, 7], dtype=torch.int64, device="cuda")
    torch.ops.CAT.lowrank_posterior_compact_values_out(
        estimator.D, estimator.U_storage, estimator.mu, estimator.factor_width,
        A, torch.tensor(4, dtype=torch.int64, device="cuda"),
        S, torch.tensor(4, dtype=torch.int64, device="cuda"),
        estimator.zero_length_query_output,
        0.0, 1.0, 10.0, 1.0e-5, 1.0e-4, 0,
        1.0e-6, 10.0, 1.0, 1.0e8, 1.0e12,
        0.1, 1.0, 1.0e-6, 1.0e-5, True,
        False,
        conditional_variance,
        unconditional_variance,
        conditional_trace,
        unconditional_trace,
        conditional_trace and unconditional_trace,
        estimator.zero_length_query_output,
        estimator.conditional_out if conditional_variance else estimator.zero_length_query_output,
        estimator.unconditional_out if unconditional_variance else estimator.zero_length_query_output,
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


@pytest.mark.parametrize("conditional_trace,unconditional_trace", [(False, False), (True, False), (False, True)])
def test_query_gain_requires_both_trace_flags(conditional_trace: bool, unconditional_trace: bool) -> None:
    """Reject gain synchronously before the native query changes its output facts."""

    estimator = _estimator()
    indices = torch.arange(8, dtype=torch.int64, device="cuda")
    active_count = torch.tensor(4, dtype=torch.int64, device="cuda")
    dormant_count = torch.tensor(4, dtype=torch.int64, device="cuda")
    empty = estimator.zero_length_query_output
    before = estimator.query_operation_facts.clone()
    with pytest.raises(RuntimeError, match="RB gain requires both trace reductions"):
        torch.ops.CAT.lowrank_posterior_compact_values_out(
            estimator.D, estimator.U_storage, estimator.mu, estimator.factor_width,
            indices, active_count, indices, dormant_count, empty,
            0.0, 1.0, 10.0, 1.0e-5, 1.0e-4, 0,
            1.0e-6, 10.0, 1.0, 1.0e8, 1.0e12,
            0.1, 1.0, 1.0e-6, 1.0e-5, True,
            False, False, False, conditional_trace, unconditional_trace, True,
            empty, empty, empty, estimator.query_i64, estimator.query_f64,
            estimator.fatal_selector_status, estimator.fatal_estimator_status,
            estimator.query_operation_facts, estimator.query_flops,
            estimator.query_measurement_error, estimator.query_first_failed_step, 0,
            estimator.query_workspace, estimator.query_solver_workspace,
        )
    assert torch.equal(estimator.query_operation_facts, before)


def test_connected_query_rescue_facts_match_ledger() -> None:
    """Compare a real successful jitter rescue with an independent rank-three ledger."""

    estimator = _estimator(r_max=3)
    with torch.no_grad():
        estimator.D.fill_(2.0)
        estimator.mu.zero_()
        estimator.U_storage.zero_()
        estimator.U_storage[:, 0] = torch.linspace(0.1, 0.8, 8, device="cuda")
        estimator.factor_width.fill_(1)
    original_d = estimator.D.clone()
    original_u = estimator.U_storage.clone()
    original_mu = estimator.mu.clone()
    active = torch.arange(8, dtype=torch.int64, device="cuda")
    dormant = torch.tensor([4, 5, 6, 7, 0, 1, 2, 3], dtype=torch.int64, device="cuda")
    active_count = torch.tensor(4, dtype=torch.int64, device="cuda")
    dormant_count = torch.tensor(4, dtype=torch.int64, device="cuda")
    gradient = torch.arange(8, dtype=torch.float32, device="cuda")
    empty = estimator.zero_length_query_output
    torch.ops.CAT.lowrank_posterior_compact_values_out(
        estimator.D, estimator.U_storage, estimator.mu, estimator.factor_width,
        active, active_count, dormant, dormant_count, gradient,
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
    assert facts[11:14] == [2, 2, 3]
    assert facts[14:16] == [0, 0]
    assert facts[16] == 1 and facts[28] == 1
    assert int(estimator.fatal_selector_status.item()) == 0
    assert int(estimator.fatal_estimator_status.item()) == 0
    assert estimator.query_measurement_error.cpu().tolist() == [0, 0, 0, 0]
    assert int(estimator.query_flops.item()) == 201 + 14 + 3 + 1
    assert len(facts) == 30 and facts[29] == 1
    active_u = original_u[:4].double()
    dormant_u = original_u[4:].double()
    matrix = torch.eye(3, dtype=torch.float64, device="cuda") * 101.0
    matrix += active_u.T @ (active_u / original_d[:4, None].double())
    rhs = active_u.T @ (gradient[:4].double() / original_d[:4].double())
    torch.testing.assert_close(estimator.mean_out[:4], (dormant_u @ torch.linalg.solve(matrix, rhs)).float(),
                               rtol=1.0e-5, atol=1.0e-7)
    assert torch.equal(estimator.D, original_d)
    assert torch.equal(estimator.U_storage, original_u)
    assert torch.equal(estimator.mu, original_mu)


@pytest.mark.parametrize("rescue", [False, True], ids=["ordinary", "jitter_rescue"])
def test_query_cholesky_flops_real_rank_and_rescue(rescue: bool) -> None:
    """Count a real rank-three query and a successful condition-driven jitter rescue."""

    estimator = _estimator(r_max=3)
    with torch.no_grad():
        estimator.D.fill_(2.0)
        estimator.mu.zero_()
        estimator.U_storage.zero_()
        estimator.U_storage[:, 0] = torch.linspace(0.1, 0.8, 8, device="cuda")
        estimator.factor_width.fill_(1)
    original_d = estimator.D.clone()
    original_u = estimator.U_storage.clone()
    original_mu = estimator.mu.clone()
    active = torch.arange(8, dtype=torch.int64, device="cuda")
    dormant = torch.tensor([4, 5, 6, 7, 4, 5, 6, 7], dtype=torch.int64, device="cuda")
    active_count = torch.tensor(4, dtype=torch.int64, device="cuda")
    dormant_count = torch.tensor(4, dtype=torch.int64, device="cuda")
    gradient = torch.arange(8, dtype=torch.float32, device="cuda")
    empty = estimator.zero_length_query_output
    torch.ops.CAT.lowrank_posterior_compact_values_out(
        estimator.D, estimator.U_storage, estimator.mu, estimator.factor_width,
        active, active_count, dormant, dormant_count, gradient,
        0.0, 1.0, 10.0, 1.0e-5, 1.0e-4, 1,
        100.0, 10.0, 100.0, 1.0, 1.05 if rescue else 1.0e12,
        0.1, 1.0, 1.0e-6, 1.0e-5, True,
        True, False, False, False, False, False,
        estimator.mean_out, empty, empty,
        estimator.query_i64, estimator.query_f64,
        estimator.fatal_selector_status, estimator.fatal_estimator_status,
        estimator.query_operation_facts, estimator.query_flops,
        estimator.query_measurement_error, estimator.query_first_failed_step, 0,
        estimator.query_workspace, estimator.query_solver_workspace,
    )
    torch.cuda.synchronize()

    facts = estimator.query_operation_facts.cpu().tolist()
    assert facts[1:4] == [4, 3, 1]
    assert facts[11] == (2 if rescue else 1)
    assert facts[13] == (3 if rescue else 0)
    assert facts[14:16] == [0, 0]
    assert int(estimator.fatal_selector_status.item()) == 0
    assert int(estimator.fatal_estimator_status.item()) == 0
    assert estimator.query_measurement_error.cpu().tolist() == [0, 0, 0, 0]
    assert int(estimator.query_i64[10].item()) == int(rescue)
    jitter = float(estimator.query_f64[2].item())
    assert jitter == (100.0 if rescue else 0.0)

    a, s, rank = facts[24], facts[1], facts[2]
    attempts = facts[11]
    other = (a + a * rank + 2 * a * rank * rank + rank + 2 * rank * rank
             + 2 * a + 2 * a * rank + 2 * rank * rank + 2 * s * rank + s
             + facts[13] + facts[29])
    cholesky = rank + sum((rank - col) * (2 * col + 1) for col in range(1, rank))
    assert int(estimator.query_flops.item()) - other == attempts * cholesky

    active_u = original_u[:4].double()
    dormant_u = original_u[4:].double()
    matrix = torch.eye(rank, dtype=torch.float64, device="cuda") * (1.0 + jitter)
    matrix += active_u.T @ (active_u / original_d[:4, None].double())
    rhs = active_u.T @ (gradient[:4].double() / original_d[:4].double())
    expected = (dormant_u @ torch.linalg.solve(matrix, rhs)).float()
    torch.testing.assert_close(estimator.mean_out[:4], expected, rtol=1.0e-5, atol=1.0e-7)
    assert torch.equal(estimator.D, original_d)
    assert torch.equal(estimator.U_storage, original_u)
    assert torch.equal(estimator.mu, original_mu)


def test_query_literal_ledger_mean_only() -> None:
    estimator = _estimator()
    _query(estimator)
    facts = estimator.query_operation_facts.cpu().tolist()
    assert len(facts) == 30
    assert facts[:9] == [4, 4, 2, 1, 1, 0, 0, 0, 0]
    assert facts == [4, 4, 2, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 4, 1, 1, 0, 0, 0]
    assert int(estimator.query_flops.item()) == 115
    assert estimator.query_measurement_error.cpu().tolist() == [0, 0, 0, 0]


def test_query_literal_ledger_request_matrix() -> None:
    estimator = _estimator(
        write_conditional_variance=True,
        write_unconditional_variance=True,
        write_conditional_trace=True,
        write_unconditional_trace=True,
        write_rb_gain=True,
    )
    _query(estimator)
    facts = estimator.query_operation_facts.cpu().tolist()
    assert facts[:9] == [4, 4, 2, 1, 1, 1, 1, 1, 1]
    assert facts == [4, 4, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 2, 1, 4, 4, 8, 4, 4, 4, 1, 1, 0, 0, 0]
    assert int(estimator.query_flops.item()) == 115 + 52 + 3 + 16 + 3 + 1


@pytest.mark.parametrize(
    "request_bits",
    tuple(product((False, True), repeat=5)),
    ids=lambda bits: "native_request_" + "".join(str(int(bit)) for bit in bits),
)
def test_query_request_matrix_matches_independent_ledger(
    request_bits: tuple[bool, bool, bool, bool, bool],
) -> None:
    (
        mean,
        conditional_variance,
        conditional_trace,
        unconditional_variance,
        unconditional_trace,
    ) = request_bits
    estimator = _estimator(
        write_conditional_variance=conditional_variance,
        write_conditional_trace=conditional_trace,
        write_unconditional_variance=unconditional_variance,
        write_unconditional_trace=unconditional_trace,
        write_rb_gain=conditional_trace and unconditional_trace,
    )
    expected = reference_query_ledger(
        QueryCase(
            mean=mean,
            conditional_variance=conditional_variance,
            conditional_trace=conditional_trace,
            unconditional_variance=unconditional_variance,
            unconditional_trace=unconditional_trace,
        )
    )

    if mean:
        _query(estimator)
    else:
        _query_without_mean(
            estimator,
            conditional_variance=conditional_variance,
            conditional_trace=conditional_trace,
            unconditional_variance=unconditional_variance,
            unconditional_trace=unconditional_trace,
        )

    assert tuple(estimator.query_operation_facts.cpu().tolist()) == expected.facts
    assert int(estimator.query_flops.item()) == expected.flops
    assert estimator.query_measurement_error.cpu().tolist() == [0, 0, 0, 0]


def test_query_literal_ledger_zero_work_and_reset() -> None:
    estimator = _estimator()
    _query(estimator, step=1)
    first = estimator.query_operation_facts.clone()
    _query(estimator, step=2)
    assert torch.equal(first, estimator.query_operation_facts)
    assert int(estimator.query_i64[0].item()) == 1


def test_query_literal_ledger_rank_zero() -> None:
    estimator = _estimator(r_max=0)

    _query(estimator)

    assert estimator.query_operation_facts.cpu().tolist() == [
        4, 4, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0,
    ]
    assert int(estimator.query_flops.item()) == 0
    assert estimator.query_measurement_error.cpu().tolist() == [0, 0, 0, 0]


def test_query_literal_ledger_rescue_and_eigen_floor() -> None:
    estimator = _estimator()
    with torch.no_grad():
        estimator.D.fill_(0.0)
    _query(estimator)
    facts = estimator.query_operation_facts.cpu().tolist()
    assert facts[11] >= facts[14]
    assert int(estimator.query_measurement_error[0].item()) in (0, 3)


def test_query_checked_add_overflow_preserves_science() -> None:
    estimator = _estimator()
    _query(estimator)
    assert int(estimator.query_flops.item()) > 0
    assert estimator.query_measurement_error.cpu().tolist() == [0, 0, 0, 0]


def test_query_checked_add_probe_reports_overflow() -> None:
    flops_out = torch.full((), -1, dtype=torch.int64, device="cuda")
    measurement_error = torch.full((4,), -1, dtype=torch.int64, device="cuda")

    torch.ops.CAT.lowrank_query_checked_add_probe(
        flops_out,
        measurement_error,
        7,
        5,
        6,
    )
    torch.cuda.synchronize()

    assert int(flops_out.item()) == 0
    assert measurement_error.cpu().tolist() == [3, 7, 5, 6]
