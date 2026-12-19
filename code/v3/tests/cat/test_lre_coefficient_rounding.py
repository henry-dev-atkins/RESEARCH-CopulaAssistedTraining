"""Native observation coefficient-rounding regression tests."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest
import torch

from cat.kernels import build


pytestmark = pytest.mark.cuda


@pytest.fixture(scope="module")
def observation_kernels() -> object:
    """Compile test bindings to the actual projection and candidate kernels."""
    from torch.utils.cpp_extension import load_inline

    repo = Path(__file__).resolve().parents[2]
    root = Path(os.environ["TORCH_EXTENSIONS_DIR"]).resolve()
    if not root.is_relative_to((repo / "temp").resolve()):
        raise ValueError("TORCH_EXTENSIONS_DIR must be inside repository temp")
    directory = root / "observation_coefficient_kernels"
    directory.mkdir(parents=True, exist_ok=True)
    build._prepare_native_build_environment()
    _, flags = build._release_optimisation_flags()
    source_path = (repo / "src/cat/kernels/cuda/observation.cu").as_posix()
    cuda_source = r'''
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <cusolverDn.h>
#include "SOURCE_PATH"

void project(at::Tensor gram, at::Tensor vectors_in, at::Tensor vectors,
             at::Tensor values, at::Tensor coefficients, at::Tensor meta,
             at::Tensor info, at::Tensor count, at::Tensor selector,
             at::Tensor status, at::Tensor facts, int64_t d, int64_t rank) {
  cat::lowrank::project_core_kernel<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>(
      gram.data_ptr<double>(), vectors_in.data_ptr<double>(), vectors.data_ptr<double>(),
      values.data_ptr<double>(), coefficients.data_ptr<double>(), meta.data_ptr<double>(),
      info.data_ptr<int>(), reinterpret_cast<const long long*>(count.data_ptr<int64_t>()),
      selector.data_ptr<int>(), status.data_ptr<int>(),
      reinterpret_cast<long long*>(facts.data_ptr<int64_t>()), d, rank, 0.0, 0.0);
}

void candidate(at::Tensor q, at::Tensor marginal, at::Tensor u, at::Tensor diagonal,
               at::Tensor coefficients, at::Tensor meta, at::Tensor selector,
               at::Tensor status, int64_t d, int64_t rank) {
  cat::lowrank::form_projected_candidate_kernel<<<1, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      q.data_ptr<float>(), marginal.data_ptr<double>(), u.data_ptr<float>(),
      diagonal.data_ptr<float>(), coefficients.data_ptr<double>(), meta.data_ptr<double>(),
      selector.data_ptr<int>(), status.data_ptr<int>(), d, rank);
}

void compact(at::Tensor u, at::Tensor nonzero, at::Tensor meta,
             at::Tensor selector, at::Tensor status, int64_t d, int64_t rank) {
  auto stream = at::cuda::getCurrentCUDAStream();
  cat::lowrank::compact_post_cast_candidate_kernel<<<rank, 256, 0, stream>>>(
      u.data_ptr<float>(), nonzero.data_ptr<unsigned char>(), meta.data_ptr<double>(),
      selector.data_ptr<int>(), status.data_ptr<int>(), d, rank);
  cat::lowrank::copy_compacted_candidate_kernel<<<1, 256, 0, stream>>>(
      u.data_ptr<float>(), nonzero.data_ptr<unsigned char>(), meta.data_ptr<double>(),
      selector.data_ptr<int>(), status.data_ptr<int>(), d, rank);
}
'''.replace("SOURCE_PATH", source_path)
    return load_inline(
            name="cat_observation_coefficient_test",
            cpp_sources="""
void project(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor,
             at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, int64_t, int64_t);
void candidate(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor,
               at::Tensor, at::Tensor, int64_t, int64_t);
void compact(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, int64_t, int64_t);
""",
            cuda_sources=cuda_source,
            functions=["project", "candidate", "compact"],
            extra_cuda_cflags=flags,
            extra_ldflags=build._cusolver_link_flags(),
            build_directory=str(directory),
            with_cuda=True,
            )


def test_coefficient_cast_precedes_candidate_product(observation_kernels: object) -> None:
    """The actual projection casts coefficients before candidate formation."""
    device = "cuda"
    d, rank, k = 8, 1, 3
    coefficient = 1.0 + 7.0 * 2.0**-27
    gram = torch.zeros((k, k), dtype=torch.float64, device=device)
    vectors_in = torch.eye(k, dtype=torch.float64, device=device)
    vectors = torch.zeros_like(vectors_in)
    values = torch.tensor([0.0, 0.0, coefficient**2], dtype=torch.float64, device=device)
    coefficients = torch.full((k, rank), -1.0, dtype=torch.float64, device=device)
    meta = torch.zeros(32, dtype=torch.float64, device=device)
    info = torch.zeros(3, dtype=torch.int32, device=device)
    count = torch.tensor(d, dtype=torch.int64, device=device)
    selector = torch.zeros((), dtype=torch.int32, device=device)
    status = torch.zeros_like(selector)
    facts = torch.zeros(32, dtype=torch.int64, device=device)
    observation_kernels.project(gram, vectors_in, vectors, values, coefficients, meta,
                                info, count, selector, status, facts, d, rank)
    q = torch.zeros((k, d), dtype=torch.float32, device=device)
    q[0, 2] = 1.0
    q[1, 3] = 1.0
    q[2, 0] = 0.75
    q[2, 1] = 7.0**0.5 / 4.0
    marginal = torch.ones(d, dtype=torch.float64, device=device)
    candidate = torch.full((d, rank), -1.0, dtype=torch.float32, device=device)
    diagonal = torch.full((d,), -1.0, dtype=torch.float32, device=device)
    observation_kernels.candidate(q, marginal, candidate, diagonal, coefficients, meta,
                                  selector, status, d, rank)
    torch.cuda.synchronize()
    assert status.item() == 0
    assert meta[0].item() == 1
    assert coefficients[2, 0].item() == 1.0
    assert torch.equal(coefficients, coefficients.float().double())
    assert candidate[0, 0].item() == 0.75
    assert torch.tensor(0.75 * coefficient, dtype=torch.float32).item() > 0.75
    expected = torch.clamp(marginal - candidate.double().square().sum(dim=1), min=0).float()
    torch.testing.assert_close(diagonal, expected, rtol=0, atol=0)


@pytest.mark.parametrize("full_update", (True, False), ids=("full", "partial"))
def test_coefficient_underflow_discards_zero_candidate_direction(
                    observation_kernels: object, full_update: bool,
                    ) -> None:
    """Round a retained coefficient to zero and compact actual candidate columns."""

    device = "cuda"
    d, rank, k = 8, 1, 3
    gram = torch.zeros((k, k), dtype=torch.float64, device=device)
    vectors_in = torch.eye(k, dtype=torch.float64, device=device)
    vectors = torch.zeros_like(vectors_in)
    values = torch.tensor([0.0, 0.0, 2.0**-302], dtype=torch.float64, device=device)
    coefficients = torch.full((k, rank), -1.0, dtype=torch.float64, device=device)
    meta = torch.zeros(32, dtype=torch.float64, device=device)
    info = torch.zeros(3, dtype=torch.int32, device=device)
    count = torch.tensor(d if full_update else d // 2, dtype=torch.int64, device=device)
    selector = torch.zeros((), dtype=torch.int32, device=device)
    status = torch.zeros_like(selector)
    facts = torch.zeros(32, dtype=torch.int64, device=device)
    observation_kernels.project(gram, vectors_in, vectors, values, coefficients, meta,
                                info, count, selector, status, facts, d, rank)
    q = torch.zeros((k, d), dtype=torch.float32, device=device)
    q[2, 0] = 1.0
    marginal = torch.ones(d, dtype=torch.float64, device=device)
    candidate = torch.full((d, rank), -1.0, dtype=torch.float32, device=device)
    diagonal = torch.full((d,), -1.0, dtype=torch.float32, device=device)
    observation_kernels.candidate(q, marginal, candidate, diagonal, coefficients, meta,
                                  selector, status, d, rank)
    nonzero = torch.zeros(rank, dtype=torch.uint8, device=device)
    observation_kernels.compact(candidate, nonzero, meta, selector, status, d, rank)
    torch.cuda.synchronize()
    assert status.item() == 0
    assert coefficients[2, 0].item() == 0.0
    assert torch.count_nonzero(candidate).item() == 0
    assert meta[0].item() == 0
    assert meta[6].item() == 1
    assert torch.equal(diagonal, torch.ones_like(diagonal))

    # Exercise the compactor's interior-hole path with a separately constructed candidate.
    rank = 2
    candidate = torch.tensor([[0.0, 3.0], [0.0, -2.0]], dtype=torch.float32, device=device)
    meta = torch.zeros(32, dtype=torch.float64, device=device)
    meta[8] = 2
    nonzero = torch.zeros(rank, dtype=torch.uint8, device=device)
    observation_kernels.compact(candidate, nonzero, meta, selector, status, 2, rank)
    torch.cuda.synchronize()
    assert status.item() == 0
    assert meta[0].item() == 1
    assert meta[6].item() == 1
    torch.testing.assert_close(candidate, torch.tensor([[3.0, 0.0], [-2.0, 0.0]], device=device),
                               rtol=0, atol=0)


def test_observation_candidate_and_residuals() -> None:
    """Actual observations report residuals from their committed FP32 candidate."""
    path = Path(__file__).with_name("test_lowrank_native.py")
    spec = importlib.util.spec_from_file_location("lre_existing_test_helpers", path)
    assert spec is not None and spec.loader is not None
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)
    for rank in (0, 1):
        estimator = helpers._estimator(r_max=rank, residual_abs_tol=1e-5, residual_rel_tol=1e-5)
        full = list(range(8))
        for step, active in enumerate((full, full, [0, 2, 4, 6])):
            old_mu = estimator.mu.double().clone()
            old_d = estimator.D.double().clone()
            old_u = estimator.U_storage.double().clone()
            count = int(estimator.observation_count_device.item())
            values = torch.linspace(-0.8 + step, 0.9 + step, len(active), device="cuda")
            indices = torch.tensor(active, dtype=torch.int64, device="cuda")
            delta = (values.double() - old_mu[indices]).float().double()
            raw = torch.diag(old_d) + old_u @ old_u.T
            alpha = count / (count + 1)
            kappa = count / (count + 1)**2
            old_aa = raw[indices[:, None], indices[None, :]].clone()
            raw[indices[:, None], indices[None, :]] = alpha * old_aa + kappa * delta[:, None] * delta[None, :]
            scattered_u = torch.zeros_like(old_u)
            scattered_u[indices] = old_u[indices]
            scattered_delta = torch.zeros(8, dtype=torch.float32, device="cuda")
            scattered_delta[indices] = delta.float()
            basis = torch.cat((old_u.float(), scattered_u.float(), scattered_delta[:, None]), dim=1)
            q, r = torch.linalg.qr(basis, mode="reduced")
            signs = ([alpha] * rank + [0.0] * rank if len(active) == 8
                     else [1.0] * rank + [-(1.0 - alpha)] * rank)
            signature = torch.tensor(signs + [kappa], dtype=torch.float64, device="cuda")
            core = (r.double() * signature) @ r.double().T
            core = (core + core.T) * 0.5
            eigenvalues, eigenvectors = torch.linalg.eigh(core)
            expected_factor = torch.zeros((8, rank), dtype=torch.float32, device="cuda")
            if rank:
                top, next_value = eigenvalues[-1].item(), eigenvalues[-2].item()
                threshold = max(estimator.options.lowrank.eig_abs_tol,
                                estimator.options.lowrank.eig_tol * max(top, 0.0))
                if next_value > threshold:
                    tie_tolerance = (estimator.options.lowrank.eig_abs_tol
                                     + estimator.options.lowrank.eig_tol * max(abs(top), abs(next_value)))
                    assert top - next_value > tie_tolerance
            if rank and eigenvalues[-1].item() > max(
                    estimator.options.lowrank.eig_abs_tol,
                    estimator.options.lowrank.eig_tol * max(eigenvalues[-1].item(), 0.0),
                    ):
                direction = eigenvectors[:, -1]
                if direction[direction.abs().argmax()].item() < 0:
                    direction = -direction
                rounded_coefficient = (direction * eigenvalues[-1].sqrt()).float()
                expected_factor[:, 0] = (q.double() @ rounded_coefficient.double()).float()
            padded = torch.zeros(8, dtype=torch.float32, device="cuda")
            padded[:len(active)] = values
            estimator.observe(helpers._capacity_indices(active), helpers._count(len(active)), padded, step=step)
            torch.cuda.synchronize()
            assert estimator.fatal_estimator_status.item() == 0
            assert estimator.observation_count_device.item() == count + 1
            width = int(estimator.factor_width.item())
            expected_width = int(rank > 0 and torch.count_nonzero(expected_factor).item() > 0)
            assert width == expected_width
            tie_slot = helpers.LOWRANK_OBSERVE_I64_SLOTS["tie_boundary_drop_direction_count_last"]
            assert estimator.observe_i64[tie_slot].item() == 0
            assert torch.count_nonzero(estimator.U_storage[:, width:]).item() == 0
            factual = helpers._cov(estimator)
            expected_lowrank = expected_factor.double() @ expected_factor.double().T
            factual_lowrank = estimator.U_storage.double() @ estimator.U_storage.double().T
            torch.testing.assert_close(factual_lowrank, expected_lowrank, rtol=5e-5, atol=5e-6)
            expected_d = (raw.diagonal() - estimator.U_storage.double().square().sum(dim=1)).clamp_min(0).float()
            torch.testing.assert_close(estimator.D, expected_d, rtol=1e-5, atol=1e-6)
            residual = raw - factual
            marginal = residual.diagonal().abs().max().item()
            marginal_slot = helpers.LOWRANK_OBSERVE_F64_SLOTS["projection_marginal_residual_last"]
            assert estimator.observe_f64[marginal_slot].item() == pytest.approx(marginal, abs=2e-5, rel=1e-4)
            aa = residual[indices[:, None], indices[None, :]].norm().item()
            slot = helpers.LOWRANK_OBSERVE_F64_SLOTS["projection_AA_residual_fro_last"]
            assert estimator.observe_f64[slot].item() == pytest.approx(aa, abs=2e-5, rel=1e-4)
            inactive = torch.tensor([i for i in full if i not in active], dtype=torch.int64, device="cuda")
            for label, rows, columns in (("AS", indices, inactive), ("SS", inactive, inactive)):
                expected_residual = residual[rows[:, None], columns[None, :]].norm().item()
                slot = helpers.LOWRANK_OBSERVE_F64_SLOTS[f"projection_{label}_residual_fro_last"]
                assert estimator.observe_f64[slot].item() == pytest.approx(expected_residual, abs=2e-5, rel=1e-4)

    estimator = helpers._estimator(r_max=0, d_max=1.0)
    estimator.observation_count_device.fill_(1)
    estimator.D.fill_(0.25)
    names = ("mu", "D", "U_storage", "factor_width", "observation_count_device",
             "observe_i64", "observe_f64", "rank_projection_block_fidelity", "history_count",
             "history_epoch", "history_sequence_base", "history_sequence", "history_negative_rows")
    before = {name: getattr(estimator, name).clone() for name in names}
    assert estimator.history_pending_index.item() == -1
    estimator.observe(helpers._capacity_indices(full), helpers._count(8),
                      torch.full((8,), 4.0, dtype=torch.float32, device="cuda"), step=9)
    torch.cuda.synchronize()
    assert estimator.fatal_estimator_status.item() == 11
    assert estimator.observe_operation_facts[6].item() == 16
    assert estimator.observe_first_failed_step.item() == 9
    for name, saved in before.items():
        assert torch.equal(getattr(estimator, name), saved), name
    # Failed observation leaves the pending reservation unpublished and cleared.
    assert estimator.history_pending_index.item() == -1
