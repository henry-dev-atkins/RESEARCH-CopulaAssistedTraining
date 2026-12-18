"""Stateless Gaussian conditioning over explicit low-rank fitted tensors."""

from __future__ import annotations

import torch

from cat.common import CATConfigurationError
from cat.options import LowRankOptions, PSDOptions


class GaussianDistribution:
    """Write requested Gaussian posterior values into caller-owned CUDA buffers."""

    def conditional(
                    self, *,
                    mu: torch.Tensor,
                    D: torch.Tensor,
                    U_storage: torch.Tensor,
                    factor_width: torch.Tensor,
                    A: torch.Tensor,
                    n_A: torch.Tensor,
                    S: torch.Tensor,
                    n_S: torch.Tensor,
                    g_A: torch.Tensor,
                    mean_out: torch.Tensor,
                    conditional_out: torch.Tensor,
                    unconditional_out: torch.Tensor,
                    query_i64: torch.Tensor,
                    query_f64: torch.Tensor,
                    fatal_selector_status: torch.Tensor,
                    fatal_estimator_status: torch.Tensor,
                    query_operation_facts: torch.Tensor,
                    query_flops: torch.Tensor,
                    query_measurement_error: torch.Tensor,
                    query_first_failed_step: torch.Tensor,
                    query_workspace: torch.Tensor,
                    query_solver_workspace: torch.Tensor,
                    lowrank: LowRankOptions,
                    psd: PSDOptions,
                    write_mean: bool,
                    write_conditional_variance: bool,
                    write_unconditional_variance: bool,
                    write_conditional_trace: bool,
                    write_unconditional_trace: bool,
                    write_rb_gain: bool,
                    step: int,
                    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Condition the committed fit without owning state or allocating query buffers.

        Counted A/S prefixes address mu[D], D[D] and U_storage[D, r_max].
        Six setup-fixed flags control the supplied outputs and reduction telemetry.
        Native validation checks device, shape, overlap and counted values.
        """
        if not isinstance(lowrank, LowRankOptions) or not isinstance(psd, PSDOptions):
            raise CATConfigurationError("Gaussian conditioning requires LowRankOptions and PSDOptions.")
        if write_conditional_variance and conditional_out.numel() == 0:
            raise CATConfigurationError("conditional variance buffer is not configured.")
        if write_unconditional_variance and unconditional_out.numel() == 0:
            raise CATConfigurationError("unconditional variance buffer is not configured.")
        torch.ops.CAT.lowrank_posterior_compact_values_out(
            D,
            U_storage,
            mu,
            factor_width,
            A,
            n_A,
            S,
            n_S,
            g_A,
            float(lowrank.projection_ridge),
            float(psd.d_min),
            float(psd.d_max),
            float(lowrank.symmetry_atol),
            float(lowrank.reference_rtol),
            0 if psd.on_failure == "fail" else 1,
            float(psd.jitter_initial),
            float(psd.jitter_multiplier),
            float(psd.jitter_max),
            float(psd.condition_warn),
            float(psd.condition_fail),
            float(psd.solve_clamp_fraction_warn),
            float(psd.solve_clamp_fraction_fail),
            float(psd.cond_var_abs_tol),
            float(psd.cond_var_rel_tol),
            bool(psd.project_small_matrices),
            write_mean,
            write_conditional_variance,
            write_unconditional_variance,
            write_conditional_trace,
            write_unconditional_trace,
            write_rb_gain,
            mean_out,
            conditional_out,
            unconditional_out,
            query_i64,
            query_f64,
            fatal_selector_status,
            fatal_estimator_status,
            query_operation_facts,
            query_flops,
            query_measurement_error,
            query_first_failed_step,
            step,
            query_workspace,
            query_solver_workspace,
        )
        return mean_out, conditional_out, unconditional_out
