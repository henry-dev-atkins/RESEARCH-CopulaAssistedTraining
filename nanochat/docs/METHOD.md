# Gaussian CAT implementation

## Specification mapping

| Workbook | Implemented behavior |
|---|---|
| Algorithm 1, page 20; section 6.3, page 21 | Select before drawing the current minibatch; predict with pre-step state; then fit exact observations only. |
| Section 8.3.5, page 31 | Keep forward and activation adjoints; omit selected native parameter-gradient GEMMs by freezing weights before graph construction. |
| Section 8.10.2, equation 117, page 39 | Global Gaussian low-rank-plus-diagonal conditional mean using a shared small latent solve. |
| Equations 118–121, pages 40–41 | Replace quadratic pairwise covariance storage/PSD projection with explicitly described streaming low-rank covariance approximation from full-exact probes. |
| Section 15.2, page 66 | One statistical model across the managed domain; no independent per-layer predictors. Default domain is eligible matrices; `all` includes the full model. |
| Section 15.10, page 68 | Dense, all-active, zero, last-exact and exact EMA controls; explicit LR grids and seeds. |
| Section 15.13, page 71 | Requested matrix fraction, exact matrix count, modeled parameter count, forced-exact count, full-model actual fraction and cumulative actual fraction. |
| Section 15.15, page 72 | Exact acquisition audit and unprofiled GPU measurements are supplied; the strict v3 systems certificate remains unclaimed. |

The workbook includes more methods than one language-model adaptation: Student-t/copula, vine, kernel, quantum, federated, MoE, and other experimental regimes are not represented as implemented here. This implementation selects its principal Gaussian low-rank family.

## Conditional mean

For the selected statistical domain, fit mean `mu` and covariance `Sigma = D + U U^T`, where `D` is positive diagonal and `U` has at most `rank` columns. All storage chunks share the same latent basis.

For exact coordinates A, accumulate:

```
M = I + sum_blocks U_A.T @ diag(1 / D_A) @ U_A
b =     sum_blocks U_A.T @ diag(1 / D_A) @ (g_A - mu_A)
z = cholesky_solve(M, b)
g_hat_S = mu_S + U_S @ z
```

Exact active gradient tensors are unchanged. Missing tensors receive completed unscaled raw gradients. The completion happens after accumulation and AMP unscaling, before common gradient clipping and optimizer updates. In particular, running CAT after clipping only the active gradients would change the estimator's input scale and bias comparisons.

Diagonal noise is `max(variance - row_energy(U), 0) + ridge*variance + variance_floor`. It guarantees a positive diagonal and therefore an SPD latent system in exact arithmetic. Finite-state checks and failed-factorization errors prevent silently using invalid predictions. The logged Cholesky pivot ratio is a diagnostic, not an eigenvalue condition number or a formal quality certificate.

## Scalable state update

On the first exact observation of a coordinate, set its mean to that gradient and variance to zero. Later exact observations update:

```
delta = g - mean
variance = beta * variance + beta * (1-beta) * delta**2
mean = mean + (1-beta) * delta
```

Unobserved coordinate statistics remain unchanged. The coefficients count exact observations, not elapsed wall-clock steps. A separate probe-only mean centers full-exact covariance innovations. Given the current factor U and a full probe residual d:

```
B = [sqrt(beta)*U, sqrt(beta*(1-beta))*d]
G = sum_chunks B_chunk.T @ B_chunk
Q = eigenvectors of G for the largest rank eigenvalues
U_new_chunk = B_chunk @ Q
```

This is incremental rank-truncated EMA covariance compression; it does not regress directly on a stored gradient-history window. It never creates a d-by-d matrix and never supplies predictions/zero fills as observations. Partial observations update marginal means/variances but do not refresh cross-covariance factors. The approximation can become stale between probes and can lose directions under truncation. It does not inherit the workbook's pair-count estimator consistency assumptions unchanged.

`warmup_steps` is a fixed declared estimator warmup for matrix closure and CAT layer closure.
The workbook's covariance-stability/held-out-error adaptive stopping heuristic is not claimed implemented.
A full training step is forced periodically using `refresh_interval` for matrix closure.
Its optimisation update and full cost count in every run.
CAT layer closure selects the full layer stack during warmup and periodic coverage steps so the estimator can observe every eligible matrix.
When `refresh_interval` is positive, it controls the periodic coverage cadence.
Non-CAT layer baselines omit estimator state.
CAT also omits estimator state when `update_inactive=false`, while retaining the declared warmup and refresh full-step schedule.
All-active CAT bypasses state allocation and completion to provide direct baseline parity.

Persistent CAT state at maximum rank is approximately `modeled_parameters * (12 + factor_element_size * rank)` bytes: FP32 marginal mean, marginal variance, probe mean, plus U. Defaults store factors in BF16, so rank 4 uses roughly 20 bytes per modeled coordinate, excluding temporary buffers. The conditional solve costs O(a*r^2 + d*r + r^3); a full covariance refresh costs O(d*r^2 + r^3). Actual throughput and memory must be measured.

## Execution and model domains

Eligible units are complete two-dimensional weight matrices beneath `transformer.h` with at least 4,096 entries.
Layer closure also models the per-layer value-embedding matrices.
Small gates, the input embedding, and scalar parameters remain outside the estimator.
The output head stays active in layer closure.
Matrix closure chooses `ceil(active_fraction * eligible_matrix_count)` matrices.
Layer closure chooses a whole-layer window within `active_fraction`, retains one layer for every nonzero fraction, and includes each selected layer's value embeddings in the active closure.
Parameters outside that closure are frozen for the update.
The `window` selector rotates the window and tracks fractional layer credit so the long-run layer budget matches the requested fraction.
If inactive layers are skipped, the selected suffix runs with gradient tracking and the inactive prefix runs under `torch.no_grad()`.
If inactive layers are not skipped, all layers execute while inactive parameter gradients are disabled.
One mask is used for all microbatches and activation checkpoint recomputation.

`domain=eligible` is the practical default: a single global conditional distribution spans all candidate Transformer matrices, and always-exact parameters remain outside its statistical conditioning information. `domain=all` conditions on every exact trainable coordinate and has larger memory/compute overhead. It is a different experimental configuration and should be reported separately. In both cases, functional exact-gradient ratios are computed over the entire model, including forced-exact parameters.

Matrix-closure frozen weights still take part in every forward and the activation derivative `dX = dY W`. Their omitted `dW = dY.T X` is not calculated. CAT completes inactive gradients before the optimiser step. Layer closure runs the inactive prefix in forward-only mode for the suffix path, or preserves full autograd execution while freezing inactive parameter gradients. It backpropagates through the active closure and can omit inactive optimiser updates.

## Guarantees and non-guarantees

All-active equivalence, exact-gradient preservation, observation-only state fitting, conditional algebra, layer closure, skipped updates and resumable state have executable tests. Native operator omission has an audit script. CAT speed depends on closure, model shape, batch size, refresh frequency and hardware, so every speed claim requires a matched run.

AdamW and modern Muon transform completed gradients nonlinearly and maintain momentum. The workbook's SGD analysis does not automatically prove convergence or superiority for these update rules. Zero completion is a zero-gradient control, not strict frozen parameters: momentum/decay can move them. Mean/last controls are exact-history baselines, not samples from a fitted copula.

Nonfinite candidate moments fail before optimizer mutation. FP16 acquisition overflow uses GradScaler's skipped update to reduce the scale, then restores the sampler, PyTorch RNG and CAT selection before a bounded retry of the same update. No exact-observation statistics commit on these aborted attempts. Forward-loss nonfiniteness and exhausted retries fail explicitly. Retry work is included in timing and `amp_retries` is logged.

Numeric preflight uses the same moment arithmetic as state commit, including an overflow-safe beta-zero path. The Gram matrix is symmetrized without doubling its magnitude. Checkpoint loads validate and stage all CAT tensors/counters/RNG state before mutation. Unexpected allocation/device failures may still interrupt a state commit; restart from the last good checkpoint. These production tensor behaviors have regression tests awaiting PyTorch execution.
