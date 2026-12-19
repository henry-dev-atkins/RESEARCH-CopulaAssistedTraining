[CAT home](../../README.md) / [nanochat](../README.md) / Method

# Gaussian CAT in nanochat

The [controller](../nanochat/cat.py) fits a shared, low-rank model of gradient dependence. At the start of a training step it chooses which parameter gradients to compute. With prediction enabled, it uses the observed values to estimate the missing gradients of eligible matrices.

## Map to the workbook

Page numbers refer to the [December workbook](../../CAT_WorkBook_doc.pdf).

| Workbook | Where to look in nanochat |
| --- | --- |
| Algorithm 1 and §6.3, pp. 22–23 | `begin_step` selects before the backward pass. `complete_step` predicts from the pre-step state and then learns from exact observations. |
| §8.3.5, p. 33 | Matrix and layer closure determine which backward operations can be omitted. |
| §8.5.1, p. 35 | The three-coordinate example shows how a Gaussian conditional mean fills a missing entry. |
| §8.11.2, p. 46 | The controller uses a streaming low-rank approximation. The full-observation refresh below is specific to this implementation. |
| §§15.10 and 15.13, pp. 74 and 77 | The [benchmark protocol](BENCHMARKS.md) documents controls and the difference between requested and measured activity. |

## Conditional mean

Write the fitted mean as `mu` and the covariance as `D + U Uᵀ`. The diagonal `D` is positive. The factor `U` has at most `rank` columns. All chunks share the same latent basis.

Let `A` denote observed coordinates and `S` denote the missing coordinates. The controller accumulates a small system across the observed blocks.

```text
M = I + sum_blocks U_A.T @ diag(1 / D_A) @ U_A
b =     sum_blocks U_A.T @ diag(1 / D_A) @ (g_A - mu_A)
z = cholesky_solve(M, b)
g_hat_S = mu_S + U_S @ z
```

The diagonal is `max(variance - row_energy(U), 0) + ridge * variance + variance_floor`. The [trainer](../scripts/train.py) accumulates and unscales the gradients before the conditional solve. It clips the combined gradient before the optimiser update. The measured active entries pass through completion unchanged.

## Learning from exact gradients

The first exact observation sets a coordinate’s mean and initialises its variance to zero. Subsequent exact observations update its moments.

```text
delta = g - mean
variance = beta * variance + beta * (1 - beta) * delta**2
mean = mean + (1 - beta) * delta
```

Unobserved coordinates retain their previous marginal statistics. Predictions never enter the fit as training observations.

Full observations also update the shared factor. Given the residual `d` around a separate full-observation mean, the update uses

```text
B = [sqrt(beta) * U, sqrt(beta * (1 - beta)) * d]
G = sum_chunks B_chunk.T @ B_chunk
Q = eigenvectors of G for the largest rank eigenvalues
U_new_chunk = B_chunk @ Q
```

The controller uses a fixed `warmup_steps` count. With a positive `refresh_interval` it schedules further full observations. Partial observations update marginal moments only. A low rank can discard directions and the factor can become stale between refreshes. The workbook’s pairwise covariance analysis uses different observation rules.

## Execution and model domains

**Matrix closure.** Eligible units are two-dimensional weight matrices under `transformer.h` with at least 4,096 entries by default. The controller selects `ceil(active_fraction × eligible_matrix_count)` matrices. A frozen weight can still participate in the forward pass and the activation derivative while omitting its own weight gradient.

**Layer closure.** The controller chooses whole transformer layers and includes their value embeddings. At least one layer remains active. The output head, input embedding and selected shared parameters stay active. With `skip_inactive_layers=true`, the active layers form a suffix. The prefix still runs forward with gradient tracking disabled.

**Conditioning domain.** Under matrix closure, `cat_domain=eligible` models the eligible matrices together. The `all` setting also includes always-exact parameters in the conditioning model. Layer closure uses eligible matrices for the estimator. The logged exact fraction always counts the whole model.

**Inactive updates.** With `update_inactive=false`, CAT skips the fitted estimator and leaves inactive parameters and their optimiser state alone on partial steps. The CAT warm-up and full refresh schedule remains in place. With all parameters active, the controller bypasses completion.

## Cost and checks

Persistent estimator storage at maximum rank is approximately `modeled_parameters × (12 + factor_element_size × rank)` bytes, excluding temporary buffers. Three FP32 moment vectors and a rank-four BF16 factor use about 20 bytes per modelled coordinate. For `a` active coordinates, `d` modelled coordinates and rank `r`, the conditional solve costs $O(ar^2 + dr + r^3)$ and the factor refresh costs $O(dr^2 + r^3)$.

The [CAT tests](../tests/test_cat.py) and [training tests](../tests/test_training.py) cover completion and step behaviour. [The backward audit](../scripts/profile_backward.py) compares all-active gradients with the dense path and checks operator omission. The workbook’s SGD assumptions and the [AdamW and Muon runs](VALIDATION.md) concern different update rules.
