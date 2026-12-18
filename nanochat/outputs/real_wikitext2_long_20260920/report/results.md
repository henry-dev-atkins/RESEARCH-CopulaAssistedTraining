# Nanochat CAT benchmark

Values are mean +/- sample standard deviation across independent seeds at one fixed hyperparameter setting. A one-seed standard deviation of zero provides no estimate of uncertainty. Every LR and active fraction is reported; no best-seed selection is performed.

Cohorts match dataset fingerprint, model and evaluation settings, hardware, and final token budget. GPU rankings require at least two comparison points with at least two seeds and identical seed sets. SMOKE rows use CPU, an unverified device, or demo/synthetic data marked scientific_benchmark=false; they cannot establish competitive GPU results even when demo data runs on a GPU. PROFILED rows are diagnostic and excluded from rankings. RESUMED GPU rows are excluded from timing rankings because checkpoint counters omit lost work and restart downtime.

Training time includes optimizer/CAT work and excludes validation. Elapsed time includes validation and startup as recorded by the runner. Time to target is the first recorded validation observation at or below the requested loss or at or above the requested accuracy; it is not interpolated. Target means use reached seeds only, and fastest-target labels require every seed to reach. Pareto marks use mean validation loss and training time and do not establish statistical significance.

Rankings describe observed benchmark points only. They do not establish GPU numerical parity, statistical superiority, or qualification under the CAT workbook. GPU parity requires a separate audit; the trainer reports validation.gpu_parity_verified=false until that audit is recorded.

## Seed groups and uncertainty

Each row is one fixed setting. Values are means and sample standard deviations across independent seeds. In this report, a_t means the realised cumulative exact active fraction. Requested a_t is shown separately.

### Baseline / benchmark

| Treatment | a_t (realised) | Requested a_t | Seeds | Final accuracy | Wall time (s) | Time to target (s) | Realised FLOP proxy | FLOPs to target |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| dense_adamw | 1.000 | N/A | 0,1 | 0.2161 +/- 0.0011 | 199.78 +/- 0.06 | N/A +/- N/A | 19366052462592000 (1.00x) | N/A +/- N/A |

### CAT treatments

| Treatment | a_t (realised) | Requested a_t | Seeds | Final accuracy | Wall time (s) | Time to target (s) | Realised FLOP proxy | FLOPs to target |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| CAT a_t=0.615 | 0.615 | 0.500 | 0,1 | 0.2264 +/- 0.0001 | 191.75 +/- 1.16 | N/A +/- N/A | 25317894060637488 (0.87x) | N/A +/- N/A |
| CAT a_t=0.341 | 0.341 | 0.100 | 0,1 | 0.2184 +/- 0.0005 | 218.76 +/- 0.21 | N/A +/- N/A | 36274613069021184 (0.78x) | N/A +/- N/A |

## Mechanism audit

Validation accuracy is top-1 next-token accuracy. Each row is a fixed-horizon run from random initialisation.

Dense equivalent FLOPs are 6 * parameters * tokens. The CAT execution proxy is 4 * parameters * tokens plus 2 * parameters * tokens * observed active fraction. The proxy is not a hardware counter.

Warmup crosses show recorded CAT endpoints only. Missing endpoints are not inferred.

| Treatment | Horizon | a_t (realised) | Requested a_t | Realised FLOP proxy | FLOPs to target | Full-step fraction | Proxy / dense | AdamW beta1 / beta2 | CAT estimator | Estimator settings |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| dense_adamw | 500 steps / 8192000 tokens | 1.000 | N/A | 19366052462592000 | N/A | N/A | 1.00x | 0.9 / 0.95 | N/A | N/A |
| CAT a_t=0.615 | 750 steps / 12288000 tokens | 0.615 | 0.500 | 25317894060637488 | N/A | 0.041 | 0.87x | 0.9 / 0.95 | disabled | rank=1; beta=0.95; ridge=0.05; floor=1e-12; dtype=bfloat16; refresh=32 |
| CAT a_t=0.341 | 1200 steps / 19660800 tokens | 0.341 | 0.100 | 36274613069021184 | N/A | 0.037 | 0.78x | 0.9 / 0.95 | disabled | rank=1; beta=0.95; ridge=0.05; floor=1e-12; dtype=bfloat16; refresh=32 |

## Research answers

Diagnostic runs are evidence for the research questions. They are excluded from benchmark rankings.

| Question | Status | Answer |
|---|---|---|
| Why is accuracy low? | not_established | The reported metric is next-token top-1 accuracy. The current runs do not establish 80% eventual convergence or isolate one AdamW cause. |
| Where are CAT FLOPs going? | observed_proxy | The proxy retains a 4/6 dense-equivalent base for forward and activation work. The remaining 2/6 scales with the realised exact-gradient fraction. |
| Does CAT use momentum? | confirmed_by_implementation | CAT exact and predicted gradients use the same AdamW moments, including beta1 and beta2. |
| What is the estimator and how do its parameters affect convergence? | observed_screen | CAT uses a streaming rank-truncated EMA covariance estimator with diagonal protections and a Cholesky conditional solve. A paired estimator accuracy comparison is unavailable because no matched default seeds were found. |

### Realised compute audit

| Treatment | a_t (realised) | Requested a_t | Ideal proxy / dense | Realised FLOP proxy | Realised proxy / dense | FLOPs to target |
|---|---:|---:|---:|---:|---:|---:|
| dense_adamw | 1.000 | N/A | 1.00x | 19366052462592000 | 1.00x | N/A |
| CAT a_t=0.615 | 0.615 | 0.500 | 0.83x | 25317894060637488 | 0.87x | N/A |
| CAT a_t=0.341 | 0.341 | 0.100 | 0.70x | 36274613069021184 | 0.78x | N/A |

Detailed optimiser, estimator, fraction, and selector comparisons are shown as grouped plots in results.html. The JSON retains the per-run diagnostic records and paired estimator deltas.

## Nanochat reference

This isolated cohort uses the official nanochat-style Muon plus auxiliary AdamW recipe. CAT-Muon rows are compared with the dense reference and are excluded from the primary ranking.

Dense reference target accuracy: 0.2395.

| Treatment | Realised a_t | Requested a_t | Seeds | Final accuracy | Wall time (s) | Realised FLOP proxy | Time to target (s) | FLOPs to target |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| dense_muon | 1.000 | N/A | 0,1,2 | 0.2395 +/- 0.0024 | 233.88 +/- 17.85 | 19366052462592000 | 123.39 +/- 16.62 | 9683026231296000 +/- 0 |
| CAT muon a_t=0.853 | 0.853 | 0.250 | 0,1,2 | 0.2352 +/- 0.0011 | 254.46 +/- 7.18 | 18418393698533376 | N/A +/- N/A | N/A +/- N/A |
| CAT muon a_t=0.826 | 0.826 | 0.100 | 0,1,2 | 0.2287 +/- 0.0016 | 240.79 +/- 1.67 | 18242862680113152 | N/A +/- N/A | N/A +/- N/A |
| CAT muon a_t=0.815 | 0.815 | 0.050 | 0,1,2 | 0.2280 +/- 0.0017 | 230.01 +/- 0.18 | 18172627079921664 | N/A +/- N/A | N/A +/- N/A |

Sources: https://github.com/karpathy/nanochat/blob/master/nanochat/gpt.py; https://github.com/karpathy/nanochat/blob/master/scripts/base_train.py.

Use a held-out test split after hyperparameter selection for final claims. The CSV and JSON retain the full metric and configuration detail. Each setting ID maps to its exact hyperparameters in CSV/JSON; LR values are configured base rates. Compiled dense runs have separate method labels; compare them explicitly with eager runs.
