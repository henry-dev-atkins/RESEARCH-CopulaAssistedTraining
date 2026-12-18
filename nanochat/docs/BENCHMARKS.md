# Benchmark protocol and result interpretation

## What this suite can establish

The primary question is whether Gaussian CAT improves held-out language-model quality per unit of observed training resource over matched controls on one GPU.
This checkout contains a one-seed, 500-step RTX 5090 timing cohort on WikiText-2.
Standard-library integrity tests use explicitly synthetic fixtures and mocked subprocess results.
Those tests and schedule/configuration checks are not training or performance evidence.
The workbook itself does not establish universal neural-network speedups, and this cohort does not establish competitive quality or multi-seed conclusions.

First run the tensor tests and CUDA backward audit. Check all-active CAT against the same dense optimizer/precision, and inspect acquisition traces. Then run unprofiled quality/resource sweeps on real data. A passing tiny audit establishes that code path's behavior; it does not certify every production configuration or the workbook's strict v3 execution boundary.

## Controls

| Method | Exact acquisition | Completion | Update |
|---|---|---|---|
| dense_adamw | Full | None | Native fused AdamW on CUDA |
| dense_muon | Full | None | Modern Muon matrices + auxiliary AdamW |
| cat_all_active | Full | Bypassed | AdamW, for parity |
| cat | Warmup/probes full; selected matrices otherwise | Global fitted Gaussian conditional mean | AdamW |
| zero | Same selected matrices/schedule | Zero raw gradient | AdamW |
| last | Same selected matrices/schedule | Last exact observation | AdamW |
| ema | Same selected matrices/schedule | Exact-observation EMA mean | AdamW |
| *_muon variants | Corresponding acquisition/completion | Corresponding completion | Matched modern Muon+AdamW |

The default family matches CAT and its ablations under AdamW while including a strong modern Muon dense reference. Use the optional Muon variants to isolate CAT's effect under Muon. For an SGD study, launch the same training configurations with `--optimizer sgd`, using a separately tuned LR grid. The sweep tool does not silently substitute optimizer families.

All main methods receive the same seed set, minibatch geometry, exact-update horizon, held-out evaluation batches, clipping, activation/loss checkpointing, model architecture and tokenization. Warmup/probe schedules match across sparse controls. Dense all-active behavior bypasses unused estimator work. With no network data changes, equal seed/geometry gives identical initial weights and sampled sequences. Selectors use an independent RNG.

## Recommended progression

1. Run the seven-method single-seed pilot to identify memory, instability and predictor overhead issues. This is exploratory; one seed cannot estimate uncertainty.
2. Tune learning rates equally across methods on validation. AdamW uses the preset's `learning_rate` as its base. Muon uses `--muon-learning-rate` for matrices (default `0.02`) and the preset's `aux_learning_rate` for auxiliary AdamW parameters (default `0.0003` when omitted). Each `--lr-scales` value multiplies both Muon rates, preserving their ratio through the grid. Tune a different matrix/auxiliary ratio in a separate declared sweep if needed.
3. Run at least three seeds for the selected configurations. Keep the seed sets identical. Report every run, failures and hyperparameters.
4. Explore active fraction, rank, refresh interval, selector and eligible/all domain as declared ablations. Each changes costs or information; do not combine unlike configurations into one average.
5. Evaluate the selected configuration on held-out test data. For larger language-model claims, use a sufficiently large diverse corpus and external capability evaluations; WikiText-2 and synthetic text do not reproduce nanochat's ClimbMix/CORE speedrun.

The initial fixed step budget compares final validation quality at matched processed tokens. It does not automatically match training FLOPs or wall time. The report's time-to-target is an observed validation crossing, not an interpolated continuous time or a guarantee of reaching that threshold. Evaluation every 100 steps gives correspondingly coarse crossing times. If one or more seeds miss a target, the target hit count remains visible and that method cannot win a fastest-target label.

Use `--target-accuracy` when accuracy is the comparison target. The report then records the first observed validation accuracy crossing, its elapsed wall time and its execution FLOP proxy.

## Recorded accounting

`training_seconds` sums synchronized update intervals including data transfer, forward, backward, gradient accumulation, CAT selection/conditioning/completion, skipped-layer execution and optimizer work. It excludes validation and checkpoint serialization. `elapsed_seconds` includes model/data setup, validation and checkpoint writes during the run. Final elapsed time includes the final checkpoint write. Neither includes dependency installation or corpus preparation. Compile startup inside the first training step is included. Initial evaluation is included in elapsed time.

CUDA `peak_memory_bytes` is allocator peak allocated memory since setup, not total device memory usage. `peak_reserved_bytes` records allocator reservations. Estimator bytes count persistent state, not temporary buffers. CPU memory is recorded as zero/unsupported rather than a measured GPU value; CPU runs are smoke checks.

`requested_active_fraction` selects whole eligible matrices in matrix closure or a rotating whole-layer window in layer closure.
`active_matrix_fraction` is the realized eligible-matrix fraction.
`actual_active_fraction` is the exact-parameter fraction for that update.
`cumulative_exact_parameter_fraction` includes every warmup/probe update.
Layer-closure rows also report the active layer indices and closure.
The layer-closure fraction includes the exact output head and selected value embeddings, so it is not expected to equal the requested fraction.

Operator traces distinguish omitted weight-gradient GEMMs from a mask-after-backward approach. Profiler FLOP fields are operator-based estimates, not hardware arithmetic counters. The suite explicitly leaves `strict_no_dense_materialization=false`; do not label it as passing the workbook's complete strict v3 systems certificate.

## Reports and reproducibility

Use `configs/runner/benchmark_request.json` as the single editable request for one local run.

Run `python -m scripts.run_benchmark` for every approved local GPU run.

The command is stable because the request file carries the method, seed, budget and output directory.

The runner merges the request with `configs/benchmark_local_5090.json` and validates every training field before launch.

Change the request file between runs, then reuse the same terminal command and approval.

Schema v2 sweep manifests bind the original configuration, dataset file names/content/lengths, planned jobs, and executable Python sources plus dependency declarations. Each completed job records a canonical summary digest and a byte-level digest of `metrics.jsonl`. Reusing a sweep requires the same identity and intact completed outputs; changing source code, input data, configuration, summary content or metrics requires a new output directory. The runner's source fingerprint and dataset metadata fingerprint must match the sweep. These hashes detect changed files; they are not signed attestations or proof that measurements are correct.

Before accepting completion or computing time to target, the tools check the requested step horizon and token budget (`steps * batch_size * sequence_len * accumulation_steps`), finite nonnegative losses, positive training/elapsed times, elapsed time at least as large as training time, and nonnegative integer memory counters when present. Metrics must have increasing steps, consistent token counts, nondecreasing cumulative times within the completed budget, and a final observation matching the summary's step, tokens, validation loss and training time. Logged `learning_rate` is the rate after scheduling; reports identify treatments using configured base rates.

Failed jobs stop the sweep and remain visible. `--resume-incomplete` explicitly selects the newest available `last.pt` or `best.pt` by modification time and preserves attempt history, completion timestamps and return codes. The completed summary must identify the checkpoint actually requested. Resumed timings omit work lost after the checkpoint and restart downtime, so resumed GPU runs are excluded from Pareto and fastest-target rankings. Inspect the checkpoint and console log before retrying; source or configuration changes require a new sweep.

Reports separate cohorts by source identity, resolved model configuration, model/data/evaluation settings, hardware and final token budget. Legacy standalone summaries with no source fingerprint belong to an unknown-source cohort. CAT and optimizer hyperparameters remain separate treatments within matching cohorts; different rank, refresh, selector, auxiliary LR or optimizer settings cannot be averaged together. Each row reports mean and sample standard deviation across independent seeds at one fixed setting, with a setting ID and configured main/auxiliary rates. CSV/JSON output records the exact treatment hyperparameters and source fingerprint. Repeated runs of the same seed within one setting are rejected rather than counted as independent evidence. Compiled dense baselines have separate method names but can share a comparison cohort with eager runs.

The HTML trajectory plots group runs with the same treatment into one mean curve with a sample-standard-deviation band, and show the independent seed IDs in the group labels and uncertainty table.

Descriptive Pareto/fastest labels require at least two eligible comparison points, each with at least two seeds and identical seed sets. Eligible runs have recorded CUDA hardware and are unprofiled and uninterrupted; CPU runs, missing hardware records and demo/synthetic data marked as non-scientific remain smoke results. Fastest-target labels additionally require every seed in a setting to reach the target. These labels are observations, not significance tests or automatic proof of correctness or workbook qualification. Complete sweeps are required by default; `--allow-partial` flags missing-run selection bias and disables all rankings.

Preserve the prepared token files or their source revisions/checksums, the delivered source manifest, `pip freeze`, GPU/driver details, the sweep manifest, console logs, checkpoints and all JSONL observations. No placeholder measurements or fabricated leaderboard claims are included.

## Local nanochat reference benchmark

Use `configs/benchmark_local_5090.json` for the largest local preset on one RTX 5090.

Use `dense_muon` versus `cat_muon` as the primary comparison.

Use `dense_adamw` versus `cat` as the secondary comparison.

Use seeds `0`, `1`, and `2` for confirmation runs.

Use a one-seed calibration sweep to select learning rates and CAT active fraction from validation data.

The trainer records setup, CAT allocation, warm-up, steady-state, validation, checkpoint, and wall times.

The trainer records validation and test token accuracy beside loss and perplexity.

The dense-equivalent FLOP estimate uses `6 * parameter_count * processed_tokens`.

The execution FLOP proxy uses `2 * tokens * parameters * (2 + active_fraction)` for matrix closure and uses the logged actual active fraction for layer closure.

Both FLOP values are estimates and are not GPU hardware counters.

Run `python -m scripts.evaluate_tasks` with a fixed multiple-choice JSON manifest for task accuracy.

The task manifest must use the same tokenizer as the prepared dataset and must remain unchanged across runs.

Each task manifest contains `format_version`, `suite`, `tokenizer`, and a nonempty `tasks` list.

Each task contains a unique `id`, a nonempty `prompt`, string `choices`, and a zero-based `answer` index.

The evaluator scores each choice by summed conditional token log likelihood.

The evaluator writes `task_metrics.json` beside the selected checkpoint.

The task result binds to the checkpoint summary, source fingerprint, data fingerprint, and task manifest hash.

The summariser writes `results.html` with self-contained Plotly charts for quality, time, accuracy, timing phases, and compute proxies.

The local benchmark is a single-GPU comparison within this repository.

It is not an official nanochat speedrun or a result on the eight-H100 leaderboard.
