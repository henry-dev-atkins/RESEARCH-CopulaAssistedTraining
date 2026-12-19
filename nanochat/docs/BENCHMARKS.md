[CAT home](../../README.md) / [nanochat](../README.md) / Benchmarks

# Benchmark protocol

Start with the [guide to the saved runs](VALIDATION.md) to interpret the bundled WikiText-2 report. For a new experiment, the [single-GPU guide](RUNNING.md#plan-a-comparison) shows how to preview and run a comparison.

## Choose the comparison

To measure the effect of gradient prediction, hold the selected units, optimiser, data order, initialisation and training budget fixed. Compare the estimator with simpler ways to handle a missing gradient.

The table describes [matrix closure](METHOD.md#execution-and-model-domains) with inactive updates enabled. Check `cat_closure` and `update_inactive` in the resolved configuration before interpreting a method name.

| Method | What happens on a partial step |
| --- | --- |
| `dense_adamw` | Compute all gradients and use AdamW. |
| `dense_muon` | Compute all gradients and use Muon for matrices with auxiliary AdamW. |
| `cat_all_active` | Select every matrix and bypass completion for a parity check. |
| `cat` | Use the fitted Gaussian conditional mean on missing entries. |
| `zero` | Supply a zero raw gradient. Momentum and weight decay can still move parameters. |
| `last` | Use the most recent exact gradient. |
| `ema` | Use an exponential moving average of exact observations. |

The [benchmark script](../scripts/benchmark.py) also provides `_muon` variants for the partial methods and the all-active control. For matched SGD comparisons the [training script](../scripts/train.py) accepts `--optimizer sgd`.

Layer closure selects complete transformer layers. With `update_inactive=false`, inactive weights and their optimiser state stay unchanged on partial steps. The scheduled full updates still contribute to the cost for CAT. In layer closure the non-CAT sparse controls skip estimator state. Review the [controller](../nanochat/cat.py) when choosing controls.

## Run design

1. Run the [tests](CPU_TESTING.md) and inspect the backward audit separately from the timed runs. For a CUDA audit, run `python -m scripts.profile_backward --device cuda --out-dir outputs/audit` inside `nanochat/`.
2. Use one seed to check memory and configuration. Keep the model, tokenisation, batch geometry, evaluation schedule and token budget aligned for fixed-budget comparisons.
3. Tune against validation data with comparable search budgets. The learning-rate grid scales both the main and auxiliary rates for Muon. Keep different active fractions, ranks, refresh schedules and optimisers separate.
4. Use the same seeds across settings. Record failures and report individual measurements alongside means and sample standard deviations. A single seed cannot estimate run-to-run uncertainty.
5. Reserve the test split for the selected configuration. Preserve the configuration, executable source, data revision, environment, GPU information, sweep manifest and metric logs.

## Read the metrics

| Field | Interpretation |
| --- | --- |
| `requested_active_fraction` | Fraction requested over eligible matrices or layers. |
| `actual_active_fraction` | Fraction of all parameters with exact gradients on this update. |
| `cumulative_exact_parameter_fraction` | Exact fraction across updates, including warm-up and refresh steps. |
| `training_seconds` | Update time including transfer, forward and backward passes, fitting, completion and optimiser work. |
| `elapsed_seconds` | Wall time including setup, validation and checkpoint writes during the run. |
| `peak_memory_bytes` | Peak memory allocated by PyTorch on CUDA. CPU values do not measure device memory. |
| `execution_flops_proxy` | Arithmetic estimate accumulated from parameter count, processed tokens and actual active fraction. |

The dense arithmetic estimate is `6 × parameters × tokens`. The execution proxy uses `2 × parameters × tokens × (2 + actual active fraction)` for each step. Both are estimates. Hardware counters require separate measurements.

## Reports and restart behaviour

[The summariser](../scripts/summarize.py) produces HTML, Markdown, CSV and JSON. Use `--target-loss` or `--target-accuracy` for the first recorded evaluation that meets a threshold. Evaluation cadence limits the timing resolution. Unreached targets remain missing. Read target hit counts alongside any averages.

The sweep manifest binds each job to its source, configuration and data. A completed job is reused only after its summary and metric logs pass the integrity checks. `--resume-incomplete` continues interrupted jobs when eligible checkpoints exist. Compare resumed quality separately from uninterrupted timing because the checkpoint counters omit restart downtime.

For grouped comparisons, check source identity, hardware, model, evaluation settings and token budget. Inspect both the number of seeds and their identities. The report excludes profiled, resumed and CPU smoke runs from competitive timing comparisons. An incomplete sweep can be inspected with `--allow-partial`, which disables ranking.

For an additional multiple-choice task, [evaluate_tasks.py](../scripts/evaluate_tasks.py) scores choices by summed conditional log likelihood. Use the prepared dataset’s tokenizer. The JSON manifest contains `format_version`, `suite`, `tokenizer` and a list of tasks, each with `id`, `prompt`, `choices` and a zero-based `answer`. Keep the manifest fixed across runs.
