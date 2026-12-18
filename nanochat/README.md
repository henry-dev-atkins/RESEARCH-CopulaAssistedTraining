# nanochat + CAT on one GPU

A self-contained, focused adaptation of [karpathy/nanochat](https://github.com/karpathy/nanochat) for **single-GPU pretraining and CAT comparisons**. It includes the nanochat GPT architecture, a new Gaussian CAT implementation based on Henry Atkins's *CAT Workbook* (September 2, 2026), data preparation, AdamW/Muon/SGD, resumable training, generation, correctness tests, and benchmark reporting.

**Validation status:** The current suite passes 243 tests, including tensor training and benchmark reporting tests.
WikiText-2 is prepared and verified.
A two-seed, source-matched RTX 5090 cohort completed and produced a self-contained [Plotly report](outputs/real_wikitext2_long_20260920/report/results.html).
Competitive performance and multi-seed quality are not established results.
See [docs/VALIDATION.md](docs/VALIDATION.md) and the actual logs in [results/offline_checks.json](results/offline_checks.json).

This archive contains all source needed for the workflow below. It is an adapted research repository, **not an untouched clone of every upstream file**. Public nanochat source was read through GitHub; source archive access was blocked. Upstream's chat SFT/RL, serving UI, distributed machinery and exact speedrun recipe are outside this focused pretraining adaptation. See [docs/PROVENANCE.md](docs/PROVENANCE.md) for what changed.

## 1. Install and check

For a CPU-only test on Linux/macOS, the following command creates an isolated
environment, installs CPU PyTorch, then runs the actual tests, CAT training,
checkpoint-resume checks, generation and a seven-method smoke comparison:

```bash
bash runs/cpu_smoke.sh
```

If dependencies are already installed, use `python -m scripts.selfcheck`.
This uses one CPU thread and local synthetic data. It fails on missing PyTorch,
skipped tests or failed training; it does not report a syntax-only check as a
working training run. Dependency installation requires network access. See
[docs/CPU_TESTING.md](docs/CPU_TESTING.md) for the current verification blocker
and an offline installation route.

The limited checks that ran during delivery are reproducible with Python and NumPy:

```bash
python -m scripts.check_offline
```

This writes a JSON report with test logs and explicitly separates its result from the CPU training gate.

Use Python 3.10 or newer. Create and activate a fresh environment, install the CUDA-enabled PyTorch build appropriate to your driver using [PyTorch's installation selector](https://pytorch.org/get-started/locally/), then install this package:

```bash
python -m venv .venv
source .venv/bin/activate
# Install your CUDA-enabled PyTorch build into this environment first.
python -m pip install -e '.[data,dev]'
python -m scripts.doctor
python -m pytest -q tests
```

On Windows, activate with `.venv\Scripts\activate`. CPU-only smoke testing also works. Runtime requirements are PyTorch >=2.5,<3 and NumPy >=1.26,<3; datasets and tiktoken are optional for real corpus preparation. No custom CUDA compiler or cluster is needed. Dependency ranges are declared compatibility targets, not a validated lockfile; preserve `python -m pip freeze > environment.txt` alongside your results.

## 2. Exercise the full pipeline cheaply

```bash
python -m scripts.prepare_data --source demo --output data/demo
python -m scripts.train --config configs/smoke.json --data data/demo --out-dir outputs/smoke
python -m scripts.generate --checkpoint outputs/smoke/best.pt --data data/demo --device cpu --prompt 'In the garden' --max-new-tokens 80
```

The demo is synthetic byte-tokenized text and is only a smoke test. It is not a language-model benchmark or a pretrained chatbot.

Before timing comparisons, audit exact-gradient parity and actual omitted weight-gradient operators on your GPU:

```bash
CUDA_VISIBLE_DEVICES=0 python -m scripts.profile_backward --device cuda --out-dir outputs/audit
```

This exports three operator traces and `audit.json`. It checks dense versus all-active gradients, exact active-gradient equality, and fewer native GEMM calls when weight gradients are omitted. It is a small uncheckpointed operator audit; use Nsight or traces on your actual configuration for hardware arithmetic claims. Profiling runs must remain separate from speed measurements.

## 3. Prepare real data and train

A quick real-data experiment uses official WikiText-2 splits and fixed GPT-2 BPE:

```bash
python -m scripts.prepare_data --source wikitext2 --tokenizer gpt2 --output data/wikitext2
CUDA_VISIBLE_DEVICES=0 python -m scripts.train --config configs/gpu_small.json --data data/wikitext2 --out-dir outputs/cat-small --method cat
```

For a more substantial pretraining experiment, supply disjoint UTF-8 text files. Each nonblank line is treated as one document and gets an EOS token:

```bash
python -m scripts.prepare_data --source files --tokenizer gpt2 --output data/corpus --train-file train.txt --val-file validation.txt --test-file test.txt
```

Data files are memmapped, separately checksummed, and sampled with a dedicated resumable RNG. WikiText data gets EOS after each nonblank dataset row; its perplexity is comparable **within this suite**, not directly to differently preprocessed published WikiText results. Training never selects checkpoints using the test split. Add `--eval-test` only after selecting your configuration; it evaluates the final checkpoint on a fixed test sample.

| Preset | Layers / width | Context | Microbatch | Accumulation | Tokens/update |
|---|---:|---:|---:|---:|---:|
| `smoke.json` | 2 / 64 | 32 | 2 | 2 | 128 |
| `gpu_small.json` | 6 / 384 | 512 | 2 | 8 | 8,192 |
| `gpu_medium.json` | 8 / 512 | 1,024 | 2 | 8 | 16,384 |
| `gpu_large.json` | 12 / 768 | 1,024 | 2 | 8 | 16,384 |

These are starting configurations, not measured VRAM guarantees. Begin with `gpu_small`; reduce `--batch-size` and increase `--accumulation-steps` to preserve tokens/update if memory is tight. Activation checkpointing and checkpointed chunked vocabulary loss are enabled in GPU presets. Reducing context, width or depth changes the experiment and must be applied equally to every method. A rank increase raises CAT memory and solve costs.

There is exactly one training process. Use `CUDA_VISIBLE_DEVICES` to select a card; do not use multi-process `torchrun`. CUDA requests fail explicitly if CUDA is unavailable. BF16 is selected when supported, otherwise CUDA FP16 with GradScaler. Model weights and optimizer moments use FP32. FP16 gradient overflow retries the same minibatches and CAT selection at a reduced loss scale, up to `--max-amp-retries` (default 4); retries count in measured update time. Nonfinite forward losses fail immediately.

## 4. Benchmark methods fairly

Start with a small seven-run pilot before a large sweep:

```bash
python -m scripts.benchmark --config configs/gpu_small.json --data data/wikitext2 --out-dir outputs/pilot --seeds 0 --lr-scales 1 --active-fractions .5 --steps 200
python -m scripts.summarize --runs outputs/pilot
```

The pilot contains dense AdamW, dense modern Muon+AdamW, CAT, zero completion, last-exact completion, exact EMA completion, and all-active CAT. Sparse controls share the selector, acquisition schedule, data order, initialization, optimizer and budget. Zero completion means **zero raw gradient**, so momentum and weight decay can still move an inactive parameter.

The default full grid contains **135 independent training runs**: three seeds, three learning-rate scales, three partial active fractions, and the seven method families. Inspect the schedule first:

```bash
python -m scripts.benchmark --config configs/gpu_small.json --data data/wikitext2 --out-dir outputs/full --include-compiled-dense --dry-run
# Remove --dry-run to execute; compiled dense adds 18 runs.
```

Dense compiled controls are separately labeled. Dynamic CAT freezing remains eager; do not silently compare it only to an artificially slow dense control. Muon uses explicit matrix LR 0.02 by default and auxiliary AdamW LR 0.0003; each `lr_scale` scales both. Tune `aux_learning_rate` in separate presets when assessing the strongest Muon baseline. Optional `cat_muon`, `zero_muon`, `last_muon`, `ema_muon`, `cat_all_active_muon` method names allow CAT comparisons under the same Muon optimizer. SGD is available in the training CLI for matched-update experiments.

```bash
python -m scripts.benchmark --config configs/gpu_small.json --data data/wikitext2 --out-dir outputs/muon-pilot --methods dense_muon,cat_muon,zero_muon,cat_all_active_muon --seeds 0 --lr-scales 1 --active-fractions .5
python -m scripts.summarize --runs outputs/full --target-loss 4.0
```

The reporter writes CSV, Markdown and JSON with per-run metrics, seed means/standard deviations, quality/time trade-offs and observed time-to-validation-loss thresholds. Select LR/configuration on validation, retain untouched test data, and give each method comparable tuning budgets. A missed threshold remains missing. Unreached quality is never converted into a speedup. CPU, resumed, profiled or incomplete results do not qualify for timing rankings. See [docs/BENCHMARKS.md](docs/BENCHMARKS.md).
The reporter also writes a self-contained Plotly HTML report with quality, accuracy, timing, memory, and FLOP proxy charts.

## 5. Resume and inspect results

```bash
python -m scripts.train --config configs/gpu_small.json --data data/wikitext2 --out-dir outputs/cat-small --method cat --resume outputs/cat-small/last.pt
```

Reuse the original training horizon, configuration, executable source, device type, precision and PyTorch version. New checkpoints validate these identities before loading state. Checkpoints include model, optimizer, scaler, CAT factors/moments, selection RNG, data RNG and Python/NumPy/PyTorch RNG states. Resume repairs duplicate or torn log records and removes entries beyond the checkpoint. `last.pt` is saved periodically and at the end; `best.pt` tracks validation loss. Resume in the original output directory to retain its earlier best checkpoint; a new directory receives `best.pt` only upon a new validation improvement. Only load trusted checkpoints.

Benchmark sweeps bind completed summaries and metric logs to source, configuration and data hashes before reusing them. `--resume-incomplete` explicitly continues interrupted jobs from their newest checkpoint. Resumed quality results remain usable, but timings exclude lost work and restart downtime and are flagged accordingly.

Each raw run includes `config.json`, `hardware.json`, `metrics.jsonl`, `summary.json`, `best.pt`, and `last.pt`.
Timing includes CAT warmup, dense probes, estimator fitting, completion and optimizer work.
Total elapsed time additionally includes setup, validation and checkpoint writes.
Active benchmark evidence keeps the JSON records and Plotly HTML report in `outputs/`.
Checkpoints and superseded exports move to dated directories under `archive/`.
Per-step metrics report current and cumulative functional exact-gradient fractions, distinct from the requested matrix fraction.

## Method boundary

CAT freezes the selected parameter closure **before forward**.
With `--cat-closure layer --skip-inactive-layers`, the selected layers form a contiguous suffix.
Inactive prefix blocks execute under no autograd, so forward values remain unchanged while backward state is reduced.
The suffix path computes that detached prefix once per accumulation window and reuses it across microbatches.
Layer closure freezes parameters outside selected layers, estimates inactive eligible matrices, and can skip their optimiser updates.
The `window` selector rotates a contiguous layer window and preserves fractional layer budgets over time.
With a positive `refresh_interval`, full-stack exact probes use that cadence for estimator coverage.
Layer closure keeps the output head active and leaves the input embedding and small parameters omitted.
Matrix closure keeps the original weight-gradient omission path.
With `skip_inactive_layers=false`, inactive layers still execute in the forward path while their parameter gradients are frozen.
This preserves the full forward function and keeps gradients through active downstream layers.
With `update_inactive=false`, inactive parameters keep their optimiser state and values unchanged between exact probes.
The Gaussian estimator is allocated and learns only when inactive updates are enabled.
With inactive updates disabled, CAT keeps the exact warmup and refresh full-step schedule without estimator state.

Default `--cat-domain eligible` fits one model across all eligible matrices, retaining cross-layer dependence. `--cat-domain all` includes every trainable coordinate in the conditioning model, including always-exact embeddings/head/scalars, at higher cost. `--cat-closure layer` selects complete transformer layers for the speed study, while `--cat-closure matrix` selects individual eligible matrices. Layer closure reduces inactive backward state and can omit inactive optimiser updates. The forward-preserving suffix path still executes the inactive prefix.

Read [docs/METHOD.md](docs/METHOD.md) for equations, declared adaptations, memory accounting and limitations.

The compact active benchmark layout contains one current result directory and one Plotly HTML report.
Superseded runs, checkpoints and machine-readable report exports remain under the dated root `archive/`.
Disposable scratch files belong under the ignored root `temp/`.
