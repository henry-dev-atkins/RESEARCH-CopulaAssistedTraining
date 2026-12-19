[CAT home](../../README.md) / [nanochat](../README.md) / Single-GPU training

# Train on one GPU

These commands assume a Bash shell in `nanochat/` and an active Python environment with a CUDA build of PyTorch. The [small CPU example](../README.md#run-a-small-example) uses the same trainer. The [package metadata](../pyproject.toml) lists the Python dependencies.

```bash
python -m pip install -e '.[data,dev,report]'
python -m scripts.doctor
python -m pytest -q tests
```

Check that the doctor reports CUDA availability. The trainer uses a single process. Set `CUDA_VISIBLE_DEVICES` to select a GPU if needed. On CUDA, `dtype=auto` uses BF16 when supported and FP16 with gradient scaling otherwise.

## Choose a preset

| Preset | Layers | Width | Context | Tokens per update |
| --- | ---: | ---: | ---: | ---: |
| [CPU example](../configs/smoke.json) | 2 | 64 | 32 | 128 |
| [Small](../configs/gpu_small.json) | 6 | 384 | 512 | 8,192 |
| [Medium](../configs/gpu_medium.json) | 8 | 512 | 1,024 | 16,384 |
| [Large](../configs/gpu_large.json) | 12 | 768 | 1,024 | 16,384 |

Tokens per update equal batch size × context length × accumulation steps. Model size, context, estimator rank and activation checkpointing all affect memory use. Record any changes and apply matching settings to the comparison runs.

## Prepare a corpus

For WikiText-2 with the GPT-2 tokenizer, run

```bash
python -m scripts.prepare_data --source wikitext2 --tokenizer gpt2 --output data/wikitext2
python -m scripts.prepare_data --verify --output data/wikitext2
```

The first command downloads the data and tokenises the splits. Each nonblank row receives an end-of-sequence token. Compare perplexity using the same preprocessing.

For local data, provide three disjoint UTF-8 files with one document per line.

```bash
python -m scripts.prepare_data --source files --tokenizer gpt2 --output data/corpus --train-file train.txt --val-file validation.txt --test-file test.txt
```

Use validation data to select the configuration. The optional `--eval-test` flag evaluates the final checkpoint on a fixed test sample.

## Run CAT with prediction

```bash
python -m scripts.train --config configs/gpu_small.json --data data/wikitext2 --out-dir outputs/cat-small --method cat --cat-closure matrix --active-fraction 0.5 --update-inactive
```

For the selected matrices, the trainer computes exact gradients. The [controller](../nanochat/cat.py) predicts missing gradients on eligible matrices using the state fitted before this update.

### Checkpoints

With checkpointing enabled, `last.pt` stores the latest saved state and `best.pt` tracks validation loss. To resume an interrupted run from your own checkpoint, use the same environment, output directory, data, settings and training horizon.

```bash
python -m scripts.train --config configs/gpu_small.json --data data/wikitext2 --out-dir outputs/cat-small --method cat --cat-closure matrix --active-fraction 0.5 --update-inactive --resume outputs/cat-small/last.pt
```

To sample from a trusted checkpoint after training, run

```bash
python -m scripts.generate --checkpoint outputs/cat-small/best.pt --data data/wikitext2 --device cuda --prompt 'In the garden' --max-new-tokens 80
```

## Plan a comparison

This command prints seven planned jobs. It does not start training or require prepared data.

```bash
python -m scripts.benchmark --config configs/gpu_small.json --data data/wikitext2 --out-dir outputs/pilot --seeds 0 --lr-scales 1 --active-fractions 0.5 --steps 200 --dry-run
```

To execute the jobs, first prepare WikiText-2, then repeat the command without `--dry-run`. After all jobs complete, run `python -m scripts.summarize --runs outputs/pilot`. The report is written to `outputs/pilot/report/`.

For a single run, [run_benchmark.py](../scripts/run_benchmark.py) reads [benchmark_request.json](../configs/runner/benchmark_request.json). Check its data path, output directory and overrides before running `python -m scripts.run_benchmark`.

The [benchmark protocol](BENCHMARKS.md) explains how to interpret each method under matrix or layer selection. To inspect the settings behind the two comparisons in the [saved report](VALIDATION.md), use the following previews.

```bash
python -m scripts.benchmark --config configs/benchmark_local_5090.json --data data/wikitext2 --out-dir outputs/primary --variant-file configs/runner/primary_full_variants.json --seeds 0,1 --dry-run
python -m scripts.benchmark --config configs/benchmark_local_5090.json --data data/wikitext2 --out-dir outputs/reference --variant-file configs/runner/nanochat_reference_variants.json --seeds 0,1,2 --dry-run
```

These produce six AdamW jobs and twelve Muon jobs. Use a new output directory for new data, source or settings. Keep the archived report directory separate.
