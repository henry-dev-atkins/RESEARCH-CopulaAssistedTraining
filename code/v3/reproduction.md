[CAT home](../README.md) / [Experiment code](README.md) / Reproduction

# Running the experiment suite

This guide covers the CUDA experiments in [notebooks/](notebooks/). For the CPU walkthrough, use the [handwritten-digit instructions](README.md#start-with-handwritten-digits). The [nanochat example](../nanochat/README.md#run-a-small-example) has its own environment.

## What comes with this snapshot

The repository includes source, notebooks, configurations and [selected figures](plots/). You will need to prepare the datasets, cuDNN headers, Python environment and machine-specific measurements locally. The original `uv.lock` and raw `outputs/` are absent. A fresh dependency resolution can produce a different environment from the one used for the saved figures.

## 1. Prepare the host

The [release build profile](src/cat/kernels/build.py) targets an RTX 5090 with compute capability 12.0, CUDA 12.8 and MSVC 14.44. The original setup used Python 3.13.7 and PyTorch 2.9.1 with CUDA 12.8. The [package metadata](pyproject.toml) requires Python 3.13.

Open a Visual Studio developer PowerShell at the repository root. Run all the following commands inside `code/`.

```powershell
Set-Location code
Get-Command git, uv, python, nvidia-smi, cl, nvcc
python --version
nvidia-smi
nvcc --version
cl
```

Follow the [local cuDNN instructions](src/cat/kernels/third_party/cudnn/) before building. Nsight Compute and Nsight Systems are needed only for the [separate profiler checks](GPU_env/).

## 2. Resolve dependencies and prepare data

[prep_env.py](scripts/prep_env.py) runs `uv sync --frozen`. If you have the original lock, place it in `code/`. Otherwise the first command below creates a local lock. Record it with your results.

```powershell
if (-not (Test-Path uv.lock)) { uv lock --python 3.13 }
python scripts/prep_env.py
Get-Content outputs/preparation.json
```

Preparation installs the environment, builds and loads the extension, prepares data under `data/` and probes CUDA. This can download several datasets. Inspect the report for failures before launching a notebook. The separate `--check` option checks dependency synchronisation only.

To inspect the dataset options or run preparation separately, use

```powershell
uv run python scripts/prep_data.py --help
uv run python scripts/prep_data.py all --root data --jobs 1 --max-minutes 10
```

## 3. Check the installation

```powershell
uv run python -c "import sys, torch; print(sys.version, torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
uv run pytest tests/cat/test_selectors.py tests/cat/test_lowrank_math.py tests/cat/test_step.py -q
```

For the wider suite, run `uv run pytest`. Some tests require particular datasets, CUDA or a specific environment. The [configuration inventory](configs/) also differs from an earlier count in the tests. Record individual skips and failures when describing a run.

## 4. Run a notebook

The [notebook runner](scripts/notebook_runner.py) executes an explicitly named notebook in a fresh kernel. Start with the [end-to-end diagnostic](notebooks/diagnostics/minimal_end_to_end.ipynb).

```powershell
uv run python scripts/notebook_runner.py notebooks/diagnostics/minimal_end_to_end.ipynb --execute-timeout 600
```

For a notebook that supports batches, use a zero-based index and a consistent batch count. This example selects the first of 63 partitions of the [Fashion-MNIST linear notebook](notebooks/use_cases/fashion_linear.ipynb).

```powershell
uv run python scripts/notebook_runner.py notebooks/use_cases/fashion_linear.ipynb --batch-index 0 --batch-count 63 --execute-timeout 600
```

A batch count controls partitioning. Check the notebook’s lists before estimating the number of runs in each partition. To cover every partition, use indices 0 through 62 with the same count. Each invocation for the same notebook writes to the same executed notebook path. Save a copy before using `--allow-existing-output` to replace that file. The flag leaves the checks on individual experiment results in place.

The [held-out gradient study](notebooks/use_cases/heldout_linear_mnist.ipynb) and [distillation study](notebooks/use_cases/cifar10_kd.ipynb) use earlier runs as inputs. Keep the original snapshot paths, indices and hashes when using those outputs.

## 5. Inspect the output

The runner prints the executed notebook path. For the Fashion-MNIST example it is `outputs/notebooks/use_cases/fashion_linear/notebook_execution/fashion_linear.executed.ipynb`. The same notebook directory contains a subdirectory for each experiment.

| File | What to check |
| --- | --- |
| `status.json` | Terminal completion or failure |
| `resolved.toml` | Resolved model, optimiser, training horizon, seed and CAT settings |
| `provenance.json` | Source, environment and input identities |
| `summary.json` | Final measurements and checks |
| `steps.jsonl` and `metrics.jsonl` | Recorded progress and metric observations |

The files above describe ordinary experiments. Diagnostics may write different outputs. Compare runs at an explicit resource budget and keep profiler measurements separate from ordinary training times.

## 6. Continue after an interruption

The runner can reuse a complete result whose identity and hashes still match. If it stops on an incomplete or mismatched result, inspect the recorded failure, preserve that directory outside the active output tree and correct the cause. Rerun the affected batch. Leave completed sibling directories in place. Evaluation snapshots serve as inputs for later measurements. They do not resume training.

For a reproducible record keep the Git revision, dependency lock, preparation report, data manifest, extension identity, notebook path and arguments, result files and any profiler outputs used in the comparison.
