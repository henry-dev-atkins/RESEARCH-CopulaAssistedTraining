# Reproduce the CAT experimental suite

This runbook starts from a fresh clone and prepares the repository for the
literal notebook suite. It also shows how to execute every notebook entry
point, restart one failed batch safely, and check the resulting evidence.

The repository prepares its Python environment, native CAT extension, data,
and CUDA smoke test locally. The NVIDIA driver, CUDA installation, MSVC build
tools, Nsight Compute, and Nsight Systems are host prerequisites. The
repository does not install those host tools.

## 1. Host prerequisites

Run these checks from PowerShell before starting a production campaign.

```powershell
Get-Command git
Get-Command uv
Get-Command nvidia-smi
Get-Command cl
nvidia-smi
```

The pinned release target is Python `3.13.7`, PyTorch `2.9.1+cu128`,
PyTorch CUDA runtime `12.8`, local CUDA toolkit `12.8`, and an NVIDIA RTX
5090 with compute capability 12.0. Check the installed toolchain when the
host provides these commands:

```powershell
python --version
nvcc --version
cl
```

The preparation command is authoritative. It must reject an unsupported
release toolchain instead of changing arithmetic settings or selecting a
fallback build profile.

NCU and NSYS are needed only for profiler qualification. The active GPU
qualification README names NCU `2026.4.1.0` and NSYS `2026.6.1`.

There is a specification conflict. `.codex/SPEC.md` still names NCU
`2025.4.0.0`, while `GPU_env/README.md` and the direct launcher name NCU
`2026.4.1.0`. Do not claim profiler conformance until the human resolves this
version authority. Ordinary training does not use NCU.

```powershell
Get-Command ncu
Get-Command nsys
ncu --version
nsys --version
```

If `git`, `uv`, `nvidia-smi`, or `cl` is missing, stop before ordinary runs.
If NCU or NSYS is missing, stop only when profiler qualification is part of the
campaign. Do not replace a missing GPU, native compiler, dataset, or profiler
with a CPU or synthetic fallback.

## 2. Fresh clone and repository preparation

Replace the repository URL and destination with the values for your checkout.

```powershell
git clone <repository-url> CAT_Workbook_prod_v0
Set-Location CAT_Workbook_prod_v0
git status --short
uv --version
python scripts/prep_env.py
```

`prep_env.py` performs these steps in order:

1. installs the frozen `uv.lock` environment;
2. builds and loads the native CAT extension;
3. prepares the repository-local datasets;
4. probes CUDA;
5. writes `outputs/preparation.json`.

The command must exit with code `0`. Check the recorded preparation facts:

```powershell
Get-Content outputs\preparation.json
python scripts/prep_env.py --check
```

The check command verifies the frozen dependency lock. It does not rebuild the
native extension or re-download data. The initial preparation command is the
check that establishes those native, data, and CUDA facts.

## 3. Validate the checkout before running experiments

Run the focused repository gates first. They are cheaper than a notebook
campaign and catch configuration, estimator, selector, and measurement errors.

```powershell
uv run pytest tests/experiments/test_missing_flop_evidence.py tests/experiments/test_measurement_todos.py tests/experiments/test_config_inventory.py tests/cat/test_selectors.py -q
uv run pytest tests/cat/test_lowrank_published_snapshot.py tests/cat/test_lowrank_math.py tests/cat/test_lowrank_workspace_contract.py -q
uv run pytest tests/cat/test_step.py tests/cat/test_step_boundaries.py tests/cat/test_lowrank_state.py -q
uv run pytest tests/experiments/test_config_inventory.py tests/experiments/test_phase_e_paper_inventory.py tests/integration/test_notebook_inventory.py -q
git diff --check
```

Each command must exit with code `0`. CUDA-dependent tests may report expected
skips. A skip is not a successful production experiment.

For final source integration, also run the complete applicable test suite:

```powershell
uv run pytest
```

This is a source and contract gate. It is separate from notebook execution.
If a test is skipped because the host lacks a required capability, record that
as unavailable evidence. Do not count the skip as a passed capability test.

Record the actual device and runtime facts before the campaign:

```powershell
uv run python -c "import sys,torch; print(sys.version); print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

The runner seeds each experiment from its configuration and records the seed
state in the result. Do not change the seed, optimiser, horizon, warmup,
learning rate, model dimensions, or closure while reproducing a route.

## 4. Prepared data

The preparation script normally creates the data manifest. To prepare it
explicitly, run:

```powershell
uv run python scripts/prep_data.py all --root data --jobs 1 --max-minutes 10
```

The manifest and source files are SHA-256 checked. Existing valid data is
reused.
Incomplete or mismatched data fails loudly.

## 5. Notebook runner

Run one explicit notebook through a fresh kernel with:

```powershell
uv run python scripts/notebook_runner.py `
  notebooks/diagnostics/minimal_end_to_end.ipynb `
  --execute-timeout 600
```

The runner writes under the notebook-owned path in
`outputs/notebooks/`. A notebook with batch support can be split into stable
explicit batches:

```powershell
uv run python scripts/notebook_runner.py `
  notebooks/use_cases/fashion_linear.ipynb `
  --batch-index 0 `
  --batch-count 63 `
  --execute-timeout 600
```

The batch index is zero based. Run one GPU-heavy batch at a time. The notebook
itself owns the literal TOML list. The runner does not discover configurations
from directories.

On success, the runner prints the path of the executed notebook. The final
path is owned by the source notebook, for example:

```text
outputs/notebooks/use_cases/fashion_linear/notebook_execution/fashion_linear.executed.ipynb
```

Each completed experiment has its own directory beneath the same notebook
output root. Ordinary results contain a status record and a summary.
Diagnostic notebooks have their own declared diagnostic output contract.
The exact digest directory name and measured values vary by commit, host, and
seed.

## 6. Active notebook inventory

For a notebook with a numeric batch count, run indices `0` through
`batch-count - 1`. For a notebook marked `single`, omit the batch arguments.

| Notebook | Batch count | Status |
|---|---:|---|
| `notebooks/use_cases/mnist/linear.ipynb` | 75 | in-scope |
| `notebooks/use_cases/fashion_linear.ipynb` | 63 | in-scope |
| `notebooks/use_cases/fashion_mlp.ipynb` | 60 | in-scope |
| `notebooks/use_cases/mnist_mlp.ipynb` | 60 | in-scope |
| `notebooks/use_cases/mnist_convnet.ipynb` | 69 | in-scope |
| `notebooks/use_cases/fashion_convnet.ipynb` | 69 | in-scope |
| `notebooks/use_cases/heldout_linear_mnist.ipynb` | 48 | in-scope |
| `notebooks/use_cases/student_mnist49.ipynb` | 21 | in-scope |
| `notebooks/use_cases/movielens_dlrm.ipynb` | 18 | in-scope |
| `notebooks/use_cases/transformer_wikitext2.ipynb` | 105 | in-scope |
| `notebooks/use_cases/moe_wikitext2.ipynb` | 102 | in-scope |
| `notebooks/use_cases/vine_d8_synthetic.ipynb` | 21 | in-scope |
| `notebooks/use_cases/synthetic_gradient_quadratic.ipynb` | 57 | in-scope |
| `notebooks/use_cases/synthetic_gradient_toeplitz.ipynb` | 57 | in-scope |
| `notebooks/use_cases/synthetic_gradient_variance.ipynb` | 57 | in-scope |
| `notebooks/use_cases/synthetic_heavy_tail_copula.ipynb` | 12 | in-scope |
| `notebooks/use_cases/graph_closed_16expert.ipynb` | 31 | in-scope |
| `notebooks/use_cases/bert_glue_full.ipynb` | single | in-scope |
| `notebooks/use_cases/bert_glue_houlsby_peft.ipynb` | single | in-scope |
| `notebooks/use_cases/cifar10_resnet18.ipynb` | 135 | in-scope |
| `notebooks/use_cases/cifar10_loss_sampling.ipynb` | 48 | deferred |
| `notebooks/use_cases/cifar10_kd.ipynb` | single | deferred |
| `notebooks/use_cases/federated_cifar10_resnet18.ipynb` | single | in-scope |
| `notebooks/use_cases/quantum_vqc.ipynb` | single | in-scope |
| `notebooks/use_cases/quantum_vqc_vine_252.ipynb` | single | in-scope |
| `notebooks/use_cases/synthetic_binary_vqc120.ipynb` | 18 | in-scope |
| `notebooks/diagnostics/minimal_end_to_end.ipynb` | single | diagnostic |
| `notebooks/diagnostics/mask_after_backward.ipynb` | single | diagnostic |
| `notebooks/diagnostics/profiler_qualification.ipynb` | single | diagnostic |

The current paper and test configuration inventory is checked by
`tests/experiments/test_config_inventory.py`. If a notebook changes, update
this table from its literal list and review the change before running it.

The following block runs every numeric-batch notebook. It is intentionally
explicit. It does not discover notebooks or configurations from directories.

```powershell
$batchJobs = @(
  @{ Path = 'notebooks/use_cases/mnist/linear.ipynb'; Count = 75 }
  @{ Path = 'notebooks/use_cases/fashion_linear.ipynb'; Count = 63 }
  @{ Path = 'notebooks/use_cases/fashion_mlp.ipynb'; Count = 60 }
  @{ Path = 'notebooks/use_cases/mnist_mlp.ipynb'; Count = 60 }
  @{ Path = 'notebooks/use_cases/mnist_convnet.ipynb'; Count = 69 }
  @{ Path = 'notebooks/use_cases/fashion_convnet.ipynb'; Count = 69 }
  @{ Path = 'notebooks/use_cases/heldout_linear_mnist.ipynb'; Count = 48 }
  @{ Path = 'notebooks/use_cases/student_mnist49.ipynb'; Count = 21 }
  @{ Path = 'notebooks/use_cases/movielens_dlrm.ipynb'; Count = 18 }
  @{ Path = 'notebooks/use_cases/transformer_wikitext2.ipynb'; Count = 105 }
  @{ Path = 'notebooks/use_cases/moe_wikitext2.ipynb'; Count = 102 }
  @{ Path = 'notebooks/use_cases/vine_d8_synthetic.ipynb'; Count = 21 }
  @{ Path = 'notebooks/use_cases/synthetic_gradient_quadratic.ipynb'; Count = 57 }
  @{ Path = 'notebooks/use_cases/synthetic_gradient_toeplitz.ipynb'; Count = 57 }
  @{ Path = 'notebooks/use_cases/synthetic_gradient_variance.ipynb'; Count = 57 }
  @{ Path = 'notebooks/use_cases/synthetic_heavy_tail_copula.ipynb'; Count = 12 }
  @{ Path = 'notebooks/use_cases/graph_closed_16expert.ipynb'; Count = 31 }
  @{ Path = 'notebooks/use_cases/cifar10_resnet18.ipynb'; Count = 135 }
  @{ Path = 'notebooks/use_cases/cifar10_loss_sampling.ipynb'; Count = 48 }
  @{ Path = 'notebooks/use_cases/synthetic_binary_vqc120.ipynb'; Count = 18 }
)
foreach ($job in $batchJobs) {
  for ($batchIndex = 0; $batchIndex -lt $job.Count; $batchIndex++) {
    $runnerArgs = @(
      $job.Path
      '--batch-index', $batchIndex
      '--batch-count', $job.Count
      '--execute-timeout', 600
    )
    if ($batchIndex -gt 0) {
      $runnerArgs += '--allow-existing-output'
    }
    uv run python scripts/notebook_runner.py @runnerArgs
    if ($LASTEXITCODE -ne 0) {
      throw "Notebook batch failed: $($job.Path), index $batchIndex"
    }
  }
}
```

The following block runs every single-pass notebook. Deferred entries remain
listed so the repository can be reproduced completely when their scope is
explicitly reopened.

```powershell
$singleNotebooks = @(
  'notebooks/use_cases/bert_glue_full.ipynb'
  'notebooks/use_cases/bert_glue_houlsby_peft.ipynb'
  'notebooks/use_cases/cifar10_kd.ipynb'
  'notebooks/use_cases/federated_cifar10_resnet18.ipynb'
  'notebooks/diagnostics/minimal_end_to_end.ipynb'
  'notebooks/diagnostics/mask_after_backward.ipynb'
  'notebooks/diagnostics/profiler_qualification.ipynb'
)
foreach ($notebook in $singleNotebooks) {
  uv run python scripts/notebook_runner.py $notebook --execute-timeout 3600
  if ($LASTEXITCODE -ne 0) { throw "Notebook failed: $notebook" }
}
```

## 7. Running a complete notebook family

Use this explicit pattern for each numeric batch. Do not use directory
discovery or an unreviewed wildcard.

```powershell
$notebook = 'notebooks/use_cases/fashion_linear.ipynb'
$batchCount = 63
for ($batchIndex = 0; $batchIndex -lt $batchCount; $batchIndex++) {
  uv run python scripts/notebook_runner.py $notebook `
    --batch-index $batchIndex `
    --batch-count $batchCount `
    --execute-timeout 600
  if ($LASTEXITCODE -ne 0) { throw "Notebook batch failed: $batchIndex" }
}
```

For a single-pass notebook, use:

```powershell
uv run python scripts/notebook_runner.py `
  notebooks/diagnostics/minimal_end_to_end.ipynb `
  --execute-timeout 3600
```

Run the in-scope rows first. Run deferred rows only when the relevant scope is
explicitly reopened. Deferred execution does not change the current paper
scope.

Run producer routes before consumers. The held-out Linear-MNIST notebook owns
its producer and consumer bindings. Consumer routes must use the exact
producer snapshot index, path, and hashes produced by the completed producer.
Do not copy or rename a snapshot by hand. Knowledge-distillation consumers
also require the notebook-owned teacher prerequisite and remain deferred.

## 8. Safe restart after a failed batch

The runner rejects stale or incomplete evidence. Preserve it before retrying.
Never delete it and never relabel it as current.

```powershell
# Replace the result digest with the failed result directory.
$source = (Resolve-Path 'outputs\notebooks\use_cases\fashion_linear\experiment__<result-digest>').Path
$archiveRoot = Join-Path (Resolve-Path 'pending-human-disposal').Path ('restart-' + (Get-Date -Format 'yyyyMMdd_HHmmss') + '-fashion-linear')
if (-not (Test-Path -LiteralPath $source)) { throw "Output root does not exist: $source" }
if (-not ((Get-Item -LiteralPath $source).PSIsContainer)) { throw "Restart target is not a directory: $source" }
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $archiveRoot) | Out-Null
Move-Item -LiteralPath $source -Destination $archiveRoot
```

Move only the failed result directory. Completed sibling results remain in the
active notebook output root and are not rerun.

Then rerun only the failed batch:

```powershell
uv run python scripts/notebook_runner.py `
  notebooks/use_cases/fashion_linear.ipynb `
  --batch-index 12 `
  --batch-count 63 `
  --execute-timeout 600
```

If an executed notebook already exists, inspect it first. Add
`--allow-existing-output` only when overwriting that exact executed notebook
has been deliberately approved. It does not bypass result identity checks.

## 9. GPU qualification

Profiler qualification is separate from ordinary notebook execution.

```powershell
python scripts/prep_env.py --check
uv run python -m validation.ncu_launcher `
  --case-name selected_linear_rows `
  --dimensions-json '{"batch":32,"input_width":64,"output_width":32,"active_rows":8,"bias":true}' `
  --repetitions 1 `
  --output-root GPU_env/ncu/qualification_artifacts
uv run python scripts/qualify_gpu.py `
  --nsys-source-config configs/test-suite/linear_mnist/baseline_torch/experiment.toml `
  --result-dir GPU_env/nsys/qualification_artifacts/WS-004 `
  --nsys-executable nsys
```

The qualification commands must produce their required certificates and
summaries. NCU and NSYS evidence calibrates and checks measurement paths. It
does not replace ordinary experiment outputs.

The optional NSYS route is a bounded complete-step timeline check. Inspect the
literal `CAT_ROUTE_VALIDATION` range for synchronisation, transfers,
allocation, and ordering. It is diagnostic evidence only. It does not attach a
profiler to production training or alter ordinary FLOP totals.

## 10. Inspecting completion

Inspect only the repository-owned output locations:

```powershell
Get-Content outputs\preparation.json
Get-ChildItem outputs\notebooks -Recurse -Filter status.json
Get-ChildItem outputs\notebooks -Recurse -Filter summary.json
git status --short
```

A result is usable only when its status is terminal, its identity matches the
current checkout, its required files and hashes are present, and all
applicable checks pass. A provisional metric from an interrupted run is not a
completed result.

For ordinary training results, inspect the recorded active-coordinate counts,
estimator-health fields, section costs, selected and complete FLOPs, complete
CAT-step arithmetic, GPU time, wall time, quality metrics, and failed-step
prefix. Check the fields against the route's declared applicability. Do not
infer sparse savings from a bounded test result or from a counterfactual cost
estimate.

Test-suite and bounded outputs verify contracts. They cannot substitute for
the prescribed full horizons, seed sets, model dimensions, controls, learning
rates, warmups, or literal production TOMLs.

Every ordinary result must contain these six root files:

```text
resolved.toml
status.json
provenance.json
summary.json
steps.jsonl
metrics.jsonl
```

The expected inspection pattern is:

```text
status.json   -> terminal completion status
summary.json  -> checks, terminal metrics, and measurement fields
resolved.toml -> resolved configuration used by the run
```

An interrupted, failed, invalid, or identity-mismatched result is evidence of
an attempted run only. It must not be counted as a completed experiment.

## 11. Reproduction record

For each campaign, retain the commit hash, preparation report, prepared-data
manifest, native-extension identity, notebook command, batch index, terminal
status, and profiler qualification paths where used.

```powershell
git rev-parse HEAD
uv run python -c "import sys,torch; print(sys.version); print(torch.__version__); print(torch.version.cuda); print(torch.cuda.get_device_name(0))"
```

Keep large datasets, checkpoints, caches, and generated notebook outputs out of
Git. The repository source and configuration remain the reproducible input.
