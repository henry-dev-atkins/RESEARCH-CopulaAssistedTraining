[CAT home](../README.md) / Experiment code · [nanochat](../nanochat/) · [Workbook](../document/)

# CAT experiments

This section studies how much training work we can skip when we estimate some of the gradient. The first example runs on a CPU. The larger experiments use a separate PyTorch and CUDA environment.

## Start with handwritten digits

Download the [interactive walkthrough](../basic_idea.html) and open it in a browser, or inspect the [executed notebook](basic_idea.ipynb). Both use the 8×8 handwritten digits from scikit-learn.

- **§1** lets you inspect gradients from a small network and see how their relationships change during training.
- **§2.2** lets you change which gradients to compute. Try **Last layer**, then **Earliest 4 weights**, and watch the backward operations change.
- **§4.1** compares methods over 80 epochs using nine paired seeds. Pick a cost on the horizontal axis and compare validation accuracy. The left plot uses measured CPU time. The right uses an arithmetic estimate.
- **§4.3** breaks down the time spent fitting and using the low-rank estimator.

To rerun the example, use a separate environment. The saved notebook records Python 3.13.5, PyTorch 2.10.0 on CPU and Plotly 6.5.2. With Python 3.13 installed, run these commands from the repository root in Bash.

```bash
cd code
python3.13 -m venv .venv-digits
source .venv-digits/bin/activate
python -m pip install numpy scipy pandas scikit-learn jupyterlab "torch==2.10.0" "plotly==6.5.2"
python -m jupyterlab basic_idea.ipynb
```

Run the cells in order. Use the HTML file to explore the recorded outputs without installing Python.

## Follow one experiment

The [linear MNIST notebook](notebooks/use_cases/mnist/linear.ipynb) is a separate experiment on MNIST. Open [one configuration for seed 0](configs/paper-suite/linear_mnist/cat_ar0p1_lre_random_gradient_cpp/seed0/experiment.toml) alongside [CATStep.step](src/cat/step.py).

| Look for | What it does in this run |
| --- | --- |
| [Selector](src/cat/selectors/base.py) | After 32 warm-up steps, request 10% activity by selecting whole rows of a linear layer. |
| [Distribution](src/cat/distributions/gaussian.py) | Model gradients jointly with a multivariate Gaussian. |
| [Estimator](src/cat/estimators/lowrank_diagonal.py) | Predict missing gradients with a diagonal plus low-rank covariance, here capped at rank 16. |
| [Kernels](src/cat/kernels/) | Perform the selected computations. Which operations can be skipped depends on the computation graph. |

Compare the [dense baseline](configs/paper-suite/linear_mnist/baseline_torch/seed0/experiment.toml) and [zero estimator](configs/paper-suite/linear_mnist/cat_ar0p1_zero_random_gradient_cpp/seed0/experiment.toml). The [saved MNIST figures](plots/01_neural_compute/mnist_linear/) show quality, cost, overhead and selector comparisons.

## Navigate the suite

- [Notebooks](notebooks/) name the [configuration files](configs/) to run. The [runner](src/experiments/runner.py) executes those conditions and records the outputs.
- [Saved figures](plots/) cover vision, recommendation and gradient diagnostics. Raw run directories and datasets are separate.
- [Reproduction guide](reproduction.md) covers the Python 3.13 and RTX 5090 setup, including the local dependency lock and cuDNN headers. The [GPU guide](GPU_env/) covers profiling.
- [Tests](tests/) cover method and runner behaviour. Some inventory assertions refer to an earlier configuration set. See the [configuration guide](configs/README.md) for the counts in this snapshot.
- [Historical run register](RUN_HISTORY.md) preserves the original short labels and condition keys.

For the independent GPT implementation, go to [nanochat](../nanochat/). For a derivation of the Gaussian example, see [workbook §8.5.1](../document/README.md#start-with-one-step).

<details>
<summary>Reference for the nine short vision tests</summary>

## Current bounded vision caps

These nine configurations have longer step limits than the 32 steps in the historical register. The [mapping test](tests/experiments/test_bounded_vision_readme_mapping.py) checks the table against the files.

| Row | Historical key | Current configuration | Current cap |
|---|---|---|---:|
| C526 | `10%/228` | `configs/test-suite/linear_mnist/cat_ar0p1_zero_random_gradient_cpp/experiment.toml` | 33 |
| C527 | `10%/228` | `configs/test-suite/linear_mnist/reference_condition/experiment.toml` | 33 |
| C531 | `10%/234` | `configs/test-suite/mnist_convnet/reference_condition/experiment.toml` | 33 |
| C530 | `50%/240` | `configs/test-suite/mnist_convnet/conv_out_channel_reference_condition/experiment.toml` | 33 |
| C514 | `10%/229` | `configs/test-suite/fashion_linear/reference_condition/experiment.toml` | 64 |
| C517 | `10%/229` | `configs/test-suite/fashion_mlp/reference_condition/experiment.toml` | 64 |
| C511 | `10%/235` | `configs/test-suite/fashion_convnet/reference_condition/experiment.toml` | 64 |
| C510 | `50%/241` | `configs/test-suite/fashion_convnet/conv_out_channel_reference_condition/experiment.toml` | 64 |
| C534 | `10%/235` | `configs/test-suite/mnist_mlp/reference_condition/experiment.toml` | 33 |

### Original condition keys

**`10%/228`** — CAT rho=0.1; momentum lr=1; w=32; E=10; cap=32; B=256.

**`10%/229`** — CAT rho=0.1; sgd lr=0.0001; w=32; E=20; cap=32; B=256.

**`10%/234`** — CAT rho=0.1; sgd lr=0.05; w=32; E=10; cap=32; B=256.

**`10%/235`** — CAT rho=0.1; sgd lr=0.05; w=32; E=20; cap=32; B=256.

**`50%/240`** — CAT rho=0.5; sgd lr=0.05; w=32; E=10; cap=32; B=256.

**`50%/241`** — CAT rho=0.5; sgd lr=0.05; w=32; E=20; cap=32; B=256.

</details>
