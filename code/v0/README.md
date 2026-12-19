# Introduction to Copula Assisted Training - Paper Repository

This is the official repository for the paper **"Introduction to Copula Assisted Training"** (hopefully!-)published in *Nature*.

Copula Assisted Training (CAT) is a novel optimisation method that exploits statistical dependence structure between gradient components. By maintaining a low-rank covariance estimate of gradients, CAT can infer unobserved gradient components from observed ones, enabling significant computational savings whilst preserving convergence.

---

## Contents

### Repository Structure
```
├── CAT.py                          # Core CAT implementation
├── runner.py                       # Training loops for vision tasks
├── runner_BERT.py                  # Training loops for NLP tasks
├── benchmark_optimisers.py         # Baseline optimiser implementations
├── experiment_log.py               # Metrics logging utilities
├── flop_counting.py                # Forward FLOP estimation
├── flop_validation.py              # FLOP validation via NCU profiling
├── requirements.txt                # Python dependencies
│
├── exp_0_Convergence_assumptions.ipynb   # Theoretical validation
├── exp_1_ablations.ipynb                 # Hyperparameter sensitivity
├── exp_1_parameter_count.ipynb           # Parameter scaling analysis
├── exp_2_Visualising_paths.ipynb         # Optimisation trajectory visualisation
├── exp_3_optimiser_benchmark.ipynb       # Optimiser comparison (MNIST/FMNIST)
├── exp_3_ResNet_CIFAR.ipynb              # ResNet18 on CIFAR-10
├── exp_3_BERT_GLUE.ipynb                 # BERT fine-tuning on GLUE
├── exp_3_WikiText_Transformer.ipynb      # Transformer language modelling
├── exp_4_DDPCAT.ipynb                    # Distributed training experiments
├── make_displays.ipynb                   # Publication figure generation
│
├── data/                           # Dataset cache
├── results/                        # Experiment outputs
└── ARCHIVE/                        # Deprecated experiments
```

### README Contents
1. [Setup](#setup)
2. [How to Run](#how-to-run)
3. [Core Implementation](#core-implementation)
   - [CAT.py](#catpy)
   - [runner.py](#runnerpy)
   - [runner_BERT.py](#runner_bertpy)
   - [benchmark_optimisers.py](#benchmark_optimiserspy)
4. [Experiments](#experiments)
5. [FLOP Estimation](#flop-estimation)
6. [Reproducibility](#reproducibility)

---

## Setup

### Requirements
- Python 3.10+ (validated on  3.13.7)
- PyTorch 2.0+ with CUDA support
- NVIDIA GPU (experiments validated on RTX 5090)

### Installation
```bash
# Create virtual environment
python -m venv env_cat
source env_cat/bin/activate  # Linux/Mac
# or: .\env_cat\Scripts\Activate.ps1  # Windows

# Install dependencies
pip install -r requirements.txt
```

### Key Dependencies
| Package | Purpose |
|---------|---------|
| `torch` | Core deep learning framework |
| `transformers` | BERT models for GLUE experiments |
| `datasets` | HuggingFace datasets (GLUE, WikiText) |
| `torchvision` | Vision datasets and ResNet models |
| `galore-torch` | GaLore baseline optimiser |
| `matplotlib`, `pandas` | Visualisation and analysis |

---

# How to use this Repo
## Reviewers
You will wish to review the code, methods and analyses.
For the methods, follow setup instructions and then run notebooks as you wish, generating results.
Some of the experiments are very slow, and so the generated datasets are shared in a zip file for you to review, and run analyses.
By unzipping the datasets into this repo in the `repo/results/` location, you may rerun any of the notebooks analyses.
The final graphs/visuals/tables in teh paper are generated from the complete `results/` folder and running `make_displays.ipynb`, which creates a dedicated folder for the outputs.

## Practitioners
Anyone wishing to replicate the idea shoudl ook into the `CAT.py` file, which implements the CAT method in its entirety - all the other files in the repo are for experimentation inferstructure and analyses.

---

## How to Run

### Quick Start: Single Experiment
```python
from CAT import CatOptimiser, LowRankEstimator, Selector
from runner import train_one_epoch, make_resnet18, get_cifar10_dataloaders

model = make_resnet18(num_classes=10).cuda()
optimizer = CatOptimiser(
    params=list(model.parameters()),
    lr=0.01,
    At=0.1,                                    # Fraction of parameters to observe
    estimator_type=LowRankEstimator,
    selector=Selector.RANDOM,
    lr_adaption_method='Adam',
    warmup_steps=100,
    estimator_kwargs={'r_max': 8, 'momentum': 0.9}
)
```

---

## Core Implementation

### CAT.py
The core CAT optimiser implementation (~900 lines).

**Design Decisions:**
- **Abstract `Estimator` base class**: Enables pluggable covariance estimation strategies. The interface requires `update()`, `estimate()`, and `get_parameter_variances()` methods.
- **`LowRankEstimator`**: Maintains a low-rank-plus-diagonal covariance approximation $\Sigma \approx UU^\top + D$ where $U \in \mathbb{R}^{n \times r}$ with $r \ll n$. Memory cost is $O(nr)$ rather than $O(n^2)$.
- **Reduction methods**: Three options for rank reduction when columns exceed `r_max`:
  - `'svd'`: Direct SVD (most accurate, expensive)
  - `'qr'`: QR-based eigendecomposition (balanced)
  - `'ns'`: Newton-Schulz iteration (default, fastest)
- **`Selector` enum**: Determines parameter selection strategy:
  - `RANDOM`: Uniform random sampling (default)
  - `MIN_VAR`: Prioritise low-variance parameters (exploration)
  - `MAX_VAR`: Prioritise high-variance parameters (exploitation)
- **Numerical safeguards**: Diagonal clamping (`D_min`, `D_max`), eigenvalue thresholding (`eig_tol`), constant gradient detection, and finite value checks throughout.

**Key Components:**
```python
class LowRankEstimator(Estimator):
    """Low-rank-plus-diagonal covariance estimator."""
    def update(g, idx, update_all=False) -> int:  # Returns FLOP cost
    def estimate(A, T, g_A, count) -> Tuple[Tensor, int]:  # Returns (g_T_estimate, flops)

class CatOptimiser(Optimizer):
    """PyTorch-compatible CAT optimiser."""
    def step(closure=None) -> dict:  # Returns FLOP breakdown
```

**Learning Rate Adaptation:**
- `None`: Standard SGD-style update
- `'Adam'`: Uses estimator's first/second moments for bias-corrected updates
- `'ConditionalAdam'`: Computes conditional variance $\text{Var}(g_T | g_A)$ from the covariance model for more accurate second-moment estimation

---

### runner.py
Training infrastructure for vision tasks (~1500 lines).

**Design Decisions:**
- **Unified interface**: `train_one_epoch()` and `evaluate()` work identically across models and optimisers, returning standardised metrics dictionaries.
- **FLOP accounting**: Every optimiser step returns a FLOP breakdown; forward/backward FLOPs are computed separately and logged per-step.
- **Dataset support**: MNIST, FashionMNIST, CIFAR-10, WikiText-2 with consistent DataLoader configuration.
- **Model factory functions**: `make_resnet18()`, `make_over_parameterised_mlp()`, `make_under_parameterised_mlp()`, `VisionTransformer` for controlled experiments.

**Key Functions:**
```python
def create_optimizer(model, opt_type, **kwargs) -> Optimizer
def train_one_epoch(model, loader, optimizer, ...) -> dict  # Returns metrics + FLOPs
def evaluate(model, loader, criterion) -> dict
```

---

### runner_BERT.py
BERT/GLUE-specific training infrastructure (~425 lines).
Added seperatly to `runner.py` due to the extensive differences in implementation.

**Design Decisions:**
- **Task-agnostic design**: Supports all GLUE tasks via column mapping dictionary.
- **Tokenizer reuse**: Uses model's native tokenizer to avoid vocabulary mismatch.
- **Perplexity tracking**: Logs perplexity alongside accuracy for language understanding tasks.

**Supported GLUE Tasks:**
`sst2`, `cola`, `mrpc`, `stsb`, `qqp`, `mnli`, `qnli`, `rte`, `wnli`

---

### benchmark_optimisers.py
Baseline optimiser implementations for controlled comparison (~624 lines).
These are limited to the simplest implementations (2D layers for example) of the methods, and if new data/architectures are implemented thes emay need updating alongsde.

**Implemented Optimisers:**
| Optimiser | Description |
|-----------|-------------|
| `ShampooOptimizer` | Full-matrix preconditioning with periodic inverse root updates |
| `KFACOptimizer` | Kronecker-factored approximate curvature |
| `make_galore_adamw()` | GaLore wrapper for memory-efficient training |

**Design Decisions:**
- All optimisers return FLOP cost breakdowns matching CAT's interface for fair comparison.
- Shampoo uses Newton-Schulz iteration for inverse square roots to avoid expensive eigendecomposition.

---

## Experiments
Each experiment is handled y a standalone notebook, labelled in rough order exp_0_..., exp_4_... to show the progression of work. 
Each notebook is made of three sections (Config, Experiment, analysis).
The analysis section is designed to be standalone to the experiments, such that: if you have a folder of results of the correct name, it can analyse it without re-running the experiments, which can be slow.

### exp_0_Convergence_assumptions.ipynb
**Goal:** Validate theoretical assumptions underlying CAT.

Tests gradient covariance structure empirically, verifying that:
1. Low-rank approximation captures significant variance
2. Conditional expectation estimates are unbiased
3. Estimation error decreases with observation ratio

---

### exp_1_ablations.ipynb
**Goal:** Hyperparameter sensitivity analysis.

**Swept Parameters:**
- `r_max`: Maximum rank of covariance factor (1, 2, 4, 8, 16)
- `At`: Observation ratio (0.01, 0.1, 0.5, 0.99)
- `momentum`: Gradient EMA momentum (0.1, 0.99)
- `warmup_steps`: Warmup duration before CAT activation
- `selector`: Parameter selection strategy

**Key Finding:** CAT is robust to hyperparameters; `r_max=8`, `At=0.1`, `momentum=0.9` works well across tasks.

---

### exp_1_parameter_count.ipynb
**Goal:** Analyse how CAT scales with model size.

Compares over-parameterised (~100k params) vs under-parameterised (~1k params) MLPs to understand when CAT's gradient correlation assumptions hold.

---

### exp_2_Visualising_paths.ipynb
**Goal:** Visualise optimisation trajectories.

Plots 2D loss landscapes with overlaid optimisation paths for CAT vs baselines, demonstrating that CAT follows similar trajectories with fewer gradient evaluations.

---

### exp_3_optimiser_benchmark.ipynb
**Goal:** Compare CAT against Adam, Shampoo, KFAC, GaLore on MNIST/FashionMNIST.

**Metrics:** Accuracy vs wall-clock time, accuracy vs cumulative FLOPs.

---

### exp_3_ResNet_CIFAR.ipynb
**Goal:** Evaluate CAT on ResNet18 + CIFAR-10.

Standard image classification benchmark with modern data augmentation (AutoAugment, Mixup).

---

### exp_3_BERT_GLUE.ipynb
**Goal:** BERT fine-tuning on GLUE benchmark.

Tests CAT on pre-trained transformer fine-tuning where gradient structure differs from training from scratch.

---

### exp_3_WikiText_Transformer.ipynb
**Goal:** Language modelling with decoder-only transformer.

Tests CAT on causal language modelling with WikiText-2.

---

### exp_4_DDPCAT.ipynb
**Goal:** Distributed Data Parallel (DDP) training with CAT.

Validates that CAT's covariance estimation remains correct under gradient averaging across workers.

---

### make_displays.ipynb
**Goal:** Generate publication-quality figures.

Aggregates results from all experiments and produces final figures for the paper. Outputs saved to `results/pictures/`.

---

## FLOP Estimation

### flop_counting.py
Hook-based FLOP counter for forward passes (~148 lines).

**Design Decisions:**
- **Caching**: Computes per-sample FLOPs once, then scales by batch size.
- **Comprehensive coverage**: Supports Conv2d, Linear, BatchNorm, LayerNorm, MultiheadAttention, pooling, and common activations.
- **Strict accounting**: Raises `NotImplementedError` for unsupported layers rather than silently ignoring.

```python
flops = compute_forward_flops(model, inputs, cache=flop_cache)
```

---

### flop_validation.py
FLOP validation via NVIDIA Nsight Compute profiling (~980 lines).

**Goal:** Validate analytical FLOP estimates against hardware performance counters.

**Design Decisions:**
- Uses NVTX push/pop ranges to isolate FORWARD, BACKWARD, OPTIMIZER phases.
- Extracts executed FLOPs from NCU: `FLOPs = 2*FFMA + FADD + FMUL`.
- Runs multiple repeats with warmup to ensure stable measurements.
- Forces single-threaded autograd for accurate backward NVTX capture.

**Configuration:**
```python
NCU_BIN = r"C:\Program Files\NVIDIA Corporation\Nsight Compute 2025.4.0\..."
WARMUP_STEPS = 20
MEASURE_STEPS = 50
REPEATS_TIMING = 3
```

---

## Reproducibility

### Random Seeds
All experiments use fixed seeds for reproducibility:
```python
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
```

### Deterministic Operations
```python
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False
```

### Logging
Metrics are logged via `experiment_log.Metrics` class which saves to CSV with full configuration:
```python
metrics = Metrics({'name': 'exp_name', 'output_path': 'results/exp.csv'})
metrics.append({'epoch': 1, 'loss': 0.5, 'accuracy': 85.2, ...})
metrics.save()
```

### Hardware
Experiments validated on:
- NVIDIA RTX 5090 (32GB VRAM)
- AMD Ryzen 9950X3D

---

## Citation

```bibtex
@article{cat2026,
  title={Introduction to Copula Assisted Training},
  author={...},
  journal={Nature},
  year={2026}
}
```

---

## License

This project is licensed under the MIT License.