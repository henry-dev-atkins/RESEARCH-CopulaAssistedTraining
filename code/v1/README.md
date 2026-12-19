# CopulaAssistedTraining (CAT) Experiment Framework

This repository contains a comprehensive experimental framework for testing the CAT (Copula Assisted Training) optimizer against baseline optimizers like SGD and Adam.

# CatOptimiser Class

The main `CatOptimiser` class accepts the following parameters:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `params` | `list[nn.Parameter]` | Required | List of model parameters to optimize |
| `lr` | `float` | Required | Learning rate for parameter updates |
| `a_t_pct` | `float` | Required | Percentage of total parameters to sample in each iteration (0.0 to 1.0) |
| `estimator_type` | `Estimator` | Required | Type of estimator to use (LowRankEstimator) |
| `T0_input` | `int` | `0` | Number of warm-up iterations using full gradient before switching to sampling |
| `estimator_kwargs` | `dict` | `{}` | Additional keyword arguments passed to the estimator constructor |

### Estimator Types and Parameters

#### 1. LowRankEstimator

Maintains a low-rank approximation of the covariance matrix for efficient computation.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `total` | `int` | Required | Total number of parameters |
| `r_max` | `int` | `1` | Maximum rank for the low-rank approximation |
| `device` | `torch.device` | `None` | Device for tensor operations (CPU/GPU) |

### Usage Examples

#### Basic CAT Optimizer Setup

```python
from cat.CAT import CatOptimiser, LowRankEstimator

# Initialize CAT optimizer with KernelCME estimator
optimizer = CatOptimiser(
    params=model.parameters(),
    lr=0.01,
    a_t_pct=0.1,  # Sample 10% of parameters each iteration
    estimator_type=LowRankEstimator,
    T0_input=100,  # 100 warm-up iterations
    estimator_kwargs={'r_max': 2}
)
```

# Running an Experiment

The project now includes a comprehensive experimental framework (`experiment_framework.py`) that handles parameterized experiment configuration, execution, and metrics collection as specified in this README.

## Experimental Framework Features

- **Parameterized Experiments**: Full configuration of CAT and baseline optimizers
- **Unified Metrics Collection**: All metrics defined in the log.csv schema below
- **Proper Folder Structure**: Each experiment generates a folder with config.json and log.csv
- **Reproducible Results**: Configurable seeds and multiple repeats per configuration
- **Baseline Comparisons**: SGD, Adam, and other standard optimizers

### Running Experiments

```python
from experiment_framework import ExperimentRunner

# Create experiment runner
runner = ExperimentRunner(base_save_dir="experiments")

# Run a single experiment
experiment_path = runner.run_experiment(
    model_fn=lambda: IrisMLP(25),
    dataset_fn=get_iris_data,
    optimizer_config={
        'type': 'CatOptimiser',
        'params': {'lr': 0.01, 'a_t_pct': 0.1, 'T0_input': 5, 'r_max': 2}
    },
    epochs=10,
    dataset_name="Iris",
    model_name="IrisMLP",
    repeat_id=1
)

# Or run a full experiment suite
experiment_paths = runner.run_experiment_suite(
    model_configs=model_configs,
    dataset_configs=dataset_configs,
    optimizer_configs=optimizer_configs,
    epochs=10,
    repeats=2
)

# To enable emulator metrics (distributed/MoE) pass an emulator config:
emulator_cfg = {
    'distributed': {'N_vw': 8, 'ZeRO_mode': 'ZeRO-2', 'latency': 0.01, 'bandwidth': 1e9, 'overlap_compute_pct': 0.5},
    'moe': {'router': 'top-2', 'num_experts': 10, 'capacity_factor': 1.0}
}
experiment_paths = runner.run_experiment_suite(
    model_configs=model_configs,
    dataset_configs=dataset_configs,
    optimizer_configs=optimizer_configs,
    epochs=10,
    repeats=2,
    emulator_config=emulator_cfg
)
```

All experimental stuff is handled outside the CAT class, minimising the impact on the optimiser when not experimenting.

## Model Architectures:
- ResNet50
- Small Test CNN 

## Datasets:
- CIFAR10
- COVTYPE

Running an experiment generates a folder with:
### Experiment Config (config.json):
- `folder_name`: Experiment folder name
- `optimizer_type`: Optimizer class name (CatOptimiser for CAT, SGD, Adam for baselines)
- `epochs`: Number of training epochs
- `dataset`: Dataset name (CIFAR10, COVTYPE, etc.)
- `model_architecture`: Model class name (ResNet50, SmallCNN, etc.)
- `repeat_id`: Experiment repeat/run number
- `parameters`: Dictionary containing:
    - `learning_rate`: Learning rate used
    - `d`: Number of trainable parameters
    - For CAT optimizers only:
        - `r_max`: Maximum rank for low-rank approximation
        - `a_t`: Percentage of parameters sampled per iteration
        - `T_0`: Number of warm-up iterations

### Log File (log.csv):
All metrics are calculated outside the optimiser and logged using the unified `MetricsTracker` system, except for FLOPs which are returned by the CAT step. Some are noted as optional, and each row in log.csv represents an epoch.

**log.csv Column Definitions:**

| Category | Column Name | Description | Aggregation | Optional |
|----------|-------------|-------------|-------------|-------------|
| **Training** | `epoch` | Training epoch | - | No | 
| **Training** | `step` | Global step number (number of steps in epoch) | - | No |
| **Training** | `train_loss` | Training loss value (At Last Step) | - | No |
| **Training** | `train_acc` | Training accuracy (At Last Step) | - | No |
| **Training** | `val_acc` | Validation accuracy (At Validation) | - | No |
| **Training** | `test_acc` | Test accuracy (At Validation) | - | No |
| **Training** | `val_loss` | Validation loss (At Validation) | - | No |
| **Training** | `test_loss` | Test loss (At Validation) | - | No |
| **Memory & Communication** | `mem_peak_bytes` | Peak memory usage, from torch.profiler | Sum Over Steps | No |
| **Memory & Communication** | `mem_bytes_sent_per_step` | Bytes sent in distributed training | Sum Over Steps | Yes |
| **Memory & Communication** | `mem_bytes_recv_per_step` | Bytes received in distributed training | Sum Over Steps | Yes |
| **Memory & Communication** | `comm_messages_per_step` | Number of communication messages in distributed training | Sum Over Steps | Yes |
| **Memory & Communication** | `comm_overlap_compute_pct` | Percentage of compute/communication overlap in distributed training | Sum Over Steps | Yes |
| **Computational** | `flops_total` | Total floating point operations | Sum Over Steps | No |
| **Computational** | `flops_per_step_forward` | FLOPs for forward pass | Sum Over Steps | No |
| **Computational** | `flops_per_step_backward` | FLOPs for backward pass | Sum Over Steps | No |
| **Timing** | `time_wall_clock` | Total wall-clock time for step | Sum Over Steps | No |
| **Timing** | `time_wall_clock_forward` | Forward pass timing | Sum Over Steps | No |
| **Timing** | `time_wall_clock_backward` | Backward pass timing | Sum Over Steps | No |
| **Timing** | `time_wall_clock_optimiser` | Optimizer step timing | Sum Over Steps | No |
| **Timing** | `time_wall_clock_communication` | Communication timing (only if multiGPU/distributed) | Sum Over Steps | Yes |
| **CAT-Specific** | `cat_update_bytes` | Memory used for CAT updates, function `cat_memory` in utilities  | Average of Steps | No |
| **CAT-Specific** | `cat_state_bytes` | Memory used for CAT state storage, function `cat_memory` in utilities | Average of Steps | No |



# Analysis Framework:
A comprehensive analysis framework is available in `cat/analysis/` that automatically extracts experiment runs from folders, processes the unified log.csv files, and generates all required visualizations. 

## Quick Start

```bash
# Analyze experiments and save plots
python cat/analysis/analyze_experiments.py tmp/iris_experiments/Iris --save-plots

# Test the framework
python cat/analysis/test_analysis.py
```

The framework automatically handles:
- **Data Extraction**: Parameterizes runs by folder names, loads config.json and log.csv files
- **Epoch Aggregation**: Creates epoch-level tables from step-level logs following README aggregation rules
- **Comprehensive Analysis**: Generates all visualizations specified below
- **Error Handling**: Robust validation and informative error messages

See `cat/analysis/README.md` for complete documentation.

## Analysis Visualizations:
The analysis pipeline automatically processes the unified log.csv files to generate comprehensive performance visualizations:

## Tiles of LR and a_t (EPOCHS). 
    A tile plot (many smaller plots) grouped by the lr&a_t combo 
    - y-axis: val_acc
    - x-axis: epochs
    - colour: T_0
    - linestyle: r_max

## Tiles of LR and a_t (FLOPS). 
    A tile plot (many smaller plots) grouped by the lr&a_t combo 
    - y-axis: val_acc
    - x-axis: cumulative FLOPS (real computational cost from log.csv)
    - colour: T_0
    - linestyle: r_max

## Tiles of LR and a_t (Time). 
    A tile plot (many smaller plots) grouped by the lr&a_t combo 
    - y-axis: val_acc
    - x-axis: wall time (actual timing measurements from log.csv)
    - colour: T_0
    - linestyle: r_max
     - shading: semi-transparent band between the min and max values across repeated runs for each configuration (shows run variability)

## Val Acc Per FLOP.
    A boxplot of 
    - y-axis: delta val_acc divided by FLOPs that step (real efficiency calculation)
    - x-axis: Optimizer Type (SGD, Adam, CatOptimiser, ...)
        - Grouped by learning rate

     - shading: semi-transparent band between the min and max values across repeated runs for each configuration (shows run variability)
## Best Convergence
    Pick the on-average best CAT configuration (a_t, lr, T0, etc) and compare it (Adam, SGD).
    - y-axis: val_acc
    - x-axis: Epochs 

## Average Memory Usage
    Bar Chart of memory usage (real peak memory from log.csv), colours represent the different 'types' of memory.
     - shading: semi-transparent band between the min and max values across repeated runs for each configuration (shows run variability)
    - y-axis: memory usage (actual bytes from mem_peak_bytes)
    - x-axis: Optimizer Type

## Tiles of LR and a_t (Mem Sent when Emulator).
    A tile plot (many smaller plots) grouped by the lr&a_t combo 
    - y-axis: val_acc
    - x-axis: mem_bytes_sent_per_step
    - colour: T_0
    - linestyle: r_max
     - shading: semi-transparent band between the min and max values across repeated runs for each configuration (shows run variability)

## Tiles of LR and a_t (Mem Recieved when Emulator).
    A tile plot (many smaller plots) grouped by the lr&a_t combo 
    - y-axis: val_acc
    - x-axis: mem_bytes_recv_per_step
    - colour: T_0
    - linestyle: r_max
     - shading: semi-transparent band between the min and max values across repeated runs for each configuration (shows run variability)

## Tiles of LR and a_t (Comm Count when Emulator).
    A tile plot (many smaller plots) grouped by the lr&a_t combo 
    - y-axis: val_acc
    - x-axis: comm_messages_per_step
    - colour: T_0
    - linestyle: r_max
     - shading: semi-transparent band between the min and max values across repeated runs for each configuration (shows run variability)

## Tiles of LR and a_t (Cumulative Communication when Emulator).
    A tile plot (many smaller plots) grouped by the lr&a_t combo 
    - y-axis: val_acc
    - x-axis: cumulative_comm_messages (cumulative communication messages)
    - colour: T_0 (for CAT), optimizer type (for baselines)
    - linestyle: r_max (for CAT), solid (for baselines)
    - Shows CAT variants compared against baseline optimizers (SGD, Adam)
     - shading: semi-transparent band between the min and max values across repeated runs for each configuration (shows run variability)

## Tiles of LR and a_t (Cumulative Memory when Emulator).
    A tile plot (many smaller plots) grouped by the lr&a_t combo 
    - y-axis: val_acc
    - x-axis: cumulative_mem_bytes_sent (cumulative memory bytes sent)
    - colour: T_0 (for CAT), optimizer type (for baselines)
    - linestyle: r_max (for CAT), solid (for baselines)
    - Shows CAT variants compared against baseline optimizers (SGD, Adam)
     - shading: semi-transparent band between the min and max values across repeated runs for each configuration (shows run variability)


# Calculating CAT metrics.

CAT-specific metrics are automatically calculated and logged by the experimental framework:

## CAT Memory Metrics

The `cat.utils.cat_memory()` function calculates:
- **cat_update_bytes**: Memory used for CAT parameter updates per step
- **cat_state_bytes**: Memory used for CAT internal state storage (U matrix, D vector, count)

These are computed based on the current estimator state and logged to log.csv automatically.

## CAT Computational Metrics  

- **flops_total**: Exact FLOP count returned by `CatOptimiser.step()`
- Includes costs for:
  - Gradient sampling and update operations  
  - Low-rank matrix operations in the estimator
  - Conditional mean estimation

## Integration with Metrics Framework

All CAT metrics are seamlessly integrated into the unified metrics tracking system:

```python
# CAT metrics are automatically recorded during training
metrics_tracker.record_cat_metrics(optimizer)  # Called automatically for CAT optimizers
metrics_tracker.flush_metrics()  # Writes to log.csv
```

The framework ensures CAT-specific columns in log.csv are populated only for CAT experiments, with NaN/empty values for baseline optimizers.

## Emulator Features

The framework now includes support for a one-GPU Distributed Training Emulator and Mixture of Experts (MoE) Emulator. These emulators allow users to simulate distributed training and MoE scenarios on a single GPU, enabling the analysis of communication, memory, and computational metrics.

### Emulator Configuration

The emulator can be configured using the `emulator` block in `config.json`. Example:

```json
{
  "emulator": {
    "latency": 0.01,
    "bandwidth": 1e9,
    "overlap_compute_pct": 0.5,
    "bytes_transferred": 1000000
  }
}
```

### Metrics Logged

The following emulator-specific metrics are logged in `log.csv`:

| Metric Name                  | Description                                      |
|------------------------------|--------------------------------------------------|
| `mem_bytes_sent_per_step`    | Bytes sent per step in distributed training      |
| `mem_bytes_recv_per_step`    | Bytes received per step in distributed training  |
| `comm_messages_per_step`     | Number of communication messages per step        |
| `comm_overlap_compute_pct`   | Percentage of compute/communication overlap      |
| `time_wall_clock_communication` | Communication time in wall-clock seconds       |

### Analysis and Visualization

The analysis pipeline has been updated to process and visualize these metrics. Example visualizations include:
- Communication time per step
- Average bytes sent/received per step
- Compute/communication overlap percentages
- **Cumulative communication and memory analysis**: New tile plots show validation accuracy vs cumulative communication messages and memory bytes sent, enabling comparison of CAT vs baseline optimizers over training progression
- **Enhanced MoE bytes per expert analysis**: The MoE-specific analysis now includes baseline optimizers (SGD, Adam) with a_t=1.0 for direct comparison against CAT's variable sampling rates
- **MoE Summary Statistics**: The MoE analysis generates a `moe_summary.csv` file that aggregates metrics by configuration (optimizer_type, a_t_pct, r_max, etc.) and calculates both mean values (original column names) and standard deviations (columns with `__std` suffix) across repeated runs for: `measured_bytes_total_per_step`, `measured_bytes_per_expert_per_step`, `theoretical_ratio_per_expert`, and `theoretical_bytes_per_expert`

To analyze experiments with emulator metrics, use the following command:

```bash
python cat/analysis/analyze_experiments.py experiments --save-plots
```

# AWS Distributed Secondary Experiments

In addition to the primary single-GPU experiment framework, the project includes a comprehensive AWS distributed training system implemented in `AWS_distributed_cat_runs.py`. This system provides true multi-GPU distributed training capabilities using PySpark's TorchDistributor on cloud infrastructure.

## Overview

The AWS distributed experiments run CAT optimizers in a true distributed environment across multiple GPUs, providing real-world distributed training metrics rather than emulated ones. The system compares CAT performance against FSDP (Fully Sharded Data Parallel) baselines under actual distributed training conditions.

## Key Differences from Main CAT Implementation

The AWS distributed CAT implementation (`AWS_distributed_cat_runs.py`) differs significantly from the standard `CAT.py` optimizer:

### 1. **Distributed Parameter Sharding**
- **Standard CAT**: Operates on full parameter vectors with sampling via `a_t_pct`
- **AWS CAT**: Uses explicit parameter sharding across ranks with `build_shard_indices()` function
- Each rank owns a contiguous slice of the flattened parameter space

### 2. **Communication Pattern**
- **Standard CAT**: No inter-process communication (single GPU)
- **AWS CAT**: Implements chunked asynchronous broadcasting of the `U` matrix using `UBroadcaster` class
- Uses non-blocking `dist.broadcast()` with dedicated CUDA streams for overlapped communication

### 3. **Gradient Handling**
- **Standard CAT**: Works with full gradients and applies sampling internally
- **AWS CAT**: Computes gradients only for locally-owned parameters (`local_params`)
- Reconstructs full gradients through distributed sketching operations

### 4. **Memory Management**
- **Standard CAT**: Single-device memory management
- **AWS CAT**: Multi-rank memory coordination with FP16 storage options (`CAT_FP16_U`)
- Implements explicit `orthonormalize_U()` operations to maintain numerical stability

### 5. **Configuration Parameters**
The AWS distributed version introduces additional hyperparameters:

| Parameter | Description | Standard CAT Equivalent |
|-----------|-------------|------------------------|
| `CAT_T_TRANSMIT` | Frequency of U matrix broadcasts | Not applicable |
| `CAT_WARMUP_STEPS` | Steps before enabling distributed updates | Similar to `T0_input` |
| `REORTHO_EVERY` | Frequency of U matrix orthogonalization | Not implemented |
| `CAT_FP16_U` | Use FP16 storage for U matrix | Not implemented |
| `CHUNK_R` | Column chunks for async broadcasting | Not applicable |

## Experiment Configuration

AWS distributed experiments are configured through the `CATConfig` dataclass and run on Databricks clusters:

```python
@dataclass
class CATConfig:
    CAT_RANK: List[int] = (1,)                    # Low-rank approximation rank
    CAT_T_TRANSMIT: List[int] = (10, 50)          # U broadcast frequency
    CAT_WARMUP_STEPS: List[int] = (100, 500)      # Distributed warmup period
    REORTHO_EVERY: List[int] = (100, 500)         # U orthogonalization frequency
    CAT_FP16_U: List[int] = (1,)                  # FP16 U matrix storage
    CHUNK_R: List[int] = (1,)                     # Broadcast chunk size
```

The experiments use Vision Transformer (ViT) models on CIFAR-10 with distributed training across 4 GPUs.

## Output: AWS_distributed_runs.csv

The distributed experiments generate `experiments/AWS_distributed_runs.csv` with aggregated results across multiple runs and configurations. Each row represents a unique combination of optimizer method and configuration, with metrics averaged across repeated runs.

### Column Definitions

#### Method and Configuration Identification
| Column | Description |
|--------|-------------|
| `method` | Optimizer type: "CAT" for distributed CAT variants, "FSDP" for baseline |
| `cfg_key` | Configuration identifier string for CAT (e.g., "r=1_T=10_W=100_reo=100_fp16=1_chunk=1") or "FSDP" for baseline |
| `repeats` | Number of repeated runs averaged for this configuration |

#### CAT Configuration Parameters (null for FSDP baseline)
| Column | Description |
|--------|-------------|
| `cfg_CAT_RANK` | Low-rank approximation rank (r_max equivalent) |
| `cfg_CAT_T_TRANSMIT` | Steps between U matrix broadcasts |
| `cfg_CAT_WARMUP_STEPS` | Distributed warmup steps before CAT begins |
| `cfg_REORTHO_EVERY` | Frequency of U matrix orthogonalization |
| `cfg_CAT_FP16_U` | Whether U matrix uses FP16 storage (1=yes, 0=no) |
| `cfg_CHUNK_R` | Column chunk size for asynchronous U broadcasting |

#### Communication and Synchronization Metrics
| Column | Description | Units |
|--------|-------------|-------|
| `barrier_s_mean_mean` | Average time spent in distributed barriers | seconds |
| `barrier_s_p95_mean` | 95th percentile barrier synchronization time | seconds |
| `comm_total_GB_mean` | Total communication volume across all training | GB |
| `comm_per_step_KB_mean` | Average communication per training step | KB |
| `bytes_per_sample_mean_mean` | Communication overhead per training sample | bytes |

#### Memory Usage Metrics
| Column | Description | Units |
|--------|-------------|-------|
| `mem_peak_mb_max_mean` | Peak memory usage across all ranks | MB |
| `mem_peak_mb_mean_mean` | Average memory usage across ranks | MB |

#### Performance Metrics
| Column | Description | Units |
|--------|-------------|-------|
| `samples_per_sec_mean_mean` | Training throughput | samples/second |
| `step_time_s_mean_mean` | Average time per training step | seconds |
| `step_time_s_p95_mean` | 95th percentile step time | seconds |

#### Training Accuracy and Loss
| Column | Description |
|--------|-------------|
| `val_acc_best_mean` | Best validation accuracy achieved |
| `val_loss_best_mean` | Best (lowest) validation loss achieved |
| `val_acc_last_mean` | Final validation accuracy |
| `val_loss_last_mean` | Final validation loss |
| `train_loss_last_mean` | Final training loss |

#### Statistical Measures
All metrics above have corresponding `*_std` columns (e.g., `barrier_s_mean_std`) that provide the standard deviation across repeated runs, enabling assessment of result variability and statistical significance.

## Key Insights from Distributed Results

The AWS distributed experiments reveal important characteristics of CAT in multi-GPU environments:

1. **Communication Efficiency**: CAT configurations show significantly lower communication volume (0.5-9 GB) compared to FSDP baseline (210 GB)
2. **Parameter Sensitivity**: Different `CAT_T_TRANSMIT` values (10 vs 50) dramatically affect communication patterns
3. **Warmup Impact**: `CAT_WARMUP_STEPS` influences the transition from full to sketched gradient computation
4. **Memory Footprint**: CAT generally maintains similar memory usage to FSDP while reducing communication overhead

These distributed experiments provide crucial validation of CAT's scalability properties and real-world performance characteristics beyond single-GPU emulation.

