# Experiment Results Analysis Report

**Generated:** 2025-10-19 13:33:22
**Results Folder:** `experiments\CIFAR10_MoE_CNN`
**Output Directory:** `experiments\CIFAR10_MoE_CNN\analysis_output`

## Executive Summary

- **Total Experiments:** 144
- **Dataset Records:** 2880 epoch-level records
- **Configurations:** 48 unique optimizer configurations
- **Visualizations Created:** 23/23

## Experiment Overview

### Optimizer Distribution

- **Adam**: 18 runs
- **CatOptimiser**: 108 runs
- **SGD**: 18 runs

## Performance Summary

### Top Performing Configurations

(By final validation accuracy)

| Rank | Optimizer | LR | r_max | a_t_pct | T0_input | Val Acc (mean ± std) |
|------|-----------|----|----|---------|----------|----------------------|
| 1 | SGD | 0.1 | nan | nan | nan | 0.5998 ± 0.0097 |
| 2 | Adam | 0.01 | nan | nan | nan | 0.5662 ± 0.0265 |
| 3 | SGD | 0.01 | nan | nan | nan | 0.5464 ± 0.0079 |
| 4 | CatOptimiser | 0.15 | 1.0 | 0.1 | 50.0 | 0.5339 ± 0.0089 |
| 5 | CatOptimiser | 0.1 | 1.0 | 0.1 | 50.0 | 0.5312 ± 0.0054 |

## Analysis Results

### Visualizations (per README.md specification)

- **Average Memory Usage**: SUCCESS
- **Best Convergence - Comparison of best CAT vs baselines**: SUCCESS
- **Efficiency Boxplot - Validation accuracy per FLOP distribution**: SUCCESS
- **FLOP Budget Analysis - Scatter plot analysis**: SUCCESS
- **Flop Budget Boxplot**: SUCCESS
- **Flop Budget Distribution Boxplot**: SUCCESS
- **Flop Budget Scatter**: SUCCESS
- **Moe Bytes Per Expert Vs At**: SUCCESS
- **Moe Moe Bytes Per Expert Vs At**: SUCCESS
- **Moe Tiles Cumulative Comm Messages**: SUCCESS
- **Moe Tiles Cumulative Mem Bytes Sent**: SUCCESS
- **Moe Tiles Epochs**: SUCCESS
- **Moe Tiles Flops**: SUCCESS
- **Standard FLOPs vs Accuracy - FLOP efficiency scatter plot**: SUCCESS
- **Tiles Comm Messages Per Worker**: SUCCESS
- **Tiles Cumulative Comm Messages**: SUCCESS
- **Tiles Cumulative Mem Bytes Sent**: SUCCESS
- **Tiles of LR and a_t (EPOCHS) - Validation accuracy vs epochs, grouped by lr&a_t**: SUCCESS
- **Tiles of LR and a_t (FLOPS) - Validation accuracy vs computational cost**: SUCCESS
- **Tiles Mem Recv Per Worker**: SUCCESS
- **Tiles Mem Sent Per Worker**: SUCCESS
- **Tiles of LR and a_t (Time) - Validation accuracy vs wall-clock time**: SUCCESS
- **Val Acc Per FLOP - Efficiency analysis by optimizer type**: SUCCESS

### Generated Files

#### Data Files
- `unified_experiment_data.csv`: Complete epoch-level dataset with all metrics
- `summary_statistics.csv`: Summary statistics by configuration
- `summary_statistics_multiheader.csv`: Summary statistics with multi-header format for compatibility
- `aggregated.csv`: Aggregated pivot table format matching additional_analysis.py expectations

#### Visualizations
- `average_memory_usage.png`: Plot image
- `best_convergence.png`: Plot image
- `efficiency_boxplot.png`: Plot image
- `flop_budget_analysis.png`: Plot image
- `flop_budget_boxplot.png`: Plot image
- `flop_budget_distribution_boxplot.png`: Plot image
- `flop_budget_scatter.png`: Plot image
- `moe_bytes_per_expert_vs_at.png`: Plot image
- `MOE_moe_bytes_per_expert_vs_at.png`: Plot image
- `MOE_tiles_cumulative_comm_messages.png`: Plot image
- `MOE_tiles_cumulative_mem_bytes_sent.png`: Plot image
- `MOE_tiles_epochs.png`: Plot image
- `MOE_tiles_flops.png`: Plot image
- `standard_flops_vs_accuracy.png`: Plot image
- `tiles_comm_messages_per_worker.png`: Plot image
- `tiles_cumulative_comm_messages.png`: Plot image
- `tiles_cumulative_mem_bytes_sent.png`: Plot image
- `tiles_epochs.png`: Plot image
- `tiles_flops.png`: Plot image
- `tiles_mem_recv_per_worker.png`: Plot image
- `tiles_mem_sent_per_worker.png`: Plot image
- `tiles_time.png`: Plot image
- `val_acc_per_flop.png`: Plot image

## Re-running Analysis

### Using This Script
```bash
# Edit RESULTS_FOLDER variable in analyse_results_folder.py
python analyse_results_folder.py
```

### Using Analysis Framework Directly
```python
from cat.analysis import ExperimentDataExtractor, ExperimentVisualizer

extractor = ExperimentDataExtractor('experiments\CIFAR10_MoE_CNN')
runs = extractor.extract_runs()
visualizer = ExperimentVisualizer(extractor)
# Generate specific plots or all plots
```

