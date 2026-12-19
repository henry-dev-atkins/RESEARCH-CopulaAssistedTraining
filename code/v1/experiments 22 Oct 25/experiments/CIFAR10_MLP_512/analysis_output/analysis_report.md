# Experiment Results Analysis Report

**Generated:** 2025-10-14 15:13:50
**Results Folder:** `experiments\CIFAR10_MLP_512`
**Output Directory:** `experiments\CIFAR10_MLP_512\analysis_output`

## Executive Summary

- **Total Experiments:** 180
- **Dataset Records:** 18000 epoch-level records
- **Configurations:** 60 unique optimizer configurations
- **Visualizations Created:** 10/10

## Experiment Overview

### Optimizer Distribution

- **Adam**: 15 runs
- **CatOptimiser**: 150 runs
- **SGD**: 15 runs

## Performance Summary

### Top Performing Configurations

(By final validation accuracy)

| Rank | Optimizer | LR | r_max | a_t_pct | T0_input | Val Acc (mean ± std) |
|------|-----------|----|----|---------|----------|----------------------|
| 1 | SGD | 0.05 | nan | nan | nan | 0.4308 ± 0.0019 |
| 2 | SGD | 0.01 | nan | nan | nan | 0.3550 ± 0.0014 |
| 3 | CatOptimiser | 0.1 | 1.0 | 0.5 | 5.0 | 0.3528 ± 0.0016 |
| 4 | Adam | 0.01 | nan | nan | nan | 0.3469 ± 0.0345 |
| 5 | CatOptimiser | 0.15 | 1.0 | 0.1 | 50.0 | 0.3425 ± 0.0038 |

## Analysis Results

### Visualizations (per README.md specification)

- **Tiles of LR and a_t (EPOCHS) - Validation accuracy vs epochs, grouped by lr&a_t**: SUCCESS
- **Tiles of LR and a_t (FLOPS) - Validation accuracy vs computational cost**: SUCCESS
- **Tiles of LR and a_t (Time) - Validation accuracy vs wall-clock time**: SUCCESS
- **Val Acc Per FLOP - Efficiency analysis by optimizer type**: SUCCESS
- **Best Convergence - Comparison of best CAT vs baselines**: SUCCESS
- **Average Memory Usage - Memory breakdown by optimizer type**: SUCCESS
- **Standard FLOPs vs Accuracy - FLOP efficiency scatter plot**: SUCCESS
- **FLOP Budget Analysis - Scatter plot analysis**: SUCCESS
- **FLOP Budget Scatter & Boxplot - Epochs vs FLOPs to 70% accuracy**: SUCCESS
- **Efficiency Boxplot - Validation accuracy per FLOP distribution**: SUCCESS

### Generated Files

#### Data Files
- `unified_experiment_data.csv`: Complete epoch-level dataset with all metrics
- `summary_statistics.csv`: Summary statistics by configuration
- `summary_statistics_multiheader.csv`: Summary statistics with multi-header format for compatibility
- `aggregated.csv`: Aggregated pivot table format matching additional_analysis.py expectations

#### Visualizations
- `average_memory_usage.png`: Plot image
- `best_convergence.png`: Plot image
- `CIFAR_tiles_epochs.png`: Plot image
- `CIFAR_tiles_flops.png`: Plot image
- `efficiency_boxplot.png`: Plot image
- `flop_budget_analysis.png`: Plot image
- `flop_budget_boxplot.png`: Plot image
- `flop_budget_distribution_boxplot.png`: Plot image
- `flop_budget_scatter.png`: Plot image
- `standard_flops_vs_accuracy.png`: Plot image
- `tiles_epochs.png`: Plot image
- `tiles_flops.png`: Plot image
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

extractor = ExperimentDataExtractor('experiments\CIFAR10_MLP_512')
runs = extractor.extract_runs()
visualizer = ExperimentVisualizer(extractor)
# Generate specific plots or all plots
```

