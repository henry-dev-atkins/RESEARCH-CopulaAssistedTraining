# Experiment Results Analysis Report

**Generated:** 2025-10-14 15:13:19
**Results Folder:** `experiments\FMNIST_MLP_25`
**Output Directory:** `experiments\FMNIST_MLP_25\analysis_output`

## Executive Summary

- **Total Experiments:** 299
- **Dataset Records:** 29900 epoch-level records
- **Configurations:** 60 unique optimizer configurations
- **Visualizations Created:** 10/10

## Experiment Overview

### Optimizer Distribution

- **Adam**: 25 runs
- **CatOptimiser**: 249 runs
- **SGD**: 25 runs

## Performance Summary

### Top Performing Configurations

(By final validation accuracy)

| Rank | Optimizer | LR | r_max | a_t_pct | T0_input | Val Acc (mean ± std) |
|------|-----------|----|----|---------|----------|----------------------|
| 1 | Adam | 0.01 | nan | nan | nan | 0.8449 ± 0.0041 |
| 2 | SGD | 0.2 | nan | nan | nan | 0.8316 ± 0.0104 |
| 3 | SGD | 0.15 | nan | nan | nan | 0.8312 ± 0.0034 |
| 4 | SGD | 0.1 | nan | nan | nan | 0.8269 ± 0.0034 |
| 5 | SGD | 0.05 | nan | nan | nan | 0.8130 ± 0.0022 |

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
- `efficiency_boxplot.png`: Plot image
- `flop_budget_analysis.png`: Plot image
- `flop_budget_boxplot.png`: Plot image
- `flop_budget_distribution_boxplot.png`: Plot image
- `flop_budget_scatter.png`: Plot image
- `FMNIST_tiles_epochs.png`: Plot image
- `FMNIST_tiles_flops.png`: Plot image
- `FMNIST_tiles_time.png`: Plot image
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

extractor = ExperimentDataExtractor('experiments\FMNIST_MLP_25')
runs = extractor.extract_runs()
visualizer = ExperimentVisualizer(extractor)
# Generate specific plots or all plots
```

