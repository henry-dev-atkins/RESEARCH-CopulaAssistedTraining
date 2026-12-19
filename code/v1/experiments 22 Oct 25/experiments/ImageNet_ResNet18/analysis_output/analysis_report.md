# Experiment Results Analysis Report

**Generated:** 2025-10-16 22:47:15
**Results Folder:** `C:\Users\Henry\PersonalProjects\CopulaAssistedTraining\experiments\ImageNet_ResNet18`
**Output Directory:** `C:\Users\Henry\PersonalProjects\CopulaAssistedTraining\experiments\ImageNet_ResNet18\analysis_output`

## Executive Summary

- **Total Experiments:** 6
- **Dataset Records:** 53 epoch-level records
- **Configurations:** 6 unique optimizer configurations
- **Visualizations Created:** 12/12

## Experiment Overview

### Optimizer Distribution

- **Adam**: 2 runs
- **CatOptimiser**: 2 runs
- **SGD**: 2 runs

## Performance Summary

### Top Performing Configurations

(By final validation accuracy)

| Rank | Optimizer | LR | r_max | a_t_pct | T0_input | Val Acc (mean ± std) |
|------|-----------|----|----|---------|----------|----------------------|
| 1 | SGD | 0.1 | nan | nan | nan | 0.5785 ± nan |
| 2 | CatOptimiser | 0.1 | 1.0 | 0.01 | 12012.0 | 0.3715 ± nan |
| 3 | CatOptimiser | 0.05 | 1.0 | 0.01 | 12012.0 | 0.2882 ± nan |
| 4 | Adam | 0.05 | nan | nan | nan | 0.1886 ± nan |
| 5 | Adam | 0.1 | nan | nan | nan | 0.0165 ± nan |

## Analysis Results

### Visualizations (per README.md specification)

- **Average Memory Usage**: SUCCESS
- **Best Convergence - Comparison of best CAT vs baselines**: SUCCESS
- **Efficiency Boxplot - Validation accuracy per FLOP distribution**: SUCCESS
- **FLOP Budget Analysis - Scatter plot analysis**: SUCCESS
- **Flop Budget Boxplot**: SUCCESS
- **Flop Budget Distribution Boxplot**: SUCCESS
- **Flop Budget Scatter**: SUCCESS
- **Standard FLOPs vs Accuracy - FLOP efficiency scatter plot**: SUCCESS
- **Tiles of LR and a_t (EPOCHS) - Validation accuracy vs epochs, grouped by lr&a_t**: SUCCESS
- **Tiles of LR and a_t (FLOPS) - Validation accuracy vs computational cost**: SUCCESS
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

extractor = ExperimentDataExtractor('C:\Users\Henry\PersonalProjects\CopulaAssistedTraining\experiments\ImageNet_ResNet18')
runs = extractor.extract_runs()
visualizer = ExperimentVisualizer(extractor)
# Generate specific plots or all plots
```

