#!/usr/bin/env python3
"""
Standalone Results Folder Analysis Script
USAGE:
    1. Set RESULTS_FOLDER variable below to your experiment results folder
    2. Run: python analyse_results_folder.py

REQUIREMENTS:
    - Results folder should contain subdirectories with:
      - config.json: Experiment configuration
      - log.csv: Training metrics per epoch/step
    - Analysis framework available in cat/analysis/

OUTPUTS:
    - All plots saved to analysis_output/ subdirectory
    - Summary statistics and data files
    - Comprehensive analysis report

ANALYSIS GENERATED (per README.md):
    1. Tiles of LR and a_t (EPOCHS)
    2. Tiles of LR and a_t (FLOPS)  
    3. Tiles of LR and a_t (Time)
    4. Val Acc Per FLOP efficiency
    5. Best Convergence comparison
    6. Average Memory Usage breakdown
"""

import os
import sys
import logging
from pathlib import Path
from typing import Optional, Dict, Any
import argparse

# Configuration - MODIFY THIS PATH
RESULTS_FOLDER: str = r"C:\Users\Henry\PersonalProjects\CopulaAssistedTraining\experiments\ImageNet_ResNet18"

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
    ]
)
logger = logging.getLogger(__name__)


def validate_results_folder(folder_path: str) -> bool:
    """
    Validate that the results folder exists and contains experiment data.
    
    Args:
        folder_path: Path to results folder
        
    Returns:
        True if folder is valid, False otherwise
        
    Raises:
        FileNotFoundError: If folder doesn't exist
        ValueError: If folder doesn't contain valid experiment data
    """
    folder = Path(folder_path)
    
    if not folder.exists():
        raise FileNotFoundError(f"Results folder does not exist: {folder_path}")
    
    if not folder.is_dir():
        raise ValueError(f"Results path is not a directory: {folder_path}")
    
    # Look for experiment subdirectories with config.json and log.csv
    experiment_dirs = []
    for item in folder.iterdir():
        if item.is_dir():
            config_file = item / "config.json"
            log_file = item / "log.csv"
            if config_file.exists() and log_file.exists():
                experiment_dirs.append(item)
    
    if not experiment_dirs:
        raise ValueError(
            f"No valid experiment directories found in {folder_path}. "
            f"Each experiment directory should contain config.json and log.csv files."
        )
    
    logger.info(f"Validated results folder: {len(experiment_dirs)} experiment directories found")
    return True


def analyze_results_folder(results_folder: str, output_dir: Optional[str] = None, 
                         save_plots: bool = True) -> Dict[str, Any]:
    """
    Perform comprehensive analysis on experiment results folder.
    
    Args:
        results_folder: Path to folder containing experiment results
        output_dir: Optional custom output directory for analysis results
        save_plots: Whether to save generated plots
        
    Returns:
        Dictionary containing analysis results and file paths
        
    Raises:
        ImportError: If analysis framework modules are not available
        Exception: For analysis errors
    """
    logger.info(f"Starting analysis of results folder: {results_folder}")
    
    # Validate inputs
    validate_results_folder(results_folder)
    
    # Import analysis framework
    try:
        from cat.analysis import ExperimentDataExtractor, ExperimentVisualizer
        # MoE-specific analysis helper
        from cat.analysis.analyze_experiments import analyze_MoE
        logger.info("Successfully imported analysis framework")
    except ImportError as e:
        raise ImportError(
            f"Could not import analysis framework from cat.analysis: {e}\n"
            f"Please ensure you're running from the project root directory."
        )
    
    # Setup output directory
    if output_dir is None:
        output_dir = Path(results_folder) / "analysis_output"
    else:
        output_dir = Path(output_dir)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Analysis output directory: {output_dir}")
    
    # Step 1: Extract experiment data
    logger.info("Step 1: Extracting experiment data...")
    try:
        extractor = ExperimentDataExtractor(results_folder)
        runs = extractor.extract_runs()
        
        if not runs:
            raise ValueError("No experiment runs found for analysis")
        
        logger.info(f"   - Extracted {len(runs)} experiment runs")
        
        # Print experiment summary
        logger.info("   - Experiment Summary:")
        extractor.print_summary()
        
    except Exception as e:
        logger.error(f"Failed to extract experiment data: {e}")
        raise
    
    # Step 2: Create unified dataset
    logger.info("Step 2: Creating unified analysis dataset...")
    try:
        unified_df = extractor.create_unified_dataframe()
        logger.info(f"   - Unified dataset shape: {unified_df.shape}")
        
        # Save unified dataset
        unified_data_path = output_dir / "unified_experiment_data.csv"
        unified_df.to_csv(unified_data_path, index=False)
        logger.info(f"   - Saved unified dataset: {unified_data_path}")
        
    except Exception as e:
        logger.error(f"Failed to create unified dataset: {e}")
        raise
    
    # Step 3: Generate summary statistics and aggregated data
    logger.info("Step 3: Computing summary statistics...")
    multi_header_path = None
    aggregated_path = None
    try:
        summary_stats = extractor.get_summary_statistics()
        logger.info(f"   - Summary statistics computed for {len(summary_stats)} configurations")
        
        # Save summary statistics
        stats_path = output_dir / "summary_statistics.csv"
        summary_stats.to_csv(stats_path)
        logger.info(f"   - Saved summary statistics: {stats_path}")
        
        # Save summary statistics with multi-header format (for compatibility with additional analysis)
        multi_header_path = output_dir / "summary_statistics_multiheader.csv"
        extractor.save_summary_statistics_with_multiheader(str(multi_header_path))
        logger.info(f"   - Saved multi-header summary statistics: {multi_header_path}")
        
        # Save aggregated table
        aggregated_path = output_dir / "aggregated.csv"
        extractor.save_aggregated_table(str(aggregated_path))
        logger.info(f"   - Saved aggregated table: {aggregated_path}")
        
    except Exception as e:
        logger.error(f"Failed to compute summary statistics: {e}")
        raise
    
    # Step 4: Generate visualizations
    logger.info("Step 4: Generating visualizations...")
    
    if save_plots:
        # Use non-interactive matplotlib backend for headless environments
        import matplotlib
        matplotlib.use('Agg')
        logger.info("   - Using non-interactive matplotlib backend")
    
    visualizer = ExperimentVisualizer(extractor, save_dir=str(output_dir))
    
    # Use the comprehensive create_all_plots method to ensure all plots are generated
    logger.info("   - Creating all visualization plots...")
    try:
        visualizer.create_all_plots()
        
        # Count successful plots by checking for generated PNG files
        plot_files = list(Path(output_dir).glob("*.png"))
        successful_plots = len(plot_files)
        
        plot_results = {}
        for plot_file in plot_files:
            plot_name = plot_file.stem  # filename without extension
            plot_results[plot_name] = "SUCCESS"
        
        logger.info(f"   - Generated {successful_plots} visualization plots")
        
    except Exception as e:
        logger.error(f"Failed to generate visualizations: {e}")
        plot_results = {}
        successful_plots = 0
    
    # If emulator / MoE metrics are relevant, run MoE-specific analysis and save into output_dir
    try:
        moe_relevant = False
        # Check unified dataframe for emulator metrics
        if 'mem_bytes_sent_per_step' in unified_df.columns:
            moe_relevant = True
        # Or inspect configs for emulator.mo e block
        if not moe_relevant:
            for run in extractor.runs:
                cfg = getattr(run, 'config_data', None)
                if isinstance(cfg, dict) and 'emulator' in cfg and isinstance(cfg['emulator'], dict) and 'moe' in cfg['emulator']:
                    moe_relevant = True
                    break

        if moe_relevant:
            logger.info("MoE-related data detected - running MoE-specific analysis...")
            analyze_MoE(extractor, unified_df, Path(output_dir))
            logger.info("MoE-specific analysis completed")
        else:
            logger.info("No MoE emulator configuration or metrics detected - skipping MoE-specific analysis")
    except Exception as e:
        logger.error(f"MoE-specific analysis failed: {e}")
        raise
    
    # Step 5: Generate analysis report
    logger.info("Step 5: Generating analysis report...")
    try:
        report_path = generate_analysis_report(
            results_folder=results_folder,
            output_dir=output_dir,
            extractor=extractor,
            unified_df=unified_df,
            summary_stats=summary_stats,
            plot_results=plot_results
        )
        logger.info(f"   - Analysis report generated: {report_path}")
    except Exception as e:
        logger.error(f"Failed to generate analysis report: {e}")
        report_path = None
    
    # Final results summary
    results = {
        'results_folder': results_folder,
        'output_directory': str(output_dir),
        'experiment_count': len(runs),
        'unified_data_path': str(unified_data_path),
        'summary_stats_path': str(stats_path),
        'summary_stats_multiheader_path': str(multi_header_path) if multi_header_path else None,
        'aggregated_table_path': str(aggregated_path) if aggregated_path else None,
        'plot_results': plot_results,
        'successful_plots': successful_plots,
        'total_plots': successful_plots,  # Since we're using create_all_plots(), total = successful
        'report_path': report_path,
        'extractor': extractor,
        'unified_df': unified_df,
        'summary_stats': summary_stats
    }
    
    return results


def generate_analysis_report(results_folder: str, output_dir: Path, 
                           extractor: Any, unified_df: Any, summary_stats: Any,
                           plot_results: Dict[str, str]) -> str:
    """
    Generate comprehensive markdown analysis report.
    
    Args:
        results_folder: Original results folder path
        output_dir: Output directory for report
        extractor: ExperimentDataExtractor instance
        unified_df: Unified experiment dataframe
        summary_stats: Summary statistics dataframe
        plot_results: Dictionary of plot generation results
        
    Returns:
        Path to generated report file
    """
    from datetime import datetime
    
    report_path = output_dir / "analysis_report.md"
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# Experiment Results Analysis Report\n\n")
        f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"**Results Folder:** `{results_folder}`\n")
        f.write(f"**Output Directory:** `{output_dir}`\n\n")
        
        # Executive Summary
        f.write("## Executive Summary\n\n")
        f.write(f"- **Total Experiments:** {len(extractor.runs)}\n")
        f.write(f"- **Dataset Records:** {len(unified_df)} epoch-level records\n")
        f.write(f"- **Configurations:** {len(summary_stats)} unique optimizer configurations\n")
        
        # Count successful plots
        successful_plots = sum(1 for result in plot_results.values() if result == "SUCCESS")
        f.write(f"- **Visualizations Created:** {successful_plots}/{len(plot_results)}\n\n")
        
        # Optimizer breakdown
        f.write("## Experiment Overview\n\n")
        opt_counts = {}
        for run in extractor.runs:
            opt_counts[run.optimizer_type] = opt_counts.get(run.optimizer_type, 0) + 1
        
        f.write("### Optimizer Distribution\n\n")
        for opt, count in opt_counts.items():
            f.write(f"- **{opt}**: {count} runs\n")
        f.write("\n")
        
        # Performance Summary
        if not summary_stats.empty:
            f.write("## Performance Summary\n\n")
            f.write("### Top Performing Configurations\n\n")
            f.write("(By final validation accuracy)\n\n")
            
            best_configs = summary_stats.sort_values(('val_acc', 'mean'), ascending=False).head(5)
            f.write("| Rank | Optimizer | LR | r_max | a_t_pct | T0_input | Val Acc (mean ± std) |\n")
            f.write("|------|-----------|----|----|---------|----------|----------------------|\n")
            
            for idx, (config, row) in enumerate(best_configs.iterrows(), 1):
                opt_type = config[0] if len(config) > 0 else "Unknown"
                lr = config[1] if len(config) > 1 else "N/A"
                r_max = config[2] if len(config) > 2 else "N/A"
                a_t_pct = config[3] if len(config) > 3 else "N/A"
                t0_input = config[4] if len(config) > 4 else "N/A"
                
                val_acc_mean = row[('val_acc', 'mean')]
                val_acc_std = row[('val_acc', 'std')]
                
                f.write(f"| {idx} | {opt_type} | {lr} | {r_max} | {a_t_pct} | {t0_input} | {val_acc_mean:.4f} ± {val_acc_std:.4f} |\n")
            
            f.write("\n")
        
        # Visualization Results
        f.write("## Analysis Results\n\n")
        f.write("### Visualizations (per README.md specification)\n\n")
        visualization_descriptions = {
            "tiles_epochs": "Tiles of LR and a_t (EPOCHS) - Validation accuracy vs epochs, grouped by lr&a_t",
            "tiles_flops": "Tiles of LR and a_t (FLOPS) - Validation accuracy vs computational cost",
            "tiles_time": "Tiles of LR and a_t (Time) - Validation accuracy vs wall-clock time",
            "val_acc_per_flop": "Val Acc Per FLOP - Efficiency analysis by optimizer type",
            "best_convergence": "Best Convergence - Comparison of best CAT vs baselines",
            "memory_usage": "Average Memory Usage - Memory breakdown by optimizer type",
            "standard_flops_vs_accuracy": "Standard FLOPs vs Accuracy - FLOP efficiency scatter plot",
            "flop_budget_analysis": "FLOP Budget Analysis - Scatter plot analysis",
            "flop_budget_scatter_and_boxplot": "FLOP Budget Scatter & Boxplot - Epochs vs FLOPs to 70% accuracy",
            "efficiency_boxplot": "Efficiency Boxplot - Validation accuracy per FLOP distribution"
        }
        
        for plot_key, result in plot_results.items():
            status = "SUCCESS" if result == "SUCCESS" else f"FAILED ({result})"
            description = visualization_descriptions.get(plot_key, plot_key.replace('_', ' ').title())
            f.write(f"- **{description}**: {status}\n")
        f.write("\n")
        
        # Generated Files
        f.write("### Generated Files\n\n")
        f.write("#### Data Files\n")
        f.write("- `unified_experiment_data.csv`: Complete epoch-level dataset with all metrics\n")
        f.write("- `summary_statistics.csv`: Summary statistics by configuration\n")
        f.write("- `summary_statistics_multiheader.csv`: Summary statistics with multi-header format for compatibility\n")
        f.write("- `aggregated.csv`: Aggregated pivot table format matching additional_analysis.py expectations\n\n")
        
        f.write("#### Visualizations\n")
        for plot_file in output_dir.glob("*.png"):
            f.write(f"- `{plot_file.name}`: Plot image\n")
        f.write("\n")
        
        # Usage Instructions  
        f.write("## Re-running Analysis\n\n")
        f.write("### Using This Script\n")
        f.write("```bash\n")
        f.write(f"# Edit RESULTS_FOLDER variable in analyse_results_folder.py\n")
        f.write(f"python analyse_results_folder.py\n")
        f.write("```\n\n")
        
        f.write("### Using Analysis Framework Directly\n")
        f.write("```python\n")
        f.write("from cat.analysis import ExperimentDataExtractor, ExperimentVisualizer\n\n")
        f.write(f"extractor = ExperimentDataExtractor('{results_folder}')\n")
        f.write("runs = extractor.extract_runs()\n")
        f.write("visualizer = ExperimentVisualizer(extractor)\n")
        f.write("# Generate specific plots or all plots\n")
        f.write("```\n\n")
    
    return str(report_path)


def main() -> None:
    """
    Main execution function with command-line argument support.
    
    Raises:
        SystemExit: If analysis fails or invalid arguments provided
    """
    parser = argparse.ArgumentParser(
        description="Analyze experiment results folder and generate comprehensive visualizations",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python analyse_results_folder.py                    # Use RESULTS_FOLDER variable
    python analyse_results_folder.py --folder path/to/results  # Specify folder
    python analyse_results_folder.py --output custom_output/   # Custom output directory
        """
    )
    
    # Determine results folder
    results_folder = RESULTS_FOLDER
    
    if not results_folder:
        logger.error("No results folder specified. Set RESULTS_FOLDER variable or use --folder argument.")
        sys.exit(1)
    
    # Print configuration
    logger.info("STANDALONE RESULTS FOLDER ANALYSIS")
    logger.info(f"Results folder: {results_folder}")
    
    try:
        # Run analysis
        results = analyze_results_folder(
            results_folder=results_folder,
            output_dir=Path(results_folder) / "analysis_output",
            save_plots=True
        )
        
        # Print final summary
        logger.info("\n" + "=" * 80)
        logger.info("ANALYSIS COMPLETED SUCCESSFULLY!")
        logger.info("=" * 80)
        logger.info(f"Experiments analyzed: {results['experiment_count']}")
        logger.info(f"Plots generated: {results['successful_plots']}/{results['total_plots']}")
        logger.info(f"Output directory: {results['output_directory']}")
        logger.info(f"Analysis report: {results['report_path']}")
        logger.info("=" * 80)
        logger.info("=" * 80)
        
        # List generated files
        output_path = Path(results['output_directory'])
        generated_files = list(output_path.glob("*"))
        
        if generated_files:
            logger.info(f"\nGenerated {len(generated_files)} files:")
            for file_path in sorted(generated_files):
                logger.info(f"   - {file_path.name}")
        
    except Exception as e:
        logger.error(f"Analysis failed: {e}")
        import traceback
        logger.error(f"Traceback:\n{traceback.format_exc()}")
        sys.exit(1)


if __name__ == "__main__":
    main()