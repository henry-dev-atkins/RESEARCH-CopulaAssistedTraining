"""
Main Analysis Script for CopulaAssistedTraining Experiments

This script provides a complete analysis pipeline for CAT experiments:
1. Extracts experiment runs from folders
2. Creates epoch-level aggregated tables
3. Generates all visualization plots as specified in README.md
4. Provides comprehensive analysis results

Usage:
    python analyze_experiments.py [folder_path] [--save-plots] [--plot-dir output_dir]
    
Example:
    python analyze_experiments.py tmp/iris_experiments/Iris --save-plots --plot-dir analysis_results
"""

import sys
from pathlib import Path

# Add the project root directory to the Python path
project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

import argparse
from typing import Optional

from .analysis_framework import ExperimentDataExtractor
from .visualization import ExperimentVisualizer
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np


def analyze_experiments(
    folder_path: str,
    save_plots: bool = False,
    plot_dir: Optional[str] = None,
    show_plots: bool = True
) -> None:
    """
    Run complete analysis pipeline on experiment folder.
    
    Args:
        folder_path: Path to folder containing experiment runs
        save_plots: Whether to save plots to disk
        plot_dir: Directory to save plots (if save_plots=True)
        show_plots: Whether to display plots interactively
    """
    
    print("=== CAT Experiment Analysis Pipeline ===")
    print(f"Analyzing experiments from: {folder_path}")
    
    # Step 1: Extract experiment runs
    print("\n1. Extracting experiment runs...")
    try:
        extractor = ExperimentDataExtractor(folder_path)
        runs = extractor.extract_runs()
        
        if not runs:
            print("ERROR: No experiment runs found!")
            print("Please check that the folder contains subfolders with config.json and log.csv files.")
            return
        
    except Exception as e:
        print(f"ERROR: Failed to extract experiment runs: {e}")
        return
    
    # Step 2: Print summary
    print("\n2. Experiment Summary:")
    extractor.print_summary()
    
    # Step 3: Create unified dataframe and statistics
    print("\n3. Creating unified analysis table...")
    try:
        unified_df = extractor.create_unified_dataframe()
        print(f"   - Unified table shape: {unified_df.shape}")
        print(f"   - Total epochs analyzed: {unified_df['epoch'].nunique()}")
        print(f"   - Optimizers: {', '.join(unified_df['optimizer_type'].unique())}")
        
        # Save unified dataframe
        if plot_dir:
            output_path = Path(plot_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            csv_path = output_path / "unified_analysis_data.csv"
            unified_df.to_csv(csv_path, index=False)
            print(f"   - Saved unified data to: {csv_path}")
        
    except Exception as e:
        print(f"ERROR: Failed to create unified dataframe: {e}")
        return
    
    # Step 4: Generate summary statistics
    print("\n4. Computing summary statistics...")
    # Compute summary statistics (optional) - ensure variable always defined
    summary_stats = None
    try:
        summary_stats = extractor.get_summary_statistics()
        print("   - Final validation accuracies by configuration:")
        print(summary_stats['val_acc']['mean'].round(4))

        if plot_dir:
            output_path = Path(plot_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            # Save traditional summary statistics
            stats_path = output_path / "summary_statistics.csv"
            summary_stats.to_csv(stats_path)
            print(f"   - Saved summary statistics to: {stats_path}")
            
            # Save summary statistics with multi-header format (for compatibility with additional analysis)
            multi_header_path = output_path / "summary_statistics_multiheader.csv"
            extractor.save_summary_statistics_with_multiheader(str(multi_header_path))
            
            # Save aggregated table
            aggregated_path = output_path / "aggregated.csv"
            extractor.save_aggregated_table(str(aggregated_path))

    except Exception as e:
        print(f"WARNING: Failed to compute summary statistics: {e}")
    
    # Step 5: Generate visualizations
    if show_plots or save_plots:
        print("\n5. Generating visualizations...")
        try:
            save_dir = plot_dir if save_plots else None
            visualizer = ExperimentVisualizer(extractor, save_dir)
            
            # Create all plots as specified in README.md
            print("   - Creating tiles plots (epochs, FLOPs, time)...")
            visualizer.plot_tiles_epochs()
            visualizer.plot_tiles_flops() 
            visualizer.plot_tiles_time()
            
            print("   - Creating efficiency analysis...")
            visualizer.plot_val_acc_per_flop()
            
            print("   - Creating convergence comparison...")
            visualizer.plot_best_convergence()
            
            print("   - Creating memory usage analysis...")
            visualizer.plot_average_memory_usage()
            
            print("   - Creating additional analysis plots...")
            visualizer.plot_standard_flops_vs_accuracy()
            visualizer.plot_flop_budget_analysis()
            visualizer.plot_flop_budget_scatter_and_boxplot()
            visualizer.plot_efficiency_boxplot()

            # If emulator metrics and MoE runs exist, run MoE-specific analysis
            if 'mem_bytes_sent_per_step' in unified_df.columns:
                print("   - Creating MoE-specific analysis...")
                analyze_MoE(extractor, unified_df, Path(plot_dir) if save_plots and plot_dir else None)
            
            if save_plots:
                print(f"   - All plots saved to: {plot_dir}")
            
        except Exception as e:
            print(f"ERROR: Failed to generate visualizations: {e}")
            import traceback
            traceback.print_exc()
            return
    
    print("\nAnalysis complete!")
    
    # Step 6: Generate analysis report
    if plot_dir:
        generate_analysis_report(extractor, summary_stats, Path(plot_dir))


def generate_analysis_report(
    extractor: ExperimentDataExtractor, 
    summary_stats, 
    output_dir: Path
) -> None:
    """Generate a text report summarizing the analysis results."""
    
    report_path = output_dir / "analysis_report.txt"
    
    with open(report_path, 'w') as f:
        f.write("CAT Experiment Analysis Report\n")
        f.write("=" * 50 + "\n\n")
        
        # Basic statistics
        f.write(f"Total runs analyzed: {len(extractor.runs)}\n")
        f.write(f"Datasets: {set(run.dataset for run in extractor.runs)}\n")
        f.write(f"Models: {set(run.model_architecture for run in extractor.runs)}\n\n")
        
        # Optimizer breakdown
        opt_counts = {}
        for run in extractor.runs:
            opt_counts[run.optimizer_type] = opt_counts.get(run.optimizer_type, 0) + 1
        
        f.write("Optimizer Distribution:\n")
        for opt, count in opt_counts.items():
            f.write(f"  {opt}: {count} runs\n")
        f.write("\n")
        
        # Best configurations (if summary statistics computed)
        if summary_stats is not None and not summary_stats.empty:
            f.write("Top Performing Configurations (by final val_acc):\n")
            best_configs = summary_stats.sort_values(('val_acc', 'mean'), ascending=False).head(5)
            for idx, (config, row) in enumerate(best_configs.iterrows(), 1):
                val_acc_mean = row[('val_acc', 'mean')]
                val_acc_std = row[('val_acc', 'std')]
                f.write(f"  {idx}. {config}: {val_acc_mean:.4f} ± {val_acc_std:.4f}\n")
        else:
            f.write("Summary statistics were not available or could not be computed.\n")
        
        f.write(f"\nDetailed statistics saved to: summary_statistics.csv\n")
        f.write(f"Raw data saved to: unified_analysis_data.csv\n")
        f.write(f"Visualizations saved to: *.png files\n")
    
    print(f"   - Analysis report saved to: {report_path}")


def analyze_MoE(
    extractor: ExperimentDataExtractor,
    unified_df: pd.DataFrame,
    plot_dir: Optional[Path] = None
) -> None:
    """
    MoE-specific analysis derived from README theory.

    This function computes the theoretical per-expert payload ratio
    (approx a_t + r/d_e) when sufficient metadata is available and
    compares it to the measured bytes sent per step from emulator metrics.

    It writes a CSV summary to the plot_dir (if provided) and creates a
    diagnostic scatter plot comparing theoretical vs measured payloads.

    Args:
        extractor: ExperimentDataExtractor with loaded runs
        unified_df: Unified dataframe produced by extractor.create_unified_dataframe()
        plot_dir: Optional Path to save the CSV and plot
    """
    print("\n=== MoE-specific Analysis ===")

    # Strict validation
    assert isinstance(unified_df, pd.DataFrame), "unified_df must be a pandas DataFrame"
    if unified_df.empty:
        print("No data available for MoE analysis")
        return

    # Ensure emulator metric exists
    if 'mem_bytes_sent_per_step' not in unified_df.columns:
        print("Emulator mem_bytes_sent_per_step not present; skipping MoE analysis")
        return

    # Gather MoE configuration fields from runs (if available)
    runs = extractor.runs
    rows = []

    for run in runs:
        # Include ALL runs if they have mem_bytes_sent_per_step data, regardless of emulator config
        # The MoE analysis is meaningful for all optimizers to compare communication patterns
        cfg = run.config_data.get('emulator', {}) if run.config_data else {}
        # Support older naming where emulator config stored under 'emulator_config'
        if not cfg:
            cfg = run.config_data.get('emulator_config', {}) if run.config_data else {}

        moe_cfg = cfg.get('moe') if isinstance(cfg, dict) else None

        # Use final epoch aggregated row for measurements
        if not hasattr(run, 'epoch_data') or run.epoch_data.empty:
            continue
        final_row = run.epoch_data.loc[run.epoch_data['epoch'].idxmax()].to_dict()

        # Required fields
        if 'mem_bytes_sent_per_step' not in final_row:
            # Skip if measured metric missing for this run
            continue

        # Extract parameters needed for theoretical payload calculation
        a_t_pct = getattr(run, 'a_t_pct', None)
        r_max = getattr(run, 'r_max', None)
        d = getattr(run, 'd', None)

        # If per-expert parameter count provided in config, use it; otherwise try to infer
        num_experts = None
        d_e = None
        if isinstance(moe_cfg, dict):
            num_experts = moe_cfg.get('num_experts')
        # Check if config_data contains expert partition info
        if run.config_data and 'parameters' in run.config_data:
            params = run.config_data['parameters']
            # Try common keys
            if 'num_experts' in params:
                num_experts = params['num_experts']
            if 'd_e' in params:
                d_e = params['d_e']

        # Infer d_e if possible
        if d_e is None and d is not None and num_experts:
            try:
                d_e = int(d // int(num_experts))
            except Exception:
                d_e = None

        measured_bytes = float(final_row.get('mem_bytes_sent_per_step', 0.0))
        # Normalise measured bytes to elements (assume bytes represent raw bytes) and to per-expert if we can
        per_expert_measured = measured_bytes
        if num_experts:
            per_expert_measured = measured_bytes / float(num_experts)

        # Theoretical payload ratio: a_t + r/d_e (when both a_t and r_max and d_e present)
        theoretical_ratio = None
        theoretical_bytes_per_expert = None
        if a_t_pct is not None and r_max is not None and d_e:
            theoretical_ratio = float(a_t_pct) + float(r_max) / float(d_e)
            # If d_e known, compute theoretical bytes per expert (assume 4 bytes per element unless dtype present)
            dtype_bytes = final_row.get('dtype_bytes', 4)
            if dtype_bytes is None:
                dtype_bytes = 4
            theoretical_bytes_per_expert = theoretical_ratio * float(d_e) * float(dtype_bytes)

        rows.append({
            'folder_name': run.folder_name,
            'optimizer_type': run.optimizer_type,
            'repeat_id': run.repeat_id,
            'learning_rate': getattr(run, 'learning_rate', None),
            'T0_input': getattr(run, 'T0_input', None),
            'a_t_pct': a_t_pct,
            'r_max': r_max,
            'd': d,
            'num_experts': num_experts,
            'd_e': d_e,
            'measured_bytes_total_per_step': measured_bytes,
            'measured_bytes_per_expert_per_step': per_expert_measured,
            'theoretical_ratio_per_expert': theoretical_ratio,
            'theoretical_bytes_per_expert': theoretical_bytes_per_expert
        })

    if not rows:
        print("No MoE-enabled runs with emulator measurements found for analysis.")
        return

    runs_df = pd.DataFrame(rows)
    
    # Group by configuration parameters to calculate mean and std across repeated runs
    grouping_cols = ['optimizer_type', 'learning_rate', 'T0_input', 'a_t_pct', 'r_max', 'd', 'num_experts', 'd_e']
    # Only group by columns that exist in the dataframe
    existing_grouping_cols = [col for col in grouping_cols if col in runs_df.columns]
    
    if not existing_grouping_cols:
        print("No grouping columns available for MoE analysis aggregation.")
        return
    
    # Metrics to aggregate (calculate mean and std)
    metrics_to_aggregate = [
        'measured_bytes_total_per_step', 
        'measured_bytes_per_expert_per_step',
        'theoretical_ratio_per_expert', 
        'theoretical_bytes_per_expert'
    ]
    
    # Filter to only metrics that exist in the data
    available_metrics = [col for col in metrics_to_aggregate if col in runs_df.columns]
    
    if not available_metrics:
        print("No metrics available for MoE analysis aggregation.")
        return
    
    # Calculate means and standard deviations
    agg_funcs = {}
    for metric in available_metrics:
        agg_funcs[metric] = ['mean', 'std']
    
    # Perform groupby aggregation (handle NaN values by using dropna=False)
    summary_stats = runs_df.groupby(existing_grouping_cols, as_index=False, dropna=False).agg(agg_funcs)
    
    # Flatten column names and rename for clarity
    summary_df = pd.DataFrame()
    
    # Add grouping columns to summary
    for col in existing_grouping_cols:
        summary_df[col] = summary_stats[col]
    
    # Add mean columns (keep original names) and std columns (with __std suffix)
    for metric in available_metrics:
        if (metric, 'mean') in summary_stats.columns:
            summary_df[metric] = summary_stats[(metric, 'mean')]
        if (metric, 'std') in summary_stats.columns:
            summary_df[f"{metric}__std"] = summary_stats[(metric, 'std')]
    
    # Add count of runs per configuration
    run_counts = runs_df.groupby(existing_grouping_cols).size().reset_index(name='num_runs')
    summary_df = summary_df.merge(run_counts, on=existing_grouping_cols, how='left')

    # Save CSV summary if requested
    if plot_dir:
        plot_dir.mkdir(parents=True, exist_ok=True)
        csv_path = plot_dir / 'moe_summary.csv'
        summary_df.to_csv(csv_path, index=False)
        print(f"MoE summary CSV written to: {csv_path}")
        print(f"Summary contains {len(summary_df)} configurations aggregated from {len(runs_df)} individual runs")

    # Plot measured vs theoretical bytes per expert where theoretical available
    plot_df = summary_df.dropna(subset=['theoretical_bytes_per_expert'])
    if not plot_df.empty:
        plt.figure(figsize=(8, 6))
        
        # Use error bars if standard deviation data is available
        x_vals = plot_df['theoretical_bytes_per_expert']
        y_vals = plot_df['measured_bytes_per_expert_per_step']
        
        # Check if std columns exist for error bars
        x_err = None
        y_err = None
        if 'theoretical_bytes_per_expert__std' in plot_df.columns:
            x_err = plot_df['theoretical_bytes_per_expert__std'].fillna(0)
        if 'measured_bytes_per_expert_per_step__std' in plot_df.columns:
            y_err = plot_df['measured_bytes_per_expert_per_step__std'].fillna(0)
        
        plt.errorbar(x_vals, y_vals, xerr=x_err, yerr=y_err, 
                    fmt='o', color='tab:blue', alpha=0.8, capsize=3)
        
        plt.xlabel('Theoretical bytes per expert (approx a_t + r/d_e) * d_e * dtype_bytes')
        plt.ylabel('Measured bytes per expert per step (emulator)')
        plt.title('Measured vs Theoretical Per-Expert Payload (MoE)')
        # Add identity line
        maxv = max(plot_df['theoretical_bytes_per_expert'].max(), plot_df['measured_bytes_per_expert_per_step'].max())
        plt.plot([0, maxv], [0, maxv], 'k--', alpha=0.5)
        plt.grid(True, alpha=0.3)
        if plot_dir:
            img_path = plot_dir / 'moe_measured_vs_theoretical.png'
            plt.savefig(img_path, dpi=300, bbox_inches='tight')
            print(f"MoE comparison plot written to: {img_path}")
        plt.show()
    else:
        print("Not enough metadata (d_e/r_max/a_t) available to create measured vs theoretical plot.")

    # Additional MoE-specific plots
    # 1) bytes-per-expert vs a_t (scatter + regression line) with baseline comparisons
    if 'a_t_pct' in summary_df.columns and not summary_df['a_t_pct'].isna().all():
        bp_df = summary_df.dropna(subset=['measured_bytes_per_expert_per_step', 'a_t_pct'])
        
        # Also include baseline optimizers with a_t = 1.0 (they use all parameters)
        baseline_data = []
        
        # Get baseline optimizer data from unified_df for comparison
        baseline_runs = unified_df[unified_df['optimizer_type'].isin(['SGD', 'Adam'])]
        if not baseline_runs.empty:
            # Take final epoch data for baselines
            final_baseline = baseline_runs.loc[baseline_runs.groupby(['folder_name'])['epoch'].idxmax()]
            
            for _, row in final_baseline.iterrows():
                if 'mem_bytes_sent_per_step' in row and not pd.isna(row['mem_bytes_sent_per_step']):
                    # For baselines, a_t_pct = 1.0 (they use all parameters)
                    # Estimate bytes per expert assuming same num_experts as MoE runs
                    measured_bytes = float(row.get('mem_bytes_sent_per_step', 0.0))
                    
                    # Try to get num_experts from any MoE run to normalize baseline
                    if not summary_df.empty and 'num_experts' in summary_df.columns:
                        avg_num_experts = summary_df['num_experts'].dropna().mean()
                        if not pd.isna(avg_num_experts) and avg_num_experts > 0:
                            baseline_bytes_per_expert = measured_bytes / float(avg_num_experts)
                        else:
                            baseline_bytes_per_expert = measured_bytes  # No normalization if no MoE data
                    else:
                        baseline_bytes_per_expert = measured_bytes
                    
                    baseline_data.append({
                        'optimizer_type': row['optimizer_type'],
                        'a_t_pct': 1.0,  # Baselines use all parameters
                        'measured_bytes_per_expert_per_step': baseline_bytes_per_expert
                    })
        
        if not bp_df.empty or baseline_data:
            plt.figure(figsize=(10, 6))
            
            # Plot CAT data
            if not bp_df.empty:
                plt.scatter(bp_df['a_t_pct'], bp_df['measured_bytes_per_expert_per_step'], 
                           c='tab:orange', alpha=0.85, label='CAT', s=60)
                
                # Fit a simple linear regression for CAT data if more than 2 points
                if len(bp_df) > 2:
                    coeffs = np.polyfit(bp_df['a_t_pct'].astype(float), bp_df['measured_bytes_per_expert_per_step'].astype(float), 1)
                    xs = np.linspace(bp_df['a_t_pct'].min(), bp_df['a_t_pct'].max(), 100)
                    plt.plot(xs, np.polyval(coeffs, xs), 'orange', linestyle='--', alpha=0.6, 
                            label=f'CAT fit: y={coeffs[0]:.3g}x+{coeffs[1]:.3g}')
            
            # Plot baseline data with different colors
            if baseline_data:
                baseline_df = pd.DataFrame(baseline_data)
                
                # Plot SGD and Adam separately with different colors and markers
                baseline_colors = {'SGD': 'red', 'Adam': 'blue'}
                baseline_markers = {'SGD': 's', 'Adam': '^'}
                
                for opt_type in ['SGD', 'Adam']:
                    opt_data = baseline_df[baseline_df['optimizer_type'] == opt_type]
                    if not opt_data.empty:
                        plt.scatter(opt_data['a_t_pct'], opt_data['measured_bytes_per_expert_per_step'],
                                   c=baseline_colors[opt_type], alpha=0.85, 
                                   label=f'{opt_type} (a_t=1.0)', s=80, marker=baseline_markers[opt_type])
            
            plt.xlabel('a_t (active fraction)')
            plt.ylabel('Measured bytes per expert per step')
            plt.title('Measured Bytes per Expert vs a_t (CAT vs Baselines)')
            plt.grid(True, alpha=0.3)
            plt.legend()
            
            if plot_dir:
                img_path = plot_dir / 'moe_bytes_per_expert_vs_at.png'
                plt.savefig(img_path, dpi=300, bbox_inches='tight')
                print(f"Enhanced MoE bytes-per-expert vs a_t plot written to: {img_path}")
            plt.show()
        else:
            print('Not enough data to build bytes-per-expert vs a_t plot (missing measured bytes or a_t_pct)')
    else:
        print('Not enough data to build bytes-per-expert vs a_t plot (missing a_t_pct column)')

    # 2) memory per shard (if we recorded mem_peak_bytes and num_experts)
    if 'mem_peak_bytes' in summary_df.columns and not summary_df['mem_peak_bytes'].isna().all() and 'num_experts' in summary_df.columns:
        mem_df = summary_df.dropna(subset=['mem_peak_bytes', 'num_experts'])
        if not mem_df.empty:
            # Compute memory per shard (approx mem_peak_bytes / num_experts)
            mem_df['mem_per_shard_bytes'] = mem_df['mem_peak_bytes'].astype(float) / mem_df['num_experts'].astype(float)
            plt.figure(figsize=(8, 6))
            plt.boxplot(mem_df['mem_per_shard_bytes'].astype(float).values)
            plt.ylabel('Memory per shard (bytes)')
            plt.title('Memory per Expert Shard (boxplot)')
            if plot_dir:
                img_path = plot_dir / 'moe_memory_per_shard.png'
                plt.savefig(img_path, dpi=300, bbox_inches='tight')
                print(f"MoE memory-per-shard plot written to: {img_path}")
            plt.show()
        else:
            print('Not enough data to build memory per shard plot (missing mem_peak_bytes or num_experts)')



def main():
    """Main entry point with command line argument parsing."""
    parser = argparse.ArgumentParser(
        description="Analyze CAT experiment results",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python analyze_experiments.py tmp/iris_experiments/Iris
  python analyze_experiments.py experiments/CIFAR10 --save-plots --plot-dir results
  python analyze_experiments.py tmp/iris_experiments/Iris --save-plots
        """
    )
    
    parser.add_argument(
        'folder_path',
        help='Path to folder containing experiment runs'
    )
    
    parser.add_argument(
        '--save-plots',
        action='store_true',
        help='Save plots to disk instead of just displaying them'
    )
    
    parser.add_argument(
        '--plot-dir',
        default='analysis_results',
        help='Directory to save plots and results (default: analysis_results)'
    )
    
    parser.add_argument(
        '--no-display',
        action='store_true',
        help='Do not display plots interactively (useful for batch processing)'
    )
    
    args = parser.parse_args()
    
    # Validate folder path
    folder_path = Path(args.folder_path)
    if not folder_path.exists():
        print(f"ERROR: Folder does not exist: {args.folder_path}")
        sys.exit(1)
    
    # Run analysis
    analyze_experiments(
        folder_path=str(folder_path),
        save_plots=args.save_plots,
        plot_dir=args.plot_dir if args.save_plots else None,
        show_plots=not args.no_display
    )


if __name__ == "__main__":
    main()

def analyze_emulator_metrics(self, unified_df):
        """
        Analyze emulator-specific metrics such as communication and memory usage.

        Args:
            unified_df: Unified dataframe containing all experiment metrics.
        """
        print("\nAnalyzing Emulator-Specific Metrics...")

        # Communication metrics
        if 'mem_bytes_sent_per_step' in unified_df.columns:
            avg_sent = unified_df['mem_bytes_sent_per_step'].mean()
            print(f"   - Average Bytes Sent Per Step: {avg_sent:.2f}")
        if 'mem_bytes_recv_per_step' in unified_df.columns:
            avg_recv = unified_df['mem_bytes_recv_per_step'].mean()
            print(f"   - Average Bytes Received Per Step: {avg_recv:.2f}")
        if 'comm_messages_per_step' in unified_df.columns:
            avg_msgs = unified_df['comm_messages_per_step'].mean()
            print(f"   - Average Communication Messages Per Step: {avg_msgs:.2f}")

        # Overlap and timing metrics
        if 'comm_overlap_compute_pct' in unified_df.columns:
            avg_overlap = unified_df['comm_overlap_compute_pct'].mean()
            print(f"   - Average Compute/Communication Overlap: {avg_overlap:.2f}%")
        if 'time_wall_clock_communication' in unified_df.columns:
            avg_comm_time = unified_df['time_wall_clock_communication'].mean()
            print(f"   - Average Communication Time Per Step: {avg_comm_time:.2f}s")

        # Add more visualizations if needed
        # Example: Plot communication time vs. steps
        if 'time_wall_clock_communication' in unified_df.columns:
            import matplotlib.pyplot as plt
            plt.figure()
            unified_df['time_wall_clock_communication'].plot(kind='line', title='Communication Time Per Step')
            plt.xlabel('Step')
            plt.ylabel('Time (s)')
            plt.show()