"""
Analysis Framework for CopulaAssistedTraining Experiments

This framework extracts and analyzes experiment runs from folders, parameterizing them
by their run names and processing log.csv and config.json files. It creates aggregated
epoch-level tables and provides comprehensive analysis capabilities as specified in README.md.

Key Features:
- Extracts runs from experiment folders with proper parameterization
- Aggregates step-level logs into epoch-level tables
- Handles both CAT and baseline optimizer experiments
- Provides unified interface for analysis as per README specifications
"""

import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass
import re
import warnings


@dataclass
class ExperimentRun:
    """Represents a single experiment run with its configuration and results."""
    folder_name: str
    folder_path: str
    optimizer_type: str
    epochs: int
    dataset: str
    model_architecture: str
    repeat_id: int
    parameters: Dict[str, Any]
    log_data: pd.DataFrame
    config_data: Dict[str, Any]
    
    # Parsed parameters for easy access
    learning_rate: float
    d: int  # Number of parameters
    
    # CAT-specific parameters (None for baseline optimizers)
    r_max: Optional[int] = None
    a_t_pct: Optional[float] = None
    T0_input: Optional[int] = None


class ExperimentDataExtractor:
    """
    Extracts experiment runs from folder structure and processes their data.
    
    Handles the parameterization based on folder names and aggregates step-level 
    logs into epoch-level tables as specified in the README.
    """
    
    def __init__(self, base_folder: str):
        """
        Initialize the extractor with base folder path.
        
        Args:
            base_folder: Path to folder containing experiment runs
        """
        self.base_folder = Path(base_folder)
        self.runs: List[ExperimentRun] = []
        
        # Define columns that should be summed vs averaged during epoch aggregation
        self.sum_columns = {
            'mem_peak_bytes', 'mem_bytes_sent_per_step', 'mem_bytes_recv_per_step',
            'comm_messages_per_step', 'comm_overlap_compute_pct', 'flops_total',
            'flops_per_step_forward', 'flops_per_step_backward', 'time_wall_clock',
            'time_wall_clock_forward', 'time_wall_clock_backward', 
            'time_wall_clock_optimiser', 'time_wall_clock_communication'
        }
        
        self.average_columns = {
            'cat_update_bytes', 'cat_state_bytes'
        }
        
        # Columns that should take the last value in epoch (training metrics)
        self.last_value_columns = {
            'train_loss', 'train_acc', 'val_acc', 'test_acc', 'val_loss', 'test_loss'
        }
    
    def extract_runs(self) -> List[ExperimentRun]:
        """
        Extract all experiment runs from the base folder.
        
        Returns:
            List of ExperimentRun objects
        """
        if not self.base_folder.exists():
            raise FileNotFoundError(f"Base folder {self.base_folder} does not exist")
        
        self.runs = []
        
        # Find all run folders
        for run_folder in self.base_folder.iterdir():
            if run_folder.is_dir():
                try:
                    run = self._extract_single_run(run_folder)
                    if run:
                        self.runs.append(run)
                except Exception as e:
                    warnings.warn(f"Failed to extract run from {run_folder.name}: {e}")
        
        print(f"Extracted {len(self.runs)} experiment runs from {self.base_folder}")
        return self.runs
    
    def _extract_single_run(self, run_folder: Path) -> Optional[ExperimentRun]:
        """
        Extract a single experiment run from its folder.
        
        Args:
            run_folder: Path to the run folder
            
        Returns:
            ExperimentRun object or None if extraction failed
        """
        config_path = run_folder / "config.json"
        log_path = run_folder / "log.csv"
        
        if not config_path.exists() or not log_path.exists():
            warnings.warn(f"Missing config.json or log.csv in {run_folder.name}")
            return None
        
        # Load config
        with open(config_path, 'r') as f:
            config_data = json.load(f)
        
        # Load and process log data
        try:
            log_data = pd.read_csv(log_path)
            # Aggregate to epoch level
            epoch_data = self._aggregate_to_epoch_level(log_data)
        except Exception as e:
            warnings.warn(f"Failed to load log data from {run_folder.name}: {e}")
            return None
        
        # Parse parameters from folder name and config
        folder_name = run_folder.name
        parameters = config_data.get('parameters', {})
        
        # Extract CAT-specific parameters
        r_max = parameters.get('r_max')
        a_t_pct = parameters.get('a_t_pct')
        T0_input = parameters.get('T0_input')
        
        # Create ExperimentRun object
        run = ExperimentRun(
            folder_name=folder_name,
            folder_path=str(run_folder),
            optimizer_type=config_data['optimizer_type'],
            epochs=config_data['epochs'],
            dataset=config_data['dataset'],
            model_architecture=config_data['model_architecture'],
            repeat_id=config_data['repeat_id'],
            parameters=parameters,
            log_data=log_data,
            config_data=config_data,
            learning_rate=parameters['lr'],
            d=parameters['d'],
            r_max=r_max,
            a_t_pct=a_t_pct,
            T0_input=T0_input
        )
        
        # Add epoch-level data to the run
        run.epoch_data = epoch_data
        
        return run
    
    def _aggregate_to_epoch_level(self, log_data: pd.DataFrame) -> pd.DataFrame:
        """
        Aggregate step-level log data to epoch level as specified in README.
        
        Creates a temporary table with epochs as rows, aggregating the rows 
        since the last epoch according to the aggregation rules.
        
        Args:
            log_data: Step-level log data
            
        Returns:
            Epoch-level aggregated data
        """
        if log_data.empty:
            return pd.DataFrame()
        
        # Group by epoch
        epoch_groups = log_data.groupby('epoch')
        
        aggregated_data = []
        
        for epoch, group in epoch_groups:
            epoch_row = {'epoch': epoch}
            
            # Calculate step count
            epoch_row['steps_in_epoch'] = len(group)
            
            for col in log_data.columns:
                if col == 'epoch':
                    continue
                
                # Skip columns that are all NaN
                if group[col].isna().all():
                    epoch_row[col] = np.nan
                    continue
                
                # Apply aggregation rules based on column type
                if col in self.sum_columns:
                    # Sum over steps (e.g., memory, FLOPs, timing)
                    epoch_row[col] = group[col].sum()
                elif col in self.average_columns:
                    # Average over steps (e.g., CAT memory metrics)
                    epoch_row[col] = group[col].mean()
                elif col in self.last_value_columns:
                    # Take last value (e.g., training metrics)
                    epoch_row[col] = group[col].iloc[-1]
                elif col == 'step':
                    # Maximum step number
                    epoch_row[col] = group[col].max()
                else:
                    # Default: take last value
                    epoch_row[col] = group[col].iloc[-1]
            
            # Calculate cumulative metrics
            if epoch == 0:
                epoch_row['cumulative_flops'] = epoch_row.get('flops_total', 0)
                epoch_row['cumulative_time'] = epoch_row.get('time_wall_clock', 0)
                epoch_row['cumulative_comm_messages'] = epoch_row.get('comm_messages_per_step', 0)
                epoch_row['cumulative_mem_bytes_sent'] = epoch_row.get('mem_bytes_sent_per_step', 0)
                epoch_row['cumulative_mem_bytes_recv'] = epoch_row.get('mem_bytes_recv_per_step', 0)
            else:
                prev_cumulative_flops = aggregated_data[-1].get('cumulative_flops', 0)
                prev_cumulative_time = aggregated_data[-1].get('cumulative_time', 0)
                prev_cumulative_comm = aggregated_data[-1].get('cumulative_comm_messages', 0)
                prev_cumulative_sent = aggregated_data[-1].get('cumulative_mem_bytes_sent', 0)
                prev_cumulative_recv = aggregated_data[-1].get('cumulative_mem_bytes_recv', 0)
                epoch_row['cumulative_flops'] = prev_cumulative_flops + epoch_row.get('flops_total', 0)
                epoch_row['cumulative_time'] = prev_cumulative_time + epoch_row.get('time_wall_clock', 0)
                epoch_row['cumulative_comm_messages'] = prev_cumulative_comm + epoch_row.get('comm_messages_per_step', 0)
                epoch_row['cumulative_mem_bytes_sent'] = prev_cumulative_sent + epoch_row.get('mem_bytes_sent_per_step', 0)
                epoch_row['cumulative_mem_bytes_recv'] = prev_cumulative_recv + epoch_row.get('mem_bytes_recv_per_step', 0)
            
            aggregated_data.append(epoch_row)
        
        return pd.DataFrame(aggregated_data)
    
    def get_runs_by_optimizer(self, optimizer_type: str) -> List[ExperimentRun]:
        """Get all runs for a specific optimizer type."""
        return [run for run in self.runs if run.optimizer_type == optimizer_type]
    
    def get_runs_by_params(self, **kwargs) -> List[ExperimentRun]:
        """Get runs matching specific parameter values."""
        matching_runs = []
        for run in self.runs:
            match = True
            for key, value in kwargs.items():
                if hasattr(run, key) and getattr(run, key) != value:
                    match = False
                    break
                elif key in run.parameters and run.parameters[key] != value:
                    match = False
                    break
            if match:
                matching_runs.append(run)
        return matching_runs
    
    def create_unified_dataframe(self) -> pd.DataFrame:
        """
        Create a unified DataFrame with all runs for analysis.
        
        Returns:
            DataFrame with all runs and their epoch-level data
        """
        all_data = []
        
        for run in self.runs:
            if not hasattr(run, 'epoch_data') or run.epoch_data.empty:
                continue
            
            # Add run metadata to each epoch row
            epoch_df = run.epoch_data.copy()
            epoch_df['folder_name'] = run.folder_name
            epoch_df['optimizer_type'] = run.optimizer_type
            epoch_df['dataset'] = run.dataset
            epoch_df['model_architecture'] = run.model_architecture
            epoch_df['repeat_id'] = run.repeat_id
            epoch_df['learning_rate'] = run.learning_rate
            epoch_df['d'] = run.d
            epoch_df['r_max'] = run.r_max
            epoch_df['a_t_pct'] = run.a_t_pct
            epoch_df['T0_input'] = run.T0_input
            
            all_data.append(epoch_df)
        
        if not all_data:
            return pd.DataFrame()
        
        # Filter out empty dataframes to avoid FutureWarning
        non_empty_data = [df for df in all_data if not df.empty]
        
        if not non_empty_data:
            return pd.DataFrame()
        
        return pd.concat(non_empty_data, ignore_index=True)
    
    def get_summary_statistics(self) -> pd.DataFrame:
        """
        Get summary statistics for all runs, including benchmarks with NaN for CAT-specific parameters.
        Also includes epochs and cumulative FLOPs at validation accuracy percentages (10%, 20%, ..., 90%).
        
        Returns:
            DataFrame with summary statistics per configuration
        """
        if not self.runs:
            return pd.DataFrame()
        
        unified_df = self.create_unified_dataframe()
        
        # Always include CAT-specific grouping columns, they will be NaN for benchmarks
        groupby_cols = ['optimizer_type', 'learning_rate', 'r_max', 'a_t_pct', 'T0_input']
        
        # Ensure the CAT-specific columns exist (they should from create_unified_dataframe)
        # but handle edge case where they might be missing
        for col in ['r_max', 'a_t_pct', 'T0_input']:
            if col not in unified_df.columns:
                unified_df[col] = np.nan
        
        # Get final epoch results for each run
        final_epoch_df = unified_df.loc[unified_df.groupby(['folder_name'])['epoch'].idxmax()]
        
        # Calculate convergence metrics for each run (epochs and FLOPs to reach accuracy percentages)
        convergence_metrics = self._calculate_convergence_metrics(unified_df)
        
        # Merge convergence metrics with final epoch data
        if not convergence_metrics.empty:
            final_epoch_df = final_epoch_df.merge(
                convergence_metrics, 
                on='folder_name', 
                how='left'
            )
        
        # Define aggregation columns for basic metrics
        basic_agg_cols = {
            'val_acc': ['mean', 'std', 'count'],
            'test_acc': ['mean', 'std', 'count'],
            'cumulative_flops': ['mean', 'std'],
            'cumulative_time': ['mean', 'std'],
            'mem_peak_bytes': ['mean', 'std']
        }
        
        # Add convergence metrics to aggregation
        percentages = [10, 20, 30, 40, 50, 60, 70, 80, 90]
        for pct in percentages:
            epoch_col = f'epoch_to_{pct}_%'
            flops_col = f'cumulative_flops_to_{pct}_%'
            if epoch_col in final_epoch_df.columns:
                basic_agg_cols[epoch_col] = ['mean', 'std']
            if flops_col in final_epoch_df.columns:
                basic_agg_cols[flops_col] = ['mean', 'std']
        
        # Calculate summary statistics
        summary_stats = final_epoch_df.groupby(groupby_cols, dropna=False).agg(basic_agg_cols).round(4)
        
        return summary_stats
    
    def save_summary_statistics_with_multiheader(self, output_path: str) -> None:
        """
        Save summary statistics with multi-row headers as expected by additional analysis code.
        
        Args:
            output_path: Path to save the CSV file
        """
        summary_stats = self.get_summary_statistics()
        
        if summary_stats.empty:
            print("No summary statistics to save")
            return
        
        # Create multi-row header structure like in the original data
        # Row 1: Main metric names (val_acc, test_acc, etc.)
        # Row 2: Sub-metric names (mean, std, count)
        # Row 3: Parameter names for first columns
        
        # Build the header rows
        header_row_1 = []
        header_row_2 = []
        
        # First columns are parameters (optimizer_type, learning_rate, r_max, a_t_pct, T0_input)
        param_cols = ['', '', '', '', '']  # Empty for first row
        header_row_1.extend(param_cols)
        header_row_2.extend(param_cols)
        
        # Add metric columns
        for col_level_0, col_level_1 in summary_stats.columns:
            header_row_1.append(col_level_0)
            header_row_2.append(col_level_1)
        
        # Create the parameter header row (row 3)
        header_row_3 = ['optimizer_type', 'learning_rate', 'r_max', 'a_t_pct', 'T0_input']
        header_row_3.extend([''] * len(summary_stats.columns))
        
        # Flatten the multi-index columns for saving
        flattened_cols = []
        for col_level_0, col_level_1 in summary_stats.columns:
            flattened_cols.append(f"{col_level_0}__{col_level_1}")
        
        # Reset index to get parameter columns as regular columns
        summary_flat = summary_stats.reset_index()
        summary_flat.columns = ['optimizer_type', 'learning_rate', 'r_max', 'a_t_pct', 'T0_input'] + flattened_cols
        
        # Write the file with multi-row headers
        with open(output_path, 'w') as f:
            # Write header rows
            f.write(','.join(map(str, header_row_1)) + '\n')
            f.write(','.join(map(str, header_row_2)) + '\n')
            f.write(','.join(map(str, header_row_3)) + '\n')
            
            # Write data
            summary_flat.to_csv(f, index=False, header=False)
        
        print(f"Summary statistics with multi-headers saved to: {output_path}")
    
    def create_aggregated_table(self) -> pd.DataFrame:
        """
        Create aggregated table matching the format from additional_analysis.py.
        
        Returns:
            DataFrame with pivot table format showing val_acc and val_acc_per_GFlop by optimizer and learning rate
        """
        unified_df = self.create_unified_dataframe()
        
        if unified_df.empty:
            return pd.DataFrame()
        
        # Get final epoch data
        final_epoch_df = unified_df.loc[unified_df.groupby(['folder_name'])['epoch'].idxmax()]
        
        # Calculate val_acc_per_GFlop
        if 'cumulative_flops' in final_epoch_df.columns and 'val_acc' in final_epoch_df.columns:
            final_epoch_df['val_acc_per_GFlop'] = final_epoch_df['val_acc'] / (final_epoch_df['cumulative_flops'] * 1e-9)
        else:
            final_epoch_df['val_acc_per_GFlop'] = np.nan
        
        # Fill missing a_t_pct with 1.0 for baseline optimizers
        if 'a_t_pct' in final_epoch_df.columns:
            final_epoch_df['a_t_pct'] = final_epoch_df['a_t_pct'].fillna(1.0)
        else:
            final_epoch_df['a_t_pct'] = 1.0
        
        # Create pivot table
        try:
            pt = final_epoch_df.pivot_table(
                index=['optimizer_type', 'a_t_pct'],
                columns='learning_rate',
                values=['val_acc', 'val_acc_per_GFlop'],
                aggfunc='max'
            )
            
            # Reorganize columns as in additional_analysis.py
            combined = pd.concat([pt['val_acc'], pt['val_acc_per_GFlop']], axis=1, keys=['val_acc', 'val_acc_per_GFlop'])
            combined.columns = combined.columns.swaplevel(0, 1)
            combined = combined.sort_index(axis=1, level=0)
            
            combined.index.names = ['Optimiser', 'a_t']
            combined.columns.names = ['learning_rate', 'metric']
            
            return combined
            
        except Exception as e:
            print(f"Warning: Could not create aggregated table: {e}")
            return pd.DataFrame()
    
    def save_aggregated_table(self, output_path: str) -> None:
        """
        Save the aggregated table to CSV.
        
        Args:
            output_path: Path to save the aggregated CSV file
        """
        aggregated = self.create_aggregated_table()
        
        if aggregated.empty:
            print("No aggregated data to save")
            return
        
        aggregated.to_csv(output_path)
        print(f"Aggregated table saved to: {output_path}")
    
    def _calculate_convergence_metrics(self, unified_df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate epochs and cumulative FLOPs to reach different absolute validation accuracy percentages.
        
        Args:
            unified_df: Unified dataframe with epoch-level data
            
        Returns:
            DataFrame with convergence metrics per run
        """
        if unified_df.empty or 'val_acc' not in unified_df.columns:
            return pd.DataFrame()
        
        convergence_data = []
        percentages = [10, 20, 30, 40, 50, 60, 70, 80, 90]
        
        # Process each run separately
        for folder_name, run_data in unified_df.groupby('folder_name'):
            if run_data.empty:
                continue
            
            # Sort by epoch to ensure proper ordering
            run_data = run_data.sort_values('epoch')
            
            # Get final validation accuracy to calculate percentage thresholds
            final_val_acc = run_data['val_acc'].max()
            
            if pd.isna(final_val_acc) or final_val_acc <= 0:
                # If no valid final accuracy, fill with NaN
                row = {'folder_name': folder_name}
                for pct in percentages:
                    row[f'epoch_to_{pct}_%'] = np.nan
                    row[f'cumulative_flops_to_{pct}_%'] = np.nan
                convergence_data.append(row)
                continue
            
            # Calculate metrics for each percentage
            row = {'folder_name': folder_name}
            
            for pct in percentages:
                # Calculate target accuracy (absolute percentage accuracy)
                target_acc = pct / 100.0
                
                # Find first epoch where validation accuracy reaches target
                reached_epochs = run_data[run_data['val_acc'] >= target_acc]
                
                if reached_epochs.empty:
                    # Target not reached
                    row[f'epoch_to_{pct}_%'] = np.nan
                    row[f'cumulative_flops_to_{pct}_%'] = np.nan
                else:
                    # Get first epoch that reached target
                    first_epoch_row = reached_epochs.iloc[0]
                    row[f'epoch_to_{pct}_%'] = first_epoch_row['epoch']
                    
                    # Get cumulative FLOPs at that epoch
                    if 'cumulative_flops' in first_epoch_row:
                        row[f'cumulative_flops_to_{pct}_%'] = first_epoch_row['cumulative_flops']
                    else:
                        row[f'cumulative_flops_to_{pct}_%'] = np.nan
            
            convergence_data.append(row)
        
        return pd.DataFrame(convergence_data)
    
    def print_summary(self) -> None:
        """Print a summary of extracted runs."""
        if not self.runs:
            print("No runs extracted.")
            return
        
        print(f"\n=== Experiment Runs Summary ===")
        print(f"Total runs: {len(self.runs)}")
        
        # Group by optimizer type
        optimizer_counts = {}
        for run in self.runs:
            optimizer_counts[run.optimizer_type] = optimizer_counts.get(run.optimizer_type, 0) + 1
        
        print(f"\nRuns by optimizer type:")
        for opt_type, count in optimizer_counts.items():
            print(f"  {opt_type}: {count} runs")
        
        # Group by dataset and model
        dataset_model_counts = {}
        for run in self.runs:
            key = f"{run.dataset}_{run.model_architecture}"
            dataset_model_counts[key] = dataset_model_counts.get(key, 0) + 1
        
        print(f"\nRuns by dataset-model combination:")
        for combo, count in dataset_model_counts.items():
            print(f"  {combo}: {count} runs")
        
        # Show parameter ranges for CAT runs
        cat_runs = self.get_runs_by_optimizer('CatOptimiser')
        if cat_runs:
            print(f"\nCAT parameter ranges:")
            lr_values = set(run.learning_rate for run in cat_runs)
            print(f"  Learning rates: {sorted(lr_values)}")
            
            a_t_values = set(run.a_t_pct for run in cat_runs if run.a_t_pct is not None)
            if a_t_values:
                print(f"  a_t_pct values: {sorted(a_t_values)}")
            
            r_max_values = set(run.r_max for run in cat_runs if run.r_max is not None)
            if r_max_values:
                print(f"  r_max values: {sorted(r_max_values)}")
            
            t0_values = set(run.T0_input for run in cat_runs if run.T0_input is not None)
            if t0_values:
                print(f"  T0_input values: {sorted(t0_values)}")


def main():
    """Example usage of the analysis framework."""
    # Example folder path - adjust as needed
    folder_path = "tmp/iris_experiments/Iris"
    
    # Create extractor and extract runs
    extractor = ExperimentDataExtractor(folder_path)
    runs = extractor.extract_runs()
    
    # Print summary
    extractor.print_summary()
    
    # Create unified dataframe
    unified_df = extractor.create_unified_dataframe()
    print(f"\nUnified DataFrame shape: {unified_df.shape}")
    if not unified_df.empty:
        print(f"Columns: {list(unified_df.columns)}")
    
    # Get summary statistics
    summary_stats = extractor.get_summary_statistics()
    print(f"\nSummary Statistics:")
    print(summary_stats)
    
    return extractor, unified_df, summary_stats


if __name__ == "__main__":
    extractor, unified_df, summary_stats = main()