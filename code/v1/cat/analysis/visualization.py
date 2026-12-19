"""
Visualization Module for CopulaAssistedTraining Analysis

Implements all the visualization requirements specified in README.md:
1. Tiles of LR and a_t (EPOCHS)
2. Tiles of LR and a_t (FLOPS) 
3. Tiles of LR and a_t (Time)
4. Val Acc Per FLOP
5. Best Convergence
6. Average Memory Usage

Each visualization follows the exact specifications from the README and includes
strict data validation assertions to ensure no missing datasets.

All methods enforce strict type hinting and comprehensive data validation 
according to the project guidelines.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import warnings
from .analysis_framework import ExperimentDataExtractor, ExperimentRun


class ExperimentVisualizer:
    def plot_tiles_mem_sent_per_worker(self) -> None:
        """
        Tiles of LR and a_t (Mem Sent per Worker when Emulator).
        A tile plot (many smaller plots) grouped by the lr&a_t combo
        - y-axis: val_acc
        - x-axis: mem_bytes_sent_per_worker
        - colour: T_0
        - linestyle: r_max
        """
        all_data = self.unified_df.copy()
        assert not all_data.empty, "No experiment data available for tiles plot (mem_bytes_sent_per_worker)"
        cat_data = all_data[all_data['optimizer_type'] == 'CatOptimiser'].copy()
        assert not cat_data.empty, "No CAT data available for tiles plot (mem_bytes_sent_per_worker)."
        required_columns = ['learning_rate', 'a_t_pct', 'T0_input', 'r_max', 'epoch', 'val_acc', 'mem_bytes_sent_per_worker']
        for col in required_columns:
            assert col in cat_data.columns, f"Required column '{col}' missing from CAT data for tiles plot (mem_bytes_sent_per_worker)"
            assert not cat_data[col].isna().all(), f"Column '{col}' contains only NaN values for CAT data in tiles plot (mem_bytes_sent_per_worker)"
        t0_values = sorted(cat_data['T0_input'].dropna().unique())
        r_max_values = sorted(cat_data['r_max'].dropna().unique())
        unique_lrs = sorted(cat_data['learning_rate'].unique())
        unique_a_t = sorted(cat_data['a_t_pct'].unique())
        cols = len(unique_lrs)
        rows = len(unique_a_t)
        fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 4.5 * rows), squeeze=False)
        axes_flat = axes.flatten()
        colors_cat = sns.color_palette("viridis", len(t0_values))
        t0_color_map = dict(zip(t0_values, colors_cat))
        linestyles = ['-', '--', '-.', ':']
        r_max_style_map = {r_max: linestyles[i % len(linestyles)] for i, r_max in enumerate(r_max_values)}
        for row_idx, a_t in enumerate(unique_a_t):
            for col_idx, lr in enumerate(unique_lrs):
                ax = axes[row_idx, col_idx]
                combo_data = cat_data[(cat_data['learning_rate'] == lr) & (cat_data['a_t_pct'] == a_t)]
                if not combo_data.empty:
                    for t0 in t0_values:
                        for r_max in r_max_values:
                            run_data = combo_data[(combo_data['T0_input'] == t0) & (combo_data['r_max'] == r_max)]
                            if not run_data.empty:
                                stats = run_data.groupby('epoch').agg({'val_acc': ['mean', 'min', 'max'], 'mem_bytes_sent_per_worker': 'mean'})
                                stats.columns = ['_'.join(col).strip() if isinstance(col, tuple) else col for col in stats.columns.values]
                                stats = stats.reset_index()
                                if len(stats) > 0 and (stats['mem_bytes_sent_per_worker_mean'] > 0).any():
                                    ax.fill_between(
                                        stats['mem_bytes_sent_per_worker_mean'],
                                        stats['val_acc_min'],
                                        stats['val_acc_max'],
                                        color=t0_color_map[t0],
                                        alpha=0.12
                                    )
                                    ax.plot(
                                        stats['mem_bytes_sent_per_worker_mean'],
                                        stats['val_acc_mean'],
                                        color=t0_color_map[t0],
                                        linestyle=r_max_style_map[r_max],
                                        label=f'CAT: T0={t0}, r_max={r_max}',
                                        linewidth=1.5,
                                        alpha=0.9
                                    )
                ax.set_title(f'LR={lr}', fontsize=13)
                ax.set_ylabel(f'a_t={a_t}\nValidation Accuracy', fontsize=11)
                ax.set_xlabel('Mem Sent per Worker (bytes)', fontsize=11)
                ax.set_xscale('log')
                ax.grid(True, alpha=0.3)
        for idx in range(rows * cols, len(axes_flat)):
            fig.delaxes(axes_flat[idx])
        handles, labels = axes[0,0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper right', bbox_to_anchor=(0.99, 1.04), ncol=1, fontsize=10, frameon=False)
        plt.subplots_adjust(top=0.88, left=0.08, right=0.98, bottom=0.08, wspace=0.18, hspace=0.25)
        plt.suptitle('CAT: Validation Accuracy vs Mem Sent per Worker\n(Columns: Learning Rate, Rows: a_t)', fontsize=18, y=1.02)
        if self.save_dir:
            plt.savefig(self.save_dir / 'tiles_mem_sent_per_worker.png', dpi=300, bbox_inches='tight')
        plt.show()

    def plot_tiles_mem_recv_per_worker(self) -> None:
        """
        Tiles of LR and a_t (Mem Received per Worker when Emulator).
        """
        all_data = self.unified_df.copy()
        assert not all_data.empty, "No experiment data available for tiles plot (mem_bytes_recv_per_worker)"
        cat_data = all_data[all_data['optimizer_type'] == 'CatOptimiser'].copy()
        assert not cat_data.empty, "No CAT data available for tiles plot (mem_bytes_recv_per_worker)."
        required_columns = ['learning_rate', 'a_t_pct', 'T0_input', 'r_max', 'epoch', 'val_acc', 'mem_bytes_recv_per_worker']
        for col in required_columns:
            assert col in cat_data.columns, f"Required column '{col}' missing from CAT data for tiles plot (mem_bytes_recv_per_worker)"
            assert not cat_data[col].isna().all(), f"Column '{col}' contains only NaN values for CAT data in tiles plot (mem_bytes_recv_per_worker)"
        t0_values = sorted(cat_data['T0_input'].dropna().unique())
        r_max_values = sorted(cat_data['r_max'].dropna().unique())
        unique_lrs = sorted(cat_data['learning_rate'].unique())
        unique_a_t = sorted(cat_data['a_t_pct'].unique())
        cols = len(unique_lrs)
        rows = len(unique_a_t)
        fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 4.5 * rows), squeeze=False)
        axes_flat = axes.flatten()
        colors_cat = sns.color_palette("viridis", len(t0_values))
        t0_color_map = dict(zip(t0_values, colors_cat))
        linestyles = ['-', '--', '-.', ':']
        r_max_style_map = {r_max: linestyles[i % len(linestyles)] for i, r_max in enumerate(r_max_values)}
        for row_idx, a_t in enumerate(unique_a_t):
            for col_idx, lr in enumerate(unique_lrs):
                ax = axes[row_idx, col_idx]
                combo_data = cat_data[(cat_data['learning_rate'] == lr) & (cat_data['a_t_pct'] == a_t)]
                if not combo_data.empty:
                    for t0 in t0_values:
                        for r_max in r_max_values:
                            run_data = combo_data[(combo_data['T0_input'] == t0) & (combo_data['r_max'] == r_max)]
                            if not run_data.empty:
                                stats = run_data.groupby('epoch').agg({'val_acc': ['mean', 'min', 'max'], 'mem_bytes_recv_per_worker': 'mean'})
                                stats.columns = ['_'.join(col).strip() if isinstance(col, tuple) else col for col in stats.columns.values]
                                stats = stats.reset_index()
                                if len(stats) > 0 and (stats['mem_bytes_recv_per_worker_mean'] > 0).any():
                                    ax.fill_between(
                                        stats['mem_bytes_recv_per_worker_mean'],
                                        stats['val_acc_min'],
                                        stats['val_acc_max'],
                                        color=t0_color_map[t0],
                                        alpha=0.12
                                    )
                                    ax.plot(
                                        stats['mem_bytes_recv_per_worker_mean'],
                                        stats['val_acc_mean'],
                                        color=t0_color_map[t0],
                                        linestyle=r_max_style_map[r_max],
                                        label=f'CAT: T0={t0}, r_max={r_max}',
                                        linewidth=1.5,
                                        alpha=0.9
                                    )
                ax.set_title(f'LR={lr}', fontsize=13)
                ax.set_ylabel(f'a_t={a_t}\nValidation Accuracy', fontsize=11)
                ax.set_xlabel('Mem Received per Worker (bytes)', fontsize=11)
                ax.set_xscale('log')
                ax.grid(True, alpha=0.3)
        for idx in range(rows * cols, len(axes_flat)):
            fig.delaxes(axes_flat[idx])
        handles, labels = axes[0,0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper right', bbox_to_anchor=(0.99, 1.04), ncol=1, fontsize=10, frameon=False)
        plt.subplots_adjust(top=0.88, left=0.08, right=0.98, bottom=0.08, wspace=0.18, hspace=0.25)
        plt.suptitle('CAT: Validation Accuracy vs Mem Received per Worker\n(Columns: Learning Rate, Rows: a_t)', fontsize=18, y=1.02)
        if self.save_dir:
            plt.savefig(self.save_dir / 'tiles_mem_recv_per_worker.png', dpi=300, bbox_inches='tight')
        plt.show()

    def plot_tiles_cumulative_comm_messages(self) -> None:
        """
        Tiles of LR and a_t (Cumulative Node Communication).
        A tile plot (many smaller plots) grouped by the lr&a_t combo
        - y-axis: val_acc
        - x-axis: cumulative_comm_messages (cumulative communication messages)
        - colour: T_0 (for CAT), optimizer type (for baselines)
        - linestyle: r_max (for CAT), solid (for baselines)
        Shows CAT variants compared against baseline optimizers (SGD, Adam)
        """
        # Get all experiment data
        all_data = self.unified_df.copy()
        assert not all_data.empty, "No experiment data available for tiles plot (cumulative comm messages)"
        
        # Separate CAT and baseline data
        cat_data = all_data[all_data['optimizer_type'] == 'CatOptimiser'].copy()
        baseline_data = all_data[all_data['optimizer_type'].isin(['SGD', 'Adam'])].copy()
        
        # Validate we have CAT data
        assert not cat_data.empty, "No CAT data available for tiles plot (cumulative comm messages). Cannot create visualization without CatOptimiser experiments."
        
        # Validate required columns are present
        required_columns = ['learning_rate', 'epoch', 'val_acc', 'cumulative_comm_messages', 'optimizer_type']
        for col in required_columns:
            assert col in all_data.columns, f"Required column '{col}' missing from experiment data for tiles plot (cumulative comm messages)"
            assert not all_data[col].isna().all(), f"Column '{col}' contains only NaN values for experiment data in tiles plot (cumulative comm messages)"
        
        # Validate cumulative comm messages have positive values
        assert (all_data['cumulative_comm_messages'] > 0).any(), "No positive cumulative_comm_messages values found in experiment data for tiles plot (cumulative comm messages)"
        
        # For CAT data, validate CAT-specific columns
        cat_required_columns = ['learning_rate', 'a_t_pct', 'T0_input', 'r_max', 'epoch', 'val_acc', 'cumulative_comm_messages']
        for col in cat_required_columns:
            assert col in cat_data.columns, f"Required column '{col}' missing from CAT data for tiles plot (cumulative comm messages)"
            assert not cat_data[col].isna().all(), f"Column '{col}' contains only NaN values for CAT data in tiles plot (cumulative comm messages)"
        
        # Validate that we have actual parameter combinations to plot
        lr_at_combos = cat_data[['learning_rate', 'a_t_pct']].drop_duplicates()
        assert len(lr_at_combos) > 0, "No unique learning_rate and a_t_pct combinations found for CAT data in tiles plot (cumulative comm messages)"
        
        # Validate T0_input and r_max have valid values for CAT
        t0_values = cat_data['T0_input'].dropna().unique()
        r_max_values = cat_data['r_max'].dropna().unique()
        assert len(t0_values) > 0, "No valid T0_input values found for CAT data in tiles plot (cumulative comm messages)"
        assert len(r_max_values) > 0, "No valid r_max values found for CAT data in tiles plot (cumulative comm messages)"
        
        # Get unique learning rates and a_t_pct values for structured grid
        unique_lrs = sorted(cat_data['learning_rate'].unique())
        unique_a_t = sorted(cat_data['a_t_pct'].unique())
        
        # Create structured grid: columns = learning rates, rows = a_t_pct
        cols = len(unique_lrs)
        rows = len(unique_a_t)
        
        fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 4.5 * rows), squeeze=False)
        axes_flat = axes.flatten()
        
        # Define color and linestyle mappings
        # For CAT data
        t0_values = sorted(t0_values)
        colors_cat = sns.color_palette("viridis", len(t0_values))
        t0_color_map = dict(zip(t0_values, colors_cat))
        
        # Define colors for baseline optimizers
        baseline_colors = {'SGD': 'red', 'Adam': '#7fa7e6'}  # Adam: paler blue
        
        r_max_values = sorted(r_max_values)
        linestyles = ['-', '--', '-.', ':']
        # Create cycling linestyle map to handle more r_max values than available linestyles
        r_max_style_map = {}
        for i, r_max in enumerate(r_max_values):
            r_max_style_map[r_max] = linestyles[i % len(linestyles)]
        
        for row_idx, a_t in enumerate(unique_a_t):
            for col_idx, lr in enumerate(unique_lrs):
                ax = axes[row_idx, col_idx]
                
                # Plot baseline optimizers first (for this learning rate)
                if not baseline_data.empty:
                    lr_baseline_data = baseline_data[baseline_data['learning_rate'] == lr]
                    for opt_type in ['SGD', 'Adam']:
                        opt_data = lr_baseline_data[lr_baseline_data['optimizer_type'] == opt_type]
                        if not opt_data.empty:
                            # Compute per-epoch stats across repeats for baselines
                            stats = opt_data.groupby('epoch').agg({
                                'val_acc': ['mean', 'min', 'max'],
                                'cumulative_comm_messages': 'mean'
                            })
                            stats.columns = ['_'.join(col).strip() if isinstance(col, tuple) else col for col in stats.columns.values]
                            stats = stats.reset_index()
                            
                            if len(stats) > 0 and (stats['cumulative_comm_messages_mean'] > 0).any():
                                ax.fill_between(
                                    stats['cumulative_comm_messages_mean'],
                                    stats['val_acc_min'],
                                    stats['val_acc_max'],
                                    color=baseline_colors[opt_type],
                                    alpha=0.12
                                )
                                ax.plot(
                                    stats['cumulative_comm_messages_mean'],
                                    stats['val_acc_mean'],
                                    color=baseline_colors[opt_type],
                                    linestyle='-',
                                    label=f'{opt_type} (baseline)',
                                    linewidth=2.2 if opt_type == 'Adam' else 3,
                                    alpha=0.9 if opt_type == 'Adam' else 1.0
                                )
                
                # Plot CAT variants for this lr-a_t combination
                combo_data = cat_data[(cat_data['learning_rate'] == lr) & (cat_data['a_t_pct'] == a_t)]
                if not combo_data.empty:
                    for t0 in t0_values:
                        for r_max in r_max_values:
                            run_data = combo_data[(combo_data['T0_input'] == t0) & (combo_data['r_max'] == r_max)]
                            if not run_data.empty:
                                # Compute per-epoch stats across repeats for CAT variants
                                stats = run_data.groupby('epoch').agg({
                                    'val_acc': ['mean', 'min', 'max'],
                                    'cumulative_comm_messages': 'mean'
                                })
                                stats.columns = ['_'.join(col).strip() if isinstance(col, tuple) else col for col in stats.columns.values]
                                stats = stats.reset_index()
                                
                                if len(stats) > 0 and (stats['cumulative_comm_messages_mean'] > 0).any():
                                    ax.fill_between(
                                        stats['cumulative_comm_messages_mean'],
                                        stats['val_acc_min'],
                                        stats['val_acc_max'],
                                        color=t0_color_map[t0],
                                        alpha=0.12
                                    )
                                    ax.plot(
                                        stats['cumulative_comm_messages_mean'],
                                        stats['val_acc_mean'],
                                        color=t0_color_map[t0],
                                        linestyle=r_max_style_map[r_max],
                                        label=f'CAT: T0={t0}, r_max={r_max}',
                                        linewidth=1.5,
                                        alpha=0.9
                                    )
                
                ax.set_title(f'LR={lr}', fontsize=13)
                ax.set_ylabel(f'a_t={a_t}\nValidation Accuracy', fontsize=11)
                ax.set_xlabel('Cumulative Communication Messages', fontsize=11)
                ax.set_xscale('log')
                ax.grid(True, alpha=0.3)
        
        # Hide empty subplots (should not be needed, but for safety)
        for idx in range(rows * cols, len(axes_flat)):
            fig.delaxes(axes_flat[idx])
        
        # Place legend above all plots
        handles, labels = axes[0,0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper right', bbox_to_anchor=(0.99, 1.04), ncol=1, fontsize=10, frameon=False)
        
        plt.subplots_adjust(top=0.88, left=0.08, right=0.98, bottom=0.08, wspace=0.18, hspace=0.25)
        plt.suptitle('CAT vs Baseline: Validation Accuracy vs Cumulative Communication Messages\n(Columns: Learning Rate, Rows: a_t)', fontsize=18, y=1.02)
        
        if self.save_dir:
            plt.savefig(self.save_dir / 'tiles_cumulative_comm_messages.png', dpi=300, bbox_inches='tight')
        plt.show()

    def plot_tiles_cumulative_mem_bytes_sent(self) -> None:
        """
        Tiles of LR and a_t (Cumulative Node Memory).
        A tile plot (many smaller plots) grouped by the lr&a_t combo
        - y-axis: val_acc
        - x-axis: cumulative_mem_bytes_sent (cumulative memory bytes sent)
        - colour: T_0 (for CAT), optimizer type (for baselines)
        - linestyle: r_max (for CAT), solid (for baselines)
        Shows CAT variants compared against baseline optimizers (SGD, Adam)
        """
        # Get all experiment data
        all_data = self.unified_df.copy()
        assert not all_data.empty, "No experiment data available for tiles plot (cumulative mem bytes sent)"
        
        # Separate CAT and baseline data
        cat_data = all_data[all_data['optimizer_type'] == 'CatOptimiser'].copy()
        baseline_data = all_data[all_data['optimizer_type'].isin(['SGD', 'Adam'])].copy()
        
        # Validate we have CAT data
        assert not cat_data.empty, "No CAT data available for tiles plot (cumulative mem bytes sent). Cannot create visualization without CatOptimiser experiments."
        
        # Validate required columns are present
        required_columns = ['learning_rate', 'epoch', 'val_acc', 'cumulative_mem_bytes_sent', 'optimizer_type']
        for col in required_columns:
            assert col in all_data.columns, f"Required column '{col}' missing from experiment data for tiles plot (cumulative mem bytes sent)"
            assert not all_data[col].isna().all(), f"Column '{col}' contains only NaN values for experiment data in tiles plot (cumulative mem bytes sent)"
        
        # Validate cumulative mem bytes sent have positive values
        assert (all_data['cumulative_mem_bytes_sent'] > 0).any(), "No positive cumulative_mem_bytes_sent values found in experiment data for tiles plot (cumulative mem bytes sent)"
        
        # For CAT data, validate CAT-specific columns
        cat_required_columns = ['learning_rate', 'a_t_pct', 'T0_input', 'r_max', 'epoch', 'val_acc', 'cumulative_mem_bytes_sent']
        for col in cat_required_columns:
            assert col in cat_data.columns, f"Required column '{col}' missing from CAT data for tiles plot (cumulative mem bytes sent)"
            assert not cat_data[col].isna().all(), f"Column '{col}' contains only NaN values for CAT data in tiles plot (cumulative mem bytes sent)"
        
        # Validate that we have actual parameter combinations to plot
        lr_at_combos = cat_data[['learning_rate', 'a_t_pct']].drop_duplicates()
        assert len(lr_at_combos) > 0, "No unique learning_rate and a_t_pct combinations found for CAT data in tiles plot (cumulative mem bytes sent)"
        
        # Validate T0_input and r_max have valid values for CAT
        t0_values = cat_data['T0_input'].dropna().unique()
        r_max_values = cat_data['r_max'].dropna().unique()
        assert len(t0_values) > 0, "No valid T0_input values found for CAT data in tiles plot (cumulative mem bytes sent)"
        assert len(r_max_values) > 0, "No valid r_max values found for CAT data in tiles plot (cumulative mem bytes sent)"
        
        # Get unique learning rates and a_t_pct values for structured grid
        unique_lrs = sorted(cat_data['learning_rate'].unique())
        unique_a_t = sorted(cat_data['a_t_pct'].unique())
        
        # Create structured grid: columns = learning rates, rows = a_t_pct
        cols = len(unique_lrs)
        rows = len(unique_a_t)
        
        fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 4.5 * rows), squeeze=False)
        axes_flat = axes.flatten()
        
        # Define color and linestyle mappings
        # For CAT data
        t0_values = sorted(t0_values)
        colors_cat = sns.color_palette("viridis", len(t0_values))
        t0_color_map = dict(zip(t0_values, colors_cat))
        
        # Define colors for baseline optimizers
        baseline_colors = {'SGD': 'red', 'Adam': '#7fa7e6'}  # Adam: paler blue
        
        r_max_values = sorted(r_max_values)
        linestyles = ['-', '--', '-.', ':']
        # Create cycling linestyle map to handle more r_max values than available linestyles
        r_max_style_map = {}
        for i, r_max in enumerate(r_max_values):
            r_max_style_map[r_max] = linestyles[i % len(linestyles)]
        
        for row_idx, a_t in enumerate(unique_a_t):
            for col_idx, lr in enumerate(unique_lrs):
                ax = axes[row_idx, col_idx]
                
                # Plot baseline optimizers first (for this learning rate)
                if not baseline_data.empty:
                    lr_baseline_data = baseline_data[baseline_data['learning_rate'] == lr]
                    for opt_type in ['SGD', 'Adam']:
                        opt_data = lr_baseline_data[lr_baseline_data['optimizer_type'] == opt_type]
                        if not opt_data.empty:
                            # Compute per-epoch stats across repeats for baselines
                            stats = opt_data.groupby('epoch').agg({
                                'val_acc': ['mean', 'min', 'max'],
                                'cumulative_mem_bytes_sent': 'mean'
                            })
                            stats.columns = ['_'.join(col).strip() if isinstance(col, tuple) else col for col in stats.columns.values]
                            stats = stats.reset_index()
                            
                            if len(stats) > 0 and (stats['cumulative_mem_bytes_sent_mean'] > 0).any():
                                ax.fill_between(
                                    stats['cumulative_mem_bytes_sent_mean'],
                                    stats['val_acc_min'],
                                    stats['val_acc_max'],
                                    color=baseline_colors[opt_type],
                                    alpha=0.12
                                )
                                ax.plot(
                                    stats['cumulative_mem_bytes_sent_mean'],
                                    stats['val_acc_mean'],
                                    color=baseline_colors[opt_type],
                                    linestyle='-',
                                    label=f'{opt_type} (baseline)',
                                    linewidth=2.2 if opt_type == 'Adam' else 3,
                                    alpha=0.9 if opt_type == 'Adam' else 1.0
                                )
                
                # Plot CAT variants for this lr-a_t combination
                combo_data = cat_data[(cat_data['learning_rate'] == lr) & (cat_data['a_t_pct'] == a_t)]
                if not combo_data.empty:
                    for t0 in t0_values:
                        for r_max in r_max_values:
                            run_data = combo_data[(combo_data['T0_input'] == t0) & (combo_data['r_max'] == r_max)]
                            if not run_data.empty:
                                # Compute per-epoch stats across repeats for CAT variants
                                stats = run_data.groupby('epoch').agg({
                                    'val_acc': ['mean', 'min', 'max'],
                                    'cumulative_mem_bytes_sent': 'mean'
                                })
                                stats.columns = ['_'.join(col).strip() if isinstance(col, tuple) else col for col in stats.columns.values]
                                stats = stats.reset_index()
                                
                                if len(stats) > 0 and (stats['cumulative_mem_bytes_sent_mean'] > 0).any():
                                    ax.fill_between(
                                        stats['cumulative_mem_bytes_sent_mean'],
                                        stats['val_acc_min'],
                                        stats['val_acc_max'],
                                        color=t0_color_map[t0],
                                        alpha=0.12
                                    )
                                    ax.plot(
                                        stats['cumulative_mem_bytes_sent_mean'],
                                        stats['val_acc_mean'],
                                        color=t0_color_map[t0],
                                        linestyle=r_max_style_map[r_max],
                                        label=f'CAT: T0={t0}, r_max={r_max}',
                                        linewidth=1.5,
                                        alpha=0.9
                                    )
                
                ax.set_title(f'LR={lr}', fontsize=13)
                ax.set_ylabel(f'a_t={a_t}\nValidation Accuracy', fontsize=11)
                ax.set_xlabel('Cumulative Mem Bytes Sent', fontsize=11)
                ax.set_xscale('log')
                ax.grid(True, alpha=0.3)
        
        # Hide empty subplots (should not be needed, but for safety)
        for idx in range(rows * cols, len(axes_flat)):
            fig.delaxes(axes_flat[idx])
        
        # Place legend above all plots
        handles, labels = axes[0,0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper right', bbox_to_anchor=(0.99, 1.04), ncol=1, fontsize=10, frameon=False)
        
        plt.subplots_adjust(top=0.88, left=0.08, right=0.98, bottom=0.08, wspace=0.18, hspace=0.25)
        plt.suptitle('CAT vs Baseline: Validation Accuracy vs Cumulative Mem Bytes Sent\n(Columns: Learning Rate, Rows: a_t)', fontsize=18, y=1.02)
        
        if self.save_dir:
            plt.savefig(self.save_dir / 'tiles_cumulative_mem_bytes_sent.png', dpi=300, bbox_inches='tight')
        plt.show()

    def plot_tiles_comm_messages_per_worker(self) -> None:
        """
        Tiles of LR and a_t (Comm Messages per Worker when Emulator).
        """
        all_data = self.unified_df.copy()
        assert not all_data.empty, "No experiment data available for tiles plot (comm_messages_per_worker)"
        cat_data = all_data[all_data['optimizer_type'] == 'CatOptimiser'].copy()
        assert not cat_data.empty, "No CAT data available for tiles plot (comm_messages_per_worker)."
        required_columns = ['learning_rate', 'a_t_pct', 'T0_input', 'r_max', 'epoch', 'val_acc', 'comm_messages_per_worker']
        for col in required_columns:
            assert col in cat_data.columns, f"Required column '{col}' missing from CAT data for tiles plot (comm_messages_per_worker)"
            assert not cat_data[col].isna().all(), f"Column '{col}' contains only NaN values for CAT data in tiles plot (comm_messages_per_worker)"
        t0_values = sorted(cat_data['T0_input'].dropna().unique())
        r_max_values = sorted(cat_data['r_max'].dropna().unique())
        unique_lrs = sorted(cat_data['learning_rate'].unique())
        unique_a_t = sorted(cat_data['a_t_pct'].unique())
        cols = len(unique_lrs)
        rows = len(unique_a_t)
        fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 4.5 * rows), squeeze=False)
        axes_flat = axes.flatten()
        colors_cat = sns.color_palette("viridis", len(t0_values))
        t0_color_map = dict(zip(t0_values, colors_cat))
        linestyles = ['-', '--', '-.', ':']
        r_max_style_map = {r_max: linestyles[i % len(linestyles)] for i, r_max in enumerate(r_max_values)}
        for row_idx, a_t in enumerate(unique_a_t):
            for col_idx, lr in enumerate(unique_lrs):
                ax = axes[row_idx, col_idx]
                combo_data = cat_data[(cat_data['learning_rate'] == lr) & (cat_data['a_t_pct'] == a_t)]
                if not combo_data.empty:
                    for t0 in t0_values:
                        for r_max in r_max_values:
                            run_data = combo_data[(combo_data['T0_input'] == t0) & (combo_data['r_max'] == r_max)]
                            if not run_data.empty:
                                stats = run_data.groupby('epoch').agg({'val_acc': ['mean', 'min', 'max'], 'comm_messages_per_worker': 'mean'})
                                stats.columns = ['_'.join(col).strip() if isinstance(col, tuple) else col for col in stats.columns.values]
                                stats = stats.reset_index()
                                if len(stats) > 0 and (stats['comm_messages_per_worker_mean'] > 0).any():
                                    ax.fill_between(
                                        stats['comm_messages_per_worker_mean'],
                                        stats['val_acc_min'],
                                        stats['val_acc_max'],
                                        color=t0_color_map[t0],
                                        alpha=0.12
                                    )
                                    ax.plot(
                                        stats['comm_messages_per_worker_mean'],
                                        stats['val_acc_mean'],
                                        color=t0_color_map[t0],
                                        linestyle=r_max_style_map[r_max],
                                        label=f'CAT: T0={t0}, r_max={r_max}',
                                        linewidth=1.5,
                                        alpha=0.9
                                    )
                ax.set_title(f'LR={lr}', fontsize=13)
                ax.set_ylabel(f'a_t={a_t}\nValidation Accuracy', fontsize=11)
                ax.set_xlabel('Comm Messages per Worker', fontsize=11)
                ax.set_xscale('log')
                ax.grid(True, alpha=0.3)
        for idx in range(rows * cols, len(axes_flat)):
            fig.delaxes(axes_flat[idx])
        handles, labels = axes[0,0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper right', bbox_to_anchor=(0.99, 1.04), ncol=1, fontsize=10, frameon=False)
        plt.subplots_adjust(top=0.88, left=0.08, right=0.98, bottom=0.08, wspace=0.18, hspace=0.25)
        plt.suptitle('CAT: Validation Accuracy vs Comm Messages per Worker\n(Columns: Learning Rate, Rows: a_t)', fontsize=18, y=1.02)
        if self.save_dir:
            plt.savefig(self.save_dir / 'tiles_comm_messages_per_worker.png', dpi=300, bbox_inches='tight')
        plt.show()
    """
    Creates all visualizations specified in README.md for CAT experiment analysis.
    """
    
    def __init__(self, extractor: ExperimentDataExtractor, save_dir: Optional[str] = None):
        """
        Initialize visualizer with experiment data.
        
        Args:
            extractor: ExperimentDataExtractor with loaded runs
            save_dir: Directory to save plots (optional)
        """
        self.extractor = extractor
        self.save_dir = Path(save_dir) if save_dir else None
        if self.save_dir:
            self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # Set matplotlib and seaborn style
        plt.style.use('default')
        sns.set_palette("husl")
        
        # Create unified dataframe
        self.unified_df = extractor.create_unified_dataframe()
        
        if self.unified_df.empty:
            raise ValueError("No data available for visualization")
    
    def create_all_plots(self) -> None:
        """Create all plots specified in README.md with strict data validation."""
        print("Creating all visualization plots...")
        
        # Validate we have the unified dataframe with required data
        assert not self.unified_df.empty, "No unified data available. Cannot create any visualizations without experiment data."
        
        # Create each plot individually with proper error handling and validation
        plot_methods = [
            ('Tiles (Epochs)', self.plot_tiles_epochs),
            ('Tiles (FLOPs)', self.plot_tiles_flops), 
            ('Tiles (Time)', self.plot_tiles_time),
            ('Val Acc Per FLOP', self.plot_val_acc_per_flop),
            ('Best Convergence', self.plot_best_convergence),
            ('Average Memory Usage', self.plot_average_memory_usage),
            ('Standard FLOPs vs Accuracy', self.plot_standard_flops_vs_accuracy),
            ('FLOP Budget Analysis', self.plot_flop_budget_analysis),
            ('FLOP Budget Scatter & Boxplot', self.plot_flop_budget_scatter_and_boxplot),
            ('Efficiency Boxplot', self.plot_efficiency_boxplot)
        ]
        
        # Add optional plots with availability checks to prevent failures
        # Only add per-worker plots if the columns exist and have data
        if 'mem_bytes_sent_per_worker' in self.unified_df.columns and not self.unified_df['mem_bytes_sent_per_worker'].isna().all():
            plot_methods.append(('Tiles (Mem Sent per Worker)', self.plot_tiles_mem_sent_per_worker))
        
        if 'mem_bytes_recv_per_worker' in self.unified_df.columns and not self.unified_df['mem_bytes_recv_per_worker'].isna().all():
            plot_methods.append(('Tiles (Mem Recv per Worker)', self.plot_tiles_mem_recv_per_worker))
        
        if 'comm_messages_per_worker' in self.unified_df.columns and not self.unified_df['comm_messages_per_worker'].isna().all():
            plot_methods.append(('Tiles (Comm Msgs per Worker)', self.plot_tiles_comm_messages_per_worker))
        
        # Add MoE-specific cumulative plots if MoE communication data is available
        if 'cumulative_comm_messages' in self.unified_df.columns and (self.unified_df['cumulative_comm_messages'] > 0).any():
            plot_methods.append(('Tiles (Cumulative Communication)', self.plot_tiles_cumulative_comm_messages))
        
        if 'cumulative_mem_bytes_sent' in self.unified_df.columns and (self.unified_df['cumulative_mem_bytes_sent'] > 0).any():
            plot_methods.append(('Tiles (Cumulative Memory Sent)', self.plot_tiles_cumulative_mem_bytes_sent))
        
        successful_plots = 0
        failed_plots = []
        
        for plot_name, plot_method in plot_methods:
            print(f"Creating {plot_name}...")
            try:
                plot_method()
                successful_plots += 1
                print(f"PASS {plot_name} completed successfully")
            except Exception as e:
                print(f"SKIP {plot_name} failed: {e}")
                failed_plots.append((plot_name, str(e)))
        
        print(f"Plots completed: {successful_plots} successful, {len(failed_plots)} failed")
        if failed_plots:
            print("Failed plots:")
            for name, error in failed_plots:
                print(f"  - {name}: {error}")
        
        if successful_plots == 0:
            raise ValueError("No plots were successfully created")
    
    def plot_tiles_epochs(self) -> None:
        """
        Tiles of LR and a_t (EPOCHS) with baseline comparisons
        A tile plot (many smaller plots) grouped by the lr&a_t combo 
        - y-axis: val_acc
        - x-axis: epochs
        - colour: T_0 (for CAT), optimizer type (for baselines)
        - linestyle: r_max (for CAT), solid (for baselines)
        Shows CAT variants compared against baseline optimizers (SGD, Adam)
        """
        # Get all experiment data
        all_data = self.unified_df.copy()
        assert not all_data.empty, "No experiment data available for tiles plot (epochs)"
        
        # Separate CAT and baseline data
        cat_data = all_data[all_data['optimizer_type'] == 'CatOptimiser'].copy()
        baseline_data = all_data[all_data['optimizer_type'].isin(['SGD', 'Adam'])].copy()
        
        # Validate we have both CAT and baseline data
        assert not cat_data.empty, "No CAT data available for tiles plot (epochs). Cannot create visualization without CatOptimiser experiments."
        
        # Validate required columns are present
        required_columns = ['learning_rate', 'epoch', 'val_acc', 'optimizer_type']
        for col in required_columns:
            assert col in all_data.columns, f"Required column '{col}' missing from experiment data for tiles plot (epochs)"
            assert not all_data[col].isna().all(), f"Column '{col}' contains only NaN values for experiment data in tiles plot (epochs)"
        
        # For CAT data, validate CAT-specific columns
        cat_required_columns = ['learning_rate', 'a_t_pct', 'T0_input', 'r_max', 'epoch', 'val_acc']
        for col in cat_required_columns:
            assert col in cat_data.columns, f"Required column '{col}' missing from CAT data for tiles plot (epochs)"
            assert not cat_data[col].isna().all(), f"Column '{col}' contains only NaN values for CAT data in tiles plot (epochs)"
        
        # Get unique learning rates from all data
        all_learning_rates = sorted(all_data['learning_rate'].dropna().unique())
        assert len(all_learning_rates) > 0, "No learning rates found in experiment data"
        
        # For CAT data, validate parameter combinations
        lr_at_combos = cat_data[['learning_rate', 'a_t_pct']].drop_duplicates()
        assert len(lr_at_combos) > 0, "No unique learning_rate and a_t_pct combinations found for CAT data in tiles plot (epochs)"
        
        # Validate T0_input and r_max have valid values for CAT
        t0_values = cat_data['T0_input'].dropna().unique()
        r_max_values = cat_data['r_max'].dropna().unique()
        assert len(t0_values) > 0, "No valid T0_input values found for CAT data in tiles plot (epochs)"
        assert len(r_max_values) > 0, "No valid r_max values found for CAT data in tiles plot (epochs)"
        
        # Get unique learning rates and a_t_pct values for structured grid
        unique_lrs = sorted(cat_data['learning_rate'].unique())
        unique_a_t = sorted(cat_data['a_t_pct'].unique())
        
        # Create structured grid: columns = learning rates, rows = a_t_pct
        cols = len(unique_lrs)
        rows = len(unique_a_t)
        fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 4.5 * rows), squeeze=False)
        axes_flat = axes.flatten()
        
        # Define color mapping for T0_input values (CAT) 
        t0_values = sorted(t0_values)
        colors_cat = sns.color_palette("viridis", len(t0_values))
        t0_color_map = dict(zip(t0_values, colors_cat))
        
        # Define colors for baseline optimizers
        baseline_colors = {'SGD': 'red', 'Adam': '#7fa7e6'}  # Adam: paler blue
        
        # Define linestyle mapping for r_max values (CAT)
        r_max_values = sorted(r_max_values)
        linestyles = ['-', '--', '-.', ':']
        # Create cycling linestyle map to handle more r_max values than available linestyles
        r_max_style_map = {}
        for i, r_max in enumerate(r_max_values):
            r_max_style_map[r_max] = linestyles[i % len(linestyles)]
        
        for row_idx, a_t in enumerate(unique_a_t):
            for col_idx, lr in enumerate(unique_lrs):
                ax = axes[row_idx, col_idx]
                # Plot baseline optimizers first (for this learning rate)
                if not baseline_data.empty:
                    lr_baseline_data = baseline_data[baseline_data['learning_rate'] == lr]
                    for opt_type in ['SGD', 'Adam']:
                        opt_data = lr_baseline_data[lr_baseline_data['optimizer_type'] == opt_type]
                        if not opt_data.empty:
                                    # Compute mean and min/max across repeats per epoch to allow shading
                                    stats = opt_data.groupby('epoch')['val_acc'].agg(['mean', 'min', 'max']).reset_index()
                                    if len(stats) > 0:
                                        # Shade min-max range
                                        ax.fill_between(
                                            stats['epoch'],
                                            stats['min'],
                                            stats['max'],
                                            color=baseline_colors[opt_type],
                                            alpha=0.12
                                        )
                                        ax.plot(
                                            stats['epoch'],
                                            stats['mean'],
                                            color=baseline_colors[opt_type],
                                            linestyle='-',
                                            label=f'{opt_type} (baseline)',
                                            linewidth=2.2 if opt_type == 'Adam' else 3,
                                            alpha=0.9 if opt_type == 'Adam' else 1.0
                                        )
                # Plot CAT variants for this lr-a_t combination
                combo_data = cat_data[(cat_data['learning_rate'] == lr) & (cat_data['a_t_pct'] == a_t)]
                if not combo_data.empty:
                    for t0 in t0_values:
                        for r_max in r_max_values:
                            run_data = combo_data[(combo_data['T0_input'] == t0) & (combo_data['r_max'] == r_max)]
                            if not run_data.empty:
                                # Compute mean and min/max across repeats per epoch for CAT variants
                                stats = run_data.groupby('epoch')['val_acc'].agg(['mean', 'min', 'max']).reset_index()
                                if len(stats) > 0:
                                    # Shade min-max range across repeats
                                    ax.fill_between(
                                        stats['epoch'],
                                        stats['min'],
                                        stats['max'],
                                        color=t0_color_map[t0],
                                        alpha=0.12
                                    )
                                    ax.plot(
                                        stats['epoch'],
                                        stats['mean'],
                                        color=t0_color_map[t0],
                                        linestyle=r_max_style_map[r_max],
                                        label=f'CAT: T0={t0}, r_max={r_max}',
                                        linewidth=1.5,
                                        alpha=0.9
                                    )
                ax.set_title(f'LR={lr}', fontsize=13)
                ax.set_ylabel(f'a_t={a_t}\nValidation Accuracy', fontsize=11)
                ax.set_xlabel('Epochs', fontsize=11)
                ax.grid(True, alpha=0.3)
        # Hide empty subplots (should not be needed, but for safety)
        for idx in range(rows * cols, len(axes_flat)):
            fig.delaxes(axes_flat[idx])
        # Place legend above all plots
        handles, labels = axes[0,0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper right', bbox_to_anchor=(0.99, 1.04), ncol=1, fontsize=10, frameon=False)
        plt.subplots_adjust(top=0.88, left=0.08, right=0.98, bottom=0.08, wspace=0.18, hspace=0.25)
        plt.suptitle('CAT vs Baseline: Validation Accuracy vs Epochs\n(Columns: Learning Rate, Rows: a_t)', fontsize=18, y=1.02)
        if self.save_dir:
            plt.savefig(self.save_dir / 'tiles_epochs.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_tiles_flops(self) -> None:
        """
        Tiles of LR and a_t (FLOPS) with baseline comparisons
        A tile plot (many smaller plots) grouped by the lr&a_t combo 
        - y-axis: val_acc
        - x-axis: cumulative FLOPS (real computational cost from log.csv)
        - colour: T_0 (for CAT), optimizer type (for baselines)
        - linestyle: r_max (for CAT), solid (for baselines)
        Shows CAT variants compared against baseline optimizers (SGD, Adam)
        """
        # Get all experiment data
        all_data = self.unified_df.copy()
        assert not all_data.empty, "No experiment data available for tiles plot (FLOPs)"
        
        # Separate CAT and baseline data
        cat_data = all_data[all_data['optimizer_type'] == 'CatOptimiser'].copy()
        baseline_data = all_data[all_data['optimizer_type'].isin(['SGD', 'Adam'])].copy()
        
        # Validate we have CAT data
        assert not cat_data.empty, "No CAT data available for tiles plot (FLOPs). Cannot create visualization without CatOptimiser experiments."
        
        # Validate required columns are present
        required_columns = ['learning_rate', 'epoch', 'val_acc', 'cumulative_flops', 'optimizer_type']
        for col in required_columns:
            assert col in all_data.columns, f"Required column '{col}' missing from experiment data for tiles plot (FLOPs)"
            assert not all_data[col].isna().all(), f"Column '{col}' contains only NaN values for experiment data in tiles plot (FLOPs)"
        
        # Validate cumulative FLOPs have positive values
        assert (all_data['cumulative_flops'] > 0).any(), "No positive cumulative_flops values found in experiment data for tiles plot (FLOPs)"
        
        # For CAT data, validate CAT-specific columns
        cat_required_columns = ['learning_rate', 'a_t_pct', 'T0_input', 'r_max', 'epoch', 'val_acc', 'cumulative_flops']
        for col in cat_required_columns:
            assert col in cat_data.columns, f"Required column '{col}' missing from CAT data for tiles plot (FLOPs)"
            assert not cat_data[col].isna().all(), f"Column '{col}' contains only NaN values for CAT data in tiles plot (FLOPs)"
        
        # Validate that we have actual parameter combinations to plot
        lr_at_combos = cat_data[['learning_rate', 'a_t_pct']].drop_duplicates()
        assert len(lr_at_combos) > 0, "No unique learning_rate and a_t_pct combinations found for CAT data in tiles plot (FLOPs)"
        
        # Validate T0_input and r_max have valid values for CAT
        t0_values = cat_data['T0_input'].dropna().unique()
        r_max_values = cat_data['r_max'].dropna().unique()
        assert len(t0_values) > 0, "No valid T0_input values found for CAT data in tiles plot (FLOPs)"
        assert len(r_max_values) > 0, "No valid r_max values found for CAT data in tiles plot (FLOPs)"
        
        # Get unique learning rates and a_t_pct values for structured grid
        unique_lrs = sorted(cat_data['learning_rate'].unique())
        unique_a_t = sorted(cat_data['a_t_pct'].unique())
        
        # Create structured grid: columns = learning rates, rows = a_t_pct
        cols = len(unique_lrs)
        rows = len(unique_a_t)
        
        fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 4.5 * rows), squeeze=False)
        axes_flat = axes.flatten()
        
        # Define color and linestyle mappings
        # For CAT data
        t0_values = sorted(t0_values)
        colors_cat = sns.color_palette("viridis", len(t0_values))
        t0_color_map = dict(zip(t0_values, colors_cat))
        
        # Define colors for baseline optimizers
        baseline_colors = {'SGD': 'red', 'Adam': '#7fa7e6'}  # Adam: paler blue
        
        r_max_values = sorted(r_max_values)
        linestyles = ['-', '--', '-.', ':']
        # Create cycling linestyle map to handle more r_max values than available linestyles
        r_max_style_map = {}
        for i, r_max in enumerate(r_max_values):
            r_max_style_map[r_max] = linestyles[i % len(linestyles)]
        
        for row_idx, a_t in enumerate(unique_a_t):
            for col_idx, lr in enumerate(unique_lrs):
                ax = axes[row_idx, col_idx]
                if not baseline_data.empty:
                    lr_baseline_data = baseline_data[baseline_data['learning_rate'] == lr]
                    for opt_type in ['SGD', 'Adam']:
                        opt_data = lr_baseline_data[lr_baseline_data['optimizer_type'] == opt_type]
                        if not opt_data.empty:
                            # Compute per-epoch stats across repeats
                            stats = opt_data.groupby('epoch').agg({
                                'val_acc': ['mean', 'min', 'max'],
                                'cumulative_flops': 'mean'
                            })
                            # flatten columns
                            stats.columns = ['_'.join(col).strip() if isinstance(col, tuple) else col for col in stats.columns.values]
                            stats = stats.reset_index()
                            if len(stats) > 0 and (stats['cumulative_flops_mean'] > 0).any():
                                # Shade min-max range in val_acc using cumulative_flops_mean as x
                                ax.fill_between(
                                    stats['cumulative_flops_mean'],
                                    stats['val_acc_min'],
                                    stats['val_acc_max'],
                                    color=baseline_colors[opt_type],
                                    alpha=0.12
                                )
                                ax.plot(
                                    stats['cumulative_flops_mean'],
                                    stats['val_acc_mean'],
                                    color=baseline_colors[opt_type],
                                    linestyle='-',
                                    label=f'{opt_type} (baseline)',
                                    linewidth=2.2 if opt_type == 'Adam' else 3,
                                    alpha=0.9 if opt_type == 'Adam' else 1.0
                                )
                combo_data = cat_data[(cat_data['learning_rate'] == lr) & (cat_data['a_t_pct'] == a_t)]
                if not combo_data.empty:
                    for t0 in t0_values:
                        for r_max in r_max_values:
                            run_data = combo_data[(combo_data['T0_input'] == t0) & (combo_data['r_max'] == r_max)]
                            if not run_data.empty:
                                # Compute per-epoch stats across repeats for CAT variants
                                stats = run_data.groupby('epoch').agg({
                                    'val_acc': ['mean', 'min', 'max'],
                                    'cumulative_flops': 'mean'
                                })
                                stats.columns = ['_'.join(col).strip() if isinstance(col, tuple) else col for col in stats.columns.values]
                                stats = stats.reset_index()
                                if len(stats) > 0 and (stats['cumulative_flops_mean'] > 0).any():
                                    ax.fill_between(
                                        stats['cumulative_flops_mean'],
                                        stats['val_acc_min'],
                                        stats['val_acc_max'],
                                        color=t0_color_map[t0],
                                        alpha=0.12
                                    )
                                    ax.plot(
                                        stats['cumulative_flops_mean'],
                                        stats['val_acc_mean'],
                                        color=t0_color_map[t0],
                                        linestyle=r_max_style_map[r_max],
                                        label=f'CAT: T0={t0}, r_max={r_max}',
                                        linewidth=1.5,
                                        alpha=0.9
                                    )
                ax.set_title(f'LR={lr}', fontsize=13)
                ax.set_ylabel(f'a_t={a_t}\nValidation Accuracy', fontsize=11)
                ax.set_xlabel('Cumulative FLOPs', fontsize=11)
                ax.set_xscale('log')
                ax.grid(True, alpha=0.3)
        for idx in range(rows * cols, len(axes_flat)):
            fig.delaxes(axes_flat[idx])
        handles, labels = axes[0,0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper right', bbox_to_anchor=(0.99, 1.04), ncol=1, fontsize=10, frameon=False)
        plt.subplots_adjust(top=0.88, left=0.08, right=0.98, bottom=0.08, wspace=0.18, hspace=0.25)
        plt.suptitle('CAT vs Baseline: Validation Accuracy vs Cumulative FLOPs\n(Columns: Learning Rate, Rows: a_t)', fontsize=18, y=1.02)
        if self.save_dir:
            plt.savefig(self.save_dir / 'tiles_flops.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_tiles_time(self) -> None:
        """
        Tiles of LR and a_t (Time) with baseline comparisons
        A tile plot (many smaller plots) grouped by the lr&a_t combo 
        - y-axis: val_acc
        - x-axis: wall time (actual timing measurements from log.csv)
        - colour: T_0 (for CAT), optimizer type (for baselines)
        - linestyle: r_max (for CAT), solid (for baselines)
        Shows CAT variants compared against baseline optimizers (SGD, Adam)
        """
        # Get all experiment data
        all_data = self.unified_df.copy()
        assert not all_data.empty, "No experiment data available for tiles plot (time)"
        
        # Separate CAT and baseline data
        cat_data = all_data[all_data['optimizer_type'] == 'CatOptimiser'].copy()
        baseline_data = all_data[all_data['optimizer_type'].isin(['SGD', 'Adam'])].copy()
        
        # Validate we have CAT data
        assert not cat_data.empty, "No CAT data available for tiles plot (time). Cannot create visualization without CatOptimiser experiments."
        
        # Validate required columns are present
        required_columns = ['learning_rate', 'epoch', 'val_acc', 'cumulative_time', 'optimizer_type']
        for col in required_columns:
            assert col in all_data.columns, f"Required column '{col}' missing from experiment data for tiles plot (time)"
            assert not all_data[col].isna().all(), f"Column '{col}' contains only NaN values for experiment data in tiles plot (time)"
        
        # Validate cumulative time have positive values
        assert (all_data['cumulative_time'] > 0).any(), "No positive cumulative_time values found in experiment data for tiles plot (time)"
        
        # For CAT data, validate CAT-specific columns
        cat_required_columns = ['learning_rate', 'a_t_pct', 'T0_input', 'r_max', 'epoch', 'val_acc', 'cumulative_time']
        for col in cat_required_columns:
            assert col in cat_data.columns, f"Required column '{col}' missing from CAT data for tiles plot (time)"
            assert not cat_data[col].isna().all(), f"Column '{col}' contains only NaN values for CAT data in tiles plot (time)"
        
        # Validate that we have actual parameter combinations to plot
        lr_at_combos = cat_data[['learning_rate', 'a_t_pct']].drop_duplicates()
        assert len(lr_at_combos) > 0, "No unique learning_rate and a_t_pct combinations found for CAT data in tiles plot (time)"
        
        # Validate T0_input and r_max have valid values for CAT
        t0_values = cat_data['T0_input'].dropna().unique()
        r_max_values = cat_data['r_max'].dropna().unique()
        assert len(t0_values) > 0, "No valid T0_input values found for CAT data in tiles plot (time)"
        assert len(r_max_values) > 0, "No valid r_max values found for CAT data in tiles plot (time)"
        
        # Get unique learning rates and a_t_pct values for structured grid
        unique_lrs = sorted(cat_data['learning_rate'].unique())
        unique_a_t = sorted(cat_data['a_t_pct'].unique())
        
        # Create structured grid: columns = learning rates, rows = a_t_pct
        cols = len(unique_lrs)
        rows = len(unique_a_t)
        
        fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 4.5 * rows), squeeze=False)
        axes_flat = axes.flatten()
        
        # Define color and linestyle mappings
        # For CAT data
        t0_values = sorted(t0_values)
        colors_cat = sns.color_palette("viridis", len(t0_values))
        t0_color_map = dict(zip(t0_values, colors_cat))
        
        # Define colors for baseline optimizers
        baseline_colors = {'SGD': 'red', 'Adam': '#7fa7e6'}  # Adam: paler blue
        r_max_values = sorted(r_max_values)
        linestyles = ['-', '--', '-.', ':']
        # Create cycling linestyle map to handle more r_max values than available linestyles
        r_max_style_map = {}
        for i, r_max in enumerate(r_max_values):
            r_max_style_map[r_max] = linestyles[i % len(linestyles)]
        
        for row_idx, a_t in enumerate(unique_a_t):
            for col_idx, lr in enumerate(unique_lrs):
                ax = axes[row_idx, col_idx]
                if not baseline_data.empty:
                    lr_baseline_data = baseline_data[baseline_data['learning_rate'] == lr]
                    for opt_type in ['SGD', 'Adam']:
                        opt_data = lr_baseline_data[lr_baseline_data['optimizer_type'] == opt_type]
                        if not opt_data.empty:
                            # Compute per-epoch stats across repeats for baselines
                            stats = opt_data.groupby('epoch').agg({
                                'val_acc': ['mean', 'min', 'max'],
                                'cumulative_time': 'mean'
                            })
                            stats.columns = ['_'.join(col).strip() if isinstance(col, tuple) else col for col in stats.columns.values]
                            stats = stats.reset_index()
                            if len(stats) > 0 and (stats['cumulative_time_mean'] > 0).any():
                                ax.fill_between(
                                    stats['cumulative_time_mean'],
                                    stats['val_acc_min'],
                                    stats['val_acc_max'],
                                    color=baseline_colors[opt_type],
                                    alpha=0.12
                                )
                                ax.plot(
                                    stats['cumulative_time_mean'],
                                    stats['val_acc_mean'],
                                    color=baseline_colors[opt_type],
                                    linestyle='-',
                                    label=f'{opt_type} (baseline)',
                                    linewidth=2.2 if opt_type == 'Adam' else 3,
                                    alpha=0.9 if opt_type == 'Adam' else 1.0
                                )
                combo_data = cat_data[(cat_data['learning_rate'] == lr) & (cat_data['a_t_pct'] == a_t)]
                if not combo_data.empty:
                    for t0 in t0_values:
                        for r_max in r_max_values:
                            run_data = combo_data[(combo_data['T0_input'] == t0) & (combo_data['r_max'] == r_max)]
                            if not run_data.empty:
                                # Compute per-epoch stats across repeats for CAT variants (time)
                                stats = run_data.groupby('epoch').agg({
                                    'val_acc': ['mean', 'min', 'max'],
                                    'cumulative_time': 'mean'
                                })
                                stats.columns = ['_'.join(col).strip() if isinstance(col, tuple) else col for col in stats.columns.values]
                                stats = stats.reset_index()
                                if len(stats) > 0 and (stats['cumulative_time_mean'] > 0).any():
                                    ax.fill_between(
                                        stats['cumulative_time_mean'],
                                        stats['val_acc_min'],
                                        stats['val_acc_max'],
                                        color=t0_color_map[t0],
                                        alpha=0.12
                                    )
                                    ax.plot(
                                        stats['cumulative_time_mean'],
                                        stats['val_acc_mean'],
                                        color=t0_color_map[t0],
                                        linestyle=r_max_style_map[r_max],
                                        label=f'CAT: T0={t0}, r_max={r_max}',
                                        linewidth=1.5,
                                        alpha=0.9
                                    )
                ax.set_title(f'LR={lr}', fontsize=13)
                ax.set_ylabel(f'a_t={a_t}\nValidation Accuracy', fontsize=11)
                ax.set_xlabel('Cumulative Wall Time (s)', fontsize=11)
                ax.set_xscale('log')
                ax.grid(True, alpha=0.3)
        for idx in range(rows * cols, len(axes_flat)):
            fig.delaxes(axes_flat[idx])
        handles, labels = axes[0,0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper right', bbox_to_anchor=(0.99, 1.04), ncol=1, fontsize=10, frameon=False)
        plt.subplots_adjust(top=0.88, left=0.08, right=0.98, bottom=0.08, wspace=0.18, hspace=0.25)
        plt.suptitle('CAT vs Baseline: Validation Accuracy vs Wall Time\n(Columns: Learning Rate, Rows: a_t)', fontsize=18, y=1.02)
        if self.save_dir:
            plt.savefig(self.save_dir / 'tiles_time.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_val_acc_per_flop(self) -> None:
        """
        Val Acc Per FLOP
        A boxplot of 
        - y-axis: delta val_acc divided by FLOPs that step (real efficiency calculation)
        - x-axis: Optimizer Type (SGD, Adam, CatOptimiser, ...)
            - Grouped by learning rate
        """
        # Validate we have runs with epoch data
        assert len(self.extractor.runs) > 0, "No experiment runs available for Val Acc Per FLOP plot"
        
        # Calculate efficiency metric: change in val_acc per FLOP (or per epoch if FLOPs unavailable)
        efficiency_data = []
        flop_based_runs = 0
        epoch_based_runs = 0
        
        for run_idx, run in enumerate(self.extractor.runs):
            assert hasattr(run, 'epoch_data'), f"Run {run_idx} missing epoch_data for Val Acc Per FLOP plot"
            assert not run.epoch_data.empty, f"Run {run_idx} has empty epoch_data for Val Acc Per FLOP plot"
            epoch_data = run.epoch_data.copy()
            # Validate required columns
            required_columns = ['val_acc', 'flops_total', 'epoch']
            for col in required_columns:
                assert col in epoch_data.columns, f"Required column '{col}' missing from run {run_idx} epoch data for Val Acc Per FLOP plot"
                assert not epoch_data[col].isna().all(), f"Column '{col}' contains only NaN values in run {run_idx} for Val Acc Per FLOP plot"
            # Calculate delta val_acc between consecutive epochs
            epoch_data['delta_val_acc'] = epoch_data['val_acc'].diff()
            # Calculate FLOPs for this epoch (difference from previous epoch)
            epoch_data['flops_this_epoch'] = epoch_data['flops_total'].diff()
            epoch_data.loc[0, 'flops_this_epoch'] = epoch_data.loc[0, 'flops_total']
            # Calculate efficiency metric
            has_flop_data = (epoch_data['flops_this_epoch'] > 0).any()
            if has_flop_data:
                mask = epoch_data['flops_this_epoch'] > 0
                epoch_data.loc[mask, 'efficiency'] = (
                    epoch_data.loc[mask, 'delta_val_acc'] / epoch_data.loc[mask, 'flops_this_epoch']
                )
                efficiency_label = "Δ Val Acc / FLOPs"
                flop_based_runs += 1
            else:
                mask = epoch_data['epoch'] > 0
                epoch_data.loc[mask, 'efficiency'] = epoch_data.loc[mask, 'delta_val_acc']
                efficiency_label = "Δ Val Acc / Epoch"
                epoch_based_runs += 1
            # Always add baseline runs, even if efficiency is NaN (for boxplot completeness)
            for _, row in epoch_data.iterrows():
                if row['epoch'] > 0:
                    efficiency_data.append({
                        'optimizer_type': run.optimizer_type,
                        'learning_rate': run.learning_rate,
                        'efficiency': row['efficiency'] if pd.notna(row['efficiency']) else 0.0,
                        'run_id': run.repeat_id,
                        'a_t_pct': getattr(run, 'a_t_pct', None),
                        'r_max': getattr(run, 'r_max', None),
                        'T0_input': getattr(run, 'T0_input', None)
                    })
        
        # Strict validation - must have efficiency data
        assert len(efficiency_data) > 0, "No valid efficiency data calculated for Val Acc Per FLOP plot. Check that runs have valid val_acc progression and positive FLOPs."
        
        efficiency_df = pd.DataFrame(efficiency_data)
        
        # Validate we have different optimizers
        unique_optimizers = efficiency_df['optimizer_type'].nunique()
        assert unique_optimizers > 0, "No optimizer types found in efficiency data for Val Acc Per FLOP plot"
        
        # Create the plot
        unique_configs = 0
        def create_config_label(row):
            if row['optimizer_type'] == 'CatOptimiser':
                a_t = getattr(row, 'a_t_pct', 'unknown')
                r_max = getattr(row, 'r_max', 'unknown') 
                T0 = getattr(row, 'T0_input', 'unknown')
                return f"CAT_LR{row['learning_rate']}_a{a_t}_r{r_max}_T{T0}"
            else:
                return f"{row['optimizer_type']}_LR{row['learning_rate']}"
        efficiency_df['opt_lr'] = efficiency_df.apply(create_config_label, axis=1)
        unique_configs = efficiency_df['opt_lr'].nunique()
        fig, ax = plt.subplots(figsize=(max(12, 1.5 * unique_configs), 8))
        if unique_configs <= 1:
            print(f"WARNING: Only {unique_configs} optimizer configurations found for Val Acc Per FLOP plot.")
            print("Available configurations:", efficiency_df['opt_lr'].unique().tolist())
            print("Skipping Val Acc Per FLOP plot as it requires multiple configurations for meaningful comparison.")
            plt.close(fig)
            return
        sns.boxplot(data=efficiency_df, x='opt_lr', y='efficiency', ax=ax)
        ax.set_xlabel('Optimizer Type and Learning Rate')
        if flop_based_runs > 0 and epoch_based_runs > 0:
            ylabel = 'Efficiency (Mixed: FLOPs for CAT, Epochs for baselines)'
            title = 'Mixed Efficiency: Validation Accuracy Improvement per Unit'
        elif flop_based_runs > 0:
            ylabel = 'Δ Validation Accuracy / FLOPs'  
            title = 'Efficiency: Validation Accuracy Improvement per FLOP'
        else:
            ylabel = 'Δ Validation Accuracy / Epoch'
            title = 'Efficiency: Validation Accuracy Improvement per Epoch'
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        plt.xticks(rotation=45, ha='right')
        ax.ticklabel_format(style='scientific', axis='y', scilimits=(0,0))
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        if ax.get_legend() is not None:
            ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.15), ncol=3, fontsize=10, frameon=False)
        if self.save_dir:
            plt.savefig(self.save_dir / 'val_acc_per_flop.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_best_convergence(self) -> None:
        """
        Best Convergence
        Pick the on-average best CAT configuration (a_t, lr, T0, etc) and compare it (Adam, SGD).
        - y-axis: val_acc
        - x-axis: Epochs 
        """
        # Validate we have data for analysis
        assert not self.unified_df.empty, "No unified data available for best convergence plot"
        
        # Find best CAT configuration based on final validation accuracy
        cat_data = self.unified_df[self.unified_df['optimizer_type'] == 'CatOptimiser'].copy()
        
        # Strict validation - must have CAT data to find best configuration
        assert not cat_data.empty, "No CAT data available for best convergence plot. Cannot identify best CAT configuration without CatOptimiser experiments."
        
        # Validate required columns
        required_columns = ['learning_rate', 'a_t_pct', 'T0_input', 'r_max', 'epoch', 'val_acc']
        for col in required_columns:
            assert col in cat_data.columns, f"Required column '{col}' missing from CAT data for best convergence plot"
            assert not cat_data[col].isna().all(), f"Column '{col}' contains only NaN values for CAT data in best convergence plot"
        
        # Get final epoch results for each configuration
        final_results = []
        
        # Group by configuration parameters
        config_groups = cat_data.groupby(['learning_rate', 'a_t_pct', 'T0_input', 'r_max'])
        assert len(config_groups) > 0, "No CAT configuration groups found for best convergence analysis"
        
        for config, group in config_groups:
            assert not group.empty, f"Empty group found for CAT configuration {config} in best convergence analysis"
            
            final_epoch_data = group[group['epoch'] == group['epoch'].max()]
            assert not final_epoch_data.empty, f"No final epoch data found for CAT configuration {config}"
            
            avg_final_acc = final_epoch_data['val_acc'].mean()
            assert not pd.isna(avg_final_acc), f"Invalid final validation accuracy for CAT configuration {config}"
            
            final_results.append({
                'config': config,
                'learning_rate': config[0],
                'a_t_pct': config[1], 
                'T0_input': config[2],
                'r_max': config[3],
                'avg_final_acc': avg_final_acc
            })
        
        # Must have at least one valid configuration
        assert len(final_results) > 0, "No valid CAT configurations found with final validation accuracy for best convergence plot"
        
        # Find best configuration
        best_config = max(final_results, key=lambda x: x['avg_final_acc'])
        
        print(f"Best CAT configuration: LR={best_config['learning_rate']}, "
              f"a_t={best_config['a_t_pct']}, T0={best_config['T0_input']}, "
              f"r_max={best_config['r_max']}")
        
        # Plot comparison
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Plot best CAT configuration
        best_cat_data = cat_data[
            (cat_data['learning_rate'] == best_config['learning_rate']) &
            (cat_data['a_t_pct'] == best_config['a_t_pct']) &
            (cat_data['T0_input'] == best_config['T0_input']) &
            (cat_data['r_max'] == best_config['r_max'])
        ]
        
        # Validate we have data for best configuration
        assert not best_cat_data.empty, "No data found for identified best CAT configuration in convergence plot"
        
        cat_avg = best_cat_data.groupby('epoch')['val_acc'].mean().reset_index()
        cat_std = best_cat_data.groupby('epoch')['val_acc'].std().reset_index()
        
        # Validate we have convergence data
        assert len(cat_avg) > 0, "No epoch progression data found for best CAT configuration"
        assert len(cat_avg) > 1, "Need at least 2 epochs for meaningful convergence plot for best CAT configuration"
        
        # Create detailed label with best configuration parameters
        cat_label = (f"CAT (LR={best_config['learning_rate']}, "
                    f"a_t={best_config['a_t_pct']}, "
                    f"T0={best_config['T0_input']}, "
                    f"r_max={best_config['r_max']})")
        
        ax.plot(cat_avg['epoch'], cat_avg['val_acc'], 'b-', linewidth=3, 
               label=cat_label, marker='o')
        ax.fill_between(cat_avg['epoch'], 
                       cat_avg['val_acc'] - cat_std['val_acc'], 
                       cat_avg['val_acc'] + cat_std['val_acc'], 
                       alpha=0.2, color='blue')
        
        comparisons_plotted = 0
        
        # Plot best SGD and Adam results
        for opt_type, color, marker in [('SGD', 'red', 's'), ('Adam', 'green', '^')]:
            opt_data = self.unified_df[self.unified_df['optimizer_type'] == opt_type]
            
            if not opt_data.empty:
                # Validate required columns for baseline optimizers
                baseline_required = ['learning_rate', 'epoch', 'val_acc']
                for col in baseline_required:
                    assert col in opt_data.columns, f"Required column '{col}' missing from {opt_type} data for best convergence plot"
                
                # Find best learning rate for this optimizer
                opt_final = opt_data[opt_data['epoch'] == opt_data['epoch'].max()]
                assert not opt_final.empty, f"No final epoch data found for {opt_type} in best convergence plot"
                
                best_lr_group = opt_final.groupby('learning_rate')['val_acc'].mean()
                assert len(best_lr_group) > 0, f"No learning rate groups found for {opt_type} in best convergence plot"
                
                best_lr = best_lr_group.idxmax()
                
                best_opt_data = opt_data[opt_data['learning_rate'] == best_lr]
                assert not best_opt_data.empty, f"No data found for best {opt_type} learning rate {best_lr}"
                
                opt_avg = best_opt_data.groupby('epoch')['val_acc'].mean().reset_index()
                opt_std = best_opt_data.groupby('epoch')['val_acc'].std().reset_index()
                
                assert len(opt_avg) > 0, f"No epoch progression data found for best {opt_type} configuration"
                
                ax.plot(opt_avg['epoch'], opt_avg['val_acc'], color=color, linewidth=3,
                       label=f'{opt_type} (LR={best_lr})', marker=marker, linestyle='--')
                ax.fill_between(opt_avg['epoch'], 
                               opt_avg['val_acc'] - opt_std['val_acc'], 
                               opt_avg['val_acc'] + opt_std['val_acc'], 
                               alpha=0.2, color=color)
                comparisons_plotted += 1
        
        # Must have at least the CAT configuration plotted
        total_lines = 1 + comparisons_plotted
        assert total_lines >= 1, "No optimizer configurations successfully plotted in best convergence plot"
        
        ax.set_xlabel('Epochs')
        ax.set_ylabel('Validation Accuracy')
        ax.set_title('Best Convergence Comparison')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if self.save_dir:
            plt.savefig(self.save_dir / 'best_convergence.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_average_memory_usage(self) -> None:
        """
        Average Memory Usage
        Bar Chart of memory usage (real peak memory from log.csv), colours represent 
        the different 'types' of memory.
        - y-axis: memory usage (actual bytes from mem_peak_bytes)
        - x-axis: Optimizer Type
        """
        # Validate we have unified data
        assert not self.unified_df.empty, "No unified data available for average memory usage plot"
        
        # Validate required memory columns
        required_columns = ['optimizer_type', 'learning_rate', 'mem_peak_bytes', 'repeat_id']
        for col in required_columns:
            assert col in self.unified_df.columns, f"Required column '{col}' missing from unified data for memory usage plot"
        
        # Validate we have valid memory data
        assert not self.unified_df['mem_peak_bytes'].isna().all(), "Column 'mem_peak_bytes' contains only NaN values for memory usage plot"
        assert (self.unified_df['mem_peak_bytes'] > 0).any(), "No positive mem_peak_bytes values found for memory usage plot"
        
        # Calculate average memory usage per optimizer type and learning rate
        memory_data = []
        
        # Get final epoch data (when memory usage is typically highest)
        final_epoch_df = self.unified_df.loc[
            self.unified_df.groupby(['folder_name'])['epoch'].idxmax()
        ]
        
        # Validate we have final epoch data
        assert not final_epoch_df.empty, "No final epoch data found for memory usage analysis"
        
        for _, row in final_epoch_df.iterrows():
            # Validate this row has required memory data
            assert not pd.isna(row['mem_peak_bytes']), f"Missing mem_peak_bytes for run {row.get('folder_name', 'unknown')}"
            assert row['mem_peak_bytes'] > 0, f"Invalid mem_peak_bytes value {row['mem_peak_bytes']} for run {row.get('folder_name', 'unknown')}"
            
            # Handle NaN CAT memory values (convert to 0)
            cat_update = row.get('cat_update_bytes', 0)
            cat_state = row.get('cat_state_bytes', 0)
            
            if pd.isna(cat_update):
                cat_update = 0
            if pd.isna(cat_state):  
                cat_state = 0
                
            memory_data.append({
                'optimizer_type': row['optimizer_type'],
                'learning_rate': row['learning_rate'],
                'mem_peak_bytes': row['mem_peak_bytes'],
                'cat_update_bytes': cat_update,
                'cat_state_bytes': cat_state,
                'run_id': row['repeat_id']
            })
        
        # Must have collected memory data
        assert len(memory_data) > 0, "No valid memory data collected from final epochs for memory usage plot"
        
        memory_df = pd.DataFrame(memory_data)
        
        # Calculate base memory (peak - CAT specific)
        memory_df['base_memory'] = (memory_df['mem_peak_bytes'] - 
                                   memory_df['cat_update_bytes'] - 
                                   memory_df['cat_state_bytes'])
        
        # Validate base memory calculations and handle CAT memory overestimation
        negative_base = (memory_df['base_memory'] < 0).any()
        if negative_base:
            print("Warning: Some base memory calculations are negative. CAT-specific memory may be overestimated.")
            # For negative base memory, treat CAT memory as part of base memory
            mask = memory_df['base_memory'] < 0
            memory_df.loc[mask, 'cat_update_bytes'] = 0  
            memory_df.loc[mask, 'cat_state_bytes'] = 0
            memory_df.loc[mask, 'base_memory'] = memory_df.loc[mask, 'mem_peak_bytes']
        
        # Group by optimizer type and learning rate
        memory_df['opt_lr'] = (memory_df['optimizer_type'] + 
                              '_LR' + memory_df['learning_rate'].astype(str))
        
        # Validate we have multiple configurations to compare
        unique_configs = memory_df['opt_lr'].nunique()
        assert unique_configs > 0, "No optimizer configurations found for memory usage comparison"
        
        # Calculate averages
        avg_memory = memory_df.groupby('opt_lr').agg({
            'base_memory': 'mean',
            'cat_update_bytes': 'mean', 
            'cat_state_bytes': 'mean',
            'mem_peak_bytes': 'mean'
        }).reset_index()
        
        # Handle any negative base memory in aggregated data
        negative_mask = avg_memory['base_memory'] < 0
        if negative_mask.any():
            print(f"Warning: {negative_mask.sum()} configurations have negative average base memory. Adjusting CAT memory attribution.")
            # For configurations with negative base memory, redistribute
            avg_memory.loc[negative_mask, 'cat_update_bytes'] = 0
            avg_memory.loc[negative_mask, 'cat_state_bytes'] = 0  
            avg_memory.loc[negative_mask, 'base_memory'] = avg_memory.loc[negative_mask, 'mem_peak_bytes']
        
        # Also handle any remaining negative CAT memory values
        avg_memory['cat_update_bytes'] = avg_memory['cat_update_bytes'].clip(lower=0)
        avg_memory['cat_state_bytes'] = avg_memory['cat_state_bytes'].clip(lower=0)
        
        # Validate aggregated memory data
        assert not avg_memory.empty, "No average memory data calculated for memory usage plot"
        assert (avg_memory['mem_peak_bytes'] > 0).all(), "Some configurations have invalid average peak memory"
        
        # Create stacked bar plot
        fig, ax = plt.subplots(figsize=(12, 8))
        
        x_pos = np.arange(len(avg_memory))
        width = 0.8
        
        # Convert bytes to MB for readability
        base_mb = avg_memory['base_memory'] / (1024**2)
        cat_update_mb = avg_memory['cat_update_bytes'] / (1024**2)
        cat_state_mb = avg_memory['cat_state_bytes'] / (1024**2)
        
        # Final safety clamps for any remaining negative values after conversion
        if (base_mb < 0).any():
            print(f"Warning: Still have negative base memory after adjustment: {base_mb[base_mb < 0].values}")
            base_mb = base_mb.clip(lower=0)  # Final safety clamp
            
        if (cat_update_mb < 0).any():
            print(f"Warning: Negative CAT update memory after MB conversion: {cat_update_mb[cat_update_mb < 0].values}")
            cat_update_mb = cat_update_mb.clip(lower=0)
            
        if (cat_state_mb < 0).any():
            print(f"Warning: Negative CAT state memory after MB conversion: {cat_state_mb[cat_state_mb < 0].values}")
            cat_state_mb = cat_state_mb.clip(lower=0)
        
        # Final validation after all adjustments
        assert (base_mb >= 0).all(), "Base memory still negative after all adjustments"
        assert (cat_update_mb >= 0).all(), "CAT update memory still negative after all adjustments" 
        assert (cat_state_mb >= 0).all(), "CAT state memory still negative after all adjustments"
        
        # Create stacked bars
        ax.bar(x_pos, base_mb, width, label='Base Memory', color='lightblue')
        ax.bar(x_pos, cat_update_mb, width, bottom=base_mb, 
               label='CAT Update Memory', color='orange')
        ax.bar(x_pos, cat_state_mb, width, 
               bottom=base_mb + cat_update_mb,
               label='CAT State Memory', color='red')
        
        ax.set_xlabel('Optimizer Type and Learning Rate')
        ax.set_ylabel('Memory Usage (MB)')
        ax.set_title('Average Peak Memory Usage by Optimizer')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(avg_memory['opt_lr'], rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        # Validate the plot has visible bars
        total_memory = base_mb + cat_update_mb + cat_state_mb
        assert (total_memory > 0).any(), "No visible memory bars will be plotted - all memory values are zero"
        
        plt.tight_layout()
        
        if self.save_dir:
            plt.savefig(self.save_dir / 'average_memory_usage.png', dpi=300, bbox_inches='tight')
        plt.show()

    def plot_standard_flops_vs_accuracy(self) -> None:
        """
        Standard plot: scatter plot of cumulative FLOPs vs validation accuracy,
        colored by optimizer and connected by learning rate.
        
        Based on additional_analysis.py standard plot implementation.
        """
        from matplotlib.lines import Line2D
        
        # Get final epoch data
        final_epoch_df = self.unified_df.loc[self.unified_df.groupby(['folder_name'])['epoch'].idxmax()]
        
        # Prepare plot data
        df_plot = final_epoch_df.dropna(subset=['cumulative_flops', 'val_acc']).copy()
        
        assert not df_plot.empty, "No data available for standard FLOPs vs accuracy plot"
        
        # Get unique optimizers and colors
        optimisers = df_plot['optimizer_type'].unique()
        colors = plt.cm.tab10(range(len(optimisers)))
        color_map = dict(zip(optimisers, colors))
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Plot scatter and error boxes per optimizer
        for opt, grp in df_plot.groupby('optimizer_type'):
            c = color_map.get(opt, 'gray')
            
            # Plot error rectangles if std deviation data available
            for _, row in grp.iterrows():
                x = row['cumulative_flops']
                y = row['val_acc']
                
                # Try to get std values (may not exist in unified data)
                xstd = 0.0  # FLOP std not typically calculated
                ystd = 0.0  # Would need to be calculated from multiple runs
                
                if xstd > 0 or ystd > 0:
                    from matplotlib.patches import Rectangle
                    rect = Rectangle((x - xstd, y - ystd), width=2 * xstd, height=2 * ystd,
                                   facecolor=c, edgecolor=c, alpha=0.25, linewidth=1)
                    ax.add_patch(rect)
            
            ax.scatter(grp['cumulative_flops'], grp['val_acc'], label=opt, color=c, alpha=0.9, zorder=3)
        
        # Connect points that share the same learning rate
        lrs = sorted(df_plot['learning_rate'].unique())
        cmap = plt.cm.Blues
        lr_colors = cmap(np.linspace(0.3, 1.0, len(lrs)))  # Start from 0.3 to avoid too light colors
        
        for i, lr in enumerate(lrs):
            grp = df_plot[df_plot['learning_rate'] == lr].sort_values('cumulative_flops')
            if len(grp) > 1:
                ax.plot(grp['cumulative_flops'], grp['val_acc'],
                       color=lr_colors[i], linestyle='-', linewidth=1.2, alpha=0.7, zorder=2)
        
        ax.set_xlabel('Training FLOPs')
        ax.set_ylabel('Final Validation Accuracy')
        ax.set_title('Training Efficiency: Validation Accuracy vs Computational Cost')
        
        # Add two legends: optimizers and learning rates
        opt_legend = ax.legend(title='Optimizer', loc='upper left', bbox_to_anchor=(1.02, 1.0), borderaxespad=0.)
        
        lr_handles = [Line2D([0], [0], color=lr_colors[i], lw=2, alpha=0.9) for i in range(len(lrs))]
        lr_labels = [f'{lr:.3f}' for lr in lrs]
        lr_legend = ax.legend(lr_handles, lr_labels, title='Learning Rate', 
                             loc='upper left', bbox_to_anchor=(1.02, 0.6), borderaxespad=0.)
        ax.add_artist(opt_legend)
        
        plt.tight_layout()
        
        if self.save_dir:
            plt.savefig(self.save_dir / 'standard_flops_vs_accuracy.png', dpi=300, bbox_inches='tight')
        plt.show()

    def plot_flop_budget_analysis(self) -> None:
        """
        FLOP Budget analysis: epochs vs FLOPs to reach optimal validation accuracy.
        
        Dynamically selects the highest accuracy threshold with at most one missing run.
        Based on additional_analysis.py FLOP budget implementation.
        """
        try:
            # Get data with convergence metrics
            summary_stats = self.extractor.get_summary_statistics()
            
            if summary_stats.empty:
                print("No summary statistics available for FLOP budget analysis")
                return
            
            # Dynamically select the best accuracy threshold
            try:
                selected_pct, epoch_col, flops_col = self._select_best_accuracy_threshold(summary_stats, max_missing_runs=1)
            except ValueError as e:
                print(f"FLOP budget analysis failed: {e}")
                return
            
            # Flatten the multi-index columns for easier access
            summary_flat = summary_stats.reset_index()
            
            # Flatten column names (convert multi-index to single level)
            flat_columns = {}
            for col_tuple in summary_flat.columns:
                if isinstance(col_tuple, tuple) and len(col_tuple) >= 2:
                    if col_tuple[1] == '':  # Index columns have empty second element
                        flat_name = col_tuple[0]
                    else:
                        flat_name = f"{col_tuple[0]}__{col_tuple[1]}"
                    flat_columns[col_tuple] = flat_name
                else:
                    flat_columns[col_tuple] = str(col_tuple)
            
            # Create flattened dataframe
            summary_flat.columns = [flat_columns.get(col, str(col)) for col in summary_flat.columns]
                
            # Find the mean columns in flattened format
            epoch_mean_col = f"{epoch_col}__mean"
            flops_mean_col = f"{flops_col}__mean"
            
            if epoch_mean_col not in summary_flat.columns or flops_mean_col not in summary_flat.columns:
                print(f"Required convergence columns not found in flattened data")
                return
            
            # Prepare plot data
            plot_data = summary_flat.copy()
            plot_data = plot_data.dropna(subset=[epoch_mean_col, flops_mean_col])
            
            if plot_data.empty:
                print("No valid data for FLOP budget analysis")
                return
            
            # Create scatter plot
            optimisers = plot_data['optimizer_type'].unique()
            colors = plt.cm.tab10(range(len(optimisers)))
            color_map = dict(zip(optimisers, colors))
            
            fig, ax = plt.subplots(figsize=(10, 8))
            
            for opt, grp in plot_data.groupby('optimizer_type'):
                c = color_map.get(opt, 'gray')
                ax.scatter(grp[epoch_mean_col], grp[flops_mean_col], label=opt, color=c, alpha=0.9, s=60)
            
            ax.set_xlabel(f'Epochs to Reach {selected_pct}% Validation Accuracy')
            ax.set_ylabel(f'FLOPs to Reach {selected_pct}% Validation Accuracy')
            ax.set_title(f'Computational Budget Analysis: Time vs FLOPs to {selected_pct}% Accuracy')
            ax.legend(title='Optimizer', bbox_to_anchor=(1.05, 1), loc='upper left')
            ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            if self.save_dir:
                plt.savefig(self.save_dir / 'flop_budget_analysis.png', dpi=300, bbox_inches='tight')
            plt.show()
            
            # Also create boxplot version
            fig, ax = plt.subplots(figsize=(10, 6))
            
            # Prepare data for boxplot
            boxplot_data = []
            labels = []
            for opt in optimisers:
                opt_data = plot_data[plot_data['optimizer_type'] == opt][flops_mean_col].values
                if len(opt_data) > 0:
                    boxplot_data.append(opt_data)
                    labels.append(opt)
            
            if boxplot_data:
                ax.boxplot(boxplot_data, labels=labels)
                ax.set_xlabel('Optimizer')
                ax.set_ylabel(f'Cumulative FLOPs to {selected_pct}% Accuracy')
                ax.set_title(f'FLOP Budget Distribution by Optimizer ({selected_pct}% Accuracy)')
                plt.xticks(rotation=45, ha='right')
                ax.grid(True, alpha=0.3)
                
                plt.tight_layout()
                
                if self.save_dir:
                    plt.savefig(self.save_dir / 'flop_budget_boxplot.png', dpi=300, bbox_inches='tight')
                plt.show()
                
        except Exception as e:
            print(f"FLOP budget analysis failed: {e}")
            return

    def _select_best_accuracy_threshold(self, summary_stats: pd.DataFrame, max_missing_runs: int = 1) -> tuple[int, str, str]:
        """
        Dynamically select the highest accuracy threshold that has at least one run from each optimizer type.
        
        Args:
            summary_stats: Summary statistics DataFrame with convergence metrics
            max_missing_runs: Maximum number of missing runs allowed for a threshold (used as fallback)
            
        Returns:
            Tuple of (selected_percentage, epoch_column_name, flops_column_name)
            
        Raises:
            ValueError: If no suitable threshold is found
        """
        available_cols = summary_stats.columns.get_level_values(0).unique()
        percentages = [10, 20, 30, 40, 50, 60, 70, 80, 90]
        
        # Get unique optimizer types from the summary stats index
        optimizer_types = set()
        if hasattr(summary_stats.index, 'levels'):
            # Multi-index case
            optimizer_types = set(summary_stats.index.get_level_values(0).unique())
        else:
            # Single index case - try to extract from index
            for idx in summary_stats.index:
                if isinstance(idx, tuple) and len(idx) > 0:
                    optimizer_types.add(idx[0])
        
        print(f"Found optimizer types: {optimizer_types}")
        required_optimizers = {'CatOptimiser', 'SGD', 'Adam'}
        
        # Check each percentage in descending order (highest first)
        for pct in reversed(percentages):
            epoch_col = f'epoch_to_{pct}_%'
            flops_col = f'cumulative_flops_to_{pct}_%'
            
            if epoch_col not in available_cols or flops_col not in available_cols:
                continue
                
            # Flatten the summary statistics for easier processing
            summary_flat = summary_stats.reset_index()
            
            # Flatten column names
            flat_columns = {}
            for col_tuple in summary_flat.columns:
                if isinstance(col_tuple, tuple) and len(col_tuple) >= 2:
                    if col_tuple[1] == '':  # Index columns have empty second element
                        flat_name = col_tuple[0]
                    else:
                        flat_name = f"{col_tuple[0]}__{col_tuple[1]}"
                    flat_columns[col_tuple] = flat_name
                else:
                    flat_columns[col_tuple] = str(col_tuple)
            
            summary_flat.columns = [flat_columns.get(col, str(col)) for col in summary_flat.columns]
            
            epoch_mean_col = f"{epoch_col}__mean"
            flops_mean_col = f"{flops_col}__mean"
            
            if epoch_mean_col not in summary_flat.columns or flops_mean_col not in summary_flat.columns:
                continue
            
            # Get valid data (non-NaN, non-inf values)
            valid_data = summary_flat.dropna(subset=[epoch_mean_col, flops_mean_col])
            valid_data = valid_data[~(valid_data[epoch_mean_col].isin([float('inf'), -float('inf')]) | 
                                      valid_data[flops_mean_col].isin([float('inf'), -float('inf')]))]
            
            # Check which optimizer types have valid data at this threshold
            valid_optimizer_types = set()
            if 'optimizer_type' in valid_data.columns:
                valid_optimizer_types = set(valid_data['optimizer_type'].unique())
            
            print(f"Threshold {pct}%: {len(valid_data)}/{len(summary_flat)} valid runs")
            print(f"  Valid optimizer types: {valid_optimizer_types}")
            
            # Check if we have at least one run from each required optimizer type
            missing_optimizers = required_optimizers - valid_optimizer_types
            
            if not missing_optimizers:
                print(f"Selected {pct}% accuracy threshold - all optimizer types ({required_optimizers}) have valid runs")
                return pct, epoch_col, flops_col
            else:
                print(f"  Missing optimizer types: {missing_optimizers}")
        
        # Fallback: if no threshold has all optimizer types, use the original method
        print("No threshold found with all optimizer types represented. Using fallback method.")
        
        for pct in reversed(percentages):
            epoch_col = f'epoch_to_{pct}_%'
            flops_col = f'cumulative_flops_to_{pct}_%'
            
            if epoch_col not in available_cols or flops_col not in available_cols:
                continue
                
            # Count missing runs (NaN or inf values)
            summary_flat = summary_stats.reset_index()
            
            # Flatten column names
            flat_columns = {}
            for col_tuple in summary_flat.columns:
                if isinstance(col_tuple, tuple) and len(col_tuple) >= 2:
                    if col_tuple[1] == '':  # Index columns have empty second element
                        flat_name = col_tuple[0]
                    else:
                        flat_name = f"{col_tuple[0]}__{col_tuple[1]}"
                    flat_columns[col_tuple] = flat_name
                else:
                    flat_columns[col_tuple] = str(col_tuple)
            
            summary_flat.columns = [flat_columns.get(col, str(col)) for col in summary_flat.columns]
            
            epoch_mean_col = f"{epoch_col}__mean"
            flops_mean_col = f"{flops_col}__mean"
            
            if epoch_mean_col not in summary_flat.columns or flops_mean_col not in summary_flat.columns:
                continue
                
            # Count missing runs (NaN or inf values)
            valid_data = summary_flat.dropna(subset=[epoch_mean_col, flops_mean_col])
            valid_data = valid_data[~(valid_data[epoch_mean_col].isin([float('inf'), -float('inf')]) | 
                                      valid_data[flops_mean_col].isin([float('inf'), -float('inf')]))]
            
            total_runs = len(summary_flat)
            valid_runs = len(valid_data)
            missing_runs = total_runs - valid_runs
            
            print(f"Fallback threshold {pct}%: {valid_runs}/{total_runs} valid runs ({missing_runs} missing)")
            
            if missing_runs <= max_missing_runs:
                print(f"Selected {pct}% accuracy threshold with {missing_runs} missing runs (fallback)")
                return pct, epoch_col, flops_col
        
        raise ValueError(f"No accuracy threshold found with at most {max_missing_runs} missing runs")

    def plot_flop_budget_scatter_and_boxplot(self) -> None:
        """
        FLOP Budget scatter plot and boxplot: epochs vs FLOPs to reach optimal validation accuracy.
        
        Dynamically selects the highest accuracy threshold with at most one missing run.
        Creates both scatter plot and boxplot versions as in additional_analysis.py.
        """
        try:
            # Get summary statistics which contain the convergence metrics
            summary_stats = self.extractor.get_summary_statistics()
            
            if summary_stats.empty:
                print("No summary statistics available for FLOP budget scatter/boxplot")
                return
            
            # Dynamically select the best accuracy threshold
            try:
                selected_pct, epoch_col, flops_col = self._select_best_accuracy_threshold(summary_stats, max_missing_runs=1)
            except ValueError as e:
                print(f"FLOP budget scatter/boxplot failed: {e}")
                return
            
            # Flatten the multi-index columns for easier access
            summary_flat = summary_stats.reset_index()
            
            # Flatten column names (convert multi-index to single level)
            flat_columns = {}
            for col_tuple in summary_flat.columns:
                if isinstance(col_tuple, tuple) and len(col_tuple) >= 2:
                    if col_tuple[1] == '':  # Index columns have empty second element
                        flat_name = col_tuple[0]
                    else:
                        flat_name = f"{col_tuple[0]}__{col_tuple[1]}"
                    flat_columns[col_tuple] = flat_name
                else:
                    flat_columns[col_tuple] = str(col_tuple)
            
            # Create flattened dataframe
            summary_flat.columns = [flat_columns.get(col, str(col)) for col in summary_flat.columns]
            
            # Prepare plot data
            epoch_mean_col = f'{epoch_col}__mean'
            flops_mean_col = f'{flops_col}__mean'
            epoch_std_col = f'{epoch_col}__std'
            flops_std_col = f'{flops_col}__std'
            
            if epoch_mean_col not in summary_flat.columns or flops_mean_col not in summary_flat.columns:
                print(f"Required columns not found. Available: {list(summary_flat.columns)}")
                return
            
            # Filter out rows with missing convergence data
            df_plot = summary_flat.dropna(subset=[flops_mean_col, epoch_mean_col])
            
            if df_plot.empty:
                print("No valid data for FLOP budget scatter/boxplot")
                return
            
            # Extract optimizer information from index
            if 'optimizer_type' in df_plot.columns:
                optimisers = df_plot['optimizer_type'].unique()
            else:
                print("No optimizer_type column found in summary data")
                return
            
            colors = plt.cm.tab10(range(len(optimisers)))
            color_map = dict(zip(optimisers, colors))
            
            # 1. Create scatter plot
            fig, ax = plt.subplots(figsize=(8, 6))
            
            # Plot error boxes and scatter per optimiser
            for opt, grp in df_plot.groupby('optimizer_type'):
                c = color_map.get(opt, 'gray')
                for _, row in grp.iterrows():
                    x = row[epoch_mean_col]
                    y = row[flops_mean_col]
                    xstd = row.get(epoch_std_col, 0.0) if pd.notnull(row.get(epoch_std_col)) else 0.0
                    ystd = row.get(flops_std_col, 0.0) if pd.notnull(row.get(flops_std_col)) else 0.0
                    
                    if (xstd > 0) or (ystd > 0):
                        from matplotlib.patches import Rectangle
                        rect = Rectangle((x - xstd, y - ystd), width=2 * xstd, height=2 * ystd,
                                       facecolor=c, edgecolor=c, alpha=0.25, linewidth=1)
                        ax.add_patch(rect)
                
                ax.scatter(grp[epoch_mean_col], grp[flops_mean_col], label=opt, color=c, alpha=0.9, zorder=3)
            
            ax.set_xlabel(f'Epochs to Reach {selected_pct}% Validation Accuracy')
            ax.set_ylabel(f'FLOPs to Reach {selected_pct}% Validation Accuracy')
            ax.set_title(f'FLOP Budget Analysis: Epochs vs FLOPs to {selected_pct}% Accuracy')
            ax.legend(title='Optimiser', loc='upper left')
            ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            if self.save_dir:
                plt.savefig(self.save_dir / 'flop_budget_scatter.png', dpi=300, bbox_inches='tight')
            plt.show()
            
            # 2. Create boxplot
            fig, ax = plt.subplots(figsize=(10, 6))
            
            # Prepare data for boxplot
            flop_data_by_opt = []
            opt_labels = []
            
            for opt, grp in df_plot.groupby('optimizer_type'):
                # Extract FLOP values for this optimiser 
                flop_values = grp[flops_mean_col].dropna().values
                if len(flop_values) > 0:
                    flop_data_by_opt.append(flop_values)
                    opt_labels.append(opt)
            
            if flop_data_by_opt:
                # Create boxplot
                box_plot = ax.boxplot(flop_data_by_opt, tick_labels=opt_labels, patch_artist=True)
                
                # Color the boxes
                colors = plt.cm.tab10(range(len(opt_labels)))
                for patch, color in zip(box_plot['boxes'], colors):
                    patch.set_facecolor(color)
                    patch.set_alpha(0.7)
                
                ax.set_xlabel('Optimiser')
                ax.set_ylabel(f'FLOPs to Reach {selected_pct}% Validation Accuracy')
                ax.set_title(f'FLOP Budget Distribution by Optimiser ({selected_pct}% Accuracy)')
                ax.grid(True, alpha=0.3)
                plt.xticks(rotation=45)
                plt.tight_layout()
                
                if self.save_dir:
                    plt.savefig(self.save_dir / 'flop_budget_distribution_boxplot.png', dpi=300, bbox_inches='tight')
                plt.show()
            else:
                print("No data available for FLOP budget boxplot")
            
        except Exception as e:
            print(f"FLOP budget scatter/boxplot failed: {e}")
            return

    def plot_efficiency_boxplot(self) -> None:
        """
        Enhanced Val Acc Per FLOP boxplot grouped by optimizer and learning rate.
        
        Based on additional_analysis.py implementation.
        """
        # Get final epoch data
        final_epoch_df = self.unified_df.loc[self.unified_df.groupby(['folder_name'])['epoch'].idxmax()]
        
        # Calculate val_acc_per_GFlop
        if 'cumulative_flops' in final_epoch_df.columns and 'val_acc' in final_epoch_df.columns:
            final_epoch_df = final_epoch_df.copy()
            final_epoch_df['val_acc_per_GFlop'] = final_epoch_df['val_acc'] / (final_epoch_df['cumulative_flops'] * 1e-9)
        else:
            print("Required columns not available for efficiency analysis")
            return
        
        # Remove invalid data
        plot_data = final_epoch_df.dropna(subset=['val_acc_per_GFlop']).copy()
        plot_data = plot_data[plot_data['val_acc_per_GFlop'] > 0]  # Remove zero/negative values
        
        if plot_data.empty:
            print("No valid efficiency data available")
            return
        
        # Create combined grouping column
        plot_data['opt_lr'] = plot_data['optimizer_type'].astype(str) + '_LR' + plot_data['learning_rate'].astype(str)
        
        # Create boxplot
        fig, ax = plt.subplots(figsize=(14, 8))
        
        # Use pandas boxplot for better control
        plot_data.boxplot(column='val_acc_per_GFlop', by='opt_lr', ax=ax, grid=True)
        
        ax.set_xlabel('Optimizer and Learning Rate')
        ax.set_ylabel('Validation Accuracy per GFLOP')
        ax.set_title('Training Efficiency: Validation Accuracy per GFLOP')
        ax.set_yscale('log')  # Log scale as in original
        
        # Rotate labels for better readability
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
        plt.suptitle('')  # Remove automatic pandas title
        
        plt.tight_layout()
        
        if self.save_dir:
            plt.savefig(self.save_dir / 'efficiency_boxplot.png', dpi=300, bbox_inches='tight')
        plt.show()


def main() -> None:
    """
    Example usage of the visualization module with strict data validation.
    
    This function demonstrates how to use the ExperimentVisualizer with
    proper error handling and validation according to project guidelines.
    """
    # Example folder path - adjust as needed
    folder_path: str = "tmp/iris_experiments/Iris"
    save_dir: str = "tmp/analysis_plots"
    
    # Validate input paths
    folder_path_obj = Path(folder_path)
    assert folder_path_obj.exists(), f"Experiment folder does not exist: {folder_path}"
    assert folder_path_obj.is_dir(), f"Path is not a directory: {folder_path}"
    
    # Create extractor and load data
    extractor = ExperimentDataExtractor(folder_path)
    runs = extractor.extract_runs()
    
    # Strict validation - must have runs for visualization
    assert len(runs) > 0, f"No experiment runs found in folder: {folder_path}. Please check the folder path and ensure it contains valid experiment results."
    
    print(f"Found {len(runs)} experiment runs for visualization")
    
    # Create visualizer and generate all plots with strict validation
    visualizer = ExperimentVisualizer(extractor, save_dir)
    visualizer.create_all_plots()
    
    print(f"All plots saved to: {save_dir}")


if __name__ == "__main__":
    main()