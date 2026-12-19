"""
Unified metrics tracking for both CAT and benchmark optimizers.

This module provides comprehensive tracking of all metrics defined in README.md,
including training metrics, computational metrics, memory usage, timing, and
CAT-specific metrics. All metrics are logged to a unified log.csv file.
"""

import os
import time
import csv
from typing import Optional, Dict, Any, List
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from cat.utils import cat_memory


class MetricsTracker:
    """
    Unified metrics tracking for both CAT and benchmark optimizers.
    
    Supports the full schema defined in README.md under 'log.csv with cols' section.
    Records metrics to both log.csv and provides experiment folder integration.
    """
    
    def __init__(self, experiment_folder_name: Optional[str] = None):
        """
        Initialize metrics tracker.
        
        Args:
            experiment_folder_name: Path to experiment folder for saving metrics.
                                  If None, no tracking is performed.
        """
        self.experiment_folder_name = experiment_folder_name
        self.log_file_path = None
        self._initialized = False
        self._step_start_time = None
        self._last_wall_clock = time.time()
        
        # Initialize metrics tracking state
        self._current_metrics = {}
        
        if experiment_folder_name:
            # Ensure experiment directory exists
            os.makedirs(experiment_folder_name, exist_ok=True)
            self.log_file_path = os.path.join(experiment_folder_name, "log.csv")
            
    def should_track(self) -> bool:
        """Returns True if metrics tracking is enabled."""
        return self.experiment_folder_name is not None
        
    def start_step(self):
        """Mark the start of a training step for timing."""
        if not self.should_track():
            return
        self._step_start_time = time.time()
    
    def end_step(self):
        """Mark the end of a training step for timing."""
        if not self.should_track() or self._step_start_time is None:
            return
        step_time = time.time() - self._step_start_time
        self._current_metrics['time_wall_clock'] = step_time
        self._step_start_time = None
    
    def record_training_metrics(self, 
                              step: int,
                              epoch: int,
                              train_loss: float,
                              train_acc: float,
                              val_acc: Optional[float] = None,
                              test_acc: Optional[float] = None,
                              val_loss: Optional[float] = None,
                              test_loss: Optional[float] = None,
                              throughput: Optional[float] = None):
        """Record training-related metrics (typically from training loop)."""
        if not self.should_track():
            return
        
        self._current_metrics.update({
            'epoch': epoch,
            'step': step,
            'train_loss': train_loss,
            'train_acc': train_acc,
        })
        
        if val_acc is not None:
            self._current_metrics['val_acc'] = val_acc
        if test_acc is not None:
            self._current_metrics['test_acc'] = test_acc
        if val_loss is not None:
            self._current_metrics['val_loss'] = val_loss
        if test_loss is not None:
            self._current_metrics['test_loss'] = test_loss
        if throughput is not None:
            self._current_metrics['throughput'] = throughput
    
    def record_timing_metrics(self,
                            time_wall_clock_forward: Optional[float] = None,
                            time_wall_clock_backward: Optional[float] = None,
                            time_wall_clock_optimiser: Optional[float] = None,
                            time_wall_clock_communication: Optional[float] = None):
        """Record timing metrics."""
        if not self.should_track():
            return
        
        if time_wall_clock_forward is not None:
            self._current_metrics['time_wall_clock_forward'] = time_wall_clock_forward
        if time_wall_clock_backward is not None:
            self._current_metrics['time_wall_clock_backward'] = time_wall_clock_backward
        if time_wall_clock_optimiser is not None:
            self._current_metrics['time_wall_clock_optimiser'] = time_wall_clock_optimiser
        if time_wall_clock_communication is not None:
            self._current_metrics['time_wall_clock_communication'] = time_wall_clock_communication
    
    def record_compute_metrics(self,
                             flops_total: Optional[int] = None,
                             flops_per_step_forward: Optional[int] = None,
                             flops_per_step_backward: Optional[int] = None,
                             mem_peak_bytes: Optional[int] = None,
                             mem_bytes_sent_per_step: Optional[int] = None,
                             mem_bytes_recv_per_step: Optional[int] = None,
                             comm_messages_per_step: Optional[int] = None,
                             comm_overlap_compute_pct: Optional[float] = None):
        """Record computational and memory metrics."""
        if not self.should_track():
            return
        
        if flops_total is not None:
            self._current_metrics['flops_total'] = flops_total
        if flops_per_step_forward is not None:
            self._current_metrics['flops_per_step_forward'] = flops_per_step_forward
        if flops_per_step_backward is not None:
            self._current_metrics['flops_per_step_backward'] = flops_per_step_backward
        if mem_peak_bytes is not None:
            self._current_metrics['mem_peak_bytes'] = mem_peak_bytes
        if mem_bytes_sent_per_step is not None:
            self._current_metrics['mem_bytes_sent_per_step'] = mem_bytes_sent_per_step
        if mem_bytes_recv_per_step is not None:
            self._current_metrics['mem_bytes_recv_per_step'] = mem_bytes_recv_per_step
        if comm_messages_per_step is not None:
            self._current_metrics['comm_messages_per_step'] = comm_messages_per_step
        if comm_overlap_compute_pct is not None:
            self._current_metrics['comm_overlap_compute_pct'] = comm_overlap_compute_pct
    
    def record_cat_metrics(self, optimizer):
        """Record CAT-specific metrics."""
        if not self.should_track():
            return
        
        try:
            # Import here to avoid circular dependency
            from cat.CAT import CatOptimiser
            
            if isinstance(optimizer, CatOptimiser):
                cat_update_bytes, cat_state_bytes = cat_memory(optimizer)
                self._current_metrics['cat_update_bytes'] = cat_update_bytes
                self._current_metrics['cat_state_bytes'] = cat_state_bytes
        except Exception as e:
            # Don't fail if CAT metrics can't be calculated
            pass
    
    def record_emulator_metrics(self,
                               mem_bytes_sent_per_step: Optional[int] = None,
                               mem_bytes_recv_per_step: Optional[int] = None,
                               comm_messages_per_step: Optional[int] = None,
                               comm_overlap_compute_pct: Optional[float] = None,
                               time_wall_clock_communication: Optional[float] = None,
                               dependence_refreshed: Optional[bool] = None,
                               dtype_bytes: Optional[int] = None,
                               mem_bytes_sent_per_worker: Optional[float] = None,
                               mem_bytes_recv_per_worker: Optional[float] = None,
                               comm_messages_per_worker: Optional[float] = None) -> None:
        """
        Record emulator-specific metrics.

        Args:
            mem_bytes_sent_per_step: Bytes sent per step in distributed training.
            mem_bytes_recv_per_step: Bytes received per step in distributed training.
            comm_messages_per_step: Number of communication messages per step.
            comm_overlap_compute_pct: Percentage of compute/communication overlap.
            time_wall_clock_communication: Communication time in wall-clock seconds.
        """
        if not self.should_track():
            return

        if mem_bytes_sent_per_step is not None:
            self._current_metrics['mem_bytes_sent_per_step'] = mem_bytes_sent_per_step
        if mem_bytes_recv_per_step is not None:
            self._current_metrics['mem_bytes_recv_per_step'] = mem_bytes_recv_per_step
        if comm_messages_per_step is not None:
            self._current_metrics['comm_messages_per_step'] = comm_messages_per_step
        if comm_overlap_compute_pct is not None:
            self._current_metrics['comm_overlap_compute_pct'] = comm_overlap_compute_pct
        if time_wall_clock_communication is not None:
            self._current_metrics['time_wall_clock_communication'] = time_wall_clock_communication
        if dependence_refreshed is not None:
            self._current_metrics['dependence_refreshed'] = dependence_refreshed
        if dtype_bytes is not None:
            # Number of bytes per numeric element (e.g., 4 for FP32, 2 for BF16)
            self._current_metrics['dtype_bytes'] = int(dtype_bytes)
        if mem_bytes_sent_per_worker is not None:
            self._current_metrics['mem_bytes_sent_per_worker'] = mem_bytes_sent_per_worker
        if mem_bytes_recv_per_worker is not None:
            self._current_metrics['mem_bytes_recv_per_worker'] = mem_bytes_recv_per_worker
        if comm_messages_per_worker is not None:
            self._current_metrics['comm_messages_per_worker'] = comm_messages_per_worker
    
    def record_all_metrics(self, **kwargs):
        """Record any combination of metrics by name."""
        if not self.should_track():
            return
        
        self._current_metrics.update(kwargs)
    
    def flush_metrics(self):
        """Write current metrics to CSV and reset internal state."""
        if not self.should_track() or not self._current_metrics:
            return
        
        self._ensure_csv_initialized()
        
        # Write current metrics to CSV
        with open(self.log_file_path, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self._get_column_names())
            
            # Fill missing values with None/NaN
            row_data = {}
            for col in self._get_column_names():
                row_data[col] = self._current_metrics.get(col, None)
            
            writer.writerow(row_data)
        
        # Reset for next step
        self._current_metrics = {}
    
    def _ensure_csv_initialized(self):
        """Initialize CSV file with headers if not already done."""
        if self._initialized or not self.log_file_path:
            return
        
        # Create header row if file doesn't exist
        if not os.path.exists(self.log_file_path):
            with open(self.log_file_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(self._get_column_names())
        
        self._initialized = True
    
    def _get_column_names(self) -> List[str]:
        """Get the ordered list of column names for the CSV file."""
        return [
            # Training metrics
            'epoch', 'step', 'train_loss', 'train_acc', 'val_acc', 'test_acc', 'val_loss', 'test_loss',
            # Memory & Communication metrics
            'mem_peak_bytes', 'mem_bytes_sent_per_step', 'mem_bytes_recv_per_step',
            'mem_bytes_sent_per_worker', 'mem_bytes_recv_per_worker',
            'dtype_bytes',
            'comm_messages_per_step', 'comm_messages_per_worker', 'comm_overlap_compute_pct',
            # Computational metrics
            'flops_total', 'flops_per_step_forward', 'flops_per_step_backward',
            # Timing metrics
            'time_wall_clock', 'time_wall_clock_forward', 'time_wall_clock_backward',
            'time_wall_clock_optimiser', 'time_wall_clock_communication',
            # CAT-specific metrics
            'cat_update_bytes', 'cat_state_bytes',
            # Emulator staleness/dependence refresh
            'dependence_refreshed',
            # Additional metrics
            'throughput'
        ]
    
    def get_experiment_folder(self) -> Optional[str]:
        """Get the experiment folder name."""
        return self.experiment_folder_name


class BenchmarkOptimizer:
    """
    Wrapper for standard PyTorch optimizers to integrate with MetricsTracker.
    
    This wrapper allows baseline optimizers (SGD, Adam) to work seamlessly
    with the unified metrics tracking system.
    """
    
    def __init__(self, base_optimizer: torch.optim.Optimizer, metrics_tracker: Optional[MetricsTracker] = None):
        self.base_optimizer = base_optimizer
        self.metrics_tracker = metrics_tracker
        self._step_start_time = None
    
    def __getattr__(self, name):
        """Delegate attribute access to the base optimizer."""
        return getattr(self.base_optimizer, name)
    
    def zero_grad(self, set_to_none: bool = False):
        """Delegate zero_grad to base optimizer."""
        return self.base_optimizer.zero_grad(set_to_none)
    
    def step(self, closure=None):
        """Enhanced step method with timing and metrics collection."""
        if self.metrics_tracker and self.metrics_tracker.should_track():
            # Time the optimizer step
            start_time = time.time()
            
            # Call base optimizer
            result = self.base_optimizer.step(closure)
            
            # Record timing
            step_time = time.time() - start_time
            self.metrics_tracker.record_timing_metrics(time_wall_clock_optimiser=step_time)
            
            # Calculate accurate FLOPs for baseline optimizers
            total_params = sum(p.numel() for group in self.base_optimizer.param_groups 
                             for p in group['params'] if p.grad is not None)
            
            # Accurate FLOP estimates based on optimizer type
            flops_total = self._calculate_optimizer_flops(total_params)
            
            # Return FLOPs like CatOptimiser does for experiment framework
            return flops_total
        else:
            return self.base_optimizer.step(closure)
    
    def _calculate_optimizer_flops(self, total_params: int) -> int:
        """
        Calculate FLOPs for baseline optimizers based on their computational complexity.
        
        Based on analysis in cat/analysis_utilities.py:
        - Adam: 15 FLOPs per parameter (momentum updates, bias correction, adaptive learning rates)
        - SGD: 3 FLOPs per parameter (momentum update, weight update)  
        - Default: 3 FLOPs per parameter (conservative estimate)
        
        Args:
            total_params: Number of parameters being updated
            
        Returns:
            Total FLOPs for this optimizer step
        """
        import torch.optim as optim
        
        optimizer_type = type(self.base_optimizer)
        
        if optimizer_type == optim.Adam:
            return total_params * 15
        elif optimizer_type == optim.SGD:
            return total_params * 4
        else:
            raise ValueError(f"Unknown optimizer type for FLOP calculation: {optimizer_type}")

    @property
    def param_groups(self):
        """Delegate param_groups to base optimizer."""
        return self.base_optimizer.param_groups
    
    @param_groups.setter
    def param_groups(self, value):
        """Delegate param_groups setter to base optimizer."""
        self.base_optimizer.param_groups = value
    
    def state_dict(self):
        """Delegate state_dict to base optimizer."""
        return self.base_optimizer.state_dict()
    
    def load_state_dict(self, state_dict):
        """Delegate load_state_dict to base optimizer."""
        return self.base_optimizer.load_state_dict(state_dict)