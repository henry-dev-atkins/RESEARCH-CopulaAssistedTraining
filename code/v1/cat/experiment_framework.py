"""
Comprehensive Experimental Framework for CAT Optimizer Testing

This module implements the experimental design described in README.md, providing:
- Parameterized experiment configuration and execution
- Unified metrics collection and storage (config.json + log.csv)
- Support for multiple datasets, models, and optimizer configurations
- Proper experiment naming and folder structure
"""

import os
import json
import time
import logging
from typing import Dict, Any, List, Tuple, Callable, Optional, Union
from dataclasses import dataclass, asdict
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import accuracy_score
from tqdm import tqdm
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset

from cat.metrics_tracker import MetricsTracker, BenchmarkOptimizer
from cat.CAT import CatOptimiser, LowRankEstimator
from cat.emulator import EmulatorContext  # Import the EmulatorContext helper


logger = logging.getLogger(__name__)


@dataclass
class ExperimentConfig:
    """Configuration for a single experiment run."""
    # Basic experiment info
    folder_name: str
    optimizer_type: str  # Class name: 'CatOptimiser', 'SGD', 'Adam'
    epochs: int
    dataset: str
    model_architecture: str
    repeat_id: int
    
    # Parameters dict
    parameters: Dict[str, Any]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ExperimentConfig':
        """Create from dictionary (for loading from JSON)."""
        return cls(**data)


class ExperimentRunner:
    """
    Main experiment runner implementing the design from README.md.
    
    Features:
    - Parameterized experiment configurations
    - Unified metrics collection (log.csv with all required columns)
    - Proper experiment naming and folder structure
    - Config.json generation with all experiment metadata
    """
    
    def __init__(self, base_save_dir: str = "experiments", device: Optional[str] = None):
        self.base_save_dir = Path(base_save_dir)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(f"{__name__}.ExperimentRunner")
    
    def run_experiment(self,
                      model_fn: Callable[[], nn.Module],
                      dataset_fn: Callable[[], Tuple[DataLoader, DataLoader, torch.Tensor]],
                      optimizer_config: Dict[str, Any],
                      epochs: int,
                      dataset_name: str,
                      model_name: str,
                      repeat_id: int = 1,
                      skip_if_exists: bool = True,
                      emulator_config: Optional[Dict[str, Any]] = None) -> str:
        """
        Run a single experiment with the given configuration.
        
        Args:
            model_fn: Function that returns a fresh model instance
            dataset_fn: Function that returns (train_loader, val_loader, val_labels)
            optimizer_config: Dictionary with optimizer configuration
            epochs: Number of training epochs
            dataset_name: Name of the dataset (for folder naming)
            model_name: Name of the model architecture (for folder naming)
            repeat_id: Experiment repeat ID
            skip_if_exists: If True, skip experiment if results already exist
            emulator_config: Configuration for the emulator (if any)
        
        Returns:
            Path to experiment folder
        """
        
        # Create experiment configuration
        folder_name = self._generate_folder_name(optimizer_config, dataset_name, model_name, repeat_id)
        exp_config = ExperimentConfig(
            folder_name=folder_name,
            optimizer_type=optimizer_config['type'],
            epochs=epochs,
            dataset=dataset_name,
            model_architecture=model_name,
            repeat_id=repeat_id,
            parameters=optimizer_config.get('params', {})
        )
        
        # Create experiment directory
        exp_dir = self.base_save_dir / dataset_name / folder_name

        # Check if experiment already exists
        if skip_if_exists and exp_dir.exists() and (exp_dir / "log.csv").exists():
            self.logger.info(f"Experiment {folder_name} already exists. Skipping.")
            return str(exp_dir)

        exp_dir.mkdir(parents=True, exist_ok=True)

        # Setup model and data early so we can record metadata (d, d_e, num_experts)
        model = model_fn().to(self.device)
        train_loader, val_loader, val_labels = dataset_fn()

        # Calculate total parameters and record in experiment parameters
        total_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
        exp_config.parameters['d'] = total_params

        # If emulator_config indicates MoE, require num_experts and compute d_e
        if emulator_config and isinstance(emulator_config, dict) and 'moe' in emulator_config:
            moe_cfg = emulator_config['moe']
            # Enforce that num_experts is provided for MoE experiments (no silent defaults)
            if 'num_experts' not in moe_cfg:
                raise KeyError("emulator_config['moe'] must include 'num_experts' for MoE experiments")
            num_experts = int(moe_cfg['num_experts'])
            if num_experts <= 0:
                raise ValueError("emulator_config['moe']['num_experts'] must be a positive integer")
            exp_config.parameters['num_experts'] = num_experts
            # Compute parameters per expert (integer division)
            exp_config.parameters['d_e'] = int(total_params // num_experts)

        # Initialize metrics tracker
        metrics_tracker = MetricsTracker(str(exp_dir))

        # Save experiment configuration (now with d and optional MoE metadata)
        config_path = exp_dir / "config.json"
        to_save = exp_config.to_dict()
        if emulator_config:
            to_save['emulator'] = emulator_config
        with open(config_path, 'w') as f:
            json.dump(to_save, f, indent=2)

        self.logger.info(f"Starting experiment: {folder_name}")
        
        # Setup optimizer
        optimizer = self._create_optimizer(model, optimizer_config, metrics_tracker)
        
        # Setup loss function
        criterion = nn.CrossEntropyLoss()
        
        # Initialize emulator context if provided
        emulator_context = None
        if emulator_config:
            emulator_context = EmulatorContext(emulator_config)

        # Training loop
        self._train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            val_labels=val_labels,
            optimizer=optimizer,
            criterion=criterion,
            epochs=epochs,
            metrics_tracker=metrics_tracker,
            exp_config=exp_config,
            emulator_context=emulator_context
        )
        
        # Update config with final parameters. Preserve emulator block if present.
        to_save_final = exp_config.to_dict()
        if emulator_config:
            to_save_final['emulator'] = emulator_config
        with open(config_path, 'w') as f:
            json.dump(to_save_final, f, indent=2)
        
        self.logger.info(f"Experiment {folder_name} completed. Results saved to {exp_dir}")
        return str(exp_dir)
    
    def _generate_folder_name(self, optimizer_config: Dict[str, Any], dataset_name: str, 
                            model_name: str, repeat_id: int) -> str:
        """Generate a descriptive folder name for the experiment."""
        parts = []
        
        # Add optimizer type
        parts.append(f"opt={optimizer_config['type']}")
        
        # Add key parameters
        params = optimizer_config.get('params', {})
        
        # Standard parameters that should always be included
        key_params = ['lr', 'a_t_pct', 'T0_input', 'r_max']
        
        for param in key_params:
            if param in params:
                value = params[param]
                # Format floats nicely
                if isinstance(value, float):
                    if value < 1e-3:
                        formatted = f"{value:.2e}"
                    else:
                        formatted = f"{value:g}"
                else:
                    formatted = str(value)
                parts.append(f"{param}={formatted}")
        
        # Add repeat ID
        parts.append(f"run={repeat_id}")
        
        return "__".join(parts)
    
    def _create_optimizer(self, model: nn.Module, optimizer_config: Dict[str, Any], 
                         metrics_tracker: MetricsTracker) -> Union[CatOptimiser, BenchmarkOptimizer]:
        """Create optimizer instance based on configuration."""
        opt_type = optimizer_config['type']
        params = optimizer_config.get('params', {})
        
        if opt_type == 'CatOptimiser':
            # Create CAT optimizer
            return CatOptimiser(
                params=list(model.parameters()),
                lr=params['lr'],
                a_t_pct=params['a_t_pct'],
                estimator_type=LowRankEstimator,
                T0_input=params.get('T0_input', 0),
                estimator_kwargs={'r_max': params.get('r_max', 1)}
            )
        
        elif opt_type == 'SGD':
            base_opt = torch.optim.SGD(
                model.parameters(),
                lr=params['lr'],
                momentum=params.get('momentum', 0.0),
                weight_decay=params.get('weight_decay', 0.0)
            )
            return BenchmarkOptimizer(base_opt, metrics_tracker)
        
        elif opt_type == 'Adam':
            base_opt = torch.optim.Adam(
                model.parameters(),
                lr=params['lr'],
                betas=params.get('betas', (0.9, 0.999)),
                eps=params.get('eps', 1e-8),
                weight_decay=params.get('weight_decay', 0.0)
            )
            return BenchmarkOptimizer(base_opt, metrics_tracker)
        
        else:
            raise ValueError(f"Unknown optimizer type: {opt_type}")
    
    def _train_model(self,
                    model: nn.Module,
                    train_loader: DataLoader,
                    val_loader: DataLoader,
                    val_labels: torch.Tensor,
                    optimizer: Union[CatOptimiser, BenchmarkOptimizer],
                    criterion: nn.Module,
                    epochs: int,
                    metrics_tracker: MetricsTracker,
                    exp_config: ExperimentConfig,
                    emulator_context: Optional[EmulatorContext] = None):
        """Main training loop with comprehensive metrics collection."""
        
        model.train()
        step_count = 0
        
        for epoch in range(epochs):
            epoch_start_time = time.time()
            # Training phase
            train_losses = []
            train_accuracies = []
            epoch_flops = 0
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", leave=False)
            for batch_idx, batch_item in enumerate(pbar):
                # Normalize batch formats so downstream code can assume (data, target)
                # Supported formats:
                #  - (data, target)
                #  - (data, attention_mask, target)
                if isinstance(batch_item, (list, tuple)):
                    if len(batch_item) == 2:
                        data, target = batch_item
                        attention_mask = None
                    elif len(batch_item) == 3:
                        data, attention_mask, target = batch_item
                    else:
                        raise ValueError(
                            f"Unexpected batch tuple length: {len(batch_item)}. "
                            f"Expected 2 or 3 (data[, attention_mask], target)."
                        )
                else:
                    # If the dataset yields a single tensor, it's ambiguous for supervised
                    # tasks (no target). Surface an explicit error so caller can fix dataset_fn.
                    raise ValueError(
                        f"Unexpected batch format: {type(batch_item)}. "
                        "Expected a tuple (data, target) or (data, attention_mask, target)."
                    )

                # Move tensors to device
                data = data.to(self.device)
                target = target.to(self.device)
                if attention_mask is not None:
                    attention_mask = attention_mask.to(self.device)

                # Emulator-specific logic: start step
                if emulator_context:
                    emulator_context.start_step({'batch_size': len(data)})
                    emulator_context.before_step()

                # Forward pass (support models that accept attention_mask)
                optimizer.zero_grad()
                metrics_tracker.start_step()
                forward_start = time.time()
                if attention_mask is not None:
                    try:
                        output = model(data, attention_mask=attention_mask)
                    except TypeError:
                        # Model doesn't accept attention_mask; fall back to data-only
                        output = model(data)
                else:
                    output = model(data)

                # Compute loss (handle sequence/flattened targets if necessary)
                if output.dim() > 1 and output.size(-1) != 1:
                    loss = criterion(output.view(-1, output.size(-1)), target.view(-1))
                else:
                    loss = criterion(output, target)
                forward_time = time.time() - forward_start

                # Backward pass timing
                backward_start = time.time()
                loss.backward()
                backward_time = time.time() - backward_start

                # Optimizer step with timing and FLOP counting
                opt_start = time.time()
                flops_cost = optimizer.step()
                opt_time = time.time() - opt_start

                # Emulator-specific logic: after backward/optim step
                if emulator_context:
                    # Determine active set size: for CAT optimizers use a_t_pct, for MoE use router
                    total_params = exp_config.parameters.get('d', sum(p.numel() for p in model.parameters() if p.requires_grad))
                    # Default dtype bytes to 4 (FP32). Could be made configurable.
                    dtype_bytes = 4
                    # If MoE mode, use router to pick experts, but also consider optimizer sampling
                    if emulator_context.mode == 'moe':
                        try:
                            expert_indices, moe_active_param_count = emulator_context.route(batch_metadata={'batch_size': len(data)}, total_params=total_params)
                            
                            # For CAT optimizers, apply additional sampling within the MoE-routed parameters
                            a_t_pct = exp_config.parameters.get('a_t_pct', None)
                            if a_t_pct is not None and exp_config.optimizer_type == 'CatOptimiser':
                                # CAT samples a_t_pct of the MoE-routed parameters
                                active_param_count = int(a_t_pct * moe_active_param_count)
                            else:
                                # Baseline optimizers use all MoE-routed parameters
                                active_param_count = moe_active_param_count
                        except Exception:
                            # Fallback: use a_t_pct if available for CAT, full model for others
                            a_t_pct = exp_config.parameters.get('a_t_pct', None)
                            if a_t_pct is not None and exp_config.optimizer_type == 'CatOptimiser':
                                active_param_count = int(a_t_pct * total_params)
                            else:
                                active_param_count = total_params
                    else:
                        # For distributed/CAT flow, use optimizer a_t_pct if available
                        a_t_pct = exp_config.parameters.get('a_t_pct', None)
                        if a_t_pct is not None and exp_config.optimizer_type == 'CatOptimiser':
                            active_param_count = int(a_t_pct * total_params)
                        else:
                            # Fallback: assume full model active
                            active_param_count = total_params

                    emulator_context.record_active_set(active_param_count=active_param_count, total_params=total_params, dtype_bytes=dtype_bytes)
                    emulator_context.after_step()

                # Record metrics
                metrics_tracker.record_timing_metrics(
                    time_wall_clock_forward=forward_time,
                    time_wall_clock_backward=backward_time,
                    time_wall_clock_optimiser=opt_time
                )

                # Calculate accuracy for this batch
                with torch.no_grad():
                    # If an attention mask was provided, model outputs may be flattened
                    # across sequence/time dimensions - treat predictions accordingly.
                    if attention_mask is not None:
                        pred = output.argmax(dim=-1)
                        train_acc = (pred == target).float().mean().item()
                    else:
                        pred = output.argmax(dim=1, keepdim=True)
                        train_acc = pred.eq(target.view_as(pred)).sum().item() / len(target)

                train_losses.append(loss.item())
                train_accuracies.append(train_acc)
                epoch_flops += flops_cost

                # Record computational metrics
                peak_memory = self._get_peak_memory()
                metrics_tracker.record_compute_metrics(
                    flops_total=flops_cost,
                    flops_per_step_forward=len(data) * sum(p.numel() for p in model.parameters()),
                    flops_per_step_backward=len(data) * sum(p.numel() for p in model.parameters()),
                    mem_peak_bytes=peak_memory
                )

                # Record CAT-specific metrics if applicable
                if isinstance(optimizer, CatOptimiser):
                    metrics_tracker.record_cat_metrics(optimizer)

                # Record training metrics (per step)
                metrics_tracker.record_training_metrics(
                    step=step_count,
                    epoch=epoch,
                    train_loss=loss.item(),
                    train_acc=train_acc
                )

                # Before flushing metrics, record emulator-specific metrics (if any)
                if emulator_context:
                    em_metrics = emulator_context.finalize_step(compute_time_s=forward_time + backward_time + opt_time)
                    # Write emulator metrics into metrics tracker
                    metrics_tracker.record_emulator_metrics(
                        mem_bytes_sent_per_step=em_metrics.get('mem_bytes_sent_per_step'),
                        mem_bytes_recv_per_step=em_metrics.get('mem_bytes_recv_per_step'),
                        comm_messages_per_step=em_metrics.get('comm_messages_per_step'),
                        comm_overlap_compute_pct=em_metrics.get('comm_overlap_compute_pct'),
                        time_wall_clock_communication=em_metrics.get('time_wall_clock_communication'),
                        dependence_refreshed=em_metrics.get('dependence_refreshed'),
                        mem_bytes_sent_per_worker=em_metrics.get('mem_bytes_sent_per_worker'),
                        mem_bytes_recv_per_worker=em_metrics.get('mem_bytes_recv_per_worker'),
                        comm_messages_per_worker=em_metrics.get('comm_messages_per_worker')
                    )

                # End step timing and flush metrics for this step
                metrics_tracker.end_step()
                metrics_tracker.flush_metrics()

                step_count += 1

                # Update progress bar
                pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Acc': f'{train_acc:.3f}'
                })
            
            # Validation phase
            val_acc, val_loss = self._validate_model(model, val_loader, criterion, val_labels)
            
            # Record epoch-level metrics (final step of epoch gets validation metrics)
            final_train_loss = np.mean(train_losses)
            final_train_acc = np.mean(train_accuracies)
            
            metrics_tracker.record_training_metrics(
                step=step_count-1,  # Update the last step with validation metrics
                epoch=epoch,
                train_loss=final_train_loss,
                train_acc=final_train_acc,
                val_acc=val_acc,
                val_loss=val_loss
            )
            # Ensure epoch-level timing is captured if applicable
            metrics_tracker.end_step()
            metrics_tracker.flush_metrics()
            
            epoch_time = time.time() - epoch_start_time
            
            self.logger.info(
                f"Epoch {epoch+1}: Train Loss: {final_train_loss:.4f}, "
                f"Train Acc: {final_train_acc:.3f}, Val Acc: {val_acc:.3f}, "
                f"Time: {epoch_time:.2f}s"
            )
    
    def _validate_model(self, model: nn.Module, val_loader: DataLoader, 
                       criterion: nn.Module, val_labels: torch.Tensor) -> Tuple[float, float]:
        """Validate model and return accuracy and loss."""
        model.eval()
        val_losses = []
        all_predictions = []
        all_targets = []
        with torch.no_grad():
            for batch in val_loader:
                if isinstance(batch, (list, tuple)) and len(batch) == 3:
                    data, attention_mask, target = batch
                    data = data.to(self.device)
                    attention_mask = attention_mask.to(self.device)
                    target = target.to(self.device)
                    try:
                        output = model(data, attention_mask=attention_mask)
                    except TypeError:
                        output = model(data)
                    val_loss = criterion(output.view(-1, output.size(-1)), target.view(-1))
                    pred = output.argmax(dim=-1)
                    all_predictions.extend(pred.cpu().numpy().flatten())
                    all_targets.extend(target.cpu().numpy().flatten())
                elif isinstance(batch, (list, tuple)) and len(batch) == 2:
                    data, target = batch
                    data = data.to(self.device)
                    target = target.to(self.device)
                    output = model(data)
                    val_loss = criterion(output, target)
                    pred = output.argmax(dim=1)
                    all_predictions.extend(pred.cpu().numpy())
                    all_targets.extend(target.cpu().numpy())
                else:
                    raise ValueError(f"Unexpected batch format in validation: {type(batch)}, len={len(batch) if hasattr(batch, '__len__') else 'N/A'}")
                val_losses.append(val_loss.item())
        model.train()
        val_acc = accuracy_score(all_targets, all_predictions)
        avg_val_loss = np.mean(val_losses)
        return val_acc, avg_val_loss
    
    def _get_peak_memory(self) -> int:
        """Get peak memory usage in bytes."""
        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated()
        else:
            # For CPU, this is a rough estimate
            import psutil
            process = psutil.Process()
            return process.memory_info().rss
    
    def run_experiment_suite(self, 
                           model_configs: List[Dict[str, Any]],
                           dataset_configs: List[Dict[str, Any]],
                           optimizer_configs: List[Dict[str, Any]],
                           epochs: int = 10,
                           repeats: int = 1,
                           emulator_config: Optional[Dict[str, Any]] = None) -> List[str]:
        """
        Run a suite of experiments with all combinations of configurations.
        
        Args:
            model_configs: List of model configuration dictionaries
            dataset_configs: List of dataset configuration dictionaries  
            optimizer_configs: List of optimizer configuration dictionaries
            epochs: Number of epochs per experiment
            repeats: Number of repetitions per configuration
        
        Returns:
            List of experiment folder paths
        """
        experiment_paths = []
        
        total_experiments = len(model_configs) * len(dataset_configs) * len(optimizer_configs) * repeats
        self.logger.info(f"Starting experiment suite: {total_experiments} total experiments")
        
        for model_config in model_configs:
            for dataset_config in dataset_configs:
                for optimizer_config in optimizer_configs:
                    for repeat_id in range(1, repeats + 1):
                        exp_path = self.run_experiment(
                            model_fn=model_config['model_fn'],
                            dataset_fn=dataset_config['dataset_fn'],
                            optimizer_config=optimizer_config,
                            epochs=epochs,
                            dataset_name=dataset_config['name'],
                            model_name=model_config['name'],
                            repeat_id=repeat_id,
                            emulator_config=emulator_config
                        )
                        experiment_paths.append(exp_path)
                            
        
        self.logger.info(f"Experiment suite completed. {len(experiment_paths)} experiments successful.")
        return experiment_paths
