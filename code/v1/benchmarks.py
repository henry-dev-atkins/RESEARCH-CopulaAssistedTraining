"""
USAGE:
    python full_benchmarks.py

OUTPUT STRUCTURE:
    experiments/
    ├── Iris_param_test_v7/                # Dataset folder
    │   ├── opt=CatOptimiser__lr=0.05__... # Individual experiment folders
    │   │   ├── config.json                # Experiment configuration
    │   │   └── log.csv                    # Training metrics per epoch
    │   └── ...
    ├── MNIST_fullbatch/
    └── ...
"""

import os
import argparse
from typing import List, Dict, Any
from pathlib import Path

from analyse_results_folder import analyze_results_folder

from cat.experiment_framework import ExperimentRunner
from cat.experimental_design.config.iris import iris_config
from cat.experimental_design.config.mnist import mnist_config
from cat.experimental_design.config.fmnist import fmnist_config
from cat.experimental_design.config.cifar10 import cifar10_config
from cat.experimental_design.config.covertype import covertype_config
from cat.experimental_design.config.resnet import resnet50_config
from cat.experimental_design.config.imagenet import imagenet_config
from cat.experimental_design.config.wikitext2_tiny_transformer import wikitext2_tiny_transformer_config
from cat.experimental_design.config.utils import BaseExperimentConfig
#from cat.experimental_design.config.distributed_emulator_suite import distributed_emulator_suite
from cat.experimental_design.config.moe import moe_config


AVAILABLE_CONFIGS = {
        'iris': iris_config,
        'mnist': mnist_config,
        'fmnist': fmnist_config,
        'cifar10': cifar10_config,
        'covertype': covertype_config,
        'resnet50_cifar10': resnet50_config,
        'wikitext2_tiny_transformer': wikitext2_tiny_transformer_config,
        'moe_emulator_suite': moe_config,
        'imagenet': imagenet_config,
        }

EXPERIMENTS_TO_RUN = [
                            #'mnist',
                            #'fmnist',
                            'cifar10',
                            #'resnet50_cifar10',
                            #'moe_emulator_suite',
                            #'wikitext2_tiny_transformer',
                            #'imagenet'
                        ]


def convert_old_config_to_new_format(old_config: BaseExperimentConfig) -> Dict[str, Any]:
    """
    Convert old-style BaseExperimentConfig to new ExperimentRunner format.

    Args:
        old_config: Old configuration object

    Returns:
        Dictionary with model_configs, dataset_configs, optimizer_configs
    """
    dataset_config = old_config.get_dataset_config()
    model_config = old_config.get_model_config()
    optimizers = old_config.get_optimizers()
    
    model_configs = [{
        'name': model_config.get('name', 'Unknown'),
        'model_fn': model_config['model_fn']
        }]
    dataset_configs = [{
        'name': dataset_config['name'],
        'dataset_fn': dataset_config['loader_fn']
        }]
    optimizer_configs = []
    for opt in optimizers:
        params = opt['params'].copy()
        if 'estimator_type' in params:
            estimator_type = params.pop('estimator_type')
            
            if hasattr(estimator_type, '__name__'):
                if estimator_type.__name__ in ['LowRankEstimator', 'RankOneEstimator']:
                    # This is a CAT optimizer
                    optimizer_configs.append({
                        'type': 'CatOptimiser',
                        'params': params
                        })
                elif estimator_type.__name__ == 'Adam':
                    optimizer_configs.append({
                        'type': 'Adam',
                        'params': {'lr': params.get('lr', 0.001)}
                        })
                elif estimator_type.__name__ == 'SGD':
                    optimizer_configs.append({
                        'type': 'SGD', 
                        'params': {
                            'lr': params.get('lr', 0.01),
                            'momentum': params.get('momentum', 0.0)
                        }
                        })
                else:
                    # Throw a tantrum if unknown
                    raise ValueError(f"Unknown estimator_type: {estimator_type.__name__}")
            else:
                # Throw a tantrum if unknown
                raise ValueError(f"estimator_type is not a class: {estimator_type}")
        else:
            # Throw a tantrum if unknown
            raise ValueError("Optimizer config missing 'estimator_type'")
    
    return {
            'model_configs': model_configs,
            'dataset_configs': dataset_configs,
            'optimizer_configs': optimizer_configs,
            'epochs': model_config.get('epochs', 10),
        'repeats': model_config.get('repeats', 1),
        'emulator_config': getattr(old_config, 'emulator_config', None)
            }


def run_experiment(
                config_name: str, 
                old_config: Any, 
                base_save_dir: str = "experiments"
                ) -> List[str]:
    """
    Run experiments using the ExperimentRunner format.
    
    Args:
        config_name: Name of the configuration (e.g., 'iris', 'mnist')
        old_config: Configuration object or list of configurations
        base_save_dir: Base directory for saving experiments

    Returns:
        List of experiment folder paths
    """
    if isinstance(old_config, list):
        # Handle list of configurations (e.g., emulator suites)
        experiment_paths = []
        runner = ExperimentRunner(base_save_dir=base_save_dir)
        for config in old_config:
            experiment_path = runner.run_experiment(
                model_fn=lambda: config['model_architecture'],
                dataset_fn=lambda: config['dataset'],
                optimizer_config={
                    'type': config['optimizer_type'],
                    'params': config['parameters']
                },
                epochs=config['epochs'],
                dataset_name=config['dataset'],
                model_name=config['model_architecture'],
                repeat_id=config['repeat_id']
            )
            experiment_paths.append(experiment_path)
        print(f"\nCompleted {len(experiment_paths)} experiments for {config_name}")
        print(f"Results saved to: {base_save_dir}")
        return experiment_paths

    # Handle old-style BaseExperimentConfig
    converted_config = convert_old_config_to_new_format(old_config)
    runner = ExperimentRunner(base_save_dir=base_save_dir)
    experiment_paths = runner.run_experiment_suite(
        model_configs=converted_config['model_configs'],
        dataset_configs=converted_config['dataset_configs'],
        optimizer_configs=converted_config['optimizer_configs'],
        epochs=converted_config['epochs'],
        repeats=converted_config['repeats'],
        emulator_config=converted_config.get('emulator_config')
    )

    print(f"\nCompleted {len(experiment_paths)} experiments for {config_name}")
    print(f"Results saved to: {base_save_dir}")

    return experiment_paths


def main():
    """
    Main execution function - runs all benchmark experiments in new format.
    
    Args:
        experiments_override: Optional list of experiments to run (overrides default)
        skip_confirmation: If True, skip user confirmation prompt
    """
    print(f"PLANNED EXPERIMENTS: {EXPERIMENTS_TO_RUN}")
    
    all_experiment_paths = {}
    for experiment_name in EXPERIMENTS_TO_RUN:
        if experiment_name not in AVAILABLE_CONFIGS:
            raise ValueError(f"Experiment '{experiment_name}' not recognized.")
        
        config = AVAILABLE_CONFIGS[experiment_name]
        experiment_paths = run_experiment(
                                        config_name=experiment_name,
                                        old_config=config,
                                        base_save_dir="experiments"
                                        )
        all_experiment_paths[experiment_name] = experiment_paths

    print(f"\n{'='*80}")
    print("FINAL EXPERIMENT SUMMARY")
    print(f"{'='*80}")
    
    total_experiments = 0
    for exp_name, paths in all_experiment_paths.items():
        print(f"{exp_name:20} | {len(paths):3d} experiments")
        total_experiments += len(paths)
    
    print(f"{'':20} | {'---':>3}")
    print(f"{'TOTAL':20} | {total_experiments:3d} experiments")
    
    # Print some example paths for verification
    if all_experiment_paths:
        print("\nExample experiment paths:")
        for exp_name, paths in list(all_experiment_paths.items())[:2]:
            if paths:
                print(f"  {exp_name}: {paths[0]}")
                if len(paths) > 1:
                    print(f"  {' ' * len(exp_name)}  {paths[1]}")
                    if len(paths) > 2:
                        print(f"  {' ' * len(exp_name)}  ... ({len(paths)-2} more)")

    print("\nRunning analysis for generated experiment results...")
    for exp_name, paths in all_experiment_paths.items():
        if not paths:
            raise ValueError(f"No experiment paths found for '{exp_name}'")

        parent_dirs = sorted({str(Path(p).parent) for p in paths})
        for parent in parent_dirs:
            print(f"  Analyzing results folder for '{exp_name}': {parent}")
            analysis_results = analyze_results_folder(results_folder=parent)
            if isinstance(analysis_results, dict):
                out_dir = analysis_results.get('output_directory') or analysis_results.get('output_dir')
                print(f"    Analysis complete. Output directory: {out_dir}")
            else:
                print(f"    Analysis complete. Result: {analysis_results}")
            


if __name__ == "__main__":
    main()