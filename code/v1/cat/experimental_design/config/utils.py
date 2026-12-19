"""
Shared utilities and base configurations for all experiments.
Contains common models, optimizers, and utility functions.
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import itertools

from cat.CAT import CatOptimiser as CAT, LowRankEstimator


class BaseExperimentConfig:
    """Base class for experiment configurations."""
    
    def __init__(self):
        self.dataset_name = None
        self.model_variant = None
        self.optimizers = None
        self.analysis_config = None
    
    def get_dataset_config(self):
        """Return dataset configuration dictionary."""
        return {"name": self.dataset_name, "loader_fn": self.get_data_loader}
    
    def get_model_config(self):
        """Return model configuration dictionary."""
        return self.model_variant
    
    def get_optimizers(self):
        """Return list of optimizer configurations."""
        return self.optimizers
    
    def get_data_loader(self):
        """Override in subclasses to return dataset-specific loader."""
        raise NotImplementedError("Subclasses must implement get_data_loader")
    
    def get_analysis_config(self):
        """Return analysis configuration for this dataset."""
        return self.analysis_config


# Common Models
class SimpleMLP(nn.Module):
    """Simple MLP for MNIST/Fashion-MNIST."""
    def __init__(self, hidden_size):
        super().__init__()
        self.fc1 = nn.Linear(784, hidden_size)
        self.fc2 = nn.Linear(hidden_size, 10)

    def forward(self, x):
        x = x.view(-1, 784)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


class IrisMLP(nn.Module):
    """MLP for Iris dataset."""
    def __init__(self, hidden_size: int = 16):
        super().__init__()
        self.fc1 = nn.Linear(4, hidden_size)
        self.fc2 = nn.Linear(hidden_size, 3)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        return self.fc2(x)


class CIFAR10MLP(nn.Module):
    """MLP for CIFAR-10 dataset."""
    def __init__(self, hidden_size: int = 512):
        super().__init__()
        self.fc1 = nn.Linear(3 * 32 * 32, hidden_size)
        self.fc2 = nn.Linear(hidden_size, 10)

    def forward(self, x):
        x = x.view(-1, 3 * 32 * 32)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


class CovertypeMLP(nn.Module):
    """MLP for Covertype dataset."""
    def __init__(self, hidden_size: int = 128):
        super().__init__()
        self.fc1 = nn.Linear(54, hidden_size)
        self.fc2 = nn.Linear(hidden_size, 7)  # classes 0..6 after remap

    def forward(self, x):
        x = F.relu(self.fc1(x))
        return self.fc2(x)


# Common utility functions
def make_full_batch(train, test):
    """Convert datasets to full batch loaders."""
    x_train = train.data.float().unsqueeze(1) / 255.0
    y_train = train.targets
    x_test = test.data.float().unsqueeze(1) / 255.0
    y_test = test.targets
    train_dataset = TensorDataset(x_train, y_train)
    test_dataset = TensorDataset(x_test, y_test)
    train_loader = DataLoader(train_dataset, batch_size=len(train_dataset), shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=len(test_dataset), shuffle=False)
    return train_loader, test_loader, y_test


def create_common_optimizers(lrs=[0.05], a_ts=[0.01], T0s=[5, 25, 50], r_MAX=[1]):
    """Create common optimizer configurations."""
    estimators = [LowRankEstimator]
    estimator_params = {
        LowRankEstimator: {
            'r_max': r_MAX # , 2, 4, 8, 16
        }
    }

    optimizers = []
    for lr in lrs:
        for estimator in estimators:
            estimator_inputs = estimator_params.get(estimator, {})
            if estimator_inputs:
                names, values_lists = zip(*estimator_inputs.items())
            else:
                names, values_lists = (), ()
            for vals in itertools.product(*values_lists) if values_lists else [()]:
                extra_kwargs = dict(zip(names, vals))
                for a_t in a_ts:
                    for T0 in T0s:
                        params = {
                            "lr": lr,
                            "a_t_pct": a_t,
                            "T0_input": T0,
                            "estimator_type": estimator,
                            "debug": False,
                        }
                        params.update(extra_kwargs)

                        optimizers.append({
                            "opt_fn": lambda params, estimator=estimator, **kwargs:
                                        CAT(params, **kwargs),
                            "params": params
                        })
        
        # Add baseline optimizers (capture lr in closure properly)
        optimizers.append({
            "opt_fn": lambda params, lr=lr, **kwargs: torch.optim.Adam(params, lr=lr),
            "params": {"lr": lr, "estimator_type": torch.optim.Adam}
        })
        optimizers.append({
            "opt_fn": lambda params, lr=lr, **kwargs: torch.optim.SGD(params, lr=lr),
            "params": {"lr": lr, "momentum": 0.9, "estimator_type": torch.optim.SGD}
        })
    
    return optimizers


def create_analysis_config(dataset_name, time_budget=1800.0, steps_budget=2000, targets=None):
    """Create analysis configuration for a dataset."""
    if targets is None:
        if "Iris" in dataset_name:
            targets = {
                "val_acc_80": {"metric": "val_acc", "threshold": 0.80},
                "val_acc_90": {"metric": "val_acc", "threshold": 0.90},
                "val_acc_95": {"metric": "val_acc", "threshold": 0.95},
            }
        elif "MNIST" in dataset_name or "FMNIST" in dataset_name:
            targets = {
                "val_acc_90": {"metric": "val_acc", "threshold": 0.90},
                "val_acc_95": {"metric": "val_acc", "threshold": 0.95},
                "val_acc_98": {"metric": "val_acc", "threshold": 0.98},
            }
        elif "CIFAR" in dataset_name:
            targets = {
                "val_acc_70": {"metric": "val_acc", "threshold": 0.70},
                "val_acc_80": {"metric": "val_acc", "threshold": 0.80},
                "val_acc_85": {"metric": "val_acc", "threshold": 0.85},
            }
        else:
            targets = {
                "val_acc_80": {"metric": "val_acc", "threshold": 0.80},
                "val_acc_90": {"metric": "val_acc", "threshold": 0.90},
            }
    
    return {
        "fixed_time_budget": time_budget,
        "fixed_steps_budget": steps_budget,
        "targets": targets
    }