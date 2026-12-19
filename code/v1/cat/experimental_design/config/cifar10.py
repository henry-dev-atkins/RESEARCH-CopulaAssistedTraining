"""
Configuration for CIFAR-10 dataset experiments.
"""

import torch
from torchvision.datasets import CIFAR10
from torch.utils.data import DataLoader, TensorDataset

from .utils import BaseExperimentConfig, CIFAR10MLP, create_common_optimizers, create_analysis_config


class CIFAR10Config(BaseExperimentConfig):
    """Configuration for CIFAR-10 dataset experiments."""
    
    def __init__(self):
        super().__init__()
        self.dataset_name = "CIFAR10_MLP_512"
        self.model_variant = {
            "name": "CIFAR10MLP",
            "epochs": 100,
            "model_fn": lambda: CIFAR10MLP(512),
            "repeats": 1
        }
        self.optimizers = create_common_optimizers(
            lrs=[0.1], # , 0.15, 0.2 0.01, 0.05, 
            a_ts=[0.01], #, 0.1, 0.5, 0.9, 0.99
            T0s=[5, 50],
        )
        self.analysis_config = create_analysis_config(
            dataset_name=self.dataset_name,
            time_budget=3600.0,  # 1 hour
            steps_budget=5000,
        )
    
    def get_data_loader(self):
        """Load CIFAR-10 dataset as full batch."""
        train = CIFAR10(root="./data", train=True, download=True)
        test = CIFAR10(root="./data", train=False, download=True)

        x_train = torch.from_numpy(train.data.transpose(0, 3, 1, 2)).float() / 255.0
        y_train = torch.tensor(train.targets, dtype=torch.long)
        x_test = torch.from_numpy(test.data.transpose(0, 3, 1, 2)).float() / 255.0
        y_test = torch.tensor(test.targets, dtype=torch.long)

        train_ds = TensorDataset(x_train, y_train)
        test_ds = TensorDataset(x_test, y_test)

        train_loader = DataLoader(train_ds, batch_size=len(train_ds), shuffle=False)
        test_loader = DataLoader(test_ds, batch_size=len(test_ds), shuffle=False)
        return train_loader, test_loader, y_test
    
    def get_data_loader_minibatch(self, batch_size: int = 256):
        """Load CIFAR-10 dataset as minibatch (for OOM errors)."""
        from torchvision import transforms
        
        transform = transforms.ToTensor()
        train = CIFAR10(root="./data", train=True, download=True, transform=transform)
        test = CIFAR10(root="./data", train=False, download=True, transform=transform)

        train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
        test_loader = DataLoader(test, batch_size=1024, shuffle=False, num_workers=2, pin_memory=True)

        y_test = torch.tensor(test.targets, dtype=torch.long)
        return train_loader, test_loader, y_test


# Create default configuration instance
cifar10_config = CIFAR10Config()