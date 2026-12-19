"""
Configuration for Fashion-MNIST dataset experiments.
"""

import torch
from torchvision import datasets, transforms

from .utils import BaseExperimentConfig, SimpleMLP, make_full_batch, create_common_optimizers, create_analysis_config


class FashionMNISTConfig(BaseExperimentConfig):
    """Configuration for Fashion-MNIST dataset experiments."""
    
    def __init__(self):
        super().__init__()
        self.dataset_name = "FMNIST_MLP_25"
        self.model_variant = {
            "name": "SimpleMLP25",
            "epochs": 100,
            "model_fn": lambda: SimpleMLP(25),
            "repeats": 5
            }
        self.optimizers = create_common_optimizers(
            lrs=[0.01, 0.05, 0.1, 0.15, 0.2],
            a_ts=[0.01, 0.1, 0.5, 0.9, 0.99],
            T0s=[5, 50],
        )
        self.analysis_config = create_analysis_config(
            dataset_name=self.dataset_name,
            time_budget=1800.0,  # 30 minutes
            steps_budget=2000,
        )
    
    def get_data_loader(self):
        """Load Fashion-MNIST dataset as full batch."""
        transform = transforms.ToTensor()
        train = datasets.FashionMNIST(root='./data', train=True, download=True, transform=transform)
        test = datasets.FashionMNIST(root='./data', train=False, download=True, transform=transform)
        return make_full_batch(train, test)


# Create default configuration instance
fmnist_config = FashionMNISTConfig()