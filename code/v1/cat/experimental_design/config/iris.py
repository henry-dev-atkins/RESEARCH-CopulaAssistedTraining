"""
Configuration for Iris dataset experiments.
"""

import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from .utils import BaseExperimentConfig, IrisMLP, create_common_optimizers, create_analysis_config


class IrisConfig(BaseExperimentConfig):
    """Configuration for Iris dataset experiments."""
    
    def __init__(self):
        super().__init__()
        self.dataset_name = "iris"
        self.model_variant = {
            "name": "IrisMLP",
            "epochs": 50,
            "model_fn": lambda: IrisMLP(25),
            "repeats": 3
            }
        self.optimizers = create_common_optimizers(
            lrs=[0.05, 0.1],
            a_ts=[0.01],
            T0s=[5, 50]
            )
        self.analysis_config = create_analysis_config(
            dataset_name=self.dataset_name,
            time_budget=10.0,  # 10s (Iris trains quickly)
            steps_budget=500,   # Lower step budget for Iris
            )
    
    def get_data_loader(self, test_size: float = 0.2, random_state: int = 42):
        """Load Iris dataset as DataLoaders."""
        iris = load_iris()
        X = iris.data.astype("float32")
        y = iris.target.astype("int64")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state,
            stratify=y
        )
        batch_size:int = len(X_train)
        # Create tensor datasets
        train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
        test_ds = TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test))
        
        # Create data loaders with proper batch sizes for training
        train_loader = DataLoader(train_ds, batch_size=10000, shuffle=True)
        test_loader = DataLoader(test_ds, batch_size=len(test_ds), shuffle=False)  # Full batch for validation
        
        y_test = torch.from_numpy(y_test)
        return train_loader, test_loader, y_test


# Create default configuration instance
iris_config = IrisConfig()