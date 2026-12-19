"""
Configuration for Covertype dataset experiments.
"""

import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import fetch_covtype
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .utils import BaseExperimentConfig, CovertypeMLP, create_common_optimizers, create_analysis_config


class CovertypeConfig(BaseExperimentConfig):
    """Configuration for Covertype dataset experiments."""
    
    def __init__(self):
        super().__init__()
        self.dataset_name = "Covertype_fullbatch_v1"
        self.model_variant = {
            "name": "CovertypeMLP",
            "epochs": 20,
            "model_fn": lambda: CovertypeMLP(128),
            "repeats": 1
        }
        self.optimizers = create_common_optimizers(
            lrs=[0.05],
            a_ts=[0.01],
            T0s=[5, 25, 50]
        )
        self.analysis_config = create_analysis_config(
            dataset_name=self.dataset_name,
            time_budget=1800.0,  # 30 minutes
            steps_budget=2000,
        )
    
    def get_data_loader(self, test_size: float = 0.2, random_state: int = 42, standardize: bool = True):
        """Load Covertype dataset as full batch."""
        cov = fetch_covtype()
        X = cov.data.astype("float32")
        y = cov.target.astype("int64") - 1  # original labels 1..7 -> 0..6

        if standardize:
            X = StandardScaler().fit_transform(X).astype("float32")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
        test_ds = TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test))

        train_loader = DataLoader(train_ds, batch_size=len(train_ds), shuffle=False)
        test_loader = DataLoader(test_ds, batch_size=len(test_ds), shuffle=False)
        y_test = torch.from_numpy(y_test)
        return train_loader, test_loader, y_test
    
    def get_data_loader_minibatch(self, batch_size: int = 2048, test_batch_size: int = 8192):
        """Load Covertype dataset as minibatch (for OOM errors)."""
        cov = fetch_covtype()
        X = cov.data.astype("float32")
        y = cov.target.astype("int64") - 1
        X = StandardScaler().fit_transform(X).astype("float32")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
        test_ds = TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test))

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
        test_loader = DataLoader(test_ds, batch_size=test_batch_size, shuffle=False, num_workers=2, pin_memory=True)

        y_test = torch.from_numpy(y_test)
        return train_loader, test_loader, y_test


# Create default configuration instance
covertype_config = CovertypeConfig()