"""
Configuration for ImageNet dataset experiments with ResNet50.
Follows the same patterns as other dataset configurations in this project.
"""

import torch
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from typing import Tuple

from .utils import BaseExperimentConfig, create_common_optimizers, create_analysis_config


class ImageNetConfig(BaseExperimentConfig):
    """Configuration for ImageNet dataset experiments with ResNet18."""

    def __init__(self):
        super().__init__()
        self.dataset_name = "ImageNet_ResNet18"
        self.model_variant = {
            "name": "ResNet18",
            "epochs": 10,
            "model_fn": lambda: models.resnet18(num_classes=1000, weights=None),
            "repeats": 1
        }
        self.optimizers = create_common_optimizers(
            lrs=[0.05, 0.1, 0.15],
            a_ts=[0.01],
            T0s=[4004*3],
            r_MAX=[1]
        )
        self.analysis_config = create_analysis_config(
            dataset_name=self.dataset_name,
            time_budget=7200.0,
            steps_budget=1000,
            targets={
                "val_acc_30": {"metric": "val_acc", "threshold": 0.30},
                "val_acc_50": {"metric": "val_acc", "threshold": 0.50},
                "val_acc_70": {"metric": "val_acc", "threshold": 0.70},
            }
        )
    
    def get_data_loader(self, batch_size: int = 256, num_workers: int = 2) -> Tuple[DataLoader, DataLoader, torch.Tensor]:
        """
        Load ImageNet dataset with standard preprocessing for ResNet50.
        Uses train data split for both train/val due to validation folder structure complexity.
        
        Args:
            batch_size: Batch size for training (default 256 is reasonable for most GPUs)
            
        Returns:
            Tuple of (train_loader, val_loader, val_labels)
        """
        # Standard ImageNet preprocessing for ResNet50
        train_transform = transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        val_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        # Load full training dataset
        full_dataset = datasets.ImageFolder(
            root="./data/imagenet/Data/CLS-LOC/train",
            transform=train_transform
        )
        
        # Split into train and validation (80/20 split)
        train_size = int(0.8 * len(full_dataset))
        val_size = len(full_dataset) - train_size
        
        train_dataset, val_dataset = torch.utils.data.random_split(
            full_dataset, [train_size, val_size],
            generator=torch.Generator().manual_seed(42)  # For reproducibility
        )
        
        # Apply validation transform to validation split
        val_dataset.dataset = datasets.ImageFolder(
            root="./data/imagenet/Data/CLS-LOC/train",
            transform=val_transform
        )
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset, 
            batch_size=batch_size, 
            shuffle=True, 
            num_workers=num_workers,  # Increased for ImageNet
            pin_memory=True,
            persistent_workers=True  # Keep workers alive between epochs
        )
        
        val_loader = DataLoader(
            val_dataset, 
            batch_size=batch_size, 
            shuffle=False, 
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=True
        )
        
        # Extract validation labels for metrics (sample a subset for efficiency)
        val_labels = torch.tensor([val_dataset[i][1] for i in range(min(1000, len(val_dataset)))], dtype=torch.long)
        
        return train_loader, val_loader, val_labels


# Create default configuration instance
imagenet_config = ImageNetConfig()