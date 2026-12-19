"""
Configuration for CIFAR-10 ResNet experiments.
"""

import torch
from torchvision.datasets import CIFAR10
from torchvision import models, transforms
from torch.utils.data import DataLoader, TensorDataset

from .utils import BaseExperimentConfig, create_common_optimizers, create_analysis_config
from cat.emulator import DistributedEmulator, MoEEmulator

class CIFAR10MoECNNConfig(BaseExperimentConfig):
	def __init__(self):
		super().__init__()
		self.dataset_name = "CIFAR10_MoE_CNN"
		self.model_variant = {
			"name": "MoE_CNN",
			"epochs": 20,
			"model_fn": lambda: models.resnet18(num_classes=10, pretrained=False),
			"repeats": 3
		}
		self.optimizers = create_common_optimizers(
			lrs=[0.01, 0.1, 0.15, 0.2, 0.25, 0.3],
            a_ts=[0.01, 0.1],
			T0s=[5, 10, 50,],
		)
		self.analysis_config = create_analysis_config(
			dataset_name=self.dataset_name,
			time_budget=3600.0/15,  # 15mins
			steps_budget=5000,
		)
		# Emulator configuration
		self.emulator_config = {
			"distributed": {
				"enabled": True,
				"N_vw": 10,  # Number of virtual workers
				"ZeRO_mode": "ZeRO-2",  # ZeRO mode
				"latency": 0.1,  # Latency in ms
				"bandwidth": 1e9,  # Bandwidth in bytes/sec
				"overlap_compute_pct": 50,  # Overlap percentage
			},
			"moe": {
				"enabled": True,
				"router": "top-2",  # Routing strategy
				"capacity_factor": 1.5,  # Capacity factor
				"num_experts": 10,  # Number of experts
				"staleness": 1,  # Staleness parameter
			},
		}

	def get_data_loader(self, batch_size: int = 10000):
		"""Load CIFAR-10 dataset as minibatch for MoE_CNN."""
		transform = transforms.Compose([
			transforms.ToTensor(),
			transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
			])
		train = CIFAR10(root="./data", train=True, download=True, transform=transform)
		test = CIFAR10(root="./data", train=False, download=True, transform=transform)
		# Pin 2 workers to perform bacth prep in advance. There shoudl always  be a batch waiting!
		train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
		test_loader = DataLoader(test, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
		return train_loader, test_loader, torch.tensor(test.targets, dtype=torch.long)

# Create default configuration instance
moe_config = CIFAR10MoECNNConfig()