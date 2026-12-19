"""
Configuration for CIFAR-10 ResNet experiments.
"""

import torch
from torchvision.datasets import CIFAR10
from torchvision import models, transforms
from torch.utils.data import DataLoader, TensorDataset

from .utils import BaseExperimentConfig, create_common_optimizers, create_analysis_config

class CIFAR10ResNet50Config(BaseExperimentConfig):
	def __init__(self):
		super().__init__()
		self.dataset_name = "CIFAR10_ResNet50"
		self.model_variant = {
			"name": "ResNet50",
			"epochs": 100,
			"model_fn": lambda: models.resnet50(num_classes=10, pretrained=False),
			"repeats": 1
		}
		self.optimizers = create_common_optimizers(
			lrs=[0.01, 0.05, 0.1, 0.25],
			a_ts=[0.01, 0.1,],
			T0s=[100, 250], # 50, 100,
		)
		self.analysis_config = create_analysis_config(
			dataset_name=self.dataset_name,
			time_budget=3600.0/15,  # 15mins
			steps_budget=5000,
		)

	#def get_data_loader(self):
	#	"""Load CIFAR-10 dataset as full batch with normalization for ResNet."""
	#	transform = transforms.Compose([
	#									transforms.ToTensor(),
	#									transforms.Normalize(
	#														(0.4914, 0.4822, 0.4465), 
	#														(0.2023, 0.1994, 0.2010))
	#														]
	#									)
	#	train = CIFAR10(root="./data", train=True, download=True, transform=transform)
	#	test = CIFAR10(root="./data", train=False, download=True, transform=transform)
	#	x_train = torch.stack([img for img, _ in train])
	#	y_train = torch.tensor(train.targets, dtype=torch.long)
	#	x_test = torch.stack([img for img, _ in test])
	#	y_test = torch.tensor(test.targets, dtype=torch.long)
	#	train_ds = TensorDataset(x_train, y_train)
	#	test_ds = TensorDataset(x_test, y_test)
	#	train_loader = DataLoader(train_ds, batch_size=len(train_ds), shuffle=True, num_workers=2, pin_memory=True)
	#	test_loader = DataLoader(test_ds, batch_size=len(test_ds), shuffle=True, num_workers=2, pin_memory=True)
	#	return train_loader, test_loader, y_test

	def get_data_loader(self, batch_size: int = 10000):
		"""Load CIFAR-10 dataset as minibatch for ResNet."""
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
resnet50_config = CIFAR10ResNet50Config()
