import math
import time
from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms, models
from torch.optim import AdamW
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from collections import Counter
import pickle
import os
import re

from datasets import load_dataset

from experiment_log import Metrics
from CAT import CatOptimiser, LowRankEstimator, ZeroEstimator, Selector
from flop_counting import compute_forward_flops
from benchmark_optimisers import ShampooOptimizer, KFACOptimizer, make_galore_adamw
from galore_torch import GaLoreAdamW as _GaLoreAdamW  # type: ignore[attr-defined]


device = torch.device("cuda")

def trunc_normal_(tensor, mean=0., std=1., a=-2., b=2.):
    """Truncated normal initialization (used for ViT weight initialization)."""
    def norm_cdf(x):
        return (1. + math.erf(x / math.sqrt(2.))) / 2.

    with torch.no_grad():
        l = norm_cdf((a - mean) / std)
        u = norm_cdf((b - mean) / std)
        tensor.uniform_(2 * l - 1, 2 * u - 1)
        tensor.erfinv_()
        tensor.mul_(std * math.sqrt(2.))
        tensor.add_(mean)
        tensor.clamp_(min=a, max=b)
        return tensor

# Monkey patch to torch.nn.init
torch.nn.init.trunc_normal_ = trunc_normal_

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD  = (0.2470, 0.2435, 0.2616)

def accuracy(logits, targets, topk=(1,)):
    with torch.no_grad():
        maxk = max(topk)
        batch_size = targets.size(0)

        _, pred = logits.topk(maxk, dim=1, largest=True, sorted=True)
        pred = pred.t()
        correct = pred.eq(targets.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append((correct_k / batch_size).item() * 100.0)
        return res

def get_mnist_dataloaders(data_dir="./data", batch_size=512, num_workers=0):
    train_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
        ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
        ])

    train_ds = datasets.MNIST(root=data_dir, train=True, download=True, transform=train_transform)
    test_ds = datasets.MNIST(root=data_dir, train=False, download=True, transform=test_transform)

    train_loader = DataLoader(
                            train_ds,
                            batch_size=batch_size,
                            shuffle=True,
                            num_workers=num_workers,
                            pin_memory=True,
                            )
    test_loader = DataLoader(
                            test_ds,
                            batch_size=batch_size,
                            shuffle=False,
                            num_workers=num_workers,
                            pin_memory=True,
                            )
    return train_loader, test_loader, 10

def get_fmnist_dataloaders(data_dir="./data", batch_size=512, num_workers=0):
    train_transform = transforms.Compose([
        transforms.RandomCrop(28, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
        ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
        ])

    train_ds = datasets.FashionMNIST(root=data_dir, train=True, download=True, transform=train_transform)
    test_ds = datasets.FashionMNIST(root=data_dir, train=False, download=True, transform=test_transform)

    train_loader = DataLoader(
                            train_ds,
                            batch_size=batch_size,
                            shuffle=True,
                            num_workers=num_workers,
                            pin_memory=True,
                            )
    test_loader = DataLoader(
                            test_ds,
                            batch_size=batch_size,
                            shuffle=False,
                            num_workers=num_workers,
                            pin_memory=True,
                            )
    return train_loader, test_loader, 10

def get_cifar10_dataloaders(data_dir="./data", batch_size=512, num_workers=0):

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.AutoAugment(transforms.AutoAugmentPolicy.CIFAR10),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ])

    train_ds = datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=train_transform
        )
    test_ds = datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=test_transform
        )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        )
    return train_loader, test_loader, 10

class WikiTextDataset(Dataset):
    """WikiText dataset for language modeling."""
    def __init__(self, texts, tokenizer, seq_len=128, vocab=None):
        self.seq_len = seq_len
        self.tokenizer = tokenizer
        self.vocab = vocab or {}
        
        # Tokenize and encode all texts
        self.tokens = []
        for text in texts:
            if text.strip():  # Skip empty lines
                tokens = self._tokenize_text(text)
                if len(tokens) > 1:
                    self.tokens.extend(tokens)
        
        # Create sequences without overlap for cleaner training
        self.sequences = []
        for i in range(0, len(self.tokens) - seq_len, seq_len):  # No overlap
            seq = self.tokens[i:i + seq_len + 1]
            if len(seq) == seq_len + 1:
                self.sequences.append(torch.tensor(seq, dtype=torch.long))
    
    def _tokenize_text(self, text):
        """Simple tokenization."""
        # Basic cleaning and tokenization
        text = text.lower()
        text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
        tokens = text.split()
        
        # Convert to IDs
        token_ids = []
        for token in tokens:
            if token in self.vocab:
                token_ids.append(self.vocab[token])
            else:
                token_ids.append(self.vocab.get('<unk>', 0))
        
        return token_ids
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        return self.sequences[idx]

def get_wikitext_dataloaders(data_dir="./data", batch_size=32, seq_len=128, num_workers=0, vocab_size=10000):
    """Load WikiText-2 dataset for language modeling."""
    
    # Load WikiText-2 dataset
    print("Loading WikiText-2 dataset...")
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", cache_dir=data_dir)
    
    train_texts = [item['text'] for item in dataset['train'] if item['text'].strip()]
    test_texts = [item['text'] for item in dataset['test'] if item['text'].strip()]
    
    print(f"Loaded {len(train_texts)} training texts and {len(test_texts)} test texts")
    
    # Build vocabulary from training data
    vocab_path = os.path.join(data_dir, 'wikitext_vocab.pkl')
    
    if os.path.exists(vocab_path):
        with open(vocab_path, 'rb') as f:
            vocab = pickle.load(f)
        print(f"Loaded vocabulary with {len(vocab)} tokens")
    else:
        print("Building vocabulary...")
        vocab = _build_vocabulary(train_texts, vocab_size)
        os.makedirs(data_dir, exist_ok=True)
        with open(vocab_path, 'wb') as f:
            pickle.dump(vocab, f)
        print(f"Built vocabulary with {len(vocab)} tokens")
    
    # Create datasets
    train_dataset = WikiTextDataset(train_texts, None, seq_len, vocab)
    test_dataset = WikiTextDataset(test_texts, None, seq_len, vocab)
    
    print(f"Created {len(train_dataset)} training sequences and {len(test_dataset)} test sequences")
    
    def collate_fn(batch):
        # Each item is a sequence of seq_len + 1
        # Split into input (first seq_len tokens) and target (last seq_len tokens)
        inputs = torch.stack([item[:-1] for item in batch])
        targets = torch.stack([item[1:] for item in batch])
        return inputs, targets
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )
    
    return train_loader, test_loader, len(vocab)
        
def _build_vocabulary(texts, vocab_size):
    """Build vocabulary from texts."""
    vocab = {'<pad>': 0, '<unk>': 1, '<bos>': 2, '<eos>': 3}
    
    # Count word frequencies
    word_counts = Counter()
    for text in texts:
        if text.strip():
            # Basic cleaning and tokenization
            text = text.lower()
            text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
            words = text.split()
            word_counts.update(words)
    
    # Add most frequent words to vocabulary
    for word, count in word_counts.most_common(vocab_size - len(vocab)):
        if word not in vocab:
            vocab[word] = len(vocab)
    
    return vocab


def mixup_data(x, y, alpha=0.2):
    if alpha <= 0.0:
        return x, y, 1.0

    lam = torch.distributions.Beta(alpha, alpha).sample().item()
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)

    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, (y_a, y_b), lam

def mixup_criterion(criterion, pred, targets, lam):
    y_a, y_b = targets
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def create_optimizer(model, optimizer_name:str, learning_rate:float, cat_config:dict=None, shampoo_config:dict=None, kfac_config:dict=None, galore_config:dict=None):
    if optimizer_name.lower() == "adamw":
        return AdamW(
                    model.parameters(),
                    lr=learning_rate,
                    betas=(0.9, 0.95),
                )
    elif optimizer_name.lower() == "sgd":
        return torch.optim.SGD(
                    model.parameters(),
                    lr=learning_rate,
                    #momentum=0.9,
                )
    elif optimizer_name.lower() == "muon":
        raise NotImplementedError("Muon optimizer not implemented yet")
    
    elif optimizer_name.lower() == "shampoo":
        # Shampoo optimizer with sensible defaults
        config = shampoo_config or {}
        return ShampooOptimizer(
                    model.parameters(),
                    lr=learning_rate,
                    momentum=config.get('momentum', 0.9),
                    epsilon=config.get('epsilon', 1e-4),
                    update_freq=config.get('update_freq', 1),
                    precond_decay=config.get('precond_decay', 0.99),
                    weight_decay=config.get('weight_decay', 0.0),
                )
    
    elif optimizer_name.lower() == "kfac":
        # K-FAC optimizer - requires model, not just parameters
        config = kfac_config or {}
        return KFACOptimizer(
                    model,
                    lr=learning_rate,
                    momentum=config.get('momentum', 0.9),
                    stat_decay=config.get('stat_decay', 0.95),
                    damping=config.get('damping', 1e-3),
                    weight_decay=config.get('weight_decay', 0.0),
                    update_freq=config.get('update_freq', 1),
                )
    
    elif optimizer_name.lower() == "galore":
        # GaLore optimizer - requires special param groups for 2D tensors
        config = galore_config or {}
        rank = config.get('rank', 16)
        update_proj_gap = config.get('update_proj_gap', 50)
        scale = config.get('scale', 0.25)
        proj_type = config.get('proj_type', 'std')
        
        galore_params = {'rank': rank, 'update_proj_gap': update_proj_gap, 'scale': scale, 'proj_type': proj_type}
        param_groups = [
            {'params': [p for p in model.parameters() if p.dim() == 2 and p.requires_grad], **galore_params},
            {'params': [p for p in model.parameters() if p.dim() != 2 and p.requires_grad]},
        ]
        return make_galore_adamw(param_groups, lr=learning_rate)
                    
    elif optimizer_name.lower() == "cat":
        if cat_config is None: raise ValueError("cat_config must be provided for CAT optimiser")
        if cat_config['estimator_type'] == 'LRE':
            _est = LowRankEstimator
        elif cat_config['estimator_type'] == 'ZERO':
            _est = ZeroEstimator
        else:
            raise ValueError(f"Unknown estimator type: {cat_config['estimator_type']}")
        if cat_config['selector'] == 'RANDOM':
            selector = Selector.RANDOM
        elif cat_config['selector'] == 'MIN_VAR':
            selector = Selector.MIN_VAR
        elif cat_config['selector'] == 'MAX_VAR':
            selector = Selector.MAX_VAR
        else:
            raise ValueError(f"Unknown selector type: {cat_config['selector']}")
        
        if 'lr_adaption_method' not in cat_config:
            lr_adaption_method = None
        else:
            lr_adaption_method = cat_config['lr_adaption_method']
        return CatOptimiser(
                model.parameters(),
                lr=learning_rate,
                At=cat_config['At'],
                estimator_type=_est,
                selector=selector,
                estimator_kwargs=cat_config['estimator_kwargs'],
                lr_adaption_method=lr_adaption_method,
                )
        
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")


def create_scheduler(optimizer, train_loader, epochs=200, warmup_epochs=1, min_eta=1e-5):
    steps_per_epoch = len(train_loader)
    total_steps = epochs * steps_per_epoch
    warmup_steps = warmup_epochs * steps_per_epoch

    warmup = LinearLR(
        optimizer,
        start_factor=1e-3,
        end_factor=1,
        total_iters=max(1, warmup_steps),
        )
    cosine = CosineAnnealingLR(
        optimizer,
        T_max=max(1, total_steps - warmup_steps),
        eta_min=min_eta
        )

    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup, cosine],
        milestones=[warmup_steps],
        )
    return scheduler

def make_over_parameterised_mlp(input_size: int, num_classes: int, hidden_units: int = 10, num_layers: int = 2):
    # Close to 100k param
    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(input_size, 114),   # 784 -> 114
        nn.ReLU(),
        nn.Linear(114, 84),           # 114 -> 84
        nn.ReLU(),
        nn.Linear(84, num_classes)    # 84 -> 10
        )
    return model

def make_under_parameterised_mlp(input_size: int, num_classes: int, hidden_units: int = 5, num_layers: int = 1):
    # Close to 1k param.
    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(input_size, 1),   # 784 -> 1
        nn.ReLU(),
        nn.Linear(1, 2),            # 1 -> 2
        nn.ReLU(),
        nn.Linear(2, 7),            # 2 -> 7
        nn.ReLU(),
        nn.Linear(7, 10),           # 7 -> 10
        nn.ReLU(),
        nn.Linear(10, num_classes)  # 10 -> 10 (num_classes)
        )
    return model


def make_resnet18(num_classes: int, input_channels: int = 3, input_size: int = 32):
    """
    Create ResNet18 with dynamic initialization based on dataset characteristics.
    
    Args:
        num_classes: Number of output classes
        input_channels: Number of input channels (1 for MNIST/FashionMNIST, 3 for CIFAR-10)
        input_size: Input image size (28 for MNIST/FashionMNIST, 32 for CIFAR-10)
    """
    model = models.resnet18(weights=None)
    
    # Adjust first conv layer based on input channels
    model.conv1 = nn.Conv2d(
        input_channels, 64, 
        kernel_size=3 if input_size <= 32 else 7,
        stride=1 if input_size <= 32 else 2,
        padding=1 if input_size <= 32 else 3,
        bias=False
        )
    
    # Remove maxpool for small images
    if input_size <= 32:
        model.maxpool = nn.Identity()
    
    # Replace classifier
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    
    return model

class PatchEmbed(nn.Module):
    """Image to Patch Embedding for Vision Transformer."""
    def __init__(self, img_size=32, patch_size=4, in_chans=3, embed_dim=192):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
    
    def forward(self, x):
        B, C, H, W = x.shape
        x = self.proj(x).flatten(2).transpose(1, 2)  # (B, num_patches, embed_dim)
        return x

class VisionTransformer(nn.Module):
    """Vision Transformer for image classification."""
    
    def __init__(self, img_size=32, patch_size=4, in_chans=3, num_classes=10, 
                 embed_dim=192, depth=12, num_heads=3, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim
        
        # Patch embedding
        self.patch_embed = PatchEmbed(img_size=img_size, patch_size=patch_size, 
                                    in_chans=in_chans, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches
        
        # Class token and position embeddings
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(p=dropout)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=num_heads,
                dim_feedforward=int(embed_dim * mlp_ratio),
                dropout=dropout,
                batch_first=True,
                norm_first=True
            )
            for _ in range(depth)
        ])
        
        # Classifier head
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)
        
        # Initialize weights
        self.apply(self._init_weights)
        
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                torch.nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            torch.nn.init.constant_(m.bias, 0)
            torch.nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            torch.nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                torch.nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        B = x.shape[0]
        
        # Patch embedding
        x = self.patch_embed(x)  # (B, num_patches, embed_dim)
        
        # Add class token
        cls_tokens = self.cls_token.expand(B, -1, -1)  # (B, 1, embed_dim)
        x = torch.cat((cls_tokens, x), dim=1)  # (B, num_patches + 1, embed_dim)
        
        # Add positional encoding
        x = x + self.pos_embed
        x = self.pos_drop(x)
        
        # Apply transformer blocks
        for block in self.blocks:
            x = block(x)
        
        # Global average pooling and classification
        x = self.norm(x)
        x = x[:, 0]  # Use class token
        x = self.head(x)
        
        return x

class MoELayerImage(nn.Module):
    """Mixture of Experts Layer for image classification."""
    
    def __init__(self, d_model, num_experts=8, dropout=0.1, top_k=2):
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self.top_k = top_k
        
        # Router/gating network
        self.gate = nn.Linear(d_model, num_experts)
        
        # Experts (simple FFN)
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, 4 * d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(4 * d_model, d_model),
                nn.Dropout(dropout)
            ) for _ in range(num_experts)
        ])
        
    def forward(self, x):
        batch_size, seq_len, d_model = x.shape
        
        # Flatten for expert routing
        x_flat = x.view(-1, d_model)  # (batch_size * seq_len, d_model)
        
        # Compute routing probabilities
        gate_logits = self.gate(x_flat)  # (batch_size * seq_len, num_experts)
        gate_probs = F.softmax(gate_logits, dim=-1)
        
        # Top-k routing
        top_k_probs, top_k_indices = torch.topk(gate_probs, self.top_k, dim=-1)
        top_k_probs = F.softmax(top_k_probs, dim=-1)  # Renormalize
        assert self.top_k <= self.num_experts
        assert top_k_indices.dtype == torch.int64
        mi = int(top_k_indices.min())
        ma = int(top_k_indices.max())
        assert 0 <= mi and ma < self.num_experts, (mi, ma, self.num_experts)
        assert top_k_indices.shape[0] == x_flat.shape[0]
        # Process through experts
        output = torch.zeros_like(x_flat)
        
        for i in range(self.top_k):
            expert_idx = top_k_indices[:, i]
            expert_weight = top_k_probs[:, i:i+1]
            
            for j, expert in enumerate(self.experts):
                mask = (expert_idx == j)
                if mask.any():
                    expert_input = x_flat[mask]
                    expert_output = expert(expert_input)
                    weighted_output = expert_output * expert_weight[mask]
                    output[mask] += weighted_output.to(dtype=output.dtype)
        
        # Reshape back
        output = output.view(batch_size, seq_len, d_model)
        
        # Add residual connection
        return output + x

class MoEVisionTransformer(nn.Module):
    """Vision Transformer with Mixture of Experts for image classification."""
    
    def __init__(self, img_size=32, patch_size=4, in_chans=3, num_classes=10,
                 embed_dim=192, depth=12, num_heads=3, mlp_ratio=4.0, dropout=0.1,
                 num_experts=8, use_moe_every=2, top_k=2):
        super().__init__()
        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim
        self.use_moe_every = use_moe_every
        
        # Patch embedding
        self.patch_embed = PatchEmbed(img_size=img_size, patch_size=patch_size,
                                    in_chans=in_chans, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches
        
        # Class token and position embeddings
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(p=dropout)
        
        # Build transformer layers with MoE
        self.layers = nn.ModuleList()
        for i in range(depth):
            # Attention layer
            attn_layer = nn.MultiheadAttention(
                embed_dim, num_heads, dropout=dropout, batch_first=True
            )
            
            # FFN or MoE layer
            if i % use_moe_every == 0 and i > 0:  # Use MoE every few layers
                ffn_layer = MoELayerImage(embed_dim, num_experts, dropout, top_k)
            else:
                ffn_layer = nn.Sequential(
                    nn.Linear(embed_dim, int(embed_dim * mlp_ratio)),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(int(embed_dim * mlp_ratio), embed_dim),
                    nn.Dropout(dropout)
                )
            
            layer_norm1 = nn.LayerNorm(embed_dim)
            layer_norm2 = nn.LayerNorm(embed_dim)
            
            self.layers.append(nn.ModuleDict({
                'attn': attn_layer,
                'ffn': ffn_layer,
                'norm1': layer_norm1,
                'norm2': layer_norm2
            }))
        
        # Classifier head
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)
        
        # Initialize weights
        self.apply(self._init_weights)
        
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                torch.nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            torch.nn.init.constant_(m.bias, 0)
            torch.nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            torch.nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                torch.nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        B = x.shape[0]
        
        # Patch embedding
        x = self.patch_embed(x)  # (B, num_patches, embed_dim)
        
        # Add class token
        cls_tokens = self.cls_token.expand(B, -1, -1)  # (B, 1, embed_dim)
        x = torch.cat((cls_tokens, x), dim=1)  # (B, num_patches + 1, embed_dim)
        
        # Add positional encoding
        x = x + self.pos_embed
        x = self.pos_drop(x)
        
        # Process through transformer layers
        for layer in self.layers:
            # Self-attention
            normed_x = layer['norm1'](x)
            attn_out, _ = layer['attn'](normed_x, normed_x, normed_x)
            x = x + attn_out
            
            # FFN/MoE
            normed_x = layer['norm2'](x)
            ffn_out = layer['ffn'](normed_x)
            x = x + ffn_out
        
        # Global average pooling and classification
        x = self.norm(x)
        x = x[:, 0]  # Use class token
        x = self.head(x)
        
        return x

class TransformerLM(nn.Module):
    """Proper Causal Transformer Language Model using TransformerEncoder with causal masking.
    
    This is the correct architecture for autoregressive language modeling.
    Uses TransformerEncoder (not Decoder) with a causal attention mask.
    """
    
    def __init__(self, vocab_size, d_model=256, nhead=8, num_layers=6, seq_len=128, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.seq_len = seq_len
        
        # Embedding layers
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(seq_len, d_model)
        self.dropout = nn.Dropout(dropout)
        
        # Use TransformerEncoder with causal masking (NOT Decoder)
        # Pre-LayerNorm (norm_first=True) is more stable for training
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=4*d_model,
            dropout=dropout,
            batch_first=True,
            norm_first=True  # Pre-norm for training stability
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Final layer norm and output projection
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        
        # Weight tying between token embeddings and output projection
        # This is standard practice and reduces parameters
        self.lm_head.weight = self.token_embedding.weight
        
        # Register causal mask as buffer (created once, reused)
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, dtype=torch.bool),
            diagonal=1
        )
        self.register_buffer('causal_mask', causal_mask)
        
        # Initialize weights properly
        self.apply(self._init_weights)
        
        # Scale down output projection for stability (GPT-2 style)
        # This helps prevent divergence in early training
        with torch.no_grad():
            self.lm_head.weight.data *= 0.02 / (d_model ** 0.5)
        
    def _init_weights(self, module):
        """Initialize weights with small values for stability."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.ones_(module.weight)
            torch.nn.init.zeros_(module.bias)
    
    def forward(self, input_ids):
        batch_size, seq_len = input_ids.shape
        
        # Clamp seq_len to max supported length
        if seq_len > self.seq_len:
            input_ids = input_ids[:, :self.seq_len]
            seq_len = self.seq_len
        
        # Create position indices
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        
        # Embeddings with scaling (standard transformer practice)
        x = self.token_embedding(input_ids) * (self.d_model ** 0.5)
        x = x + self.position_embedding(positions)
        x = self.dropout(x)
        
        # Get causal mask for current sequence length
        # mask[i,j] = True means position i cannot attend to position j
        causal_mask = self.causal_mask[:seq_len, :seq_len]
        
        # Forward through transformer with causal mask
        x = self.transformer(x, mask=causal_mask, is_causal=True)
        
        # Final layer norm and projection to vocabulary
        x = self.ln_f(x)
        logits = self.lm_head(x)
        
        return logits

class MoELayer(nn.Module):
    """Mixture of Experts Layer."""
    
    def __init__(self, d_model, num_experts=8, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        
        # Router/gating network
        self.gate = nn.Linear(d_model, num_experts)
        
        # Experts (simple FFN)
        self.experts = nn.ModuleList([
                                    nn.Sequential(
                                        nn.Linear(d_model, 4 * d_model),
                                        nn.ReLU(),
                                        nn.Dropout(dropout),
                                        nn.Linear(4 * d_model, d_model),
                                        nn.Dropout(dropout)
                                    ) for _ in range(num_experts)
                                    ])
        
    def forward(self, x):
        batch_size, seq_len, d_model = x.shape
        
        # Flatten for expert routing
        x_flat = x.view(-1, d_model)  # (batch_size * seq_len, d_model)
        
        # Compute routing probabilities
        gate_logits = self.gate(x_flat)  # (batch_size * seq_len, num_experts)
        gate_probs = F.softmax(gate_logits, dim=-1)
        
        # Simple routing: use top-1 expert for each token
        expert_indices = torch.argmax(gate_probs, dim=-1)  # (batch_size * seq_len,)
        
        # Process through experts
        output = torch.zeros_like(x_flat)
        for i, expert in enumerate(self.experts):
            mask = (expert_indices == i)
            if mask.any():
                expert_input = x_flat[mask]
                expert_output = expert(expert_input)
                # Ensure dtype consistency for autocast compatibility
                output[mask] = expert_output.to(dtype=output.dtype)
        
        # Reshape back
        output = output.view(batch_size, seq_len, d_model)
        
        # Add residual connection
        return output + x

class MoETransformerLM(nn.Module):
    """Transformer Language Model with Mixture of Experts."""
    
    def __init__(self, vocab_size, d_model=256, nhead=8, num_layers=6, seq_len=128, 
                 num_experts=8, dropout=0.1, use_moe_every=2):
        super().__init__()
        self.d_model = d_model
        self.seq_len = seq_len
        self.use_moe_every = use_moe_every
        
        # Embedding layers
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(seq_len, d_model)
        
        # Build transformer layers with MoE
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            # Attention layer
            attn_layer = nn.MultiheadAttention(
                d_model, nhead, dropout=dropout, batch_first=True
                )
            
            # FFN or MoE layer
            if i % use_moe_every == 0 and i > 0:  # Use MoE every few layers
                ffn_layer = MoELayer(d_model, num_experts, dropout=dropout)
            else:
                ffn_layer = nn.Sequential(
                    nn.Linear(d_model, 4 * d_model),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(4 * d_model, d_model),
                    nn.Dropout(dropout)
                    )
            
            layer_norm1 = nn.LayerNorm(d_model)
            layer_norm2 = nn.LayerNorm(d_model)
            
            self.layers.append(nn.ModuleDict({
                'attn': attn_layer,
                'ffn': ffn_layer,
                'norm1': layer_norm1,
                'norm2': layer_norm2
            }))
        
        # Output layer
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)
        
        # Initialize weights
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)
    
    def forward(self, input_ids):
        batch_size, seq_len = input_ids.shape
        
        # Create position indices
        positions = torch.arange(0, seq_len, device=input_ids.device).unsqueeze(0).expand(batch_size, -1)
        
        # Embeddings
        token_emb = self.token_embedding(input_ids)
        pos_emb = self.position_embedding(positions)
        x = token_emb + pos_emb
        
        # Create causal mask
        mask = torch.triu(torch.ones(seq_len, seq_len, device=input_ids.device), diagonal=1).bool()
        
        # Process through transformer layers
        for layer in self.layers:
            # Self-attention
            normed_x = layer['norm1'](x)
            attn_out, _ = layer['attn'](normed_x, normed_x, normed_x, attn_mask=mask)
            x = x + attn_out
            
            # FFN/MoE
            normed_x = layer['norm2'](x)
            ffn_out = layer['ffn'](normed_x)
            x = x + ffn_out
        
        # Final layer norm and projection
        x = self.ln_f(x)
        logits = self.lm_head(x)
        
        return logits

def get_dataset_info(dataset_name: str):
    """Get dataset-specific information for dynamic model configuration."""
    dataset_configs = {
        'mnist': {
            'num_classes': 10,
            'input_channels': 1,
            'input_size': 28,
            'mean': (0.1307,),
            'std': (0.3081,),
            'task_type': 'classification'
        },
        'fmnist': {
            'num_classes': 10,
            'input_channels': 1,
            'input_size': 28,
            'mean': (0.1307,),
            'std': (0.3081,),
            'task_type': 'classification'
        },
        'cifar10': {
            'num_classes': 10,
            'input_channels': 3,
            'input_size': 32,
            'mean': CIFAR10_MEAN,
            'std': CIFAR10_STD,
            'task_type': 'classification'
        },
        'wikitext': {
            'vocab_size': 10000,  # TODO: Will be updated based on actual vocab
            'seq_len': 128,
            'task_type': 'language_modeling'
        },
    }
    
    if dataset_name.lower() not in dataset_configs:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    return dataset_configs[dataset_name.lower()]

def build_model(arch: str, dataset_name: str, **model_kwargs):
    """Build model with dataset-specific configurations."""
    dataset_info = get_dataset_info(dataset_name)
    arch = arch.lower()
    
    if arch == "resnet18":
        return make_resnet18(
            num_classes=dataset_info['num_classes'],
            input_channels=dataset_info['input_channels'],
            input_size=dataset_info['input_size']
        )
    elif arch == "under_parameterised_mlp":
        return make_under_parameterised_mlp(
            input_size=dataset_info['input_size'] ** 2 * dataset_info['input_channels'],
            num_classes=dataset_info['num_classes']
        )
    elif arch == "over_parameterised_mlp":
        return make_over_parameterised_mlp(
            input_size=dataset_info['input_size'] ** 2 * dataset_info['input_channels'],
            num_classes=dataset_info['num_classes']
        )
    elif arch == "transformer":
        if dataset_name.lower() != 'wikitext':
            raise ValueError("Transformer architecture is only supported for WikiText dataset")
        # Use provided model kwargs or defaults
        d_model = model_kwargs.get('d_model', 256)
        nhead = model_kwargs.get('nhead', 8)
        num_layers = model_kwargs.get('num_layers', 6)
        seq_len = model_kwargs.get('seq_len', dataset_info['seq_len'])
        vocab_size = model_kwargs.get('vocab_size', dataset_info['vocab_size'])
        
        return TransformerLM(
            vocab_size=vocab_size,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            seq_len=seq_len
        )
    elif arch == "moe_transformer":
        if dataset_name.lower() != 'wikitext':
            raise ValueError("MoE Transformer architecture is only supported for WikiText dataset")
        # Use provided model kwargs or defaults
        d_model = model_kwargs.get('d_model', 256)
        nhead = model_kwargs.get('nhead', 8)
        num_layers = model_kwargs.get('num_layers', 6)
        seq_len = model_kwargs.get('seq_len', dataset_info['seq_len'])
        vocab_size = model_kwargs.get('vocab_size', dataset_info['vocab_size'])
        num_experts = model_kwargs.get('num_experts', 8)
        use_moe_every = model_kwargs.get('use_moe_every', 2)
        
        return MoETransformerLM(
            vocab_size=vocab_size,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            seq_len=seq_len,
            num_experts=num_experts,
            use_moe_every=use_moe_every
        )
    elif arch == "vit" or arch == "vision_transformer":
        if dataset_name.lower() == 'wikitext':
            raise ValueError("Vision Transformer architecture is not supported for WikiText dataset")
        # Use provided model kwargs or defaults
        img_size = model_kwargs.get('img_size', dataset_info['input_size'])
        patch_size = model_kwargs.get('patch_size', 4 if dataset_info['input_size'] == 32 else 7)
        embed_dim = model_kwargs.get('embed_dim', 192)
        depth = model_kwargs.get('depth', 12)
        num_heads = model_kwargs.get('num_heads', 3)
        mlp_ratio = model_kwargs.get('mlp_ratio', 4.0)
        
        return VisionTransformer(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=dataset_info['input_channels'],
            num_classes=dataset_info['num_classes'],
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio
        )
    elif arch == "moe_vit" or arch == "vision_transformer":
        if dataset_name.lower() == 'wikitext':
            raise ValueError("MoE Vision Transformer architecture is not supported for WikiText dataset")
        # Use provided model kwargs or defaults
        img_size = model_kwargs.get('img_size', dataset_info['input_size'])
        patch_size = model_kwargs.get('patch_size', 4 if dataset_info['input_size'] == 32 else 7)
        embed_dim = model_kwargs.get('embed_dim', 192)
        depth = model_kwargs.get('depth', 12)
        num_heads = model_kwargs.get('num_heads', 3)
        mlp_ratio = model_kwargs.get('mlp_ratio', 4.0)
        num_experts = model_kwargs.get('num_experts', 8)
        use_moe_every = model_kwargs.get('use_moe_every', 2)
        top_k = model_kwargs.get('top_k', 2)
        
        return MoEVisionTransformer(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=dataset_info['input_channels'],
            num_classes=dataset_info['num_classes'],
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            num_experts=num_experts,
            use_moe_every=use_moe_every,
            top_k=top_k
        )
    else:
        raise ValueError(f"Unknown architecture: {arch}")


def run_experiment(
                    arch:str,
                    optimiser_name:str,
                    dataset_name:str,
                    config:dict,
                    epochs=200,
                    batch_size=512,
                    mixup_alpha=0.2,
                    label_smoothing=0.1,
                    data_dir="./data",
                    cat_config:dict=None,
                    shampoo_config:dict=None,
                    kfac_config:dict=None,
                    galore_config:dict=None,
                    lr:float = 0.01,
                    min_cosine_lr:float = 1e-4,
                    seq_len=128,
                    vocab_size=10000,
                    **model_kwargs
                    ):
    
    
    experiment_logging = Metrics(config)

    print(f"\n=== Training {arch} with {optimiser_name} for {epochs} epochs ===")

    if dataset_name.lower() == "cifar10":
        train_loader, test_loader, num_classes = get_cifar10_dataloaders(
                                                        data_dir=data_dir,
                                                        batch_size=batch_size,
                                                        )
        dataset_info = {'task_type': 'classification'}
    elif dataset_name.lower() == "mnist":
        train_loader, test_loader, num_classes = get_mnist_dataloaders(
                                                        data_dir=data_dir,
                                                        batch_size=batch_size,
                                                        )
        dataset_info = {'task_type': 'classification'}
    elif dataset_name.lower() == "fmnist":
        train_loader, test_loader, num_classes = get_fmnist_dataloaders(
                                                        data_dir=data_dir,
                                                        batch_size=batch_size,
                                                        )
        dataset_info = {'task_type': 'classification'}
    elif dataset_name.lower() == "wikitext":
        train_loader, test_loader, actual_vocab_size = get_wikitext_dataloaders(
                                                        data_dir=data_dir,
                                                        batch_size=batch_size,
                                                        seq_len=seq_len,
                                                        vocab_size=vocab_size
                                                        )
        num_classes = actual_vocab_size  # For compatibility with existing code
        model_kwargs['vocab_size'] = actual_vocab_size
        model_kwargs['seq_len'] = seq_len
        dataset_info = {'task_type': 'language_modeling'}
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    
    model = build_model(arch, dataset_name=dataset_name, **model_kwargs).to(device)
    optimizer = create_optimizer(model, optimizer_name=optimiser_name, learning_rate=lr, cat_config=cat_config, shampoo_config=shampoo_config, kfac_config=kfac_config, galore_config=galore_config)
    scheduler = create_scheduler(optimizer, train_loader, epochs=epochs, min_eta=min_cosine_lr)

    best_acc = 0.0
    best_state = None

    total_steps = epochs * len(train_loader)

    for epoch in range(epochs):
        start = time.time()

        train_loss, train_acc1, train_acc5 = train_one_epoch(
                                                            model,
                                                            train_loader,
                                                            optimizer,
                                                            scheduler=scheduler,
                                                            mixup_alpha=mixup_alpha,
                                                            label_smoothing=label_smoothing,
                                                            experiment_logging=experiment_logging,
                                                            task_type=dataset_info['task_type']
                                                            )

        val_loss, val_acc1, val_acc5 = evaluate(model, test_loader, task_type=dataset_info['task_type'])

        if val_acc1 > best_acc:
            best_acc = val_acc1
            best_state = deepcopy(model.state_dict())

        epoch_time = time.time() - start

        print(
            f"Epoch [{epoch+1:03d}/{epochs}] "
            f"Train Loss {train_loss:.3f} | Train Acc@1 {train_acc1:.2f} "
            f"| Val Loss {val_loss:.3f} | Val Acc@1 {val_acc1:.2f} | "
            f"Best {best_acc:.2f} | Time {epoch_time:.1f}s"
            f"lr: {optimizer.param_groups[0]['lr']:.6f}"
            )
        experiment_logging.append({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'train_acc1': train_acc1,
            'train_acc5': train_acc5,
            'val_loss': val_loss,
            'val_acc1': val_acc1,
            'val_acc5': val_acc5,
            'epoch_time': epoch_time,
            'lr': optimizer.param_groups[0]['lr'],
            })

    print(f"\nBest Val Acc@1 for {arch} + {optimiser_name}: {best_acc:.2f}%")
    if best_state is not None:
        model.load_state_dict(best_state)
    experiment_logging.save()
    return model


def nonCAT_optimiser_flops(model, optimizer):
    """
    Calculate FLOPs for non-CAT optimisers that don't return FLOPs from step().
    
    For optimizers that return FLOPs from step() (CAT, Shampoo, KFAC), use those instead.
    This function is for SGD, AdamW, and similar optimizers.
    """
    flattened_param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if isinstance(optimizer, torch.optim.SGD):
        use_momentum     = any(group.get("momentum", 0.0) != 0.0 for group in optimizer.param_groups)
        use_weight_decay = any(group.get("weight_decay", 0.0) != 0.0 for group in optimizer.param_groups)
        flops_per_param = 0
        if use_momentum:
            flops_per_param += 3    # v = mu * v + g  -> 2 mult + 1 add
        flops_per_param += 2        # p = p - lr * (g or v) -> 1 mul + 1 add
        if use_weight_decay:
            flops_per_param += 2    # p = p - lr * wd * p (approx) -> ~2 FLOPs
        return int(flops_per_param * flattened_param_count)

    elif isinstance(optimizer, torch.optim.AdamW):
        use_weight_decay = any(group.get("weight_decay", 0.0) != 0.0 for group in optimizer.param_groups)
        flops_per_param = 0
        flops_per_param += 3        # First moment: m = beta1*m + (1-beta1)*g -> 3 FLOPs
        flops_per_param += 4        # Second moment: v = beta2*v + (1-beta2)*g^2 -> 4 FLOPs
        flops_per_param += 2        # Bias corrections: m_hat, v_hat -> 2 FLOPs
        flops_per_param += 5        # Normalisation and step: sqrt, +eps, division, mult, param update -> ~5 FLOPs
        if use_weight_decay:
            flops_per_param += 2    # Decoupled weight decay -> ~2 FLOPs
        return int(flops_per_param * flattened_param_count)
    
    elif isinstance(optimizer, (ShampooOptimizer, KFACOptimizer)):
        # These optimizers return FLOPs from step() - return None to signal caller to use step() return
        return None
    
    elif isinstance(optimizer, CatOptimiser):
        # CAT returns FLOPs from step() - return None to signal caller to use step() return
        return None
    
    elif isinstance(optimizer, _GaLoreAdamW):
        # For GaLore and other optimizers, estimate based on AdamW-style computation
        # GaLore uses low-rank projections but still updates all parameters
        use_weight_decay = any(group.get("weight_decay", 0.0) != 0.0 for group in optimizer.param_groups)
        flops_per_param = 0
        flops_per_param += 3        # First moment: m = beta1*m + (1-beta1)*g -> 3 FLOPs
        flops_per_param += 4        # Second moment: v = beta2*v + (1-beta2)*g^2 -> 4 FLOPs
        flops_per_param += 2        # Bias corrections: m_hat, v_hat -> 2 FLOPs
        flops_per_param += 5        # Normalisation and step: sqrt, +eps, division, mult, param update -> ~5 FLOPs
        if use_weight_decay:
            flops_per_param += 2    # Decoupled weight decay -> ~2 FLOPs
        
        # GaLore adds projection overhead for 2D tensors
        galore_overhead = 0
        for group in optimizer.param_groups:
            rank = group.get('rank', 0)
            if rank > 0:
                for p in group.get('params', []):
                    if p.requires_grad and p.dim() == 2:
                        out_dim, in_dim = p.shape
                        # Projection + reconstruction: 2 * out * in * rank each
                        galore_overhead += 4 * out_dim * in_dim * rank
        
        return int(flops_per_param * flattened_param_count + galore_overhead)
    else:
        raise ValueError(f"FLOP calculation not implemented for optimizer: {type(optimizer)}")

def backward_flop_calc(forward, optimizer):
    """
    Calculate backward pass FLOPs.
    
    For CAT optimiser, backward pass only computes gradients for At_ratio of parameters.
    For other optimizers, backward pass is approximately 2x forward FLOPs.
    """
    if isinstance(optimizer, CatOptimiser):
        return optimizer.At_ratio * forward * 2
    if isinstance(optimizer, torch.optim.SGD):
        return forward * 2
    if isinstance(optimizer, torch.optim.AdamW):
        return forward * 2
    if isinstance(optimizer, (ShampooOptimizer, KFACOptimizer)):
        return forward * 2
    # Default: full backprop for GaLore and other optimizers
    return forward * 2


def train_one_epoch(
                model,
                loader,
                optimizer,
                scheduler,
                mixup_alpha,
                label_smoothing,
                experiment_logging:Metrics,
                task_type='classification'
                ):
    model.train()
    total_loss = 0.0
    total_acc1 = 0.0
    total_acc5 = 0.0
    total_samples = 0
    total_correct_tokens = 0  # For language modeling accuracy
    total_tokens = 0  # For language modeling accuracy
    flop_cache = {}

    if task_type == 'language_modeling':
        criterion = nn.CrossEntropyLoss(ignore_index=0).to(device)  # Ignore padding tokens (pad_token_id = 0)
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing).to(device)
    
    for step, (inputs, targets) in enumerate(loader):
        step_start_time = time.time()
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if mixup_alpha > 0.0 and task_type == 'classification':
            inputs, mix_targets, lam = mixup_data(inputs, targets, alpha=mixup_alpha)
            use_mixup = True
        else:
            use_mixup = False

        optimizer.zero_grad(set_to_none=True)

        forward_start = time.time()
        with torch.amp.autocast('cuda',):
            if task_type == 'language_modeling':
                logits = model(inputs)  # (batch_size, seq_len, vocab_size)
                # Reshape for cross entropy: (batch_size * seq_len, vocab_size) and (batch_size * seq_len)
                loss = criterion(logits.view(-1, logits.size(-1)), targets.view(-1))
            else:
                logits = model(inputs)
                if use_mixup:
                    loss = mixup_criterion(criterion, logits, mix_targets, lam)
                else:
                    loss = criterion(logits, targets)
        forward_time = time.time() - forward_start
        forward_flops = compute_forward_flops(model, inputs, cache=flop_cache)
        
        backward_start = time.time()
        loss.backward()
        
        # Add gradient clipping to prevent gradient explosion
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        backward_time = time.time() - backward_start
        backward_flops = backward_flop_calc(forward_flops, optimizer)

        opt_start = time.time()
        # Use type name checking for robustness across module reloads
        opt_class_name = type(optimizer).__name__
        if opt_class_name == 'CatOptimiser':
            optimiser_flop_dict:dict = optimizer.step()
            optimiser_flops = sum(optimiser_flop_dict.values())
        elif opt_class_name in ('ShampooOptimizer', 'KFACOptimizer'):
            # Shampoo and K-FAC also return FLOP dicts from step()
            optimiser_flop_dict:dict = optimizer.step()
            optimiser_flops = sum(optimiser_flop_dict.values())
        else:
            optimizer.step()
            optimiser_flops:int = nonCAT_optimiser_flops(model, optimizer)
            optimiser_flop_dict = None
        opt_time = time.time() - opt_start

        if scheduler is not None:
            scheduler.step()

        batch_size = inputs.size(0)
        total_samples += batch_size
        total_loss += loss.item() * batch_size

        if task_type == 'language_modeling':
            # Calculate perplexity and token-level accuracy for language modeling
            with torch.no_grad():
                # Reshape for accuracy calculation
                flat_logits = logits.view(-1, logits.size(-1))
                flat_targets = targets.view(-1)
                
                # Ignore padding tokens (assuming pad_token_id = 0)
                mask = flat_targets != 0  # Don't count padding tokens
                if mask.sum() > 0:  # Only calculate if there are non-padding tokens
                    masked_logits = flat_logits[mask]
                    masked_targets = flat_targets[mask]
                    _, predicted = torch.max(masked_logits, 1)
                    correct = (predicted == masked_targets).float()
                    # For language modeling, we track total correct tokens and total tokens
                    total_correct_tokens += correct.sum().item()
                    total_tokens += len(correct)
                    acc1 = correct.mean().item() * 100.0  # Per-batch accuracy for logging
                else:
                    acc1 = 0.0
                acc5 = 0.0  # Not meaningful for language modeling
        else:
            acc1, acc5 = accuracy(logits, targets, topk=(1, 5))
            total_acc1 += acc1 * batch_size
            total_acc5 += acc5 * batch_size
        step_time = time.time() - step_start_time
        _to_log = {
                    'step': step,
                    'train_loss': loss.item(),
                    'train_acc1': acc1,
                    'train_acc5': acc5,
                    'step_time': step_time,
                    'forward_time': forward_time,
                    'forward_flops': forward_flops,
                    'backward_time': backward_time,
                    'backward_flops': backward_flops,
                    'opt_time': opt_time,
                    'lr': optimizer.param_groups[0]['lr'],
                    'optimiser_flops': optimiser_flops,
                    }
        if isinstance(optimizer, CatOptimiser):
            for k, v in optimiser_flop_dict.items():
                _to_log[f'CAT_OptFLOP_{k}'] = v
        elif isinstance(optimizer, (ShampooOptimizer, KFACOptimizer)) and optimiser_flop_dict is not None:
            for k, v in optimiser_flop_dict.items():
                _to_log[f'{type(optimizer).__name__}_OptFLOP_{k}'] = v
        
        experiment_logging.append(_to_log)

    avg_loss = total_loss / total_samples
    if task_type == 'language_modeling':
        # For language modeling, use token-level accuracy
        avg_acc1 = (total_correct_tokens / total_tokens * 100.0) if total_tokens > 0 else 0.0
        avg_acc5 = 0.0
    else:
        # For classification, use sample-level accuracy
        avg_acc1 = total_acc1 / total_samples
        avg_acc5 = total_acc5 / total_samples

    return avg_loss, avg_acc1, avg_acc5


@torch.no_grad()
def evaluate(model, loader, task_type='classification'):
    model.eval()
    total_loss = 0.0
    total_acc1 = 0.0
    total_acc5 = 0.0
    total_samples = 0
    total_correct_tokens = 0  # For language modeling accuracy
    total_tokens = 0  # For language modeling accuracy
    
    if task_type == 'language_modeling':
        criterion = nn.CrossEntropyLoss(ignore_index=0).to(device)  # Ignore padding tokens
    else:
        criterion = nn.CrossEntropyLoss().to(device)
    
    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        
        batch_size = targets.size(0)
        outputs = model(inputs)
        
        if task_type == 'language_modeling':
            # Language modeling task - calculate token-level accuracy
            logits = outputs  # (batch_size, seq_len, vocab_size)
            # Reshape for accuracy calculation
            flat_logits = logits.view(-1, logits.size(-1))
            flat_targets = targets.view(-1)
            
            # Ignore padding tokens (assuming pad_token_id = 0)
            mask = flat_targets != 0  # Don't count padding tokens
            if mask.sum() > 0:  # Only calculate if there are non-padding tokens
                masked_logits = flat_logits[mask]
                masked_targets = flat_targets[mask]
                _, predicted = torch.max(masked_logits, 1)
                correct = (predicted == masked_targets).float()
                # For language modeling, track total correct tokens and total tokens
                total_correct_tokens += correct.sum().item()
                total_tokens += len(correct)
                acc1 = correct.mean().item() * 100.0  # Per-batch accuracy for reference
            else:
                acc1 = 0.0
            acc5 = 0.0
            
            # Calculate loss
            loss = criterion(flat_logits, flat_targets)
        else:
            # Classification task
            acc1, acc5 = accuracy(outputs, targets, topk=(1, 5))
            
            # Calculate loss
            loss = criterion(outputs, targets)
            
            total_acc1 += acc1 * batch_size
            total_acc5 += acc5 * batch_size
        
        total_loss += loss.item() * batch_size
        total_samples += batch_size
    
    avg_loss = total_loss / total_samples
    if task_type == 'language_modeling':
        # For language modeling, use token-level accuracy
        avg_acc1 = (total_correct_tokens / total_tokens * 100.0) if total_tokens > 0 else 0.0
        avg_acc5 = 0.0
    else:
        # For classification, use sample-level accuracy
        avg_acc1 = total_acc1 / total_samples
        avg_acc5 = total_acc5 / total_samples
    
    return avg_loss, avg_acc1, avg_acc5