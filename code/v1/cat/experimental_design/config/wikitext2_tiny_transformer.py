"""
Configuration for WikiText-2 Tiny Transformer experiments.
"""

import torch
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer

from .utils import BaseExperimentConfig, create_common_optimizers, create_analysis_config

class WikiText2TinyTransformerConfig(BaseExperimentConfig):
    """Configuration for WikiText-2 Tiny Transformer experiments."""
    def __init__(self):
        super().__init__()
        self.dataset_name = "WikiText2_TinyTransformer"
        self.model_variant = {
            "name": "TinyTransformer",
            "epochs": 20,
            "model_fn": lambda: TinyTransformer(),
            "repeats": 3
        }
        self.optimizers = create_common_optimizers(
            lrs=[0.05, 0.1, 0.2],
            a_ts=[0.01, 0.1],
            T0s=[100, 4000],
        )
        self.analysis_config = create_analysis_config(
            dataset_name=self.dataset_name,
            time_budget=3600.0,
            steps_budget=5000,
        )

    def get_data_loader(self, seq_len: int = 64, batch_size: int = 100):
        """Load WikiText-2 dataset and return DataLoaders for language modeling."""
        dataset = load_dataset("wikitext", "wikitext-2-raw-v1")
        tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
        def encode(examples):
            return tokenizer(examples["text"], truncation=True, padding="max_length", max_length=seq_len)
        tokenized = dataset.map(encode, batched=True)
        def to_tensor_dataset(split):
            input_ids = torch.tensor(tokenized[split]["input_ids"], dtype=torch.long)
            attention_mask = torch.tensor(tokenized[split]["attention_mask"], dtype=torch.long)
            # For language modeling, targets are input_ids shifted by one
            targets = input_ids.clone()
            return DataLoader(
                list(zip(input_ids, attention_mask, targets)),
                batch_size=batch_size, shuffle=(split=="train")
            )
        train_loader = to_tensor_dataset("train")
        test_loader = to_tensor_dataset("validation")
        y_test = torch.cat([x[2] for x in test_loader], dim=0)
        return train_loader, test_loader, y_test

import torch.nn as nn
import torch.nn.functional as F

class TinyTransformer(nn.Module):
    """A minimal Transformer for WikiText-2 benchmarking."""
    def __init__(self, vocab_size: int = 30522, d_model: int = 128, nhead: int = 4, num_layers: int = 2, dim_feedforward: int = 256, max_seq_len: int = 64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding = nn.Parameter(torch.zeros(1, max_seq_len, d_model))
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.fc_out = nn.Linear(d_model, vocab_size)
        self.max_seq_len = max_seq_len
    def forward(self, input_ids, attention_mask=None, targets=None):
        x = self.embedding(input_ids) + self.pos_embedding[:, :input_ids.size(1), :]
        x = x.transpose(0, 1)  # (seq_len, batch, d_model)
        x = self.transformer(x)
        x = x.transpose(0, 1)  # (batch, seq_len, d_model)
        logits = self.fc_out(x)
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=0)
            return logits, loss
        return logits

# Create default configuration instance
wikitext2_tiny_transformer_config = WikiText2TinyTransformerConfig()
