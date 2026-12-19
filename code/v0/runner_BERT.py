"""
BERT/GLUE-specific runner for fine-tuning experiments.
Supports multiple GLUE tasks with proper tokenization and perplexity tracking.
"""

import math
import time
from copy import deepcopy

import torch
from torch.utils.data import DataLoader
from torch.nn.utils import clip_grad_norm_
from tqdm import tqdm

from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from experiment_log import Metrics
from runner import create_optimizer, nonCAT_optimiser_flops, backward_flop_calc, device
from flop_counting import compute_forward_flops


# Task to column mapping for GLUE tasks
GLUE_TASK_COLUMNS = {
    'sst2': ('sentence', None),
    'cola': ('sentence', None),
    'mrpc': ('sentence1', 'sentence2'),
    'stsb': ('sentence1', 'sentence2'),
    'qqp': ('question1', 'question2'),
    'mnli': ('premise', 'hypothesis'),
    'qnli': ('question', 'sentence'),
    'rte': ('sentence1', 'sentence2'),
    'wnli': ('sentence1', 'sentence2'),
}


def get_glue_dataloaders_with_tokenizer(glue_task: str, tokenizer, batch_size: int = 32, 
                                         max_length: int = 128, num_workers: int = 0):
    """
    Load GLUE dataset and tokenize with the provided tokenizer.
    
    Args:
        glue_task: GLUE task name (sst2, mrpc, cola, etc.)
        tokenizer: HuggingFace tokenizer (already loaded)
        batch_size: Batch size for dataloaders
        max_length: Maximum sequence length
        num_workers: Number of dataloader workers
        
    Returns:
        train_loader, test_loader, num_classes
    """
    print(f"Loading GLUE task '{glue_task}'...")
    raw_datasets = load_dataset("glue", glue_task)
    
    text_column1, text_column2 = GLUE_TASK_COLUMNS.get(glue_task.lower(), ('sentence', None))
    label_column = 'label'
    
    # Get number of labels
    if glue_task.lower() == 'stsb':
        num_labels = 1  # Regression task
    else:
        num_labels = len(raw_datasets["train"].features[label_column].names)
    
    # Tokenization function using the provided tokenizer
    def preprocess_function(examples):
        if text_column2 is None:
            return tokenizer(
                examples[text_column1],
                truncation=True,
                padding="max_length",
                max_length=max_length,
            )
        else:
            return tokenizer(
                examples[text_column1],
                examples[text_column2],
                truncation=True,
                padding="max_length",
                max_length=max_length,
            )
    
    print("Tokenizing dataset with model's tokenizer...")
    encoded_datasets = raw_datasets.map(preprocess_function, batched=True)
    
    # Remove original text columns
    columns_to_remove = [text_column1]
    if text_column2 is not None:
        columns_to_remove.append(text_column2)
    # Also remove 'idx' if present
    if 'idx' in encoded_datasets['train'].column_names:
        columns_to_remove.append('idx')
    encoded_datasets = encoded_datasets.remove_columns(columns_to_remove)
    
    train_dataset = encoded_datasets["train"]
    # Use validation set (or validation_matched for MNLI)
    if glue_task.lower() == 'mnli':
        eval_dataset = encoded_datasets["validation_matched"]
    else:
        eval_dataset = encoded_datasets["validation"]
    
    train_dataset.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", label_column],
    )
    eval_dataset.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", label_column],
    )
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        eval_dataset, 
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    print(f"Loaded {len(train_dataset)} training samples and {len(eval_dataset)} validation samples")
    
    return train_loader, test_loader, num_labels


@torch.no_grad()
def evaluate_glue(model, loader):
    """Evaluate model on GLUE task with perplexity."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        
        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["label"],
        )
        loss = outputs.loss
        logits = outputs.logits
        
        batch_size = batch["label"].size(0)
        total_loss += loss.item() * batch_size
        
        preds = torch.argmax(logits, dim=-1)
        total_correct += (preds == batch["label"]).sum().item()
        total_samples += batch_size
    
    avg_loss = total_loss / total_samples
    accuracy = (total_correct / total_samples) * 100.0
    perplexity = math.exp(min(avg_loss, 100))  # Clamp to avoid overflow
    
    return avg_loss, accuracy, perplexity


def run_glue_experiment(
                    model_name: str = "bert-base-uncased",
                    glue_tasks: list = None,
                    optimiser_name: str = "adamw",
                    config: dict = None,
                    epochs: int = 3,
                    batch_size: int = 32,
                    max_length: int = 128,
                    lr: float = 2e-5,
                    weight_decay: float = 0.01,
                    warmup_ratio: float = 0.1,
                    max_grad_norm: float = 1.0,
                    cat_config: dict = None,
                    shampoo_config: dict = None,
                    kfac_config: dict = None,
                    galore_config: dict = None,
                    **model_kwargs
                    ):
    """
    Run GLUE benchmark experiments with BERT or similar models (fine-tuning).
    
    Args:
        model_name: HuggingFace model name (bert-base-uncased, bert-large-uncased, etc.)
        glue_tasks: List of GLUE task names (sst2, mrpc, cola, etc.) or single task string
        optimiser_name: Optimizer to use (adamw, cat, sgd, etc.)
        config: Experiment configuration dict for logging
        epochs: Number of training epochs
        batch_size: Batch size
        max_length: Maximum sequence length
        lr: Learning rate
        weight_decay: Weight decay for AdamW
        warmup_ratio: Warmup ratio (fraction of total steps)
        max_grad_norm: Maximum gradient norm for clipping
        cat_config: CAT optimiser config (if using CAT)
        shampoo_config: Shampoo optimizer config
        kfac_config: KFAC optimizer config
        galore_config: GaLore optimizer config
        **model_kwargs: Additional model kwargs
    
    Returns:
        Dict mapping task names to (model, tokenizer) tuples, or single (model, tokenizer) if one task
    """
    # Handle single task string for backward compatibility
    if glue_tasks is None:
        glue_tasks = ["sst2"]
    elif isinstance(glue_tasks, str):
        glue_tasks = [glue_tasks]
    
    results = {}
    
    for glue_task in glue_tasks:
        print(f"\nFine-tuning {model_name} on GLUE-{glue_task.upper()} with {optimiser_name}")
        
        task_config = config.copy() if config else {}
        task_config.update({
            'model_name': model_name,
            'glue_task': glue_task,
            'optimiser': optimiser_name,
            'epochs': epochs,
            'batch_size': batch_size,
            'lr': lr,
        })
        
        # Update output path for this specific task if provided
        if config and 'output_path' in config:
            base_path = config['output_path']
            # Insert task name into path if multiple tasks
            if len(glue_tasks) > 1:
                path_parts = base_path.rsplit('.', 1)
                if len(path_parts) == 2:
                    task_config['output_path'] = f"{path_parts[0]}_{glue_task}.{path_parts[1]}"
                else:
                    task_config['output_path'] = f"{base_path}_{glue_task}"
        
        experiment_logging = Metrics(task_config)
        
        # Load tokenizer first for proper data tokenization
        print(f"Loading tokenizer for '{model_name}'...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Load and tokenize data with the model's tokenizer
        train_loader, test_loader, num_labels = get_glue_dataloaders_with_tokenizer(
            glue_task=glue_task,
            tokenizer=tokenizer,
            batch_size=batch_size,
            max_length=max_length,
        )
        
        # Load pretrained model for fine-tuning
        print(f"Loading pretrained model '{model_name}' with {num_labels} labels for fine-tuning...")
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels,
        ).to(device)
        
        # Create optimizer
        optimizer = create_optimizer(
            model, 
            optimizer_name=optimiser_name, 
            learning_rate=lr, 
            cat_config=cat_config, 
            shampoo_config=shampoo_config, 
            kfac_config=kfac_config, 
            galore_config=galore_config
        )
        
        # Create scheduler with warmup and linear decay
        total_steps = len(train_loader) * epochs
        warmup_steps = int(total_steps * warmup_ratio)
        
        def lr_lambda(current_step: int):
            if current_step < warmup_steps:
                return float(current_step) / max(1, warmup_steps)
            return max(
                0.0,
                float(total_steps - current_step) / max(1, total_steps - warmup_steps),
            )
        
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        
        best_acc = 0.0
        best_state = None
        global_step = 0
        flop_cache = {}  # Cache for forward FLOP computation
        
        for epoch in range(epochs):
            start = time.time()
            model.train()
            total_loss = 0.0
            total_correct = 0
            total_samples = 0
            
            pbar = tqdm(enumerate(train_loader), total=len(train_loader), 
                        desc=f"Epoch {epoch+1}/{epochs}", leave=True)
            for step, batch in pbar:
                step_start_time = time.time()
                global_step += 1
                batch = {k: v.to(device) for k, v in batch.items()}
                
                optimizer.zero_grad(set_to_none=True)
                
                # Forward pass with timing
                forward_start = time.time()
                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["label"],
                )
                loss = outputs.loss
                logits = outputs.logits
                forward_time = time.time() - forward_start
                
                # Compute forward FLOPs (use input_ids for FLOP counting)
                forward_flops = compute_forward_flops(model, batch["input_ids"], cache=flop_cache)
                
                # Backward pass with timing
                backward_start = time.time()
                loss.backward()
                clip_grad_norm_(model.parameters(), max_grad_norm)
                backward_time = time.time() - backward_start
                backward_flops = backward_flop_calc(forward_flops, optimizer)
                
                # Optimizer step with timing
                opt_start = time.time()
                opt_class_name = type(optimizer).__name__
                if opt_class_name == 'CatOptimiser':
                    optimiser_flop_dict = optimizer.step()
                    optimiser_flops = sum(optimiser_flop_dict.values())
                elif opt_class_name in ('ShampooOptimizer', 'KFACOptimizer'):
                    optimiser_flop_dict = optimizer.step()
                    optimiser_flops = sum(optimiser_flop_dict.values())
                else:
                    optimizer.step()
                    optimiser_flops = nonCAT_optimiser_flops(model, optimizer)
                    optimiser_flop_dict = None
                opt_time = time.time() - opt_start
                
                scheduler.step()
                step_time = time.time() - step_start_time
                
                # Track metrics
                batch_size_actual = batch["label"].size(0)
                total_loss += loss.item() * batch_size_actual
                preds = torch.argmax(logits, dim=-1)
                total_correct += (preds == batch["label"]).sum().item()
                total_samples += batch_size_actual
                
                # Compute batch accuracy
                batch_acc = (preds == batch["label"]).float().mean().item() * 100.0
                
                _to_log = {
                    'epoch': epoch + 1,
                    'step': step,
                    'global_step': global_step,
                    'train_loss': loss.item(),
                    'train_acc1': batch_acc,
                    'step_time': step_time,
                    'forward_time': forward_time,
                    'forward_flops': forward_flops,
                    'backward_time': backward_time,
                    'backward_flops': backward_flops,
                    'opt_time': opt_time,
                    'lr': scheduler.get_last_lr()[0],
                    'optimiser_flops': optimiser_flops,
                }
                
                # Add CAT-specific FLOP breakdown if available
                if opt_class_name == 'CatOptimiser' and optimiser_flop_dict is not None:
                    for k, v in optimiser_flop_dict.items():
                        _to_log[f'CAT_OptFLOP_{k}'] = v
                elif opt_class_name in ('ShampooOptimizer', 'KFACOptimizer') and optimiser_flop_dict is not None:
                    for k, v in optimiser_flop_dict.items():
                        _to_log[f'{opt_class_name}_OptFLOP_{k}'] = v
                
                experiment_logging.append(_to_log)
                
                # Update progress bar
                pbar.set_postfix({'loss': f'{loss.item():.4f}', 'lr': f'{scheduler.get_last_lr()[0]:.2e}'})
            
            train_loss = total_loss / total_samples
            train_acc1 = (total_correct / total_samples) * 100.0
            train_perplexity = math.exp(min(train_loss, 100))  # Clamp to avoid overflow
            
            # Evaluation with perplexity
            val_loss, val_acc1, val_perplexity = evaluate_glue(model, test_loader)
            
            if val_acc1 > best_acc:
                best_acc = val_acc1
                best_state = deepcopy(model.state_dict())
            
            epoch_time = time.time() - start
            
            print(
                f"Epoch [{epoch+1:03d}/{epochs}] "
                f"Train Loss {train_loss:.4f} | Train Acc@1 {train_acc1:.2f}% | Train PPL {train_perplexity:.2f} "
                f"| Val Loss {val_loss:.4f} | Val Acc@1 {val_acc1:.2f}% | Val PPL {val_perplexity:.2f} | "
                f"Best {best_acc:.2f}% | Time {epoch_time:.1f}s"
            )
            
            experiment_logging.append({
                'epoch': epoch + 1,
                'train_loss': train_loss,
                'train_acc1': train_acc1,
                'train_perplexity': train_perplexity,
                'val_loss': val_loss,
                'val_acc1': val_acc1,
                'val_perplexity': val_perplexity,
                'best_acc': best_acc,
                'epoch_time': epoch_time,
                'lr': scheduler.get_last_lr()[0],
            })
        
        print(f"\nBest Val Acc for {model_name} on GLUE-{glue_task.upper()}: {best_acc:.2f}%")
        if best_state is not None:
            model.load_state_dict(best_state)
        experiment_logging.save()
        
        results[glue_task] = (model, tokenizer)
    
    # Return single result for backward compatibility if only one task
    if len(glue_tasks) == 1:
        return results[glue_tasks[0]]
    return results
