"""Single-process, single-GPU training. Use --config configs/smoke.json first."""
from __future__ import annotations

import argparse
import contextlib
from dataclasses import asdict, dataclass, fields
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import time

from nanochat.benchmark_metrics import dense_equivalent_flops


@dataclass
class TrainConfig:
    data: str = "data/demo"
    out_dir: str = "outputs/run"
    method: str = "cat"
    optimizer: str = "adamw"
    optimizer_profile: str = "local"
    seed: int = 1337
    device: str = "cuda"
    dtype: str = "auto"
    steps: int = 2000
    batch_size: int = 2
    accumulation_steps: int = 8
    sequence_len: int = 512
    n_layer: int = 6
    n_embd: int = 384
    n_head: int = 6
    n_kv_head: int = 6
    window_pattern: str = "L"
    activation_checkpointing: bool = True
    logit_chunk_size: int = 128
    learning_rate: float = 3e-4
    aux_learning_rate: float = 3e-4
    embedding_learning_rate: float = 0.3
    unembedding_learning_rate: float = 0.008
    scalar_learning_rate: float = 0.5
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    muon_momentum: float = 0.95
    muon_beta2: float = 0.95
    muon_momentum_start: float = 0.85
    muon_momentum_final: float = 0.90
    muon_momentum_warmup_steps: int = 400
    lr_warmup_fraction: float = 0.05
    lr_schedule: str = "cosine"
    lr_warmup_steps: int = 40
    lr_warmdown_fraction: float = 0.65
    final_lr_fraction: float = 0.05
    weight_decay_schedule: str = "constant"
    min_lr_fraction: float = 0.1
    grad_clip: float = 1.0
    active_fraction: float = 0.5
    rank: int = 4
    warmup_steps: int = 32
    refresh_interval: int = 32
    cat_beta: float = 0.95
    cat_ridge: float = 0.05
    variance_floor: float = 1e-12
    selector: str = "cyclic"
    factor_dtype: str = "bfloat16"
    cat_domain: str = "eligible"
    cat_closure: str = "layer"
    skip_inactive_layers: bool = False
    update_inactive: bool = True
    eval_every: int = 100
    eval_batches: int = 16
    save_every: int = 500
    log_every: int = 10
    compile: bool = False
    deterministic: bool = False
    cpu_threads: int = 4
    resume: str = ""
    save_checkpoints: bool = True
    eval_test: bool = False
    verify_data: bool = True
    max_amp_retries: int = 4


def parse_config(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    for f in fields(TrainConfig):
        default = f.default
        flag = "--" + f.name.replace("_", "-")
        kwargs = {"default": argparse.SUPPRESS}
        if isinstance(default, bool):
            kwargs["action"] = argparse.BooleanOptionalAction
        else:
            kwargs["type"] = type(default)
        parser.add_argument(flag, **kwargs)
    args = vars(parser.parse_args(argv))
    config_path = args.pop("config", None)
    values = json.loads(config_path.read_text()) if config_path else {}
    if not isinstance(values, dict):
        parser.error("Config must contain a JSON object")
    unknown = set(values) - {f.name for f in fields(TrainConfig)}
    if unknown:
        parser.error(f"Unknown config fields: {sorted(unknown)}")
    values.update(args)
    config = TrainConfig(**values)
    validate_config(config)
    return config


def validate_config(c):
    for field in fields(TrainConfig):
        value, default = getattr(c, field.name), field.default
        if isinstance(default, bool):
            valid = isinstance(value, bool)
        elif isinstance(default, int):
            valid = isinstance(value, int) and not isinstance(value, bool)
        elif isinstance(default, float):
            valid = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
        else:
            valid = isinstance(value, str)
        if not valid:
            raise ValueError(f"{field.name} must be a finite {type(default).__name__} value")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("Use python -m scripts.train on ONE GPU; do not launch with multi-process torchrun.")
    for name in ("steps", "batch_size", "accumulation_steps", "n_layer", "n_embd", "n_head",
                 "n_kv_head", "eval_batches", "eval_every", "log_every", "cpu_threads",
                 "lr_warmup_steps", "muon_momentum_warmup_steps"):
        if getattr(c, name) <= 0:
            raise ValueError(f"{name} must be positive")
    if c.sequence_len < 2 or c.n_embd < 24 or c.n_embd % c.n_head:
        raise ValueError("sequence_len >= 2, n_embd >= 24 and n_embd divisible by n_head required")
    if c.n_head % c.n_kv_head or (c.n_embd // c.n_head) % 2:
        raise ValueError("n_kv_head must divide n_head; rotary head dimension must be even")
    if c.method not in ("dense", "cat", "zero", "last", "ema"):
        raise ValueError("Unknown method")
    if c.optimizer not in ("adamw", "muon", "sgd"):
        raise ValueError("Unknown optimizer")
    if c.optimizer_profile not in ("local", "nanochat_reference"):
        raise ValueError("optimizer_profile must be local or nanochat_reference")
    if c.optimizer_profile == "nanochat_reference" and c.optimizer != "muon":
        raise ValueError("nanochat_reference profile requires optimizer=muon")
    if c.device not in ("cuda", "cpu") or c.dtype not in ("auto", "float32", "float16", "bfloat16"):
        raise ValueError("device must be cuda/cpu and dtype auto/float32/float16/bfloat16")
    if c.compile and c.method != "dense":
        raise ValueError("Dynamic CAT masks use eager execution. Compare against --method dense --compile separately.")
    for key in ("learning_rate", "aux_learning_rate", "embedding_learning_rate",
                "unembedding_learning_rate", "scalar_learning_rate", "grad_clip"):
        if not math.isfinite(getattr(c, key)) or getattr(c, key) <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if c.lr_schedule not in ("cosine", "nanochat_reference"):
        raise ValueError("lr_schedule must be cosine or nanochat_reference")
    if c.weight_decay_schedule not in ("constant", "cosine"):
        raise ValueError("weight_decay_schedule must be constant or cosine")
    if not 0 <= c.lr_warmup_fraction < 1 or not 0 <= c.min_lr_fraction <= 1:
        raise ValueError("Invalid learning-rate schedule")
    if c.lr_schedule == "nanochat_reference" and (
            not 0 < c.lr_warmdown_fraction <= 1
            or not 0 <= c.final_lr_fraction <= 1
            or c.lr_warmup_steps >= c.steps):
        raise ValueError("Invalid nanochat learning-rate schedule")
    if c.save_every < 0 or c.logit_chunk_size < 0 or c.weight_decay < 0:
        raise ValueError("save_every, logit_chunk_size, weight_decay cannot be negative")
    for name in ("beta1", "beta2", "muon_momentum", "muon_beta2", "muon_momentum_start",
                 "muon_momentum_final", "cat_beta"):
        if not 0 <= getattr(c, name) < 1:
            raise ValueError(f"{name} must be in [0, 1)")
    if (not 0 <= c.cat_ridge <= 1 or not 2**-126 <= c.variance_floor <= (2 - 2**-23) * 2**127
            or c.max_amp_retries < 0):
        raise ValueError("cat_ridge must be in [0,1], variance_floor must fit positive normal float32, max_amp_retries nonnegative")
    if not c.window_pattern or any(ch not in "SL" for ch in c.window_pattern):
        raise ValueError("window_pattern must contain only S and L")
    if not 0 < c.active_fraction <= 1 or c.rank < 1 or c.warmup_steps < 0 or c.refresh_interval < 0:
        raise ValueError("Invalid CAT observation or rank settings")
    if c.cat_domain not in ("eligible", "all") or not 0 <= c.seed < 2**63 - 17011:
        raise ValueError("cat_domain must be eligible/all; seed must be nonnegative and below 2**63-17011")
    if c.cat_closure not in ("matrix", "layer"):
        raise ValueError("cat_closure must be matrix/layer")
    if (c.method == "cat" and c.cat_closure != "layer" and c.active_fraction < 1
            and c.warmup_steps < 2 and c.refresh_interval == 0):
        raise ValueError("CAT needs at least two warmup observations or periodic full probes to learn covariance")
    if c.selector not in ("random", "cyclic", "window"):
        raise ValueError("selector must be random/cyclic/window")
    if c.factor_dtype not in ("float32", "bfloat16"):
        raise ValueError("factor_dtype must be float32/bfloat16")


def lr_multiplier(step, config):
    if config.lr_schedule == "nanochat_reference":
        warmup = config.lr_warmup_steps
        warmdown = round(config.lr_warmdown_fraction * config.steps)
        warmdown_start = config.steps - warmdown
        if step < warmup:
            return (step + 1) / warmup
        if step <= warmdown_start:
            return 1.0
        progress = (config.steps - 1 - step) / max(1, warmdown - 1)
        return config.final_lr_fraction + progress * (1 - config.final_lr_fraction)
    warmup = int(config.steps * config.lr_warmup_fraction)
    if warmup and step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, config.steps - warmup - 1)
    return config.min_lr_fraction + (1 - config.min_lr_fraction) * 0.5 * (1 + math.cos(math.pi * progress))


def schedule_optimizer(optimizer, step, config):
    """Apply the configured learning-rate and Muon schedules to one optimizer."""
    multiplier = lr_multiplier(step, config)
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * multiplier
        if config.optimizer_profile == "nanochat_reference" and group.get("kind") == "muon":
            warmdown = round(config.lr_warmdown_fraction * config.steps)
            warmdown_start = config.steps - warmdown
            if step < config.muon_momentum_warmup_steps:
                fraction = step / config.muon_momentum_warmup_steps
                group["momentum"] = (
                    (1 - fraction) * config.muon_momentum_start
                    + fraction * config.muon_momentum
                )
            elif step >= warmdown_start:
                fraction = (step - warmdown_start) / max(1, warmdown - 1)
                group["momentum"] = (
                    (1 - fraction) * config.muon_momentum
                    + fraction * config.muon_momentum_final
                )
            else:
                group["momentum"] = config.muon_momentum
            if config.weight_decay_schedule == "cosine":
                group["weight_decay"] = config.weight_decay * 0.5 * (
                    1 + math.cos(math.pi * step / max(1, config.steps - 1))
                )
    return multiplier


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def data_identity(path, verify=True):
    from nanochat.data import read_metadata, verify_dataset
    path = Path(path)
    raw = (path / "meta.json").read_bytes()
    meta = verify_dataset(path) if verify else read_metadata(path)
    return hashlib.sha256(raw).hexdigest(), meta


def resolve_dtype(device_type, requested, bf16_supported=False):
    if requested == "auto":
        return ("bfloat16" if bf16_supported else "float16") if device_type == "cuda" else "float32"
    if device_type == "cpu" and requested == "float16":
        raise ValueError("CPU float16 training is unsupported; use float32 or bfloat16")
    if device_type == "cuda" and requested == "bfloat16" and not bf16_supported:
        raise ValueError("This GPU does not support bfloat16; choose float16 or float32")
    return requested


def validate_resume(saved, c, model_config, data_fingerprint, source, execution):
    """Validate BEFORE loading any state or changing existing output files."""
    if saved.get("format_version") not in (1, 2):
        raise ValueError("Unsupported training checkpoint format_version")
    if saved.get("data_fingerprint") != data_fingerprint or saved.get("model_config") != model_config:
        raise ValueError("Checkpoint model or data does not match this run")
    previous = TrainConfig(**saved["config"])
    ignored = {"data", "out_dir", "resume", "eval_test", "verify_data", "cpu_threads"}
    mismatches = [key for key, value in asdict(c).items()
                  if key not in ignored and getattr(previous, key) != value]
    if mismatches:
        raise ValueError(f"Resume config mismatch: {mismatches}. Reuse the original config/horizon.")
    if saved.get("source_fingerprint") is not None and saved["source_fingerprint"] != source:
        raise ValueError("Checkpoint executable source differs; exact resume requires the original source")
    prior_execution = saved.get("execution")
    if prior_execution is not None and prior_execution != execution:
        raise ValueError("Resume device type or resolved compute dtype differs from the checkpoint")
    # Legacy checkpoints lack resolved dtype. The scaler still identifies FP16.
    if bool(saved.get("scaler")) != (execution["compute_dtype"] == "float16"):
        raise ValueError("Checkpoint GradScaler precision differs from this run")
    step = saved.get("step")
    tokens = saved.get("tokens")
    if isinstance(step, bool) or not isinstance(step, int) or not 0 <= step <= c.steps:
        raise ValueError("Checkpoint step is outside the configured horizon")
    if tokens != step * c.batch_size * c.sequence_len * c.accumulation_steps:
        raise ValueError("Checkpoint tokens do not match its step and batch geometry")
    for key in ("training_seconds", "elapsed_seconds", "best_val"):
        value = saved.get(key)
        if not isinstance(value, (float, int)) or isinstance(value, bool) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Checkpoint {key} is invalid")


def truncate_metrics(path, step):
    """Recover a checkpoint-consistent log, dropping torn trailing records."""
    path = Path(path)
    if not path.exists():
        return False
    records = {}
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (isinstance(row, dict) and isinstance(row.get("step"), int)
                and not isinstance(row["step"], bool) and 0 <= row["step"] <= step):
            records[row["step"]] = row
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(records[k], allow_nan=False) + "\n" for k in sorted(records)))
    temporary.replace(path)
    return step in records


def run(c):
    validate_config(c)
    # Lazy imports keep --help and config/manifest validation usable without PyTorch.
    import numpy as np
    import torch
    from nanochat.cat import CATConfig, CATController
    from nanochat.data import TokenData
    from nanochat.gpt import GPT, GPTConfig
    from nanochat.optim import build_optimizer
    from nanochat.provenance import source_fingerprint

    session_start = time.perf_counter()
    device = torch.device(c.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Install CUDA-enabled PyTorch; use --device cpu only for smoke tests.")
    if device.type == "cpu":
        torch.set_num_threads(c.cpu_threads)
    if c.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(c.seed)
    np.random.seed(c.seed % 2**32)
    torch.manual_seed(c.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(c.seed)
    torch.use_deterministic_algorithms(c.deterministic)
    torch.set_float32_matmul_precision("highest" if c.deterministic else "high")
    dtype_name = resolve_dtype(device.type, c.dtype, device.type == "cuda" and torch.cuda.is_bf16_supported())
    execution = {"device_type": device.type, "compute_dtype": dtype_name, "torch_version": str(torch.__version__)}
    source = source_fingerprint()
    dtype = getattr(torch, dtype_name)

    def autocast():
        return torch.autocast(device.type, dtype=dtype) if dtype != torch.float32 else contextlib.nullcontext()

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    out = Path(c.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not c.resume and any((out / f).exists() for f in ("last.pt", "best.pt", "metrics.jsonl", "summary.json", "config.json")):
        raise FileExistsError(f"{out} already contains a run; use --resume or a new --out-dir")
    fingerprint, data_meta = data_identity(c.data, c.verify_data)
    train_data = TokenData(c.data, c.sequence_len, c.batch_size, c.seed, split="train")
    model_config = GPTConfig(sequence_len=c.sequence_len, vocab_size=data_meta["vocab_size"],
                             n_layer=c.n_layer, n_embd=c.n_embd, n_head=c.n_head, n_kv_head=c.n_kv_head,
                             window_pattern=c.window_pattern, activation_checkpointing=c.activation_checkpointing,
                             logit_chunk_size=c.logit_chunk_size)
    model = GPT(model_config).to(device)
    model.init_weights()
    cat_config = CATConfig(method=c.method if c.method != "dense" else "cat", active_fraction=c.active_fraction,
                           rank=c.rank, warmup_steps=c.warmup_steps, refresh_interval=c.refresh_interval,
                           beta=c.cat_beta, ridge=c.cat_ridge, variance_floor=c.variance_floor,
                           selector=c.selector, seed=c.seed + 17011, factor_dtype=c.factor_dtype, domain=c.cat_domain,
                           closure=c.cat_closure, skip_inactive_layers=c.skip_inactive_layers,
                           update_inactive=c.update_inactive)
    cat_setup_start = time.perf_counter()
    controller = CATController(model, cat_config) if c.method != "dense" else None
    cat_setup_seconds = time.perf_counter() - cat_setup_start
    optimizer = build_optimizer(
        model,
        c.optimizer,
        c.learning_rate,
        c.weight_decay,
        beta1=c.beta1,
        beta2=c.beta2,
        aux_learning_rate=c.aux_learning_rate,
        muon_momentum=c.muon_momentum,
        muon_beta2=c.muon_beta2,
        compile_step=c.compile,
        cat_controller=(controller if c.method == "cat" and c.active_fraction < 1 else None),
        optimizer_profile=c.optimizer_profile,
        embedding_learning_rate=c.embedding_learning_rate,
        unembedding_learning_rate=c.unembedding_learning_rate,
        scalar_learning_rate=c.scalar_learning_rate,
    )
    for group in optimizer.param_groups:
        group.setdefault("initial_lr", group["lr"])
    scaler = torch.amp.GradScaler(device.type, enabled=dtype == torch.float16)
    hardware = {"device_type": device.type, "device_name": torch.cuda.get_device_name() if device.type == "cuda" else platform.processor(),
                "cuda": torch.version.cuda, "torch": torch.__version__, "python": platform.python_version(),
                "compute_dtype": dtype_name, "world_size": 1, "parameter_count": sum(p.numel() for p in model.parameters()),
                "compiled": c.compile}
    start_step, tokens, training_seconds, elapsed_offset, best_val = 0, 0, 0., 0., float("inf")
    warmup_training_seconds = 0.
    steady_training_seconds = 0.
    validation_seconds = 0.
    checkpoint_seconds = 0.
    exact_parameter_observations = 0
    execution_flops_proxy = 0
    latest = {}
    resume_row_present = False
    if c.resume:
        # Only load checkpoints you created/trust: torch checkpoints contain pickle state.
        saved = torch.load(c.resume, map_location="cpu", weights_only=False)
        validate_resume(saved, c, asdict(model_config), fingerprint, source, execution)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        if controller:
            controller.load_state_dict(saved["cat"])
        train_data.load_state_dict(saved["data_state"])
        torch.set_rng_state(saved["torch_rng"].cpu())
        if device.type == "cuda" and saved["cuda_rng"] is not None:
            states = saved["cuda_rng"]
            torch.cuda.set_rng_state(states[0].cpu() if isinstance(states, list) else states.cpu(), device)
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        start_step, tokens = saved["step"], saved["tokens"]
        training_seconds, elapsed_offset = saved["training_seconds"], saved["elapsed_seconds"]
        warmup_training_seconds = saved.get("warmup_training_seconds", 0.)
        steady_training_seconds = saved.get("steady_training_seconds", 0.)
        validation_seconds = saved.get("validation_seconds", 0.)
        checkpoint_seconds = saved.get("checkpoint_seconds", 0.)
        best_val, latest = saved["best_val"], saved.get("latest", {})
        exact_parameter_observations = saved.get("exact_parameter_observations", 0)
        execution_flops_proxy = int(saved.get("execution_flops_proxy", latest.get("execution_flops_proxy", 0)))
        resume_row_present = truncate_metrics(out / "metrics.jsonl", start_step)
        del saved  # release the CPU snapshot after state has been transferred
    training_model = torch.compile(model) if c.compile else model
    setup_seconds = time.perf_counter() - session_start
    atomic_json(out / "config.json", asdict(c))
    atomic_json(out / "hardware.json", hardware)
    atomic_json(out / "summary.json", {"status": "running", "config": asdict(c), "hardware": hardware,
                                       "data_fingerprint": fingerprint, "source_fingerprint": source, "final": latest})
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def elapsed():
        return elapsed_offset + time.perf_counter() - session_start

    def evaluate(split="val"):
        # Recreate the same sampler on every evaluation, independent of training/selector RNG.
        nonlocal validation_seconds
        evaluation_start = time.perf_counter()
        loader = TokenData(c.data, c.sequence_len, c.batch_size, 20240517, split=split)
        was_training = model.training
        model.eval()
        total = 0.
        correct = 0
        scored = 0
        try:
            with torch.no_grad(), autocast():
                for _ in range(c.eval_batches):
                    x, y = loader.next_batch(device)
                    losses = model(x, targets=y, loss_reduction="none")
                    mask = y.reshape(-1).ne(-1)
                    total += float(losses[mask].sum().item())
                    predictions = model(x).argmax(dim=-1)
                    correct += int((predictions.eq(y) & y.ne(-1)).sum().item())
                    scored += int(mask.sum().item())
        finally:
            model.train(was_training)
        validation_seconds += time.perf_counter() - evaluation_start
        loss = total / max(scored, 1)
        if not math.isfinite(loss):
            raise FloatingPointError("Non-finite evaluation loss")
        return {f"{split}_loss": loss, f"{split}_perplexity": math.exp(min(loss, 80)),
                f"{split}_token_accuracy": correct / max(scored, 1),
                f"{split}_tokens": scored}

    def checkpoint(step, filename):
        nonlocal checkpoint_seconds
        checkpoint_start = time.perf_counter()
        sync()
        state = {"format_version": 2, "model": model.state_dict(), "model_config": asdict(model_config),
                 "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                 "cat": controller.state_dict() if controller else None, "config": asdict(c),
                 "data_state": train_data.state_dict(), "data_fingerprint": fingerprint,
                 "source_fingerprint": source, "execution": execution,
                 "step": step, "tokens": tokens, "training_seconds": training_seconds,
                 "warmup_training_seconds": warmup_training_seconds,
                 "steady_training_seconds": steady_training_seconds,
                 "validation_seconds": validation_seconds,
                 "checkpoint_seconds": checkpoint_seconds,
                 "exact_parameter_observations": exact_parameter_observations,
                 "execution_flops_proxy": execution_flops_proxy,
                 "elapsed_seconds": elapsed(), "best_val": best_val, "latest": latest,
                 "torch_rng": torch.get_rng_state(),
                 "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                 "python_rng": random.getstate(), "numpy_rng": np.random.get_state()}
        temp = out / (filename + ".tmp")
        torch.save(state, temp)
        temp.replace(out / filename)
        checkpoint_seconds += time.perf_counter() - checkpoint_start

    def record(row):
        with (out / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        print(json.dumps(row, allow_nan=False), flush=True)

    if start_step == 0 and not c.resume:
        latest = {"step": 0, "tokens": 0, **evaluate(), "elapsed_seconds": elapsed(), "training_seconds": 0.}
        best_val = latest["val_loss"]
        record(latest)
        if c.save_checkpoints:
            checkpoint(0, "best.pt")
    elif c.resume and not resume_row_present and latest:
        record(latest)
    model.train()
    tokens_per_step = c.batch_size * c.sequence_len * c.accumulation_steps
    for step in range(start_step, c.steps):
        sync()
        step_start = time.perf_counter()
        cat_metrics = {}
        # Preserve the exact minibatches/selection on FP16 scale-overflow retries.
        # Snapshot overhead occurs only in the GradScaler path.
        amp_enabled = scaler.is_enabled()
        data_before = train_data.state_dict() if amp_enabled else None
        torch_rng_before = torch.get_rng_state() if amp_enabled else None
        cuda_rng_before = torch.cuda.get_rng_state(device) if amp_enabled and device.type == "cuda" else None
        try:
            for attempt in range(c.max_amp_retries + 1 if amp_enabled else 1):
                optimizer.zero_grad(set_to_none=True)
                if controller:
                    cat_metrics.update(controller.begin_step(step))
                loss_sum = torch.zeros((), device=device)
                active_layers = (
                    controller.active_layer_indices
                    if controller is not None and c.method == "cat"
                    and c.cat_closure == "layer"
                    else None
                )
                if active_layers is not None and len(active_layers) == c.n_layer:
                    active_layers = None
                microbatches = [train_data.next_batch(device) for _ in range(c.accumulation_steps)]
                combined_prefix = None
                microbatch_size = microbatches[0][0].shape[0]
                if active_layers is not None and c.skip_inactive_layers:
                    combined_x = torch.cat([x for x, _ in microbatches], dim=0)
                    with autocast():
                        combined_prefix = training_model.prepare_prefix(combined_x, min(active_layers))
                    del combined_x
                for microbatch_index, (x, y) in enumerate(microbatches):
                    prefix_cache = None
                    if combined_prefix is not None:
                        start = microbatch_index * microbatch_size
                        end = start + microbatch_size
                        prefix_cache = tuple(
                            value[start:end] if value is not None else None
                            for value in combined_prefix
                        )
                    with autocast():
                        if active_layers is None:
                            loss = training_model(x, targets=y)
                        else:
                            loss = training_model(
                                x, targets=y, active_layers=active_layers,
                                skip_inactive_layers=(active_layers is not None and c.skip_inactive_layers),
                                prefix_cache=prefix_cache,
                            )
                        loss_sum += loss.detach().float()
                        scaler.scale(loss / c.accumulation_steps).backward()
                scaler.unscale_(optimizer)
                if not torch.isfinite(loss_sum).item():
                    raise FloatingPointError("Nonfinite forward loss; loss scaling cannot repair this")
                if amp_enabled:
                    exact_grads = [p.grad for p in model.parameters() if p.grad is not None]
                    finite = bool(exact_grads) and torch.stack([torch.isfinite(g).all() for g in exact_grads]).all().item()
                    if not finite:
                        if attempt == c.max_amp_retries:
                            raise FloatingPointError("FP16 gradients still overflow after the configured scale retries")
                        previous_scale = scaler.get_scale()
                        # unscale_ recorded the nonfinite gradients, so this
                        # public step skips the update and update() lowers scale.
                        scaler.step(optimizer)
                        scaler.update()
                        if scaler.get_scale() >= previous_scale:
                            raise FloatingPointError("GradScaler did not reduce an overflowing scale")
                        if controller:
                            controller.abort_step()
                        train_data.load_state_dict(data_before)
                        torch.set_rng_state(torch_rng_before)
                        if cuda_rng_before is not None:
                            torch.cuda.set_rng_state(cuda_rng_before, device)
                        continue
                break
            if controller:
                virtual = (device.type == "cuda" and c.method == "cat"
                           and c.active_fraction < 1
                           and bool(controller._predicted_inactive_names))
                cat_metrics.update(controller.complete_step(materialize=not virtual))
                grad_norm = (controller.clip_grad_norm_(c.grad_clip)
                             if virtual else
                              torch.nn.utils.clip_grad_norm_(model.parameters(), c.grad_clip, error_if_nonfinite=True))
            else:
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), c.grad_clip, error_if_nonfinite=True)
            multiplier = schedule_optimizer(optimizer, step, c)
            scaler.step(optimizer)
            scaler.update()
            sync()
        except BaseException:
            if controller:
                controller.abort_step()
            raise
        step_seconds = time.perf_counter() - step_start
        training_seconds += step_seconds
        if cat_metrics.get("warmup", False):
            warmup_training_seconds += step_seconds
        else:
            steady_training_seconds += step_seconds
        tokens += tokens_per_step
        exact_parameter_observations += cat_metrics.get("active_parameters", hardware["parameter_count"])
        active_fraction = cat_metrics.get("actual_active_fraction", 1.0)
        execution_flops_proxy += int(
            2 * tokens_per_step * hardware["parameter_count"] * (2 + active_fraction)
        )
        cat_warmup_end = c.method == "cat" and c.warmup_steps > 0 and step + 1 == c.warmup_steps
        row = {"step": step + 1, "tokens": tokens, "train_loss": float(loss_sum.item()) / c.accumulation_steps,
               "training_seconds": training_seconds, "step_seconds": step_seconds,
               "tokens_per_second": tokens_per_step / step_seconds, "grad_norm": float(grad_norm.item()),
               "amp_retries": attempt, "loss_scale": scaler.get_scale(),
               "learning_rate": c.learning_rate * multiplier,
               "optimizer_profile": c.optimizer_profile,
               "lr_multiplier": multiplier,
               "peak_memory_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else 0,
               "peak_reserved_bytes": torch.cuda.max_memory_reserved() if device.type == "cuda" else 0,
               "method": c.method, "optimizer": c.optimizer, "seed": c.seed,
               "cat_warmup_end": cat_warmup_end, **cat_metrics}
        row["dense_equivalent_flops"] = dense_equivalent_flops(hardware["parameter_count"], tokens)
        row["execution_flops_proxy"] = execution_flops_proxy
        row["cumulative_exact_parameter_fraction"] = exact_parameter_observations / ((step + 1) * hardware["parameter_count"])
        evaluated = (step + 1) % c.eval_every == 0 or step + 1 == c.steps or cat_warmup_end
        if evaluated:
            row.update(evaluate())
        row["elapsed_seconds"] = elapsed()
        latest = row
        if (step + 1) % c.log_every == 0 or evaluated:
            record(row)
        if evaluated and row["val_loss"] < best_val:
            best_val = row["val_loss"]
            if c.save_checkpoints:
                checkpoint(step + 1, "best.pt")
        if c.save_checkpoints and c.save_every and (step + 1) % c.save_every == 0:
            checkpoint(step + 1, "last.pt")
    if "val_loss" not in latest:
        latest.update(evaluate())
    if c.eval_test:
        # Final checkpoint test evaluation; no test score participates in model selection.
        latest.update(evaluate("test"))
    if c.save_checkpoints:
        checkpoint(c.steps, "last.pt")
    latest["elapsed_seconds"] = elapsed()
    latest["training_tokens_per_second"] = tokens / training_seconds if training_seconds else 0.
    summary = {"status": "complete", "config": asdict(c), "model_config": asdict(model_config),
               "hardware": hardware, "data_fingerprint": fingerprint, "source_fingerprint": source,
               "data_source": data_meta.get("source", {}),
               "timing": {"setup_seconds": setup_seconds,
                          "cat_setup_seconds": cat_setup_seconds,
                          "warmup_training_seconds": warmup_training_seconds,
                          "steady_training_seconds": steady_training_seconds,
                          "validation_seconds": validation_seconds,
                          "checkpoint_seconds": checkpoint_seconds,
                          "task_evaluation_seconds": 0.0,
                          "wall_seconds": latest.get("elapsed_seconds", 0.0)},
               "compute": {"formula": "dense=6*parameters*tokens; execution=2*tokens*parameters*(2+active_fraction)",
                           "dense_equivalent_flops": dense_equivalent_flops(hardware["parameter_count"], tokens),
                           "execution_flops_proxy": execution_flops_proxy},
               "final": latest, "best_val_loss": best_val,
               "validation": {"finite": True, "execution": "cuda" if device.type == "cuda" else "cpu_smoke",
                              "competitive_claim_verified": False, "gpu_parity_verified": False,
                              "strict_no_dense_materialization": False,
                              "profiled": False, "data_checksums_verified": c.verify_data,
                              "note": "Performance/quality measurements alone do not establish parity or superiority."}}
    atomic_json(out / "summary.json", summary)
    print(f"Complete: {out / 'summary.json'}", flush=True)
    return summary


def main(argv=None):
    c = parse_config(argv)
    try:
        run(c)
    except Exception as error:
        # Keep an existing completed result intact if this was an accidental overwrite request.
        path = Path(c.out_dir) / "summary.json"
        if path.exists():
            try:
                state = json.loads(path.read_text())
                if state.get("status") == "running":
                    state.update(status="failed", error=f"{type(error).__name__}: {error}")
                    atomic_json(path, state)
            except (OSError, json.JSONDecodeError):
                pass
        raise


if __name__ == "__main__":
    main()
