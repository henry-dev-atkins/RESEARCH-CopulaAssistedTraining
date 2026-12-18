#!/usr/bin/env python3
"""Generate text from a locally trained checkpoint using its dataset tokenizer."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import math
from pathlib import Path
import re
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nanochat.data import load_tokenizer, read_metadata


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Trusted local training checkpoint; loading uses Python pickle")
    parser.add_argument("--data", type=Path, required=True, help="Prepared token directory containing meta.json")
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8, help="Use 0 for greedy decoding")
    parser.add_argument("--top-k", type=int, default=50, help="Use 0 to disable top-k filtering")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0")
    parser.add_argument("--dtype", choices=("auto", "float32", "bfloat16", "float16"), default="auto")
    parser.add_argument("--ignore-eos", action="store_true", help="Continue sampling across end-of-document tokens")
    parser.add_argument("--cpu-threads", type=int, default=1, help="CPU inference threads (small models usually need only one)")
    args = parser.parse_args(argv)
    if (args.max_new_tokens < 0 or not math.isfinite(args.temperature)
            or args.temperature < 0 or args.top_k < 0):
        parser.error("max-new-tokens, temperature, and top-k must be nonnegative")
    if args.cpu_threads < 1:
        parser.error("cpu-threads must be a positive integer")
    if args.device not in ("auto", "cpu") and not re.fullmatch(r"cuda(?::[0-9]+)?", args.device):
        parser.error("device must be auto, cpu, cuda, or cuda:<index>")
    return args


def validate_checkpoint_data(checkpoint, data):
    """Check the locally loaded checkpoint belongs to these token metadata.

    This validates structure and identity *after* loading. It cannot make pickle
    safe: the caller must only open checkpoints they created or otherwise trust.
    Token binary files are not needed to reconstruct the saved tokenizer.
    """
    if (not isinstance(checkpoint, dict) or type(checkpoint.get("format_version")) is not int
            or checkpoint["format_version"] not in (1, 2)):
        raise ValueError("Unsupported training checkpoint format_version")
    model_config = checkpoint.get("model_config")
    if not isinstance(model_config, dict):
        raise ValueError("Checkpoint model_config must be an object")
    metadata = read_metadata(data)
    if (type(model_config.get("vocab_size")) is not int
            or model_config["vocab_size"] != metadata["vocab_size"]):
        raise ValueError("Dataset tokenizer vocabulary does not match checkpoint vocabulary")
    fingerprint = hashlib.sha256((Path(data) / "meta.json").read_bytes()).hexdigest()
    if checkpoint.get("data_fingerprint") != fingerprint:
        raise ValueError("Dataset metadata does not match the checkpoint; use its original --data directory")
    if not isinstance(checkpoint.get("model"), dict):
        raise ValueError("Checkpoint is missing its model state dictionary")
    return metadata


def main(argv=None):
    args = parse_args(argv)

    import torch
    from nanochat.gpt import GPT, GPTConfig

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(args.cpu_threads)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested, but this PyTorch installation cannot access a GPU")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    validate_checkpoint_data(checkpoint, args.data)
    config = GPTConfig(**checkpoint["model_config"])
    tokenizer = load_tokenizer(args.data)
    model = GPT(config)
    model.init_weights()
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device).eval()

    dtype_name = args.dtype
    if dtype_name == "auto":
        dtype_name = ("bfloat16" if torch.cuda.is_bf16_supported() else "float16") if device.type == "cuda" else "float32"
    if device.type == "cpu" and dtype_name == "float16":
        raise ValueError("Use float32 or bfloat16 for CPU generation")
    context = nullcontext() if dtype_name == "float32" else torch.autocast(device.type, dtype=getattr(torch, dtype_name))
    input_tokens = tokenizer.encode(args.prompt) or [tokenizer.eos_id]
    generated = []
    with torch.inference_mode(), context:
        for token in model.generate(input_tokens, max_tokens=args.max_new_tokens,
                                    temperature=args.temperature, top_k=args.top_k or None, seed=args.seed):
            if token == tokenizer.eos_id and not args.ignore_eos:
                break
            generated.append(token)
    print(args.prompt + tokenizer.decode(generated))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
