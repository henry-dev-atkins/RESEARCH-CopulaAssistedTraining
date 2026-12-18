"""Evaluate deterministic multiple-choice tasks against a local checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time


def choose_answer(scores: list[float]) -> int:
    """Return the first index with the highest finite score."""
    if not scores or any(not isinstance(score, (int, float)) or not math.isfinite(score)
                         for score in scores):
        raise ValueError("Choice scores must be a nonempty list of finite numbers")
    return max(range(len(scores)), key=lambda index: scores[index])


def validate_manifest(manifest: dict) -> dict:
    """Validate the JSON task manifest used for deterministic scoring."""
    if not isinstance(manifest, dict) or manifest.get("format_version") != 1:
        raise ValueError("Task manifest format_version must be 1")
    if not isinstance(manifest.get("suite"), str) or not manifest["suite"]:
        raise ValueError("Task manifest suite must be a nonempty string")
    if manifest.get("tokenizer") not in ("byte", "gpt2"):
        raise ValueError("Task manifest tokenizer must be byte or gpt2")
    tasks = manifest.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("Task manifest tasks must be a nonempty list")
    identifiers = []
    for task in tasks:
        if not isinstance(task, dict):
            raise ValueError("Each task must be an object")
        if not isinstance(task.get("id"), str) or not task["id"]:
            raise ValueError("Each task needs a nonempty id")
        if not isinstance(task.get("prompt"), str) or not task["prompt"]:
            raise ValueError(f"Task {task.get('id', '<unknown>')} needs a string prompt")
        choices = task.get("choices")
        if not isinstance(choices, list) or len(choices) < 2 or any(not isinstance(c, str) for c in choices):
            raise ValueError(f"Task {task['id']} needs at least two string choices")
        answer = task.get("answer")
        if not isinstance(answer, int) or isinstance(answer, bool) or not 0 <= answer < len(choices):
            raise ValueError(f"Task {task['id']} answer is outside its choices")
        identifiers.append(task["id"])
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Task IDs must be unique")
    return manifest


def digest(value: object) -> str:
    """Return a stable SHA-256 digest for JSON-compatible values."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def score_task(model, tokenizer, task: dict, device, sequence_len: int) -> dict:
    """Score choices by summed conditional token log likelihood."""
    import torch

    prompt_tokens = tokenizer.encode(task["prompt"])
    scores = []
    with torch.no_grad():
        for choice in task["choices"]:
            choice_tokens = tokenizer.encode(choice)
            tokens = prompt_tokens + choice_tokens
            if len(tokens) < 2 or len(tokens) > sequence_len:
                raise ValueError(f"Task {task['id']} exceeds the model sequence length")
            inputs = torch.tensor(tokens[:-1], device=device, dtype=torch.long).unsqueeze(0)
            targets = torch.tensor(tokens[1:], device=device, dtype=torch.long).unsqueeze(0)
            losses = model(inputs, targets=targets, loss_reduction="none").reshape(-1)
            scores.append(-float(losses[len(prompt_tokens) - 1:].sum().item()))
    prediction = choose_answer(scores)
    return {"id": task["id"], "answer": task["answer"], "prediction": prediction,
            "correct": prediction == task["answer"], "choice_scores": scores}


def evaluate(args) -> dict:
    """Evaluate one checkpoint and write a bound task result file."""
    import torch
    from nanochat.data import load_tokenizer, read_metadata
    from nanochat.gpt import GPT, GPTConfig

    checkpoint_path = Path(args.checkpoint).resolve(strict=True)
    data_path = Path(args.data).resolve(strict=True)
    manifest_path = Path(args.manifest).resolve(strict=True)
    manifest = validate_manifest(json.loads(manifest_path.read_text(encoding="utf-8")))
    metadata = read_metadata(data_path)
    data_fingerprint = hashlib.sha256((data_path / "meta.json").read_bytes()).hexdigest()
    if manifest["tokenizer"] != metadata["tokenizer"]["name"]:
        raise ValueError("Task tokenizer does not match the prepared dataset tokenizer")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Task evaluation requires an available requested device.")
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if saved.get("data_fingerprint") != data_fingerprint:
        raise ValueError("Checkpoint data does not match the task dataset")
    config = GPTConfig(**saved["model_config"])
    model = GPT(config).to(device)
    model.load_state_dict(saved["model"])
    model.eval()
    tokenizer = load_tokenizer(data_path)
    started = time.perf_counter()
    records = [score_task(model, tokenizer, task, device, config.sequence_len) for task in manifest["tasks"]]
    elapsed = time.perf_counter() - started
    summary_path = checkpoint_path.parent / "summary.json"
    if not summary_path.is_file():
        raise ValueError(f"Checkpoint summary is missing: {summary_path}")
    summary_sha256 = digest(json.loads(summary_path.read_text(encoding="utf-8")))
    result = {"format_version": 1, "suite": manifest["suite"], "manifest_sha256": digest(manifest),
              "checkpoint": str(checkpoint_path), "data_fingerprint": saved["data_fingerprint"],
              "source_fingerprint": saved["source_fingerprint"], "summary_sha256": summary_sha256,
              "task_evaluation_seconds": elapsed, "tasks": records,
              "accuracy": sum(record["correct"] for record in records) / len(records),
              "count": len(records)}
    output = Path(args.output) if args.output else checkpoint_path.parent / "task_metrics.json"
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args(argv)
    result = evaluate(args)
    print(json.dumps({"suite": result["suite"], "accuracy": result["accuracy"],
                      "count": result["count"], "seconds": result["task_evaluation_seconds"]},
                     sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
