"""Run one config-driven benchmark through the stable local runner command."""
from __future__ import annotations

import argparse
from dataclasses import fields
import json
from pathlib import Path

from scripts.train import TrainConfig, main as train_main, validate_config


def load_request(path: str | Path) -> TrainConfig:
    path = Path(path)
    request = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(request, dict):
        raise ValueError("Benchmark request must be a JSON object")
    base_name = request.get("base_config")
    overrides = request.get("overrides", {})
    if not isinstance(base_name, str) or not base_name:
        raise ValueError("Benchmark request needs a nonempty base_config")
    if not isinstance(overrides, dict):
        raise ValueError("Benchmark request overrides must be a JSON object")
    base_path = path.parent / base_name
    base = json.loads(base_path.read_text(encoding="utf-8"))
    if not isinstance(base, dict):
        raise ValueError("Base training config must be a JSON object")
    field_names = {field.name for field in fields(TrainConfig)}
    unknown = (set(base) | set(overrides)) - field_names
    if unknown:
        raise ValueError(f"unknown override or base field: {sorted(unknown)}")
    effective = {**base, **overrides}
    config = TrainConfig(**effective)
    validate_config(config)
    return config


def parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, default=Path("configs/runner/benchmark_request.json"))
    return parser


def main(argv=None):
    args = parser().parse_args(argv)
    config = load_request(args.request)
    root = Path(__file__).resolve().parents[1]
    runner_dir = root / "temp" / "standard_runner"
    runner_dir.mkdir(parents=True, exist_ok=True)
    effective_path = runner_dir / "effective_config.json"
    effective_path.write_text(json.dumps(config.__dict__, indent=2) + "\n", encoding="utf-8")
    try:
        return train_main(["--config", str(effective_path)])
    finally:
        effective_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
