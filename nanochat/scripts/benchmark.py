"""Run a sequential, reproducible, single-GPU benchmark sweep (standard library only)."""
from __future__ import annotations

import argparse
from dataclasses import fields
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

from nanochat.provenance import source_fingerprint
from scripts.train import TrainConfig


METHODS = {
    "dense_adamw": ("dense", "adamw"),
    "dense_muon": ("dense", "muon"),
    "cat": ("cat", "adamw"),
    "zero": ("zero", "adamw"),
    "last": ("last", "adamw"),
    "ema": ("ema", "adamw"),
    "cat_all_active": ("cat", "adamw"),
    "cat_muon": ("cat", "muon"),
    "zero_muon": ("zero", "muon"),
    "last_muon": ("last", "muon"),
    "ema_muon": ("ema", "muon"),
    "cat_all_active_muon": ("cat", "muon"),
}
DEFAULT_METHODS = ["dense_adamw", "dense_muon", "cat", "zero", "last", "ema", "cat_all_active"]
TRAIN_CONFIG_FIELDS = {field.name for field in fields(TrainConfig)}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def file_sha256(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def fingerprint_data(path):
    """Hash contents, names and lengths once per sweep, including dataset metadata."""
    path = Path(path).resolve(strict=True)
    files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
    if not files:
        raise ValueError(f"No dataset files found: {path}")
    records = []
    for file in files:
        if file.is_symlink():
            raise ValueError(f"Dataset symlinks are not supported: {file}")
        sha = hashlib.sha256()
        with file.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                sha.update(block)
        records.append({"path": file.name if path.is_file() else file.relative_to(path).as_posix(),
                        "bytes": file.stat().st_size, "sha256": sha.hexdigest()})
    return {"sha256": digest(records), "files": records}


def load_variant_file(path):
    """Load and validate explicit benchmark variants.

    Args:
        path: JSON file containing ``{"variants": [{"id", "overrides"}]}``.

    Returns:
        A list of validated variant dictionaries. Variant identifiers are stable
        manifest labels and overrides are TrainConfig field names.
    """
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("variants"), list) or not payload["variants"]:
        raise ValueError("Variant file must contain a nonempty variants list")
    defaults = payload.get("defaults", {})
    if not isinstance(defaults, dict):
        raise ValueError("Variant defaults must be an object")
    unknown_defaults = set(defaults) - TRAIN_CONFIG_FIELDS
    if unknown_defaults:
        raise ValueError(f"Variant defaults contain unknown fields: {sorted(unknown_defaults)}")
    variants = []
    identifiers = set()
    for variant in payload["variants"]:
        if not isinstance(variant, dict) or not isinstance(variant.get("id"), str) or not variant["id"].strip():
            raise ValueError("Each variant needs a nonempty id")
        identifier = variant["id"].strip()
        if identifier in identifiers:
            raise ValueError("Variant ids must be unique")
        overrides = variant.get("overrides", {})
        if not isinstance(overrides, dict):
            raise ValueError(f"{identifier}: overrides must be an object")
        unknown = set(overrides) - TRAIN_CONFIG_FIELDS
        if unknown:
            raise ValueError(f"{identifier}: unknown override fields: {sorted(unknown)}")
        identifiers.add(identifier)
        variants.append({"id": identifier, "overrides": {**defaults, **overrides}})
    return variants


def _validate_variant_inputs(config, variants, seeds):
    """Validate the shared inputs for explicit variant planning."""
    if not isinstance(config, dict):
        raise ValueError("Config must be a JSON object")
    if not isinstance(variants, list) or not variants:
        raise ValueError("Variants must be a nonempty list")
    if (not seeds or any(not isinstance(seed, int) or isinstance(seed, bool)
                         or seed < 0 or seed >= 2**63 - 17011 for seed in seeds)
            or len(seeds) != len(set(seeds))):
        raise ValueError("Seeds must be unique integers in [0, 2**63-17011)")
    seen = set()
    for variant in variants:
        if not isinstance(variant, dict) or not isinstance(variant.get("id"), str) or not variant["id"].strip():
            raise ValueError("Each variant needs a nonempty id")
        identifier = variant["id"].strip()
        if identifier in seen:
            raise ValueError("Variant ids must be unique")
        overrides = variant.get("overrides", {})
        if not isinstance(overrides, dict):
            raise ValueError(f"{identifier}: overrides must be an object")
        unknown = set(overrides) - TRAIN_CONFIG_FIELDS
        if unknown:
            raise ValueError(f"{identifier}: unknown override fields: {sorted(unknown)}")
        seen.add(identifier)


def plan_variant_jobs(config, data, out_dir, *, variants, seeds, steps=None,
                      device="cuda", dtype="auto", python=sys.executable):
    """Build deterministic jobs from explicit TrainConfig variants.

    Args:
        config: Base training configuration mapping.
        data: Dataset path supplied to every job.
        out_dir: Root directory for variant job directories.
        variants: Validated or raw ``id`` and ``overrides`` dictionaries.
        seeds: Independent integer seeds for every variant.
        steps: Optional common step budget overriding the base config.
        device: Requested training device.
        dtype: Requested training dtype.
        python: Python executable used in generated commands.

    Returns:
        Manifest-ready job dictionaries. Each command reads only its generated
        config file, so every variant uses the same execution path.
    """
    _validate_variant_inputs(config, variants, seeds)
    default_budget = steps if steps is not None else config.get("steps")
    if not isinstance(default_budget, int) or isinstance(default_budget, bool) or default_budget <= 0:
        raise ValueError("Supply positive integer --steps or config.steps")
    jobs = []
    for variant in variants:
        identifier = variant["id"].strip()
        for seed in seeds:
            effective = dict(config)
            effective.update(variant.get("overrides", {}))
            effective.update(seed=seed, device=device, dtype=dtype)
            if steps is not None or "steps" not in effective:
                effective["steps"] = default_budget
            method = effective.get("method", "cat")
            optimizer = effective.get("optimizer", "adamw")
            effective.update(method=method, optimizer=optimizer)
            job_id = f"{identifier}_s{seed}_{digest(effective)[:8]}"
            directory = (Path(out_dir) / job_id).resolve()
            effective.update(data=str(Path(data).resolve()), out_dir=str(directory), resume="")
            config_path = directory / "run_config.json"
            jobs.append({
                "id": job_id,
                "label": identifier,
                "variant_id": identifier,
                "config": effective,
                "config_sha256": digest(effective),
                "lr_scale": None,
                "out_dir": str(directory),
                "command": [python, "-m", "scripts.train", "--config", str(config_path)],
                "status": "planned",
            })
    return jobs


def plan_jobs(config, data, out_dir, *, methods, seeds, lr_scales, active_fractions,
              steps=None, device="cuda", dtype="auto", include_compiled_dense=False,
              muon_learning_rate=0.02, python=sys.executable):
    """Pure job construction, also used by dry runs and the CPU-only tests."""
    if not isinstance(config, dict):
        raise ValueError("Config must be a JSON object")
    if (not seeds or any(not isinstance(s, int) or isinstance(s, bool) or s < 0 or s >= 2**63 - 17011 for s in seeds)
            or len(seeds) != len(set(seeds))):
        raise ValueError("Seeds must be unique integers in [0, 2**63-17011)")
    if len(methods) != len(set(methods)) or not methods:
        raise ValueError("Methods must be nonempty and unique")
    if any(name not in METHODS for name in methods):
        raise ValueError(f"Unknown method; choose from {', '.join(METHODS)}")
    for name, values in (("LR scales", lr_scales), ("active fractions", active_fractions)):
        if not values or len(values) != len(set(values)) or any(not math.isfinite(x) or x <= 0 for x in values):
            raise ValueError(f"{name} must be unique, finite positive numbers")
    if any(x > 1 for x in active_fractions):
        raise ValueError("Active fractions must be at most 1")
    budget = steps if steps is not None else config.get("steps")
    if not isinstance(budget, int) or isinstance(budget, bool) or budget <= 0:
        raise ValueError("Supply positive integer --steps or config.steps")
    base_lr = float(config.get("learning_rate", 3e-4))
    base_aux_lr = float(config.get("aux_learning_rate", 3e-4))
    if any(not math.isfinite(x) or x <= 0 for x in (base_lr, base_aux_lr, muon_learning_rate)):
        raise ValueError("Base learning rates must be finite and positive")
    variants = [(name, False) for name in methods]
    if include_compiled_dense:
        variants += [(name, True) for name in methods if name.startswith("dense_")]
    jobs = []
    for name, compiled in variants:
        method, optimizer = METHODS[name]
        fractions = [1.0] if method == "dense" or name.startswith("cat_all_active") else active_fractions
        for fraction in fractions:
            for scale in lr_scales:
                lr = (muon_learning_rate if optimizer == "muon" else base_lr) * scale
                for seed in seeds:
                    effective = dict(config)
                    effective.update(method=method, optimizer=optimizer, seed=seed, learning_rate=lr,
                                     active_fraction=fraction, steps=budget, device=device, dtype=dtype,
                                     compile=compiled)
                    if optimizer == "muon":
                        # Preserve matrix/auxiliary LR ratio through the common grid.
                        effective["aux_learning_rate"] = base_aux_lr * scale
                    label = name + ("_compiled" if compiled else "")
                    job_id = f"{label}_a{fraction:g}_lr{lr:g}_s{seed}_{digest(effective)[:8]}"
                    directory = (Path(out_dir) / job_id).resolve()
                    # These flags override path fields even if the input preset contains them.
                    effective.update(data=str(Path(data).resolve()), out_dir=str(directory), resume="")
                    config_path = directory / "run_config.json"
                    command = [python, "-m", "scripts.train", "--config", str(config_path),
                               "--data", str(Path(data).resolve()), "--out-dir", str(directory),
                               "--method", method, "--optimizer", optimizer, "--seed", str(seed),
                               "--learning-rate", str(lr), "--active-fraction", str(fraction),
                               "--steps", str(budget), "--device", device, "--dtype", dtype]
                    if compiled:
                        command.append("--compile")
                    jobs.append({"id": job_id, "label": label, "config": effective,
                                 "config_sha256": digest(effective), "lr_scale": scale,
                                 "out_dir": str(directory), "command": command, "status": "planned"})
    return jobs


def validate_summary(summary, job):
    if not isinstance(summary, dict) or not isinstance(summary.get("config"), dict):
        raise ValueError(f"{job['id']}: summary and config must be JSON objects")
    if summary.get("status") != "complete":
        raise ValueError(f"{job['id']}: summary is not complete")
    actual = summary.get("config", {})
    if not isinstance(actual.get("steps"), int) or isinstance(actual["steps"], bool) or actual["steps"] <= 0:
        raise ValueError(f"{job['id']}: config.steps must be a positive integer")
    for key in ("learning_rate", "active_fraction"):
        value = actual.get(key)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{job['id']}: config.{key} must be finite and positive")
    if actual["active_fraction"] > 1:
        raise ValueError(f"{job['id']}: config.active_fraction must be at most 1")
    if "config_sha256" in job and digest(job["config"]) != job["config_sha256"]:
        raise ValueError(f"{job['id']}: manifest config hash differs")
    for key, expected in job["config"].items():
        if key == "resume":
            continue  # A checkpoint path is provenance, not a change to the training treatment.
        if actual.get(key) != expected:
            raise ValueError(f"{job['id']}: summary config differs for {key!r}")
    final = summary.get("final", {})
    if not isinstance(final, dict):
        raise ValueError(f"{job['id']}: final must be a JSON object")
    if (not isinstance(final.get("step"), int) or isinstance(final["step"], bool)
            or final["step"] <= 0 or final["step"] != job["config"].get("steps")):
        raise ValueError(f"{job['id']}: run did not finish the requested step budget")
    for key in ("tokens", "val_loss", "training_seconds", "elapsed_seconds"):
        value = final.get(key)
        invalid = not isinstance(value, (float, int)) or isinstance(value, bool) or not math.isfinite(value)
        if invalid or value < 0 or (key != "val_loss" and value == 0):
            raise ValueError(f"{job['id']}: final.{key} must be finite and {'nonnegative' if key == 'val_loss' else 'positive'}")
    if not isinstance(final["tokens"], int):
        raise ValueError(f"{job['id']}: final.tokens must be an integer")
    dimensions = ("batch_size", "sequence_len", "accumulation_steps")
    if all(key in actual for key in dimensions):
        if any(not isinstance(actual[k], int) or isinstance(actual[k], bool) or actual[k] <= 0 for k in dimensions):
            raise ValueError(f"{job['id']}: invalid token budget dimensions")
        expected_tokens = final["step"] * math.prod(actual[k] for k in dimensions)
        if final["tokens"] != expected_tokens:
            raise ValueError(f"{job['id']}: final.tokens differs from the requested token budget")
    if final["elapsed_seconds"] < final["training_seconds"]:
        raise ValueError(f"{job['id']}: elapsed_seconds is smaller than training_seconds")
    for key in ("peak_memory_bytes", "peak_reserved_bytes"):
        value = final.get(key)
        if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value < 0):
            raise ValueError(f"{job['id']}: final.{key} must be a nonnegative integer")
    perplexity = final.get("val_perplexity")
    if perplexity is not None and (not isinstance(perplexity, (int, float)) or isinstance(perplexity, bool)
            or not math.isfinite(perplexity) or perplexity < 1):
        raise ValueError(f"{job['id']}: final.val_perplexity must be finite and at least 1")
    if not isinstance(summary.get("data_fingerprint"), str) or not summary["data_fingerprint"]:
        raise ValueError(f"{job['id']}: missing data_fingerprint")


def read_metrics(path, summary, *, required=False):
    """Validate the recorded trajectory before using it for time-to-target claims."""
    path = Path(path)
    if not path.exists():
        if required:
            raise ValueError(f"Completed metrics are missing: {path}")
        return []
    config, final = summary["config"], summary["final"]
    previous, rows = None, []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("row must be an object")
            step = row.get("step")
            if not isinstance(step, int) or isinstance(step, bool) or not 0 <= step <= final["step"]:
                raise ValueError("step is outside the completed budget")
            for key in ("tokens", "training_seconds", "elapsed_seconds"):
                value = row.get(key)
                if (not isinstance(value, (float, int)) or isinstance(value, bool)
                        or not math.isfinite(value) or not 0 <= value <= final[key]):
                    raise ValueError(f"invalid {key}")
                if previous is not None and value < previous[key]:
                    raise ValueError(f"{key} decreased")
            if not isinstance(row["tokens"], int) or row["tokens"] * final["step"] != final["tokens"] * step:
                raise ValueError("tokens do not match the step budget")
            if row["elapsed_seconds"] < row["training_seconds"]:
                raise ValueError("elapsed time is smaller than training time")
            if "cat_warmup_end" in row and not isinstance(row["cat_warmup_end"], bool):
                raise ValueError("cat_warmup_end must be boolean")
            if previous is not None and step <= previous["step"]:
                raise ValueError("steps must be strictly increasing")
            if "val_loss" in row and (not isinstance(row["val_loss"], (int, float))
                    or isinstance(row["val_loss"], bool) or not math.isfinite(row["val_loss"]) or row["val_loss"] < 0):
                raise ValueError("invalid val_loss")
            for key in ("method", "optimizer", "seed"):
                if key in row and row[key] != config.get(key):
                    raise ValueError(f"{key} differs from config")
            # row.learning_rate is the scheduled LR, not config.learning_rate.
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"Invalid metrics at {path}:{line_number}: {exc}") from exc
        rows.append(row)
        previous = row
    if not rows or any(rows[-1].get(k) != final[k] for k in ("step", "tokens", "val_loss", "training_seconds")):
        raise ValueError(f"Final metrics differ from completed summary: {path}")
    return [row for row in rows if "val_loss" in row]


def csv_values(text, cast):
    try:
        return [cast(part.strip()) for part in text.split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--variant-file", type=Path,
                   help="JSON file containing explicit id and TrainConfig override variants")
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--methods", type=lambda s: csv_values(s, str), default=DEFAULT_METHODS,
                   help="Comma-separated methods: " + ",".join(METHODS))
    p.add_argument("--seeds", type=lambda s: csv_values(s, int), default=[0, 1, 2])
    p.add_argument("--lr-scales", type=lambda s: csv_values(s, float), default=[0.5, 1.0, 2.0])
    p.add_argument("--active-fractions", type=lambda s: csv_values(s, float), default=[0.125, 0.25, 0.5])
    p.add_argument("--muon-learning-rate", type=float, default=0.02,
                   help="Muon matrix base LR; LR scales multiply both matrix and configured auxiliary LRs")
    p.add_argument("--steps", type=int)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--dtype", choices=["auto", "float32", "bfloat16", "float16"], default="auto")
    p.add_argument("--include-compiled-dense", action="store_true")
    p.add_argument("--resume-incomplete", action="store_true",
                   help="Explicitly resume interrupted runs from the newest last.pt/best.pt checkpoint")
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--dry-run", action="store_true", help="Print the schedule without running or writing files")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    config = json.loads(args.config.read_text())
    if args.variant_file is not None:
        jobs = plan_variant_jobs(
            config,
            args.data,
            args.out_dir,
            variants=load_variant_file(args.variant_file),
            seeds=args.seeds,
            steps=args.steps,
            device=args.device,
            dtype=args.dtype,
            python=args.python,
        )
    else:
        jobs = plan_jobs(config, args.data, args.out_dir, methods=args.methods, seeds=args.seeds,
                         lr_scales=args.lr_scales, active_fractions=args.active_fractions,
                         steps=args.steps, device=args.device, dtype=args.dtype,
                         include_compiled_dense=args.include_compiled_dense,
                         muon_learning_rate=args.muon_learning_rate, python=args.python)
    if args.dry_run:
        print(json.dumps({"job_count": len(jobs), "jobs": jobs}, indent=2))
        return 0
    data = args.data.resolve(strict=True)
    output = args.out_dir.resolve()
    if data.is_dir() and output.is_relative_to(data):
        raise ValueError("--out-dir must be outside --data to keep the dataset fingerprint stable")
    dataset = fingerprint_data(data)
    identity_jobs = []
    for job in jobs:
        identity_job = {key: job[key] for key in ("id", "config_sha256")}
        if "lr_scale" in job:
            identity_job["lr_scale"] = job["lr_scale"]
        if "variant_id" in job:
            identity_job["variant_id"] = job["variant_id"]
        identity_jobs.append(identity_job)
    identity = {"config_sha256": digest(config), "data": dataset, "source_fingerprint": source_fingerprint(),
                "jobs": identity_jobs}
    manifest_path = output / "manifest.json"
    output.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("identity") != identity:
            raise ValueError("Existing sweep differs in source code, config, dataset content or jobs; use a new --out-dir")
        old_jobs = {j["id"]: j for j in manifest["jobs"]}
        if len(old_jobs) != len(manifest["jobs"]) or set(old_jobs) != {j["id"] for j in jobs}:
            raise ValueError("Manifest job list differs from sweep identity")
        for job in jobs:
            previous = old_jobs[job["id"]]
            if previous.get("config_sha256") != job["config_sha256"] or previous.get("config") != job["config"]:
                raise ValueError(f"{job['id']}: manifest config differs from the planned job")
            job["status"] = previous["status"]
            for key in ("summary_sha256", "metrics_sha256", "attempts", "started_unix", "finished_unix", "returncode"):
                if key in previous:
                    job[key] = previous[key]
    manifest = {"schema_version": 2, "identity": identity, "jobs": jobs}
    atomic_json(manifest_path, manifest)
    root = Path(__file__).resolve().parents[1]
    for index, job in enumerate(jobs, 1):
        directory = Path(job["out_dir"])
        summary_path = directory / "summary.json"
        if job["status"] == "complete":
            if not summary_path.exists():
                raise ValueError(f"{job['id']}: completed summary is missing")
            summary = json.loads(summary_path.read_text())
            validate_summary(summary, job)
            if digest(summary) != job.get("summary_sha256"):
                raise ValueError(f"{job['id']}: completed summary changed; use a new --out-dir")
            metrics_path = directory / "metrics.jsonl"
            read_metrics(metrics_path, summary, required=True)
            if file_sha256(metrics_path) != job.get("metrics_sha256"):
                raise ValueError(f"{job['id']}: completed metrics changed; use a new --out-dir")
            print(f"[{index}/{len(jobs)}] verified complete: {job['id']}", flush=True)
            continue
        command = list(job["command"])
        resume_checkpoint = None
        if job["status"] != "planned" or summary_path.exists() or (directory / "metrics.jsonl").exists():
            if not args.resume_incomplete:
                raise ValueError(f"{job['id']}: incomplete prior run; inspect its log and use --resume-incomplete or a new --out-dir")
            checkpoints = [p for p in (directory / "last.pt", directory / "best.pt") if p.is_file()]
            if not checkpoints:
                raise ValueError(f"{job['id']}: no checkpoint to resume; use a new --out-dir")
            resume_checkpoint = max(checkpoints, key=lambda p: p.stat().st_mtime_ns)
            command += ["--resume", str(resume_checkpoint)]
        directory.mkdir(parents=True, exist_ok=True)
        atomic_json(directory / "run_config.json", job["config"])
        job["status"] = "running"
        job["started_unix"] = time.time()
        job.setdefault("attempts", []).append({"started_unix": job["started_unix"],
                                               "resume": str(resume_checkpoint) if resume_checkpoint else ""})
        atomic_json(manifest_path, manifest)
        print(f"[{index}/{len(jobs)}] running: {job['id']}", flush=True)
        with (directory / "console.log").open("a" if resume_checkpoint else "w") as log:
            if resume_checkpoint:
                log.write(f"\nResuming {resume_checkpoint}\n")
                log.flush()
            result = subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT)
        job["returncode"] = result.returncode
        if result.returncode != 0 or not summary_path.exists():
            job["status"] = "failed"
            atomic_json(manifest_path, manifest)
            raise RuntimeError(f"Run failed: {job['id']}; see {directory / 'console.log'}")
        try:
            summary = json.loads(summary_path.read_text())
            validate_summary(summary, job)
            expected_resume = str(resume_checkpoint) if resume_checkpoint else ""
            if summary["config"].get("resume", "") != expected_resume:
                raise ValueError("Completed runner resume provenance differs from the executed command")
            if summary.get("source_fingerprint") != identity["source_fingerprint"]:
                raise ValueError("Completed runner source differs from the sweep source")
            metadata = next((record for record in dataset["files"] if record["path"] == "meta.json"), None)
            if metadata is not None and summary["data_fingerprint"] != metadata["sha256"]:
                raise ValueError("Completed runner data differs from the sweep dataset")
            read_metrics(directory / "metrics.jsonl", summary, required=True)
        except (ValueError, TypeError) as exc:
            job["status"] = "failed"
            atomic_json(manifest_path, manifest)
            raise ValueError(f"Invalid completed run: {job['id']}: {exc}") from exc
        job["status"] = "complete"
        job["summary_sha256"] = digest(summary)
        job["metrics_sha256"] = file_sha256(directory / "metrics.jsonl")
        job["finished_unix"] = time.time()
        atomic_json(manifest_path, manifest)
    print(f"Completed {len(jobs)} runs. Summarize with: python -m scripts.summarize --runs {output}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"benchmark: {exc}", file=sys.stderr)
        raise SystemExit(1)
