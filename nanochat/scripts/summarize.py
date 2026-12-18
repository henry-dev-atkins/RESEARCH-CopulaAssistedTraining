"""Summarize completed sweeps without presenting CPU smoke tests as GPU benchmarks."""
from __future__ import annotations

import argparse
import csv
from html import escape
import json
import math
from pathlib import Path
import statistics
import sys

from scripts.benchmark import atomic_json, digest, file_sha256, read_metrics, validate_summary


BASELINE_COLOUR = "#4C78A8"
CAT_COLOUR_LOW = "#FDAE6B"
CAT_COLOUR_HIGH = "#E6550D"
RESEARCH_BASE_COLOURS = {
    "optimiser": {"beta1=0": "#7B3294", "beta1=0.9": "#1B9E77"},
    "estimator": "#D55E00",
    "selector": {"window": "#0072B2", "cyclic": "#009E73", "random": "#D55E00"},
}

RESEARCH_SYMBOLS = {
    "beta2=0.9": "square",
    "beta2=0.95": "circle",
    "beta2=0.99": "diamond",
    "default": "circle",
    "rank": "diamond",
    "beta": "square",
    "refresh": "triangle-up",
    "dtype": "x",
    "ridge": "pentagon",
    "floor": "star",
    "layer": "circle",
    "matrix": "diamond",
}

QUALIFICATION_NOTE = (
    "Rankings describe observed benchmark points only. They do not establish GPU numerical parity, "
    "statistical superiority, or qualification under the CAT workbook. GPU parity requires a separate "
    "audit; the trainer reports validation.gpu_parity_verified=false until that audit is recorded."
)

TREATMENT_KEYS = {
    "method", "optimizer", "learning_rate", "active_fraction", "compile", "aux_learning_rate",
    "optimizer_profile", "embedding_learning_rate", "unembedding_learning_rate", "scalar_learning_rate",
    "weight_decay", "beta1", "beta2", "muon_momentum", "muon_beta2", "lr_warmup_fraction",
    "muon_momentum_start", "muon_momentum_final", "muon_momentum_warmup_steps",
    "lr_schedule", "lr_warmup_steps", "lr_warmdown_fraction", "final_lr_fraction",
    "weight_decay_schedule",
    "min_lr_fraction", "grad_clip", "rank", "warmup_steps", "refresh_interval", "cat_beta",
    "cat_ridge", "variance_floor", "selector", "factor_dtype", "cat_domain", "cat_closure",
    "skip_inactive_layers", "update_inactive", "ema_decay",
    "cat_refresh_interval", "cat_warmup_steps", "cat_damping", "cat_rank", "momentum",
}


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def is_cat_method(method):
    """Return whether an aggregate method is a CAT treatment, including CAT-Muon."""

    return str(method) == "cat" or str(method).startswith("cat_")


def mean_std(values):
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def shade_colour(colour: str, position: float) -> str:
    """Blend a hex colour towards white for a bounded semantic shade."""
    if not isinstance(colour, str) or len(colour) != 7 or not colour.startswith("#"):
        raise ValueError("colour must be a seven-character hex value")
    if not finite(position) or not 0 <= position <= 1:
        raise ValueError("colour position must be between zero and one")
    channels = [int(colour[index:index + 2], 16) for index in (1, 3, 5)]
    shaded = [round(255 - (255 - channel) * (0.35 + 0.65 * position)) for channel in channels]
    return "#" + "".join(f"{channel:02X}" for channel in shaded)


def normalise_colour_position(value: object, lower: float, upper: float) -> float:
    """Return a finite value's position within a colour range."""
    if not finite(value) or not finite(lower) or not finite(upper) or upper <= lower:
        return 0.5
    return max(0.0, min(1.0, (value - lower) / (upper - lower)))


def read_runs(directory, *, allow_partial=False):
    directory = Path(directory)
    manifest_file = directory / "manifest.json"
    runs, missing = [], []
    if manifest_file.exists():
        manifest = json.loads(manifest_file.read_text())
        jobs = manifest["jobs"]
        if any(Path(j["id"]).name != j["id"] or j["id"] in {".", ".."} for j in jobs):
            raise ValueError("Invalid job directory in manifest")
        if len({j["id"] for j in jobs}) != len(jobs):
            raise ValueError("Duplicated jobs in manifest")
        paths = [(directory / j["id"] / "summary.json", j) for j in jobs]
    else:
        paths = [(p, None) for p in sorted(directory.rglob("summary.json"))]
    for path, job in paths:
        if not path.exists():
            missing.append(str(path))
            continue
        summary = json.loads(path.read_text())
        if summary.get("status") != "complete" or (job and job.get("status") != "complete"):
            missing.append(str(path))
            continue
        validate_summary(summary, job or {"id": str(path), "config": summary.get("config", {})})
        if job:
            if job.get("summary_sha256") != digest(summary):
                raise ValueError(f"Summary content differs from manifest: {path}")
            source_hash = manifest.get("identity", {}).get("source_fingerprint")
            if source_hash is not None and summary.get("source_fingerprint") != source_hash:
                raise ValueError(f"Source differs from manifest: {path}")
        config = summary["config"]
        metrics_file = path.with_name("metrics.jsonl")
        require_metrics = bool(job and (manifest.get("schema_version", 1) >= 2 or "metrics_sha256" in job))
        observations = read_metrics(metrics_file, summary, required=require_metrics)
        if require_metrics and job.get("metrics_sha256") != file_sha256(metrics_file):
            raise ValueError(f"Metrics content differs from manifest: {metrics_file}")
        task_file = path.with_name("task_metrics.json")
        task_metrics = None
        if task_file.exists():
            task_metrics = json.loads(task_file.read_text(encoding="utf-8"))
            if task_metrics.get("summary_sha256") != digest(summary):
                raise ValueError(f"Task metrics are not bound to the summary: {task_file}")
            if task_metrics.get("data_fingerprint") != summary.get("data_fingerprint"):
                raise ValueError(f"Task metrics data differs from the summary: {task_file}")
            if (not finite(task_metrics.get("accuracy")) or task_metrics["accuracy"] < 0
                    or task_metrics["accuracy"] > 1 or not finite(task_metrics.get("task_evaluation_seconds"))
                    or task_metrics["task_evaluation_seconds"] < 0):
                raise ValueError(f"Invalid task accuracy: {task_file}")
            if task_metrics.get("source_fingerprint") != summary.get("source_fingerprint"):
                raise ValueError(f"Task metrics source differs from the summary: {task_file}")
            summary.setdefault("timing", {})["task_evaluation_seconds"] = task_metrics["task_evaluation_seconds"]
        runs.append({"path": str(path), "summary": summary, "observations": observations,
                     "task_metrics": task_metrics,
                     "label": job["label"] if job else infer_label(config)})
    if missing and not allow_partial:
        raise ValueError(f"{len(missing)} planned runs are incomplete; finish the sweep or explicitly use --allow-partial")
    if not runs:
        raise ValueError("No valid completed runs found")
    return runs, missing


def infer_label(config):
    method = config.get("method", "unknown")
    label = f"dense_{config.get('optimizer', 'unknown')}" if method == "dense" else method
    if method == "cat" and config.get("active_fraction") == 1:
        label = "cat_all_active"
    if method != "dense" and config.get("optimizer") != "adamw":
        label += "_" + config.get("optimizer", "unknown")
    return label + ("_compiled" if config.get("compile") else "")


def experiment_keys(run):
    summary, label = run["summary"], run["label"]
    config, hardware = summary["config"], summary.get("hardware", {})
    source = summary.get("data_source", {})
    profiled = bool(config.get("profile") or config.get("profiler") or summary.get("profiled")
                    or summary.get("validation", {}).get("profiled"))
    device = hardware.get("device_type", "unknown")
    status = "PROFILED" if profiled else ("GPU" if device == "cuda" and hardware.get("device_name") else "SMOKE")
    if status == "GPU" and config.get("resume"):
        status = "RESUMED"
    if source.get("scientific_benchmark") is False or source.get("name") == "demo":
        status = "SMOKE"
    # All model/data/evaluation settings remain in the comparison cohort. Only treatment,
    # seed and optimizer hyperparameters are removed, so different workloads never mix.
    ignore = {"method", "optimizer", "seed", "learning_rate", "active_fraction", "compile",
              "data", "out_dir", "resume", "run_name", "name"}
    cohort_config = {k: v for k, v in config.items() if k not in ignore | TREATMENT_KEYS}
    cohort = {"config": cohort_config, "data": summary["data_fingerprint"], "data_source": source,
              "source_fingerprint": summary.get("source_fingerprint", "unknown"),
              "model_config": summary.get("model_config", {}),
              "tokens": summary["final"]["tokens"],
              "hardware": {k: v for k, v in hardware.items() if k != "compiled"}, "status": status}
    seedless = {k: v for k, v in config.items() if k not in {"seed", "data", "out_dir", "resume", "run_name", "name"}}
    return digest(cohort)[:12], digest({"label": label, "config": seedless, "cohort": cohort}), status


def aggregate_runs(runs, target_loss=None, target_accuracy=None, *, allow_rankings=True):
    if target_loss is not None and target_accuracy is not None:
        raise ValueError("choose one target")
    if target_loss is not None and (not finite(target_loss) or target_loss < 0):
        raise ValueError("target_loss must be finite and nonnegative")
    if target_accuracy is not None and (not finite(target_accuracy) or not 0 <= target_accuracy <= 1):
        raise ValueError("target_accuracy must be finite and between zero and one")
    groups = {}
    for run in runs:
        validate_summary(run["summary"], {"id": run.get("path", run["label"]), "config": run["summary"]["config"]})
        cohort, key, status = experiment_keys(run)
        if key not in groups:
            groups[key] = {"cohort": cohort, "group_key": f"{cohort}:{key}",
                           "status": status, "runs": []}
        groups[key]["runs"].append(run)
    rows = []
    for group in groups.values():
        samples = group.pop("runs")
        first = samples[0]
        cfg = first["summary"]["config"]
        seeds = [r["summary"]["config"].get("seed") for r in samples]
        if any(not isinstance(s, int) or isinstance(s, bool) or not 0 <= s < 2**63 - 17011 for s in seeds) or len(set(seeds)) != len(seeds):
            raise ValueError(f"Missing or duplicated seeds for {first['label']}; do not count reruns as independent seeds")
        row = {**group, "method": infer_label(cfg), "optimizer": cfg.get("optimizer"),
                "active_fraction": cfg.get("active_fraction", 1.0), "learning_rate": cfg.get("learning_rate"),
                "aux_learning_rate": cfg.get("aux_learning_rate") if cfg.get("optimizer") == "muon" else None,
                "steps": cfg.get("steps"),
                "setting": digest({k: v for k, v in cfg.items() if k in TREATMENT_KEYS})[:12],
               "hyperparameters": json.dumps({k: v for k, v in cfg.items() if k in TREATMENT_KEYS}, sort_keys=True),
               "source_fingerprint": first["summary"].get("source_fingerprint", "unknown"),
               "compiled": bool(cfg.get("compile")), "seed_count": len(seeds),
               "seeds": ",".join(str(s) for s in sorted(seeds)), "tokens": first["summary"]["final"]["tokens"],
               "gpu_parity_verified": all(r["summary"].get("validation", {}).get("gpu_parity_verified") is True
                                          for r in samples)}
        for name in ("val_loss", "val_perplexity", "val_token_accuracy", "test_loss",
                     "test_perplexity", "test_token_accuracy", "training_seconds",
                     "elapsed_seconds", "peak_memory_bytes", "dense_equivalent_flops",
                     "execution_flops_proxy", "actual_active_fraction",
                     "cumulative_exact_parameter_fraction", "full_steps", "partial_steps",
                     "full_probe_count", "covariance_rank", "estimator_bytes"):
            values = [r["summary"]["final"].get(name) for r in samples]
            if all(finite(v) for v in values):
                row[name + "_mean"], row[name + "_std"] = mean_std(values)
            else:
                row[name + "_mean"] = row[name + "_std"] = None
        for name in ("setup_seconds", "cat_setup_seconds", "warmup_training_seconds",
                     "steady_training_seconds", "validation_seconds", "checkpoint_seconds",
                     "task_evaluation_seconds", "wall_seconds"):
            values = [r["summary"].get("timing", {}).get(name) for r in samples]
            if all(finite(v) for v in values):
                row[name + "_mean"], row[name + "_std"] = mean_std(values)
            else:
                row[name + "_mean"] = row[name + "_std"] = None
        row["a_t"] = row.get("cumulative_exact_parameter_fraction_mean")
        if not finite(row["a_t"]):
            row["a_t"] = 1.0 if first["label"].startswith("dense") else row.get("active_fraction")
        row["requested_a_t"] = cfg.get("active_fraction") if cfg.get("method") == "cat" else None
        task_samples = [sample.get("task_metrics") for sample in samples if sample.get("task_metrics")]
        task_values = [sample["accuracy"] for sample in task_samples]
        row["task_suite"] = task_samples[0].get("suite") if task_samples else None
        row["task_count"] = task_samples[0].get("count") if task_samples else None
        if task_values and len(task_values) == len(samples):
            row["task_accuracy_mean"], row["task_accuracy_std"] = mean_std(task_values)
        else:
            row["task_accuracy_mean"] = row["task_accuracy_std"] = None
        tps = [r["summary"]["final"]["tokens"] / r["summary"]["final"]["training_seconds"] for r in samples]
        row["tokens_per_second_mean"], row["tokens_per_second_std"] = mean_std(tps)
        times, flops = [], []
        if target_loss is not None or target_accuracy is not None:
            for run in samples:
                if target_loss is not None:
                    hits = [m for m in run["observations"] if m.get("val_loss") <= target_loss]
                else:
                    hits = [m for m in run["observations"]
                            if m.get("val_token_accuracy") >= target_accuracy]
                hits = [m for m in hits
                        if finite(m.get("elapsed_seconds")) and m["elapsed_seconds"] >= 0]
                if hits:
                    hit = min(hits, key=lambda m: m["elapsed_seconds"])
                    times.append(hit["elapsed_seconds"])
                    if finite(hit.get("execution_flops_proxy")) and hit["execution_flops_proxy"] >= 0:
                        flops.append(hit["execution_flops_proxy"])
        row.update(target_loss=target_loss, target_accuracy=target_accuracy, target_hits=len(times),
                   target_seconds_mean=statistics.mean(times) if times else None,
                   target_seconds_std=statistics.stdev(times) if len(times) > 1 else (0.0 if times else None),
                   target_flops_mean=statistics.mean(flops) if flops else None,
                   target_flops_std=statistics.stdev(flops) if len(flops) > 1 else (0.0 if flops else None),
                   pareto=False, fastest_target=False)
        rows.append(row)
    # GPU, unprofiled, matching workload and identical seed sets are required for rankings.
    for row in rows:
        if not allow_rankings or row["status"] != "GPU" or row["seed_count"] < 2:
            continue
        peers = [r for r in rows if r["cohort"] == row["cohort"] and r["seeds"] == row["seeds"]]
        if len(peers) < 2:
            continue
        row["pareto"] = not any(
            p["val_loss_mean"] <= row["val_loss_mean"] and p["training_seconds_mean"] <= row["training_seconds_mean"]
            and (p["val_loss_mean"] < row["val_loss_mean"] or p["training_seconds_mean"] < row["training_seconds_mean"])
            for p in peers)
        reached = [p for p in peers if p["target_hits"] == p["seed_count"] and p["target_seconds_mean"] is not None]
        if row in reached:
            row["fastest_target"] = row["target_seconds_mean"] == min(p["target_seconds_mean"] for p in reached)
    return sorted(rows, key=lambda r: (r["cohort"], r["method"], r["active_fraction"], r["learning_rate"]))


def format_number(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def ordered_report_rows(rows: list[dict]) -> list[dict]:
    """Return report rows with baseline first and CAT settings ordered by active fraction."""

    def sort_key(row: dict) -> tuple[int, float, str]:
        if is_cat_method(row.get("method")):
            fraction = row.get("active_fraction")
            return 1, -fraction if finite(fraction) else math.inf, str(row.get("setting", ""))
        return 0, 0.0, str(row.get("method", "unknown"))

    return sorted(rows, key=sort_key)


def cat_colour_range(rows: list[dict]) -> tuple[float, float]:
    """Return the finite CAT active-fraction range used by report colouring."""

    fractions = [row_actual_active_fraction(row) for row in rows
                 if is_cat_method(row.get("method")) and finite(row_actual_active_fraction(row))]
    return (min(fractions), max(fractions)) if fractions else (0.0, 1.0)


def report_colour(method: str | None, active_fraction: object,
                  cat_min: float, cat_max: float) -> str:
    """Return the fixed baseline colour or an interpolated CAT colour."""

    if not is_cat_method(method):
        return BASELINE_COLOUR
    position = 0.5
    if finite(active_fraction) and cat_max > cat_min:
        position = max(0.0, min(1.0, (active_fraction - cat_min) / (cat_max - cat_min)))
    low = tuple(int(CAT_COLOUR_LOW[index:index + 2], 16) for index in (1, 3, 5))
    high = tuple(int(CAT_COLOUR_HIGH[index:index + 2], 16) for index in (1, 3, 5))
    channels = [round(start + (end - start) * position) for start, end in zip(low, high)]
    return "#" + "".join(f"{channel:02X}" for channel in channels)


def report_rgba(hex_colour: str, alpha: float) -> str:
    """Return an RGBA Plotly colour from a report hex colour and alpha value."""

    channels = tuple(int(hex_colour[index:index + 2], 16) for index in (1, 3, 5))
    return f"rgba({channels[0]},{channels[1]},{channels[2]},{alpha:g})"


def row_actual_active_fraction(row: dict):
    """Return the measured cumulative active fraction for one report row."""

    for key in ("a_t", "cumulative_exact_parameter_fraction_mean", "actual_active_fraction_mean"):
        value = row.get(key)
        if finite(value):
            return value
    if is_cat_method(row.get("method")):
        return row.get("active_fraction") if finite(row.get("active_fraction")) else None
    return 1.0


def row_requested_active_fraction(row: dict):
    """Return the configured CAT active fraction for one report row."""

    requested = row.get("requested_a_t")
    if finite(requested):
        return requested
    return row.get("active_fraction")


def format_fraction_label(value: float) -> str:
    """Format a fraction consistently in human-facing report labels."""

    return f"{value:.3f}".rstrip("0").rstrip(".")


def run_actual_active_fraction(run: dict):
    """Return the measured cumulative active fraction for one completed run."""

    final = run.get("summary", {}).get("final", {})
    for key in ("cumulative_exact_parameter_fraction", "actual_active_fraction"):
        value = final.get(key)
        if finite(value):
            return value
    config = run.get("summary", {}).get("config", {})
    return config.get("active_fraction") if finite(config.get("active_fraction")) else None


def report_table_values(row: dict) -> dict[str, str]:
    """Return concise display fields for one aggregate report row."""

    requested = row_requested_active_fraction(row)
    actual = row_actual_active_fraction(row)

    def number(value, digits):
        return format_number(value, digits) if finite(value) else "N/A"

    dense_flops = row.get("dense_equivalent_flops_mean")
    realised_flops = row.get("execution_flops_proxy_mean")
    realised_ratio = (realised_flops / dense_flops
                      if finite(realised_flops) and finite(dense_flops) and dense_flops > 0
                      else None)

    return {
        "label": row_report_label(row),
        "a_t": number(actual, 3),
        "requested_a_t": number(requested, 3) if is_cat_method(row.get("method")) else "N/A",
        "seeds": str(row.get("seeds", "unknown")),
        "accuracy": f"{number(row.get('val_token_accuracy_mean'), 4)} +/- {number(row.get('val_token_accuracy_std'), 4)}",
        "wall": f"{number(row.get('wall_seconds_mean'), 2)} +/- {number(row.get('wall_seconds_std'), 2)}",
        "target": f"{number(row.get('target_seconds_mean'), 2)} +/- {number(row.get('target_seconds_std'), 2)}",
        "realised_flops": number(realised_flops, 0),
        "realised_flop_ratio": f"{realised_ratio:.2f}x" if finite(realised_ratio) else "N/A",
        "flops": f"{number(row.get('target_flops_mean'), 0)} +/- {number(row.get('target_flops_std'), 0)}",
    }


def row_report_label(row):
    actual = row_actual_active_fraction(row)
    if is_cat_method(row.get("method")) and finite(actual):
        prefix = "CAT" if row.get("method") == "cat" else str(row.get("method")).replace("cat_", "CAT ")
        return f"{prefix} a_t={format_fraction_label(actual)}"
    return row.get("method", "unknown")


def matched_accuracy_comparisons(rows):
    dense = [row for row in rows if str(row.get("method", "")).startswith("dense")]
    if len(dense) != 1:
        return []
    baseline = dense[0]
    base_seconds = baseline.get("target_seconds_mean")
    base_flops = baseline.get("target_flops_mean")
    if not finite(base_seconds) or not finite(base_flops) or base_seconds <= 0 or base_flops <= 0:
        return []
    comparisons = []
    for row in rows:
        seconds = row.get("target_seconds_mean")
        flops = row.get("target_flops_mean")
        if row.get("target_hits") != row.get("seed_count") or not finite(seconds) or not finite(flops):
            continue
        comparisons.append({
            "label": row_report_label(row),
            "group_key": row.get("group_key"),
            "method": row.get("method"),
            "active_fraction": row.get("active_fraction"),
            "realised_active_fraction": row_actual_active_fraction(row),
            "target_seconds": seconds,
            "wall_speedup": base_seconds / seconds,
            "target_flops": flops,
            "flop_ratio": flops / base_flops,
            "final_accuracy": row.get("val_token_accuracy_mean"),
        })
    return comparisons


def loss_trajectory(run, x_key):
    """Return a monotonic cumulative-cost trajectory for one run."""
    x_values, losses = [], []
    previous = None
    for observation in run.get("observations", []):
        x_value, loss = observation.get(x_key), observation.get("val_loss")
        if not finite(x_value) or not finite(loss):
            continue
        if previous is not None and x_value < previous:
            raise ValueError(f"{x_key} decreased for {run.get('label', 'unknown')}")
        x_values.append(x_value)
        losses.append(loss)
        previous = x_value
    return x_values, losses


def accuracy_trajectory(run, x_key):
    """Return a monotonic cumulative-cost trajectory for validation accuracy."""
    x_values, accuracies = [], []
    previous = None
    for observation in run.get("observations", []):
        x_value, accuracy = observation.get(x_key), observation.get("val_token_accuracy")
        if not finite(x_value) or not finite(accuracy):
            continue
        if previous is not None and x_value < previous:
            raise ValueError(f"{x_key} decreased for {run.get('label', 'unknown')}")
        x_values.append(x_value)
        accuracies.append(accuracy)
        previous = x_value
    return x_values, accuracies


def report_label(run):
    label = run.get("label", "unknown")
    actual = run_actual_active_fraction(run)
    if label == "cat" and finite(actual):
        return f"CAT a_t={format_fraction_label(actual)}"
    return label


def report_group_key(run):
    """Return one stable key for runs sharing a fixed treatment setting."""
    try:
        cohort, key, _ = experiment_keys(run)
        return f"{cohort}:{key}"
    except (AttributeError, KeyError, TypeError, ValueError):
        config = run.get("summary", {}).get("config", {})
        treatment = {key: config.get(key) for key in sorted(TREATMENT_KEYS) if key in config}
        return json.dumps({"label": run.get("label", "unknown"), "treatment": treatment},
                          sort_keys=True, default=str)


def report_group_label(row, fallback_label=None, fallback_count=None):
    """Label one seed group with its independent seed count and seed IDs."""
    if row is not None:
        label = row_report_label(row)
        count = row.get("seed_count")
        seeds = row.get("seeds")
    else:
        label = fallback_label or "unknown"
        count = fallback_count
        seeds = None
    if count is None:
        return label
    return f"{label} [n={count}; seeds={seeds or 'unknown'}]"


def grouped_metric_trajectory(group, x_key, y_key):
    """Return grouped means and sample SD for one recorded validation metric."""
    observations = {}
    for run in group:
        for index, observation in enumerate(run.get("observations", [])):
            step = observation.get("step", index)
            x_value = observation.get(x_key)
            value = observation.get(y_key)
            if (not isinstance(step, int) or isinstance(step, bool)
                    or not finite(x_value) or not finite(value)):
                continue
            observations.setdefault(step, []).append((x_value, value))
    result = []
    previous = None
    for step in sorted(observations):
        values = observations[step]
        x_values = [value[0] for value in values]
        metric_values = [value[1] for value in values]
        x_mean = statistics.mean(x_values)
        if previous is not None and x_mean < previous:
            raise ValueError(f"{x_key} decreased for grouped seed trajectory")
        result.append((x_mean, statistics.mean(metric_values),
                       statistics.stdev(metric_values) if len(metric_values) > 1 else 0.0))
        previous = x_mean
    return result


def grouped_accuracy_trajectory(group, x_key):
    """Return grouped validation accuracy by common observation step."""
    return grouped_metric_trajectory(group, x_key, "val_token_accuracy")


def grouped_warmup_endpoint(group, x_key, y_key="val_token_accuracy"):
    """Return one grouped CAT warmup endpoint without inferring missing data."""
    endpoints = []
    for run in group:
        matches = [observation for observation in run.get("observations", [])
                   if observation.get("cat_warmup_end") is True]
        if len(matches) > 1:
            raise ValueError(f"multiple CAT warmup endpoints for {run.get('label', 'unknown')}")
        if not matches:
            return None
        observation = matches[0]
        x_value = observation.get(x_key)
        value = observation.get(y_key)
        if not finite(x_value) or not finite(value):
            return None
        endpoints.append((x_value, value))
    if not endpoints:
        return None
    x_values = [value[0] for value in endpoints]
    values = [value[1] for value in endpoints]
    return (statistics.mean(x_values), statistics.stdev(x_values) if len(x_values) > 1 else 0.0,
            statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0)


def research_family(run):
    """Classify one diagnostic run for tabbed report presentation."""
    label = str(run.get("label", ""))
    config = run.get("summary", {}).get("config", {})
    if (label.startswith("selector_")
            or (config.get("selector") is not None and config.get("selector") != "window")
            or config.get("cat_closure") == "matrix"):
        return "selector"
    if label.startswith("estimator_") or config.get("update_inactive") is True:
        return "estimator"
    if label.startswith("optimiser_") or config.get("beta1") != 0.9 or config.get("beta2") != 0.95:
        return "optimiser"
    return "fraction"


def research_group_key(run):
    """Return a stable treatment key that excludes independent seed identity."""
    label = str(run.get("label", ""))
    if label and label != "cat":
        return label
    config = run.get("summary", {}).get("config", {})
    treatment = {
        key: config.get(key)
        for key in ("method", "optimizer", "active_fraction", "beta1", "beta2", "rank",
                    "cat_beta", "refresh_interval", "cat_ridge", "variance_floor", "selector",
                    "factor_dtype", "cat_closure", "update_inactive")
    }
    return json.dumps(treatment, sort_keys=True, separators=(",", ":"))


def research_group_summaries(research_runs):
    """Summarise diagnostic settings and retain their raw run grouping."""
    grouped = {}
    for run in research_runs:
        grouped.setdefault(research_group_key(run), []).append(run)
    summaries = []
    for group_key, group in grouped.items():
        first = group[0]
        config = first.get("summary", {}).get("config", {})
        finals = [run.get("summary", {}).get("final", {}) for run in group]
        timings = [run.get("summary", {}).get("timing", {}) for run in group]

        def values(items, key):
            return [item.get(key) for item in items if finite(item.get(key))]

        accuracies = values(finals, "val_token_accuracy")
        wall_seconds = values(timings, "wall_seconds")
        realised = values(finals, "cumulative_exact_parameter_fraction")
        if not realised:
            realised = values(finals, "actual_active_fraction")
        estimator_bytes = values(finals, "estimator_bytes")
        accuracy_mean, accuracy_std = mean_std(accuracies) if accuracies else (None, None)
        wall_mean, wall_std = mean_std(wall_seconds) if wall_seconds else (None, None)
        realised_mean, realised_std = mean_std(realised) if realised else (None, None)
        estimator_bytes_mean, estimator_bytes_std = mean_std(estimator_bytes) if estimator_bytes else (None, None)
        summaries.append({
            "group_key": group_key,
            "label": first.get("label", group_key),
            "family": research_family(first),
            "seed_count": len({config.get("seed") for run in group
                                for config in [run.get("summary", {}).get("config", {})]}),
            "seeds": sorted({run.get("summary", {}).get("config", {}).get("seed") for run in group}),
            "requested_active_fraction": config.get("active_fraction"),
            "realised_active_fraction_mean": realised_mean,
            "realised_active_fraction_std": realised_std,
            "final_accuracy_mean": accuracy_mean,
            "final_accuracy_std": accuracy_std,
            "wall_seconds_mean": wall_mean,
            "wall_seconds_std": wall_std,
            "estimator_bytes_mean": estimator_bytes_mean,
            "estimator_bytes_std": estimator_bytes_std,
            "optimizer": config.get("optimizer"),
            "beta1": config.get("beta1"),
            "beta2": config.get("beta2"),
            "selector": config.get("selector"),
            "closure": config.get("cat_closure"),
            "update_inactive": config.get("update_inactive"),
            "rank": config.get("rank"),
            "cat_beta": config.get("cat_beta"),
            "refresh_interval": config.get("refresh_interval"),
            "cat_ridge": config.get("cat_ridge"),
            "variance_floor": config.get("variance_floor"),
            "factor_dtype": config.get("factor_dtype"),
            "accuracy_delta_from_default_mean": None,
            "accuracy_delta_from_default_std": None,
        })

    default_group = next(
        (
            group
            for group in grouped.values()
            if group and group[0].get("label") == "estimator_default"
        ),
        None,
    )
    if default_group is not None:
        default_accuracy = {
            run.get("summary", {}).get("config", {}).get("seed"):
            run.get("summary", {}).get("final", {}).get("val_token_accuracy")
            for run in default_group
        }
        for summary in summaries:
            if summary["family"] != "estimator":
                continue
            variant_group = grouped.get(summary["group_key"], [])
            variant_accuracy = {
                run.get("summary", {}).get("config", {}).get("seed"):
                run.get("summary", {}).get("final", {}).get("val_token_accuracy")
                for run in variant_group
            }
            deltas = [
                variant_accuracy[seed] - default_accuracy[seed]
                for seed in sorted(default_accuracy.keys() & variant_accuracy.keys())
                if finite(default_accuracy[seed]) and finite(variant_accuracy[seed])
            ]
            if deltas:
                summary["accuracy_delta_from_default_mean"], summary["accuracy_delta_from_default_std"] = mean_std(deltas)
    return summaries


def mechanism_audit_values(rows):
    """Return concise compute, optimiser and estimator facts for each report group."""
    values = []
    for row in ordered_report_rows(rows):
        try:
            config = json.loads(row.get("hyperparameters", "{}"))
        except (TypeError, json.JSONDecodeError):
            config = {}
        dense_flops = row.get("dense_equivalent_flops_mean")
        execution_flops = row.get("execution_flops_proxy_mean")
        proxy_ratio = execution_flops / dense_flops if finite(dense_flops) and dense_flops > 0 \
            and finite(execution_flops) else None
        full_steps = row.get("full_steps_mean")
        partial_steps = row.get("partial_steps_mean")
        total_steps = (full_steps + partial_steps
                       if finite(full_steps) and finite(partial_steps) else None)
        full_fraction = full_steps / total_steps if finite(full_steps) and finite(total_steps) and total_steps else None
        is_cat = is_cat_method(row.get("method"))
        estimator = "enabled" if is_cat and config.get("update_inactive") else ("disabled" if is_cat else "N/A")
        settings = "N/A"
        if is_cat:
            settings = (f"rank={config.get('rank', 'N/A')}; beta={config.get('cat_beta', 'N/A')}; "
                        f"ridge={config.get('cat_ridge', 'N/A')}; floor={config.get('variance_floor', 'N/A')}; "
                        f"dtype={config.get('factor_dtype', 'N/A')}; refresh={config.get('refresh_interval', 'N/A')}")
        values.append({
            "label": row_report_label(row),
            "horizon": f"{row.get('steps', 'N/A')} steps / {row.get('tokens', 'N/A')} tokens",
            "a_t": format_number(row_actual_active_fraction(row), 3)
            if finite(row_actual_active_fraction(row)) else "N/A",
            "requested": format_number(row_requested_active_fraction(row), 3) if is_cat else "N/A",
            "full_fraction": format_number(full_fraction, 3) if finite(full_fraction) else "N/A",
            "realised_flops": format_number(execution_flops, 0) if finite(execution_flops) else "N/A",
            "target_flops": format_number(row.get("target_flops_mean"), 0)
            if finite(row.get("target_flops_mean")) else "N/A",
            "proxy_ratio": f"{proxy_ratio:.2f}x" if finite(proxy_ratio) else "N/A",
            "momentum": (f"{config.get('beta1', 'N/A')} / {config.get('beta2', 'N/A')}"
                         if config.get("optimizer", row.get("optimizer", "adamw")) == "adamw" else "N/A"),
            "estimator": estimator,
            "settings": settings,
        })
    return values


def build_research_audit(rows: list[dict], runs: list[dict], research_runs: list[dict]) -> dict:
    """Build quantified research answers without mixing diagnostics into rankings.

    Args:
        rows: Aggregate rows for the primary benchmark cohort.
        runs: Validated primary benchmark runs.
        research_runs: Validated diagnostic runs kept outside the primary cohort.

    Returns:
        JSON-serialisable research context, answers, FLOP accounting, and diagnostics.

    Assumptions:
        Primary rows already contain the final realised FLOP proxy and exact-gradient
        fraction. Diagnostic summaries contain their final accuracy and timing fields.
    """
    if not isinstance(rows, list) or not isinstance(runs, list) or not isinstance(research_runs, list):
        raise TypeError("research audit inputs must be lists")

    primary_rows = ordered_report_rows(rows)
    flop_accounting = []
    for row in primary_rows:
        requested = row.get("active_fraction") if is_cat_method(row.get("method")) else None
        dense_flops = row.get("dense_equivalent_flops_mean")
        realised_flops = row.get("execution_flops_proxy_mean")
        realised_ratio = (realised_flops / dense_flops
                          if finite(realised_flops) and finite(dense_flops) and dense_flops > 0
                          else None)
        ideal_ratio = ((2.0 + requested) / 3.0
                       if finite(requested) else 1.0)
        flop_accounting.append({
            "label": row_report_label(row),
            "requested_active_fraction": requested,
            "realised_active_fraction": row.get("cumulative_exact_parameter_fraction_mean"),
            "ideal_flop_ratio": ideal_ratio,
            "realised_flops": realised_flops,
            "realised_flop_ratio": realised_ratio,
            "target_flops": row.get("target_flops_mean"),
            "wall_seconds": row.get("wall_seconds_mean"),
        })

    momentum_screen = []
    estimator_screen = []
    research_records = []
    for run in research_runs:
        summary = run.get("summary", {})
        config = summary.get("config", {})
        final = summary.get("final", {})
        if config.get("method") != "cat":
            continue
        record = {
            "label": run.get("label", report_label(run)),
            "family": research_family(run),
            "group_key": research_group_key(run),
            "path": run.get("path"),
            "seed": config.get("seed"),
            "steps": config.get("steps"),
            "active_fraction": config.get("active_fraction"),
            "requested_active_fraction": config.get("active_fraction"),
            "realised_active_fraction": final.get("cumulative_exact_parameter_fraction",
                                                   final.get("actual_active_fraction")),
            "beta1": config.get("beta1"),
            "beta2": config.get("beta2"),
            "optimizer": config.get("optimizer"),
            "update_inactive": config.get("update_inactive"),
            "rank": config.get("rank"),
            "cat_beta": config.get("cat_beta"),
            "refresh_interval": config.get("refresh_interval"),
            "selector": config.get("selector"),
            "closure": config.get("cat_closure"),
            "cat_ridge": config.get("cat_ridge"),
            "variance_floor": config.get("variance_floor"),
            "factor_dtype": config.get("factor_dtype"),
            "final_accuracy": final.get("val_token_accuracy"),
            "wall_seconds": summary.get("timing", {}).get("wall_seconds"),
            "estimator_bytes": final.get("estimator_bytes", 0),
            "execution_flops_proxy": final.get("execution_flops_proxy"),
        }
        research_records.append(record)
        if finite(config.get("beta1")):
            momentum_screen.append(record)
        if "update_inactive" in config:
            estimator_screen.append(record)

    momentum_screen.sort(key=lambda item: (item.get("beta1", math.inf), item.get("seed", math.inf)))
    estimator_screen.sort(key=lambda item: (
        bool(item.get("update_inactive")), item.get("rank", math.inf),
        item.get("cat_beta", math.inf), item.get("refresh_interval", math.inf),
    ))
    enabled = next((item for item in estimator_screen if item.get("update_inactive") is True), None)
    disabled = next((item for item in estimator_screen if item.get("update_inactive") is False), None)
    estimator_delta = None
    if enabled and disabled and finite(enabled.get("final_accuracy")) and finite(disabled.get("final_accuracy")):
        estimator_delta = enabled["final_accuracy"] - disabled["final_accuracy"]

    group_summaries = research_group_summaries(research_runs)
    estimator_deltas = [
        item.get("accuracy_delta_from_default_mean")
        for item in group_summaries
        if item.get("family") == "estimator"
        and finite(item.get("accuracy_delta_from_default_mean"))
    ]
    if estimator_deltas and max(abs(value) for value in estimator_deltas) <= 0.00005:
        estimator_answer = (
            "The estimator screen has no paired final-accuracy difference from the default to five decimal places. "
            "The tested settings therefore change cost and state size without a detected accuracy effect in this screen."
        )
    elif estimator_deltas:
        estimator_answer = (
            f"Paired final-accuracy differences from the default range from {min(estimator_deltas):.5f} "
            f"to {max(estimator_deltas):.5f} across the tested estimator settings."
        )
    else:
        estimator_answer = "A paired estimator accuracy comparison is unavailable because no matched default seeds were found."

    answers = [
        {
            "id": "accuracy",
            "question": "Why is accuracy low?",
            "status": "not_established",
            "answer": (
                "The reported metric is next-token top-1 accuracy. The current runs do not establish "
                "80% eventual convergence or isolate one AdamW cause."
            ),
            "evidence": [row_report_label(row) for row in primary_rows],
        },
        {
            "id": "flops",
            "question": "Where are CAT FLOPs going?",
            "status": "observed_proxy",
            "answer": (
                "The proxy retains a 4/6 dense-equivalent base for forward and activation work. "
                "The remaining 2/6 scales with the realised exact-gradient fraction."
            ),
            "evidence": flop_accounting,
        },
        {
            "id": "momentum",
            "question": "Does CAT use momentum?",
            "status": "confirmed_by_implementation",
            "answer": (
                "CAT exact and predicted gradients use the same AdamW moments, including beta1 and beta2."
            ),
            "evidence": momentum_screen,
        },
        {
            "id": "estimator",
            "question": "What is the estimator and how do its parameters affect convergence?",
            "status": "observed_screen",
            "answer": (
                "CAT uses a streaming rank-truncated EMA covariance estimator with diagonal protections "
                "and a Cholesky conditional solve. " + estimator_answer
            ),
            "evidence": estimator_screen,
        },
    ]
    return {
        "benchmark_rows": [row_report_label(row) for row in primary_rows],
        "diagnostic_run_count": len(research_runs),
        "records": research_records,
        "groups": group_summaries,
        "answers": answers,
        "flop_accounting": flop_accounting,
        "momentum": {"screen": momentum_screen},
        "estimator": {
            "screen": estimator_screen,
            "enabled_screen": enabled,
            "disabled_screen": disabled,
            "accuracy_delta_enabled_minus_disabled": estimator_delta,
        },
    }


NANOCHAT_REFERENCE_SOURCES = (
    "https://github.com/karpathy/nanochat/blob/master/nanochat/gpt.py",
    "https://github.com/karpathy/nanochat/blob/master/scripts/base_train.py",
)


def reference_target_accuracy(runs):
    """Return the mean dense-reference final accuracy used by CAT ablations."""

    dense_values = [
        run.get("summary", {}).get("final", {}).get("val_token_accuracy")
        for run in runs
        if run.get("summary", {}).get("config", {}).get("method") == "dense"
    ]
    dense_values = [value for value in dense_values if finite(value)]
    if not dense_values:
        raise ValueError("Nanochat reference runs need at least one completed dense run")
    return statistics.mean(dense_values)


def build_reference_audit(rows, runs, target_accuracy):
    """Return isolated reference-recipe provenance and matched-target evidence."""

    if not rows or not runs or not finite(target_accuracy):
        raise ValueError("Reference audit needs rows, runs and a finite target accuracy")
    recipe = {
        "recipe": "Official nanochat-style Muon plus auxiliary AdamW groups",
        "initialisation": "Current GPT initialisation matches the upstream nanochat parameter scales",
        "schedule": "40-step linear warmup, plateau, 65% linear warmdown to 5% LR, cosine weight decay",
        "cat_ablation": "CAT-Muon with matrix closure, cyclic selection, rank 4, EMA beta 0.95 and ridge 0.05",
        "sources": list(NANOCHAT_REFERENCE_SOURCES),
    }
    return {
        "target_accuracy": target_accuracy,
        "target_definition": "Mean final validation token accuracy across dense reference seeds",
        "recipe": recipe,
        "run_count": len(runs),
        "rows": [row_report_label(row) for row in ordered_report_rows(rows)],
        "matched_comparisons": matched_accuracy_comparisons(rows),
    }


def write_html_report(rows, runs, out_dir, missing, research_runs=(),
                      reference_rows=(), reference_runs=(), reference_target=None):
    """Write a self-contained Plotly report for aggregate and trajectory data."""
    try:
        import plotly.graph_objects as go
        from plotly.io import to_html
    except ImportError as exc:
        raise RuntimeError("HTML reporting requires Plotly. Run uv sync --extra report.") from exc

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    display_rows = ordered_report_rows(rows)
    research_audit = build_research_audit(rows, runs, list(research_runs)) if research_runs else None
    reference_audit = (
        build_reference_audit(list(reference_rows), list(reference_runs), reference_target)
        if reference_rows and reference_runs else None
    )
    reference_display_rows = ordered_report_rows(list(reference_rows))
    reference_figures = []
    diagnostic_summaries = {
        item["group_key"]: item for item in (research_audit["groups"] if research_audit else [])
    }
    fraction_rows = []
    fraction_grouped_runs = {}
    for run in research_runs:
        if research_family(run) != "fraction":
            continue
        fraction_grouped_runs.setdefault(research_group_key(run), []).append(run)
    for item in diagnostic_summaries.values():
        if item.get("family") != "fraction":
            continue
        fraction_rows.append({
            "group_key": item["group_key"],
            "method": "cat",
            "active_fraction": item.get("requested_active_fraction"),
            "cumulative_exact_parameter_fraction_mean": item.get("realised_active_fraction_mean"),
            "val_token_accuracy_mean": item.get("final_accuracy_mean"),
            "val_token_accuracy_std": item.get("final_accuracy_std"),
            "wall_seconds_mean": item.get("wall_seconds_mean"),
            "wall_seconds_std": item.get("wall_seconds_std"),
            "seed_count": item.get("seed_count"),
            "seeds": ",".join(str(seed) for seed in item.get("seeds", [])),
            "plot_label": f"CAT fraction req={format_fraction_label(item.get('requested_active_fraction'))}",
        })
    style_rows = list(display_rows) + fraction_rows
    cat_min, cat_max = cat_colour_range(style_rows)
    figures = []
    research_figures = {"fraction": [], "optimiser": [], "estimator": [], "selector": []}
    rows_by_group = {
        row.get("group_key"): row
        for row in display_rows + fraction_rows
        if row.get("group_key")
    }
    grouped_runs = {}
    for run in runs:
        grouped_runs.setdefault(report_group_key(run), []).append(run)
    grouped_runs.update(fraction_grouped_runs)

    def group_label(group_key, group):
        row = rows_by_group.get(group_key)
        if row is not None and row.get("plot_label"):
            return f"{row['plot_label']} [n={row.get('seed_count')}; seeds={row.get('seeds') or 'unknown'}]"
        return report_group_label(row, report_label(group[0]), len(group))

    def group_colour(group_key, group):
        row = rows_by_group.get(group_key)
        if row is not None:
            return report_colour(row.get("method"), row_actual_active_fraction(row), cat_min, cat_max)
        config = group[0].get("summary", {}).get("config", {})
        method = config.get("method") or ("cat" if group[0].get("label") == "cat" else None)
        return report_colour(method, config.get("active_fraction"), cat_min, cat_max)

    def group_symbol(group_key):
        return "diamond" if group_key in fraction_grouped_runs else "circle"

    def group_dash(group_key):
        return "dot" if group_key in fraction_grouped_runs else "solid"

    def add_grouped_trajectory(figure, x_key, y_key="val_token_accuracy", metric_name="accuracy"):
        for group_key, group in grouped_runs.items():
            points = grouped_metric_trajectory(group, x_key, y_key)
            if not points:
                continue
            label = group_label(group_key, group)
            colour = group_colour(group_key, group)
            x_values = [point[0] for point in points]
            metric_values = [point[1] for point in points]
            deviations = [point[2] for point in points]
            if any(deviations):
                figure.add_trace(go.Scatter(
                    x=x_values + list(reversed(x_values)),
                    y=[value + deviation for value, deviation in zip(metric_values, deviations)]
                      + [value - deviation for value, deviation in reversed(list(zip(metric_values, deviations)))],
                    fill="toself", fillcolor=report_rgba(colour, 0.18),
                    line={"color": report_rgba(colour, 0.0)},
                    hoverinfo="skip", showlegend=False, legendgroup=group_key,
                ))
            figure.add_trace(go.Scatter(
                x=x_values, y=metric_values, mode="lines+markers", name=label,
                line={"color": colour, "dash": group_dash(group_key)},
                marker={"color": colour, "symbol": group_symbol(group_key)},
                legendgroup=group_key,
                customdata=deviations,
                hovertemplate=(f"{label}<br>mean {metric_name}=%{{y:.4f}}<br>sample SD=%{{customdata:.4f}}"
                 "<extra></extra>"),
            ))
            warmup = grouped_warmup_endpoint(group, x_key, y_key)
            if warmup is not None:
                warmup_x, warmup_x_std, warmup_value, warmup_value_std = warmup
                figure.add_trace(go.Scatter(
                    x=[warmup_x], y=[warmup_value], mode="markers",
                    name=f"{label} Warmup endpoint", showlegend=False, legendgroup=group_key,
                    marker={"color": colour, "symbol": "x", "size": 12, "line": {"width": 2}},
                    error_x={"type": "data", "array": [warmup_x_std]},
                    error_y={"type": "data", "array": [warmup_value_std]},
                    hovertemplate=(f"{label}<br>Warmup endpoint<br>mean {metric_name}=%{{y:.4f}}"
                                   "<extra></extra>"),
                ))

    quality = go.Figure()
    baseline_rows = [row for row in display_rows if not is_cat_method(row.get("method"))]
    cat_rows = sorted(
        [row for row in display_rows if is_cat_method(row.get("method"))],
        key=lambda row: row.get("active_fraction") if finite(row.get("active_fraction")) else math.inf,
    )

    def add_quality_trace(selected_rows, name, colour, cat_trace=False, symbol="circle", show_scale=False):
        selected_rows = [row for row in selected_rows
                         if finite(row.get("wall_seconds_mean"))
                         and finite(row.get("val_token_accuracy_mean"))]
        if not selected_rows:
            return
        cat_values = [
            row_actual_active_fraction(row) if finite(row_actual_active_fraction(row)) else (cat_min + cat_max) / 2
            for row in selected_rows
        ]
        marker = {"size": 10, "symbol": symbol, "line": {"color": colour, "width": 1}}
        if cat_trace:
            marker.update({
                "color": cat_values,
                "colorscale": [[0.0, CAT_COLOUR_LOW], [1.0, CAT_COLOUR_HIGH]],
                "cmin": cat_min if cat_min < cat_max else cat_min - 0.5,
                "cmax": cat_max if cat_min < cat_max else cat_max + 0.5,
                "showscale": show_scale,
                "colorbar": {"title": "Realised a_t"},
            })
        else:
            marker["color"] = colour
        labels = [row.get("plot_label") or row_report_label(row) for row in selected_rows]
        quality.add_trace(go.Scatter(
            x=[row["wall_seconds_mean"] for row in selected_rows],
            y=[row["val_token_accuracy_mean"] for row in selected_rows],
            error_x={"type": "data", "array": [row.get("wall_seconds_std", 0.0) or 0.0 for row in selected_rows]},
            error_y={"type": "data", "array": [row.get("val_token_accuracy_std", 0.0) or 0.0 for row in selected_rows]},
            mode="markers", name=name, marker=marker,
            customdata=[[label, row.get("active_fraction"), actual, row.get("seed_count")] for label, row, actual in zip(
                labels, selected_rows, cat_values
            )],
            hovertemplate=(
                "%{customdata[0]}<br>wall time=%{x:.2f}s<br>accuracy=%{y:.4f}"
                "<br>requested a_t=%{customdata[1]:.3f}<br>realised a_t=%{customdata[2]:.3f}"
                "<br>seeds=%{customdata[3]}<extra></extra>"
            ),
        ))

    add_quality_trace(baseline_rows, "Baseline / benchmark", BASELINE_COLOUR)
    add_quality_trace(cat_rows, "CAT primary settings", CAT_COLOUR_HIGH, cat_trace=True, show_scale=False)
    add_quality_trace(fraction_rows, "CAT fraction screen", CAT_COLOUR_HIGH,
                      cat_trace=True, symbol="diamond", show_scale=True)
    quality.update_layout(title="Final validation token accuracy versus wall time by seed group",
                          xaxis_title="Wall time (s)",
                          yaxis_title="Validation token accuracy")
    figures.append(quality)

    walltime = go.Figure()
    add_grouped_trajectory(walltime, "elapsed_seconds")
    walltime.update_layout(title="Validation token accuracy versus cumulative wall time by seed group",
                           xaxis_title="Cumulative wall time (s)", yaxis_title="Validation token accuracy")
    figures.append(walltime)

    flops = go.Figure()
    add_grouped_trajectory(flops, "execution_flops_proxy")
    flops.update_layout(title="Validation token accuracy versus cumulative execution FLOP proxy by seed group",
                        xaxis_title="Cumulative execution FLOP proxy",
                        yaxis_title="Validation token accuracy")
    figures.append(flops)

    loss = go.Figure()
    add_grouped_trajectory(loss, "tokens", "val_loss", "validation loss")
    loss.update_layout(title="Validation loss versus cumulative tokens by seed group",
                       xaxis_title="Cumulative tokens", yaxis_title="Validation loss")
    figures.append(loss)

    target = go.Figure()
    for row in display_rows:
        if finite(row.get("target_seconds_mean")) and finite(row.get("target_flops_mean")):
            target.add_trace(go.Scatter(
                x=[row["target_seconds_mean"]], y=[row["target_flops_mean"]],
                error_x={"type": "data", "array": [row.get("target_seconds_std", 0.0) or 0.0]},
                error_y={"type": "data", "array": [row.get("target_flops_std", 0.0) or 0.0]},
                mode="markers",
                name=report_group_label(row),
                marker={"color": report_colour(row.get("method"), row_actual_active_fraction(row), cat_min, cat_max)},
                hovertemplate=(f"{report_group_label(row)}<br>wall time=%{{x:.2f}}s"
                               "<br>execution FLOPs=%{y:.0f}<extra></extra>"),
            ))
    target.update_layout(title="Matched accuracy cost by seed group", xaxis_title="Wall time to target (s)",
                         yaxis_title="Execution FLOPs to target")
    figures.append(target)

    timing = go.Figure()
    phase_names = ("setup_seconds", "cat_setup_seconds", "warmup_training_seconds",
                   "steady_training_seconds", "validation_seconds", "checkpoint_seconds")
    for phase in phase_names:
        labels, values, deviations = [], [], []
        for row in display_rows:
            value = row.get(f"{phase}_mean")
            if finite(value):
                labels.append(report_group_label(row))
                values.append(value)
                deviations.append(row.get(f"{phase}_std", 0.0) or 0.0)
        if values:
            timing.add_trace(go.Bar(name=phase.removesuffix("_seconds"), x=labels, y=values,
                                    error_y={"type": "data", "array": deviations}))
    timing.update_layout(title="Timing breakdown by seed group", barmode="stack", xaxis_title="Seed group",
                         yaxis_title="Seconds")
    figures.append(timing)

    accuracy = go.Figure()
    for row in display_rows:
        if finite(row.get("val_token_accuracy_mean")):
            accuracy.add_trace(go.Bar(
                name=report_group_label(row), x=[report_group_label(row)], y=[row["val_token_accuracy_mean"]],
                error_y={"type": "data", "array": [row.get("val_token_accuracy_std", 0.0) or 0.0]},
                marker={"color": report_colour(row.get("method"), row_actual_active_fraction(row), cat_min, cat_max)},
            ))
    accuracy.update_layout(title="Validation token accuracy by seed group", xaxis_title="Seed group",
                           yaxis_title="Accuracy", showlegend=False)
    figures.append(accuracy)

    task_accuracy = go.Figure()
    for row in display_rows:
        if finite(row.get("task_accuracy_mean")):
            task_accuracy.add_trace(go.Bar(
                name=report_group_label(row), x=[report_group_label(row)], y=[row["task_accuracy_mean"]],
                error_y={"type": "data", "array": [row.get("task_accuracy_std", 0.0) or 0.0]},
                marker={"color": report_colour(row.get("method"), row_actual_active_fraction(row), cat_min, cat_max)},
            ))
    task_accuracy.update_layout(title="Task accuracy by seed group", xaxis_title="Seed group",
                                yaxis_title="Accuracy", showlegend=False)
    figures.append(task_accuracy)

    compute = go.Figure()
    for row in display_rows:
        if finite(row.get("training_seconds_mean")) and finite(row.get("execution_flops_proxy_mean")):
            compute.add_trace(go.Scatter(
                x=[row["training_seconds_mean"]], y=[row["execution_flops_proxy_mean"]],
                error_x={"type": "data", "array": [row.get("training_seconds_std", 0.0) or 0.0]},
                error_y={"type": "data", "array": [row.get("execution_flops_proxy_std", 0.0) or 0.0]},
                mode="markers",
                name=report_group_label(row),
                marker={"color": report_colour(row.get("method"), row_actual_active_fraction(row), cat_min, cat_max)},
                hovertemplate=(f"{report_group_label(row)}<br>training time=%{{x:.2f}}s"
                               "<br>execution FLOPs=%{y:.0f}<extra></extra>"),
            ))
    compute.update_layout(title="Execution FLOP proxy versus time by seed group", xaxis_title="Training seconds",
                          yaxis_title="Estimated FLOPs")
    figures.append(compute)

    if reference_rows and reference_runs:
        reference_groups = {}
        for run in reference_runs:
            reference_groups.setdefault(report_group_key(run), []).append(run)
        reference_rows_by_group = {
            row.get("group_key"): row for row in reference_display_rows if row.get("group_key")
        }
        reference_cat_min, reference_cat_max = cat_colour_range(reference_display_rows)

        def reference_label(row, group):
            label = row.get("plot_label") if row else None
            if label:
                return f"{label} [n={row.get('seed_count')}; seeds={row.get('seeds') or 'unknown'}]"
            return report_group_label(row, report_label(group[0]), len(group))

        def add_reference_trajectory(x_key, title, x_title):
            figure = go.Figure()
            for group_key, group in reference_groups.items():
                points = grouped_metric_trajectory(group, x_key, "val_token_accuracy")
                if not points:
                    continue
                row = reference_rows_by_group.get(group_key)
                label = reference_label(row, group)
                colour = report_colour(
                    row.get("method") if row else group[0].get("summary", {}).get("config", {}).get("method"),
                    row_actual_active_fraction(row) if row else group[0].get("summary", {}).get("config", {}).get("active_fraction"),
                    reference_cat_min, reference_cat_max,
                )
                x_values = [point[0] for point in points]
                means = [point[1] for point in points]
                deviations = [point[2] for point in points]
                if any(deviations):
                    figure.add_trace(go.Scatter(
                        x=x_values + list(reversed(x_values)),
                        y=[mean + deviation for mean, deviation in zip(means, deviations)]
                          + [mean - deviation for mean, deviation in reversed(list(zip(means, deviations)))],
                        fill="toself", fillcolor=report_rgba(colour, 0.18),
                        line={"color": report_rgba(colour, 0.0)}, hoverinfo="skip",
                        showlegend=False, legendgroup=group_key,
                    ))
                figure.add_trace(go.Scatter(
                    x=x_values, y=means, mode="lines+markers", name=label,
                    line={"color": colour}, marker={"color": colour}, legendgroup=group_key,
                    customdata=deviations,
                    hovertemplate=(f"{label}<br>mean accuracy=%{{y:.4f}}"
                                   "<br>sample SD=%{customdata:.4f}<extra></extra>"),
                ))
                warmup = grouped_warmup_endpoint(group, x_key)
                if warmup is not None:
                    figure.add_trace(go.Scatter(
                        x=[warmup[0]], y=[warmup[2]], mode="markers", showlegend=False,
                        legendgroup=group_key, name=f"{label} warmup endpoint",
                        marker={"color": colour, "symbol": "x", "size": 12, "line": {"width": 2}},
                        error_x={"type": "data", "array": [warmup[1]]},
                        error_y={"type": "data", "array": [warmup[3]]},
                    ))
            figure.update_layout(title=title, xaxis_title=x_title,
                                 yaxis_title="Validation token accuracy")
            reference_figures.append(figure)

        reference_quality = go.Figure()
        for row in reference_display_rows:
            if finite(row.get("wall_seconds_mean")) and finite(row.get("val_token_accuracy_mean")):
                reference_quality.add_trace(go.Scatter(
                    x=[row["wall_seconds_mean"]], y=[row["val_token_accuracy_mean"]],
                    error_x={"type": "data", "array": [row.get("wall_seconds_std", 0.0) or 0.0]},
                    error_y={"type": "data", "array": [row.get("val_token_accuracy_std", 0.0) or 0.0]},
                    mode="markers", name=reference_label(row, []),
                    marker={"color": report_colour(row.get("method"), row_actual_active_fraction(row),
                                                     reference_cat_min, reference_cat_max), "size": 11},
                ))
        if finite(reference_target):
            reference_quality.add_hline(y=reference_target, line={"color": "#555555", "dash": "dot"},
                                        annotation_text="Dense target")
        reference_quality.update_layout(title="Nanochat reference: final accuracy versus wall time",
                                        xaxis_title="Wall time (s)", yaxis_title="Validation token accuracy")
        reference_figures.append(reference_quality)
        reference_flops = go.Figure()
        for row in reference_display_rows:
            if finite(row.get("execution_flops_proxy_mean")) and finite(row.get("val_token_accuracy_mean")):
                reference_flops.add_trace(go.Scatter(
                    x=[row["execution_flops_proxy_mean"]], y=[row["val_token_accuracy_mean"]],
                    error_x={"type": "data", "array": [row.get("execution_flops_proxy_std", 0.0) or 0.0]},
                    error_y={"type": "data", "array": [row.get("val_token_accuracy_std", 0.0) or 0.0]},
                    mode="markers", name=reference_label(row, []),
                    marker={"color": report_colour(row.get("method"), row_actual_active_fraction(row),
                                                     reference_cat_min, reference_cat_max), "size": 11},
                ))
        reference_flops.update_layout(title="Nanochat reference: final accuracy versus realised FLOP proxy",
                                      xaxis_title="Realised execution FLOP proxy",
                                      yaxis_title="Validation token accuracy")
        reference_figures.append(reference_flops)
        add_reference_trajectory("elapsed_seconds", "Nanochat reference: accuracy versus wall time",
                                 "Cumulative wall time (s)")
        add_reference_trajectory("execution_flops_proxy", "Nanochat reference: accuracy versus FLOPs",
                                 "Cumulative execution FLOP proxy")

    if research_audit:
        flop_items = [item for item in research_audit["flop_accounting"]
                      if finite(item.get("realised_flop_ratio"))]
        if flop_items:
            flop_audit = go.Figure()
            labels = [item["label"] for item in flop_items]
            colours = []
            for item in flop_items:
                row = next((candidate for candidate in display_rows
                            if row_report_label(candidate) == item["label"]), None)
                colours.append(report_colour(row.get("method"), row_actual_active_fraction(row), cat_min, cat_max)
                               if row else BASELINE_COLOUR)
            flop_audit.add_trace(go.Bar(
                name="Realised proxy / dense", x=labels,
                y=[item["realised_flop_ratio"] for item in flop_items],
                marker={"color": colours},
                customdata=[[item.get("requested_active_fraction"), item.get("realised_flops")]
                            for item in flop_items],
                hovertemplate=("%{x}<br>realised proxy / dense=%{y:.2f}x"
                               "<br>requested a_t=%{customdata[0]:.3f}"
                               "<br>realised FLOP proxy=%{customdata[1]:.0f}<extra></extra>"),
            ))
            ideal_items = [item for item in flop_items if finite(item.get("ideal_flop_ratio"))]
            flop_audit.add_trace(go.Scatter(
                name="Ideal proxy / dense", x=[item["label"] for item in ideal_items],
                y=[item["ideal_flop_ratio"] for item in ideal_items], mode="lines+markers",
                line={"color": CAT_COLOUR_HIGH, "dash": "dot"}, marker={"color": CAT_COLOUR_HIGH},
                hovertemplate="%{x}<br>ideal proxy / dense=%{y:.2f}x<extra></extra>",
            ))
            flop_audit.update_layout(
                title="Realised execution FLOP proxy relative to dense",
                xaxis_title="Treatment", yaxis_title="FLOP proxy / dense", yaxis={"tickformat": ".2f"},
            )
            figures.append(flop_audit)

    if research_audit:
        diagnostic_groups = {}
        for run in research_runs:
            if run.get("summary", {}).get("config", {}).get("method") == "cat":
                diagnostic_groups.setdefault(research_group_key(run), []).append(run)
        diagnostic_fractions = [
            item["realised_active_fraction_mean"]
            for item in research_audit["groups"]
            if finite(item.get("realised_active_fraction_mean"))
        ]
        diagnostic_min = min(diagnostic_fractions) if diagnostic_fractions else 0.0
        diagnostic_max = max(diagnostic_fractions) if diagnostic_fractions else 1.0
        estimator_bytes = [
            item["estimator_bytes_mean"]
            for item in research_audit["groups"]
            if item.get("family") == "estimator" and finite(item.get("estimator_bytes_mean"))
        ]
        estimator_min = min(estimator_bytes) if estimator_bytes else 0.0
        estimator_max = max(estimator_bytes) if estimator_bytes else 1.0
        selector_requests = [
            item["requested_active_fraction"]
            for item in research_audit["groups"]
            if item.get("family") == "selector" and finite(item.get("requested_active_fraction"))
        ]
        selector_min = min(selector_requests) if selector_requests else 0.0
        selector_max = max(selector_requests) if selector_requests else 1.0

        def diagnostic_label(item):
            family = item.get("family")
            if family == "fraction":
                return (f"CAT req a_t={format_fraction_label(item.get('requested_active_fraction'))}, "
                        f"real={format_fraction_label(item.get('realised_active_fraction_mean'))}")
            if family == "optimiser":
                return f"beta1={item.get('beta1'):g}, beta2={item.get('beta2'):g}"
            if family == "estimator":
                names = {
                    "estimator_default": "default",
                    "estimator_rank4": "rank=4",
                    "estimator_beta0p8": "CAT beta=.8",
                    "estimator_refresh64": "refresh=64",
                    "estimator_float32": "factor=float32",
                    "estimator_ridge0": "ridge=0",
                    "estimator_floor1e8": "floor=1e-8",
                }
                return names.get(item.get("label"), item.get("label", "estimator"))
            return str(item.get("selector", "selector"))

        def diagnostic_style(item):
            family = item.get("family")
            if family == "fraction":
                position = normalise_colour_position(
                    item.get("realised_active_fraction_mean"), diagnostic_min, diagnostic_max
                )
                return shade_colour(CAT_COLOUR_HIGH, position), RESEARCH_SYMBOLS.get(item.get("closure"), "circle")
            if family == "optimiser":
                beta1 = item.get("beta1")
                beta2 = item.get("beta2")
                base = RESEARCH_BASE_COLOURS["optimiser"].get(f"beta1={beta1:g}", "#984EA3")
                beta2_position = {0.9: 0.0, 0.95: 0.5, 0.99: 1.0}.get(beta2, 0.5)
                return shade_colour(base, beta2_position), RESEARCH_SYMBOLS.get(f"beta2={beta2:g}", "circle")
            if family == "estimator":
                position = normalise_colour_position(item.get("estimator_bytes_mean"), estimator_min, estimator_max)
                base = RESEARCH_BASE_COLOURS["estimator"] if item.get("update_inactive") else "#777777"
                label = item.get("label", "")
                variant = next((key for key in ("rank", "beta", "refresh", "dtype", "ridge", "floor", "default") if key in label), "default")
                return shade_colour(base, position), RESEARCH_SYMBOLS[variant]
            base = RESEARCH_BASE_COLOURS["selector"].get(item.get("selector"), "#777777")
            position = normalise_colour_position(item.get("requested_active_fraction"), selector_min, selector_max)
            return shade_colour(base, position), RESEARCH_SYMBOLS.get(item.get("closure"), "circle")

        def diagnostic_customdata(item):
            return [[
                item.get("requested_active_fraction"),
                item.get("realised_active_fraction_mean"),
                item.get("seed_count"),
                item.get("accuracy_delta_from_default_mean"),
            ]]

        def add_diagnostic_final(family, title, x_field, x_title):
            selected = [
                item for item in research_audit["groups"]
                if item.get("family") == family
                and finite(item.get("final_accuracy_mean"))
                and finite(item.get(x_field))
            ]
            if not selected:
                return
            figure = go.Figure()
            for item in selected:
                colour, symbol = diagnostic_style(item)
                x_std_field = x_field.replace("_mean", "_std")
                figure.add_trace(go.Scatter(
                    x=[item[x_field]], y=[item["final_accuracy_mean"]],
                    error_x={"type": "data", "array": [item.get(x_std_field, 0.0) or 0.0]},
                    error_y={"type": "data", "array": [item.get("final_accuracy_std", 0.0) or 0.0]},
                    mode="markers", name=diagnostic_label(item),
                    marker={"color": colour, "symbol": symbol, "size": 11},
                    customdata=diagnostic_customdata(item),
                    hovertemplate=(
                        "%{fullData.name}<br>x=%{x:.3f}<br>final accuracy=%{y:.4f}"
                        "<br>requested a_t=%{customdata[0]:.3f}<br>realised a_t=%{customdata[1]:.3f}"
                        "<br>seeds=%{customdata[2]}<extra></extra>"
                    ),
                ))
            figure.update_layout(title=title, xaxis_title=x_title,
                                 yaxis_title="Final validation token accuracy")
            research_figures[family].append(figure)

        def add_diagnostic_trajectory(family, x_key, title, x_title):
            selected = [
                (key, group, diagnostic_summaries[key])
                for key, group in diagnostic_groups.items()
                if key in diagnostic_summaries and diagnostic_summaries[key].get("family") == family
            ]
            if not selected:
                return
            figure = go.Figure()
            for group_key, group, item in selected:
                points = grouped_metric_trajectory(group, x_key, "val_token_accuracy")
                if not points:
                    continue
                colour, symbol = diagnostic_style(item)
                label = diagnostic_label(item)
                x_values = [point[0] for point in points]
                means = [point[1] for point in points]
                deviations = [point[2] for point in points]
                if any(deviations):
                    figure.add_trace(go.Scatter(
                        x=x_values + list(reversed(x_values)),
                        y=[mean + deviation for mean, deviation in zip(means, deviations)]
                          + [mean - deviation for mean, deviation in reversed(list(zip(means, deviations)))],
                        fill="toself", fillcolor=report_rgba(colour, 0.18),
                        line={"color": report_rgba(colour, 0.0)}, hoverinfo="skip",
                        showlegend=False, legendgroup=group_key,
                    ))
                figure.add_trace(go.Scatter(
                    x=x_values, y=means, mode="lines+markers", name=label,
                    line={"color": colour}, marker={"color": colour, "symbol": symbol}, legendgroup=group_key,
                    customdata=deviations,
                    hovertemplate=(f"{label}<br>mean accuracy=%{{y:.4f}}"
                                   "<br>sample SD=%{customdata:.4f}<extra></extra>"),
                ))
                warmup = grouped_warmup_endpoint(group, x_key)
                if warmup is not None:
                    figure.add_trace(go.Scatter(
                        x=[warmup[0]], y=[warmup[2]], mode="markers", showlegend=False,
                        legendgroup=group_key, name=f"{label} warmup endpoint",
                        marker={"color": colour, "symbol": "x", "size": 12, "line": {"width": 2}},
                        error_x={"type": "data", "array": [warmup[1]]},
                        error_y={"type": "data", "array": [warmup[3]]},
                    ))
            figure.update_layout(title=title, xaxis_title=x_title,
                                 yaxis_title="Validation token accuracy")
            research_figures[family].append(figure)

        def add_requested_actual(family, title):
            selected = [
                item for item in research_audit["groups"]
                if item.get("family") == family
                and finite(item.get("requested_active_fraction"))
                and finite(item.get("realised_active_fraction_mean"))
            ]
            if not selected:
                return
            grouped = {}
            for item in selected:
                key = item.get("selector") if family == "selector" else family
                grouped.setdefault(key, []).append(item)
            figure = go.Figure()
            for key, items in sorted(grouped.items(), key=lambda pair: str(pair[0])):
                items.sort(key=lambda item: item["requested_active_fraction"])
                colours, symbols = zip(*(diagnostic_style(item) for item in items))
                name = str(key) if family == "selector" else "CAT fraction screen"
                figure.add_trace(go.Scatter(
                    x=[item["requested_active_fraction"] for item in items],
                    y=[item["realised_active_fraction_mean"] for item in items],
                    error_y={"type": "data", "array": [item.get("realised_active_fraction_std", 0.0) or 0.0 for item in items]},
                    mode="lines+markers", name=name,
                    line={"color": colours[0]}, marker={"color": list(colours), "symbol": list(symbols), "size": 10},
                    customdata=[[item.get("seed_count")] for item in items],
                    hovertemplate=(
                        f"{name}<br>requested a_t=%{{x:.3f}}<br>realised a_t=%{{y:.3f}}"
                        "<br>seeds=%{customdata[0]}<extra></extra>"
                    ),
                ))
            values = [item["requested_active_fraction"] for item in selected]
            figure.add_trace(go.Scatter(
                x=values, y=values, mode="lines", name="Requested = realised",
                line={"color": "#777777", "dash": "dot"}, showlegend=True,
            ))
            figure.update_layout(title=title, xaxis_title="Requested a_t",
                                 yaxis_title="Total realised a_t")
            research_figures[family].append(figure)

        def add_selector_screen():
            selected = [
                item for item in research_audit["groups"]
                if item.get("family") == "selector"
                and finite(item.get("requested_active_fraction"))
                and finite(item.get("final_accuracy_mean"))
                and finite(item.get("wall_seconds_mean"))
            ]
            if not selected:
                return
            grouped = {}
            for item in selected:
                grouped.setdefault(item.get("selector"), []).append(item)

            accuracy_figure = go.Figure()
            for selector, items in sorted(grouped.items()):
                items.sort(key=lambda item: item["requested_active_fraction"])
                base = RESEARCH_BASE_COLOURS["selector"].get(selector, "#777777")
                marker_colours = [
                    shade_colour(
                        base,
                        normalise_colour_position(item["requested_active_fraction"], selector_min, selector_max),
                    )
                    for item in items
                ]
                accuracy_figure.add_trace(go.Scatter(
                    x=[item["requested_active_fraction"] for item in items],
                    y=[item["final_accuracy_mean"] for item in items],
                    error_y={"type": "data", "array": [item.get("final_accuracy_std", 0.0) or 0.0 for item in items]},
                    mode="lines+markers", name=str(selector), line={"color": base},
                    marker={
                        "color": marker_colours,
                        "symbol": [RESEARCH_SYMBOLS.get(item.get("closure"), "circle") for item in items],
                        "size": 10,
                    },
                    customdata=[[
                        item.get("realised_active_fraction_mean"),
                        item.get("wall_seconds_mean"),
                        item.get("seed_count"),
                    ] for item in items],
                    hovertemplate=(
                        "%{fullData.name}<br>requested a_t=%{x:.3f}<br>accuracy=%{y:.4f}"
                        "<br>realised a_t=%{customdata[0]:.3f}<br>wall time=%{customdata[1]:.2f}s"
                        "<br>seeds=%{customdata[2]}<extra></extra>"
                    ),
                ))
            accuracy_figure.update_layout(
                title="Selector screen: final accuracy versus requested a_t",
                xaxis_title="Requested a_t", yaxis_title="Final validation token accuracy",
            )
            research_figures["selector"].append(accuracy_figure)

            cost_figure = go.Figure()
            for selector, items in sorted(grouped.items()):
                items.sort(key=lambda item: item["requested_active_fraction"])
                base = RESEARCH_BASE_COLOURS["selector"].get(selector, "#777777")
                cost_figure.add_trace(go.Scatter(
                    x=[item["wall_seconds_mean"] for item in items],
                    y=[item["final_accuracy_mean"] for item in items],
                    error_x={"type": "data", "array": [item.get("wall_seconds_std", 0.0) or 0.0 for item in items]},
                    error_y={"type": "data", "array": [item.get("final_accuracy_std", 0.0) or 0.0 for item in items]},
                    mode="lines+markers", name=str(selector), line={"color": base},
                    marker={
                        "color": base,
                        "symbol": [RESEARCH_SYMBOLS.get(item.get("closure"), "circle") for item in items],
                        "size": 10,
                    },
                    customdata=[[
                        item.get("requested_active_fraction"),
                        item.get("realised_active_fraction_mean"),
                    ] for item in items],
                    hovertemplate=(
                        "%{fullData.name}<br>wall time=%{x:.2f}s<br>accuracy=%{y:.4f}"
                        "<br>requested a_t=%{customdata[0]:.3f}<br>realised a_t=%{customdata[1]:.3f}<extra></extra>"
                    ),
                ))
            cost_figure.update_layout(
                title="Selector screen: final accuracy versus wall time",
                xaxis_title="Wall time (s)", yaxis_title="Final validation token accuracy",
            )
            research_figures["selector"].append(cost_figure)

        add_diagnostic_final("fraction", "CAT fraction screen: final accuracy versus realised a_t",
                             "realised_active_fraction_mean", "Total realised a_t")
        add_requested_actual("fraction", "CAT fraction screen: requested versus realised a_t")
        add_diagnostic_trajectory("fraction", "elapsed_seconds",
                                  "CAT fraction screen: accuracy versus wall time with seed uncertainty",
                                  "Cumulative wall time (s)")
        add_diagnostic_trajectory("fraction", "execution_flops_proxy",
                                  "CAT fraction screen: accuracy versus cumulative execution FLOPs with seed uncertainty",
                                  "Cumulative execution FLOP proxy")
        add_diagnostic_final("optimiser", "AdamW moment screen: final accuracy versus wall time",
                             "wall_seconds_mean", "Wall time (s)")
        add_diagnostic_trajectory("optimiser", "execution_flops_proxy",
                                  "AdamW moment screen: accuracy versus execution FLOP proxy",
                                  "Cumulative execution FLOP proxy")
        add_diagnostic_final("estimator", "Estimator screen: final accuracy versus wall time",
                             "wall_seconds_mean", "Wall time (s)")
        add_diagnostic_final("estimator", "Estimator screen: final accuracy versus estimator bytes",
                             "estimator_bytes_mean", "Estimator bytes")
        estimator_delta = [
            item for item in research_audit["groups"]
            if item.get("family") == "estimator"
            and finite(item.get("accuracy_delta_from_default_mean"))
            and finite(item.get("estimator_bytes_mean"))
        ]
        if estimator_delta:
            delta_figure = go.Figure()
            for item in estimator_delta:
                colour, symbol = diagnostic_style(item)
                delta_figure.add_trace(go.Scatter(
                    x=[item["estimator_bytes_mean"]], y=[item["accuracy_delta_from_default_mean"]],
                    error_y={"type": "data", "array": [item.get("accuracy_delta_from_default_std", 0.0) or 0.0]},
                    mode="markers", name=diagnostic_label(item),
                    marker={"color": colour, "symbol": symbol, "size": 11},
                    hovertemplate=(
                        "%{fullData.name}<br>estimator bytes=%{x:.0f}"
                        "<br>paired accuracy delta=%{y:.5f}<extra></extra>"
                    ),
                ))
            delta_figure.add_hline(y=0.0, line={"color": "#777777", "dash": "dot"})
            delta_figure.update_layout(
                title="Estimator screen: paired accuracy difference from default",
                xaxis_title="Estimator bytes", yaxis_title="Accuracy difference",
            )
            research_figures["estimator"].append(delta_figure)
        add_diagnostic_trajectory("estimator", "elapsed_seconds",
                                  "Estimator screen: accuracy versus wall time with seed uncertainty",
                                  "Cumulative wall time (s)")
        add_selector_screen()
        add_requested_actual("selector", "Selector screen: requested versus realised a_t")

    html = ["<!doctype html>", "<html><head><meta charset='utf-8'>",
            "<title>Nanochat CAT benchmark</title>",
            "<style>body{font-family:system-ui;margin:2rem;line-height:1.4} "
            ".plot{margin:2rem 0} .report-table-wrap{overflow-x:auto;margin:1rem 0 2rem} "
            ".report-table{border-collapse:collapse;min-width:760px;width:100%} "
            ".report-table caption{text-align:left;font-size:1.1rem;font-weight:700;margin-bottom:.5rem} "
            ".report-table th,.report-table td{border:1px solid #c7d0da;padding:.55rem .7rem} "
            ".report-table th{background:#eef2f6;text-align:left} .report-table .numeric{text-align:right;font-variant-numeric:tabular-nums} "
            ".report-table .group-row th{background:#dce6f0;font-size:1rem} "
            ".colour-swatch{display:inline-block;width:.8rem;height:.8rem;border-radius:50%;margin-right:.45rem;vertical-align:middle} "
            ".tab-list{display:flex;flex-wrap:wrap;gap:.4rem;border-bottom:1px solid #c7d0da;margin:2rem 0 1rem} "
            ".tab-button{border:1px solid #c7d0da;background:#eef2f6;padding:.6rem .9rem;cursor:pointer;font:inherit} "
            ".tab-button[aria-selected='true']{background:#1f4e79;color:white;border-color:#1f4e79} "
            ".tab-panel{display:none}.tab-panel.active{display:block} </style>",
            "</head><body><h1>Nanochat CAT benchmark</h1>"]
    if missing:
        html.append(f"<p>Partial sweep. {len(missing)} planned runs are missing.</p>")
    html.append("<p>FLOP values are model-based estimates. They are not hardware counters.</p>")
    html.append("<h2>Seed groups and uncertainty</h2>")
    html.append("<p>Each row is one fixed setting. Values are means and sample standard deviations across independent seeds. In this report, a_t means the realised cumulative exact active fraction. Requested a_t is shown separately.</p>")
    html.append("<div class='report-table-wrap'><table class='report-table'><caption>Seed groups and uncertainty</caption><thead><tr><th scope='col'>Treatment</th><th scope='col'>a_t (realised)</th><th scope='col'>Requested a_t</th><th scope='col'>Seeds</th><th scope='col'>Final accuracy</th><th scope='col'>Wall time (s)</th><th scope='col'>Time to target (s)</th><th scope='col'>Realised FLOP proxy</th><th scope='col'>FLOPs to target</th></tr></thead><tbody>")
    for family, family_rows in (("Baseline / benchmark", [row for row in display_rows if not is_cat_method(row.get("method"))]),
                                ("CAT treatments", [row for row in display_rows if is_cat_method(row.get("method"))])):
        if not family_rows:
            continue
        html.append(f"<tr class='group-row'><th scope='rowgroup' colspan='9'>{family}</th></tr>")
        for row in family_rows:
            values = report_table_values(row)
            colour = report_colour(row.get("method"), row_actual_active_fraction(row), cat_min, cat_max)
            html.append(
                "<tr>"
                f"<td><span class='colour-swatch' style='background:{colour}' aria-hidden='true'></span>{escape(values['label'])}</td>"
                f"<td class='numeric'>{escape(values['a_t'])}</td>"
                f"<td class='numeric'>{escape(values['requested_a_t'])}</td>"
                f"<td>{escape(values['seeds'])}</td>"
                f"<td class='numeric'>{escape(values['accuracy'])}</td>"
                f"<td class='numeric'>{escape(values['wall'])}</td>"
                f"<td class='numeric'>{escape(values['target'])}</td>"
                f"<td class='numeric'>{escape(values['realised_flops'])} ({escape(values['realised_flop_ratio'])})</td>"
                f"<td class='numeric'>{escape(values['flops'])}</td>"
                "</tr>"
            )
    html.append("</tbody></table></div>")
    if reference_audit:
        html.append("<h2>Nanochat reference recipe</h2>")
        html.append("<p>This isolated tab compares the official nanochat-style optimiser recipe with CAT-Muon ablations. These rows are separate from the primary benchmark rankings.</p>")
        html.append("<p><strong>Recipe:</strong> " + escape(reference_audit["recipe"]["recipe"]) + ". "
                    + escape(reference_audit["recipe"]["schedule"]) + ".</p>")
        html.append("<p><strong>Sources:</strong> " + "; ".join(
            f"<a href='{escape(source)}'>{escape(source)}</a>" for source in reference_audit["recipe"]["sources"]
        ) + "</p>")
        html.append("<p>Dense target accuracy: " + format_number(reference_audit["target_accuracy"], 4) + ". "
                    "CAT target-time and target-FLOP values use this dense reference mean.</p>")
        html.append("<div class='report-table-wrap'><table class='report-table'><caption>Nanochat reference rows</caption><thead><tr><th scope='col'>Treatment</th><th scope='col'>Realised a_t</th><th scope='col'>Requested a_t</th><th scope='col'>Seeds</th><th scope='col'>Final accuracy</th><th scope='col'>Wall time (s)</th><th scope='col'>Realised FLOP proxy</th><th scope='col'>Time to target (s)</th><th scope='col'>FLOPs to target</th></tr></thead><tbody>")
        for row in reference_display_rows:
            values = report_table_values(row)
            colour = report_colour(row.get("method"), row_actual_active_fraction(row),
                                   *cat_colour_range(reference_display_rows))
            html.append(
                "<tr>"
                f"<td><span class='colour-swatch' style='background:{colour}' aria-hidden='true'></span>{escape(values['label'])}</td>"
                f"<td class='numeric'>{escape(values['a_t'])}</td>"
                f"<td class='numeric'>{escape(values['requested_a_t'])}</td>"
                f"<td>{escape(values['seeds'])}</td>"
                f"<td class='numeric'>{escape(values['accuracy'])}</td>"
                f"<td class='numeric'>{escape(values['wall'])}</td>"
                f"<td class='numeric'>{escape(values['realised_flops'])}</td>"
                f"<td class='numeric'>{escape(values['target'])}</td>"
                f"<td class='numeric'>{escape(values['flops'])}</td>"
                "</tr>"
            )
        html.append("</tbody></table></div>")
    target_accuracies = {r.get("target_accuracy") for r in rows if finite(r.get("target_accuracy"))}
    if target_accuracies:
        html.append(f"<p>Matched accuracy target: {format_number(min(target_accuracies), 4)}.</p>")
    comparisons = matched_accuracy_comparisons(rows)
    if comparisons:
        html.append("<h2>Observed matched-accuracy comparison</h2>")
        html.append("<p>Wall-time speedup is dense time divided by method time. FLOP cost is relative to dense. This is descriptive evidence from the current seed set.</p>")
        html.append("<div class='report-table-wrap'><table class='report-table'><caption>Observed matched-accuracy comparison</caption><thead><tr><th scope='col'>Treatment</th><th scope='col'>Time to target (s)</th><th scope='col'>Wall-time speedup versus dense</th><th scope='col'>FLOPs to target</th><th scope='col'>FLOP cost relative to dense</th><th scope='col'>Final accuracy</th></tr></thead><tbody>")
        for family, family_comparisons in (("Baseline / benchmark", [item for item in comparisons if not is_cat_method(item.get("method"))]),
                                           ("CAT treatments", [item for item in comparisons if is_cat_method(item.get("method"))])):
            if not family_comparisons:
                continue
            html.append(f"<tr class='group-row'><th scope='rowgroup' colspan='6'>{family}</th></tr>")
            for comparison in family_comparisons:
                colour = report_colour(comparison.get("method"), comparison.get("realised_active_fraction"), cat_min, cat_max)
                html.append(
                    "<tr>"
                    f"<td><span class='colour-swatch' style='background:{colour}' aria-hidden='true'></span>{escape(comparison['label'])}</td>"
                    f"<td class='numeric'>{comparison['target_seconds']:.2f}</td>"
                    f"<td class='numeric'>{comparison['wall_speedup']:.2f}x</td>"
                    f"<td class='numeric'>{comparison['target_flops']:.0f}</td>"
                    f"<td class='numeric'>{comparison['flop_ratio']:.2f}x</td>"
                    f"<td class='numeric'>{format_number(comparison['final_accuracy'], 4)}</td>"
                    "</tr>"
                )
        html.append("</tbody></table></div>")
    audit = mechanism_audit_values(display_rows)
    html.append("<h2>Mechanism audit</h2>")
    html.append("<p>Validation accuracy is top-1 next-token accuracy. Each row is a fixed-horizon run from random initialisation.</p>")
    html.append("<p>Dense equivalent FLOPs are 6 * parameters * tokens. The CAT execution proxy is 4 * parameters * tokens plus 2 * parameters * tokens * observed active fraction. The proxy is not a hardware counter.</p>")
    html.append("<p>Warmup crosses show recorded CAT endpoints only. Missing endpoints are not inferred.</p>")
    html.append("<div class='report-table-wrap'><table class='report-table'><caption>Compute, optimiser and estimator facts</caption><thead><tr><th scope='col'>Treatment</th><th scope='col'>Horizon</th><th scope='col'>a_t (realised)</th><th scope='col'>Requested a_t</th><th scope='col'>Realised FLOP proxy</th><th scope='col'>FLOPs to target</th><th scope='col'>Full-step fraction</th><th scope='col'>Proxy / dense</th><th scope='col'>AdamW beta1 / beta2</th><th scope='col'>CAT estimator</th><th scope='col'>Estimator settings</th></tr></thead><tbody>")
    for item in audit:
        html.append(
            "<tr>"
            f"<td>{escape(item['label'])}</td>"
            f"<td>{escape(item['horizon'])}</td>"
            f"<td class='numeric'>{escape(item['a_t'])}</td>"
            f"<td class='numeric'>{escape(item['requested'])}</td>"
            f"<td class='numeric'>{escape(item['realised_flops'])}</td>"
            f"<td class='numeric'>{escape(item['target_flops'])}</td>"
            f"<td class='numeric'>{escape(item['full_fraction'])}</td>"
            f"<td class='numeric'>{escape(item['proxy_ratio'])}</td>"
            f"<td class='numeric'>{escape(item['momentum'])}</td>"
            f"<td>{escape(item['estimator'])}</td>"
            f"<td>{escape(item['settings'])}</td>"
            "</tr>"
        )
    html.append("</tbody></table></div>")
    if research_audit:
        html.append("<h2>Research answers</h2>")
        html.append("<p>Diagnostic runs are evidence for the research questions. They are excluded from benchmark rankings.</p>")
        for answer in research_audit["answers"]:
            html.append(
                f"<p><strong>{escape(answer['question'])}</strong> "
                f"<span class='status'>{escape(answer['status'])}</span>. "
                f"{escape(answer['answer'])}</p>"
            )
    html.append("<h2>Interactive research plots</h2>")
    html.append("<p>Diagnostic tabs contain plots only. Shading is sample standard deviation across seeds. Crosses mark recorded CAT warm-up endpoints.</p>")
    html.append("<div class='tab-list' role='tablist' aria-label='Report sections'>")
    for index, (tab_id, label) in enumerate((("overview", "Overview"), ("reference", "Nanochat reference"), ("fraction", "CAT fractions"),
                                               ("optimiser", "Optimiser"), ("estimator", "Estimator"),
                                               ("selector", "Selector"))):
        selected = "true" if index == 0 else "false"
        html.append(f"<button class='tab-button' role='tab' aria-selected='{selected}' aria-controls='tab-{tab_id}' data-tab='{tab_id}'>{label}</button>")
    html.append("</div>")
    all_sections = {"overview": figures, "reference": reference_figures, **research_figures}
    figure_index = 0
    for index, (tab_id, label) in enumerate((("overview", "Overview"), ("reference", "Nanochat reference"), ("fraction", "CAT fractions"),
                                               ("optimiser", "Optimiser"), ("estimator", "Estimator"),
                                               ("selector", "Selector"))):
        active = " active" if index == 0 else ""
        hidden = "" if index == 0 else " hidden"
        html.append(f"<section id='tab-{tab_id}' class='tab-panel{active}' role='tabpanel' aria-label='{label}'{hidden}>")
        section_figures = all_sections[tab_id]
        if not section_figures:
            html.append("<p>No completed diagnostic runs are available for this section.</p>")
        for figure in section_figures:
            html.append("<div class='plot'>")
            html.append(to_html(figure, full_html=False, include_plotlyjs="inline" if figure_index == 0 else False))
            html.append("</div>")
            figure_index += 1
        html.append("</section>")
    html.append("<script>")
    html.append("document.querySelectorAll('.tab-button').forEach(function(button){button.addEventListener('click',function(){")
    html.append("document.querySelectorAll('.tab-button').forEach(function(item){item.setAttribute('aria-selected','false');});")
    html.append("document.querySelectorAll('.tab-panel').forEach(function(panel){panel.classList.remove('active');panel.hidden=true;});")
    html.append("button.setAttribute('aria-selected','true');var panel=document.getElementById('tab-'+button.dataset.tab);panel.classList.add('active');panel.hidden=false;")
    html.append("if(window.Plotly){panel.querySelectorAll('.js-plotly-plot').forEach(function(plot){window.Plotly.Plots.resize(plot);});}")
    html.append("});});")
    html.append("</script>")
    html.append("</body></html>")
    path = out_dir / "results.html"
    path.write_text("\n".join(html), encoding="utf-8")
    return path


def render_markdown_report(rows: list[dict], missing: list[str], research_audit: dict | None = None,
                           reference_audit: dict | None = None,
                           reference_rows: list[dict] | None = None) -> str:
    """Render concise grouped Markdown tables while CSV and JSON retain full detail."""

    display_rows = ordered_report_rows(rows)
    lines = [
        "# Nanochat CAT benchmark", "",
        "Values are mean +/- sample standard deviation across independent seeds at one fixed hyperparameter setting. "
        "A one-seed standard deviation of zero provides no estimate of uncertainty. "
        "Every LR and active fraction is reported; no best-seed selection is performed.", "",
        "Cohorts match dataset fingerprint, model and evaluation settings, hardware, and final token budget. "
        "GPU rankings require at least two comparison points with at least two seeds and identical seed sets. "
        "SMOKE rows use CPU, an unverified device, or demo/synthetic data marked scientific_benchmark=false; "
        "they cannot establish competitive GPU results even when demo data runs on a GPU. "
        "PROFILED rows are diagnostic and excluded from rankings. "
        "RESUMED GPU rows are excluded from timing rankings because checkpoint counters omit lost work and restart downtime.", "",
        "Training time includes optimizer/CAT work and excludes validation. Elapsed time includes validation and startup as recorded by the runner. "
        "Time to target is the first recorded validation observation at or below the requested loss or at or above the requested accuracy; it is not interpolated. "
        "Target means use reached seeds only, and fastest-target labels require every seed to reach. "
        "Pareto marks use mean validation loss and training time and do not establish statistical significance.", "",
        QUALIFICATION_NOTE, "",
    ]
    if missing:
        lines += [f"**PARTIAL SWEEP: {len(missing)} planned runs are missing or incomplete. Rankings are disabled because selection may bias comparisons.**", ""]
    if not any(row["status"] == "GPU" and row["seed_count"] >= 2 for row in rows):
        lines += ["**No competitive GPU benchmark has been established by these runs.**", ""]
    lines += ["## Seed groups and uncertainty", "",
              "Each row is one fixed setting. Values are means and sample standard deviations across independent seeds. In this report, a_t means the realised cumulative exact active fraction. Requested a_t is shown separately.", ""]
    for family, family_rows in (("Baseline / benchmark", [row for row in display_rows if not is_cat_method(row.get("method"))]),
                                ("CAT treatments", [row for row in display_rows if is_cat_method(row.get("method"))])):
        if not family_rows:
            continue
        lines += [f"### {family}", "",
                  "| Treatment | a_t (realised) | Requested a_t | Seeds | Final accuracy | Wall time (s) | Time to target (s) | Realised FLOP proxy | FLOPs to target |",
                  "|---|---:|---:|---|---:|---:|---:|---:|---:|"]
        for row in family_rows:
            values = report_table_values(row)
            lines.append(
                f"| {values['label']} | {values['a_t']} | {values['requested_a_t']} | {values['seeds']} | "
                f"{values['accuracy']} | {values['wall']} | {values['target']} | "
                f"{values['realised_flops']} ({values['realised_flop_ratio']}) | {values['flops']} |"
            )
        lines.append("")
    comparisons = matched_accuracy_comparisons(rows)
    if comparisons:
        lines += [
            "## Observed matched-accuracy comparison", "",
            "Wall-time speedup is dense target time divided by method target time. FLOP cost is method target FLOPs divided by dense target FLOPs. This is descriptive evidence from the current seed set.", "",
        ]
        for family, family_comparisons in (("Baseline / benchmark", [item for item in comparisons if not is_cat_method(item.get("method"))]),
                                           ("CAT treatments", [item for item in comparisons if is_cat_method(item.get("method"))])):
            if not family_comparisons:
                continue
            lines += [f"### {family}", "",
                      "| Treatment | Time to target (s) | Wall-time speedup versus dense | FLOPs to target | FLOP cost relative to dense | Final accuracy |",
                      "|---|---:|---:|---:|---:|---:|"]
            for comparison in family_comparisons:
                lines.append(
                    f"| {comparison['label']} | {comparison['target_seconds']:.2f} | "
                    f"{comparison['wall_speedup']:.2f}x | {comparison['target_flops']:.0f} | "
                    f"{comparison['flop_ratio']:.2f}x | {format_number(comparison['final_accuracy'], 4)} |"
                )
            lines.append("")
    lines += [
        "## Mechanism audit", "",
        "Validation accuracy is top-1 next-token accuracy. Each row is a fixed-horizon run from random initialisation.", "",
        "Dense equivalent FLOPs are 6 * parameters * tokens. The CAT execution proxy is 4 * parameters * tokens plus 2 * parameters * tokens * observed active fraction. The proxy is not a hardware counter.", "",
        "Warmup crosses show recorded CAT endpoints only. Missing endpoints are not inferred.", "",
        "| Treatment | Horizon | a_t (realised) | Requested a_t | Realised FLOP proxy | FLOPs to target | Full-step fraction | Proxy / dense | AdamW beta1 / beta2 | CAT estimator | Estimator settings |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for item in mechanism_audit_values(rows):
        lines.append(
            f"| {item['label']} | {item['horizon']} | {item['a_t']} | {item['requested']} | "
            f"{item['realised_flops']} | {item['target_flops']} | {item['full_fraction']} | "
            f"{item['proxy_ratio']} | {item['momentum']} | {item['estimator']} | {item['settings']} |"
        )
    lines.append("")
    if research_audit:
        lines += [
            "## Research answers", "",
            "Diagnostic runs are evidence for the research questions. They are excluded from benchmark rankings.", "",
            "| Question | Status | Answer |",
            "|---|---|---|",
        ]
        for answer in research_audit["answers"]:
            lines.append(f"| {answer['question']} | {answer['status']} | {answer['answer']} |")
        lines += ["", "### Realised compute audit", "",
                  "| Treatment | a_t (realised) | Requested a_t | Ideal proxy / dense | Realised FLOP proxy | Realised proxy / dense | FLOPs to target |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for item in research_audit["flop_accounting"]:
            ideal = f"{item['ideal_flop_ratio']:.2f}x" if finite(item["ideal_flop_ratio"]) else "N/A"
            realised = f"{item['realised_flop_ratio']:.2f}x" if finite(item["realised_flop_ratio"]) else "N/A"
            lines.append(
                f"| {item['label']} | {format_number(item['realised_active_fraction'], 3) if finite(item['realised_active_fraction']) else 'N/A'} | "
                f"{format_number(item['requested_active_fraction'], 3) if finite(item['requested_active_fraction']) else 'N/A'} | {ideal} | "
                f"{format_number(item['realised_flops'], 0) if finite(item['realised_flops']) else 'N/A'} | {realised} | "
                f"{format_number(item['target_flops'], 0) if finite(item['target_flops']) else 'N/A'} |"
            )
        lines += [
            "",
            "Detailed optimiser, estimator, fraction, and selector comparisons are shown as grouped plots in results.html. "
            "The JSON retains the per-run diagnostic records and paired estimator deltas.",
            "",
        ]
    if reference_audit:
        lines += [
            "## Nanochat reference", "",
            "This isolated cohort uses the official nanochat-style Muon plus auxiliary AdamW recipe. "
            "CAT-Muon rows are compared with the dense reference and are excluded from the primary ranking.", "",
            f"Dense reference target accuracy: {reference_audit['target_accuracy']:.4f}.", "",
            "| Treatment | Realised a_t | Requested a_t | Seeds | Final accuracy | Wall time (s) | Realised FLOP proxy | Time to target (s) | FLOPs to target |",
            "|---|---:|---:|---|---:|---:|---:|---:|---:|",
        ]
        for row in ordered_report_rows(reference_rows or []):
            values = report_table_values(row)
            lines.append(
                f"| {values['label']} | {values['a_t']} | {values['requested_a_t']} | {values['seeds']} | "
                f"{values['accuracy']} | {values['wall']} | {values['realised_flops']} | "
                f"{values['target']} | {values['flops']} |"
            )
        lines += ["", "Sources: " + "; ".join(reference_audit["recipe"]["sources"]) + ".", ""]
    lines += ["Use a held-out test split after hyperparameter selection for final claims. "
              "The CSV and JSON retain the full metric and configuration detail. "
              "Each setting ID maps to its exact hyperparameters in CSV/JSON; LR values are configured base rates. "
              "Compiled dense runs have separate method labels; compare them explicitly with eager runs.", ""]
    return "\n".join(lines)


def write_reports(rows, out_dir, missing, runs=(), research_runs=(), reference_rows=(), reference_runs=(),
                  reference_target=None):
    if not rows:
        raise ValueError("No rows to report")
    if missing:
        rows = [{**row, "pareto": False, "fastest_target": False} for row in rows]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path, md_path, json_path = (out_dir / "results.csv", out_dir / "results.md", out_dir / "results.json")
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# Nanochat CAT benchmark", "",
             "Values are mean ± sample standard deviation across independent seeds at one fixed hyperparameter setting. "
             "A one-seed standard deviation of zero provides no estimate of uncertainty. "
             "Every LR and active fraction is reported; no best-seed selection is performed.", "",
             "Cohorts match dataset fingerprint, model and evaluation settings, hardware, and final token budget. "
             "GPU rankings require at least two comparison points with at least two seeds and identical seed sets. "
             "SMOKE rows use CPU, an unverified device, or demo/synthetic data marked scientific_benchmark=false; "
             "they cannot establish competitive GPU results even when demo data runs on a GPU. "
             "PROFILED rows are diagnostic and excluded from rankings. "
             "RESUMED GPU rows are excluded from timing rankings because checkpoint counters omit lost work and restart downtime.", "",
             "Training time includes optimizer/CAT work and excludes validation. Elapsed time includes validation and startup as recorded by the runner. "
             "Time to target is the first recorded validation observation at or below the requested loss or at or above the requested accuracy; it is not interpolated. "
             "Target means use reached seeds only, and fastest-target labels require every seed to reach. "
             "Pareto marks use mean validation loss and training time and do not establish statistical significance.", "",
             QUALIFICATION_NOTE, ""]
    if missing:
        lines += [f"**PARTIAL SWEEP: {len(missing)} planned runs are missing or incomplete. Rankings are disabled because selection may bias comparisons.**", ""]
    if not any(r["status"] == "GPU" and r["seed_count"] >= 2 for r in rows):
        lines += ["**No competitive GPU benchmark has been established by these runs.**", ""]
    comparisons = matched_accuracy_comparisons(rows)
    if comparisons:
        lines += [
            "## Observed matched-accuracy comparison", "",
            "Wall-time speedup is dense target time divided by method target time. FLOP cost is method target FLOPs divided by dense target FLOPs. This is descriptive evidence from the current seed set.", "",
            "| Method | Time to target (s) | Wall-time speedup versus dense | FLOPs to target | FLOP cost relative to dense | Final accuracy |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for comparison in comparisons:
            lines.append(
                f"| {comparison['label']} | {comparison['target_seconds']:.2f} | "
                f"{comparison['wall_speedup']:.2f}x | {comparison['target_flops']:.0f} | "
                f"{comparison['flop_ratio']:.2f}x | {format_number(comparison['final_accuracy'], 4)} |"
            )
        lines.append("")
    lines += ["| Cohort | Method | Setting | Status | Active | LR | Aux LR | Seeds | Tokens | Val loss | Val acc | Task acc | Train s | Wall s | Tokens/s | FLOP proxy | Peak GiB | Target s (hits) | Target FLOPs | Pareto | Fastest target |",
              "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    for r in rows:
        loss = f"{r['val_loss_mean']:.4f} ± {r['val_loss_std']:.4f}"
        timing = f"{r['training_seconds_mean']:.2f} ± {r['training_seconds_std']:.2f}"
        peak = None if r["peak_memory_bytes_mean"] is None else r["peak_memory_bytes_mean"] / 2**30
        val_accuracy = format_number(r.get("val_token_accuracy_mean"), 4)
        task_accuracy = format_number(r.get("task_accuracy_mean"), 4)
        wall = format_number(r.get("wall_seconds_mean"), 2)
        flops = format_number(r.get("execution_flops_proxy_mean"), 0)
        target = "—" if r["target_loss"] is None and r.get("target_accuracy") is None else f"{format_number(r['target_seconds_mean'], 2)} ({r['target_hits']}/{r['seed_count']})"
        target_flops = format_number(r.get("target_flops_mean"), 0)
        cells = [r["cohort"], r["method"], r["setting"], r["status"], str(r["active_fraction"]), f"{r['learning_rate']:.3g}",
                 "—" if r["aux_learning_rate"] is None else f"{r['aux_learning_rate']:.3g}",
                 r["seeds"], str(r["tokens"]), loss, val_accuracy, task_accuracy, timing, wall,
                 format_number(r["tokens_per_second_mean"], 1), flops, format_number(peak, 2), target, target_flops,
                 "yes" if r["pareto"] else "", "yes" if r["fastest_target"] else ""]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "Use a held-out test split after hyperparameter selection for final claims. "
              "The CSV also includes perplexity, elapsed-time and throughput dispersion. "
              "Each setting ID maps to its exact hyperparameters in CSV/JSON; LR values are configured base rates. "
              "Compiled dense runs have separate method labels; compare them explicitly with eager runs.", ""]
    research_audit = build_research_audit(rows, list(runs), list(research_runs)) if research_runs else None
    reference_audit = (
        build_reference_audit(list(reference_rows), list(reference_runs), reference_target)
        if reference_rows and reference_runs else None
    )
    lines = render_markdown_report(rows, missing, research_audit, reference_audit, list(reference_rows))
    md_path.write_text(lines, encoding="utf-8")
    payload = {"schema_version": 2, "rows": rows, "missing": missing,
               "qualification_note": QUALIFICATION_NOTE}
    if research_audit:
        payload["research_audit"] = research_audit
    if reference_audit:
        payload["reference_audit"] = reference_audit
    atomic_json(json_path, payload)
    write_html_report(rows, runs, out_dir, missing, research_runs,
                      reference_rows, reference_runs, reference_target)
    return csv_path, md_path, json_path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", required=True, type=Path)
    p.add_argument("--research-runs", type=Path,
                   help="Optional completed diagnostic-run directory kept outside benchmark rankings")
    p.add_argument("--reference-runs", type=Path,
                   help="Optional isolated nanochat reference and CAT-Muon runs")
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--target-loss", type=float)
    p.add_argument("--target-accuracy", type=float)
    p.add_argument("--allow-partial", action="store_true")
    args = p.parse_args(argv)
    if args.target_loss is not None and (not math.isfinite(args.target_loss) or args.target_loss < 0):
        p.error("--target-loss must be finite and nonnegative")
    if args.target_loss is not None and args.target_accuracy is not None:
        p.error("choose one target")
    if args.target_accuracy is not None and (not math.isfinite(args.target_accuracy)
                                              or not 0 <= args.target_accuracy <= 1):
        p.error("--target-accuracy must be finite and between zero and one")
    runs, missing = read_runs(args.runs, allow_partial=args.allow_partial)
    research_runs = []
    if args.research_runs is not None:
        research_runs, research_missing = read_runs(args.research_runs, allow_partial=args.allow_partial)
        if research_missing and not args.allow_partial:
            raise ValueError(f"{len(research_missing)} research runs are incomplete")
    reference_runs = []
    reference_missing = []
    reference_rows = []
    reference_target = None
    if args.reference_runs is not None:
        reference_runs, reference_missing = read_runs(
            args.reference_runs, allow_partial=args.allow_partial
        )
        if reference_missing and not args.allow_partial:
            raise ValueError(f"{len(reference_missing)} reference runs are incomplete")
        reference_target = reference_target_accuracy(reference_runs)
        reference_rows = aggregate_runs(
            reference_runs,
            target_accuracy=reference_target,
            allow_rankings=not reference_missing,
        )
        for row in reference_rows:
            if is_cat_method(row.get("method")):
                row["plot_label"] = f"CAT-Muon requested a_t={format_fraction_label(row_requested_active_fraction(row))}"
            else:
                row["plot_label"] = "Dense nanochat reference"
    rows = aggregate_runs(runs, target_loss=args.target_loss, target_accuracy=args.target_accuracy,
                          allow_rankings=not missing)
    for path in write_reports(rows, args.out_dir or args.runs / "report", missing, runs, research_runs,
                              reference_rows, reference_runs, reference_target):
        print(path)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, TypeError) as exc:
        print(f"summarize: {exc}", file=sys.stderr)
        raise SystemExit(1)
