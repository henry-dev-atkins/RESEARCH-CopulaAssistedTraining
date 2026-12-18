"""Create publication figures from completed CAT result records.

The script is deliberately a reader.  It never opens snapshots, changes result
files, or invents a value for a missing measurement.  The audit file is the
traceability record for every emitted figure and every omitted comparison.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import tomllib


EXCLUDED = {"cifar", "bert", "glue", "federated", "quantum", "kd"}
VISION = {"mnist_linear", "fashion_linear", "fashion_mlp", "mnist_mlp", "mnist_convnet", "fashion_convnet"}
LANGUAGE = {"transformer_wikitext2", "moe_wikitext2"}
COLOURS = {
    "baseline_torch": "#222222",
    "baseline_cpp": "#6b7280",
    "baseline": "#222222",
    "zero": "#c44e52",
    "lre": "#2f6f9f",
    "history": "#4c956c",
    "student": "#8c5a9e",
    "vine": "#c77c2e",
    "other": "#2f7f7f",
}


def finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def quality_display(value: float, key: str) -> float:
    return float(value) * 100.0 if "accuracy" in key else float(value)


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle, parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)))


def get_path(value: Any, *keys: str) -> Any:
    current = value
    for key in keys:
        if not isinstance(current, Mapping):
            return None
        current = current.get(key)
    return current


def clean_identity(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: clean_identity(v) for k, v in value.items() if k != "seed"}
    if isinstance(value, list):
        return [clean_identity(v) for v in value]
    if isinstance(value, str):
        return re.sub(r"(?i)(seed)[_-]?\d+", r"\1*", value)
    return value


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(clean_identity(value), sort_keys=True).encode()).hexdigest()


def excluded(name: str) -> bool:
    lowered = name.lower()
    return any(token in lowered for token in EXCLUDED)


@dataclass
class Run:
    path: Path
    protocol: str
    seed: int
    config: Mapping[str, Any]
    summary: Mapping[str, Any]
    steps: list[Mapping[str, Any]]
    metrics: list[Mapping[str, Any]]
    source_config: str

    @property
    def label(self) -> str:
        control = get_path(self.config, "control", "kind") or ("CAT" if self.cat.get("enabled") else "condition")
        cat = get_path(self.config, "CAT", "estimator", "name") or get_path(self.config, "cat", "estimator", "name")
        distribution = get_path(self.config, "CAT", "distribution", "name") or get_path(self.config, "cat", "distribution", "name")
        ratio = get_path(self.config, "CAT", "requested_active_ratio")
        parts = []
        if control != "baseline_torch":
            parts.append(str(control))
        else:
            parts.append("baseline")
        if cat:
            parts.append(str(cat))
        if distribution and str(distribution) not in parts:
            parts.append(str(distribution))
        if finite(self.cat.get("active_ratio")):
            parts.append(f"{float(self.cat['active_ratio']) * 100:g}%")
        selector = self.cat.get("selector", {})
        if isinstance(selector, Mapping) and selector.get("name") and selector.get("name") != "random_sparse_architectural":
            parts.append(str(selector["name"]))
        estimator = self.cat.get("estimator", {})
        if isinstance(estimator, Mapping):
            lowrank = estimator.get("lowrank", {})
            if isinstance(lowrank, Mapping) and finite(lowrank.get("r_max")):
                parts.append(f"r={float(lowrank['r_max']):g}")
        if ratio is not None and finite(ratio) and not finite(self.cat.get("active_ratio")):
            parts.append(f"A_t={float(ratio) * 100:g}%")
        condition_path = Path(self.source_config.replace("\\", "/"))
        condition_tag = condition_path.parent.parent.name if condition_path.parent.name.startswith("seed") else condition_path.parent.name
        if condition_tag and condition_tag not in parts:
            parts.append(f"[{condition_tag}]")
        return " ".join(parts)

    @property
    def colour(self) -> str:
        label = self.label.lower()
        for key, colour in COLOURS.items():
            if key in label:
                return colour
        return COLOURS["other"]

    @property
    def cat(self) -> Mapping[str, Any]:
        value = self.config.get("CAT", self.config.get("cat", {}))
        return value if isinstance(value, Mapping) else {}

    @property
    def active_ratio(self) -> float | None:
        value = self.cat.get("active_ratio")
        return float(value) if finite(value) else None

    @property
    def estimator_name(self) -> str:
        value = self.cat.get("estimator", {})
        return str(value.get("name", "")) if isinstance(value, Mapping) else str(value or "")

    def checkpoints(self) -> list[dict[str, float]]:
        rows = [row for row in self.metrics if row.get("row_type") == "checkpoint"]
        output = []
        for row in rows:
            step = row.get("completed_global_step")
            quality_keys = ("checkpoint_validation_accuracy", "validation_accuracy", "checkpoint_test_accuracy", "test_accuracy", "checkpoint_validation_perplexity", "validation_perplexity", "checkpoint_validation_auc", "validation_auc", "auc")
            quality_key = next((key for key in quality_keys if key in row), "")
            quality = row.get(quality_key)
            flops = first_value(row, "cumulative_training_flops_at_checkpoint", "cumulative_flops", "training_flops")
            gpu = first_value(row, "cumulative_training_gpu_time_ms_at_checkpoint", "cumulative_gpu_time_ms")
            wall = first_value(row, "cumulative_training_wall_time_seconds_at_checkpoint", "cumulative_wall_time_seconds")
            checkpoint_id = str(row.get("checkpoint_id", ""))
            epoch_match = re.search(r"epoch[_-](\d+)", checkpoint_id)
            epoch = float(epoch_match.group(1)) if epoch_match else float(step) + 1 if finite(step) else float("nan")
            if finite(step) and finite(quality):
                output.append({"step": float(step) + 1, "epoch": epoch, "quality": quality_display(float(quality), quality_key), "flops": float(flops) / (1e12 if self.protocol in LANGUAGE else 1e9) if finite(flops) else float("nan"), "gpu": float(gpu) / 1000 if finite(gpu) else float("nan"), "wall": float(wall) if finite(wall) else float("nan")})
        return sorted(output, key=lambda item: item["step"])

    def final(self, metric: str) -> float | None:
        quality = self.summary.get("final_quality", {})
        aliases = {
            "quality": ("validation_accuracy", "test_accuracy", "validation_auc", "auc", "validation_perplexity"),
            "loss": ("validation_cross_entropy", "validation_bce", "validation_nll", "bce"),
        }
        keys = aliases.get(metric, (metric,))
        for key in keys:
            value = quality.get(key)
            if finite(value):
                return quality_display(float(value), key)
        for key in keys:
            value = self.summary.get(key)
            if finite(value):
                return quality_display(float(value), key)
        return None

    def resource(self, metric: str) -> float | None:
        paths = {
            "flops": ("flops", "training_flops"),
            "wall": ("training_wall_time_seconds",),
            "gpu": ("training_gpu_time_ms",),
            "memory": ("peak_cuda_allocated_bytes",),
            "traffic": ("final_quality", "embedding_total_traffic_bytes"),
            "throughput": ("final_quality", "embedding_effective_throughput_bytes_per_second"),
        }
        if metric in {"traffic", "throughput"}:
            value = get_path(self.summary, *paths[metric])
        else:
            value = get_path(self.summary, *paths[metric])
        if not finite(value):
            return None
        value = float(value)
        return {"flops": value / (1e12 if self.protocol in LANGUAGE else 1e9), "wall": value, "gpu": value / 1000, "memory": value / 2**30, "traffic": value / 1e9, "throughput": value / 1e9}[metric]


@dataclass
class Group:
    key: str
    runs: list[Run]
    warnings: list[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return len(self.runs) == 3 and sorted(run.seed for run in self.runs) == [0, 1, 2]

    @property
    def label(self) -> str:
        return self.runs[0].label


def first_value(row: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in row:
            return row[key]
    return None


def load_results(root: Path, audit: dict[str, Any]) -> list[Run]:
    runs: list[Run] = []
    seen_result_ids: set[tuple[str, str, str, int]] = set()
    result_root = root / "notebooks" if (root / "notebooks").is_dir() else root
    repository_root = root.parent
    if not (repository_root / "configs").is_dir() and (root.parent.parent / "configs").is_dir():
        repository_root = root.parent.parent
    for status_path in sorted(result_root.glob("use_cases/**/status.json")):
        directory = status_path.parent
        try:
            status = read_json(status_path)
            config = tomllib.loads((directory / "resolved.toml").read_text(encoding="utf-8"))
            provenance = read_json(directory / "provenance.json")
            summary_path = directory / "summary.json"
            if not summary_path.is_file():
                summary_path = directory / "diagnostic_summary.json"
            summary = read_json(summary_path)
            steps = read_jsonl(directory / "steps.jsonl") if (directory / "steps.jsonl").is_file() else []
            metrics = read_jsonl(directory / "metrics.jsonl") if (directory / "metrics.jsonl").is_file() else []
        except (OSError, ValueError, KeyError, tomllib.TOMLDecodeError) as exc:
            audit["omissions"].append({"path": str(directory), "reason": f"invalid_result:{exc}"})
            continue
        protocol = str(get_path(config, "use_case", "protocol_id") or directory.parent.name)
        if excluded(protocol) or excluded(str(provenance.get("source_config", ""))):
            audit["omissions"].append({"path": str(directory), "reason": "deferred_family"})
            continue
        if status.get("state") != "completed":
            audit["omissions"].append({"path": str(directory), "reason": "status_not_completed"})
            continue
        seed = provenance.get("seed", get_path(config, "experiment", "seed"))
        if not isinstance(seed, int):
            audit["omissions"].append({"path": str(directory), "reason": "missing_seed"})
            continue
        source_config = str(provenance.get("source_config", ""))
        source_path = repository_root / Path(source_config)
        if not source_config or not source_path.is_file():
            audit["omissions"].append({"path": str(directory), "reason": "source_config_missing", "source_config": source_config})
            continue
        result_id = (protocol, str(provenance.get("resolved_toml_sha256", "")), source_config, seed)
        if result_id in seen_result_ids:
            audit["omissions"].append({"path": str(directory), "reason": "duplicate_result_identity", "result_identity": list(result_id)})
            continue
        seen_result_ids.add(result_id)
        runs.append(Run(directory, protocol, seed, config, summary, steps, metrics, source_config))
    return runs


def read_jsonl(path: Path) -> list[Mapping[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, Mapping):
                    raise ValueError("JSONL row is not an object")
                rows.append(row)
    return rows


def group_runs(runs: Iterable[Run], audit: dict[str, Any]) -> dict[str, list[Group]]:
    by_protocol: dict[str, dict[str, list[Run]]] = {}
    for run in runs:
        source_role = re.sub(r"(?i)seed\d+", "seed*", run.source_config.replace("\\", "/"))
        identity = {"resolved_config": clean_identity(run.config), "source_role": source_role}
        by_protocol.setdefault(run.protocol, {}).setdefault(digest(identity), []).append(run)
    result: dict[str, list[Group]] = {}
    for protocol, buckets in by_protocol.items():
        groups = []
        for key, members in sorted(buckets.items()):
            seed_map: dict[int, list[Run]] = {}
            for run in members:
                seed_map.setdefault(run.seed, []).append(run)
            warnings = []
            if len(members) > 3 or len(seed_map) > 3:
                warning = {"code": "GROUP_GT3", "protocol": protocol, "group": key, "seeds": sorted(seed_map), "paths": [str(run.path) for run in members]}
                audit["warnings"].append(warning)
                warnings.append("GROUP_GT3")
            if any(len(value) > 1 for value in seed_map.values()):
                audit["warnings"].append({"code": "DUPLICATE_SEED", "protocol": protocol, "group": key, "seeds": sorted(seed_map)})
                warnings.append("DUPLICATE_SEED")
            group = Group(key, sorted(members, key=lambda run: (run.seed, str(run.path))), warnings)
            groups.append(group)
        result[protocol] = groups
    return result


def valid_groups(groups: Sequence[Group], audit: dict[str, Any], protocol: str) -> list[Group]:
    valid = []
    for group in groups:
        if not group.valid:
            audit["omissions"].append({"protocol": protocol, "group": group.key, "reason": "incomplete_or_invalid_seed_group", "seeds": [run.seed for run in group.runs]})
            continue
        valid.append(group)
    return valid


def principal_groups(groups: Sequence[Group], protocol: str) -> list[Group]:
    """Select the finite primary comparison from a protocol's authored groups.

    The result is intentionally small.  Other valid groups remain in the audit
    and are available to the named ablation figures when a dedicated builder is
    added, but are never silently mixed into the primary quality comparison.
    """
    target = target_ratio(protocol)
    by_role: dict[str, tuple[int, Group]] = {}
    for group in groups:
        run = group.runs[0]
        control = str(get_path(run.config, "control", "kind") or "")
        ratio = run.active_ratio
        source = run.source_config.lower()
        score = 0
        role = "other"
        if control == "baseline_torch":
            role, score = "baseline_torch", 100
        elif control in {"baseline_cpp", "native_reference_condition"}:
            role, score = "baseline_cpp", 95
        elif run.cat.get("enabled") is True and ratio is not None and math.isclose(ratio, 1.0):
            role, score = "all_active", 90
        elif run.cat.get("enabled") is True and ratio is not None and math.isclose(ratio, target):
            estimator = run.estimator_name.lower()
            if "zero" in estimator or "zero" in source:
                role, score = "zero", 88
            elif "lowrank" in estimator or "lre" in source:
                role, score = "lre", 87
            else:
                role, score = "cat", 80
        if "gradient_cpp" in source or "cpp_kernel" in source:
            score += 5
        if "gradient" in source:
            score += 2
        current = by_role.get(role)
        if current is None or score > current[0]:
            by_role[role] = (score, group)
    order = ["baseline_torch", "baseline_cpp", "all_active", "lre", "zero", "cat"]
    return [by_role[key][1] for key in order if key in by_role]


def target_ratio(protocol: str) -> float:
    if protocol == "transformer_wikitext2":
        return 0.01
    if protocol in {"moe_wikitext2", "movielens_dlrm"}:
        return 0.5 if protocol == "moe_wikitext2" else 0.25
    return 0.5 if protocol.endswith("mlp") or protocol.endswith("convnet") else 0.1


def stats(values: Sequence[float]) -> tuple[float, float] | None:
    values = [float(value) for value in values if finite(value)]
    if len(values) != 3:
        return None
    return float(np.mean(values)), float(np.std(values, ddof=1))


def configure_mpl() -> str:
    try:
        font = fm.findfont("Times New Roman", fallback_to_default=False)
    except ValueError as exc:
        raise RuntimeError("Times New Roman is required for publication PDFs") from exc
    if "times" not in Path(font).stem.lower():
        raise RuntimeError(f"Times New Roman did not resolve to a Times font: {font}")
    matplotlib.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7, "axes.linewidth": 0.6, "figure.dpi": 150})
    return font


def method_style(label: str, index: int) -> dict[str, Any]:
    lower = label.lower()
    colour = next((colour for key, colour in COLOURS.items() if key in lower), COLOURS["other"])
    return {"colour": colour, "marker": ("o", "s", "D", "^", "v", "P", "X")[index % 7], "linestyle": "-"}


def figure(path: Path, title: str, panels: Sequence[tuple[str, str, str]], groups: Sequence[Group], audit: dict[str, Any]) -> bool:
    if len(groups) < 2:
        audit["omissions"].append({"path": str(path), "reason": "comparison_requires_at_least_two_groups", "groups": len(groups)})
        return False
    columns = 3 if len(panels) > 4 else 2
    rows = math.ceil(len(panels) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(6.75, 2.25 * rows + 0.65))
    axes = list(np.atleast_1d(axes).flat)
    handles: dict[str, Any] = {}
    plotted = 0
    for axis, (kind, xlabel, ylabel) in zip(axes, panels):
        axis.set_title(kind, loc="left", fontsize=9, fontweight="normal")
        panel_plotted = 0
        for index, group in enumerate(groups):
            series = [series_for(run, kind) for run in group.runs]
            series = [item for item in series if item is not None]
            style = method_style(group.label, index)
            if kind.startswith("trajectory") and series:
                common = common_trajectory(series)
                if common is not None:
                    x, y = common
                    mean = np.mean(y, axis=0)
                    sd = np.std(y, axis=0, ddof=1)
                    line, = axis.plot(x, mean, color=style["colour"], lw=1.35, label=group.label, marker=style["marker"], markevery=max(1, len(x)//8), ms=3)
                    axis.fill_between(x, mean - sd, mean + sd, color=style["colour"], alpha=0.16, linewidth=0)
                    handles[group.label] = line
                    plotted += 1
                    panel_plotted += 1
            elif kind.startswith("point"):
                values = [run_value(run, kind) for run in group.runs]
                result = stats([value for value in values if value is not None])
                if result is not None:
                    mean, sd = result
                    x = index + 1
                    line = axis.errorbar(x, mean, yerr=sd, fmt=style["marker"], color=style["colour"], capsize=2.5, ms=4, label=group.label)
                    for seed_value in values:
                        if seed_value is not None:
                            axis.scatter(x, seed_value, color=style["colour"], s=9, alpha=0.45, zorder=2)
                    handles[group.label] = line
                    plotted += 1
                    panel_plotted += 1
        if panel_plotted == 0:
            axis.text(0.5, 0.5, "Unavailable\nno complete recorded metric", transform=axis.transAxes, ha="center", va="center", fontsize=8, color="#6b7280")
        axis.set_xlabel(xlabel)
        axis.set_ylabel(ylabel)
        axis.grid(True, color="#d9dde2", linewidth=0.45, alpha=0.75)
        axis.spines[["top", "right"]].set_visible(False)
        if kind.startswith("point"):
            axis.set_xticks(range(1, len(groups) + 1), [group.label for group in groups], rotation=28, ha="right")
    for axis in axes[len(panels):]:
        axis.set_visible(False)
    if not plotted:
        plt.close(fig)
        return False
    fig.suptitle(title, fontsize=10, y=0.995)
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=min(4, len(handles)), frameon=False, bbox_to_anchor=(0.5, 0.005))
    fig.text(0.995, 0.005, "mean ± sample SD, n=3", ha="right", va="bottom", fontsize=6.5, color="#4b5563")
    fig.subplots_adjust(left=0.09, right=0.99, top=0.92, bottom=0.19 if columns == 3 else 0.24, wspace=0.32, hspace=0.42)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", metadata={"Creator": "CAT plot_results.py"})
    plt.close(fig)
    audit["figures"].append({"path": str(path), "title": title, "groups": [{"label": group.label, "seeds": [run.seed for run in group.runs], "paths": [str(run.path) for run in group.runs]} for group in groups], "panels": [{"kind": kind, "x": xlabel, "y": ylabel} for kind, xlabel, ylabel in panels], "plotted_values": plotted_values(groups, panels)})
    return True


def paired_difference(group: Group, reference: Group, kind: str) -> tuple[np.ndarray, np.ndarray] | None:
    pairs = []
    reference_by_seed = {run.seed: run for run in reference.runs}
    for run in group.runs:
        ref = reference_by_seed.get(run.seed)
        if ref is None:
            return None
        target = series_for(run, kind)
        baseline = series_for(ref, kind)
        if target is None or baseline is None:
            return None
        low = max(float(target[0][0]), float(baseline[0][0]))
        high = min(float(target[0][-1]), float(baseline[0][-1]))
        if high <= low:
            return None
        x = np.linspace(low, high, 200)
        pairs.append(np.interp(x, baseline[0], baseline[1]) - np.interp(x, target[0], target[1]))
    return x, np.vstack(pairs)


def savings_figure(path: Path, title: str, groups: Sequence[Group], audit: dict[str, Any]) -> bool:
    reference = next((group for group in groups if "baseline_cpp" in group.label), None)
    if reference is None:
        reference = next((group for group in groups if group.label == "baseline"), None)
    if reference is None:
        return figure(path, title, [("trajectory FLOPs", "completed updates", "cumulative cost")], groups, audit)
    flop_unit = "TFLOP" if groups[0].runs[0].protocol in LANGUAGE else "GFLOP"
    top = [("trajectory FLOPs", "completed updates", f"cumulative {flop_unit}"), ("trajectory wall time", "completed updates", "wall time (s)"), ("trajectory GPU time", "completed updates", "GPU time (s)")]
    bottom = [("trajectory FLOPs", "completed updates", f"saving versus reference ({flop_unit})"), ("trajectory wall time", "completed updates", "saving versus reference (s)"), ("trajectory GPU time", "completed updates", "saving versus reference (s)")]
    panels = top + bottom
    columns = 3
    fig, axes = plt.subplots(2, 3, figsize=(6.75, 4.95))
    axes = list(axes.flat)
    handles: dict[str, Any] = {}
    plotted_values_for_audit = []
    for index, (axis, panel) in enumerate(zip(axes, panels)):
        kind, xlabel, ylabel = panel
        savings = index >= 3
        panel_plotted = 0
        for series_index, group in enumerate(groups):
            style = method_style(group.label, series_index)
            if not savings:
                series = [series_for(run, kind) for run in group.runs]
                series = [item for item in series if item is not None]
                common = common_trajectory(series) if series else None
                if common is None:
                    continue
                x, y = common
                label = group.label
                mean = np.mean(y, axis=0)
                sd = np.std(y, axis=0, ddof=1)
            else:
                if group.key == reference.key:
                    continue
                paired = paired_difference(group, reference, kind)
                if paired is None:
                    continue
                x, y = paired
                label = group.label
                mean = np.mean(y, axis=0)
                sd = np.std(y, axis=0, ddof=1)
            line, = axis.plot(x, mean, color=style["colour"], lw=1.25, label=label)
            axis.fill_between(x, mean - sd, mean + sd, color=style["colour"], alpha=0.16, linewidth=0)
            handles[label] = line
            plotted_values_for_audit.append({"panel": ylabel, "label": label, "x": x.tolist(), "mean": mean.tolist(), "sample_sd": sd.tolist(), "n": 3})
            panel_plotted += 1
        if panel_plotted == 0:
            axis.text(0.5, 0.5, "Unavailable\nno matched recorded trajectory", transform=axis.transAxes, ha="center", va="center", fontsize=8, color="#6b7280")
        axis.set_title("savings versus reference" if savings else ylabel, loc="left", fontsize=8.5)
        axis.set_xlabel(xlabel)
        axis.set_ylabel(ylabel)
        axis.grid(True, color="#d9dde2", linewidth=0.45, alpha=0.75)
        axis.spines[["top", "right"]].set_visible(False)
    if not plotted_values_for_audit:
        plt.close(fig)
        return False
    fig.suptitle(title, fontsize=10, y=0.995)
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=min(4, len(handles)), frameon=False, bbox_to_anchor=(0.5, 0.005))
    fig.text(0.995, 0.005, "mean ± sample SD, n=3", ha="right", va="bottom", fontsize=6.5, color="#4b5563")
    fig.subplots_adjust(left=0.09, right=0.99, top=0.9, bottom=0.17, wspace=0.32, hspace=0.45)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", metadata={"Creator": "CAT plot_results.py"})
    plt.close(fig)
    audit["figures"].append({"path": str(path), "title": title, "reference": reference.label, "groups": [{"label": group.label, "seeds": [run.seed for run in group.runs], "paths": [str(run.path) for run in group.runs]} for group in groups], "panels": [{"kind": kind, "x": xlabel, "y": ylabel, "reduction": "paired reference minus condition" if index >= 3 else "mean and sample SD across seeds"} for index, (kind, xlabel, ylabel) in enumerate(panels)], "plotted_values": plotted_values_for_audit})
    return True


def quality_axis_label(groups: Sequence[Group]) -> str:
    for group in groups:
        quality = group.runs[0].summary.get("final_quality", {})
        if any(key in quality for key in ("validation_accuracy", "test_accuracy")):
            return "accuracy (%)"
        if any(key in quality for key in ("validation_perplexity", "perplexity")):
            return "perplexity"
        if any(key in quality for key in ("validation_auc", "auc")):
            return "AUC"
    return "recorded quality"


def lowrank_rank(run: Run) -> float | None:
    estimator = run.cat.get("estimator", {})
    if isinstance(estimator, Mapping):
        lowrank = estimator.get("lowrank", {})
        if isinstance(lowrank, Mapping) and finite(lowrank.get("r_max")):
            return float(lowrank["r_max"])
    match = re.search(r"(?:^|_)r(\d+)(?:_|$)", run.source_config.lower())
    return float(match.group(1)) if match else None


def estimator_time(run: Run) -> float | None:
    timing = run.summary.get("timing_diagnostics", {})
    estimator = timing.get("estimator", {}) if isinstance(timing, Mapping) else {}
    total = sum(float(estimator[key]) for key in ("estimate_gpu_ms_total", "observe_gpu_ms_total") if finite(estimator.get(key)))
    steps = run.summary.get("completed_training_steps")
    return total / float(steps) if total and finite(steps) and float(steps) > 0 else None


def sweep_figure(path: Path, title: str, groups: Sequence[Group], audit: dict[str, Any]) -> bool:
    cat_groups = [group for group in groups if group.runs[0].cat.get("enabled") is True]
    if not cat_groups:
        return False
    panels = [("budget", "requested budget (%)", "final quality"), ("budget_flops", "requested budget (%)", "GFLOP"), ("budget_activity", "requested budget (%)", "requested active ratio (%)"), ("selector", "selector", "final quality"), ("rank", "rank", "final quality"), ("rank_time", "rank", "estimator GPU time (ms/step)")]
    fig, axes = plt.subplots(2, 3, figsize=(6.75, 4.95))
    axes = list(axes.flat)
    plotted = []
    handles: dict[str, Any] = {}
    for axis, (kind, xlabel, ylabel) in zip(axes, panels):
        points = []
        protocol = cat_groups[0].runs[0].protocol
        target = target_ratio(protocol)
        if kind.startswith("budget"):
            panel_groups = [group for group in cat_groups if group.runs[0].estimator_name == "lowrank_diagonal" and (re.search(r"_lre_random_gradient_cpp/seed", group.runs[0].source_config.lower()) is not None or "cat_all_active_lre_random_gradient_cpp/seed" in group.runs[0].source_config.lower())]
        elif kind == "selector":
            panel_groups = [group for group in cat_groups if group.runs[0].estimator_name == "lowrank_diagonal" and group.runs[0].active_ratio is not None and math.isclose(group.runs[0].active_ratio, target) and re.search(r"_lre_(?:min_var|max_var|random)_gradient_cpp/seed", group.runs[0].source_config.lower()) is not None]
        else:
            panel_groups = [group for group in cat_groups if group.runs[0].estimator_name == "lowrank_diagonal" and lowrank_rank(group.runs[0]) is not None and re.search(r"_lre_r(?:4|8|16|32)_random_gradient_cpp/seed", group.runs[0].source_config.lower()) is not None]
        for group in panel_groups:
            run = group.runs[0]
            if kind.startswith("budget"):
                x = run.active_ratio
                if x is None and "cat_all_active" in run.source_config.lower():
                    x = 1.0
                if x is None:
                    continue
                x = x * 100
                if kind == "budget":
                    value_getter = lambda item: item.final("quality")
                elif kind == "budget_flops":
                    value_getter = lambda item: item.resource("flops")
                else:
                    value_getter = lambda item: item.active_ratio * 100 if item.active_ratio is not None else 100.0 if "cat_all_active" in item.source_config.lower() else None
            elif kind.startswith("selector"):
                selector = run.cat.get("selector", {})
                x = str(selector.get("name", "unknown")) if isinstance(selector, Mapping) else "unknown"
                value_getter = lambda item: item.final("quality")
            else:
                x = lowrank_rank(run)
                if x is None:
                    continue
                value_getter = lambda item: item.final("quality") if kind == "rank" else estimator_time(item)
            values = [value_getter(item) for item in group.runs]
            result = stats([value for value in values if value is not None])
            if result is not None:
                points.append((x, result, group))
        if len(points) < 2:
            audit["omissions"].append({"path": str(path), "reason": "ablation_panel_requires_at_least_two_groups", "panel": kind, "groups": len(points)})
            points = []
        if kind.startswith("budget") or kind.startswith("rank"):
            points.sort(key=lambda item: float(item[0]))
            for index, (x, result, group) in enumerate(points):
                style = method_style(group.label, index)
                line = axis.errorbar(x, result[0], yerr=result[1], fmt=style["marker"], color=style["colour"], capsize=2.5, ms=4, label=group.label)
                handles[group.label] = line
                for value in [run_value(run, "point final quality") if kind == "rank" else None for run in group.runs]:
                    if value is not None:
                        axis.scatter(x, value, color=style["colour"], s=9, alpha=0.45)
                plotted.append({"panel": kind, "label": group.label, "x": x, "mean": result[0], "sample_sd": result[1], "n": 3})
            if points:
                axis.set_xticks([point[0] for point in points])
        else:
            categories = [point[0] for point in points]
            for index, (x, result, group) in enumerate(points, start=1):
                style = method_style(group.label, index)
                line = axis.errorbar(index, result[0], yerr=result[1], fmt=style["marker"], color=style["colour"], capsize=2.5, ms=4, label=group.label)
                handles[group.label] = line
                plotted.append({"panel": kind, "label": group.label, "x": x, "mean": result[0], "sample_sd": result[1], "n": 3})
            axis.set_xticks(range(1, len(categories) + 1), categories, rotation=28, ha="right")
        if not points:
            axis.text(0.5, 0.5, "Unavailable\nno complete authored n=3 group", transform=axis.transAxes, ha="center", va="center", fontsize=8, color="#6b7280")
            axis.set_xticks([])
            plotted.append({"panel": kind, "status": "unavailable", "reason": "no complete authored n=3 group"})
        axis.set_title(ylabel, loc="left", fontsize=8.5)
        axis.set_xlabel(xlabel)
        axis.set_ylabel(ylabel)
        axis.grid(True, color="#d9dde2", linewidth=0.45, alpha=0.75)
        axis.spines[["top", "right"]].set_visible(False)
    if not plotted:
        plt.close(fig)
        return False
    fig.suptitle(title, fontsize=10, y=0.995)
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=min(4, len(handles)), frameon=False, bbox_to_anchor=(0.5, 0.005))
    fig.text(0.995, 0.005, "mean ± sample SD, n=3", ha="right", va="bottom", fontsize=6.5, color="#4b5563")
    fig.subplots_adjust(left=0.09, right=0.99, top=0.9, bottom=0.19, wspace=0.34, hspace=0.45)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", metadata={"Creator": "CAT plot_results.py"})
    plt.close(fig)
    audit["figures"].append({"path": str(path), "title": title, "groups": [{"label": group.label, "seeds": [run.seed for run in group.runs], "paths": [str(run.path) for run in group.runs]} for group in cat_groups], "panels": [{"kind": kind, "x": xlabel, "y": ylabel, "reduction": "mean and sample SD across seeds"} for kind, xlabel, ylabel in panels], "plotted_values": plotted})
    return True


def ablation_value(run: Run, kind: str) -> float | str | None:
    if kind == "active_set":
        if run.active_ratio is not None:
            return run.active_ratio
        if "cat_all_active" in run.source_config.lower():
            return 1.0
        return None
    if kind == "rank":
        return lowrank_rank(run)
    selector = run.cat.get("selector", {})
    return str(selector.get("name")) if isinstance(selector, Mapping) and selector.get("name") else None


def ablation_signature(run: Run, kind: str) -> tuple[Any, ...]:
    selector = run.cat.get("selector", {})
    selector_name = str(selector.get("name", "")) if isinstance(selector, Mapping) else ""
    distribution = run.cat.get("distribution", {})
    distribution_name = str(distribution.get("name", "")) if isinstance(distribution, Mapping) else ""
    optimizer = run.config.get("optimizer", {})
    optimizer_name = str(optimizer.get("name", "")) if isinstance(optimizer, Mapping) else ""
    return (run.estimator_name, None if kind == "selector" else selector_name,
            None if kind == "rank" else lowrank_rank(run), distribution_name,
            run.cat.get("warmup_steps"), optimizer_name,
            get_path(run.config, "training", "max_steps"),
            get_path(run.config, "optimizer", "max_steps"))


def dedicated_ablation_figure(path: Path, title: str, groups: Sequence[Group], kind: str, wanted: set[float | str], audit: dict[str, Any], protocol: str | None = None) -> bool:
    def authored_sweep(group: Group) -> bool:
        source = group.runs[0].source_config.replace("\\", "/").lower()
        if kind == "active_set":
            return "/paper-suite/" in source and ("_lre_random_gradient_cpp/" in source or "cat_all_active_lre_random_gradient_cpp/" in source)
        if kind == "rank":
            return "/paper-suite/" in source and re.search(r"_lre_r(?:4|8|16|32)_random_gradient_cpp/", source) is not None
        family = "linear_mnist" if protocol == "mnist_linear" else (protocol or "")
        if f"/diagnostics/hyperparameter_sweeps/{family}/max_var/" in source:
            return True
        return f"/paper-suite/{family}/" in source and any(token in source for token in ("_lre_min_var_gradient_cpp/", "_lre_max_var_gradient_cpp/", "_lre_random_sparse_architectural_gradient_cpp/", "_lre_r4_random_gradient_cpp/"))

    candidates = [group for group in groups if group.valid and authored_sweep(group)
                  and (kind != "selector" or (group.runs[0].active_ratio is not None and math.isclose(group.runs[0].active_ratio, 0.1)))
                  and ablation_value(group.runs[0], kind) in wanted]
    if not candidates:
        return False
    signatures: dict[tuple[str, str, float | None, str], list[Group]] = {}
    for group in candidates:
        signatures.setdefault(ablation_signature(group.runs[0], kind), []).append(group)
    signature, selected = max(signatures.items(), key=lambda item: (len({ablation_value(group.runs[0], kind) for group in item[1]}), str(item[0])))
    present = {ablation_value(group.runs[0], kind) for group in selected}
    if kind == "selector" and len(present) >= 2:
        wanted = present
    if present != wanted:
        audit["omissions"].append({"title": title, "reason": "incomplete_dedicated_ablation", "wanted": sorted(map(str, wanted)), "present": sorted(map(str, present)), "signature": list(signature)})
        return False
    selected = sorted(selected, key=lambda group: str(ablation_value(group.runs[0], kind)))
    fig, axes = plt.subplots(2, 2, figsize=(6.75, 4.25))
    plotted: list[dict[str, Any]] = []
    x_values = [ablation_value(group.runs[0], kind) for group in selected]
    labels = [str(value * 100).rstrip("0").rstrip(".") + "%" if kind == "active_set" and isinstance(value, float) else str(value) for value in x_values]
    quality = [stats([run.final("quality") for run in group.runs if run.final("quality") is not None]) for group in selected]
    flops = [stats([run.resource("flops") for run in group.runs if run.resource("flops") is not None]) for group in selected]
    pairs = [(q, f) for q, f in zip(quality, flops) if q is not None and f is not None]
    for axis, results, ylabel in ((axes[0, 0], quality, "final quality"), (axes[0, 1], flops, "total GFLOP")):
        means = [result[0] if result is not None else float("nan") for result in results]
        errors = [result[1] if result is not None else 0.0 for result in results]
        axis.errorbar(range(len(labels)), means, yerr=errors, fmt="o-", color=COLOURS["lre"], capsize=2.5)
        axis.set_xticks(range(len(labels)), labels)
        axis.set_ylabel(ylabel)
    axes[1, 0].errorbar([item[1][0] for item in pairs], [item[0][0] for item in pairs], xerr=[item[1][1] for item in pairs], yerr=[item[0][1] for item in pairs], fmt="o", color=COLOURS["lre"], capsize=2.5)
    axes[1, 0].set_xlabel("total GFLOP")
    axes[1, 0].set_ylabel("final quality")
    axes[1, 0].set_title("quality-cost Pareto view", loc="left", fontsize=9)
    axes[1, 1].axis("off")
    axes[1, 1].text(0.02, 0.95, f"Fixed conditions\n{signature[0]}\nselector={signature[1]}\nrank={signature[2]}\ndistribution={signature[3]}\nmean ± sample SD, n=3", va="top", fontsize=8)
    fig.suptitle(title, fontsize=10, y=0.995)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.9, bottom=0.18, wspace=0.32, hspace=0.42)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", metadata={"Creator": "CAT plot_results.py"})
    plt.close(fig)
    audit["figures"].append({"path": str(path), "title": title, "ablation": kind, "fixed_signature": list(signature), "groups": [{"label": group.label, "value": ablation_value(group.runs[0], kind), "seeds": [run.seed for run in group.runs], "paths": [str(run.path) for run in group.runs]} for group in selected], "panels": ["final quality", "total GFLOP", "quality-cost Pareto view"], "plotted_values": plotted})
    return True


SECTION_GROUPS = [
    ("data transfer", ("data_to_device",)),
    ("selection", ("select_active",)),
    ("forward + loss", ("forward", "loss")),
    ("exact + prepare", ("exact_values", "prepare_exact_values")),
    ("estimator", ("estimate_dormant", "observe_active")),
    ("optimiser", ("optimizer_state", "apply_update")),
]


def section_total(run: Run, unit: str) -> list[float] | None:
    rows = [row for row in run.steps if row.get("row_type") == "training_step"]
    if not rows:
        return None
    key = "section_flops" if unit == "flops" else "section_gpu_ms"
    values = []
    for _, sections in SECTION_GROUPS:
        values.append(sum(float(row.get(key, {}).get(section, 0.0)) for row in rows for section in sections if finite(row.get(key, {}).get(section, 0.0))))
    return [value / 1e9 if unit == "flops" else value / 1000 for value in values]


def overhead_figure(path: Path, title: str, groups: Sequence[Group], audit: dict[str, Any]) -> bool:
    if not groups:
        return False
    labels = [group.label for group in groups]
    fig, axes = plt.subplots(2, 3, figsize=(6.75, 4.95))
    axes = list(axes.flat)
    plotted = []
    palette = ["#9aa5b1", "#4c78a8", "#59a14f", "#f28e2b", "#b279a2", "#e15759"]

    for axis_index, (axis, unit, ylabel) in enumerate(zip(axes[:2], ("flops", "gpu"), ("cumulative GFLOP by section", "cumulative GPU time (s) by section"))):
        means = []
        sds = []
        for group in groups:
            values = [section_total(run, unit) for run in group.runs]
            values = [value for value in values if value is not None]
            if len(values) == 3:
                means.append(np.mean(values, axis=0))
                sds.append(np.std(values, axis=0, ddof=1))
            else:
                means.append(None)
                sds.append(None)
        x = np.arange(len(groups))
        bottom = np.zeros(len(groups))
        for section_index, (name, _) in enumerate(SECTION_GROUPS):
            heights = np.array([row[section_index] if row is not None else 0.0 for row in means])
            axis.bar(x, heights, bottom=bottom, color=palette[section_index], width=0.72, label=name)
            bottom += heights
        total_sd = np.array([float(np.sqrt(np.sum(sd**2))) if sd is not None else float("nan") for sd in sds])
        axis.errorbar(x, bottom, yerr=total_sd, fmt="none", ecolor="#222222", elinewidth=0.7, capsize=2)
        axis.set_xticks(x, labels, rotation=28, ha="right")
        axis.set_ylabel(ylabel)
        axis.set_title(ylabel, loc="left", fontsize=8.5)
        axis.grid(True, axis="y", color="#d9dde2", linewidth=0.45, alpha=0.75)
        axis.spines[["top", "right"]].set_visible(False)
        plotted.append({"panel": unit, "means": [row.tolist() if row is not None else None for row in means], "total_sample_sd": total_sd.tolist(), "sections": [name for name, _ in SECTION_GROUPS]})
    for axis, kind, ylabel in zip(axes[2:], ("quality", "estimator", "memory", "step"), ("final quality", "estimator GPU time (ms/step)", "peak CUDA memory (GiB)", "per-step cost")):
        x = np.arange(len(groups))
        if kind == "quality":
            points = [(stats([run.final("quality") for run in group.runs]), group) for group in groups]
            for index, (result, group) in enumerate(points):
                if result is None:
                    continue
                axis.errorbar(index, result[0], yerr=result[1], fmt="o", color=group.runs[0].colour, capsize=2.5)
                plotted.append({"panel": kind, "label": group.label, "mean": result[0], "sample_sd": result[1], "n": 3})
            axis.set_xticks(x, labels, rotation=28, ha="right")
        elif kind == "estimator":
            values = [estimator_time(run) for group in groups for run in group.runs]
            cursor = 0
            for index, group in enumerate(groups):
                group_values = [estimator_time(run) for run in group.runs]
                result = stats([value for value in group_values if value is not None])
                if result is not None:
                    axis.errorbar(index, result[0], yerr=result[1], fmt="o", color=group.runs[0].colour, capsize=2.5)
                    plotted.append({"panel": kind, "label": group.label, "mean": result[0], "sample_sd": result[1], "n": 3})
            axis.set_xticks(x, labels, rotation=28, ha="right")
        elif kind == "memory":
            for index, group in enumerate(groups):
                allocated = [run.resource("memory") for run in group.runs]
                reserved = [float(run.summary.get("peak_cuda_reserved_bytes")) / 2**30 if finite(run.summary.get("peak_cuda_reserved_bytes")) else None for run in group.runs]
                for offset, values, marker in [(-0.08, allocated, "o"), (0.08, reserved, "s")]:
                    result = stats([value for value in values if value is not None])
                    if result is not None:
                        axis.errorbar(index + offset, result[0], yerr=result[1], fmt=marker, color=group.runs[0].colour, capsize=2.5)
                        plotted.append({"panel": kind, "label": group.label, "memory_kind": "allocated" if marker == "o" else "reserved", "mean": result[0], "sample_sd": result[1], "n": 3})
            axis.set_xticks(x, labels, rotation=28, ha="right")
        else:
            for index, group in enumerate(groups):
                flops = [run.resource("flops") / max(float(run.summary.get("completed_training_steps", 1)), 1.0) if run.resource("flops") is not None else None for run in group.runs]
                gpu = [run.resource("gpu") / max(float(run.summary.get("completed_training_steps", 1)), 1.0) if run.resource("gpu") is not None else None for run in group.runs]
                for offset, values, marker in [(-0.08, flops, "o"), (0.08, gpu, "s")]:
                    result = stats([value for value in values if value is not None])
                    if result is not None:
                        axis.scatter(index + offset, result[0], marker=marker, color=group.runs[0].colour)
                        plotted.append({"panel": kind, "label": group.label, "cost_kind": "GFLOP/step" if marker == "o" else "GPU s/step", "mean": result[0], "sample_sd": result[1], "n": 3})
            axis.set_xticks(x, labels, rotation=28, ha="right")
        axis.set_title(ylabel, loc="left", fontsize=8.5)
        axis.set_xlabel("condition")
        axis.set_ylabel(ylabel)
        axis.grid(True, color="#d9dde2", linewidth=0.45, alpha=0.75)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=6, ncol=2, loc="upper left")
    fig.suptitle(title, fontsize=10, y=0.995)
    fig.text(0.995, 0.005, "mean ± sample SD, n=3; memory: ○ allocated, □ reserved", ha="right", va="bottom", fontsize=6.5, color="#4b5563")
    fig.subplots_adjust(left=0.09, right=0.99, top=0.9, bottom=0.19, wspace=0.34, hspace=0.45)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", metadata={"Creator": "CAT plot_results.py"})
    plt.close(fig)
    audit["figures"].append({"path": str(path), "title": title, "groups": [{"label": group.label, "seeds": [run.seed for run in group.runs], "paths": [str(run.path) for run in group.runs]} for group in groups], "panels": [{"kind": kind, "y": ylabel} for kind, ylabel in zip(("flops", "gpu", "quality", "estimator", "memory", "step"), ("cumulative GFLOP by section", "cumulative GPU time (s) by section", "final quality", "estimator GPU time (ms/step)", "peak CUDA memory (GiB)", "per-step cost"))], "plotted_values": plotted})
    return bool(plotted)


def movie_rows(run: Run) -> list[Mapping[str, Any]]:
    return sorted((row for row in run.metrics if row.get("row_type") == "checkpoint"), key=lambda row: float(row.get("completed_global_step", 0)))


def movie_series(run: Run, metric: str, x_metric: str) -> tuple[np.ndarray, np.ndarray] | None:
    rows = movie_rows(run)
    values = []
    for row in rows:
        x = row.get(x_metric)
        y = row.get(metric)
        if metric == "validation_bce":
            y = row.get("validation_bce")
        if finite(x) and finite(y):
            values.append((float(x), float(y)))
    if len(values) < 2:
        return None
    x, y = zip(*values)
    return np.asarray(x), np.asarray(y)


def movie_metric_figure(path: Path, groups: Sequence[Group], audit: dict[str, Any]) -> bool:
    metrics = [("auc", "AUC"), ("ndcg_at_10", "NDCG@10"), ("validation_bce", "BCE")]
    fig, axes = plt.subplots(2, 3, figsize=(6.75, 4.95))
    axes = list(axes.flat)
    plotted = []
    handles: dict[str, Any] = {}
    for row_index, x_metric in enumerate(("completed_global_step", "embedding_total_traffic_bytes")):
        for column, (metric, ylabel) in enumerate(metrics):
            axis = axes[row_index * 3 + column]
            for index, group in enumerate(groups):
                series = [movie_series(run, metric, x_metric) for run in group.runs]
                series = [item for item in series if item is not None]
                if len(series) != 3:
                    continue
                low = max(float(item[0][0]) for item in series)
                high = min(float(item[0][-1]) for item in series)
                if high <= low:
                    continue
                x = np.linspace(low, high, 120)
                y = np.vstack([np.interp(x, item[0], item[1]) for item in series])
                mean = np.mean(y, axis=0)
                sd = np.std(y, axis=0, ddof=1)
                if x_metric == "embedding_total_traffic_bytes":
                    x = x / 1e9
                style = method_style(group.label, index)
                line, = axis.plot(x, mean, color=style["colour"], lw=1.25, label=group.label)
                axis.fill_between(x, mean - sd, mean + sd, color=style["colour"], alpha=0.16, linewidth=0)
                handles[group.label] = line
                plotted.append({"row": row_index, "metric": metric, "label": group.label, "x": x.tolist(), "mean": mean.tolist(), "sample_sd": sd.tolist(), "n": 3})
            axis.set_title(ylabel, loc="left", fontsize=8.5)
            axis.set_xlabel("completed updates" if row_index == 0 else "traffic (GB)")
            axis.set_ylabel(ylabel)
            axis.grid(True, color="#d9dde2", linewidth=0.45, alpha=0.75)
            axis.spines[["top", "right"]].set_visible(False)
    if not plotted:
        plt.close(fig)
        fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.35))
        final_plotted = []
        for axis, (metric, ylabel) in zip(axes, metrics):
            for index, group in enumerate(groups, start=1):
                key = "validation_bce" if metric == "validation_bce" else metric
                values = [run.summary.get("final_quality", {}).get(key) for run in group.runs]
                result = stats([value for value in values if value is not None])
                if result is None:
                    continue
                colour = group.runs[0].colour
                axis.errorbar(index, result[0], yerr=result[1], fmt="o", color=colour, capsize=2.5)
                for value in values:
                    if finite(value):
                        axis.scatter(index, value, color=colour, s=9, alpha=0.45)
                final_plotted.append({"metric": metric, "label": group.label, "mean": result[0], "sample_sd": result[1], "n": 3})
            axis.set_title(ylabel, loc="left", fontsize=8.5)
            axis.set_xlabel("condition")
            axis.set_ylabel(ylabel)
            axis.set_xticks(range(1, len(groups) + 1), [group.label for group in groups], rotation=28, ha="right")
            axis.grid(True, color="#d9dde2", linewidth=0.45, alpha=0.75)
            axis.spines[["top", "right"]].set_visible(False)
        fig.suptitle("MovieLens: final recorded quality; trajectories unavailable", fontsize=10, y=1.02)
        fig.text(0.995, 0.005, "mean ± sample SD, n=3", ha="right", va="bottom", fontsize=6.5, color="#4b5563")
        fig.subplots_adjust(left=0.08, right=0.99, top=0.84, bottom=0.34, wspace=0.35)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, format="pdf", metadata={"Creator": "CAT plot_results.py"})
        plt.close(fig)
        audit["figures"].append({"path": str(path), "title": "MovieLens: final recorded quality; trajectories unavailable", "groups": [{"label": group.label, "seeds": [run.seed for run in group.runs], "paths": [str(run.path) for run in group.runs]} for group in groups], "panels": [{"metric": metric, "y": ylabel, "status": "final_only", "reason": "only one recorded checkpoint per seed"} for metric, ylabel in metrics], "plotted_values": final_plotted})
        return bool(final_plotted)
    fig.suptitle("MovieLens: quality at recorded progress and traffic", fontsize=10, y=0.995)
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=min(4, len(handles)), frameon=False, bbox_to_anchor=(0.5, 0.005))
    fig.text(0.995, 0.005, "mean ± sample SD, n=3", ha="right", va="bottom", fontsize=6.5, color="#4b5563")
    fig.subplots_adjust(left=0.09, right=0.99, top=0.9, bottom=0.18, wspace=0.34, hspace=0.45)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", metadata={"Creator": "CAT plot_results.py"})
    plt.close(fig)
    audit["figures"].append({"path": str(path), "title": "MovieLens: quality at recorded progress and traffic", "groups": [{"label": group.label, "seeds": [run.seed for run in group.runs], "paths": [str(run.path) for run in group.runs]} for group in groups], "panels": [{"row": row, "x": "completed updates" if row == 0 else "traffic (GB)", "metric": metric, "y": ylabel} for row in range(2) for metric, ylabel in metrics], "plotted_values": plotted})
    return True


MOVIE_COMPONENTS = (
    ("lookup read", "embedding_lookup_read_bytes"),
    ("update read", "embedding_update_read_bytes"),
    ("write", "embedding_write_bytes"),
    ("update stream", "embedding_update_stream_bytes"),
    ("index", "embedding_index_bytes"),
    ("metadata", "embedding_metadata_bytes"),
)


def movie_summary_value(run: Run, key: str) -> float | None:
    value = run.summary.get("final_quality", {}).get(key)
    return float(value) if finite(value) else None


def movie_resource_figure(path: Path, title: str, groups: Sequence[Group], audit: dict[str, Any], components: bool) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(6.75, 4.25))
    axes = list(axes.flat)
    plotted: list[dict[str, Any]] = []
    if components:
        axis = axes[0]
        labels = [group.label for group in groups]
        positions = np.arange(len(groups))
        bottoms = np.zeros(len(groups))
        component_handles = []
        component_colours = ("#2f6f9f", "#5b8eaa", "#7aa6a8", "#c77c2e", "#9b7653", "#8c8c8c")
        totals = []
        for group_index, group in enumerate(groups):
            means = []
            for component_index, (_, key) in enumerate(MOVIE_COMPONENTS):
                result = stats([movie_summary_value(run, key) for run in group.runs])
                mean = result[0] / 1e9 if result is not None else 0.0
                means.append(mean)
                bar = axis.bar(positions[group_index], mean, bottom=bottoms[group_index], color=component_colours[component_index], width=0.62, label=MOVIE_COMPONENTS[component_index][0] if group_index == 0 else "")
                if group_index == 0:
                    component_handles.append(bar[0])
                bottoms[group_index] += mean
            total = stats([movie_summary_value(run, "embedding_total_traffic_bytes") for run in group.runs])
            if total is not None:
                axis.errorbar(positions[group_index], total[0] / 1e9, yerr=total[1] / 1e9, fmt="none", ecolor="#222222", capsize=2, lw=0.8)
                totals.append({"label": group.label, "mean": total[0] / 1e9, "sample_sd": total[1] / 1e9, "n": 3})
        axis.legend(component_handles, [name for name, _ in MOVIE_COMPONENTS], frameon=False, fontsize=6, loc="upper left")
        plotted.append({"panel": "traffic_components", "unit": "GB", "series": totals})
        axis.set_title("Traffic components", loc="left", fontsize=8.5)
        axis.set_ylabel("explicit traffic (GB)")
        axis.set_xticks(positions, labels, rotation=28, ha="right")
    else:
        baseline = next((group for group in groups if group.runs[0].cat.get("enabled") is not True), None)
        axis = axes[0]
        for index, group in enumerate(groups):
            values = [movie_summary_value(run, "embedding_total_traffic_bytes") for run in group.runs]
            result = stats([value for value in values if value is not None])
            steps = [movie_summary_value(run, "completed_global_step") for run in group.runs]
            step = float(np.mean(steps)) if all(value is not None for value in steps) else float(index + 1)
            if result is None:
                continue
            style = method_style(group.label, index)
            axis.errorbar(step, result[0] / 1e9, yerr=result[1] / 1e9, fmt=style["marker"], color=style["colour"], capsize=2.5, ms=4, label=group.label)
            plotted.append({"panel": "traffic_at_final_checkpoint", "label": group.label, "x": step, "mean": result[0] / 1e9, "sample_sd": result[1] / 1e9, "n": 3, "status": "final_only"})
        axis.set_title("Traffic at final recorded checkpoint", loc="left", fontsize=8.5)
        axis.set_xlabel("completed updates")
        axis.set_ylabel("explicit traffic (GB)")
        axis.text(0.02, 0.97, "one checkpoint per seed", transform=axis.transAxes, va="top", fontsize=6.5, color="#6b7280")
    axes[0].grid(True, color="#d9dde2", linewidth=0.45, alpha=0.75)
    axes[0].spines[["top", "right"]].set_visible(False)

    if not components:
        axis = axes[1]
        baseline = next((group for group in groups if group.runs[0].cat.get("enabled") is not True), None)
        for index, group in enumerate(groups):
            if baseline is None or group.key == baseline.key:
                continue
            differences = []
            for seed in range(3):
                reference_value = movie_summary_value(baseline.runs[seed], "embedding_total_traffic_bytes")
                condition_value = movie_summary_value(group.runs[seed], "embedding_total_traffic_bytes")
                if reference_value is not None and condition_value is not None:
                    differences.append((reference_value - condition_value) / 1e9)
            result = stats(differences)
            if result is None:
                continue
            style = method_style(group.label, index)
            axis.errorbar(index, result[0], yerr=result[1], fmt=style["marker"], color=style["colour"], capsize=2.5, ms=4, label=group.label)
            plotted.append({"panel": "paired_traffic_savings", "label": group.label, "x": index, "mean": result[0], "sample_sd": result[1], "n": 3})
        axis.axhline(0, color="#555555", lw=0.7)
        axis.set_title("Traffic savings versus full update", loc="left", fontsize=8.5)
        axis.set_xlabel("condition")
        axis.set_ylabel("reference − condition (GB)")
        axis.set_xticks(range(len(groups)), [group.label for group in groups], rotation=28, ha="right")
        axis.grid(True, color="#d9dde2", linewidth=0.45, alpha=0.75)
        axis.spines[["top", "right"]].set_visible(False)
        axis = axes[2]
        budget_points = []
        for group in groups:
            ratio = group.runs[0].active_ratio
            x = 100.0 if ratio is None else ratio * 100.0
            result = stats([movie_summary_value(run, "embedding_total_traffic_bytes") / 1e9 for run in group.runs if movie_summary_value(run, "embedding_total_traffic_bytes") is not None])
            if result is not None:
                budget_points.append((x, result, group))
        for index, (x, result, group) in enumerate(sorted(budget_points, key=lambda item: item[0])):
            style = method_style(group.label, index)
            axis.errorbar(x, result[0], yerr=result[1], fmt=style["marker"], color=style["colour"], capsize=2.5, ms=4, label=group.label)
            plotted.append({"panel": "budget_to_traffic", "label": group.label, "x": x, "mean": result[0], "sample_sd": result[1], "n": 3})
        axis.set_title("Requested budget and traffic", loc="left", fontsize=8.5)
        axis.set_xlabel("requested activity (%)")
        axis.set_ylabel("explicit traffic (GB)")
        axis.grid(True, color="#d9dde2", linewidth=0.45, alpha=0.75)
        axis.spines[["top", "right"]].set_visible(False)
        axis = axes[3]
        for index, group in enumerate(groups):
            traffic = stats([movie_summary_value(run, "embedding_total_traffic_bytes") / 1e9 for run in group.runs])
            auc = stats([run.final("quality") for run in group.runs])
            if traffic is None or auc is None:
                continue
            style = method_style(group.label, index)
            axis.errorbar(traffic[0], auc[0], xerr=traffic[1], yerr=auc[1], fmt=style["marker"], color=style["colour"], capsize=2.5, ms=4, label=group.label)
            for run in group.runs:
                axis.scatter(movie_summary_value(run, "embedding_total_traffic_bytes") / 1e9, run.final("quality"), color=style["colour"], s=8, alpha=0.4)
            plotted.append({"panel": "traffic_to_auc", "label": group.label, "x_mean": traffic[0], "x_sample_sd": traffic[1], "y_mean": auc[0], "y_sample_sd": auc[1], "n": 3})
        axis.set_title("Final traffic and AUC", loc="left", fontsize=8.5)
        axis.set_xlabel("explicit traffic (GB)")
        axis.set_ylabel("final AUC")
        axis.grid(True, color="#d9dde2", linewidth=0.45, alpha=0.75)
        axis.spines[["top", "right"]].set_visible(False)
    else:
        axis = axes[1]
        for index, group in enumerate(groups):
            result = stats([run.resource("throughput") for run in group.runs])
            if result is not None:
                style = method_style(group.label, index)
                axis.errorbar(index, result[0], yerr=result[1], fmt=style["marker"], color=style["colour"], capsize=2.5, ms=4, label=group.label)
                plotted.append({"panel": "throughput", "label": group.label, "mean": result[0], "sample_sd": result[1], "n": 3})
        axis.set_title("Effective throughput", loc="left", fontsize=8.5)
        axis.set_xlabel("condition")
        axis.set_ylabel("GB/s")
        axis.set_xticks(range(len(groups)), [group.label for group in groups], rotation=28, ha="right")
        axis.grid(True, color="#d9dde2", linewidth=0.45, alpha=0.75)
        axis.spines[["top", "right"]].set_visible(False)
        axis = axes[2]
        for index, group in enumerate(groups):
            q95 = stats([movie_summary_value(run, "embedding_q95_effective_throughput_bytes_per_second") / 1e9 for run in group.runs])
            peak = stats([movie_summary_value(run, "embedding_peak_effective_throughput_bytes_per_second") / 1e9 for run in group.runs])
            if q95 is not None:
                axis.errorbar(index - 0.12, q95[0], yerr=q95[1], fmt="o", color="#2f6f9f", capsize=2, ms=3.5, label="q95" if index == 0 else "")
            if peak is not None:
                axis.errorbar(index + 0.12, peak[0], yerr=peak[1], fmt="s", color="#c77c2e", capsize=2, ms=3.5, label="peak" if index == 0 else "")
            if q95 is not None or peak is not None:
                plotted.append({"panel": "q95_peak_throughput", "label": group.label, "q95": q95, "peak": peak, "n": 3})
        axis.set_title("Throughput distribution summaries", loc="left", fontsize=8.5)
        axis.set_xlabel("condition")
        axis.set_ylabel("GB/s")
        axis.set_xticks(range(len(groups)), [group.label for group in groups], rotation=28, ha="right")
        axis.legend(frameon=False, fontsize=6)
        axis.grid(True, color="#d9dde2", linewidth=0.45, alpha=0.75)
        axis.spines[["top", "right"]].set_visible(False)
        axis = axes[3]
        for index, group in enumerate(groups):
            ratio = group.runs[0].active_ratio
            x = 100.0 if ratio is None else ratio * 100.0
            functional = stats([movie_summary_value(run, "trajectory_functional_a_t") * 100 for run in group.runs])
            candidate = stats([movie_summary_value(run, "trajectory_actual_candidate_a_t") * 100 for run in group.runs])
            if functional is not None:
                axis.errorbar(x - 0.8, functional[0], yerr=functional[1], fmt="o", color="#2f6f9f", capsize=2, ms=3.5, label="functional" if index == 0 else "")
            if candidate is not None:
                axis.errorbar(x + 0.8, candidate[0], yerr=candidate[1], fmt="s", color="#c77c2e", capsize=2, ms=3.5, label="candidate" if index == 0 else "")
            plotted.append({"panel": "budget_to_activity", "label": group.label, "x": x, "functional": functional, "candidate": candidate, "n": 3})
        axis.set_title("Requested and realised activity", loc="left", fontsize=8.5)
        axis.set_xlabel("requested activity (%)")
        axis.set_ylabel("activity (%)")
        axis.legend(frameon=False, fontsize=6)
        axis.grid(True, color="#d9dde2", linewidth=0.45, alpha=0.75)
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title, fontsize=10, y=0.995)
    fig.text(0.995, 0.005, "mean ± sample SD, n=3", ha="right", va="bottom", fontsize=6.5, color="#4b5563")
    fig.subplots_adjust(left=0.09, right=0.99, top=0.91, bottom=0.22, wspace=0.34, hspace=0.48)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", metadata={"Creator": "CAT plot_results.py"})
    plt.close(fig)
    audit["figures"].append({"path": str(path), "title": title, "groups": [{"label": group.label, "seeds": [run.seed for run in group.runs], "paths": [str(run.path) for run in group.runs]} for group in groups], "panels": [{"kind": "traffic_components" if components else "traffic_savings_quality", "status": "recorded_final_or_checkpoint"} for _ in range(4)], "plotted_values": plotted})


def plotted_values(groups: Sequence[Group], panels: Sequence[tuple[str, str, str]]) -> list[dict[str, Any]]:
    values = []
    for kind, xlabel, ylabel in panels:
        panel: dict[str, Any] = {"kind": kind, "x": xlabel, "y": ylabel, "series": []}
        for group in groups:
            if kind.startswith("trajectory"):
                series = [series_for(run, kind) for run in group.runs]
                series = [item for item in series if item is not None]
                common = common_trajectory(series) if series else None
                if common is not None:
                    x, y = common
                    panel["series"].append({"label": group.label, "x": x.tolist(), "mean": np.mean(y, axis=0).tolist(), "sample_sd": np.std(y, axis=0, ddof=1).tolist(), "n": len(series)})
            else:
                seed_values = [run_value(run, kind) for run in group.runs]
                result = stats([value for value in seed_values if value is not None])
                if result is not None:
                    panel["series"].append({"label": group.label, "seed_values": seed_values, "mean": result[0], "sample_sd": result[1], "n": 3})
        values.append(panel)
    return values


def common_trajectory(series: Sequence[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray] | None:
    if len(series) != 3:
        return None
    cleaned = []
    for x_values, y_values in series:
        order = np.argsort(x_values)
        x_sorted = x_values[order]
        y_sorted = y_values[order]
        unique, indices = np.unique(x_sorted, return_index=True)
        cleaned.append((unique, y_sorted[indices]))
    series = cleaned
    low = max(float(x[0][0]) for x in series)
    high = min(float(x[0][-1]) for x in series)
    if not finite(low) or not finite(high) or high <= low:
        return None
    x = np.linspace(low, high, 200)
    y = np.vstack([np.interp(x, item[0], item[1]) for item in series])
    return x, y


def series_for(run: Run, kind: str) -> tuple[np.ndarray, np.ndarray] | None:
    rows = run.checkpoints()
    if len(rows) < 2:
        return None
    metric = {"trajectory quality vs epoch": ("epoch", "quality"), "trajectory quality vs GFLOP": ("flops", "quality"), "trajectory quality vs TFLOP": ("flops", "quality"), "trajectory quality vs wall time": ("wall", "quality"), "trajectory quality vs GPU time": ("gpu", "quality"), "trajectory FLOPs": ("step", "flops"), "trajectory wall time": ("step", "wall"), "trajectory GPU time": ("step", "gpu"), "trajectory traffic": ("step", "traffic")}.get(kind)
    if metric is None:
        return None
    xkey, ykey = metric
    x = np.array([row[xkey] for row in rows], dtype=float)
    if ykey == "traffic":
        traffic = [first_value(row, "embedding_total_traffic_bytes") for row in run.metrics if row.get("row_type") == "checkpoint"]
        if len(traffic) != len(rows):
            return None
        y = np.array([float(value) / 1e9 if finite(value) else float("nan") for value in traffic], dtype=float)
    else:
        y = np.array([row[ykey] for row in rows], dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 2:
        return None
    return x[mask], y[mask]


def run_value(run: Run, kind: str) -> float | None:
    mapping = {"point final quality": "quality", "point final loss": "loss", "point total GFLOP": "flops", "point total TFLOP": "flops", "point wall seconds": "wall", "point GPU seconds": "gpu", "point peak memory": "memory", "point traffic GB": "traffic", "point throughput GB/s": "throughput"}
    if kind in mapping:
        return run.final(mapping[kind]) if mapping[kind] in {"quality", "loss"} else run.resource(mapping[kind])
    if kind == "point active ratio":
        return run.active_ratio
    return None


def write_pdf_checks(output: Path, audit: dict[str, Any]) -> None:
    for path in sorted(output.rglob("*.pdf")):
        payload = path.read_bytes()
        checks = {"exists": True, "pdf_header": payload.startswith(b"%PDF"), "has_image_object": b"/Subtype /Image" in payload, "has_type3_font": b"/Type3" in payload, "bytes": len(payload)}
        audit["pdf_checks"][str(path)] = checks
        if not checks["pdf_header"] or checks["has_image_object"] or checks["has_type3_font"]:
            raise RuntimeError(f"PDF verification failed for {path}")


def build_figures(groups: Mapping[str, Sequence[Group]], output: Path, audit: dict[str, Any]) -> None:
    for protocol, category in [(name, "01_neural_compute") for name in sorted(VISION)] + [(name, "02_language_models") for name in sorted(LANGUAGE)]:
        all_valid = valid_groups(groups.get(protocol, []), audit, protocol)
        selected = principal_groups(all_valid, protocol)
        if not selected:
            continue
        folder = output / category / protocol
        quality_label = quality_axis_label(selected)
        figure(folder / "01_quality_at_equal_cost.pdf", f"{protocol}: quality and recorded cost", [("trajectory quality vs epoch", "epoch", quality_label), ("trajectory quality vs GFLOP", "GFLOP", quality_label), ("trajectory quality vs wall time", "wall time (s)", quality_label), ("trajectory quality vs GPU time", "GPU time (s)", quality_label)], selected, audit)
        savings_figure(folder / "02_cumulative_expenditure_and_savings.pdf", f"{protocol}: cumulative expenditure and savings", selected, audit)
        if not sweep_figure(folder / "03_budget_selector_rank_tradeoffs.pdf", f"{protocol}: budget, selector, and rank trade-offs", all_valid, audit):
            figure(folder / "03_budget_selector_rank_tradeoffs.pdf", f"{protocol}: condition trade-offs", [("point final quality", "condition", quality_label), ("point final loss", "condition", "validation loss"), ("point active ratio", "condition", "requested active ratio"), ("point total GFLOP", "condition", "GFLOP"), ("point wall seconds", "condition", "wall time (s)"), ("point GPU seconds", "condition", "GPU time (s)")], selected, audit)
        if not overhead_figure(folder / "04_implementation_and_overhead.pdf", f"{protocol}: implementation and overhead", selected, audit):
            figure(folder / "04_implementation_and_overhead.pdf", f"{protocol}: implementation and overhead", [("point total GFLOP", "condition", "GFLOP"), ("point GPU seconds", "condition", "GPU time (s)"), ("point peak memory", "condition", "allocated memory (GiB)"), ("point final quality", "condition", quality_label), ("point final loss", "condition", "validation loss"), ("point active ratio", "condition", "requested active ratio")], selected, audit)
        if protocol.endswith("convnet"):
            figure(folder / "05_closure_graph_omission.pdf", f"{protocol}: closure comparison", [("trajectory quality vs epoch", "epoch", "validation quality"), ("trajectory quality vs GFLOP", "GFLOP", "validation quality"), ("trajectory FLOPs", "completed updates", "cumulative GFLOP"), ("point final quality", "condition", "final quality")], selected, audit)
        dedicated_ablation_figure(folder / "06_active_set_dependence.pdf", f"{protocol}: active-set dependence", all_valid, "active_set", {0.10, 0.25, 0.50, 0.90, 1.00}, audit, protocol)
        dedicated_ablation_figure(folder / "07_selectors.pdf", f"{protocol}: selector ablation", all_valid, "selector", {"random_sparse_architectural", "min_var", "max_var"}, audit, protocol)
        dedicated_ablation_figure(folder / "08_estimator.pdf", f"{protocol}: rank ablation", all_valid, "rank", {4.0, 8.0, 16.0, 32.0}, audit, protocol)
        diagnostic_family = "linear_mnist" if protocol == "mnist_linear" else protocol
        max_var = [group for group in all_valid if f"/diagnostics/hyperparameter_sweeps/{diagnostic_family}/max_var/" in group.runs[0].source_config.replace("\\", "/")]
        if max_var:
            active_groups = [group for group in max_var if "/active_ratio/" in group.runs[0].source_config.replace("\\", "/")]
            rank_groups = [group for group in max_var if "/rank/" in group.runs[0].source_config.replace("\\", "/")]
            rank_target_groups = [group for group in rank_groups if lowrank_rank(group.runs[0]) in {2.0, 4.0, 8.0}]
            max_var_panels = [("trajectory quality vs epoch", "epoch", quality_label), ("trajectory quality vs GFLOP", "GFLOP", quality_label), ("trajectory quality vs wall time", "wall time (s)", quality_label), ("trajectory quality vs GPU time", "GPU time (s)", quality_label)]
            if len(active_groups) == 3:
                figure(folder / "06_active_set_dependence.pdf", f"{protocol}: max-variance active-ratio ablation", max_var_panels, sorted(active_groups, key=lambda group: group.runs[0].active_ratio or 0.0), audit)
                figure(folder / "06_max_var_active_ratio.pdf", f"{protocol}: max-variance active-ratio ablation", max_var_panels, sorted(active_groups, key=lambda group: group.runs[0].active_ratio or 0.0), audit)
            else:
                audit["omissions"].append({"protocol": protocol, "figure": "06_max_var_active_ratio.pdf", "reason": "incomplete_max_var_active_ratio_groups", "groups": len(active_groups)})
            if len(rank_target_groups) == 3:
                figure(folder / "08_estimator.pdf", f"{protocol}: max-variance rank ablation", max_var_panels, sorted(rank_target_groups, key=lambda group: lowrank_rank(group.runs[0]) or 0.0), audit)
            if len(rank_groups) == 5:
                figure(folder / "07_max_var_rank.pdf", f"{protocol}: max-variance rank ablation", max_var_panels, sorted(rank_groups, key=lambda group: lowrank_rank(group.runs[0]) or 0.0), audit)
            elif len(rank_groups) == 3:
                figure(folder / "07_max_var_rank.pdf", f"{protocol}: max-variance rank ablation", max_var_panels, sorted(rank_groups, key=lambda group: lowrank_rank(group.runs[0]) or 0.0), audit)
            else:
                audit["omissions"].append({"protocol": protocol, "figure": "07_max_var_rank.pdf", "reason": "incomplete_max_var_rank_groups", "groups": len(rank_groups)})
        if protocol in LANGUAGE:
            figure(folder / "03_estimator_and_lr_sensitivity.pdf", f"{protocol}: estimator and learning-rate sensitivity", [("trajectory quality vs epoch", "epoch", "validation quality"), ("point final loss", "condition", "validation loss"), ("point total TFLOP", "condition", "TFLOP"), ("point final quality", "condition", "validation quality")], selected, audit)
            figure(folder / "04_budget_selector_rank_tradeoffs.pdf", f"{protocol}: budget and estimator trade-offs", [("point final quality", "condition", "validation quality"), ("point final loss", "condition", "validation loss"), ("point active ratio", "condition", "requested active ratio"), ("point total TFLOP", "condition", "TFLOP"), ("point GPU seconds", "condition", "GPU time (s)"), ("point peak memory", "condition", "allocated memory (GiB)")], selected, audit)
            if not overhead_figure(folder / "05_implementation_and_overhead.pdf", f"{protocol}: implementation and overhead", selected, audit):
                figure(folder / "05_implementation_and_overhead.pdf", f"{protocol}: implementation and overhead", [("point total TFLOP", "condition", "TFLOP"), ("point GPU seconds", "condition", "GPU time (s)"), ("point peak memory", "condition", "allocated memory (GiB)"), ("point final quality", "condition", "validation quality")], selected, audit)
            figure(folder / "06_architecture_and_routing.pdf", f"{protocol}: recorded architecture activity", [("trajectory quality vs epoch", "epoch", "validation quality"), ("trajectory quality vs TFLOP", "TFLOP", "validation quality"), ("point active ratio", "condition", "requested active ratio"), ("point total TFLOP", "condition", "TFLOP"), ("point final quality", "condition", "validation quality"), ("point final loss", "condition", "validation loss")], selected, audit)
    optional = valid_groups(groups.get("movielens_dlrm", []), audit, "movielens_dlrm")
    if optional:
        folder = output / "03_embedding_resources" / "movielens_dlrm"
        movie_metric_figure(folder / "01_recommendation_quality_at_equal_traffic.pdf", optional, audit)
        movie_resource_figure(folder / "02_cumulative_traffic_and_quality_tradeoff.pdf", "MovieLens: traffic, savings, and quality", optional, audit, False)
        movie_resource_figure(folder / "03_traffic_components_and_throughput.pdf", "MovieLens: traffic components and realised activity", optional, audit, True)
    diagnostic = valid_groups(groups.get("heldout_linear_mnist", []), audit, "heldout_linear_mnist")
    if diagnostic:
        diagnostic_figure(output / "04_gradient_information" / "heldout_linear_mnist" / "01_dormant_gradient_reconstruction.pdf", diagnostic, audit)
    for protocol, category, filename, title in [
        ("student_mnist49", "05_distribution_diagnostics", "01_non_gaussian_training_quality.pdf", "Student-MNIST49: recorded training quality"),
        ("heldout_linear_mnist", "04_gradient_information", "01_dormant_gradient_reconstruction.pdf", "Held-out MNIST: recorded diagnostic values"),
        ("synthetic_gradient_variance", "05_distribution_diagnostics", "01_dependence_and_conditional_uncertainty.pdf", "Generated Gaussian: recorded estimator diagnostics"),
        ("synthetic_gradient_quadratic", "05_distribution_diagnostics", "01_dependence_and_conditional_uncertainty.pdf", "Generated quadratic law: recorded estimator diagnostics"),
        ("synthetic_gradient_toeplitz", "05_distribution_diagnostics", "01_dependence_and_conditional_uncertainty.pdf", "Generated Toeplitz law: recorded estimator diagnostics"),
        ("synthetic_heavy_tail_copula", "05_distribution_diagnostics", "01_copula_fit_and_query_cost.pdf", "Heavy-tailed synthetic: recorded diagnostics"),
        ("vine_d8_synthetic", "05_distribution_diagnostics", "01_online_vine_fit_support_and_cost.pdf", "Vine synthetic: recorded fit and cost"),
    ]:
        selected = principal_groups(valid_groups(groups.get(protocol, []), audit, protocol), protocol)
        if selected:
            folder = output / category / protocol
            if protocol == "student_mnist49":
                student_figure(folder / filename, valid_groups(groups.get(protocol, []), audit, protocol), audit)
                continue
            figure(folder / filename, title, [("point final quality", "condition", "final quality"), ("point total GFLOP", "condition", "GFLOP"), ("point GPU seconds", "condition", "GPU time (s)"), ("point peak memory", "condition", "allocated memory (GiB)")], selected, audit)


def diagnostic_figure(path: Path, groups: Sequence[Group], audit: dict[str, Any]) -> None:
    metrics = [("r2_hold", "R² (held-out)"), ("conditional_mse", "conditional MSE"), ("conditional_mae", "conditional MAE"), ("conditional_bias", "conditional bias"), ("gamma_dormant_contribution", "dormant contribution"), ("gamma_alignment", "alignment")]
    fig, axes = plt.subplots(2, 3, figsize=(6.75, 4.1))
    method_handles: dict[str, Any] = {}
    plotted = []
    for axis, (metric, ylabel) in zip(axes.flat, metrics):
        methods: dict[str, list[tuple[float, float, float]]] = {}
        for group in groups:
            epoch = get_path(group.runs[0].summary, "snapshot_epoch")
            values = [get_path(run.summary, metric) for run in group.runs]
            result = stats([value for value in values if finite(value)])
            method = group.runs[0].summary.get("estimator", group.label)
            if finite(epoch) and result is not None:
                methods.setdefault(str(method), []).append((float(epoch), result[0], result[1]))
        for index, (method, points) in enumerate(sorted(methods.items())):
            points.sort()
            x = np.array([point[0] for point in points])
            mean = np.array([point[1] for point in points])
            sd = np.array([point[2] for point in points])
            style = method_style(method, index)
            line, = axis.plot(x, mean, color=style["colour"], marker=style["marker"], ms=3, lw=1.2, label=method)
            axis.fill_between(x, mean - sd, mean + sd, color=style["colour"], alpha=0.16, linewidth=0)
            method_handles[method] = line
            plotted.append({"metric": metric, "method": method, "x": x.tolist(), "mean": mean.tolist(), "sample_sd": sd.tolist(), "n": 3})
        if not methods:
            axis.text(0.5, 0.5, "Unavailable\nfield not recorded", transform=axis.transAxes, ha="center", va="center", fontsize=8, color="#6b7280")
        axis.set_title(ylabel, loc="left", fontsize=8.5)
        axis.set_xlabel("producer epoch")
        axis.set_ylabel(ylabel)
        axis.grid(True, color="#d9dde2", linewidth=0.45, alpha=0.75)
        axis.spines[["top", "right"]].set_visible(False)
    if not plotted:
        plt.close(fig)
        return
    fig.suptitle("Held-out MNIST: dormant-gradient reconstruction", fontsize=10, y=0.995)
    fig.legend(method_handles.values(), method_handles.keys(), loc="lower center", ncol=min(4, len(method_handles)), frameon=False, bbox_to_anchor=(0.5, 0.005))
    fig.text(0.995, 0.005, "mean ± sample SD, n=3", ha="right", va="bottom", fontsize=6.5, color="#4b5563")
    fig.subplots_adjust(left=0.09, right=0.99, top=0.9, bottom=0.2, wspace=0.35, hspace=0.48)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", metadata={"Creator": "CAT plot_results.py"})
    plt.close(fig)
    audit["figures"].append({"path": str(path), "title": "Held-out MNIST: dormant-gradient reconstruction", "groups": [{"label": group.label, "seeds": [run.seed for run in group.runs], "paths": [str(run.path) for run in group.runs]} for group in groups], "panels": [{"metric": metric, "y": ylabel, "x": "producer epoch"} for metric, ylabel in metrics], "plotted_values": plotted})


def student_series(run: Run) -> tuple[np.ndarray, np.ndarray] | None:
    rows = run.checkpoints()
    if len(rows) < 2:
        return None
    x = np.array([row["step"] for row in rows], dtype=float)
    y = np.array([row["quality"] for row in rows], dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    return (x[mask], y[mask]) if mask.sum() >= 2 else None


def student_timing(run: Run) -> tuple[float, float] | None:
    rows = [row for row in run.metrics if row.get("row_type") == "estimator_health"]
    rows = [row for row in rows if finite(row.get("completed_global_step"))]
    if not rows:
        return None
    row = max(rows, key=lambda item: float(item["completed_global_step"]))
    observe = row.get("classical_estimator_observe_time_ms")
    estimate = row.get("classical_estimator_estimate_time_ms")
    return (float(observe), float(estimate)) if finite(observe) and finite(estimate) else None


def student_figure(path: Path, groups: Sequence[Group], audit: dict[str, Any]) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(6.75, 4.35))
    plotted: list[dict[str, Any]] = []
    handles: dict[str, Any] = {}
    baseline = next((group for group in groups if group.runs[0].cat.get("enabled") is not True), None)
    cat_groups = [group for group in groups if group.runs[0].cat.get("enabled") is True]
    ratios = (0.10, 0.50)
    for axis, ratio in zip(axes[0, :2], ratios):
        panel_groups = [group for group in cat_groups if group.runs[0].active_ratio is not None and math.isclose(group.runs[0].active_ratio, ratio)]
        if baseline is not None:
            panel_groups = [baseline, *panel_groups]
        for index, group in enumerate(panel_groups):
            series = [student_series(run) for run in group.runs]
            series = [item for item in series if item is not None]
            common = common_trajectory(series)
            if common is None:
                continue
            x, y = common
            style = method_style(group.label, index)
            line, = axis.plot(x, y.mean(axis=0), color=style["colour"], marker=style["marker"], markevery=max(1, len(x) // 8), ms=3, lw=1.1, label=group.label)
            axis.fill_between(x, y.mean(axis=0) - y.std(axis=0, ddof=1), y.mean(axis=0) + y.std(axis=0, ddof=1), color=style["colour"], alpha=0.14, linewidth=0)
            handles[group.label] = line
            plotted.append({"panel": f"trajectory_{int(ratio * 100)}", "label": group.label, "x": x.tolist(), "mean": y.mean(axis=0).tolist(), "sample_sd": y.std(axis=0, ddof=1).tolist(), "n": 3})
        axis.set_title(f"{int(ratio * 100)}% requested activity", loc="left", fontsize=8.5)
        axis.set_xlabel("completed updates")
        axis.set_ylabel("test accuracy (%)")
        axis.grid(True, color="#d9dde2", linewidth=0.45, alpha=0.75)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0, 2].set_visible(False)

    budget_points = []
    for group in cat_groups:
        ratio = group.runs[0].active_ratio
        if ratio is None:
            continue
        result = stats([run.final("quality") for run in group.runs])
        if result is not None:
            budget_points.append((ratio * 100, result, group))
    if baseline is not None:
        result = stats([run.final("quality") for run in baseline.runs])
        if result is not None:
            budget_points.append((100.0, result, baseline))
    axis = axes[1, 0]
    for index, (x, result, group) in enumerate(sorted(budget_points, key=lambda item: item[0])):
        style = method_style(group.label, index)
        axis.errorbar(x, result[0], yerr=result[1], fmt=style["marker"], color=style["colour"], capsize=2.5, ms=4, label=group.label)
        axis.scatter([x] * 3, [run.final("quality") for run in group.runs], color=style["colour"], s=8, alpha=0.42)
        plotted.append({"panel": "final_accuracy", "label": group.label, "x": x, "mean": result[0], "sample_sd": result[1], "n": 3})
    axis.set_title("Final test accuracy", loc="left", fontsize=8.5)
    axis.set_xlabel("requested activity (%)")
    axis.set_ylabel("test accuracy (%)")
    axis.grid(True, color="#d9dde2", linewidth=0.45, alpha=0.75)
    axis.spines[["top", "right"]].set_visible(False)

    axis = axes[1, 1]
    timing_points = []
    for group in cat_groups:
        values = [student_timing(run) for run in group.runs]
        if not all(value is not None for value in values):
            continue
        ratio = group.runs[0].active_ratio
        if ratio is None:
            continue
        observe = stats([value[0] for value in values if value is not None])
        estimate = stats([value[1] for value in values if value is not None])
        if observe is not None and estimate is not None:
            timing_points.append((ratio * 100, observe, estimate, group))
    for index, (x, observe, estimate, group) in enumerate(sorted(timing_points, key=lambda item: item[0])):
        colour = method_style(group.label, index)["colour"]
        axis.errorbar(x - 0.8, observe[0], yerr=observe[1], fmt="o", color=colour, capsize=2.5, ms=3.5, label="observe")
        axis.errorbar(x + 0.8, estimate[0], yerr=estimate[1], fmt="s", color=colour, capsize=2.5, ms=3.5, label="estimate")
        plotted.extend([{"panel": "host_observe_ms", "label": group.label, "x": x, "mean": observe[0], "sample_sd": observe[1], "n": 3}, {"panel": "host_estimate_ms", "label": group.label, "x": x, "mean": estimate[0], "sample_sd": estimate[1], "n": 3}])
    axis.set_title("Student host estimator time", loc="left", fontsize=8.5)
    axis.set_xlabel("requested activity (%)")
    axis.set_ylabel("time (ms/call)")
    axis.grid(True, color="#d9dde2", linewidth=0.45, alpha=0.75)
    axis.spines[["top", "right"]].set_visible(False)
    axes[1, 2].axis("off")
    if not plotted:
        plt.close(fig)
        return
    fig.suptitle("Student-MNIST49: non-Gaussian training quality and estimator cost", fontsize=10, y=0.995)
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=min(4, len(handles)), frameon=False, bbox_to_anchor=(0.5, 0.005))
    fig.text(0.995, 0.005, "mean ± sample SD, n=3", ha="right", va="bottom", fontsize=6.5, color="#4b5563")
    fig.subplots_adjust(left=0.09, right=0.99, top=0.91, bottom=0.18, wspace=0.34, hspace=0.48)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", metadata={"Creator": "CAT plot_results.py"})
    plt.close(fig)
    audit["figures"].append({"path": str(path), "title": "Student-MNIST49: non-Gaussian training quality and estimator cost", "groups": [{"label": group.label, "seeds": [run.seed for run in group.runs], "paths": [str(run.path) for run in group.runs]} for group in groups], "panels": [{"panel": "trajectory", "x": "completed updates", "y": "test accuracy (%)"}, {"panel": "final_accuracy", "x": "requested activity (%)", "y": "test accuracy (%)"}, {"panel": "host_timing", "x": "requested activity (%)", "y": "time (ms/call)"}], "plotted_values": plotted})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    input_root = args.input.resolve()
    output = args.output.resolve()
    if not input_root.is_dir():
        raise SystemExit(f"input is not a directory: {input_root}")
    try:
        output.relative_to(input_root)
    except ValueError:
        pass
    else:
        raise SystemExit("output must not be inside the input results directory")
    if output.exists() and any(output.iterdir()):
        marker = output / "_audit.json"
        if marker.is_file():
            disposal = output.parent / "pending-human-disposal" / f"plots_previous_{os.getpid()}"
            disposal.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(output), str(disposal))
        else:
            raise SystemExit(f"output must be a fresh empty directory: {output}")
    font_path = configure_mpl()
    planned: list[str] = []
    for protocol in sorted(VISION):
        names = ["01_quality_at_equal_cost.pdf", "02_cumulative_expenditure_and_savings.pdf", "03_budget_selector_rank_tradeoffs.pdf", "04_implementation_and_overhead.pdf"]
        if protocol == "mnist_linear":
            names.extend(["06_max_var_active_ratio.pdf", "07_max_var_rank.pdf"])
        if protocol.endswith("convnet"):
            names.append("05_closure_graph_omission.pdf")
        planned.extend(str(output / "01_neural_compute" / protocol / name) for name in names)
    for protocol in sorted(LANGUAGE):
        planned.extend(str(output / "02_language_models" / protocol / name) for name in ["01_quality_at_equal_cost.pdf", "02_cumulative_expenditure_and_savings.pdf", "03_estimator_and_lr_sensitivity.pdf", "04_budget_selector_rank_tradeoffs.pdf", "05_implementation_and_overhead.pdf", "06_architecture_and_routing.pdf"])
    planned.extend(str(output / "03_embedding_resources" / "movielens_dlrm" / name) for name in ["01_recommendation_quality_at_equal_traffic.pdf", "02_cumulative_traffic_and_quality_tradeoff.pdf", "03_traffic_components_and_throughput.pdf"])
    planned.extend(str(output / category / protocol / filename) for protocol, category, filename, _ in [("student_mnist49", "05_distribution_diagnostics", "01_non_gaussian_training_quality.pdf", ""), ("heldout_linear_mnist", "04_gradient_information", "01_dormant_gradient_reconstruction.pdf", ""), ("synthetic_gradient_variance", "05_distribution_diagnostics", "01_dependence_and_conditional_uncertainty.pdf", ""), ("synthetic_gradient_quadratic", "05_distribution_diagnostics", "01_dependence_and_conditional_uncertainty.pdf", ""), ("synthetic_gradient_toeplitz", "05_distribution_diagnostics", "01_dependence_and_conditional_uncertainty.pdf", ""), ("synthetic_heavy_tail_copula", "05_distribution_diagnostics", "01_copula_fit_and_query_cost.pdf", ""), ("vine_d8_synthetic", "05_distribution_diagnostics", "01_online_vine_fit_support_and_cost.pdf", "")])
    planned.append(str(output / "03_embedding_resources" / "legacy_embedding" / "01_row_vs_shard_representation.pdf"))
    planned.extend(str(output / "06_execution_validation" / category / filename) for category, filename in [("graph_scaling", "01_graph_omission_vs_gradient_masking.pdf"), ("arithmetic_validation", "01_calculated_vs_expected_arithmetic.pdf"), ("arithmetic_validation", "02_bounded_ncu_arithmetic_agreement.pdf"), ("instrumentation", "01_paired_recording_overhead.pdf")])
    audit: dict[str, Any] = {
        "format": "cat_plot_audit_v1",
        "input": str(input_root),
        "output": str(output),
        "rendering": {"font": font_path, "pdf_fonttype": 42, "raster_outputs": False},
        "metric_bindings": {
            "quality": {"vision": "summary.final_quality.validation_accuracy", "student": "summary.final_quality.test_accuracy", "movielens": "summary.final_quality.auc", "language": "summary.final_quality.validation_perplexity"},
            "loss": {"vision": "summary.final_quality.validation_cross_entropy", "movielens": "summary.final_quality.validation_bce"},
            "flops": "summary.flops.training_flops or prefix sum of steps.step_flops",
            "wall": "summary.training_wall_time_seconds or recorded checkpoint cumulative_training_wall_time_seconds_at_checkpoint",
            "gpu": "summary.training_gpu_time_ms or recorded checkpoint cumulative_training_gpu_time_ms_at_checkpoint",
            "memory": "summary.peak_cuda_allocated_bytes",
            "traffic": "summary.final_quality.embedding_total_traffic_bytes or checkpoint embedding_total_traffic_bytes",
            "student_host_timing": "metrics row_type=estimator_health classical_estimator_{observe,estimate}_time_ms",
            "heldout": "diagnostic_summary.json recorded diagnostic fields",
        },
        "review": {"status": "independent_scientific_review_outstanding", "automated_checks": ["group_size", "seed_identity", "finite_reductions", "pdf_header", "vector_only", "font_embedding"]},
        "planned": planned,
        "skipped": [],
        "warnings": [],
        "omissions": [],
        "figures": [],
        "pdf_checks": {},
        "completed_runs": 0,
        "groups": {},
    }
    runs = load_results(input_root, audit)
    audit["completed_runs"] = len(runs)
    groups = group_runs(runs, audit)
    audit["groups"] = {protocol: [{"key": group.key, "label": group.label, "seeds": [run.seed for run in group.runs], "valid": group.valid, "paths": [str(run.path) for run in group.runs]} for group in value] for protocol, value in sorted(groups.items())}
    stage = output.parent / f".plot-results-stage-{os.getpid()}"
    if stage.exists():
        raise SystemExit(f"staging path already exists: {stage}")
    stage.mkdir(parents=True)
    try:
        build_figures(groups, stage, audit)
        if not audit["figures"]:
            raise RuntimeError("no complete non-deferred comparison produced a figure")
        write_pdf_checks(stage, audit)
        audit["figure_count"] = len(audit["figures"])
        stage_text = str(stage)
        final_text = str(output)
        def finalise_paths(value: Any) -> Any:
            if isinstance(value, str):
                return value.replace(stage_text, final_text)
            if isinstance(value, list):
                return [finalise_paths(item) for item in value]
            if isinstance(value, dict):
                return {finalise_paths(key): finalise_paths(item) for key, item in value.items()}
            return value
        audit = finalise_paths(audit)
        generated = {item["path"] for item in audit["figures"]}
        audit["skipped"] = [path for path in audit["planned"] if path not in generated]
        (stage / "_audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        stage.rename(output)
    except Exception:
        disposal = output.parent / "pending-human-disposal" / f"plot-results-stage-{os.getpid()}"
        disposal.parent.mkdir(parents=True, exist_ok=True)
        if stage.exists():
            shutil.move(str(stage), str(disposal))
        raise
    invalid = [item for item in audit["pdf_checks"].values() if not item["pdf_header"] or item["has_image_object"] or item["has_type3_font"]]
    allowed_omissions = {"deferred_family", "ablation_panel_requires_at_least_two_groups", "incomplete_dedicated_ablation"}
    strict_omissions = [item for item in audit["omissions"] if item.get("reason") not in allowed_omissions]
    if args.strict and (strict_omissions or audit["warnings"] or invalid):
        return 2
    print(json.dumps({"completed_runs": audit["completed_runs"], "figures": audit["figure_count"], "warnings": len(audit["warnings"]), "omissions": len(audit["omissions"])}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
