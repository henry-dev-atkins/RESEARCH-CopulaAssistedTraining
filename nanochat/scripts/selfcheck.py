"""Run the real offline CPU test, training, generation and benchmark pipeline.

After installing ``pip install -e '.[dev]'``, run ``python -m scripts.selfcheck``.
No model or dataset download is needed. Each run keeps its logs and results.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path,
                        help="New or empty output directory; defaults to a timestamp under outputs/cpu_selfcheck")
    parser.add_argument("--timeout", type=int, default=120,
                        help="Seconds allowed for each stage, including the complete pytest suite (default: 120)")
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    return args


def cpu_environment():
    environment = os.environ.copy()
    # Set before importing torch in each subprocess: large thread pools are slow
    # for tiny matrix multiplications. CUDA visibility prevents accidental use.
    environment.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                       NUMEXPR_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="", PYTHONUNBUFFERED="1")
    return environment


def smoke_config(data, output):
    return dict(data=str(data), out_dir=str(output), method="cat", optimizer="adamw",
                device="cpu", dtype="float32", cpu_threads=1, steps=4,
                batch_size=1, accumulation_steps=1, sequence_len=16, n_layer=2,
                n_embd=64, n_head=2, n_kv_head=2, activation_checkpointing=False,
                logit_chunk_size=0, learning_rate=0.001, aux_learning_rate=0.001,
                active_fraction=0.5, warmup_steps=2, refresh_interval=2, rank=2,
                selector="random", factor_dtype="float32", eval_every=2,
                eval_batches=1, save_every=2, log_every=1, deterministic=True)


def main(argv=None):
    args = parse_args(argv)
    missing = [name for name in ("torch", "numpy", "pytest") if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError("Real CPU execution requires " + ", ".join(missing)
                           + ". Install PyTorch and run: python -m pip install -e '.[dev]'"
                           + ". Missing tensor libraries are a failure, not a passed test.")
    root = Path(__file__).resolve().parents[1]
    output = (args.out_dir or root / "outputs" / "cpu_selfcheck" /
              datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Selfcheck needs a new or empty --out-dir: {output}")
    output.mkdir(parents=True, exist_ok=True)
    logs = output / "logs"
    logs.mkdir()
    environment = cpu_environment()
    started = time.perf_counter()
    report = {"status": "running", "device": "cpu", "stages": []}

    def save_report():
        report["elapsed_seconds"] = time.perf_counter() - started
        (output / "selfcheck.json").write_text(json.dumps(report, indent=2) + "\n")

    def stage(name, module, arguments):
        print(f"[{len(report['stages']) + 1}/7] {name}", flush=True)
        command = [sys.executable, "-m", module, *map(str, arguments)]
        logfile = logs / (name + ".log")
        entry = {"name": name, "command": command, "log": str(logfile), "status": "running"}
        report["stages"].append(entry)
        save_report()
        stage_start = time.perf_counter()
        try:
            with logfile.open("w") as stream:
                result = subprocess.run(command, cwd=root, env=environment, stdout=stream,
                                        stderr=subprocess.STDOUT, timeout=args.timeout)
            if result.returncode:
                raise RuntimeError(f"{name} failed with exit code {result.returncode}; see {logfile}")
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"{name} exceeded {args.timeout}s; see {logfile}. "
                               "A slower CPU can use --timeout 300.") from exc
        entry.update(status="passed", elapsed_seconds=time.perf_counter() - stage_start)
        save_report()

    try:
        # The suite includes actual dense/CAT training, all-active equivalence,
        # gradient accumulation and bit-exact replay from a midpoint checkpoint.
        junit = output / "pytest.xml"
        stage("tests", "pytest", ["-q", "--junitxml", junit])
        suites = ET.parse(junit).getroot().iter("testsuite")
        counts = {key: 0 for key in ("tests", "failures", "errors", "skipped")}
        for suite in suites:
            for key in counts:
                counts[key] += int(suite.get(key, "0"))
        if not counts["tests"] or any(counts[key] for key in ("failures", "errors", "skipped")):
            raise RuntimeError(f"The full CPU suite must pass without skipped tests: {counts}")
        resume_cases = [case for case in ET.parse(junit).getroot().iter("testcase")
                        if case.get("name", "").startswith("test_resume_mid_horizon_reproduces_uninterrupted_training")]
        if len(resume_cases) < 2:
            raise RuntimeError("The required real dense and CAT midpoint-resume tests were not executed")
        report.update(pytest=counts, midpoint_resume_verified=True)
        data, smoke, benchmark = output / "data", output / "smoke", output / "benchmark"
        config_path = output / "cpu_config.json"
        config_path.write_text(json.dumps(smoke_config(data, smoke), indent=2) + "\n")
        stage("prepare_data", "scripts.prepare_data", ["--source", "demo", "--tokenizer", "byte",
              "--output", data, "--demo-train-docs", "32", "--demo-eval-docs", "8"])
        stage("cat_training", "scripts.train", ["--config", config_path, "--eval-test"])
        stage("generation", "scripts.generate", ["--checkpoint", smoke / "last.pt", "--data", data,
              "--device", "cpu", "--dtype", "float32", "--prompt", "The red boat",
              "--max-new-tokens", "8", "--temperature", "0", "--ignore-eos"])
        stage("backward_audit", "scripts.profile_backward", ["--device", "cpu", "--dtype", "float32",
              "--out-dir", output / "audit"])
        stage("seven_method_benchmark", "scripts.benchmark", ["--config", config_path, "--data", data,
              "--out-dir", benchmark, "--device", "cpu", "--dtype", "float32", "--steps", "4",
              "--seeds", "0", "--lr-scales", "1", "--active-fractions", "0.5"])
        stage("summarize", "scripts.summarize", ["--runs", benchmark])
        summary = json.loads((smoke / "summary.json").read_text())
        final = summary["final"]
        if summary["status"] != "complete" or final["step"] != 4 or final["tokens"] != 64:
            raise RuntimeError("CAT smoke training did not complete its real token budget")
        if final.get("partial_steps", 0) < 1 or final.get("covariance_rank", 0) < 1:
            raise RuntimeError("CAT smoke did not exercise learned conditional gradient completion")
        audit = json.loads((output / "audit" / "audit.json").read_text())
        if audit.get("passed") is not True or audit.get("device") != "cpu":
            raise RuntimeError("The CPU backward audit did not pass")
        jobs = json.loads((benchmark / "manifest.json").read_text())["jobs"]
        if len(jobs) != 7 or any(job["status"] != "complete" for job in jobs):
            raise RuntimeError("The seven-method benchmark did not complete")
        rows = json.loads((benchmark / "report" / "results.json").read_text())["rows"]
        if len(rows) != 7:
            raise RuntimeError("Expected seven benchmark report rows")
        report.update(status="passed", torch=summary["hardware"]["torch"],
                      cat_training_steps=final["step"], cat_training_tokens=final["tokens"],
                      cat_partial_steps=final["partial_steps"],
                      cat_covariance_rank=final["covariance_rank"],
                      benchmark_methods=[job["label"] for job in jobs],
                      backward_audit_passed=True, generation_passed=True)
        save_report()
        print(f"PASS: {counts['tests']} tests; real CAT training; exact midpoint resume; generation; "
              f"backward audit; 7 benchmark methods ({report['elapsed_seconds']:.1f}s).", flush=True)
        print(f"Results and logs: {output}")
        return 0
    except Exception as exc:
        if report["stages"] and report["stages"][-1]["status"] == "running":
            report["stages"][-1]["status"] = "failed"
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        save_report()
        raise


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"selfcheck: {exc}", file=sys.stderr)
        raise SystemExit(1)
