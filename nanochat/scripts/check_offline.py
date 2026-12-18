"""Run data, configuration, reporting and NumPy checks without PyTorch.

This is a deliberately limited verification suite, not the CPU training gate.
Use ``python -m scripts.selfcheck`` for actual tensor tests and training.
"""
from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
import importlib.util
import io
import json
from pathlib import Path
import platform
import sys
import time
import unittest

from nanochat.provenance import source_fingerprint


MODULES = (
    ("data", "test_data.py"),
    ("configuration", "test_config.py"),
    ("benchmark_reporting_fixtures", "test_benchmark.py"),
    ("selfcheck_configuration", "test_selfcheck.py"),
    ("gaussian_numpy_reference", "test_math_reference.py"),
    ("muon_numpy_reference", "test_optim_reference.py"),
)


class CountingResult(unittest.TextTestResult):
    passed = 0

    def addSuccess(self, test):
        super().addSuccess(test)
        self.passed += 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, default=Path("outputs/offline_checks.json"))
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    report = {
        "scope": "Offline data/config/report fixtures and independent NumPy mathematics; no model training.",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "torch_installed": importlib.util.find_spec("torch") is not None,
        "source_fingerprint": source_fingerprint(root),
        "training_executed": False,
        "production_cat_optimizer_executed": False,
        "suites": {},
    }
    started = time.perf_counter()
    for label, pattern in MODULES:
        log = io.StringIO()
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            suite = unittest.defaultTestLoader.discover(str(root / "tests"), pattern=pattern)
            result = unittest.TextTestRunner(stream=log, verbosity=2, resultclass=CountingResult).run(suite)
        entry = {"tests": result.testsRun, "passed": result.passed,
                 "failures": len(result.failures), "errors": len(result.errors),
                 "skipped": [{"test": str(test), "reason": reason} for test, reason in result.skipped],
                 "log": log.getvalue()}
        report["suites"][label] = entry
        print(f"{label}: {entry['passed']} passed, {len(entry['skipped'])} skipped, "
              f"{entry['failures'] + entry['errors']} failures/errors")
        if not result.wasSuccessful():
            print(log.getvalue(), file=sys.stderr)
    syntax_failures, checked = [], 0
    for folder in ("nanochat", "scripts", "tests"):
        for filename in sorted((root / folder).rglob("*.py")):
            checked += 1
            try:
                compile(filename.read_bytes(), str(filename.relative_to(root)), "exec")
            except (SyntaxError, ValueError) as error:
                syntax_failures.append({"file": str(filename.relative_to(root)), "error": str(error)})
    report["syntax"] = {"python_files": checked, "failures": syntax_failures}
    report["total_passed"] = sum(s["passed"] for s in report["suites"].values())
    report["total_skipped"] = sum(len(s["skipped"]) for s in report["suites"].values())
    success = not syntax_failures and all(s["tests"] and not s["failures"] and not s["errors"]
                                        for s in report["suites"].values())
    report.update(status="passed" if success else "failed", elapsed_seconds=time.perf_counter() - started)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Offline checks {report['status']}: {report['total_passed']} passed, "
          f"{report['total_skipped']} skipped; {checked} source files compiled.")
    print("This result does not verify tensor training or competitive performance.")
    print(f"Report: {args.json}")
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
