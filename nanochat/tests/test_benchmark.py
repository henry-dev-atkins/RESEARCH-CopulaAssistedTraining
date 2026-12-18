"""Benchmark integrity tests; these fixtures are synthetic, not performance evidence."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from nanochat.provenance import source_fingerprint
from scripts.benchmark import (
    fingerprint_data,
    load_variant_file,
    main as benchmark_main,
    plan_jobs,
    plan_variant_jobs,
    read_metrics,
    validate_summary,
)
from scripts.summarize import aggregate_runs, read_runs, write_reports


def fixture(method="dense", seed=0, loss=2.0, seconds=10.0, device="cuda", **config):
    cfg = dict(method=method, optimizer="adamw", seed=seed, learning_rate=0.001,
               active_fraction=1.0 if method == "dense" else 0.25, steps=10,
               batch_size=1, sequence_len=100, accumulation_steps=1,
               compile=False, device=device, dtype="float32")
    cfg.update(config)
    tokens = cfg["steps"] * cfg["batch_size"] * cfg["sequence_len"] * cfg["accumulation_steps"]
    return {"label": "dense_adamw" if method == "dense" else method,
            "summary": {"status": "complete", "config": cfg, "data_fingerprint": "fixed-data",
                        "source_fingerprint": source_fingerprint(),
                        "hardware": {"device_type": device, "device_name": "synthetic-fixture"},
                        "final": {"step": cfg["steps"], "tokens": tokens, "val_loss": loss,
                                  "val_perplexity": 7.0, "training_seconds": seconds,
                                  "elapsed_seconds": seconds + 2, "peak_memory_bytes": 1024}},
            "observations": [{"step": 5, "tokens": tokens // 2, "val_loss": loss + 0.1,
                              "training_seconds": seconds / 2, "elapsed_seconds": seconds / 2},
                             {"step": cfg["steps"], "tokens": tokens, "val_loss": loss,
                              "training_seconds": seconds, "elapsed_seconds": seconds + 2}]}


def write_synthetic_result(directory, summary):
    """A deliberately mocked trainer for orchestration tests; never tensor execution."""
    (directory / "summary.json").write_text(json.dumps(summary))
    (directory / "metrics.jsonl").write_text(json.dumps(summary["final"]) + "\n")


class BenchmarkTests(unittest.TestCase):
    def test_schedule_equal_search_grid_and_budgets(self):
        jobs = plan_jobs({"steps": 10, "learning_rate": 0.001}, "/tmp/data", "/tmp/runs",
                         methods=["dense_adamw", "dense_muon", "cat", "zero", "last", "ema", "cat_all_active"],
                         seeds=[0, 1, 2], lr_scales=[0.5, 1, 2], active_fractions=[0.25, 0.5],
                         include_compiled_dense=True)
        self.assertEqual(len(jobs), 117)
        self.assertEqual(len({j["id"] for j in jobs}), len(jobs))
        self.assertTrue(all(j["config"]["steps"] == 10 for j in jobs))
        self.assertTrue(all("torchrun" not in j["command"] for j in jobs))
        for j in jobs:
            self.assertEqual("--compile" in j["command"], j["config"]["compile"])
            if j["label"] == "cat_all_active":
                self.assertEqual(j["config"]["active_fraction"], 1.0)
        muon = [j for j in jobs if j["label"] == "dense_muon" and j["lr_scale"] == 1]
        self.assertTrue(all(j["config"]["learning_rate"] == 0.02 for j in muon))
        for job in jobs:
            if job["config"]["optimizer"] == "muon":
                self.assertEqual(job["config"]["aux_learning_rate"], 3e-4 * job["lr_scale"])

    def test_bad_grid_rejected(self):
        with self.assertRaises(ValueError):
            plan_jobs({"steps": 10}, "/tmp/data", "/tmp/runs", methods=["cat"],
                      seeds=[0, 0], lr_scales=[1], active_fractions=[0.25])

    def test_variant_jobs_preserve_exact_overrides_and_seed_identity(self):
        variants = [{"id": "matrix_random_a0p01", "overrides": {
            "method": "cat", "optimizer": "adamw", "active_fraction": 0.01,
            "selector": "random", "cat_closure": "matrix", "warmup_steps": 2,
            "refresh_interval": 0, "skip_inactive_layers": False,
        }}]
        jobs = plan_variant_jobs({"steps": 10, "learning_rate": 0.001}, "/tmp/data", "/tmp/runs",
                                 variants=variants, seeds=[0, 1], steps=20)

        self.assertEqual(len(jobs), 2)
        self.assertEqual({job["variant_id"] for job in jobs}, {"matrix_random_a0p01"})
        self.assertEqual({job["config"]["seed"] for job in jobs}, {0, 1})
        self.assertTrue(all(job["config"]["active_fraction"] == 0.01 for job in jobs))
        self.assertTrue(all(job["command"][-2:] == ["--config", str(Path(job["out_dir"]) / "run_config.json")]
                            for job in jobs))

    def test_variant_file_rejects_duplicate_ids_and_unknown_fields(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "variants.json"
            path.write_text(json.dumps({"defaults": {"eval_every": 25}, "variants": [
                {"id": "same", "overrides": {}},
                {"id": "same", "overrides": {}},
            ]}))
            with self.assertRaisesRegex(ValueError, "unique"):
                load_variant_file(path)

            path.write_text(json.dumps({"variants": [
                {"id": "bad", "overrides": {"unsupported": True}},
            ]}))
            with self.assertRaisesRegex(ValueError, "unknown"):
                load_variant_file(path)

    def test_variant_defaults_are_applied_before_variant_overrides(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "variants.json"
            path.write_text(json.dumps({"defaults": {"eval_every": 25}, "variants": [
                {"id": "override", "overrides": {"eval_every": 10}},
            ]}))
            variants = load_variant_file(path)

        self.assertEqual(variants[0]["overrides"]["eval_every"], 10)

    def test_invalid_seed_types_and_ranges_rejected(self):
        for seed in (True, -1, 2**63 - 17011, 1.5):
            with self.subTest(seed=seed), self.assertRaisesRegex(ValueError, "Seeds"):
                plan_jobs({"steps": 10}, "/tmp/data", "/tmp/runs", methods=["cat"],
                          seeds=[seed], lr_scales=[1], active_fractions=[0.25])

    def test_muon_variants_use_muon_and_all_active_control(self):
        jobs = plan_jobs({"steps": 10}, "/tmp/data", "/tmp/runs",
                         methods=["cat_muon", "zero_muon", "last_muon", "ema_muon", "cat_all_active_muon"],
                         seeds=[0], lr_scales=[1], active_fractions=[0.25, 0.5])
        self.assertEqual(len(jobs), 9)
        self.assertTrue(all(j["config"]["optimizer"] == "muon" for j in jobs))
        control = next(j for j in jobs if j["label"] == "cat_all_active_muon")
        self.assertEqual(control["config"]["active_fraction"], 1)

    def test_preset_paths_do_not_override_job_paths(self):
        job = plan_jobs({"steps": 10, "data": "old", "out_dir": "old", "resume": "old.pt"},
                        "/tmp/data", "/tmp/runs", methods=["cat"], seeds=[0],
                        lr_scales=[1], active_fractions=[0.25])[0]
        self.assertEqual(job["config"]["data"], str(Path("/tmp/data").resolve()))
        self.assertEqual(job["config"]["out_dir"], job["out_dir"])
        self.assertEqual(job["config"]["resume"], "")

    def test_summary_must_match_requested_budget_and_config(self):
        run = fixture()
        job = {"id": "test", "config": run["summary"]["config"]}
        validate_summary(run["summary"], job)
        changed = copy.deepcopy(run["summary"])
        changed["config"]["learning_rate"] = 1.0
        with self.assertRaises(ValueError):
            validate_summary(changed, job)
        changed = copy.deepcopy(run["summary"])
        changed["final"]["step"] = 9
        with self.assertRaises(ValueError):
            validate_summary(changed, job)
        resumed = copy.deepcopy(run["summary"])
        resumed["config"]["resume"] = "last.pt"
        job["config"]["resume"] = ""
        validate_summary(resumed, job)

    def test_fingerprint_detects_same_size_content_change(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "train.bin"
            path.write_bytes(b"aaaa")
            before = fingerprint_data(temp)
            path.write_bytes(b"bbbb")
            self.assertNotEqual(before, fingerprint_data(temp))

    def test_summary_rejects_bad_tokens_timing_and_memory(self):
        for field, value in (("tokens", 999), ("tokens", 1000.5), ("step", 10.0),
                             ("elapsed_seconds", 1), ("training_seconds", float("nan")),
                             ("peak_memory_bytes", -1), ("peak_memory_bytes", True)):
            summary = fixture()["summary"]
            summary["final"][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                validate_summary(summary, {"id": "fixture", "config": summary["config"]})

    def test_scheduled_lr_does_not_change_base_lr_treatment(self):
        run = fixture()
        run["summary"]["final"]["learning_rate"] = 0.0001
        row = aggregate_runs([run])[0]
        self.assertEqual(row["learning_rate"], 0.001)

    def test_aggregate_method_comes_from_training_config(self):
        run = fixture(method="cat")
        run["label"] = "cat_primary_a0p1"

        row = aggregate_runs([run])[0]

        self.assertEqual(row["method"], "cat")

    def test_metrics_validate_trajectory_and_summary_consistency(self):
        run = fixture()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "metrics.jsonl"
            path.write_text("\n".join(json.dumps(m) for m in run["observations"]) + "\n")
            self.assertEqual(read_metrics(path, run["summary"]), run["observations"])
            for field, value in (("step", 11), ("tokens", 499), ("elapsed_seconds", -1),
                                 ("training_seconds", 13), ("val_loss", float("inf")), ("seed", 99)):
                observations = copy.deepcopy(run["observations"])
                observations[0][field] = value
                path.write_text("\n".join(json.dumps(m) for m in observations) + "\n")
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Invalid metrics"):
                    read_metrics(path, run["summary"])
            observations = copy.deepcopy(run["observations"])
            observations[-1]["val_loss"] = 0.01
            path.write_text("\n".join(json.dumps(m) for m in observations))
            with self.assertRaisesRegex(ValueError, "Final metrics differ"):
                read_metrics(path, run["summary"])

    def test_metrics_reject_duplicate_and_reordered_steps(self):
        run = fixture()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "metrics.jsonl"
            for observations in (run["observations"] * 2,
                                 [run["observations"][0], *run["observations"]]):
                path.write_text("\n".join(json.dumps(m) for m in observations))
                with self.assertRaises(ValueError):
                    read_metrics(path, run["summary"])

    def test_sweep_executes_then_skips_only_verified_complete_results(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data, output = root / "data", root / "runs"
            data.mkdir()
            (data / "train.bin").write_bytes(b"synthetic")
            config = root / "config.json"
            config.write_text(json.dumps({"steps": 10, "learning_rate": 0.001}))
            args = ["--config", str(config), "--data", str(data), "--out-dir", str(output),
                    "--methods", "dense_adamw", "--seeds", "0", "--lr-scales", "1",
                    "--active-fractions", ".25", "--device", "cpu"]

            def synthetic_runner(command, **kwargs):
                run_dir = Path(command[command.index("--out-dir") + 1])
                summary = fixture(device="cpu")["summary"]
                summary["config"] = json.loads((run_dir / "run_config.json").read_text())
                write_synthetic_result(run_dir, summary)
                return SimpleNamespace(returncode=0)

            with patch("scripts.benchmark.subprocess.run", side_effect=synthetic_runner) as call:
                self.assertEqual(benchmark_main(args), 0)
                self.assertEqual(benchmark_main(args), 0)
                self.assertEqual(call.call_count, 1)
                manifest = json.loads((output / "manifest.json").read_text())
                self.assertIn("source_fingerprint", manifest["identity"])
                self.assertIn("metrics_sha256", manifest["jobs"][0])
                self.assertIn("finished_unix", manifest["jobs"][0])
                metrics_path = next(output.rglob("metrics.jsonl"))
                original_metrics = metrics_path.read_text()
                metrics_path.write_text(original_metrics + "\n")
                with self.assertRaisesRegex(ValueError, "metrics changed"):
                    benchmark_main(args)
                with self.assertRaisesRegex(ValueError, "Metrics content differs"):
                    read_runs(output)
                metrics_path.write_text(original_metrics)
                with patch("scripts.benchmark.source_fingerprint", return_value="changed-code"):
                    with self.assertRaisesRegex(ValueError, "source code"):
                        benchmark_main(args)
                changed_manifest = copy.deepcopy(manifest)
                changed_manifest["jobs"][0]["config"]["learning_rate"] = 99
                (output / "manifest.json").write_text(json.dumps(changed_manifest))
                with self.assertRaisesRegex(ValueError, "manifest config differs"):
                    benchmark_main(args)
                (output / "manifest.json").write_text(json.dumps(manifest))
                summary_path = next(output.rglob("summary.json"))
                summary = json.loads(summary_path.read_text())
                summary["final"]["val_loss"] = 0.01
                summary_path.write_text(json.dumps(summary))
                with self.assertRaisesRegex(ValueError, "summary changed"):
                    benchmark_main(args)
            (data / "train.bin").write_bytes(b"different")
            with self.assertRaisesRegex(ValueError, "dataset content"):
                benchmark_main(args)

    def test_incomplete_sweep_requires_explicit_checkpoint_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "data"
            data.mkdir()
            (data / "train.bin").write_bytes(b"synthetic")
            config = root / "config.json"
            config.write_text(json.dumps({"steps": 10}))
            args = ["--config", str(config), "--data", str(data), "--out-dir", str(root / "runs"),
                    "--methods", "cat", "--seeds", "0", "--lr-scales", "1", "--active-fractions", ".25"]
            attempts = []

            def synthetic_runner(command, **kwargs):
                attempts.append(command)
                run_dir = Path(command[command.index("--out-dir") + 1])
                summary = fixture(method="cat")["summary"]
                summary["config"] = json.loads((run_dir / "run_config.json").read_text())
                if len(attempts) == 1:
                    (run_dir / "best.pt").write_bytes(b"synthetic checkpoint, never loaded")
                    summary["status"] = "failed"
                    code = 1
                else:
                    self.assertIn("--resume", command)
                    summary["config"]["resume"] = command[command.index("--resume") + 1]
                    code = 0
                write_synthetic_result(run_dir, summary)
                return SimpleNamespace(returncode=code)

            with patch("scripts.benchmark.subprocess.run", side_effect=synthetic_runner):
                with self.assertRaisesRegex(RuntimeError, "Run failed"):
                    benchmark_main(args)
                with self.assertRaisesRegex(ValueError, "resume-incomplete"):
                    benchmark_main(args)
                self.assertEqual(benchmark_main(args + ["--resume-incomplete"]), 0)
                self.assertEqual(benchmark_main(args), 0)
            self.assertEqual(len(attempts), 2)
            runs, _ = read_runs(root / "runs")
            self.assertEqual(aggregate_runs(runs)[0]["status"], "RESUMED")

    def test_aggregate_seed_statistics_and_pareto(self):
        runs = [fixture(seed=0, loss=2.0, seconds=10), fixture(seed=1, loss=2.2, seconds=12),
                fixture("cat", seed=0, loss=2.4, seconds=6), fixture("cat", seed=1, loss=2.6, seconds=8),
                fixture("zero", seed=0, loss=2.8, seconds=9), fixture("zero", seed=1, loss=3.0, seconds=11)]
        rows = {r["method"]: r for r in aggregate_runs(runs)}
        self.assertAlmostEqual(rows["dense_adamw"]["val_loss_mean"], 2.1)
        self.assertAlmostEqual(rows["dense_adamw"]["val_loss_std"], 0.2 / 2**0.5)
        self.assertTrue(rows["dense_adamw"]["pareto"])
        self.assertTrue(rows["cat"]["pareto"])
        self.assertFalse(rows["zero"]["pareto"])

    def test_partial_results_and_lone_comparison_point_cannot_rank(self):
        single = [fixture(seed=0), fixture(seed=1)]
        self.assertFalse(aggregate_runs(single)[0]["pareto"])
        rows = aggregate_runs(single + [fixture("cat", seed=0), fixture("cat", seed=1)],
                              target_loss=3, allow_rankings=False)
        self.assertFalse(any(r["pareto"] or r["fastest_target"] for r in rows))

    def test_actual_cat_and_optimizer_hyperparameters_stay_comparable(self):
        dense = fixture(rank=4, warmup_steps=8, refresh_interval=32, aux_learning_rate=.001,
                        muon_momentum=.95, cat_beta=.95, selector="cyclic")
        cat = fixture("cat", rank=8, warmup_steps=16, refresh_interval=16, aux_learning_rate=.002,
                      muon_momentum=.9, cat_beta=.9, selector="random")
        rows = aggregate_runs([dense, cat])
        self.assertEqual(len(rows), 2)
        self.assertEqual(len({r["cohort"] for r in rows}), 1)
        cat_variant = copy.deepcopy(cat)
        cat_variant["summary"]["config"]["rank"] = 16
        rows = aggregate_runs([cat, cat_variant])
        self.assertEqual(len(rows), 2)
        self.assertEqual(len({r["setting"] for r in rows}), 2)
        self.assertEqual({json.loads(r["hyperparameters"])["rank"] for r in rows}, {8, 16})

    def test_source_changes_and_resolved_model_changes_separate_cohorts(self):
        old = fixture(seed=0)
        new = fixture(seed=1)
        new["summary"]["source_fingerprint"] = "a" * 64
        changed_model = fixture(seed=2)
        changed_model["summary"]["model_config"] = {"vocab_size": 50000}
        self.assertEqual(len({r["cohort"] for r in aggregate_runs([old, new, changed_model])}), 3)

    def test_gpu_requested_without_hardware_record_is_smoke(self):
        runs = [fixture(seed=0), fixture(seed=1)]
        for run in runs:
            run["summary"].pop("hardware")
        self.assertEqual(aggregate_runs(runs)[0]["status"], "SMOKE")

    def test_unequal_seed_sets_cannot_rank_against_each_other(self):
        rows = aggregate_runs([fixture(seed=0), fixture(seed=1), fixture("cat", seed=1), fixture("cat", seed=2)])
        self.assertFalse(any(r["pareto"] for r in rows))

    def test_workloads_and_hyperparameters_stay_separate(self):
        runs = [fixture(seed=0), fixture(seed=1), fixture(seed=2, sequence_len=64),
                fixture(seed=2, learning_rate=0.002)]
        rows = aggregate_runs(runs)
        self.assertEqual(len(rows), 3)
        self.assertEqual(len({r["cohort"] for r in rows}), 2)

    def test_duplicate_seed_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicated seeds"):
            aggregate_runs([fixture(), fixture()])

    def test_compiled_baseline_is_named_separately_but_comparable(self):
        eager, compiled = fixture(), fixture(compile=True)
        compiled["label"] = "dense_adamw_compiled"
        eager["summary"]["hardware"]["compiled"] = False
        compiled["summary"]["hardware"]["compiled"] = True
        rows = aggregate_runs([eager, compiled])
        self.assertEqual(len(rows), 2)
        self.assertEqual(len({r["cohort"] for r in rows}), 1)

    def test_cpu_and_profiled_runs_cannot_win_rankings(self):
        rows = aggregate_runs([fixture(seed=0, device="cpu"), fixture(seed=1, device="cpu"),
                               fixture(seed=0, profile=True), fixture(seed=1, profile=True),
                               fixture(seed=0, resume="last.pt"), fixture(seed=1, resume="last.pt")], target_loss=3)
        self.assertEqual({r["status"] for r in rows}, {"SMOKE", "PROFILED", "RESUMED"})
        self.assertFalse(any(r["pareto"] or r["fastest_target"] for r in rows))

    def test_demo_data_on_gpu_is_smoke_and_never_ranked(self):
        runs = [fixture(seed=0), fixture(seed=1)]
        for run in runs:
            run["summary"]["data_source"] = {"name": "demo", "scientific_benchmark": False}
        rows = aggregate_runs(runs, target_loss=3)
        self.assertEqual(rows[0]["status"], "SMOKE")
        self.assertFalse(rows[0]["pareto"])
        self.assertFalse(rows[0]["fastest_target"])
        self.assertFalse(rows[0]["gpu_parity_verified"])
        real = fixture(seed=0)
        real["summary"]["data_source"] = {"name": "benchmark", "scientific_benchmark": True}
        combined = aggregate_runs(runs + [real])
        self.assertEqual(len({r["cohort"] for r in combined}), 2)

    def test_time_to_target_requires_all_seeds_for_ranking(self):
        runs = [fixture(seed=0, loss=2.0), fixture(seed=1, loss=2.1),
                fixture("cat", seed=0, loss=1.9, seconds=1), fixture("cat", seed=1, loss=2.8, seconds=1)]
        rows = {r["method"]: r for r in aggregate_runs(runs, target_loss=2.2)}
        self.assertEqual(rows["cat"]["target_hits"], 1)
        self.assertFalse(rows["cat"]["fastest_target"])
        self.assertTrue(rows["dense_adamw"]["fastest_target"])
        self.assertEqual(rows["dense_adamw"]["target_seconds_mean"], 5)

    def test_accuracy_target_reports_time_and_flops(self):
        run = fixture(loss=2.0)
        run["summary"]["final"].update(val_token_accuracy=0.6, execution_flops_proxy=1000)
        run["observations"][0].update(val_token_accuracy=0.4, execution_flops_proxy=400)
        run["observations"][1].update(val_token_accuracy=0.6, execution_flops_proxy=1000)
        row = aggregate_runs([run], target_accuracy=0.55)[0]

        self.assertEqual(row["target_accuracy"], 0.55)
        self.assertEqual(row["target_hits"], 1)
        self.assertEqual(row["target_seconds_mean"], 12)
        self.assertEqual(row["target_flops_mean"], 1000)

    def test_loss_and_accuracy_targets_cannot_be_combined(self):
        with self.assertRaisesRegex(ValueError, "one target"):
            aggregate_runs([fixture()], target_loss=2.2, target_accuracy=0.5)

    def test_reader_rejects_partial_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "manifest.json").write_text(json.dumps({"jobs": [{"id": "missing", "status": "planned"}]}))
            with self.assertRaisesRegex(ValueError, "incomplete"):
                read_runs(root)

    def test_cpu_reports_are_explicit_and_csv_has_uncertainty(self):
        with tempfile.TemporaryDirectory() as temp:
            rows = aggregate_runs([fixture(seed=0, device="cpu"), fixture(seed=1, device="cpu")])
            csv_path, md_path, json_path = write_reports(rows, temp, [])
            self.assertIn("val_loss_std", csv_path.read_text())
            self.assertIn("No competitive GPU benchmark", md_path.read_text())
            self.assertIn("SMOKE", md_path.read_text())
            payload = json.loads(json_path.read_text())
            self.assertEqual(payload["rows"], rows)
            self.assertEqual(payload["missing"], [])
            self.assertIn("CAT workbook", payload["qualification_note"])


if __name__ == "__main__":
    unittest.main()
