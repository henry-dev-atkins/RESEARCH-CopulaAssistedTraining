import unittest
from pathlib import Path
import tempfile

from scripts.summarize import (
    aggregate_runs,
    build_research_audit,
    cat_colour_range,
    ordered_report_rows,
    report_colour,
    report_table_values,
    render_markdown_report,
    research_group_summaries,
    row_report_label,
    write_html_report,
    write_reports,
)


class ReportTests(unittest.TestCase):
    def test_estimator_groups_report_seed_paired_accuracy_deltas(self):
        research_runs = []
        for seed in (0, 1):
            for label, accuracy in (
                ("estimator_default", 0.050 + seed * 0.001),
                ("estimator_rank4", 0.052 + seed * 0.001),
            ):
                research_runs.append({
                    "label": label,
                    "summary": {
                        "config": {
                            "method": "cat",
                            "optimizer": "adamw",
                            "seed": seed,
                            "active_fraction": 0.1,
                            "update_inactive": True,
                        },
                        "final": {"val_token_accuracy": accuracy, "estimator_bytes": 1000},
                        "timing": {"wall_seconds": 10.0},
                    },
                })

        groups = {item["label"]: item for item in research_group_summaries(research_runs)}

        self.assertAlmostEqual(groups["estimator_default"]["accuracy_delta_from_default_mean"], 0.0)
        self.assertAlmostEqual(groups["estimator_rank4"]["accuracy_delta_from_default_mean"], 0.002)
        self.assertAlmostEqual(groups["estimator_rank4"]["accuracy_delta_from_default_std"], 0.0)

    def test_report_adds_fraction_overview_flops_and_hover_only_labels(self):
        rows = [{
            "group_key": "dense",
            "method": "dense_adamw",
            "active_fraction": 1.0,
            "seed_count": 2,
            "seeds": "0,1",
            "val_token_accuracy_mean": 0.2,
            "val_token_accuracy_std": 0.01,
            "wall_seconds_mean": 20.0,
            "wall_seconds_std": 1.0,
        }]
        research_runs = []
        for label, fraction in (("fraction_layer_a0p05", 0.05), ("fraction_layer_a0p5", 0.5)):
            for seed in (0, 1):
                research_runs.append({
                    "label": label,
                    "summary": {
                        "config": {
                            "method": "cat",
                            "optimizer": "adamw",
                            "seed": seed,
                            "active_fraction": fraction,
                            "beta1": 0.9,
                            "beta2": 0.95,
                            "cat_closure": "layer",
                            "selector": "window",
                            "update_inactive": False,
                        },
                        "final": {
                            "val_token_accuracy": 0.13 + fraction / 10,
                            "cumulative_exact_parameter_fraction": fraction + 0.2,
                            "estimator_bytes": 0,
                        },
                        "timing": {"wall_seconds": 40.0 + fraction},
                    },
                    "observations": [
                        {"step": 0, "elapsed_seconds": 1.0,
                         "execution_flops_proxy": 100.0, "val_token_accuracy": 0.01},
                        {"step": 1, "elapsed_seconds": 10.0,
                         "execution_flops_proxy": 900.0, "val_token_accuracy": 0.13 + fraction / 10},
                    ],
                })

        with tempfile.TemporaryDirectory() as temp:
            path = write_html_report(rows, [], Path(temp), [], research_runs)
            content = path.read_text(encoding="utf-8")

        overview_start = content.index("<section id='tab-overview'")
        fraction_start = content.index("<section id='tab-fraction'")
        overview = content[overview_start:fraction_start]
        self.assertIn("fraction_layer_a0p05", overview)
        self.assertIn("Cumulative execution FLOP proxy", content)
        self.assertNotIn('"mode":"markers+text"', content)
        self.assertNotIn('"mode":"lines+markers+text"', content)

    def test_report_palette_orders_treatments_and_shades_cat(self):
        rows = [
            {"method": "cat", "active_fraction": 0.1},
            {"method": "dense_adamw", "active_fraction": 1.0},
            {"method": "cat", "active_fraction": 0.5},
        ]

        ordered = ordered_report_rows(rows)
        cat_min, cat_max = cat_colour_range(rows)

        self.assertEqual(
            [row["method"] for row in ordered],
            ["dense_adamw", "cat", "cat"],
        )
        self.assertEqual([row["active_fraction"] for row in ordered[1:]], [0.5, 0.1])
        self.assertEqual(report_colour("dense_adamw", 1.0, cat_min, cat_max), "#4C78A8")
        self.assertNotEqual(
            report_colour("cat", 0.1, cat_min, cat_max),
            report_colour("cat", 0.5, cat_min, cat_max),
        )

    def test_reference_report_has_isolated_cat_muon_tab_and_target(self):
        runs = []
        for method, fraction, accuracy, flops in (
            ("dense", 1.0, 0.50, 1000.0),
            ("cat", 0.10, 0.49, 700.0),
        ):
            runs.append({
                "label": "reference_dense_muon" if method == "dense" else "reference_cat_a0p10",
                "summary": {
                    "status": "complete",
                    "config": {
                        "method": method, "optimizer": "muon", "optimizer_profile": "nanochat_reference",
                        "seed": 0, "learning_rate": 0.02, "active_fraction": fraction,
                        "steps": 10, "batch_size": 1, "sequence_len": 100,
                        "accumulation_steps": 1, "compile": False, "device": "cuda", "dtype": "float32",
                    },
                    "data_fingerprint": "reference-data",
                    "source_fingerprint": "source",
                    "hardware": {"device_type": "cuda", "device_name": "test"},
                    "final": {"step": 10, "tokens": 1000, "val_loss": 2.0,
                               "val_perplexity": 7.0, "training_seconds": 10.0,
                               "elapsed_seconds": 11.0, "peak_memory_bytes": 1024,
                               "val_token_accuracy": accuracy, "execution_flops_proxy": flops,
                               "cumulative_exact_parameter_fraction": fraction},
                },
                "observations": [
                    {"step": 5, "tokens": 500, "val_loss": 2.1, "val_token_accuracy": 0.4,
                     "elapsed_seconds": 5.0, "execution_flops_proxy": flops / 2},
                    {"step": 10, "tokens": 1000, "val_loss": 2.0, "val_token_accuracy": accuracy,
                     "elapsed_seconds": 11.0, "execution_flops_proxy": flops,
                     "cat_warmup_end": method == "cat"},
                ],
            })

        reference_rows = aggregate_runs(runs, target_accuracy=0.50, allow_rankings=False)
        for row in reference_rows:
            row["plot_label"] = "Dense nanochat reference" if row["method"] == "dense_muon" else "CAT-Muon a_t=0.10"
        with tempfile.TemporaryDirectory() as temp:
            paths = write_reports(
                reference_rows, Path(temp), [], [], reference_rows=reference_rows,
                reference_runs=runs, reference_target=0.50,
            )
            html = (Path(temp) / "results.html").read_text(encoding="utf-8")
            markdown = paths[1].read_text(encoding="utf-8")
            payload = (Path(temp) / "results.json").read_text(encoding="utf-8")

        self.assertIn("data-tab='reference'", html)
        self.assertIn("Nanochat reference: final accuracy versus realised FLOP proxy", html)
        self.assertIn("CAT-Muon a_t=0.10", html)
        self.assertIn("Dense reference target accuracy: 0.5000", markdown)
        self.assertIn("reference_audit", payload)

    def test_report_a_t_uses_realised_fraction_and_keeps_request(self):
        row = {
            "method": "cat",
            "active_fraction": 0.1,
            "cumulative_exact_parameter_fraction_mean": 0.3413788857,
        }

        values = report_table_values(row)

        self.assertEqual(row_report_label(row), "CAT a_t=0.341")
        self.assertEqual(values["a_t"], "0.341")
        self.assertEqual(values["requested_a_t"], "0.100")

    def test_report_states_observed_matched_comparison(self):
        runs = []
        for method, seconds, flops in (("dense", 10.0, 1000.0), ("cat", 6.0, 1250.0)):
            run = {
                "label": "dense_adamw" if method == "dense" else method,
                "summary": {
                    "status": "complete",
                    "config": {"method": method, "optimizer": "adamw", "seed": 0,
                                "learning_rate": 0.001,
                                "active_fraction": 1.0 if method == "dense" else 0.1,
                                "steps": 10, "batch_size": 1, "sequence_len": 100,
                                "accumulation_steps": 1, "compile": False, "device": "cuda",
                                "dtype": "float32"},
                    "data_fingerprint": "fixed-data",
                    "source_fingerprint": "source",
                    "hardware": {"device_type": "cuda", "device_name": "test"},
                    "final": {"step": 10, "tokens": 1000, "val_loss": 2.0,
                               "val_perplexity": 7.0, "training_seconds": seconds,
                               "elapsed_seconds": seconds + 2, "peak_memory_bytes": 1024,
                               "val_token_accuracy": 0.6, "execution_flops_proxy": flops},
                },
                "observations": [
                    {"step": 5, "tokens": 500, "val_loss": 2.1, "val_token_accuracy": 0.4,
                     "elapsed_seconds": seconds / 2, "execution_flops_proxy": flops / 2},
                    {"step": 10, "tokens": 1000, "val_loss": 2.0, "val_token_accuracy": 0.6,
                     "elapsed_seconds": seconds + 2, "execution_flops_proxy": flops},
                ],
            }
            runs.append(run)

        rows = aggregate_runs(runs, target_accuracy=0.5, allow_rankings=False)
        with tempfile.TemporaryDirectory() as temp:
            csv_path, markdown_path, _ = write_reports(rows, Path(temp), [], runs)
            csv = csv_path.read_text(encoding="utf-8")
            markdown = markdown_path.read_text(encoding="utf-8")
            html = (Path(temp) / "results.html").read_text(encoding="utf-8")

        self.assertIn("a_t", csv.splitlines()[0].split(","))
        self.assertIn("requested_a_t", csv.splitlines()[0].split(","))
        self.assertIn("Observed matched-accuracy comparison", markdown)
        self.assertIn("Wall-time speedup versus dense", markdown)
        self.assertIn("FLOP cost relative to dense", markdown)
        self.assertIn("a_t (realised)", markdown)
        self.assertIn("Requested a_t", markdown)
        self.assertIn("Realised FLOP proxy", markdown)
        self.assertIn("1250", markdown)
        self.assertIn("Observed matched-accuracy comparison", html)
        self.assertIn("a_t (realised)", html)
        self.assertIn("Requested a_t", html)
        self.assertIn("Realised FLOP proxy", html)
        self.assertIn("Seed groups and uncertainty", html)
        self.assertIn("Baseline / benchmark", html)
        self.assertIn("CAT treatments", html)
        self.assertIn("scope='col'", html)
        self.assertIn("report-table", html)
        self.assertIn("### Baseline / benchmark", markdown)
        self.assertIn("### CAT treatments", markdown)

    def test_report_groups_independent_seeds_into_one_trajectory(self):
        rows = [{
            "group_key": "group-1",
            "method": "cat",
            "active_fraction": 0.1,
            "seed_count": 2,
            "seeds": "0,1",
            "val_token_accuracy_mean": 0.6,
            "val_token_accuracy_std": 0.02,
            "wall_seconds_mean": 11.0,
            "wall_seconds_std": 1.0,
            "target_seconds_mean": 10.0,
            "target_seconds_std": 0.5,
            "target_flops_mean": 900.0,
            "target_flops_std": 50.0,
        }]
        runs = []
        for seed, offset in ((0, 0.0), (1, 0.04)):
            runs.append({
                "label": "cat",
                "summary": {"config": {"active_fraction": 0.1}, "seed": seed},
                "observations": [
                    {"step": 0, "val_token_accuracy": 0.4 + offset,
                     "elapsed_seconds": 1.0, "execution_flops_proxy": 100.0},
                    {"step": 1, "val_token_accuracy": 0.6 + offset,
                     "elapsed_seconds": 10.0 + offset, "execution_flops_proxy": 900.0},
                ],
            })
        with tempfile.TemporaryDirectory() as temp:
            path = write_html_report(rows, runs, Path(temp), [])
            content = path.read_text(encoding="utf-8")

        self.assertIn("CAT a_t=0.1 [n=2; seeds=0,1]", content)
        self.assertIn("sample SD", content)

    def test_plotly_report_is_self_contained(self):
        rows = [{
            "method": "dense_muon",
            "active_fraction": 1.0,
            "val_loss_mean": 2.0,
            "val_loss_std": 0.1,
            "training_seconds_mean": 10.0,
            "training_seconds_std": 0.5,
            "tokens_per_second_mean": 100.0,
            "peak_memory_bytes_mean": 1024,
            "dense_equivalent_flops_mean": 1000,
            "execution_flops_proxy_mean": 1000,
            "val_token_accuracy_mean": 0.5,
            "val_token_accuracy_std": 0.01,
            "target_accuracy": 0.45,
            "target_hits": 1,
            "target_seconds_mean": 12.0,
            "target_flops_mean": 1000.0,
        }]
        runs = [{
            "label": "dense_muon",
            "summary": {"timing": {"setup_seconds": 1.0, "cat_setup_seconds": 0.0,
                                      "warmup_training_seconds": 0.0,
                                      "steady_training_seconds": 9.0,
                                      "validation_seconds": 1.0,
                                      "checkpoint_seconds": 1.0,
                                      "wall_seconds": 12.0}},
            "observations": [{"tokens": 100, "val_loss": 2.0, "val_token_accuracy": 0.5,
                               "elapsed_seconds": 12.0,
                               "execution_flops_proxy": 1000}],
        }]
        runs.append({
            "label": "cat",
            "summary": {"config": {"active_fraction": 0.1}},
            "observations": [{"tokens": 100, "val_loss": 2.5, "val_token_accuracy": 0.4,
                               "elapsed_seconds": 12.0,
                               "execution_flops_proxy": 800}],
        })
        with tempfile.TemporaryDirectory() as temp:
            path = write_html_report(rows, runs, Path(temp), [])
            content = path.read_text(encoding="utf-8")

        self.assertIn("plotly", content.lower())
        self.assertIn("Final validation token accuracy versus wall time", content)
        self.assertIn("Validation token accuracy versus cumulative wall time", content)
        self.assertIn("Validation token accuracy versus cumulative execution FLOP proxy", content)
        self.assertIn("Validation loss versus cumulative tokens", content)
        self.assertIn("Matched accuracy cost", content)
        self.assertIn("CAT a_t=0.1", content)
        self.assertIn("Timing breakdown", content)

    def test_plotly_report_shows_observed_cat_path_and_coloured_bands(self):
        rows = [
            {
                "group_key": "dense",
                "method": "dense_adamw",
                "active_fraction": 1.0,
                "seed_count": 2,
                "seeds": "0,1",
                "wall_seconds_mean": 20.0,
                "wall_seconds_std": 1.0,
                "val_token_accuracy_mean": 0.20,
                "val_token_accuracy_std": 0.01,
            },
            {
                "group_key": "cat-01",
                "method": "cat",
                "active_fraction": 0.1,
                "seed_count": 2,
                "seeds": "0,1",
                "wall_seconds_mean": 18.0,
                "wall_seconds_std": 1.0,
                "val_token_accuracy_mean": 0.21,
                "val_token_accuracy_std": 0.01,
            },
            {
                "group_key": "cat-05",
                "method": "cat",
                "active_fraction": 0.5,
                "seed_count": 2,
                "seeds": "0,1",
                "wall_seconds_mean": 16.0,
                "wall_seconds_std": 1.0,
                "val_token_accuracy_mean": 0.22,
                "val_token_accuracy_std": 0.01,
            },
        ]
        runs = []
        for label, group_key, fraction, offset in (
            ("dense_adamw", "dense", 1.0, 0.0),
            ("cat", "cat-01", 0.1, 0.01),
            ("cat", "cat-05", 0.5, 0.02),
        ):
            for seed in (0, 1):
                runs.append({
                    "label": label,
                    "summary": {
                        "config": {"method": "dense" if label.startswith("dense") else "cat",
                                    "active_fraction": fraction, "seed": seed},
                    },
                    "observations": [
                        {"step": 0, "val_token_accuracy": 0.1 + offset,
                         "elapsed_seconds": 1.0, "execution_flops_proxy": 100.0},
                        {"step": 1, "val_token_accuracy": 0.2 + offset,
                         "elapsed_seconds": 10.0 + seed, "execution_flops_proxy": 900.0},
                    ],
                })

        with tempfile.TemporaryDirectory() as temp:
            path = write_html_report(rows, runs, Path(temp), [])
            content = path.read_text(encoding="utf-8")

        self.assertIn("CAT primary settings", content)
        self.assertIn("#FDAE6B", content)
        self.assertIn("#E6550D", content)
        self.assertGreaterEqual(content.count("rgba("), 2)

    def test_plotly_report_shows_warmup_marker_and_mechanism_audit(self):
        rows = [{
            "group_key": "cat-01",
            "method": "cat",
            "active_fraction": 0.1,
            "seed_count": 1,
            "seeds": "0",
            "val_token_accuracy_mean": 0.2,
            "val_token_accuracy_std": 0.0,
            "wall_seconds_mean": 10.0,
            "wall_seconds_std": 0.0,
            "dense_equivalent_flops_mean": 1000.0,
            "dense_equivalent_flops_std": 0.0,
            "execution_flops_proxy_mean": 700.0,
            "execution_flops_proxy_std": 0.0,
            "cumulative_exact_parameter_fraction_mean": 0.1,
            "cumulative_exact_parameter_fraction_std": 0.0,
            "full_steps_mean": 2.0,
            "full_steps_std": 0.0,
            "partial_steps_mean": 8.0,
            "partial_steps_std": 0.0,
            "hyperparameters": '{"beta1": 0.9, "beta2": 0.95, "rank": 1, '
                                '"warmup_steps": 2, "refresh_interval": 32, '
                                '"cat_beta": 0.95, "cat_ridge": 0.05, '
                                '"variance_floor": 1e-12, "factor_dtype": "bfloat16", '
                                '"update_inactive": false}',
        }]
        runs = [{
            "label": "cat",
            "summary": {
                "config": {
                    "method": "cat",
                    "active_fraction": 0.1,
                    "seed": 0,
                    "steps": 10,
                    "batch_size": 1,
                    "sequence_len": 100,
                    "accumulation_steps": 1,
                    "beta1": 0.9,
                    "beta2": 0.95,
                    "rank": 1,
                    "warmup_steps": 2,
                    "refresh_interval": 32,
                    "cat_beta": 0.95,
                    "cat_ridge": 0.05,
                    "variance_floor": 1e-12,
                    "factor_dtype": "bfloat16",
                    "update_inactive": False,
                },
            },
            "observations": [
                {"step": 2, "val_token_accuracy": 0.1, "elapsed_seconds": 2.0,
                 "execution_flops_proxy": 200.0, "cat_warmup_end": True},
                {"step": 10, "val_token_accuracy": 0.2, "elapsed_seconds": 10.0,
                 "execution_flops_proxy": 700.0},
            ],
        }]

        with tempfile.TemporaryDirectory() as temp:
            path = write_html_report(rows, runs, Path(temp), [])
            content = path.read_text(encoding="utf-8")

        self.assertIn("Warmup endpoint", content)
        self.assertIn("Mechanism audit", content)
        self.assertIn("CAT estimator", content)
        self.assertIn("Requested a_t", content)
        self.assertIn("FLOPs to target", content)
        self.assertIn("Realised FLOP proxy", content)
        self.assertIn("0.70x", content)

    def test_research_audit_keeps_diagnostics_separate_and_quantified(self):
        rows = [{
            "method": "cat",
            "active_fraction": 0.1,
            "status": "GPU",
            "seed_count": 2,
            "val_token_accuracy_mean": 0.2,
            "dense_equivalent_flops_mean": 1000.0,
            "execution_flops_proxy_mean": 700.0,
            "cumulative_exact_parameter_fraction_mean": 0.1,
        }]
        runs = [{
            "label": "cat",
            "summary": {"config": {"data": "missing-data", "method": "cat"},
                        "hardware": {"parameter_count": 1000},
                        "final": {"tokens": 1000, "val_tokens": 100}},
        }]
        research_runs = []
        for beta1, accuracy in ((0.0, 0.1377), (0.9, 0.1374)):
            research_runs.append({
                "label": "cat",
                "summary": {
                    "config": {"method": "cat", "optimizer": "adamw", "seed": 0,
                                "active_fraction": 0.1, "beta1": beta1, "beta2": 0.95,
                                "update_inactive": False, "rank": 1, "cat_beta": 0.95,
                                "refresh_interval": 32},
                    "final": {"step": 200, "tokens": 2000, "val_token_accuracy": accuracy,
                              "execution_flops_proxy": 1400, "dense_equivalent_flops": 2000,
                              "estimator_bytes": 0},
                    "timing": {"wall_seconds": 40.0},
                },
                "observations": [],
            })
        research_runs.append({
            "label": "cat",
            "summary": {
                "config": {"method": "cat", "optimizer": "adamw", "seed": 0,
                            "active_fraction": 0.1, "beta1": 0.9, "beta2": 0.95,
                            "update_inactive": True, "rank": 1, "cat_beta": 0.95,
                            "refresh_interval": 32},
                "final": {"step": 200, "tokens": 2000, "val_token_accuracy": 0.0503,
                          "execution_flops_proxy": 1400, "dense_equivalent_flops": 2000,
                          "estimator_bytes": 4434296832},
                "timing": {"wall_seconds": 67.0},
            },
            "observations": [],
        })

        audit = build_research_audit(rows, runs, research_runs)

        self.assertEqual(len(audit["benchmark_rows"]), 1)
        self.assertEqual(audit["flop_accounting"][0]["requested_active_fraction"], 0.1)
        self.assertEqual(audit["flop_accounting"][0]["realised_flop_ratio"], 0.7)
        self.assertIn("same AdamW moments", audit["answers"][2]["answer"])
        self.assertEqual(audit["estimator"]["enabled_screen"]["final_accuracy"], 0.0503)
        self.assertEqual({group["family"] for group in audit["groups"]}, {"optimiser", "fraction", "estimator"})
        self.assertTrue(all("requested_active_fraction" in record for record in audit["records"]))

        with tempfile.TemporaryDirectory() as temp:
            path = write_html_report(rows, runs, Path(temp), [], research_runs)
            content = path.read_text(encoding="utf-8")

        self.assertIn("Research answers", content)
        self.assertIn("Interactive research plots", content)
        self.assertIn("data-tab='optimiser'", content)
        self.assertIn("data-tab='estimator'", content)
        self.assertIn("data-tab='selector'", content)
        self.assertNotIn("caption>Momentum diagnostic screen", content)
        self.assertNotIn("caption>Estimator diagnostic screen", content)
        self.assertIn("Realised execution FLOP proxy relative to dense", content)
        self.assertIn("AdamW moment screen: final accuracy versus wall time", content)
        self.assertIn("Estimator screen: final accuracy versus wall time", content)
        self.assertIn("0.70x", content)

        markdown = render_markdown_report(rows, [], audit)
        self.assertIn("## Research answers", markdown)
        self.assertNotIn("### Momentum diagnostic screen", markdown)
        self.assertNotIn("### Estimator diagnostic screen", markdown)


if __name__ == "__main__":
    unittest.main()
