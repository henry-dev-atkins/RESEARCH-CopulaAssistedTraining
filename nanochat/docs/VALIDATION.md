[CAT home](../../README.md) / [nanochat](../README.md) / Saved report

# Reading the WikiText-2 report

[**Markdown tables**](../outputs/real_wikitext2_long_20260920/report/results.md) · [Interactive HTML](../outputs/real_wikitext2_long_20260920/report/results.html) · [CSV](../outputs/real_wikitext2_long_20260920/report/results.csv) · [JSON](../outputs/real_wikitext2_long_20260920/report/results.json)

These files describe a saved single-GPU experiment. Download the HTML and open it locally for the plots. The Markdown tables are the quickest way to inspect the runs on GitHub.

## What changed between runs?

| Report section | Seeds | What varied |
| --- | --- | --- |
| Baseline and CAT treatments | 0, 1 | AdamW with a dense baseline or a selected suffix of layers. The partial runs disabled the estimator and skipped inactive updates. The training horizon also changed. |
| Nanochat reference | 0, 1, 2 | Muon with auxiliary AdamW. The partial runs used matrix selection and enabled the Gaussian estimator. |
| Research answers | Diagnostic runs | Individual settings for the selector, estimator and optimiser. See `research_audit` in the JSON. |

Compare the [AdamW settings](../configs/runner/primary_full_variants.json), [Muon settings](../configs/runner/nanochat_reference_variants.json) and [diagnostic variants](../configs/runner/cat_research_variants.json) with the [base configuration](../configs/benchmark_local_5090.json). The same method label can appear with different settings for `update_inactive` and `cat_closure`.

## Reading a row

The report’s **Mechanism audit** gives the training horizon and estimator status for the primary rows. These runs used different token budgets.

| AdamW run | Steps | Tokens | Exact fraction over the run |
| --- | ---: | ---: | ---: |
| Dense | 500 | 8,192,000 | 100.0% |
| 50% of layers requested | 750 | 12,288,000 | 61.5% |
| 10% of layers requested | 1,200 | 19,660,800 | 34.1% |

A request for half the layers becomes 61.5% of parameter gradients computed exactly across the run. Layer sizes, parameters that stay active, warm-up and full refresh steps all contribute to the difference.

**Final accuracy** measures top-1 next-token accuracy on the validation data. **Wall time** includes setup, validation and checkpoint work. The **FLOP proxy** estimates arithmetic from the recorded activity. A ratio in the proxy column describes the work per token relative to dense training. Compare the totals alongside the token counts. `N/A` means the report has no value for that field.

## What is included

The archive contains the four report files linked above. Run directories, training checkpoints and the original verification logs are separate. To check the implementation in your own environment, see [CPU testing](CPU_TESTING.md). For timing and comparison rules, see the [benchmark protocol](BENCHMARKS.md).
