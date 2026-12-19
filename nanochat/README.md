[CAT home](../README.md) / nanochat · [Experiment code](../code/) · [Workbook](../document/)

# CAT for GPT pretraining

What happens if a transformer computes gradients for just some of its weight matrices and predicts the rest? This adaptation of [Karpathy’s nanochat](https://github.com/karpathy/nanochat) explores that question with a low-rank Gaussian model.

[**Read the WikiText-2 results**](outputs/real_wikitext2_long_20260920/report/results.md) · [How to read the report](docs/VALIDATION.md) · [Method](docs/METHOD.md) · [Provenance](docs/PROVENANCE.md)

The [CAT controller](nanochat/cat.py) lives here alongside the [GPT model](nanochat/gpt.py) and [training loop](scripts/train.py). This implementation runs independently of the [main experiment suite](../code/).

## Run a small example

Use Python 3.10 or newer. The following commands start at the repository root in a Bash shell and use synthetic text. No GPU or external dataset is required.

```bash
cd nanochat
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,report]'
python -m scripts.prepare_data --source demo --output data/demo
python -m scripts.train --config configs/smoke.json --data data/demo --out-dir outputs/smoke --method cat --cat-closure matrix --active-fraction 0.5 --update-inactive
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell. Use fresh data and output directories for a new example.

The [smoke configuration](configs/smoke.json) runs 12 CPU updates. It starts with four full observations. Steps 5–7 and 9–11 use selected matrices. Steps 8 and 12 refresh the model with full observations. Open `outputs/smoke/summary.json` and check `status`, `final.partial_steps` and `final.covariance_rank`. The step log is in `outputs/smoke/metrics.jsonl`.

To run the tests, generation, checkpoint and comparison checks together, see [CPU testing](docs/CPU_TESTING.md).

## Follow the prediction

1. In [`begin_step`](nanochat/cat.py), the controller chooses which parameters need exact gradients before the forward pass.
2. The [trainer](scripts/train.py) accumulates gradients over the minibatches and removes any loss scaling.
3. In [`complete_step`](nanochat/cat.py), the controller uses the fitted model to estimate missing gradients for eligible matrices. It updates its statistics from exact observations only.

The [method notes](docs/METHOD.md) connect these functions to the [workbook example](../document/README.md#start-with-one-step).

## Read the saved runs

The [WikiText-2 report](outputs/real_wikitext2_long_20260920/report/results.md) contains two different comparisons. The main AdamW runs vary the active layers and training horizon with prediction switched off. The separate Muon reference uses matrix selection and enables prediction for its partial CAT runs. The CPU example above also enables prediction.

Download the [interactive report](outputs/real_wikitext2_long_20260920/report/results.html) and open it locally to explore the plots. For your own run, see the [single-GPU instructions](docs/RUNNING.md) and [benchmark protocol](docs/BENCHMARKS.md).
