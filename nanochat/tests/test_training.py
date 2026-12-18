"""Small CPU integration gates for the real trainer, data and CAT controller.

These tests exercise only four optimization steps, with no downloads or CUDA.
Run ``python -m pytest tests/test_training.py -q`` in the installed environment.
"""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from nanochat.data import ByteTokenizer, TokenData, write_token_split
from nanochat.optim import build_optimizer
from scripts.train import TrainConfig, lr_multiplier, run, schedule_optimizer, validate_config


@pytest.fixture
def token_data(tmp_path):
    folder = tmp_path / "data"
    folder.mkdir()
    tokenizer = ByteTokenizer()
    meta = {"format_version": 1, "dtype": "<u2", "vocab_size": tokenizer.vocab_size,
            "tokenizer": {"name": "byte", "eos_id": tokenizer.eos_id}, "splits": {}}
    for split in ("train", "val", "test"):
        documents = [f"{split} record {i}: the red boat is beside the blue lamp.\n" for i in range(8)]
        meta["splits"][split] = write_token_split(folder / f"{split}.bin", documents, tokenizer)
    (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return folder


def config_for(data, out, **overrides):
    config = TrainConfig(
        data=str(data), out_dir=str(out), method="dense", optimizer="adamw",
        device="cpu", dtype="float32", steps=4, batch_size=1, accumulation_steps=1,
        sequence_len=8, n_layer=1, n_embd=32, n_head=2, n_kv_head=2,
        activation_checkpointing=True, logit_chunk_size=5,
        learning_rate=1e-3, aux_learning_rate=1e-3,
        rank=2, warmup_steps=1, refresh_interval=2, factor_dtype="float32",
        cat_closure="matrix",
        selector="random", eval_every=2, eval_batches=1, save_every=2,
        log_every=1, deterministic=True, cpu_threads=1,
    )
    config = replace(config, **overrides)
    validate_config(config)
    return config


def load_last(folder):
    return torch.load(Path(folder) / "last.pt", map_location="cpu", weights_only=False)


def assert_nested_equal(first, second, path="state"):
    """Exact state comparison, including NumPy and torch random generators."""
    if isinstance(first, torch.Tensor):
        torch.testing.assert_close(first, second, rtol=0, atol=0, msg=path)
    elif isinstance(first, np.ndarray):
        np.testing.assert_array_equal(first, second, err_msg=path)
    elif isinstance(first, dict):
        assert first.keys() == second.keys(), path
        for key in first:
            assert_nested_equal(first[key], second[key], f"{path}.{key}")
    elif isinstance(first, (list, tuple)):
        assert type(first) is type(second) and len(first) == len(second), path
        for index, (left, right) in enumerate(zip(first, second)):
            assert_nested_equal(left, right, f"{path}[{index}]")
    else:
        assert first == second, path


def test_adamw_accepts_zero_first_moment_as_a_float():
    model = torch.nn.Linear(4, 4)

    optimizer = build_optimizer(model, "adamw", 1e-3, 0.1, beta1=0, beta2=0.95)

    assert optimizer.param_groups[0]["betas"] == (0.0, 0.95)


def test_nanochat_reference_lr_schedule_has_warmup_plateau_and_warmdown():
    config = TrainConfig(
        optimizer="muon",
        optimizer_profile="nanochat_reference",
        lr_schedule="nanochat_reference",
        steps=100,
        lr_warmup_steps=10,
        lr_warmdown_fraction=0.65,
        final_lr_fraction=0.05,
    )
    validate_config(config)

    assert lr_multiplier(0, config) == pytest.approx(0.1)
    assert lr_multiplier(9, config) == pytest.approx(1.0)
    assert lr_multiplier(10, config) == pytest.approx(1.0)
    assert lr_multiplier(35, config) == pytest.approx(1.0)
    assert lr_multiplier(99, config) == pytest.approx(0.05)


def test_nanochat_reference_schedule_updates_muon_momentum_and_weight_decay():
    config = TrainConfig(
        optimizer="muon",
        optimizer_profile="nanochat_reference",
        lr_schedule="nanochat_reference",
        steps=100,
        lr_warmup_steps=10,
        lr_warmdown_fraction=0.65,
        final_lr_fraction=0.05,
        muon_momentum=0.97,
        muon_momentum_final=0.90,
        muon_momentum_warmup_steps=10,
        weight_decay=0.28,
        weight_decay_schedule="cosine",
    )
    validate_config(config)
    optimizer = type("Optimizer", (), {"param_groups": [{
        "kind": "muon", "initial_lr": 0.02, "lr": 0.02,
        "momentum": 0.95, "weight_decay": 0.28,
    }]})()

    schedule_optimizer(optimizer, 0, config)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.002)
    assert optimizer.param_groups[0]["momentum"] == pytest.approx(0.85)
    assert optimizer.param_groups[0]["weight_decay"] == pytest.approx(0.28)

    schedule_optimizer(optimizer, 99, config)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.001)
    assert optimizer.param_groups[0]["momentum"] == pytest.approx(0.90)
    assert optimizer.param_groups[0]["weight_decay"] == pytest.approx(0.0)


def test_all_active_cat_matches_dense_trainer(token_data, tmp_path):
    dense_config = config_for(token_data, tmp_path / "dense", steps=3)
    cat_config = replace(dense_config, out_dir=str(tmp_path / "all_active"),
                         method="cat", active_fraction=1.0)
    dense_summary, cat_summary = run(dense_config), run(cat_config)
    dense, cat = load_last(dense_config.out_dir), load_last(cat_config.out_dir)
    for key in ("model", "optimizer", "data_state", "torch_rng", "tokens", "step"):
        assert_nested_equal(dense[key], cat[key], key)
    assert dense_summary["final"]["val_loss"] == cat_summary["final"]["val_loss"]
    assert cat_summary["final"]["actual_active_fraction"] == 1.0
    assert cat_summary["final"]["estimator_bytes"] == 0


def test_benchmark_can_disable_checkpoint_writes(token_data, tmp_path):
    config = config_for(token_data, tmp_path / "no-checkpoints", steps=1,
                        save_checkpoints=False, save_every=1)
    run(config)
    assert not list(Path(config.out_dir).glob("*.pt"))
    assert not list(Path(config.out_dir).glob("*.pt.tmp"))


def test_layer_closure_covers_prefix_with_average_active_budget(token_data, tmp_path):
    config = config_for(token_data, tmp_path / "layer", method="cat", active_fraction=0.5,
                        n_layer=4, cat_closure="layer", selector="cyclic",
                        warmup_steps=0, refresh_interval=0)
    summary = run(config)
    rows = [json.loads(line) for line in (Path(config.out_dir) / "metrics.jsonl").read_text().splitlines()
            if json.loads(line).get("step", 0) > 0]

    assert [len(row["active_layers"]) for row in rows] == [2, 1, 1, 4]
    assert summary["final"]["partial_steps"] == 3
    assert summary["final"]["full_steps"] == 1


def test_execution_flops_proxy_is_cumulative_across_cat_masks(token_data, tmp_path):
    config = config_for(
        token_data,
        tmp_path / "cumulative-flops",
        method="cat",
        active_fraction=0.1,
        n_layer=4,
        cat_closure="layer",
        selector="cyclic",
        warmup_steps=0,
        refresh_interval=4,
        steps=5,
        eval_every=5,
        save_checkpoints=False,
    )
    summary = run(config)
    rows = [json.loads(line) for line in (Path(config.out_dir) / "metrics.jsonl").read_text().splitlines()
            if json.loads(line).get("step", 0) > 0]
    flops = [row["execution_flops_proxy"] for row in rows]

    assert rows[3]["full_exact"] is True
    assert rows[4]["full_exact"] is False
    assert flops == sorted(flops)
    expected_increment = int(
        2 * config.batch_size * config.sequence_len * config.accumulation_steps
        * summary["hardware"]["parameter_count"]
        * (2 + rows[4]["actual_active_fraction"])
    )
    assert flops[4] - flops[3] == expected_increment
    assert summary["final"]["execution_flops_proxy"] == flops[-1]


def test_cat_records_validation_at_warmup_end(token_data, tmp_path):
    config = config_for(
        token_data,
        tmp_path / "warmup-end",
        method="cat",
        active_fraction=0.5,
        steps=4,
        warmup_steps=2,
        eval_every=4,
        save_checkpoints=False,
    )

    run(config)
    rows = [json.loads(line) for line in (Path(config.out_dir) / "metrics.jsonl").read_text().splitlines()]
    warmup_rows = [row for row in rows if row.get("cat_warmup_end")]

    assert len(warmup_rows) == 1
    assert warmup_rows[0]["step"] == config.warmup_steps
    assert "val_token_accuracy" in warmup_rows[0]


@pytest.mark.parametrize("method", ["dense", "cat"])
def test_resume_mid_horizon_reproduces_uninterrupted_training(token_data, tmp_path, monkeypatch, method):
    uninterrupted_config = config_for(token_data, tmp_path / "uninterrupted",
                                      method=method, active_fraction=0.5)
    halfway = tmp_path / "step_2.pt"
    real_save = torch.save

    def retain_midpoint(state, filename, *args, **kwargs):
        real_save(state, filename, *args, **kwargs)
        if (isinstance(state, dict) and state.get("step") == 2
                and Path(filename).name == "last.pt.tmp"):
            # Serialize now: state_dict tensors alias live parameters, so retaining
            # the Python dict would silently turn this into a final-step snapshot.
            real_save(state, halfway)

    with monkeypatch.context() as patch:
        patch.setattr(torch, "save", retain_midpoint)
        uninterrupted_summary = run(uninterrupted_config)
    assert halfway.exists()
    halfway_state = torch.load(halfway, map_location="cpu", weights_only=False)
    assert halfway_state["step"] == 2
    assert halfway_state["config"]["steps"] == 4  # same LR horizon before and after resume

    resumed_config = replace(uninterrupted_config, out_dir=str(tmp_path / "resumed"),
                             resume=str(halfway))
    resumed_summary = run(resumed_config)
    full, resumed = load_last(uninterrupted_config.out_dir), load_last(resumed_config.out_dir)
    for key in ("model", "optimizer", "scaler", "cat", "data_state", "torch_rng",
                "python_rng", "numpy_rng", "step", "tokens", "best_val"):
        assert_nested_equal(full[key], resumed[key], key)
    assert uninterrupted_summary["final"]["val_loss"] == resumed_summary["final"]["val_loss"]
    if method == "cat":
        assert full["cat"]["partial_steps"] > 0
        assert full["cat"]["rank"] > 0  # exercise fitting and subsequent conditional completion

    # Test the next actual batch, rather than relying only on matching saved metadata.
    full_data = TokenData(token_data, 8, 1, 0)
    resumed_data = TokenData(token_data, 8, 1, 999)
    full_data.load_state_dict(full["data_state"])
    resumed_data.load_state_dict(resumed["data_state"])
    for expected, actual in zip(full_data.next_numpy_batch(), resumed_data.next_numpy_batch()):
        np.testing.assert_array_equal(expected, actual)


def test_accumulation_matches_same_examples_in_one_batch(token_data, tmp_path):
    # The sampler draws independent starts from its own RNG. A size-two draw
    # must match two successive size-one draws before comparing optimizer paths.
    batch_sampler = TokenData(token_data, 8, 2, 1337)
    micro_sampler = TokenData(token_data, 8, 1, 1337)
    for _ in range(3):
        batch = batch_sampler.next_numpy_batch()
        first, second = micro_sampler.next_numpy_batch(), micro_sampler.next_numpy_batch()
        for index in (0, 1):
            np.testing.assert_array_equal(batch[index], np.concatenate((first[index], second[index])))

    batched_config = config_for(token_data, tmp_path / "batch2", steps=3,
                                batch_size=2, accumulation_steps=1, optimizer="sgd",
                                beta1=0.0, learning_rate=0.03, grad_clip=10.0,
                                activation_checkpointing=False, logit_chunk_size=0)
    accumulated_config = replace(batched_config, out_dir=str(tmp_path / "accumulate2"),
                                 batch_size=1, accumulation_steps=2)
    run(batched_config)
    run(accumulated_config)
    batched, accumulated = load_last(batched_config.out_dir), load_last(accumulated_config.out_dir)
    assert batched["tokens"] == accumulated["tokens"] == 48
    for name, expected in batched["model"].items():
        # GEMM batching/reduction order can change FP32 roundoff; this test is
        # numerical equivalence, unlike exact replay of identical batch geometry.
        torch.testing.assert_close(expected, accumulated["model"][name],
                                   atol=2e-6, rtol=2e-5, msg=name)
    assert_nested_equal(batched["data_state"]["rng"], accumulated["data_state"]["rng"])


@pytest.mark.parametrize("method", ["dense", "cat"])
def test_resume_step_zero_replays_weights_and_deduplicates_existing_log(token_data, tmp_path, monkeypatch, method):
    config = config_for(token_data, tmp_path / "run", method=method)
    initial_checkpoint = tmp_path / "step_zero.pt"
    real_save = torch.save

    def retain_initial(state, filename, *args, **kwargs):
        real_save(state, filename, *args, **kwargs)
        if (isinstance(state, dict) and state.get("step") == 0
                and Path(filename).name == "best.pt.tmp"):
            real_save(state, initial_checkpoint)

    with monkeypatch.context() as patch:
        patch.setattr(torch, "save", retain_initial)
        uninterrupted_summary = run(config)
    uninterrupted = load_last(config.out_dir)
    assert initial_checkpoint.exists()
    log = Path(config.out_dir) / "metrics.jsonl"
    initial_row = json.loads(log.read_text().splitlines()[0])
    assert initial_row["step"] == 0
    # Reuse a real log containing later completed steps, a duplicate initial
    # record, and a torn trailing write. Recovery must retain one step-zero row.
    with log.open("a") as stream:
        stream.write(json.dumps(initial_row) + "\n")
        stream.write('{"step": 999, "tokens":')
    resumed_summary = run(replace(config, resume=str(initial_checkpoint)))
    resumed = load_last(config.out_dir)
    for key in ("model", "optimizer", "scaler", "cat", "data_state", "torch_rng",
                "python_rng", "numpy_rng", "step", "tokens", "best_val"):
        assert_nested_equal(uninterrupted[key], resumed[key], key)
    assert uninterrupted_summary["final"]["val_loss"] == resumed_summary["final"]["val_loss"]
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert [row["step"] for row in rows] == list(range(config.steps + 1))
    assert rows[0] == initial_row


def test_native_cpu_gradscaler_retry_replays_batches_and_cat_state(token_data, tmp_path, monkeypatch):
    """Inject an overflow into real gradients; use the native scaler skip path.

    CPU FP32 plus enabled GradScaler exercises retry orchestration without
    pretending to validate CUDA FP16 numerics. All forward/backward, optimizer,
    scaler, and CAT operations are actual PyTorch operations.
    """
    from nanochat.cat import CATController

    config = config_for(token_data, tmp_path / "clean", method="cat",
                        warmup_steps=2, refresh_interval=0, active_fraction=0.5,
                        accumulation_steps=2, max_amp_retries=2)
    native_scaler = torch.amp.GradScaler
    native_next_batch = TokenData.next_batch
    native_begin_step = CATController.begin_step

    def execute(configuration, inject_overflow):
        batches, selections, scalers = [], [], []

        class OneOverflowScaler(native_scaler):
            def __init__(self):
                super().__init__("cpu", enabled=True, init_scale=128.0, growth_interval=10000)
                self.calls = 0
                self.injected = False

            def unscale_(self, optimizer):
                # Warmup has fitted CAT by the third attempted update, so the
                # failure occurs during random partial acquisition/completion.
                if inject_overflow and self.calls == 2:
                    gradient = next(p.grad for group in optimizer.param_groups
                                    for p in group["params"] if p.grad is not None)
                    gradient.fill_(float("inf"))
                    self.injected = True
                self.calls += 1
                return super().unscale_(optimizer)

        def scaler_factory(*args, **kwargs):
            scaler = OneOverflowScaler()
            scalers.append(scaler)
            return scaler

        def observe_batch(self, device):
            batch = native_next_batch(self, device)
            if self.split == "train":
                batches.append(tuple(tensor.detach().clone() for tensor in batch))
            return batch

        def observe_selection(self, step):
            result = native_begin_step(self, step)
            selections.append((step, self.active_names))
            return result

        with monkeypatch.context() as patch:
            patch.setattr(torch.amp, "GradScaler", scaler_factory)
            patch.setattr(TokenData, "next_batch", observe_batch)
            patch.setattr(CATController, "begin_step", observe_selection)
            summary = run(configuration)
        return load_last(configuration.out_dir), summary, batches, selections, scalers[0]

    clean, clean_summary, clean_batches, clean_selections, clean_scaler = execute(config, False)
    retried_config = replace(config, out_dir=str(tmp_path / "overflow"))
    retried, retried_summary, retry_batches, retry_selections, retry_scaler = execute(retried_config, True)
    assert retry_scaler.injected
    assert clean_scaler.get_scale() == 128.0
    assert retry_scaler.get_scale() == 64.0
    for key in ("model", "optimizer", "cat", "data_state", "torch_rng", "python_rng",
                "numpy_rng", "tokens", "step", "best_val", "exact_parameter_observations"):
        assert_nested_equal(clean[key], retried[key], key)
    assert clean["cat"]["partial_steps"] > 0
    assert clean_summary["final"]["val_loss"] == retried_summary["final"]["val_loss"]
    assert len(clean_batches) == 8 and len(retry_batches) == 10
    assert_nested_equal(clean_batches[:6], retry_batches[:6], "initial_batches")
    assert_nested_equal(retry_batches[4:6], retry_batches[6:8], "overflow_batch_replay")
    assert_nested_equal(clean_batches[6:], retry_batches[8:], "remaining_batches")
    assert retry_selections == clean_selections[:3] + clean_selections[2:]
    rows = [json.loads(line) for line in (Path(retried_config.out_dir) / "metrics.jsonl").read_text().splitlines()]
    assert [row["amp_retries"] for row in rows if row["step"] > 0] == [0, 0, 1, 0]
