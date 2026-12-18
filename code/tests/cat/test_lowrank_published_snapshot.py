"""CPU checks for named LowRank snapshots and their published digest."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from cat.common import CATConfigurationError
from cat.estimators.lowrank_diagonal import (
    LOWRANK_OBSERVE_F64_FIELDS, LOWRANK_OBSERVE_I64_FIELDS,
    LOWRANK_QUERY_F64_FIELDS, LOWRANK_QUERY_I64_FIELDS,
    LowRankDiagonalEstimator, validate_lowrank_state_record,
)
from cat.options import EstimatorOptions, LowRankOptions, PSDOptions
from experiments.outputs import _state_digest, write_scientific_snapshot, write_snapshot_index
from experiments.config import load_and_validate_config
from experiments.workloads import scientific_snapshot_writer
from experiments.workloads._reference import optimizer_options
from cat.optimisers.schedule import resolve_learning_rate
from tests.cat.test_lowrank_state import _state_record


def _owner(observations: int) -> LowRankDiagonalEstimator:
    """Create a CPU-owned estimator state without constructing native runtime."""

    record = _state_record()
    owner = object.__new__(LowRankDiagonalEstimator)
    owner.dimension = 4
    owner.r_max = 1
    owner.options = EstimatorOptions(name="lowrank_diagonal", lowrank=LowRankOptions(r_max=1), psd=PSDOptions(d_max=1e6))
    owner.runtime = SimpleNamespace(device=torch.device("cpu"), active_set_regime="may_be_partial",
                                    warmup_steps_configured=2)
    owner.expected_warmup_observations_device = torch.tensor(2, dtype=torch.int64)
    owner.observation_count_device = torch.tensor(observations, dtype=torch.int64)
    owner.observation_history_capacity = 2
    owner.factor_width = torch.tensor(0 if observations == 0 else 1, dtype=torch.int32)
    owner.fatal_estimator_status = torch.tensor(0, dtype=torch.int32)
    owner.rank_projection_block_fidelity = torch.tensor(1, dtype=torch.uint8)
    for name in ("mu", "D", "U_storage",
                 "history_count", "history_pending_index", "history_epoch", "history_sequence_base",
                 "history_sequence", "history_negative_rows"):
        setattr(owner, name, record[name].clone())
    if observations == 0:
        owner.mu.zero_()
        owner.D.zero_()
        owner.U_storage.zero_()
    owner.observe_i64 = torch.zeros(len(LOWRANK_OBSERVE_I64_FIELDS), dtype=torch.int64)
    owner.observe_f64 = torch.zeros(len(LOWRANK_OBSERVE_F64_FIELDS), dtype=torch.float64)
    owner.query_i64 = torch.zeros(len(LOWRANK_QUERY_I64_FIELDS), dtype=torch.int64)
    owner.query_f64 = torch.zeros(len(LOWRANK_QUERY_F64_FIELDS), dtype=torch.float64)
    for index, name in enumerate(("write_conditional_variance", "write_unconditional_variance",
                                  "write_conditional_trace", "write_unconditional_trace", "write_rb_gain")):
        setattr(owner, name, index == 0)
    owner.observe_operation_facts = torch.zeros(32, dtype=torch.int64)
    owner.observe_i64[0] = min(observations, 2)
    owner.observe_i64[1] = max(observations - 2, 0)
    owner.observe_i64[2] = max(observations - 1, 0)
    return owner


FLAGS = tuple(name for name in LOWRANK_QUERY_I64_FIELDS
              if name.endswith("_applicable") or name == "solve_clamp_fraction_fidelity")


@pytest.mark.parametrize("observations", [0, 1, 3])
def test_snapshot_writer_publishes_owned_named_facts(tmp_path: Path, observations: int) -> None:
    """Publish actual snapshot state and retain even inapplicable scalar facts."""

    owner = _owner(observations)
    if observations == 3:
        owner.observe_i64[3] = 1
        for index in range(4, len(LOWRANK_OBSERVE_I64_FIELDS)):
            owner.observe_i64[index] = index + 1
        for index, name in enumerate(LOWRANK_QUERY_I64_FIELDS):
            owner.query_i64[index] = index % 2 if name in FLAGS else index + 1
        owner.observe_f64.copy_(torch.arange(1, len(LOWRANK_OBSERVE_F64_FIELDS) + 1, dtype=torch.float64) / 2)
        owner.query_f64.copy_(torch.arange(1, len(LOWRANK_QUERY_F64_FIELDS) + 1, dtype=torch.float64) / 3)
    state = owner.snapshot_state()
    for names, values in ((LOWRANK_OBSERVE_I64_FIELDS, owner.observe_i64),
                          (LOWRANK_QUERY_I64_FIELDS, owner.query_i64),
                          (LOWRANK_OBSERVE_F64_FIELDS, owner.observe_f64),
                          (LOWRANK_QUERY_F64_FIELDS, owner.query_f64)):
        for name, value in zip(names, values.tolist(), strict=True):
            assert state[name] == value
            assert type(state[name]) is (bool if name in FLAGS else type(value))
    for name in ("observe_i64", "observe_f64", "query_i64", "query_f64"):
        assert name not in state
    for names in (LOWRANK_OBSERVE_I64_FIELDS, LOWRANK_QUERY_I64_FIELDS):
        assert all(type(state[name]) is (bool if name in FLAGS else int) for name in names)
    for names in (LOWRANK_OBSERVE_F64_FIELDS, LOWRANK_QUERY_F64_FIELDS):
        assert all(type(state[name]) is float for name in names)
    model = torch.nn.Linear(2, 1)
    entry = write_scientific_snapshot(tmp_path, name="owned", step=0, epoch=0,
                                     producer_result="result", producer_config="config",
                                     producer_resolved_toml_sha256="0" * 64,
                                     scientific_state={"model_state": model.state_dict(), "estimator_state": state},
                                     evaluation_role="test")
    write_snapshot_index(tmp_path, [entry])
    payload = torch.load(tmp_path / entry.path, map_location="cpu", weights_only=True)
    index = json.loads((tmp_path / "snapshots" / "index.json").read_text(encoding="utf-8"))
    assert index["snapshots"][0]["estimator_state_sha256"] == _state_digest(payload["estimator_state"])
    owner.mu.fill_(99)
    owner.observe_i64.fill_(99)
    assert state["mu"][0].item() != 99
    assert state[LOWRANK_OBSERVE_I64_FIELDS[0]] == min(observations, 2)


@pytest.mark.parametrize("raw", [3.0, float("nan"), float("inf")])
def test_candidate_receipt_preserves_bits(raw: float) -> None:
    """Stage 16 owns all three recorded float64 bit patterns."""

    owner = _owner(3)
    owner.fatal_estimator_status.fill_(11)
    owner.observe_operation_facts[6] = 16
    owner.observe_operation_facts[7] = 1
    values = torch.tensor([2_000_000.0, raw, float("inf")], dtype=torch.float64)
    for slot, bits in zip((8, 30, 31), values.view(torch.int64)):
        owner.observe_operation_facts[slot] = bits
    state = owner.snapshot_state()
    assert state["observe_failure_stage_code"] == 16
    assert state["observe_failure_stage"] == "candidate_diagonal_above_limit"
    assert state["observe_failure_row"] == 1
    for name, expected in zip(("observe_failure_candidate_diagonal", "observe_failure_raw_marginal",
                               "observe_failure_factor_mass"), values.view(torch.int64)):
        assert state[name].device.type == "cpu" and state[name].dtype == torch.float64
        assert state[name].shape == () and state[name].view(torch.int64).item() == expected.item()


def test_nonfinite_failure_has_no_receipt() -> None:
    """Stage 14 carries no fabricated row or values."""

    owner = _owner(3)
    owner.fatal_estimator_status.fill_(11)
    owner.observe_operation_facts[6] = 14
    state = owner.snapshot_state()
    assert state["observe_failure_stage"] == "nonfinite_candidate_diagonal"
    for name in ("observe_failure_row", "observe_failure_candidate_diagonal",
                 "observe_failure_raw_marginal", "observe_failure_factor_mass"):
        assert state[name] is None


@pytest.mark.parametrize("damage", ["missing", "boolean", "raw", "unknown_stage", "bad_name"])
def test_snapshot_validator_rejects_malformed_named_facts(damage: str) -> None:
    """Malformed scalar telemetry and receipt identity are rejected."""

    state = _owner(3).snapshot_state()
    if damage == "missing":
        del state[LOWRANK_OBSERVE_I64_FIELDS[0]]
    elif damage == "boolean":
        state[LOWRANK_OBSERVE_I64_FIELDS[0]] = True
    elif damage == "raw":
        state["observe_i64"] = torch.zeros(22, dtype=torch.int64)
    elif damage == "unknown_stage":
        state["observe_failure_stage_code"] = 99
    else:
        state["observe_failure_stage"] = "incorrect"
    with pytest.raises(CATConfigurationError):
        validate_lowrank_state_record(state)


@pytest.mark.parametrize("flag", FLAGS)
@pytest.mark.parametrize("value", [0, 1])
def test_snapshot_publishes_boolean_flags(flag: str, value: int) -> None:
    """Every canonical flag retains its truth value as an exact Boolean."""
    owner = _owner(3)
    owner.query_i64[LOWRANK_QUERY_I64_FIELDS.index(flag)] = value
    result = owner.snapshot_state()[flag]
    assert type(result) is bool and result is bool(value)


@pytest.mark.parametrize("flag", FLAGS)
def test_snapshot_rejects_noncanonical_boolean_slot(flag: str) -> None:
    """Internal Boolean slots reject values outside zero and one."""
    owner = _owner(3)
    owner.query_i64[LOWRANK_QUERY_I64_FIELDS.index(flag)] = 2
    with pytest.raises(CATConfigurationError, match=flag):
        owner.snapshot_state()


@pytest.mark.parametrize("flag", FLAGS)
@pytest.mark.parametrize("invalid", [0, 1, None, "true"])
def test_validator_rejects_nonboolean_flag(flag: str, invalid: object) -> None:
    """Published flags must be exact Python Boolean values."""
    state = _owner(3).snapshot_state()
    for name in FLAGS:
        state[name] = bool(state[name])
    state[flag] = invalid
    with pytest.raises(CATConfigurationError, match=flag):
        validate_lowrank_state_record(state)


@pytest.mark.parametrize("damage", ["row", "dtype", "shape", "missing", "equal_limit", "below_limit"])
def test_validator_rejects_bad_candidate_receipt(damage: str) -> None:
    """Invalid stage-16 receipt fields fail with a specific configuration error."""
    owner = _owner(3)
    owner.fatal_estimator_status.fill_(11)
    owner.observe_operation_facts[6] = 16
    owner.observe_operation_facts[7] = 1
    owner.observe_operation_facts[8] = torch.tensor(2e6, dtype=torch.float64).view(torch.int64)
    state = owner.snapshot_state()
    if damage == "row":
        state["observe_failure_row"] = 4
        message = "failure row"
    else:
        name = "observe_failure_candidate_diagonal"
        message = "failure receipt" if damage in {"dtype", "shape", "missing"} else "candidate diagonal receipt"
        if damage == "dtype":
            state[name] = torch.tensor(2e6, dtype=torch.float32)
        elif damage == "shape":
            state[name] = torch.tensor([2e6], dtype=torch.float64)
        elif damage == "missing":
            del state[name]
        else:
            state[name] = torch.tensor(1e6 if damage == "equal_limit" else 1.0, dtype=torch.float64)
    with pytest.raises(CATConfigurationError, match=message):
        validate_lowrank_state_record(state)


def test_common_writer_uses_live_estimator_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The common writer persists the actual estimator, model and schedule metadata."""
    config = load_and_validate_config("configs/test-suite/linear_mnist/cat_ar0p1_lre_random_gradient_cpp/experiment.toml")
    model = torch.nn.Linear(2, 1)
    owner = _owner(3)
    calls = []
    original = owner.snapshot_state

    def snapshot() -> dict[str, object]:
        calls.append("snapshot")
        return original()

    monkeypatch.setattr(owner, "snapshot_state", snapshot)

    def runtime_getter() -> SimpleNamespace:
        calls.append("runtime")
        return SimpleNamespace(estimator=owner)

    writer = scientific_snapshot_writer(config=config, model=model, runtime_getter=runtime_getter,
                                        planned_optimizer_steps=33)
    entry = writer(result_dir=tmp_path, global_step=1, epoch=1, resolved_toml_sha256="a" * 64,
                   cumulative_training_wall_time_seconds=0.1)
    payload = torch.load(tmp_path / entry["path"], map_location="cpu", weights_only=True)
    index = json.loads((tmp_path / "snapshots" / "index.json").read_text(encoding="utf-8"))
    assert calls == ["runtime", "snapshot"]
    assert payload["estimator_state"]["observation_count"] == 3
    assert all(torch.equal(payload["model_state"][name], value) for name, value in model.state_dict().items())
    row = index["snapshots"][0]
    assert row["producer_config"] == Path(config.source_config).as_posix()
    assert row["producer_resolved_toml_sha256"] == "a" * 64
    assert row["estimator_state_sha256"] == entry["estimator_state_sha256"] == _state_digest(payload["estimator_state"])
    expected = [resolve_learning_rate(optimizer_options(config), completed_optimizer_steps=step,
                                      planned_optimizer_steps=33) for step in (0, 1)]
    assert [entry["learning_rate_current"], entry["learning_rate_next"]] == expected
    assert payload["schedule_metadata"] == {"learning_rate_current": expected[0], "learning_rate_next": expected[1]}
