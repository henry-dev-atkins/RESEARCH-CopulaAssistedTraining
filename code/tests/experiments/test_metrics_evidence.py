"""Focused contracts for language-activity evidence materialisation."""

from types import SimpleNamespace

import torch

import pytest

from experiments.metrics.evidence import _json_scalar, _materialise_language_activity, language_activity_row
from experiments.measurements import UnifiedMeasurements


def test_json_scalar_rejects_unsupported_values() -> None:
    """Unsupported evidence objects fail instead of becoming repr strings."""

    with pytest.raises(TypeError, match="unsupported value type"):
        _json_scalar(object())


def test_language_activity_rejects_non_integer_step_identity() -> None:
    """Language evidence must preserve the exact caller step identity."""

    workload = SimpleNamespace(metadata={"protocol_id": "other"}, model=SimpleNamespace())
    with pytest.raises(ValueError, match="global_step"):
        language_activity_row(workload, (), selection=None, global_step=1.5)


def test_language_activity_materialises_joined_selection_row() -> None:
    workload = SimpleNamespace(
        metadata={
            "protocol_id": "transformer_wikitext2",
            "route_id": "transformer_wikitext2__cat",
            "selector_unit": "transformer_natural_component",
            "eligible_attention_head_count": 2,
            "eligible_ffn_block_count": 1,
        },
        model=SimpleNamespace(),
    )
    selection = SimpleNamespace(
        diagnostics=SimpleNamespace(
            unit_ids=("layer:0:attention_head:0", "layer:0:ffn_block:0"),
            selected_unit_ids=("layer:0:attention_head:0",),
            selected_unit_mask_device=torch.tensor([1.0, 0.0]),
        )
    )

    pending = language_activity_row(
        workload,
        (torch.zeros((1, 3)),),
        selection=selection,
        global_step=4,
    )
    assert pending is not None
    materialised = _materialise_language_activity(pending)

    assert materialised["global_step"] == 4
    assert materialised["token_count"] == 3
    assert materialised["active_attention_head_fraction"] == 0.5
    assert materialised["active_ffn_block_fraction"] == 0.0


def test_host_language_activity_stays_pending_until_join() -> None:
    recorder = object.__new__(UnifiedMeasurements)
    recorder._language_activity_rows = []
    recorder._require_unsealed_diagnostic = lambda: None
    workload = SimpleNamespace(
        metadata={
            "protocol_id": "transformer_wikitext2",
            "route_id": "transformer_wikitext2__cat",
            "selector_unit": "transformer_natural_component",
            "eligible_attention_head_count": 1,
            "eligible_ffn_block_count": 0,
        },
        model=SimpleNamespace(),
    )
    selection = SimpleNamespace(
        diagnostics=SimpleNamespace(
            unit_ids=("layer:0:attention_head:0",),
            selected_unit_ids=("layer:0:attention_head:0",),
            selected_unit_mask_device=(1.0,),
        )
    )

    recorder.record_language_activity(
        workload,
        (torch.zeros((1, 2)),),
        selection=selection,
        global_step=0,
    )

    assert "materialised_activity" not in recorder._language_activity_rows[0]


def test_materialised_language_activity_rejects_out_of_range_fractions() -> None:
    """Pre-materialised rows must obey the same fraction bounds as joined rows."""

    row = {
        "materialised_activity": {
            "format_version": "cat_language_activity_step_v1",
            "row_id": 0,
            "global_step": 0,
            "token_count": 1,
            "active_attention_head_fraction": 1.5,
            "active_ffn_block_fraction": 0.0,
            "active_expert_block_fraction": None,
            "active_expert_route_fraction": None,
            "moe_reroute_fraction": None,
            "moe_load_cv_pre_reroute": None,
            "moe_load_cv_post_reroute": None,
            "expert_token_assignments": None,
        }
    }

    with pytest.raises(ValueError, match="fraction"):
        _materialise_language_activity(row)
