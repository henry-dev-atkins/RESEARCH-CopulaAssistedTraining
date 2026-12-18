"""CPU checks for strict ordinary FLOP section reconciliation."""

import pytest

from cat.recording import CANONICAL_SECTION_IDS
from experiments.metrics.flops import reduce_calculated_flops


@pytest.mark.parametrize(
                        ("extra", "error"),
                        [
                            (None, None),
                            (("loss", 0), None),
                            (("loss", 1), "extra"),
                            (("loss", -1), "checked int64"),
                            (("loss", True), "checked int64"),
                            (("loss", 1.0), "checked int64"),
                            (("loss", 2**63), "checked int64"),
                            (("unknown", 0), "canonical"),
                            (("unknown", 1), "canonical"),
                            ],
                        )
def test_subset_reconciles_every_supplied_section(
                                                 extra: tuple[str, object] | None,
                                                 error: str | None,
                                                 ) -> None:
    """Validate supplied extras and retain only explicitly supplied zero sections."""
    sections = {"forward": 3}
    if extra is not None:
        sections[extra[0]] = extra[1]
    row = {
            "global_step": 0,
            "operation_flops": {"op": 3},
            "operation_sections": {"op": "forward"},
            "section_flops": sections,
            "step_flops": 3,
            "physical_norm_flops": 0,
            }
    if error is not None:
        with pytest.raises(ValueError, match=error):
            reduce_calculated_flops([row], applicable_sections=("forward",), training_flops=3)
    else:
        result = reduce_calculated_flops([row], applicable_sections=("forward",), training_flops=3)
        assert result.steps[0]["section_flops"] == sections
        assert "select_active" not in result.steps[0]["section_flops"]
        assert result.training_flops == 3


def test_all_canonical_sections_remain_unchanged() -> None:
    """Reconcile a complete row without changing any section fact."""
    sections = {section: index for index, section in enumerate(CANONICAL_SECTION_IDS)}
    operations = {f"op_{section}": count for section, count in sections.items()}
    owners = {f"op_{section}": section for section in sections}
    total = sum(sections.values())
    row = {"global_step": 0, "operation_flops": operations, "operation_sections": owners,
           "section_flops": sections, "step_flops": total, "physical_norm_flops": 0}
    result = reduce_calculated_flops([row], applicable_sections=CANONICAL_SECTION_IDS, training_flops=total)
    with pytest.raises(TypeError):
        result.steps[0]["step_flops"] = 0
    assert result.steps[0]["section_flops"] == sections
    assert result.steps[0]["operation_flops"] == operations
    assert result.steps[0]["operation_sections"] == owners
    assert result.steps[0]["step_flops"] == total
    assert result.training_flops == total
