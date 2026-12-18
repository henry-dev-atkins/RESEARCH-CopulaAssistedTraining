"""Model-dependent CAT budgets must be resolved after coordinate preparation."""

import pytest

from experiments.config import ConfigError, _validate_cat_cross_fields


@pytest.mark.parametrize("budget", ({"active_count": 7850}, {"active_ratio": 0.99999}))
def test_zero_conditional_adam_parser_defers_candidate_budget(budget: dict[str, object]) -> None:
    """A parser cannot infer dormant coordinates from a count or rounded ratio."""
    cat = dict(budget, estimator={"name": "zero"},
               selector={"name": "random_sparse_architectural", "unit": "linear_row"})
    _validate_cat_cross_fields(use_case={"protocol_id": "mnist_linear"}, cat=cat,
                              optimizer={"rule": "conditional_adam"}, training={})


@pytest.mark.parametrize("selector", ("max_var", "min_var"))
def test_zero_variance_selector_remains_invalid(selector: str) -> None:
    """A complete budget does not give Zero an unconditional variance."""
    with pytest.raises(ConfigError, match="variance selectors"):
        _validate_cat_cross_fields(
            use_case={"protocol_id": "mnist_linear"},
            cat={"active_ratio": 1.0, "estimator": {"name": "zero"},
                 "selector": {"name": selector, "unit": "linear_row"}},
            optimizer={"rule": "conditional_adam"}, training={})


def test_moe_parameter_closure_rejects_ratio_below_two_experts_per_layer() -> None:
    with pytest.raises(ConfigError, match="active_ratio >= 0.5"):
        _validate_cat_cross_fields(
            use_case={"protocol_id": "moe_wikitext2"},
            cat={
                "active_ratio": 0.25,
                "closure": "parameter",
                "estimator": {"name": "lowrank_diagonal"},
                "selector": {"name": "random", "unit": "expert"},
            },
            optimizer={"rule": "adamw"},
            training={},
        )
