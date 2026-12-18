"""Temporal firewall facts must come from observed trajectory boundaries."""

from cat.estimators.temporal_fill import TemporalFillEstimator


def test_unexecuted_estimator_does_not_claim_a_passing_firewall() -> None:
    """An estimator cannot report facts about operations it has not observed."""

    estimator = object.__new__(TemporalFillEstimator)
    estimator.dimension = 4

    report = estimator.report()

    assert "temporal_fill_truth_firewall_passed" not in report
    assert "dormant_truth_exposed_to_cat_count" not in report
    assert "dormant_truth_read_by_estimator_count" not in report
    assert "dormant_truth_read_by_optimizer_count" not in report
    assert "dormant_truth_written_to_output_count" not in report
    assert "dense_exact_gradient_materialised_count" not in report
