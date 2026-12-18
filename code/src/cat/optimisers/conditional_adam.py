"""Conditional-variance Adam sparse-update semantics."""

from __future__ import annotations

from .adamw import _AdamTensorOptimiser


class ConditionalAdamOptimiser(_AdamTensorOptimiser):
    """Apply Adam using conditional dormant second moments."""

    update_rule_name = "conditional_adam"
    require_conditional_variance = True
