"""Concrete measurement products and pure quality reducers."""

from .flops import FlopReduction, reduce_calculated_flops

__all__ = [
    "FlopReduction",
    "reduce_calculated_flops",
]
