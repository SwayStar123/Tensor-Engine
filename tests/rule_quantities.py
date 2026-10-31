"""Quantities of an op read off its rule set (shared by the claim tests)."""
from tensor_engine.primitives.norm import L2_SHIFT
from tensor_engine.rulelang.semantics import quantity


def l2_shift(op):
    """The norm's unit-L2 shift (its rule set's `L2_SHIFT`)."""
    return quantity(L2_SHIFT, op)
