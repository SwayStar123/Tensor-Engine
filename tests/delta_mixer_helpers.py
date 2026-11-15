"""Helpers shared by the delta-rule mixer tests."""
from tensor_engine.parameterization import PRODUCT_COEFFICIENTS


def coefficients(rule) -> tuple:
    """The rule's coefficients: everything the optimiser group and init execute."""
    return tuple(getattr(rule, c) for c in (*PRODUCT_COEFFICIENTS, "one_minus_beta1", "one_minus_beta2"))
