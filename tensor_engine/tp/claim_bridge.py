"""Claim-backed exponents used by the Tensor Programs calculator."""
from __future__ import annotations

from fractions import Fraction

from ..claims import MLP_GAUSSIAN_PROCESS_LIMIT, SUM_OF_MEAN_PLUS_NOISE


def sum_power(power: int, *, zero_mean: bool) -> Fraction:
    """Power contributed by sums over ``power`` growing dimensions."""
    term = 1 if zero_mean else 0
    channel = "noise" if zero_mean else "mean"
    return Fraction(power) * SUM_OF_MEAN_PLUS_NOISE.coef(term, "size") / \
        SUM_OF_MEAN_PLUS_NOISE.coef(term, channel)


def gaussian_weight_power(power: int = 1) -> Fraction:
    """Positive power cancelled by a Gaussian weight's fan-in normalisation."""
    return Fraction(power) * MLP_GAUSSIAN_PROCESS_LIMIT.coef(0, "fan_in")


# Numerical analysis policy is not mathematical limit data. These settings remain deliberately outside claims.
NOT_BRIDGED = (
    "series truncation windows and parity-component caps (finite computation policy)",
    "Monte Carlo sample counts, null-test error budgets, and numerical tolerances (estimation policy)",
    "unreachable-width and unphysical-step cutoffs (diagnostic policy)",
    "optimizer filters and Newton--Schulz coefficients (read through calculus and newton_schulz)",
    "primitive values and derivatives (read through Primitive.limit and torch.func)",
)


__all__ = ["NOT_BRIDGED", "gaussian_weight_power", "sum_power"]
