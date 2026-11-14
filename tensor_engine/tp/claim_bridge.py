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


TRAINED_READER_OPEN = ("trained readers (the fresh-reader CLT, claims.NETWORK_JOINT_READOUT_CLT, covers step 0): "
                       "claim-backed only for phi = id, one SGD step, Gaussian init "
                       "(claims.TRAINED_READER_TRANSCRIPT); results of the gpt-pro answer p33 (unverified) without a claim: iid rows "
                       "with differentiable responses (Thm 1), "
                       "damping-free or shrinking-eps Adam (Thm 5.1), the non-Gaussian law at Adam eps of the "
                       "gradient's order (Thm 5.2), shared-matrix pairs (Thm 3), step counts growing with width "
                       "(Counterexample 9.3); the limit carries the Adam cases pathwise, checked against execution "
                       "only")

# Mathematical limit rules not yet backed by a single-source claim/proof.
NOT_BRIDGED = (
    "gaussian.py:GaussianMatrix._apply_unit - Gaussian conditional covariance (unclaimed; unproved)",
    "gaussian.py:GaussianMatrix._zdot - transpose/Z-dot correction (unclaimed; unproved)",
    "nulltest.py:threshold - self-normalized tail bound (unclaimed; unproved)",
    "nulltest.py:resolution_floor - resolution-floor formula (unclaimed; unproved)",
    "nulltest.py:Resolution.level - epoch error spending (unclaimed; unproved)",
    "select.py:topk_mask - lexicographic top-k limit (unclaimed; unproved)",
    "series.py:bilinear - joint Gaussian fluctuation law and global-variable parity (unclaimed; unproved; "
    "SUM_OF_MEAN_PLUS_NOISE proves only the second-moment identity); " + TRAINED_READER_OPEN,
    "series.py:smooth - truncated-series asymptotics (unclaimed; unproved)",
    "tape.py:Tape._summed - joint Gaussian fluctuation law and global-variable parity (unclaimed; unproved; "
    "SUM_OF_MEAN_PLUS_NOISE proves only the second-moment identity); " + TRAINED_READER_OPEN,
    "tape.py:Tape._radial - normaliser radial identity and full-series VJP (unclaimed; unproved; checked against "
    "autograd of the executed norm)",
    "tape.py:Tape._weighted - a weighted sum's weights gradient from the normaliser's radial moment (unclaimed; "
    "unproved; checked against the executed gradient)",
    "updates.py:AdamRunning.push - optimizer damping-series asymptotics (unclaimed; unproved)",
    "updates.py:newton_schulz_core - finite-rank polynomial update algebra (unclaimed; unproved)",
    "updates.py:polar_core - finite-rank polar factor algebra (unclaimed; unproved; checked against the full polar "
    "factor)",
    "updates.py:AdamPairs.apply - entrywise-update integral limit (unclaimed; unproved)",
)

# Finite-computation and estimation choices are not mathematical limit facts.
NUMERICAL_POLICY = (
    "series truncation windows and parity-component caps",
    "Monte Carlo sample counts, null-test error-budget values, and numerical tolerances (estimation policy)",
    "the weighted-sum conditioning bound tape.CONDITION (numerical policy)",
    "unreachable-width and unphysical-step cutoffs (diagnostic policy)",
    "optimizer filters and Newton--Schulz coefficients (read through calculus and newton_schulz)",
    "primitive values and derivatives (read through Primitive.limit and torch.func)",
)


__all__ = ["NOT_BRIDGED", "NUMERICAL_POLICY", "gaussian_weight_power", "sum_power"]
