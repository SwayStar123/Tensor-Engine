"""`premise_checks.cantelli_mean_test`, the one-sided test of a negative mean: its size, simulated at the draws a
check takes (`NONNEGATIVE_SEEDS`), stays within its level under skewed zero-mean laws up to skewness 13, among them
rare large positive values whose all-negative samples a sign or Student test rejects; skewness 33 needs twice the
draws; its power is high against a clear negative mean, low within one draw's spread, and 1 where the draws reject
the alternative themselves; draws all equal never reject."""
import math

import numpy as np
import pytest

from tensor_engine.premise_checks import NONNEGATIVE_SEEDS, POWER, cantelli_mean_test, cantelli_p
from tensor_engine.validate import ERROR_RATE

TRIALS = 20000

ZERO_MEAN = {   # skewed zero-mean laws: n draws from rng
    "rare large positive (0.9: -1, 0.1: +9)": lambda rng, n: np.where(rng.random(n) < 0.9, -1.0, 9.0),
    "rarer larger positive (0.99: -1, 0.01: +99)": lambda rng, n: np.where(rng.random(n) < 0.99, -1.0, 99.0),
    "centred exponential": lambda rng, n: rng.exponential(1.0, n) - 1.0,
    "centred lognormal, sigma 1.25 (skewness 13)": lambda rng, n: rng.lognormal(0.0, 1.25, n) - math.exp(0.78125),
    "centred gamma, shape 0.2": lambda rng, n: rng.gamma(0.2, 1.0, n) - 0.2,
    "normal": lambda rng, n: rng.standard_normal(n),
}


@pytest.mark.parametrize("law", ZERO_MEAN)
@pytest.mark.parametrize("level", [ERROR_RATE, ERROR_RATE / 8])
def test_the_size_is_within_the_level_under_skewed_zero_mean_laws(law, level):
    """At the check's draws, refuted at most at the level, three binomial sds over it."""
    rng = np.random.default_rng(0)
    refuted = sum(cantelli_p(ZERO_MEAN[law](rng, NONNEGATIVE_SEEDS)) < level for _ in range(TRIALS))
    assert refuted / TRIALS <= level + 3 * math.sqrt(level * (1 - level) / TRIALS), (law, refuted)


def test_a_skewness_of_33_needs_twice_the_draws():
    """Centred lognormal, sigma 1.5: over the level at the check's draws, within it at twice as many (the scope
    `cantelli_mean_test` states)."""
    rng = np.random.default_rng(0)

    def rate(n):
        draws = (rng.lognormal(0.0, 1.5, n) - math.exp(1.125) for _ in range(TRIALS))
        return sum(cantelli_p(x) < ERROR_RATE for x in draws) / TRIALS
    band = 3 * math.sqrt(ERROR_RATE * (1 - ERROR_RATE) / TRIALS)
    assert rate(NONNEGATIVE_SEEDS) > ERROR_RATE and rate(2 * NONNEGATIVE_SEEDS) <= ERROR_RATE + band


def test_the_power_is_high_against_a_clear_negative_mean_and_low_within_one_spread():
    """Unit-spread draws: a mean of -3 (17 standard errors at 32 draws; Cantelli rejects at 0.01 beyond 10) is
    detected, a mean of -0.1 is not."""
    values = np.random.default_rng(1).standard_normal(NONNEGATIVE_SEEDS)
    assert cantelli_mean_test(values, -3.0).power(ERROR_RATE) >= POWER
    assert cantelli_mean_test(values, -0.1).power(ERROR_RATE) < POWER


def test_draws_far_above_the_alternative_are_conclusive_whatever_their_spread():
    """Unit-spread draws of mean +3 reject a mean of -0.1 themselves: their non-rejection is evidence (power 1)."""
    values = np.random.default_rng(1).standard_normal(NONNEGATIVE_SEEDS) + 3.0
    assert cantelli_p(values) == 1.0 and cantelli_mean_test(values, -0.1).power(ERROR_RATE) == 1.0


def test_draws_all_equal_read_no_variance_and_never_reject():
    values = -np.ones(NONNEGATIVE_SEEDS)
    assert cantelli_p(values) == 1.0 and cantelli_mean_test(values, -1.0).power(ERROR_RATE) == 0.0
