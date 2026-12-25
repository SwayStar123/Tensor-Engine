"""The gate's power rule (`Check.underpowered`) against its closed-form null (`validate.false_pass_rate`): a check that
passes resolved admits an exponent `SHIFT` off no more often than that rate, which stays below 1 - POWER."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from tensor_engine.validate import ERROR_RATE, POWER, SHIFT, SMALL_SIZES, Check, false_pass_rate, gate

RUNS = 2000
MISCOUNT = 1e-6     # the chance a simulated share exceeds its bound at the null's own rate


@pytest.mark.parametrize("seeds", (2, 3, 8, 12, 37, 64, 512))
@pytest.mark.parametrize("tests", (1, 42, 131, 1000))
def test_the_false_pass_rate_stays_below_one_minus_power(seeds, tests):
    assert 0 < false_pass_rate(seeds - 1, ERROR_RATE / tests) < 1 - POWER


# the spreads and seed counts at which the allowance-only rule passed a half-unit shift 18%, 33% and 96% of the time
@pytest.mark.parametrize("allowance, sd, seeds", ((SMALL_SIZES, 0.30, 8), (SMALL_SIZES, 0.60, 32), (0.49, 0.20, 12)))
def test_the_gate_passes_a_half_unit_shift_no_more_often_than_its_null(allowance, sd, seeds):
    slopes = np.random.default_rng(0).normal(SHIFT, sd, (RUNS, seeds))
    passed = sum(gate([Check("delta", "x", 0.0, float(run.mean()), float(run.std(ddof=1) / math.sqrt(seeds)), seeds)],
                      allowance) == ([], []) for run in slopes)
    assert passed <= stats.binom.isf(MISCOUNT, RUNS, false_pass_rate(seeds - 1, ERROR_RATE))


def test_the_false_pass_rate_is_attained_at_its_worst_spread():
    """The rate is the gate's own, not a loose bound: at the spread maximising it (found on a grid here), the simulated
    share of resolved passes sits within its binomial range of the rate."""
    seeds, allowance = 12, SMALL_SIZES
    rate = false_pass_rate(seeds - 1, ERROR_RATE)
    shares = {}
    for sd in np.geomspace(0.1, 0.6, 12):
        slopes = np.random.default_rng(1).normal(SHIFT, sd, (RUNS, seeds))
        shares[sd] = sum(gate([Check("delta", "x", 0.0, float(run.mean()), float(run.std(ddof=1) / math.sqrt(seeds)),
                                     seeds)], allowance) == ([], []) for run in slopes)
    low, high = stats.binom.ppf(MISCOUNT, RUNS, rate), stats.binom.isf(MISCOUNT, RUNS, rate)
    assert max(shares.values()) <= high
    assert max(shares.values()) >= 0.8 * low, shares     # a 12-point grid sits within 20% of the supremum
