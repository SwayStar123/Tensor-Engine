"""The gate's power rule (`Check.underpowered`) against its closed-form null: a check whose exponent sits `SHIFT` off on
a closed side passes resolved no more often than `false_pass_rate`, which stays below 1 - POWER at the operating points.
The closed form rests on two facts about the shipped gate, checked here at their edges: at an estimated standard error
c sigma it resolves exactly where c <= nu / lam, and passes exactly where the error stays within the closed edge plus
k c sigma; both measured from the band's actual closed edge (a bound's slack and lift included; a deviation's cap is
its claim, like a bound's open side)."""
from __future__ import annotations

import math
from dataclasses import replace

import pytest
from scipy import integrate, optimize, stats

from tensor_engine.bounds import UPPER, Bound
from tensor_engine.validate import ERROR_RATE, POWER, SHIFT, SMALL_SIZES, Check, Deviation, t_ppf

SEEDS = 12
SIGMA = 0.05        # the true standard error: the departure is a few of them
EDGE = 1e-6         # a step across an edge, far below its value's scale


def _lam(k: float, df: float) -> float:
    """The noncentrality at which the gate's one-sided test at quantile k has `POWER`."""
    return optimize.brentq(lambda ncp: stats.nct.sf(k, df, ncp) - POWER, k, 2 * k + 16)


def pass_rate(nu: float, df: float, level: float, one_sided: bool = False) -> float:
    """The chance of a resolved pass of a check ``nu`` true standard errors beyond its closed edge, c^2 df its
    estimated over its true variance (chi-square on ``df``): E[1{c <= nu / lam} Phi(k c - nu)]."""
    k = t_ppf(1 - level / (1 if one_sided else 2), df)
    scale = math.sqrt(df)
    return integrate.quad(lambda c: stats.chi.pdf(c * scale, df) * scale * stats.norm.cdf(k * c - nu),
                          0, nu / _lam(k, df), limit=200)[0]


def false_pass_rate(df: float, level: float, one_sided: bool = False) -> float:
    """`pass_rate` at its worst over the unknown spread (``nu``), bracketed on a geometric grid then refined."""
    grid = [10 ** (e / 16) for e in range(-32, 33)]
    rates = [pass_rate(nu, df, level, one_sided) for nu in grid]
    at = rates.index(max(rates))
    worst = optimize.minimize_scalar(lambda nu: -pass_rate(nu, df, level, one_sided), method="bounded",
                                     bounds=(grid[max(at - 1, 0)], grid[min(at + 1, len(grid) - 1)]))
    return -worst.fun


@pytest.mark.parametrize("seeds", (2, 3, 8, 12, 64, 512))
@pytest.mark.parametrize("tests", (1, 131, 1000))
def test_the_false_pass_rate_stays_below_one_minus_power(seeds, tests):
    assert 0 < false_pass_rate(seeds - 1, ERROR_RATE / tests) < 1 - POWER


TWO_SIDED = Check("delta", "x", 0.0, 0.0, SIGMA, SEEDS)
BOUNDED = replace(TWO_SIDED, bound=Bound(UPPER, "a bound", lift=0.05, slack=0.1))   # closed above at allowance + 0.15
CAPPED = replace(TWO_SIDED, expected=Deviation("delta", "x", UPPER, "a capped fall", cap=0.6))  # open below to -0.6


@pytest.mark.parametrize("check", (TWO_SIDED, BOUNDED, CAPPED), ids=("two-sided", "upper bound", "capped deviation"))
def test_the_gate_resolves_and_passes_exactly_where_the_closed_form_says(check):
    level, df = ERROR_RATE, SEEDS - 1
    k = t_ppf(check._quantile(level), df)
    high = check.band(SMALL_SIZES)[1]
    nu = (SHIFT - high) / SIGMA
    c = nu / _lam(k, df)        # the resolution edge, in estimated standard errors
    at = replace(check, measured=high)
    assert replace(at, se=c * SIGMA).power(SHIFT - high, level) == pytest.approx(POWER)
    assert replace(at, se=c * SIGMA * (1 - EDGE)).underpowered(SMALL_SIZES, level) is None
    assert replace(at, se=c * SIGMA * (1 + EDGE)).underpowered(SMALL_SIZES, level) is not None
    inside = replace(at, se=c * SIGMA / 2)
    assert replace(inside, measured=high + k * c * SIGMA / 2 - EDGE).failure(SMALL_SIZES, level) is None
    assert replace(inside, measured=high + k * c * SIGMA / 2 + EDGE).failure(SMALL_SIZES, level) is not None


def test_a_closed_edge_a_shift_out_admits_it_at_any_seed_count():
    wide = replace(BOUNDED, bound=replace(BOUNDED.bound, slack=SHIFT))
    assert "admits a" in wide.underpowered(SMALL_SIZES, ERROR_RATE)
