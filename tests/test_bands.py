"""Calibration of every band family in `tests.bands`: under its null the band rejects at 1 - LEVEL (each count checked
against its exact binomial interval at LEVEL), a planted shift of SHIFT standard errors makes it fire with at least
POWER, and ``tests`` bands Bonferroni-split keep the family-wise rate at the level. Every draw comes from held-out seeds
(SEED, k), used nowhere else."""
import math

import numpy as np
import pytest
from scipy import stats

from tests import bands
from tests.slope_null import LEVEL, POWER

SEED = 20261125     # held-out: (SEED, k) seeds no other test draws from
ALPHA = 1 - LEVEL   # one band's false-reject rate
NULL = 20000        # analytic-band replicates: 60 expected rejections, an exact interval that tells 0.003 from 0.006
EMPIRICAL = 10000   # replicates of a band computed from each replicate's draws: tells 0.003 from 0.009
POWERED = 2000      # replicates of a power check: tells POWER from 0.97
SHIFT = 6           # planted shift in standard errors: power ~ Phi(SHIFT - z) = 0.9988 > POWER at n >= 64
# a scale statistic's SE grows with it, so its shift is planted in log: a factor exp(SHIFT x its relative SE)


def rng(k: int) -> np.random.Generator:
    return np.random.default_rng([SEED, k])


def at_rate(fires, rate: float, checks: int) -> None:
    """The count of ``fires`` lies in its exact binomial interval at ``rate`` (two-sided, LEVEL over ``checks``)."""
    fires = np.asarray(fires)
    lo, hi = stats.binom.interval(1 - ALPHA / checks, fires.size, rate)
    assert lo <= fires.sum() <= hi, f"{fires.sum()} of {fires.size} fired, {rate} expects [{lo:.0f}, {hi:.0f}]"


def powered(fires, checks: int) -> None:
    """The count of ``fires`` is not below a POWER detector's (one-sided exact binomial, LEVEL over ``checks``)."""
    fires = np.asarray(fires)
    least = stats.binom.ppf(ALPHA / checks, fires.size, POWER)
    assert fires.sum() >= least, f"{fires.sum()} of {fires.size} fired, power {POWER} expects >= {least:.0f}"


def outside(values, band) -> np.ndarray:
    lo, hi = band
    return (values < lo) | (values > hi)


def per_replicate(band, *draws) -> np.ndarray:
    """``band`` of each replicate's draws (rows): the shipped call, once per replicate."""
    return np.array([band(*rows) for rows in zip(*draws)])


# laws with known mean and sd: Gaussian (t exact), Student t5 (heavy tails), exponential (skewed)
LAWS = {"gaussian": (lambda g, shape: g.standard_normal(shape), 0.0, 1.0),
        "t5": (lambda g, shape: g.standard_t(5, shape), 0.0, math.sqrt(5 / 3)),
        "exponential": (lambda g, shape: g.exponential(1.0, shape), 1.0, 1.0)}
# skewed draws only at n = 1024: `bands.mean`'s CLT error is O(1/n) in their skewness
MEAN_NULL = [("gaussian", 8), ("t5", 64), ("t5", 1024), ("exponential", 1024)]
MEAN_POWER = [("t5", 64), ("exponential", 1024)]


def test_mean_rejects_at_the_level_and_fires_on_a_shift():
    for k, (law, n) in enumerate(MEAN_NULL):
        draw, mu, _ = LAWS[law]
        x = draw(rng(k), (EMPIRICAL, n))
        at_rate(np.abs(x.mean(1) - mu) > per_replicate(bands.mean, x), ALPHA, len(MEAN_NULL))
    for k, (law, n) in enumerate(MEAN_POWER):
        draw, mu, sd = LAWS[law]
        x = draw(rng(10 + k), (POWERED, n))
        powered(np.abs(x.mean(1) + SHIFT * sd / math.sqrt(n) - mu) > per_replicate(bands.mean, x), len(MEAN_POWER))


def test_mean_rel_rejects_at_the_level_and_fires_on_a_shift():
    n = 1024
    x = rng(20).exponential(1.0, (EMPIRICAL, n))
    at_rate(np.abs(x.mean(1) - 1) > per_replicate(bands.mean_rel, x) * x.mean(1), ALPHA, 1)
    x = rng(21).exponential(1.0, (POWERED, n)) * (1 + SHIFT / math.sqrt(n))
    powered(np.abs(x.mean(1) - 1) > per_replicate(bands.mean_rel, x) * x.mean(1), 1)


def pair(law: str, g: np.random.Generator, shape) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Correlated (num, den) draws, their true ratio of means and the ratio's SE times sqrt(n) (delta method, exact
    moments): a Gaussian pair at correlation 0.6, or exponentials sharing a summand (num = e1 + e2, den = e2 + e3)."""
    if law == "gaussian":
        g1, g2 = g.standard_normal((2, *shape))
        return 2 + 0.5 * (0.6 * g1 + 0.8 * g2), 1 + 0.5 * g1, 2.0, math.sqrt(0.25 - 2 * 2 * 0.15 + 4 * 0.25)
    e1, e2, e3 = g.exponential(1.0, (3, *shape))
    return e1 + e2, e2 + e3, 1.0, math.sqrt(2 - 2 + 2) / 2


RATIO_NULL = [("gaussian", 256), ("exponential", 1024)]


def test_ratio_rejects_at_the_level_and_fires_on_a_shift():
    for k, (law, n) in enumerate(RATIO_NULL):
        num, den, r, sd = pair(law, rng(30 + k), (EMPIRICAL, n))
        at_rate(np.abs(num.mean(1) / den.mean(1) - r) > per_replicate(bands.ratio, num, den), ALPHA, len(RATIO_NULL))
    n = 256
    num, den, r, sd = pair("gaussian", rng(33), (POWERED, n))
    powered(np.abs(num.mean(1) / den.mean(1) + SHIFT * sd / math.sqrt(n) - r) > per_replicate(bands.ratio, num, den), 1)


def test_ratio_rel_rejects_at_the_level_and_fires_on_a_shift():
    n = 1024
    num, den, r, sd = pair("exponential", rng(40), (EMPIRICAL, n))
    estimate = num.mean(1) / den.mean(1)
    at_rate(np.abs(estimate - r) > per_replicate(bands.ratio_rel, num, den) * estimate, ALPHA, 1)
    num, den, r, sd = pair("exponential", rng(41), (POWERED, n))
    num = num * (1 + SHIFT * sd / (r * math.sqrt(n)))
    estimate = num.mean(1) / den.mean(1)
    powered(np.abs(estimate - r) > per_replicate(bands.ratio_rel, num, den) * estimate, 1)


def test_gaussian_mean_rejects_at_the_level_and_fires_on_a_shift():
    for k, n in enumerate((64, 1024)):
        m = 2 * rng(50 + k).standard_normal((NULL, n)).mean(1)
        at_rate(np.abs(m) > bands.gaussian_mean(n, 2.0), ALPHA, 2)
        powered(np.abs(m[:POWERED] + SHIFT * 2 / math.sqrt(n)) > bands.gaussian_mean(n, 2.0), 2)


def test_second_moment_rel_rejects_at_the_level_and_fires_on_a_shift():
    """Gaussian draws (kurtosis 3) at n = 256 and 1024, uniform draws (kurtosis 9/5) at n = 64."""
    cases = [(lambda g, s: g.standard_normal(s), 3.0, 256), (lambda g, s: g.standard_normal(s), 3.0, 1024),
             (lambda g, s: g.uniform(-math.sqrt(3), math.sqrt(3), s), 9 / 5, 64)]
    for k, (draw, kurtosis, n) in enumerate(cases):
        x = draw(rng(60 + k), (NULL, n))
        half = bands.second_moment_rel(n, kurtosis)
        at_rate(np.abs((x ** 2).mean(1) - 1) > half, ALPHA, len(cases))
        planted = math.exp(SHIFT * math.sqrt((kurtosis - 1) / n))
        powered(np.abs((planted * x[:POWERED] ** 2).mean(1) - 1) > half, len(cases))


def test_moment_rel_rejects_at_the_level_and_fires_on_a_shift():
    """Gaussian |x|^p at p = 1 (n = 64, 1024) and p = 2 (n = 1024)."""
    for k, (p, n) in enumerate([(1, 64), (1, 1024), (2, 1024)]):
        x = np.abs(rng(70 + k).standard_normal((NULL, n))) ** p
        exact = 2 ** (p / 2) * math.gamma((p + 1) / 2) / math.sqrt(math.pi)
        half = bands.moment_rel(n, p)
        at_rate(np.abs(x.mean(1) / exact - 1) > half, ALPHA, 3)
        powered(np.abs(x[:POWERED].mean(1) / exact * math.exp(SHIFT * half / bands.z()) - 1) > half, 3)


def test_std_and_variance_ratios_reject_at_the_level_and_fire_on_a_shift():
    for k, n in enumerate((8, 64, 1024)):
        s = rng(80 + k).standard_normal((NULL, n)).std(1, ddof=1)
        at_rate(outside(s, bands.std_ratio(n)), ALPHA, 6)
        at_rate(outside(s ** 2, bands.variance_ratio(n)), ALPHA, 6)
        if n >= 64:     # SEs of s and s^2 over sigma: 1 / sqrt(2 (n - 1)) and sqrt(2 / (n - 1))
            powered(outside(s[:POWERED] * math.exp(SHIFT / math.sqrt(2 * (n - 1))), bands.std_ratio(n)), 4)
            powered(outside(s[:POWERED] ** 2 * math.exp(SHIFT * math.sqrt(2 / (n - 1))), bands.variance_ratio(n)), 4)


def correlated(g: np.random.Generator, rho: float, n: int, replicates: int) -> np.ndarray:
    """Pearson r of each replicate's n Gaussian pairs at correlation rho."""
    a, b = g.standard_normal((2, replicates, n))
    b = rho * a + math.sqrt(1 - rho ** 2) * b
    a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))


def test_correlation_rejects_at_the_level_and_fires_on_a_shift():
    cases = [(0.0, 16), (0.6, 16), (0.0, 256), (0.6, 256)]
    for k, (rho, n) in enumerate(cases):
        at_rate(outside(correlated(rng(90 + k), rho, n, NULL), bands.correlation(n, rho)), ALPHA, len(cases))
        planted = math.tanh(math.atanh(rho) + SHIFT / math.sqrt(n - 3))
        powered(outside(correlated(rng(95 + k), planted, n, POWERED), bands.correlation(n, rho)), len(cases))


def test_proportion_rejects_at_the_level_and_fires_on_a_shift():
    """n p (1 - p) = 2500 and 900: the normal approximation's operating points."""
    cases = [(0.5, 10000), (0.1, 10000)]
    for k, (p, n) in enumerate(cases):
        g = rng(100 + k)
        half = bands.proportion(n, p)
        at_rate(np.abs(g.binomial(n, p, 5 * NULL) / n - p) > half, ALPHA, len(cases))
        planted = p + SHIFT * math.sqrt(p * (1 - p) / n)
        powered(np.abs(g.binomial(n, planted, POWERED) / n - p) > half, len(cases))


@pytest.mark.parametrize("tests", [2, 5])
def test_bonferroni_keeps_the_family_wise_rate_at_the_level(tests):
    """``tests`` independent bands per replicate, each at its Bonferroni share: the family rejects at
    1 - (1 - ALPHA / tests)^tests <= ALPHA, for a z band, a tuple band and a t band from the draws."""
    family = 1 - (1 - ALPHA / tests) ** tests
    g = rng(110 + tests)
    n = 64
    x = g.standard_normal((tests, NULL, n))
    at_rate(np.any(np.abs(x.mean(2)) > bands.gaussian_mean(n, 1.0, tests), axis=0), family, 3)
    at_rate(np.any(outside(x.std(2, ddof=1), bands.std_ratio(n, tests)), axis=0), family, 3)
    y = g.standard_normal((tests, EMPIRICAL, n))
    halves = np.array([per_replicate(lambda row: bands.mean(row, tests), rows) for rows in y])
    at_rate(np.any(np.abs(y.mean(2)) > halves, axis=0), family, 3)


@pytest.mark.parametrize("call, problem", [
    (lambda: bands.mean([[1.0, 2.0], [3.0, 4.0]]), "1-D"),
    (lambda: bands.mean([1.0]), "at least 2"),
    (lambda: bands.mean([1.0, float("nan")]), "non-finite"),
    (lambda: bands.ratio([1.0, 2.0, 3.0], [1.0, 2.0]), "differ in length"),
    (lambda: bands.ratio([1.0, 2.0], [1.0, -1.0]), "zero denominator"),
    (lambda: bands.mean_rel([1.0, -1.0]), "nonzero"),
    (lambda: bands.correlation(3), ">= 4"),
    (lambda: bands.correlation(10, 1.0), "|rho| < 1"),
    (lambda: bands.std_ratio(1), ">= 2"),
    (lambda: bands.second_moment_rel(10, 0.5), "at least 1"),
    (lambda: bands.moment_rel(10, 2, "laplace"), "Gaussian"),
    (lambda: bands.proportion(10, 0.0), "(0, 1)"),
    (lambda: bands.z(0), "positive int"),
    (lambda: bands.z(1, 1.0), "(0, 1)"),
])
def test_malformed_inputs_fail_naming_the_problem(call, problem):
    with pytest.raises(AssertionError, match=problem.replace("(", r"\(").replace(")", r"\)").replace("|", r"\|")):
        call()


def test_the_checks_fire_on_a_band_at_another_level_and_on_an_underpowered_shift():
    for replicates in (NULL, EMPIRICAL):
        m = rng(120).standard_normal((replicates, 64)).mean(1)
        for level in (0.99, 0.9995):
            with pytest.raises(AssertionError, match="fired"):
                at_rate(np.abs(m) > bands.gaussian_mean(64, 1.0, level=level), ALPHA, 1)
    with pytest.raises(AssertionError, match="fired"):
        powered(np.abs(m[:POWERED] + 4 / math.sqrt(64)) > bands.gaussian_mean(64, 1.0), 1)
