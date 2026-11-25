"""Calibration of every band family in `tests.bands`: under its null the band rejects at 1 - LEVEL, and under a planted
shift of (q + 1) standard errors (q the band's quantile) it fires at the power its statistic's law gives the
correctly sized band; each firing count is checked against its exact binomial interval at LEVEL, so a band too wide or
too narrow fails. ``tests`` bands Bonferroni-split keep the family-wise rate at the level. Every draw comes from
held-out seeds (SEED, k), used nowhere else."""
import math
from dataclasses import dataclass
from functools import cache

import numpy as np
import pytest
from scipy import stats

from tests import bands
from tests.slope_null import LEVEL

SEED = 20261125     # held-out: (SEED, k) seeds no other test draws from
ALPHA = 1 - LEVEL   # one band's false-reject rate
NULL = 20000        # analytic-band replicates: 60 expected rejections, an exact interval that tells 0.003 from 0.006
EMPIRICAL = 10000   # replicates of a band computed from each replicate's draws: tells 0.003 from 0.009
Q = stats.norm.isf(ALPHA / 2)       # the normal quantile, derived here apart from `bands.z`
NORMAL_POWER = float(stats.norm.cdf(1) + stats.norm.cdf(-2 * Q - 1))    # |N(Q + 1, 1)| > Q: ~0.84


def rng(k: int) -> np.random.Generator:
    return np.random.default_rng([SEED, k])


def at_rate(fires, rate: float, checks: int) -> None:
    """The count of ``fires`` lies in its exact binomial interval at ``rate`` (two-sided, LEVEL over ``checks``)."""
    fires = np.asarray(fires)
    lo, hi = stats.binom.interval(1 - ALPHA / checks, fires.size, rate)
    assert lo <= fires.sum() <= hi, f"{fires.sum()} of {fires.size} fired, {rate:.4f} expects [{lo:.0f}, {hi:.0f}]"


@dataclass(frozen=True)
class Case:
    """Replicates of a statistic's deviation from its truth, the band's reach below and above the truth, and the rate
    at which the correctly sized band fires (ALPHA under the null, the law's power under a planted shift)."""
    label: str
    deviation: np.ndarray
    below: np.ndarray | float
    above: np.ndarray | float
    rate: float

    def fires(self, scale: float = 1.0) -> np.ndarray:
        return (self.deviation < -scale * self.below) | (self.deviation > scale * self.above)


def symmetric(label, deviation, half, rate) -> Case:
    return Case(label, deviation, half, half, rate)


def around(label, values, truth, band, rate) -> Case:
    lo, hi = band
    return Case(label, values - truth, truth - lo, hi - truth, rate)


def per_replicate(band, *draws) -> np.ndarray:
    """``band`` of each replicate's draws (rows): the shipped call, once per replicate."""
    return np.array([band(*rows) for rows in zip(*draws)])


def t_power(n: int) -> tuple[float, float]:
    """The t band's quantile at n - 1 df and the chance |T| exceeds it at a shift of quantile + 1 SEs (noncentral t:
    exact for Gaussian draws)."""
    q = stats.t.isf(ALPHA / 2, n - 1)
    return q, float(stats.nct.sf(q, n - 1, q + 1) + stats.nct.cdf(-q, n - 1, q + 1))


def shifted(label, deviation, half, se, n) -> list[Case]:
    """A t band's null case and its case at a planted shift of (quantile + 1) ``se`` (`t_power`)."""
    q, power = t_power(n)
    return [symmetric(label, deviation, half, ALPHA),
            symmetric(f"{label} shifted", deviation + (q + 1) * se, half, power)]


# laws with known mean and sd: Gaussian (t exact), Student t5 (heavy tails), exponential (skewed)
LAWS = {"gaussian": (lambda g, shape: g.standard_normal(shape), 0.0, 1.0),
        "t5": (lambda g, shape: g.standard_t(5, shape), 0.0, math.sqrt(5 / 3)),
        "exponential": (lambda g, shape: g.exponential(1.0, shape), 1.0, 1.0)}


@cache
def mean_cases() -> list[Case]:
    """Shifts where the noncentral t holds: Gaussian draws, t5 at large n; skewed draws only at n = 1024, null alone
    (`bands.mean`'s CLT error is O(1/n) in their skewness)."""
    cases = []
    for k, (law, n) in enumerate([("gaussian", 8), ("t5", 64), ("t5", 1024), ("exponential", 1024)]):
        draw, mu, sd = LAWS[law]
        x = draw(rng(k), (EMPIRICAL, n))
        half = per_replicate(bands.mean, x)
        label = f"{law} n={n}"
        cases += ([symmetric(label, x.mean(1) - mu, half, ALPHA)] if law == "exponential"
                  else shifted(label, x.mean(1) - mu, half, sd / math.sqrt(n), n))
    return cases


@cache
def mean_rel_cases() -> list[Case]:
    """Gaussian draws of mean 4 (null and shift, at n = 64), exponential draws at n = 1024 (null)."""
    n = 64
    x = 4 + rng(20).standard_normal((EMPIRICAL, n))
    cases = shifted("gaussian n=64", x.mean(1) - 4, per_replicate(bands.mean_rel, x) * x.mean(1), 1 / math.sqrt(n), n)
    x = rng(21).exponential(1.0, (EMPIRICAL, 1024))
    return cases + [symmetric("exponential n=1024", x.mean(1) - 1, per_replicate(bands.mean_rel, x) * x.mean(1), ALPHA)]


def pair(law: str, g: np.random.Generator, shape) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Correlated (num, den) draws, their true ratio R of means, and sqrt(n) times the ratio's delta-method SE,
    sd(num - R den) / mean(den), from exact moments."""
    if law == "gaussian":     # correlation 0.6, R = 2: num - 2 den = 0.1 g1 + 0.4 g2, of variance 0.17
        g1, g2 = g.standard_normal((2, *shape))
        return 2 + 0.3 * g1 + 0.4 * g2, 1 + 0.1 * g1, 2.0, math.sqrt(0.17)
    e1, e2, e3 = g.exponential(1.0, (3, *shape))      # num = e1 + e2, den = e2 + e3: R = 1, var(e1 - e3) = 2
    return e1 + e2, e2 + e3, 1.0, math.sqrt(2) / 2


@cache
def ratio_cases() -> list[Case]:
    """A correlated Gaussian pair at n = 256 (null and shift) and an exponential pair at n = 1024 (null). The band's
    SE moves with 1 / mean(den) as the estimate does, shifting one-sided power by O(sd(den) / (sqrt(n) mean(den))):
    the noncentral t's power holds for the Gaussian pair's den, whose coefficient of variation is 0.1."""
    n = 256
    num, den, r, sd = pair("gaussian", rng(30), (EMPIRICAL, n))
    cases = shifted("gaussian n=256", num.mean(1) / den.mean(1) - r, per_replicate(bands.ratio, num, den),
                    sd / math.sqrt(n), n)
    num, den, r, sd = pair("exponential", rng(31), (EMPIRICAL, 1024))
    return cases + [symmetric("exponential n=1024", num.mean(1) / den.mean(1) - r,
                              per_replicate(bands.ratio, num, den), ALPHA)]


@cache
def ratio_rel_cases() -> list[Case]:
    """The Gaussian pair at n = 1024 (null and shift), the exponential pair at n = 1024 (null): as `ratio_cases`."""
    n, cases = 1024, []
    for k, law in enumerate(("gaussian", "exponential")):
        num, den, r, sd = pair(law, rng(40 + k), (EMPIRICAL, n))
        estimate = num.mean(1) / den.mean(1)
        deviation, half = estimate - r, per_replicate(bands.ratio_rel, num, den) * estimate
        cases += (shifted(f"{law} n={n}", deviation, half, sd / math.sqrt(n), n) if law == "gaussian"
                  else [symmetric(f"{law} n={n}", deviation, half, ALPHA)])
    return cases


def normal_shifted(label, deviation, half, se) -> list[Case]:
    """A normal band's null case and its case at a planted shift of (Q + 1) ``se`` (NORMAL_POWER)."""
    return [symmetric(label, deviation, half, ALPHA),
            symmetric(f"{label} shifted", deviation + (Q + 1) * se, half, NORMAL_POWER)]


@cache
def gaussian_mean_cases() -> list[Case]:
    cases = []
    for k, n in enumerate((64, 1024)):
        se = 2 / math.sqrt(n)
        cases += normal_shifted(f"n={n}", 2 * rng(50 + k).standard_normal((NULL, n)).mean(1),
                                bands.gaussian_mean(n, 2.0), se)
    return cases


@cache
def second_moment_rel_cases() -> list[Case]:
    """Gaussian draws at n = 256 and 1024, null and shift (n mean(x^2) is chi^2_n: the shifted power is exact);
    uniform draws (kurtosis 9/5) at n = 64, null."""
    cases = []
    for k, n in enumerate((256, 1024)):
        deviation = (rng(60 + k).standard_normal((NULL, n)) ** 2).mean(1) - 1
        se = math.sqrt(2 / n)
        shift, half = (Q + 1) * se, Q * se
        power = float(stats.chi2.cdf(n * (1 - half - shift), n) + stats.chi2.sf(n * (1 + half - shift), n))
        band = bands.second_moment_rel(n, 3.0)
        cases += [symmetric(f"gaussian n={n}", deviation, band, ALPHA),
                  symmetric(f"gaussian n={n} shifted", deviation + shift, band, power)]
    x = rng(62).uniform(-math.sqrt(3), math.sqrt(3), (NULL, 64))
    return cases + [symmetric("uniform n=64", (x ** 2).mean(1) - 1, bands.second_moment_rel(64, 9 / 5), ALPHA)]


@cache
def moment_rel_cases() -> list[Case]:
    """Gaussian |x|^p at p = 1 (n = 64, null; n = 1024, null and shift) and p = 2 (n = 1024, null and shift); the
    shift's power is the normal law's (the CLT's skew term vanishes one SE from the band's edge)."""
    cases = []
    for k, (p, n) in enumerate([(1, 64), (1, 1024), (2, 1024)]):
        exact = 2 ** (p / 2) * math.gamma((p + 1) / 2) / math.sqrt(math.pi)
        deviation = (np.abs(rng(70 + k).standard_normal((NULL, n))) ** p).mean(1) / exact - 1
        half = bands.moment_rel(n, p)
        se = math.sqrt((2 ** p * math.gamma(p + 0.5) / math.sqrt(math.pi) / exact ** 2 - 1) / n)
        label = f"p={p} n={n}"
        cases += [symmetric(label, deviation, half, ALPHA)] if n == 64 else normal_shifted(label, deviation, half, se)
    return cases


@cache
def scale_cases() -> list[Case]:
    """s / sigma and s^2 / sigma^2 of Gaussians at n = 8, 64, 1024; their shifts by (Q + 1) asymptotic SEs have exact
    chi and chi^2 power against the exact quantiles (derived here from scipy)."""
    cases = []
    for k, n in enumerate((8, 64, 1024)):
        s = rng(80 + k).standard_normal((NULL, n)).std(1, ddof=1)
        df = n - 1
        lo, hi = stats.chi2.ppf([ALPHA / 2, 1 - ALPHA / 2], df) / df
        for name, values, band, se, law, unit in [
                ("std", s, bands.std_ratio(n), 1 / math.sqrt(2 * df), stats.chi, math.sqrt(df)),
                ("variance", s ** 2, bands.variance_ratio(n), math.sqrt(2 / df), stats.chi2, df)]:
            shift = (Q + 1) * se
            edges = (math.sqrt(lo), math.sqrt(hi)) if name == "std" else (lo, hi)
            power = float(law.cdf((edges[0] - shift) * unit, df) + law.sf((edges[1] - shift) * unit, df))
            cases += [around(f"{name} n={n}", values, 1.0, band, ALPHA),
                      around(f"{name} n={n} shifted", values + shift, 1.0, band, power)]
    return cases


def correlated(g: np.random.Generator, rho: float, n: int, replicates: int) -> np.ndarray:
    """Pearson r of each replicate's n Gaussian pairs at correlation rho."""
    a, b = g.standard_normal((2, replicates, n))
    b = rho * a + math.sqrt(1 - rho ** 2) * b
    a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))


@cache
def correlation_cases() -> list[Case]:
    """rho = 0 and 0.6 at n = 16 (null) and 256 (null, and a shift of Q + 1 Fisher SEs: the normal power)."""
    cases = []
    for k, (rho, n) in enumerate([(0.0, 16), (0.6, 16), (0.0, 256), (0.6, 256)]):
        r = correlated(rng(90 + k), rho, n, NULL)
        band = bands.correlation(n, rho)
        cases.append(around(f"rho={rho} n={n}", r, rho, band, ALPHA))
        if n == 256:
            planted = np.tanh(np.arctanh(r) + (Q + 1) / math.sqrt(n - 3))
            cases.append(around(f"rho={rho} n={n} shifted", planted, rho, band, NORMAL_POWER))
    return cases


@cache
def proportion_cases() -> list[Case]:
    """n p (1 - p) = 2500 and 900, the normal approximation's operating points; the shifted p + (Q + 1) SE has the
    exact binomial power against the correctly sized band."""
    cases = []
    for k, p in enumerate((0.5, 0.1)):
        n, g = 10000, rng(100 + k)
        se = math.sqrt(p * (1 - p) / n)
        planted = p + (Q + 1) * se
        power = float(stats.binom.cdf(math.ceil(n * (p - Q * se)) - 1, n, planted)
                      + stats.binom.sf(math.floor(n * (p + Q * se)), n, planted))
        half = bands.proportion(n, p)
        cases += [symmetric(f"p={p}", g.binomial(n, p, 5 * NULL) / n - p, half, ALPHA),
                  symmetric(f"p={p} shifted", g.binomial(n, planted, NULL) / n - p, half, power)]
    return cases


FAMILIES = {"mean": mean_cases, "mean_rel": mean_rel_cases, "ratio": ratio_cases, "ratio_rel": ratio_rel_cases,
            "gaussian_mean": gaussian_mean_cases, "second_moment_rel": second_moment_rel_cases,
            "moment_rel": moment_rel_cases, "std_and_variance_ratio": scale_cases, "correlation": correlation_cases,
            "proportion": proportion_cases}


@pytest.mark.parametrize("family", FAMILIES)
def test_band_rejects_at_the_level_and_fires_at_its_power(family):
    cases = FAMILIES[family]()
    assert any(c.rate != ALPHA for c in cases), f"{family} has no shifted case"
    for case in cases:
        at_rate(case.fires(), case.rate, len(cases))


@pytest.mark.parametrize("scale", [1.5, 1 / 1.5])
@pytest.mark.parametrize("family", FAMILIES)
def test_a_band_scaled_by_1_5_misses_its_power(family, scale):
    for case in FAMILIES[family]():
        if case.rate != ALPHA:
            with pytest.raises(AssertionError, match="fired"):
                at_rate(case.fires(scale), case.rate, 1)


def mean_band(tests: int):
    """`bands.mean` at ``tests`` Bonferroni-split bands."""
    def band(draws):
        return bands.mean(draws, tests)
    return band


@pytest.mark.parametrize("tests", [2, 5])
def test_bonferroni_keeps_the_family_wise_rate_at_the_level(tests):
    """``tests`` independent bands per replicate, each at its Bonferroni share: the family rejects at
    1 - (1 - ALPHA / tests)^tests <= ALPHA, for a z band, a tuple band and a t band from the draws."""
    family = 1 - (1 - ALPHA / tests) ** tests
    g = rng(110 + tests)
    n = 64
    x = g.standard_normal((tests, NULL, n))
    lo, hi = bands.std_ratio(n, tests)
    s = x.std(2, ddof=1)
    at_rate(np.any(np.abs(x.mean(2)) > bands.gaussian_mean(n, 1.0, tests), axis=0), family, 3)
    at_rate(np.any((s < lo) | (s > hi), axis=0), family, 3)
    y = g.standard_normal((tests, EMPIRICAL, n))
    halves = np.array([per_replicate(mean_band(tests), rows) for rows in y])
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
    (lambda: bands.moment_rel(10, 0), "positive"),
    (lambda: bands.proportion(10, 0.0), "(0, 1)"),
    (lambda: bands.z(0), "positive int"),
    (lambda: bands.z(1, 1.0), "(0, 1)"),
])
def test_malformed_inputs_fail_naming_the_problem(call, problem):
    with pytest.raises(AssertionError, match=problem.replace("(", r"\(").replace(")", r"\)").replace("|", r"\|")):
        call()
