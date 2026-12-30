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
from scipy import optimize, special, stats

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


def at_rate(fires, rate: float, checks: int, at_most: bool = False) -> None:
    """The count of ``fires`` lies in its exact binomial interval at ``rate`` (two-sided, LEVEL over ``checks``), or,
    ``at_most``, not above it."""
    fires = np.asarray(fires)
    lo, hi = stats.binom.interval(1 - ALPHA / checks, fires.size, rate)
    lo = 0 if at_most else lo
    assert lo <= fires.sum() <= hi, f"{fires.sum()} of {fires.size} fired, {rate:.4f} expects [{lo:.0f}, {hi:.0f}]"


@dataclass(frozen=True)
class Case:
    """Replicates of a statistic's deviation from its truth, the band's reach below and above the truth, and the rate
    at which the correctly sized band fires (ALPHA under the null, the law's power under a planted shift), or at most
    fires (``at_most``: a t band on a Gaussian scale mixture, conservative at small n, Efron 1969)."""
    label: str
    deviation: np.ndarray
    below: np.ndarray | float
    above: np.ndarray | float
    rate: float
    at_most: bool = False

    def fires(self, scale: float = 1.0) -> np.ndarray:
        return (self.deviation < -scale * self.below) | (self.deviation > scale * self.above)


def symmetric(label, deviation, half, rate, at_most: bool = False) -> Case:
    return Case(label, deviation, half, half, rate, at_most)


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
    """At n = 8, the smallest n the repo uses: Gaussian draws (null and shift: the noncentral t is exact) and t5 draws
    (null, at most the level); t5 at n = 64 (null and shift); skewed draws only at n = 1024, null alone (`bands.mean`'s
    CLT error is O(1/n) in their skewness)."""
    cases = []
    for k, (law, n) in enumerate([("gaussian", 8), ("t5", 8), ("t5", 64), ("exponential", 1024)]):
        draw, mu, sd = LAWS[law]
        x = draw(rng(k), (EMPIRICAL, n))
        half = per_replicate(bands.mean, x)
        label = f"{law} n={n}"
        if law == "gaussian" or n == 64:
            cases += shifted(label, x.mean(1) - mu, half, sd / math.sqrt(n), n)
        else:
            cases.append(symmetric(label, x.mean(1) - mu, half, ALPHA, at_most=law == "t5"))
    return cases


@cache
def mean_rel_cases() -> list[Case]:
    """The callers' form |mean - m0| <= mean_rel |m0| at n = 8 with coefficient of variation 0.5 (Gaussian: null, and
    the shift as a false m0), and exponential draws at n = 1024 (null)."""
    n, mu = 8, 2.0
    x = mu + rng(20).standard_normal((EMPIRICAL, n))
    q, power = t_power(n)
    false = mu + (q + 1) / math.sqrt(n)
    cases = [symmetric("gaussian n=8", x.mean(1) - mu, per_replicate(lambda r: bands.mean_rel(r, mu), x) * mu, ALPHA),
             symmetric("gaussian n=8 false m0", x.mean(1) - false,
                       per_replicate(lambda r: bands.mean_rel(r, false), x) * false, power)]
    x = rng(21).exponential(1.0, (EMPIRICAL, 1024))
    return cases + [symmetric("exponential n=1024", x.mean(1) - 1, per_replicate(lambda r: bands.mean_rel(r, 1.0), x),
                              ALPHA)]


def pair(law: str, g: np.random.Generator, shape, cv: float = 1.0) -> tuple[np.ndarray, np.ndarray, float, float]:
    """(num, den) draws with num = R den + c, the contrast c independent of den (mean 0, sd ``sd``): their ratio R of
    means and sd. Gaussian: den of mean 1 and coefficient of variation ``cv``, R = 2, sd 0.5 (num, den correlated);
    exponential: num = e1 + e2, den = e2 + e3 (R = 1, c = e1 - e3 Laplace-like, sd sqrt 2, den skewed, CV 0.71);
    independent: num and den independent exponentials of means 2 and 1 (R = 2, independent samples of equal length).
    Both non-Gaussian contrasts are Laplace, a Gaussian scale mixture."""
    if law == "gaussian":
        g1, g2 = g.standard_normal((2, *shape))
        den = 1 + cv * g1
        return 2 * den + 0.5 * g2, den, 2.0, 0.5
    if law == "exponential":
        e1, e2, e3 = g.exponential(1.0, (3, *shape))
        return e1 + e2, e2 + e3, 1.0, math.sqrt(2)
    return g.exponential(2.0, shape), g.exponential(1.0, shape), 2.0, math.sqrt(8)


def ratio_family(band, scale, seed: int) -> list[Case]:
    """``band`` (`bands.ratio` or `bands.ratio_rel` times ``scale(r0)``) at n = 8 pairs, the repo's smallest: nulls for
    the Gaussian pair at denominator CV 1 (the t-test of the contrast num - r0 den: exact for Gaussian pairs whatever
    the CV), the exponential pair and independent samples (at most the level); the Gaussian pair at CV 0.25 against a
    false r0 = R + s, whose contrast num - r0 den = c - s den has mean -s and the noncentral t's exact power at ncp
    q + 1 (CV 1 cannot reach it at n = 8: Fieller's set is unbounded there)."""
    n, cases = 8, []
    for k, law in enumerate(("gaussian", "exponential", "independent")):
        num, den, r, _ = pair(law, rng(seed + k), (EMPIRICAL, n))
        half = per_replicate(lambda x, y: band(x, y, r) * scale(r), num, den)
        cases.append(symmetric(f"{law} n={n}", num.mean(1) / den.mean(1) - r, half, ALPHA, at_most=law != "gaussian"))
    cv = 0.25
    num, den, r, sd = pair("gaussian", rng(seed + 3), (EMPIRICAL, n), cv)
    q, power = t_power(n)
    s = (q + 1) * sd / math.sqrt(n - (q + 1) ** 2 * cv ** 2)      # s sqrt(n) / sqrt(sd^2 + s^2 cv^2) = q + 1
    half = per_replicate(lambda x, y: band(x, y, r + s) * scale(r + s), num, den)
    return cases + [symmetric(f"gaussian n={n} cv={cv} false r0", num.mean(1) / den.mean(1) - r - s, half, power)]


@cache
def ratio_cases() -> list[Case]:
    return ratio_family(bands.ratio, lambda r0: 1.0, 30)


@cache
def ratio_rel_cases() -> list[Case]:
    return ratio_family(bands.ratio_rel, abs, 40)


GRID = 1000         # normal scores a side in `hsu_rate`'s quadrature
SIZES = ((4, 3), (4, 4), (8, 8), (4, 8), (12, 5), (16, 8))    # unbalanced and balanced (finite, limit) seeds


def hsu_rate(sizes, sds, shift: float, tests: int = 1) -> float:
    """P(|mean(a) - mean(b)| > the band) for Gaussian samples of ``sizes`` and ``sds`` whose means differ by ``shift``,
    the band t at min(sizes) - 1 df and ``tests`` bands times the sample SE: the normal tail at each pair of sample
    variances, over their independent chi^2 laws (quadrature in their normal scores; derived here apart from
    `bands`)."""
    z = np.linspace(-9, 9, GRID + 1)
    z, weight = (z[1:] + z[:-1]) / 2, np.diff(stats.norm.cdf(z))     # normal scores: the tails' mass kept
    va, vb = (sd ** 2 * stats.chi2.ppf(stats.norm.cdf(z), n - 1) / (n - 1) / n for n, sd in zip(sizes, sds))
    half = stats.t.isf(ALPHA / 2 / tests, min(sizes) - 1) * np.sqrt(va[None, :] + vb[:, None])
    sd = math.sqrt(sum(s ** 2 / n for n, s in zip(sizes, sds)))
    # The standard normal survival function at z is Phi(-z). At the null both tails coincide.
    upper = special.ndtr((shift - half) / sd)
    tails = 2 * upper if shift == 0 else upper + special.ndtr((-half - shift) / sd)
    return float(weight @ tails @ weight / weight.sum() ** 2)


def log_ratio_family(sizes, tests: int, k: int, sd: float | None = None) -> list[Case]:
    """`bands.log_ratio` at ``tests`` bands over replicates enough for ten rejections at its share of the level:
    lognormal draws of log-sds 0.005 and 0.01, null and at a planted shift of (q + 1) SEs, against `hsu_rate` (Gaussian
    logs: the Jensen terms negligible; at log-sd 0.04 they add 4% to the rate at (8, 8) and 200 bands); Gamma draws (a
    seed's mean square) of shape s, log-sd ``sd`` (trigamma(s) = sd^2; shape 1 by default), and 100 either side, null,
    at most the level (the Jensen term's own noise included)."""
    replicates, rate, q = max(EMPIRICAL, round(10 * tests / ALPHA)), ALPHA / tests, stats.norm.isf(ALPHA / 2 / tests)
    sds = (0.005, 0.01)
    a, b = (np.exp(sd * rng(k + j).standard_normal((replicates, n))) for j, (n, sd) in enumerate(zip(sizes, sds)))
    estimate, half = bands.log_ratio(a, b, tests)
    estimate -= (sds[0] ** 2 - sds[1] ** 2) / 2      # the truth: log of the lognormal means' ratio
    shift = (q + 1) * math.sqrt(sum(s ** 2 / n for n, s in zip(sizes, sds)))
    label = f"lognormal sizes={sizes} tests={tests}"
    cases = [Case(label, estimate, half, half, hsu_rate(sizes, sds, 0.0, tests)),
             Case(f"{label} shifted", estimate + shift, half, half, hsu_rate(sizes, sds, shift, tests))]
    s = 1 if sd is None else optimize.brentq(lambda x: special.polygamma(1, x) - sd ** 2, 1e-3, 1e6)
    for j, shapes in enumerate(((s, s), (s, 100), (100, s))):
        a, b = (rng(k + 2 + 2 * j + i).gamma(shape, 1 / shape, (replicates, n))
                for i, (n, shape) in enumerate(zip(sizes, shapes)))
        estimate, half = bands.log_ratio(a, b, tests)
        label = f"gamma shapes=({shapes[0]:.3g}, {shapes[1]:.3g}) sizes={sizes} tests={tests}"
        cases.append(Case(label, estimate, half, half, rate, True))
    return cases


@cache
def log_ratio_cases() -> list[Case]:
    """At one band, each of `SIZES`; at each of `bands.OPERATING`, under its scatter."""
    cases = [case for k, sizes in enumerate(SIZES) for case in log_ratio_family(sizes, 1, 140 + 8 * k)]
    return cases + [case for i, (n, tests, sd) in enumerate(bands.OPERATING)
                    for case in log_ratio_family((n, n), tests, 200 + 8 * i, sd)]


def test_growth_holds_its_level_and_fires():
    """`bands.grows` on two `log_ratio` deviations at 4 seeds a side, each band at half the level: at most the level
    under its least favourable nulls (equal means, zero or 2 SEs off, the larger width's logs scattering 3x or a third
    the smaller's); a growth of twice the two bands' mean width fires in at least 90%. Growing implies |e_large| >
    h_large, the large band's miss, so under a family's all-match null growth adds no Bonferroni term."""
    n, sd = 4, 0.1
    g = rng(300)

    def deviation(mean: float, scale: float):
        return bands.log_ratio(np.exp(mean + scale * sd * g.standard_normal((EMPIRICAL, n))),
                               np.exp(scale * sd * g.standard_normal((EMPIRICAL, n))), 2)
    for mean in (0.0, 2 * sd * math.sqrt(2 / n)):
        for scale in (3.0, 1 / 3):
            at_rate(bands.grows(deviation(mean, 1.0), deviation(mean, scale)), ALPHA, 4, at_most=True)
    small = deviation(0.0, 1.0)
    shift = 2 * (small[1].mean() + deviation(0.0, 1.0)[1].mean())
    assert bands.grows(small, deviation(shift, 1.0)).mean() >= 0.9


@pytest.mark.parametrize("sd, tests", [(0.1, 6), (0.3, 20), (0.5, 200)])
def test_seeds_detect_their_shift_at_their_power(sd, tests):
    """At `bands.seeds`' count a side, a log ratio shifted by the half order at r = 16 leaves `log_ratio`'s band in at
    least POWER of Gaussian-log replicates (both sides scattering ``sd``)."""
    n, shift = bands.seeds(math.log(16), sd, tests), math.log(16)
    g = rng(310 + tests)
    a, b = (np.exp(sd * g.standard_normal((EMPIRICAL, n))) for _ in range(2))
    fires = ~bands.within(bands.log_ratio(a * math.exp(shift), b, tests))
    assert fires.sum() >= stats.binom.ppf(ALPHA, EMPIRICAL, bands.POWER), (n, fires.mean())


@pytest.mark.parametrize("sd, tests", [(0.3, 4), (1.0, 8)])
def test_one_sample_seeds_detect_their_shift_at_their_power(sd, tests):
    """At `bands.seeds(..., sides=1)`' count, a mean of logs shifted by 1 leaves `bands.mean`'s band in at least POWER
    of Gaussian replicates."""
    n = bands.seeds(1.0, sd, tests, sides=1)
    logs = 1.0 + sd * rng(330 + tests).standard_normal((EMPIRICAL, n))
    fires = np.array([abs(x.mean()) > bands.mean(x, tests) for x in logs])
    assert fires.sum() >= stats.binom.ppf(ALPHA, EMPIRICAL, bands.POWER), (n, fires.mean())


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
    """Gaussian draws at n = 40 (the repo's smallest), 256 and 1024, null and shift (n mean(x^2) is chi^2_n: the band
    and the shifted power are exact); uniform draws (kurtosis 9/5, sixth moment ratio 27/7) at n = 320 and Laplace
    draws (6, 90) at n = 256, null (the Pearson III law from the third cumulant; a Gamma's misses Laplace's, ~1.6x the
    level at n = 256)."""
    cases = []
    for k, n in enumerate((40, 256, 1024)):
        deviation = (rng(60 + k).standard_normal((NULL, n)) ** 2).mean(1) - 1
        half = bands.second_moment_rel(n, 3.0)
        shift = (Q + 1) * math.sqrt(2 / n)
        power = float(stats.chi2.cdf(n * (1 - half - shift), n) + stats.chi2.sf(n * (1 + half - shift), n))
        cases += [symmetric(f"gaussian n={n}", deviation, half, ALPHA),
                  symmetric(f"gaussian n={n} shifted", deviation + shift, half, power)]
    x = rng(63).uniform(-math.sqrt(3), math.sqrt(3), (NULL, 320))
    y = rng(64).laplace(0.0, math.sqrt(0.5), (NULL, 256))
    return cases + [symmetric("uniform n=320", (x ** 2).mean(1) - 1, bands.second_moment_rel(320, 9 / 5, sixth=27 / 7),
                              ALPHA),
                    symmetric("laplace n=256", (y ** 2).mean(1) - 1, bands.second_moment_rel(256, 6.0, sixth=90.0),
                              ALPHA)]


@cache
def uniform_mean_square_cases() -> list[Case]:
    """Uniform draws at n = 10 (the repo's smallest) and 32, over 8 bands: null, and at a planted scale 1.5 whose
    power is the exact law's at the band's edges over the scale, read from 2 * 10^6 further draws."""
    cases = []
    for k, n in enumerate((10, 32)):
        lo, hi = bands.uniform_mean_square(n, 8)
        draw = rng(65 + k).uniform(-math.sqrt(3), math.sqrt(3), (2 * NULL, n))
        null, planted = (draw[:NULL] ** 2).mean(1), 1.5 * (draw[NULL:] ** 2).mean(1)
        law = (rng(67 + k).uniform(-math.sqrt(3), math.sqrt(3), (2_000_000, n)) ** 2).mean(1)
        power = float(np.mean((law < lo / 1.5) | (law > hi / 1.5)))
        cases += [around(f"n={n}", null, 1.0, (lo, hi), ALPHA / 8),
                  around(f"n={n} scaled", planted, 1.0, (lo, hi), power)]
    return cases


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


def binomial_fires(n: int, p: float, half: float, true: float | None = None) -> float:
    """P(|K / n - p| > half), K ~ Binomial(n, ``true`` or p), summed over the lattice (derived here apart from
    `bands`)."""
    k = np.arange(n + 1)
    return float(stats.binom.pmf(k, n, p if true is None else true)[np.abs(k / n - p) > half].sum())


@cache
def proportion_cases() -> list[Case]:
    """n = 200 at p = 0.05 over 8 bands (the repo's smallest n p (1 - p), 9.5) and n = 10000 at p = 0.5 and 0.1: each
    band's exact binomial rate, its null and at a planted p + (Q + 1) SE."""
    cases = []
    for k, (n, p, tests) in enumerate([(200, 0.05, 8), (10000, 0.5, 1), (10000, 0.1, 1)]):
        g, half = rng(100 + k), bands.proportion(n, p, tests)
        planted = p + (Q + 1) * math.sqrt(p * (1 - p) / n)
        cases += [symmetric(f"n={n} p={p}", g.binomial(n, p, 5 * NULL) / n - p, half, binomial_fires(n, p, half)),
                  symmetric(f"n={n} p={p} shifted", g.binomial(n, planted, NULL) / n - p, half,
                            binomial_fires(n, p, half, planted))]
    return cases


@pytest.mark.parametrize("n, p, tests", [(200, 0.05, 8), (400, 0.05, 5), (10000, 0.5, 1), (10000, 0.1, 1),
                                         (30, 0.3, 1)])
def test_proportion_is_the_narrowest_symmetric_band_at_the_level(n, p, tests):
    """The band's exact rate is at most its share of the level, and the next lattice point inward exceeds it."""
    half = bands.proportion(n, p, tests)
    inner = max(abs(k / n - p) for k in range(n + 1) if abs(k / n - p) < half)
    assert binomial_fires(n, p, half) <= ALPHA / tests < binomial_fires(n, p, inner - 1e-12)


FAMILIES = {"mean": mean_cases, "mean_rel": mean_rel_cases, "ratio": ratio_cases, "ratio_rel": ratio_rel_cases,
            "log_ratio": log_ratio_cases,
            "gaussian_mean": gaussian_mean_cases, "second_moment_rel": second_moment_rel_cases,
            "uniform_mean_square": uniform_mean_square_cases,
            "moment_rel": moment_rel_cases, "std_and_variance_ratio": scale_cases, "correlation": correlation_cases,
            "proportion": proportion_cases}


@pytest.mark.parametrize("family", FAMILIES)
def test_band_rejects_at_the_level_and_fires_at_its_power(family):
    cases = FAMILIES[family]()
    assert any(c.rate > ALPHA for c in cases), f"{family} has no shifted case"
    for case in cases:
        at_rate(case.fires(), case.rate, len(cases), case.at_most)


@pytest.mark.parametrize("scale", [1.5, 1 / 1.5])
@pytest.mark.parametrize("family", FAMILIES)
def test_a_band_scaled_by_1_5_misses_its_power(family, scale):
    for case in FAMILIES[family]():
        if case.rate > ALPHA:
            with pytest.raises(AssertionError, match="fired"):
                at_rate(case.fires(scale), case.rate, 1)


@pytest.mark.parametrize("law", ["gaussian", "skewed"])
def test_ratio_bootstrap_rejects_at_its_level_on_skewed_rows(law):
    """`bands.ratio_bootstrap` at n = 64 rows (its least), level 0.95 (resolvable from 2000 replicates): a Gaussian
    pair and a contrast of skewness -2.4 (minus a Gamma(0.69)), where the t band over-rejects, reject at the level
    within the exact binomial interval."""
    n, replicates, level = 64, 2000, 0.95
    g = rng(130 + (law == "skewed"))
    den = 1 + 0.25 * g.standard_normal((replicates, n))
    noise = g.standard_normal((replicates, n)) if law == "gaussian" else 0.69 - g.gamma(0.69, 1.0, (replicates, n))
    num = 2 * den + noise
    fires = np.array([not lo <= x.mean() / y.mean() <= hi
                      for x, y in zip(num, den) for lo, hi in [bands.ratio_bootstrap(x, y, 2.0, level=level)]])
    at_rate(fires, 1 - level, 1)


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


def test_log_ratio_of_constant_samples_has_no_band_and_of_one_varying_sample_its_own_t():
    """Neither side varies: the log ratio, no band; one side varies: that side's t band of its logs (its df alone)."""
    assert bands.log_ratio([1.0, 1.0], [2.0, 2.0, 2.0]) == pytest.approx((math.log(0.5), 0.0))
    logs = np.log([1.0, 2.0, 3.0])
    assert bands.log_ratio([1.0, 1.0], [1.0, 2.0, 3.0])[1] == bands.mean(logs)


@pytest.mark.parametrize("call, problem", [
    (lambda: bands.mean([[1.0, 2.0], [3.0, 4.0]]), "1-D"),
    (lambda: bands.mean([1.0]), "at least 2"),
    (lambda: bands.log_ratio([1.0, 2.0], [1.0]), "at least 2"),
    (lambda: bands.log_ratio([1.0, 2.0], [0.0, 1.0]), "positive"),
    (lambda: bands.mean([1.0, float("nan")]), "non-finite"),
    (lambda: bands.ratio([1.0, 2.0, 3.0], [1.0, 2.0], 1.0), "differ in length"),
    (lambda: bands.ratio([1.0, 2.0], [1.0, -1.0], 1.0), "zero denominator"),
    (lambda: bands.ratio_rel([1.0, 2.0], [1.0, 2.0], 0.0), "nonzero"),
    (lambda: bands.mean_rel([1.0, 3.0], 0.0), "nonzero"),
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
