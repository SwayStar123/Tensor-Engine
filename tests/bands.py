"""Monte Carlo tolerances derived from the statistic's law: a band is the quantile at a declared level (Bonferroni over
the ``tests`` bands one test function asserts) times the statistic's standard error at the test's own sample size.
Half-widths are in the statistic's units, ``_rel`` ones relative to its value, tuple bands are (lo, hi) bounds."""
import math
from functools import cache

import numpy as np
from scipy import stats
from scipy.special import gammaln

from tests.slope_null import LEVEL, Mean


def _tail(tests: int, level: float) -> float:
    """One tail's probability of one of ``tests`` two-sided bands sharing ``level``."""
    assert isinstance(tests, int) and tests >= 1, f"tests must be a positive int, got {tests!r}"
    assert 0 < level < 1, f"level must lie in (0, 1), got {level!r}"
    return (1 - level) / (2 * tests)


@cache
def z(tests: int = 1, level: float = LEVEL) -> float:
    """Two-sided normal quantile at ``level``, Bonferroni-split over ``tests`` bands asserted in one test function."""
    return float(stats.norm.isf(_tail(tests, level)))


@cache
def t(df: float, tests: int = 1, level: float = LEVEL) -> float:
    """Student's t version of `z` (an SE estimated from df + 1 draws)."""
    assert df >= 1, f"t needs df >= 1, got {df}"
    return float(stats.t.isf(_tail(tests, level), df))


def _draws(draws, least: int, name: str = "draws") -> np.ndarray:
    x = np.asarray(draws, dtype=float)
    assert x.ndim == 1, f"{name} must be 1-D independent replicates, got shape {x.shape}"
    assert len(x) >= least, f"{name}: {len(x)} replicates, the formula needs at least {least}"
    assert np.all(np.isfinite(x)), f"{name} hold non-finite values"
    return x


def _relative(half: float, value: float) -> float:
    assert value != 0, "a relative band needs a nonzero statistic"
    return half / abs(value)


def mean(draws, tests: int = 1, level: float = LEVEL) -> float:
    """Half-width for the mean of ``draws`` (independent replicates): t(n - 1) times std(ddof=1) / sqrt(n). Exact for
    Gaussian draws; otherwise the CLT's, with a two-sided error O(1/n) driven by the draws' skewness (exponential draws
    reject at ~3x the level at n = 64, ~1.3x at n = 1024)."""
    m = Mean.of(_draws(draws, 2))
    return t(m.df, tests, level) * m.se


def mean_rel(draws, tests: int = 1, level: float = LEVEL) -> float:
    """`mean` relative to |mean(draws)|."""
    return _relative(mean(draws, tests, level), float(np.mean(draws)))


def _ratio(num, den) -> tuple[float, float, int]:
    x, y = _draws(num, 2, "num"), _draws(den, 2, "den")
    assert len(x) == len(y), f"paired draws differ in length: num {len(x)}, den {len(y)}"
    assert y.mean() != 0, "ratio of means with a zero denominator mean"
    r = x.mean() / y.mean()
    return r, float(np.std(x - r * y, ddof=1)) / math.sqrt(len(x)) / abs(y.mean()), len(x)


def ratio(num, den, tests: int = 1, level: float = LEVEL) -> float:
    """Half-width for mean(num) / mean(den) of paired draws (row i of each from one replicate): the delta method's SE
    std(num - R den) / (sqrt(n) |mean(den)|) (its sample covariance form), at t(n - 1). An approximation: the estimator
    has an O(1/n) bias R (s_y^2 / y^2 - s_xy / (x y)) / n, small beside the SE once mean(den) is many of its SEs from
    zero."""
    r, se, n = _ratio(num, den)
    return t(n - 1, tests, level) * se


def ratio_rel(num, den, tests: int = 1, level: float = LEVEL) -> float:
    """`ratio` relative to |mean(num) / mean(den)|."""
    r, se, n = _ratio(num, den)
    return _relative(t(n - 1, tests, level) * se, r)


def _count(n: int, least: int = 1) -> None:
    assert isinstance(n, (int, np.integer)) and n >= least, f"n must be an int >= {least} for this formula, got {n!r}"


def second_moment_rel(n: int, kurtosis: float, tests: int = 1, level: float = LEVEL) -> float:
    """Relative half-width for mean(x**2) over n iid draws with E x^4 / (E x^2)^2 = kurtosis (3 for a Gaussian):
    z sqrt((kurtosis - 1) / n), the CLT's (two-sided error O(1/n): Gaussian draws reject at ~1.5x the level at n = 64,
    at the level by n = 256)."""
    _count(n)
    assert kurtosis >= 1, f"kurtosis E x^4 / (E x^2)^2 is at least 1, got {kurtosis}"
    return z(tests, level) * math.sqrt((kurtosis - 1) / n)


def _abs_moment(q: float) -> float:
    """E|x|^q of a standard Gaussian, log-space: 2^(q/2) Gamma((q + 1) / 2) / sqrt(pi)."""
    return math.exp(q / 2 * math.log(2) + gammaln((q + 1) / 2) - 0.5 * math.log(math.pi))


def moment_rel(n: int, p: float, law: str = "gaussian", tests: int = 1, level: float = LEVEL) -> float:
    """Relative half-width for mean(|x|**p) of n iid draws of a known law: z sqrt((E|x|^2p / (E|x|^p)^2 - 1) / n) from
    the law's exact moments (Gaussian only). The CLT's: the two-sided error is O(1/n) and grows with p (p = 3 rejects
    at ~1.2x the level at n = 1024, p = 4 at ~1.5x)."""
    _count(n)
    assert law == "gaussian", f"moment_rel knows the Gaussian law's moments only, got {law!r}"
    assert p > 0, f"moment order must be positive, got {p}"
    return z(tests, level) * math.sqrt((_abs_moment(2 * p) / _abs_moment(p) ** 2 - 1) / n)


def variance_ratio(n: int, tests: int = 1, level: float = LEVEL) -> tuple[float, float]:
    """(lo, hi) for s^2 / sigma^2 of n iid Gaussians (ddof=1): the exact chi^2_{n-1} / (n - 1) quantiles."""
    _count(n, 2)
    tail = _tail(tests, level)
    return tuple(float(q) / (n - 1) for q in stats.chi2.ppf([tail, 1 - tail], n - 1))


def std_ratio(n: int, tests: int = 1, level: float = LEVEL) -> tuple[float, float]:
    """(lo, hi) for s / sigma of n iid Gaussians (ddof=1): the exact chi_{n-1} / sqrt(n - 1) quantiles."""
    lo, hi = variance_ratio(n, tests, level)
    return math.sqrt(lo), math.sqrt(hi)


def correlation(n: int, rho: float = 0.0, tests: int = 1, level: float = LEVEL) -> tuple[float, float]:
    """(lo, hi) for a sample Pearson r of n iid Gaussian pairs at true correlation rho: Fisher's atanh(r) ~
    N(atanh(rho), 1 / (n - 3)), an approximation with bias rho / (2 (n - 1)) in atanh."""
    _count(n, 4)
    assert -1 < rho < 1, f"Fisher z needs |rho| < 1, got {rho}"
    half = z(tests, level) / math.sqrt(n - 3)
    return math.tanh(math.atanh(rho) - half), math.tanh(math.atanh(rho) + half)


def proportion(n: int, p: float, tests: int = 1, level: float = LEVEL) -> float:
    """Half-width for an empirical frequency of n Bernoulli(p) draws: z sqrt(p (1 - p) / n), the normal approximation
    (it holds once n p (1 - p) is large; use the exact binomial quantiles otherwise)."""
    _count(n)
    assert 0 < p < 1, f"Bernoulli p must lie in (0, 1), got {p}"
    return z(tests, level) * math.sqrt(p * (1 - p) / n)


def gaussian_mean(n: int, sigma: float, tests: int = 1, level: float = LEVEL) -> float:
    """Half-width for the mean of n iid draws of known standard deviation sigma: z sigma / sqrt(n) (exact for Gaussian
    draws, the CLT's otherwise)."""
    _count(n)
    assert sigma >= 0, f"sigma must be nonnegative, got {sigma}"
    return z(tests, level) * sigma / math.sqrt(n)
