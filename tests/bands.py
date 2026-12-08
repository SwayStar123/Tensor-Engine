"""Monte Carlo tolerances derived from the statistic's law: a band is the quantile at a declared level (Bonferroni over
the ``tests`` bands one test function asserts) times the statistic's standard error at the test's own sample size.
Half-widths are in the statistic's units, ``_rel`` ones relative to its value, tuple bands are (lo, hi) bounds."""
import math
from functools import cache

import numpy as np
from scipy import integrate, optimize, special, stats
from scipy.special import gammaln

from tests.slope_null import LEVEL, Mean

CHUNK = 4096        # bootstrap resamples drawn at once
POWER = 0.95        # the chance a planted fault of the size a test must catch leaves its band (`seeds`)
# (seeds a side, declared Bonferroni count, pilot log-sd) of every TP limit family, `test_tp_lora`'s fluctuation bands
# and `tests/plants/tp_bands.py`: `log_ratio` is calibrated at each, under that scatter (`test_bands`), and
# `tp_checks.Family` runs at no other
OPERATING = ((3, 3, 0.02), (3, 12, 0.01), (4, 6, 2.0), (4, 7, 0.1), (4, 8, 0.1), (4, 10, 0.06), (4, 10, 0.09),
             (4, 11, 0.07), (4, 12, 0.04), (4, 12, 0.06), (4, 12, 0.07), (4, 54, 0.06), (4, 56, 0.05), (5, 2, 0.17),
             (5, 11, 0.2), (5, 12, 0.11), (5, 12, 0.17), (5, 14, 0.2), (5, 28, 0.12), (5, 28, 0.19), (5, 44, 0.12),
             (6, 2, 0.41), (6, 8, 0.4), (6, 10, 0.19), (6, 16, 0.28), (6, 20, 0.16), (6, 28, 0.21), (6, 28, 0.24),
             (7, 12, 0.32), (7, 17, 0.43), (7, 56, 0.05), (7, 73, 0.24), (8, 3, 0.55), (8, 4, 0.65), (8, 28, 0.24),
             (9, 2, 0.54), (9, 4, 0.44), (9, 10, 0.54), (10, 4, 0.75), (10, 7, 0.84), (10, 28, 0.21), (10, 36, 0.39),
             (10, 150, 0.29), (11, 4, 0.6), (13, 11, 0.58), (20, 3, 0.35), (24, 31, 0.38))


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


def mean(draws, tests: int = 1, level: float = LEVEL) -> float:
    """Half-width for the mean of ``draws`` (independent replicates): t(n - 1) times std(ddof=1) / sqrt(n). Exact for
    Gaussian draws; at most the level for Gaussian scale mixtures (t5 at n = 8); otherwise the CLT's, with a two-sided
    error O(1/n) driven by the draws' skewness (exponential draws reject at ~3x the level at n = 64, ~1.3x at n = 1024;
    chi^2_1 draws ~15x at n = 8)."""
    m = Mean.of(_draws(draws, 2))
    return t(m.df, tests, level) * m.se


def log_ratio(a, b, tests: int = 1, level: float = LEVEL):
    """(estimate, half-width) for log(mean(a) / mean(b)), positive draws along the last axis: mean logs with a Gamma
    Jensen correction (log k - digamma(k), k = 1 / CV^2), t at Hsu's min(n) - 1 df. Calibrated at `OPERATING`."""
    sides = [_positive(x, name) for x, name in ((a, "a"), (b, "b"))]
    logs = [np.log(x) for x in sides]
    se = [x.std(-1, ddof=1) / math.sqrt(x.shape[-1]) for x in logs]
    estimate = logs[0].mean(-1) - logs[1].mean(-1) + _jensen(sides[0]) - _jensen(sides[1])
    n = [x.shape[-1] for x in sides]
    quantile = np.where(se[0] > 0, np.where(se[1] > 0, t(min(n) - 1, tests, level), t(n[0] - 1, tests, level)),
                        np.where(se[1] > 0, t(n[1] - 1, tests, level), 0.0))
    return estimate, quantile * np.hypot(*se)


def seeds(shift: float, sd: float, tests: int, power: float = POWER, level: float = LEVEL, sides: int = 2) -> int:
    """The fewest seeds a side at which a band at ``tests`` bands leaves out ``shift`` with chance ``power``, each seed's
    log scattering by ``sd``: `log_ratio`'s (``sides`` 2), or `mean`'s of one sample (1); exact for Gaussian logs."""
    z = np.linspace(-9, 9, 1001)
    z, weight = (z[1:] + z[:-1]) / 2, np.diff(stats.norm.cdf(z))     # normal scores: the tails' mass kept

    def detects(n: int) -> bool:
        df = sides * (n - 1)
        half = t(n - 1, tests, level) * np.sqrt(stats.chi2.ppf(stats.norm.cdf(z), df) / df)
        nc = shift / (sd * math.sqrt(sides / n))
        return weight @ (stats.norm.sf(half - nc) + stats.norm.cdf(-half - nc)) / weight.sum() >= power
    n = 3
    while not detects(n):
        n += 1
    return n


def within(band):
    """An (estimate, half-width) pair's band holds its null, zero."""
    return np.abs(band[0]) <= band[1]


def grows(small, large):
    """|large|'s estimate exceeds |small|'s beyond their two half-widths; its level: `test_bands`."""
    return np.abs(large[0]) - np.abs(small[0]) > small[1] + large[1]


def _positive(draws, name: str) -> np.ndarray:
    x = np.asarray(draws, dtype=float)
    assert x.ndim >= 1 and x.shape[-1] >= 2, f"{name}: at least 2 replicates along the last axis, got shape {x.shape}"
    assert np.all(np.isfinite(x)) and np.all(x > 0), f"{name}: a log ratio needs positive finite draws"
    return x


def _jensen(x: np.ndarray) -> np.ndarray:
    """log E[X] - E[log X] for a Gamma law of each replicate's CV (0 when it is constant)."""
    cv2 = x.var(-1, ddof=1) / x.mean(-1) ** 2
    k = 1 / np.where(cv2 > 0, cv2, 1.0)
    return np.where(cv2 > 0, np.log(k) - special.digamma(k), 0.0)


def mean_rel(draws, m0: float, tests: int = 1, level: float = LEVEL) -> float:
    """`mean` relative to |m0|, the hypothesised mean: |mean(draws) - m0| <= mean_rel |m0| is `mean`'s t-test (relative
    to the sample mean instead, the band moves with the estimate and its rate drifts once the draws' CV / sqrt(n) is
    not small)."""
    assert m0 != 0, "a relative band needs a nonzero hypothesised mean"
    return mean(draws, tests, level) / abs(m0)


def ratio(num, den, r0: float, tests: int = 1, level: float = LEVEL) -> float:
    """Half-width for mean(num) / mean(den) about the hypothesised ratio r0: t(n - 1) std(num - r0 den) / (sqrt(n)
    |mean(den)|), so |R - r0| <= ratio iff the t-test of mean(num - r0 den) = 0 accepts (Fieller's test; exact for
    Gaussian pairs). Rows are independent (num, den) pairs, or independent samples of equal length; mean(den) != 0 is
    needed only to read the contrast on the ratio scale."""
    x, y = _draws(num, 2, "num"), _draws(den, 2, "den")
    assert len(x) == len(y), f"paired draws differ in length: num {len(x)}, den {len(y)}"
    assert y.mean() != 0, "ratio of means with a zero denominator mean"
    return mean(x - r0 * y, tests, level) / abs(y.mean())


def ratio_bootstrap(num, den, r0: float, tests: int = 1, level: float = LEVEL) -> tuple[float, float]:
    """(lo, hi) for mean(num) / mean(den) about r0 by the bootstrap-t of the contrast num - r0 den: its studentised
    mean's quantiles over row resamples (fixed seed, 100 beyond each quantile). For skewed rows, where `ratio`'s t
    quantile is liberal: a contrast of skewness 2.4 rejects at ~4x the level at n = 64 under t, ~1.2x here (1.7x at
    n = 32), so it needs n >= 64 rows."""
    x, y = _draws(num, 64, "num"), _draws(den, 64, "den")
    assert len(x) == len(y), f"paired draws differ in length: num {len(x)}, den {len(y)}"
    assert y.mean() != 0, "ratio of means with a zero denominator mean"
    c = x - r0 * y
    se = c.std(ddof=1) / math.sqrt(len(c))
    rounding = 4 * np.finfo(float).eps * (np.abs(x).mean() + abs(r0) * np.abs(y).mean()) / abs(y.mean())   # of mean(c)
    if se == 0:
        return r0 - rounding, r0 + rounding     # a constant contrast: no sampling spread to studentise
    tail = _tail(tests, level)
    rng, count = np.random.default_rng(len(c)), round(100 / tail)
    t_star = np.concatenate([_studentised(c[rng.integers(0, len(c), (min(CHUNK, count - k), len(c)))], c.mean())
                             for k in range(0, count, CHUNK)])        # resamples in chunks: bounded memory
    low, high = np.quantile(t_star, [tail, 1 - tail]) * se / y.mean()
    return float(r0 + min(low, high) - rounding), float(r0 + max(low, high) + rounding)


def _studentised(resamples, centre: float) -> np.ndarray:
    """Each resample's mean minus ``centre`` over its standard error."""
    return (resamples.mean(1) - centre) / (resamples.std(1, ddof=1) / math.sqrt(resamples.shape[1]))


def ratio_rel(num, den, r0: float, tests: int = 1, level: float = LEVEL) -> float:
    """`ratio` relative to |r0|."""
    assert r0 != 0, "a relative band needs a nonzero hypothesised ratio"
    return ratio(num, den, r0, tests, level) / abs(r0)


def _count(n: int, least: int = 1) -> None:
    assert isinstance(n, (int, np.integer)) and n >= least, f"n must be an int >= {least} for this formula, got {n!r}"


def _symmetric(sf, cdf, tail: float) -> float:
    """The half-width h of a band 1 +- h whose two-sided rate cdf(1 - h) + sf(1 + h) is 2 ``tail``."""
    return float(optimize.brentq(lambda h: cdf(1 - h) + sf(1 + h) - 2 * tail, 0.0, 1e3))


def second_moment_rel(n: int, kurtosis: float, tests: int = 1, level: float = LEVEL, *,
                      sixth: float | None = None) -> float:
    """Relative half-width for mean(x**2) over n iid draws with E x^4 / (E x^2)^2 = kurtosis and E x^6 / (E x^2)^3 =
    ``sixth`` (default: a Gamma's, 15 for a Gaussian): the symmetric band of the Pearson III law matching mean(x^2)'s
    first three cumulants (exact for Gaussian draws at every n). A bounded law at small n needs its exact law
    (`uniform_mean_square`): uniform draws at n = 32 reject at ~0.6x the level."""
    _count(n)
    assert kurtosis >= 1, f"kurtosis E x^4 / (E x^2)^2 is at least 1, got {kurtosis}"
    if kurtosis == 1:
        return 0.0      # |x| is constant: mean(x^2) is exact
    k2 = kurtosis - 1
    k3 = 2 * k2 ** 2 if sixth is None else sixth - 3 * kurtosis + 2       # x^2's cumulants over (E x^2)^r
    law = stats.pearson3(k3 / k2 ** 1.5 / math.sqrt(n), loc=1, scale=math.sqrt(k2 / n))
    return _symmetric(law.sf, law.cdf, _tail(tests, level))


def _uniform_square_cf(t):
    """E exp(i t x^2 / E x^2) of a uniform x: the Fresnel integral int_0^1 exp(3 i t u^2) du."""
    root = np.sqrt(-3j * t)
    return math.sqrt(math.pi) / 2 * special.erf(root) / root


@cache
def uniform_mean_square(n: int, tests: int = 1, level: float = LEVEL) -> tuple[float, float]:
    """(lo, hi) for mean(x**2) / E x^2 over n iid uniform draws: the exact law's quantiles, its CDF by Gil-Pelaez
    inversion of the characteristic function."""
    _count(n)
    sd = math.sqrt(0.8 / n)
    reach = 1 / sd
    while abs(_uniform_square_cf(reach / n)) ** n > 1e-13:         # the characteristic function's support, numerically
        reach *= 2

    def cdf(m):     # Gil-Pelaez
        def part(t):        # centred at the mean 1: the phase stays slow
            return (np.exp(-1j * t * (m - 1)) * (np.exp(-1j * t / n) * _uniform_square_cf(t / n)) ** n).imag / t
        return 0.5 - integrate.quad(part, 1e-12, reach, limit=5000, epsabs=1e-10)[0] / math.pi
    tail = _tail(tests, level)
    return (float(optimize.brentq(lambda m: cdf(m) - tail, max(1e-9, 1 - 12 * sd), 1 + sd)),
            float(optimize.brentq(lambda m: cdf(m) - 1 + tail, 1 - sd, 1 + 12 * sd)))


def _abs_moment(q: float) -> float:
    """E|x|^q of a standard Gaussian, log-space: 2^(q/2) Gamma((q + 1) / 2) / sqrt(pi)."""
    return math.exp(q / 2 * math.log(2) + gammaln((q + 1) / 2) - 0.5 * math.log(math.pi))


def moment_rel(n: int, p: float, tests: int = 1, level: float = LEVEL) -> float:
    """Relative half-width for mean(|x|**p) of n iid standard Gaussians: z sqrt((E|x|^2p / (E|x|^p)^2 - 1) / n) from
    the exact moments. The CLT's: the two-sided error is O(1/n) and grows with p (p = 3 rejects
    at ~1.2x the level at n = 1024, p = 4 at ~1.5x)."""
    _count(n)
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
    """Half-width for an empirical frequency of n Bernoulli(p) draws: the narrowest symmetric band whose exact binomial
    two-sided rate is at most the level, its edge midway between lattice points (no frequency lies on it)."""
    _count(n)
    assert 0 < p < 1, f"Bernoulli p must lie in (0, 1), got {p}"
    centre, reach = n * p, 2 * z(tests, level) * math.sqrt(n * p * (1 - p)) + 2
    k = np.arange(max(0, math.floor(centre - reach)), min(n, math.ceil(centre + reach)) + 1)
    distance = np.unique(np.abs(k - centre))
    held = _binomial_rate(n, p, distance)[:-1] <= 2 * _tail(tests, level)
    assert held.any(), f"no band of {n} Bernoulli({p}) draws holds the level"
    j = int(np.argmax(held))
    return float((distance[j] + distance[j + 1]) / 2 / n)


def _binomial_rate(n: int, p: float, distance) -> np.ndarray:
    """P(|K - n p| > distance) for K ~ Binomial(n, p), at lattice ``distance``s."""
    d = np.asarray(distance, dtype=float)
    lo, hi = np.ceil(n * p - d - 1e-9), np.floor(n * p + d + 1e-9)
    return stats.binom.cdf(lo - 1, n, p) + stats.binom.sf(hi, n, p)


def gaussian_mean(n: int, sigma: float, tests: int = 1, level: float = LEVEL) -> float:
    """Half-width for the mean of n iid draws of known standard deviation sigma: z sigma / sqrt(n) (exact for Gaussian
    draws, the CLT's otherwise)."""
    _count(n)
    assert sigma >= 0, f"sigma must be nonnegative, got {sigma}"
    return z(tests, level) * sigma / math.sqrt(n)
