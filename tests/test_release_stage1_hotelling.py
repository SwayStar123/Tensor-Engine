from fractions import Fraction
import math

from mpmath import mp
import numpy as np
import pytest
from scipy import stats

from experiments.release import coord
from tests.release_coord import EACH_MODEL, LLAMA_WIDTHS, NOISE, _cov, _ratios


@EACH_MODEL
@pytest.mark.parametrize("correlated", [False, True], ids=["independent", "correlated"])
def test_coord_unmixed_low_side_is_hotellings_t2_at_its_level(arch, correlated):
    """An exact law (null set {0}, `coord.low_side` without a mix) fails the lack of fit at the level, within four
    binomial standard errors, at 10 seeds and level 0.05, whatever the widths' correlation: E z = Qᵀ(m / v) = 0, so
    D² is Hotelling's T²."""
    draws, level = 4000, 0.05
    ratios = np.asarray(_ratios(arch))
    law = np.sqrt(0.1 + 0.1 / ratios)
    cov = _cov(arch, correlated)
    rng = np.random.default_rng(6)
    failed = 0
    for _ in range(draws):
        rms = law * (1 + rng.multivariate_normal(np.zeros(len(law)), cov, size=10))
        failed += coord.lack_of_fit_fails(coord.lack_of_fit(coord.low_side(0.0, 2, [0.5], ratios.tolist(), rms), level))
    assert abs(failed / draws - level) <= 4 * math.sqrt(level * (1 - level) / draws)


@pytest.mark.parametrize("level", [0.05, 1.15e-4, 1e-6, 3e-7])
@pytest.mark.parametrize("seeds", [3, 4, 10, 100, 20000])
def test_certified_threshold_is_at_least_the_exact_quantile(level, seeds):
    """`coord.certified_threshold` (p = 1) has F tail at most ``level`` at 60 digits, and is within 10⁻⁹ of scipy's
    quantile (which falls below the exact one by 2.9·10⁻¹¹ at level 10⁻⁶, three seeds)."""
    found = coord.certified_threshold(level, 1, seeds)
    with mp.workdps(60):
        t = mp.mpf(found.numerator) / found.denominator      # at p = 1 Hotelling's factor p (n − 1) / (n − p) is 1
        d2 = mp.mpf(seeds - 1)
        assert mp.betainc(d2 / 2, mp.mpf(1) / 2, 0, d2 / (d2 + t), regularized=True) <= level
    assert float(found) == pytest.approx(coord.lack_of_fit_threshold(level, 1, seeds), rel=1e-9)


def test_coord_exact_law_rejects_on_its_exact_hotelling_statistic():
    """An exact law is decided by its exact statistic (`coord.exact_hotelling`, against `coord.certified_threshold`):
    RMS ~ n^-0.3 against RMS^2 = a + b / n at Llama's widths, 10 seeds, rejects with the exact statistic, which matches
    the float one; a law that holds is accepted on the same exact statistic."""
    ratios = np.asarray(_ratios("llama"))
    rng = np.random.default_rng(9)
    noise = 1 + NOISE * rng.standard_normal((10, len(ratios)))
    fit = coord.low_side(0.0, 2, [0.5], ratios.tolist(), ratios ** -0.3 * noise)
    found = coord.lack_of_fit(fit, 0.05)
    statistic = 10 * np.asarray(fit["centre"]) @ np.linalg.solve(fit["cov"], fit["centre"])
    assert found["D2_rejects"] and found["D2_reading"] == "Hotelling's T², exact"
    assert found["D2"] == pytest.approx(statistic, rel=1e-9) == float(coord.exact_hotelling(fit))
    held = coord.lack_of_fit(coord.low_side(0.0, 2, [0.5], ratios.tolist(), np.sqrt(0.1 + 0.1 / ratios) * noise), 0.05)
    assert not held["D2_rejects"] and held["D2_reading"] == "Hotelling's T², exact"


def test_coord_exact_law_keeps_its_level_at_rounding_noise():
    """Data on an exact law up to noise of a few ulps (RMS = 1 + 1 / (2r), every value and the law exact floats; 100
    seeds) reject at most at the level plus four binomial standard errors: a float complement of the law's columns
    would leave a rounding bias in z's mean that such noise does not hide."""
    ratios = 2.0 ** np.arange(5)
    law = 1 + 0.5 / ratios
    rng = np.random.default_rng(0)
    draws, level = 40, 0.05
    rejected = 0
    for _ in range(draws):
        rms = law + 2.0 ** -52 * np.round(3 * rng.standard_normal((100, len(ratios))))
        fit = coord.low_side(0.0, 1, [1.0], ratios.tolist(), rms)
        rejected += coord.lack_of_fit_fails(coord.lack_of_fit(fit, level))
    assert rejected / draws <= level + 4 * math.sqrt(level * (1 - level) / draws)


@EACH_MODEL
def test_coord_low_side_needs_more_seeds_than_lack_of_fit_df(arch):
    """Hotelling's T² needs seeds > p: a two-term law at W widths (p = W − 2) is unidentifiable at p seeds."""
    ratios = _ratios(arch)
    p = len(ratios) - 2
    noise = NOISE * np.random.default_rng(8).standard_normal((p, len(ratios)))
    rms = np.sqrt(0.1 + 0.1 / np.asarray(ratios)) * (1 + noise)
    fit = coord.low_side(0.0, 2, [0.5], ratios, rms)
    assert fit["unidentifiable"] == (f"RMS^2 = a n^0 + b n^-1: {p} seeds leave the covariance of the {p} lack-of-fit "
                                     "coordinates singular")


@pytest.mark.parametrize("widths, seeds", [*((widths, len(widths) - 1) for widths in coord.WIDTHS.values()),
                                           (LLAMA_WIDTHS[:3], 3)])
@pytest.mark.parametrize("mean_square, error", [(lambda r: 0.2 / r, "pass"), (lambda r: 0.05 + 0.15 / r, "fail")])
def test_coord_low_side_errs_at_its_level(widths, seeds, mean_square, error):
    """Calibrated at both nulls, multiplicative seed noise at the measured spread (0.5%), at each model's registered
    widths (one seed more than the law's W − 2 lack-of-fit df: Hotelling needs more) and DeepSeek's CPU widths
    (128-512, 3 seeds): a law without its leading term (a = 0) holds (`coord.fit_passes`) at the t-test's level, the
    first look's pass share (`coord.pass_level`), and a law that holds fails at the lack of fit's, the first look's
    fail share over one fit beside its slope check (`coord.test_level`), each within four binomial standard errors."""
    rng = np.random.default_rng(1)
    ratios = [width / widths[0] for width in widths]
    fail, passing = coord.test_level(2, 0), coord.pass_level(0)
    draws, errors = 20000, 0
    for _ in range(draws):
        rms = [[math.sqrt(mean_square(r)) * (1 + 0.005 * rng.standard_normal()) for r in ratios] for _ in range(seeds)]
        errors += coord.fit_passes(coord.low_side(0.0, 2, [0.5], ratios, rms), fail, passing) is (error == "pass")
    level = passing if error == "pass" else fail
    assert abs(errors / draws - level) <= 4 * math.sqrt(level * (1 - level) / draws)


DOUBLINGS = [1, 2, 4, 8, 16, 32]    # the review's ratios: its float annihilator misses the constant by 2⁻⁵⁶..2⁻⁵⁴


def _constant_null_fit(seed, shift=0.0, seeds=200):
    """`coord.low_side` of RMS = 1 + ``shift`` (r / 32)² + 2⁻⁵² noise against RMS = a + b / r at DOUBLINGS (its
    normaliser r⁰ = 1): ``shift`` 0 is an exact null (a constant lies in the law's span)."""
    rng = np.random.default_rng(seed)
    rms = 1 + shift * (np.asarray(DOUBLINGS) / 32.0) ** 2 + 2.0 ** -52 * rng.standard_normal((seeds, len(DOUBLINGS)))
    return coord.low_side(0.0, 1, [1.0], DOUBLINGS, rms)


def test_exact_hotelling_rejects_a_null_whose_noise_is_below_the_float_annihilators_error_at_its_level():
    """A constant mean is in span(1, 1/r) exactly; at noise 2⁻⁵² and 200 seeds the float QR annihilator's error
    (Mᵀ1 ≠ 0) gave noncentrality ~90, rejecting every draw. The exact annihilator's statistic (`coord.exact_hotelling`)
    does not drift: over 40 draws it rejects at most 6 times at level 0.05 (P(Bin(40, 0.05) ≥ 7) < 0.007)."""
    found = [coord.lack_of_fit(_constant_null_fit(seed), 0.05) for seed in range(40)]
    assert sum(coord.lack_of_fit_fails(f) for f in found) <= 6, [f["D2"] for f in found]


def test_exact_hotelling_rejects_an_alternative_at_the_nulls_noise():
    """The detector fires at that operating point: a 2⁻⁴⁶ quadratic bump (outside span(1, 1/r)) under the same 2⁻⁵²
    noise and 200 seeds rejects in every draw, certified."""
    for seed in range(5):
        found = coord.lack_of_fit(_constant_null_fit(seed, shift=2.0 ** -46), 0.05)
        assert found["D2_rejects"] and found["D2_reading"] == "Hotelling's T², exact", found


@pytest.mark.parametrize("seeds", [40, len(DOUBLINGS) - 1])
def test_exact_hotelling_is_hotellings_t2_on_an_exact_annihilator(seeds):
    """On a bump outside span(1, 1/r), `coord.exact_hotelling` (its annihilator enclosed in intervals) is Hotelling's
    T² of Bᵀy for an exact rational annihilator B of X = [1, 1/r] (row i: (1/r₁ − 1/r₂, 1/r₂ − 1/r₀, 1/r₀ − 1/r₁) on
    widths i..i+2, BᵀX = 0 checked exactly), down to W − 1 seeds (one more than its W − 2 lack-of-fit df)."""
    fit = _constant_null_fit(3, shift=2.0 ** -46, seeds=seeds)
    r = [Fraction(x) for x in DOUBLINGS]
    rows = []
    for i in range(len(r) - 2):
        row = [Fraction(0)] * len(r)
        row[i], row[i + 1], row[i + 2] = 1 / r[i + 1] - 1 / r[i + 2], 1 / r[i + 2] - 1 / r[i], 1 / r[i] - 1 / r[i + 1]
        assert sum(row) == 0 and sum(k / x for k, x in zip(row, r)) == 0
        rows.append(row)
    zs = [[sum(k * Fraction(y) for k, y in zip(row, seed)) for row in rows] for seed in fit["samples"]]
    mean = [sum(z[j] for z in zs) / seeds for j in range(len(rows))]
    cov = [[sum((z[i] - mean[i]) * (z[j] - mean[j]) for z in zs) / (seeds - 1) for j in range(len(rows))]
           for i in range(len(rows))]
    system = [row + [m] for row, m in zip(cov, mean)]
    for i in range(len(system)):        # exact Gauss–Jordan on [S | z̄] (S positive definite)
        system[i] = [x / system[i][i] for x in system[i]]
        for other in range(len(system)):
            if other != i:
                system[other] = [x - system[other][i] * y for x, y in zip(system[other], system[i])]
    reference = seeds * sum(m * row[-1] for m, row in zip(mean, system))
    found = coord.exact_hotelling(fit)
    assert found <= reference and float(found) == pytest.approx(float(reference), rel=1e-9)
    assert coord.lack_of_fit(fit, 0.05)["D2_rejects"]


@pytest.mark.parametrize("level", [1e-7, 3e-7, 1.15e-4, 0.05])
@pytest.mark.parametrize("p, seeds", [(1, 3), (2, 7), (4, 7), (4, 200), (3, 2400), (1, 20001)])
def test_certified_threshold_is_an_outward_certified_hotelling_quantile(level, p, seeds):
    """`coord.certified_threshold` is the shared outward-certified F quantile (`experiments.quantiles.f_isf`) times
    Hotelling's p (n − 1) / (n − p): at least the exact quantile (60-digit mpmath reference) and within 10⁻⁹ of it."""
    from experiments.quantiles import f_isf

    found = coord.certified_threshold(level, p, seeds)
    assert found == f_isf(level, p, seeds - p) * Fraction(p * (seeds - 1), seeds - p)
    with mp.workdps(60):
        d1, d2 = mp.mpf(p), mp.mpf(seeds - p)

        def excess(t):
            return mp.betainc(d2 / 2, d1 / 2, 0, d2 / (d2 + d1 * t), regularized=True) - mp.mpf(level)

        guess = mp.mpf(float(stats.f.isf(level, p, seeds - p)))
        exact = mp.findroot(excess, (guess * (1 - mp.mpf(10) ** -6), guess * (1 + mp.mpf(10) ** -6)),
                            solver="anderson") * p * (seeds - 1) / (seeds - p)
        value = mp.mpf(found.numerator) / found.denominator
        assert exact <= value <= exact * (1 + mp.mpf(10) ** -9)


CUBES = [1, 8, 64, 512]    # r^(-2/3) = 1, 1/4, 1/16, 1/64: a non-dyadic exponent whose terms floats hold exactly


def _two_thirds_null(seed, floats=False):
    """`coord.low_side` of 200 seeds of RMS = 2⁻²⁰ + r^(-2/3) (exactly on the law a + b r^(-2/3), power 1, drop 2/3)
    times 1 + 2⁻⁵² noise at CUBES; ``floats``: its exponents read as their floats' binary values (the old record)."""
    rng = np.random.default_rng(seed)
    mean = 2.0 ** -20 + np.array([1, 1 / 4, 1 / 16, 1 / 64])
    fit = coord.low_side(0, 1, [Fraction(2, 3)], CUBES, mean * (1 + 2.0 ** -52 * rng.standard_normal((200, 4))))
    return fit | {"exponents": [str(Fraction(float(Fraction(x)))) for x in fit["exponents"]]} if floats else fit


def test_low_side_records_its_exponents_exactly_so_the_certified_null_is_the_law():
    """A gap of 2/3 is not dyadic: `coord.low_side` records the exponents as exact fractions ("-2/3"), so
    `coord.exact_hotelling`'s X is the law and an exact null at noise 2⁻⁵² is rejected at most 6 times in 40 draws at
    level 0.05 (P(Bin(40, 0.05) ≥ 7) < 0.007); read as floats (r^-0.666…63 misses r^(-2/3) by about one ulp at 512)
    the same draws are rejected in at least 35."""
    assert _two_thirds_null(0)["exponents"] == ["0", "-2/3"]
    for floats, rejected in ((False, lambda k: k <= 6), (True, lambda k: k >= 35)):
        found = [coord.lack_of_fit(_two_thirds_null(seed, floats), 0.05) for seed in range(40)]
        failed = sum(f["D2_rejects"] if floats else coord.lack_of_fit_fails(f) for f in found)    # the null: both fail
        assert rejected(failed), (floats, [f["D2"] for f in found])
