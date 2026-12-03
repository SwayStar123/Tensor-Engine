"""The deterministic equivalent of a Gaussian gradient ensemble's singular values (`tensor_engine.spectral_law`) against
closed forms (Marchenko-Pastur, the free product of two of them), its own closed-form moments, and Monte Carlo of the
ensembles it models, as a convergence statement: the law is exact as the sizes grow, so its gap to the draws must fall."""
from __future__ import annotations

import functools
import math
from collections.abc import Callable

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import gammaln

from tensor_engine import gaussian_moments
from tensor_engine import spectral_law as SL
from tensor_engine.errors import FirstStepRefused
from tensor_engine.spectral_law import Spectrum, spectral_law
from tensor_engine.step_constants import chi_mean
from tests import bands

# The law is checked on its mass, mean and second moment to CHECKED (relative); the closed-form references below
# are exact to 1e-12, so a smooth statistic of the law is compared to it at CHECKED relative.
RELATIVE = SL.CHECKED
# Monte Carlo gaps are judged at three standard errors (a normal quantile of 0.9987, one sided)
SIGMAS = 3.0
SIZES = (1, 2, 4)


def flat(size: float) -> Spectrum:
    return Spectrum.of([1.0], [size])


def sqrt_tau(tau):
    return np.sqrt(tau)


def square_tau(tau):
    return tau ** 2


@pytest.fixture
def fresh():
    """Laws are cached on their arguments: a test patching the module must not read or leave a cached one."""
    spectral_law.cache_clear()
    yield
    spectral_law.cache_clear()


def integral(f: Callable, density: Callable, lo: float, hi: float) -> float:
    """The integral of f(x) density(x) over the support [lo, hi] (lo = 0: a hard edge, cut at 1e-30 hi), in ln x."""
    lo = lo or 1e-30 * hi
    value, _ = quad(lambda s: f(math.exp(s)) * density(math.exp(s)) * math.exp(s), math.log(lo), math.log(hi),
                    epsabs=0.0, epsrel=1e-12, limit=1000)
    return value


def mp_density(ratio: float) -> Callable:
    """The continuous part of the Marchenko-Pastur density of Z^T Z / rows, Z rows x (ratio rows) i.i.d.; its edges."""
    low, high = (1 - math.sqrt(ratio)) ** 2, (1 + math.sqrt(ratio)) ** 2
    return (lambda x: math.sqrt(max((high - x) * (x - low), 0.0)) / (2 * math.pi * ratio * x)), low, high


def mp_sum(f: Callable, cols: int, rows: int) -> float:
    """Sum of f(tau) over the nonzero eigenvalues of Z^T Z (tau = eigenvalue / cols), Z rows x cols i.i.d. standard."""
    density, low, high = mp_density(cols / rows)
    return cols * integral(lambda x: f(x / cols), density, low, high)


def threshold_cell(law: SL.SpectralLaw, level: float) -> float:
    """The most an indicator of tau > level can be off: the quadrature weight of the grid cell the level falls in."""
    above = int(np.searchsorted(law.tau, level))
    return float(law.weights.sum(axis=1)[above - 1:above + 1].sum())


def mp_gap(cols: int, rows: int, law: SL.SpectralLaw | None = None) -> float:
    """The largest relative gap of the law's sums to Marchenko-Pastur, over four statistics, in tolerances (<= 1 passes)."""
    law = law or spectral_law(flat(cols), (flat(rows),))
    level = 1.5 / cols
    worst = 0.0
    for f in (np.sqrt, lambda tau: tau, square_tau):
        worst = max(worst, abs(law.sum(f) / mp_sum(f, cols, rows) - 1.0) / RELATIVE)
    density, low, high = mp_density(cols / rows)
    cut = min(max(cols * level, low), high)
    above = cols * integral(lambda x: 1.0, density, cut, high)
    allowed = RELATIVE * above + threshold_cell(law, level)
    return max(worst, abs(law.sum(lambda tau: (tau > level).astype(float)) - above) / allowed)


@pytest.mark.parametrize("cols,rows,rank,edge", [(100, 400, 100, None), (100, 100, 100, 0.5), (100, 25, 25, None)])
def test_a_flat_gaussian_is_marchenko_pastur(cols, rows, rank, edge):
    """Aspect 1/4, 1 (the hard edge: rank fills both sizes) and 4 (rank rows < cols)."""
    law = spectral_law(flat(cols), (flat(rows),))
    assert (law.rank, law.edge) == (rank, edge)
    assert mp_gap(cols, rows) <= 1.0


def test_a_wrong_aspect_fails_the_marchenko_pastur_check():
    """Planted: the law of 100 x 200 against the reference of 100 x 400."""
    assert mp_gap(100, 400, spectral_law(flat(100), (flat(200),))) > 1.0


def cubic_density(ratios: tuple[float, float]) -> Callable:
    """The density of the free product of two Marchenko-Pastur laws (ratios r1, r2): its Stieltjes transform g = (1 + w) /
    u solves u w = (1 + w)(1 + r1 w)(1 + r2 w), from the S-transform 1 / ((1 + r1 w)(1 + r2 w)); the root in the lower
    half plane (the other two are real or conjugate) carries the density."""
    r1, r2 = ratios

    def density(x: float) -> float:
        roots = np.roots([r1 * r2, r1 * r2 + r1 + r2, 1 + r1 + r2 - x, 1.0])
        return max(0.0, float(-((1 + roots) / x).imag.min())) / math.pi
    return density


def cubic_support(density: Callable, top: float) -> tuple[float, float]:
    """The support's edges (0 for a hard edge) by scanning ln x and bisecting where the density turns on or off."""
    grid = np.geomspace(1e-9 * top, top, 4000)
    inside = np.array([density(x) > 1e-12 for x in grid])
    flips = np.flatnonzero(inside[1:] != inside[:-1])
    assert len(flips) == 1 + (not inside[0]), "one interval of support"
    edges = []
    for i in flips:
        low, high = grid[i], grid[i + 1]
        for _ in range(80):
            mid = math.sqrt(low * high)
            if (density(mid) > 1e-12) == inside[i]:
                low = mid
            else:
                high = mid
        edges.append(low)
    return (0.0, edges[0]) if inside[0] else (edges[0], edges[1])


def product_gap(uses: int, rows: int, cols: int, law: SL.SpectralLaw | None = None) -> float:
    """The largest relative gap of the law's sums to the cubic's, over three statistics, in tolerances (<= 1 passes)."""
    law = law or spectral_law(flat(uses), (flat(rows), flat(cols)))
    ratios = (uses / rows, uses / cols)
    density = cubic_density(ratios)
    low, high = cubic_support(density, 2 * math.prod((1 + math.sqrt(r)) ** 2 for r in ratios))
    worst = 0.0
    for f in (np.sqrt, lambda tau: tau, square_tau):
        reference = uses * integral(lambda x: f(x / uses), density, low, high)
        worst = max(worst, abs(law.sum(f) / reference - 1.0) / RELATIVE)
    return worst


@pytest.mark.parametrize("uses,rows,cols,rank,edge", [(100, 400, 400, 100, None), (60, 60, 60, 60, 1 / 3),
                                                       (24, 6, 9, 6, None)])
def test_two_flat_gaussians_follow_the_free_product_cubic(uses, rows, cols, rank, edge):
    """Aspects (1/4, 1/4), (1, 1) (the hard edge, mass ~ x^1/3) and (4, 8/3) (rank 6 < uses 24)."""
    law = spectral_law(flat(uses), (flat(rows), flat(cols)))
    assert (law.rank, law.edge) == (rank, edge)
    assert product_gap(uses, rows, cols) <= 1.0


def test_a_wrong_aspect_is_far_from_the_free_product_cubic():
    wrong = spectral_law(flat(100), (flat(800), flat(400)))
    assert product_gap(100, 400, 400, wrong) > 1e3


NONFLAT_BASE = ((1.0, 0.4, 0.15), (3, 5, 2))
NONFLAT_ROWS = ((0.3, 1.0, 2.5), (2, 3, 5))
NONFLAT_COLS = ((0.5, 1.2), (7, 4))


def nonflat(scale: int) -> tuple[Spectrum, tuple[Spectrum, Spectrum]]:
    """Non-flat population and factors, every multiplicity times ``scale`` (factors three times: aspects below 1)."""
    return (Spectrum.of(NONFLAT_BASE[0], np.array(NONFLAT_BASE[1]) * scale),
            (Spectrum.of(NONFLAT_ROWS[0], np.array(NONFLAT_ROWS[1]) * 3 * scale),
             Spectrum.of(NONFLAT_COLS[0], np.array(NONFLAT_COLS[1]) * 3 * scale)))


def exact_second_moment(base: Spectrum, factors: tuple[Spectrum, Spectrum]) -> float:
    """E tr(G G^T)^2 / (E tr G G^T)^2 at these sizes, exact (Wick; `gaussian_moments`), G = R^1/2 Z1 M Z2^T B^1/2."""
    def pair(spectrum: Spectrum):
        return np.array(spectrum.values), np.array(spectrum.counts)
    first, second = gaussian_moments.trace_moments(2, pair(factors[0]), pair(factors[1]), pair(base))
    return second / first ** 2


@pytest.mark.parametrize("scale", SIZES)
def test_the_first_moment_is_one_at_every_size(scale):
    """Sum of tau = 1: the law's mass-weighted mean is the ensemble's Frobenius energy."""
    law = spectral_law(*nonflat(scale))
    assert law.sum(lambda tau: tau) == pytest.approx(1.0, rel=RELATIVE, abs=0.0)


def second_moment_excess(laws_base_factors) -> float:
    """How far the gap of Sum tau^2 to its exact value at 4s exceeds half the gap at s (both sizes exact, no noise)."""
    gaps = []
    for base, factors in laws_base_factors:
        law = spectral_law(base, factors)
        gaps.append(abs(law.sum(square_tau) / exact_second_moment(base, factors) - 1.0))
    return gaps[-1] - gaps[0] / 2


def test_the_second_moment_converges_to_the_exact_wick_moment_at_order_one_over_size():
    """The law's Sum tau^2 is the closed form of `_moments`; the exact finite-size value differs at O(1/size), so
    the relative gap at 4s is at most half its value at s (it is a quarter), and the gap at s is not zero."""
    cases = [nonflat(scale) for scale in SIZES]
    assert second_moment_excess([cases[0], cases[2]]) <= 0.0
    first = spectral_law(*cases[0])
    assert abs(first.sum(square_tau) / exact_second_moment(*cases[0]) - 1.0) > 1e3 * RELATIVE


def test_the_second_moment_check_fails_for_a_law_of_the_wrong_ensemble():
    """Planted: the same check on a law whose rows are doubled (an O(1) gap that does not fall)."""
    gaps = []
    for scale in (SIZES[0], SIZES[2]):
        base, (rows, cols) = nonflat(scale)
        wrong = spectral_law(base, (Spectrum.of(rows.values, 2 * np.array(rows.counts)), cols))
        gaps.append(abs(wrong.sum(square_tau) / exact_second_moment(base, (rows, cols)) - 1.0))
    assert gaps[-1] - gaps[0] / 2 > 0.0


FIXED_COUNTS = (1.0, 0.5, 0.2)


def fixed_uses_law(size: float) -> SL.SpectralLaw:
    return spectral_law(Spectrum.of(FIXED_COUNTS), (flat(size), flat(size)))


def fixed_uses_gap(size: float, f: Callable, slope: Callable, law: SL.SpectralLaw | None = None) -> float:
    """The law's sum against the sum at the population (tau_k = c_k / sum c), corrected to first order, in tolerances.

    A population eigenvalue c_k separated from the others moves by the relative shift (1/rows + 1/cols) Sum_j!=k c_j /
    (c_k - c_j) (a spiked-covariance eigenvalue of a Gaussian factor of that dimension); tau_k carries that shift less
    the mean shift. The first-order prediction is exact to a relative O(2 kappa / size), kappa the largest sum of
    c_j / |c_k - c_j| (the next order), plus the law's own relative CHECKED."""
    law = law or fixed_uses_law(size)
    c = np.array(FIXED_COUNTS)
    tau = c / c.sum()
    shift = np.array([2.0 / size * sum(c[j] / (c[k] - c[j]) for j in range(len(c)) if j != k) for k in range(len(c))])
    kappa = max(sum(c[j] / abs(c[k] - c[j]) for j in range(len(c)) if j != k) for k in range(len(c)))
    predicted = float(np.sum(slope(tau) * tau * (shift - tau @ shift)))
    gap = float(law.weights.sum(axis=1) @ f(law.tau)) - float(np.sum(f(tau)))      # the limit, without `values`' motion
    allowed = RELATIVE * float(np.sum(f(tau))) + abs(predicted) * 2.0 * kappa / size
    return abs(gap - predicted) / allowed


@pytest.mark.parametrize("size", [500.0, 1000.0])
def test_with_huge_factors_the_singular_values_sit_on_the_population(size):
    """Fixed uses, growing rows and columns: Sum f(tau) goes to Sum f(c_k / Sum c), to its first-order shift."""
    law = fixed_uses_law(size)
    assert law.rank == 3.0 and law.edge is None
    assert fixed_uses_gap(size, np.sqrt, lambda tau: 0.5 / np.sqrt(tau)) <= 1.0
    assert fixed_uses_gap(size, square_tau, lambda tau: 2 * tau) <= 1.0


def test_the_fixed_uses_check_fails_on_the_population_without_its_shift():
    """Planted: a law of factors a tenth the size moves 10 times as far, so the 1000-size prediction is far off."""
    assert fixed_uses_gap(1000.0, np.sqrt, lambda tau: 0.5 / np.sqrt(tau), fixed_uses_law(100.0)) > 1.0


def test_a_rank_one_population_is_one_singular_value_at_one():
    law = spectral_law(Spectrum.of([3.0]), (flat(50), Spectrum.of([2.0, 1.0], [30, 10])))
    assert law.rank == 1.0
    assert law.tau[-1] == pytest.approx(1.0, rel=RELATIVE, abs=0.0)
    assert law.weights[-1, 0] == pytest.approx(1.0, abs=SL.SINGLE)
    assert law.weights[:-1].sum() < RELATIVE


def test_a_carried_sum_is_the_law_s_sum_for_flat_rows():
    base, (_, cols) = nonflat(1)
    law = spectral_law(base, (flat(9), cols))
    for f in (np.sqrt, square_tau, lambda tau: (tau > 0.01).astype(float)):
        total = float(np.dot(law.population.counts, law.carried(f)))
        assert total == pytest.approx(law.sum(f), rel=1e-12, abs=0.0)


def test_the_rows_response_has_its_closed_form_first_moment():
    """Non-flat rows: E[A Q] = C m1(cols) along each population eigenvector, at the law's scale sum(C) m1(rows)
    m1(cols) (exact under `values`' motion at power 1); the carried density's own first moment differs."""
    base, (rows, cols) = nonflat(1)
    law = spectral_law(base, (rows, cols))
    expected = np.array(base.values) / (base.size * base.moment(1) * rows.moment(1))
    np.testing.assert_allclose(law.carried(lambda tau: tau, 1.0), expected, rtol=RELATIVE, atol=0.0)
    carried = (law.tau @ law.weights) / np.array(base.counts)
    assert float(np.max(np.abs(carried / expected - 1.0))) > 100 * RELATIVE


KERNEL_ROWS, KERNEL_COLS, KERNEL_POPULATION = ((0.3, 1.0, 2.5), (3, 1, 2)), ((0.5, 1.5), (8, 8)), ((1.0, 0.4), (6, 6))
KERNEL_DRAWS = 2000


@functools.cache
def response_kernel_draws(scale: int, seed: int) -> tuple[list[float], np.ndarray]:
    """Per population eigenvalue, E diag Y over draws of Y = W_d0 W_x psi(W_d W_x), psi = lambda^(-1/2) on the nonzero
    eigenvalues (W_d0 = Z1^T Z1, W_d = Z1^T R Z1, W_x = X^T B X, X = Z2 C^1/2; rows 6s < uses 12s < columns 16s, so W_d
    is singular), as (the law's sqrt(E ||G||_F^2) carried(sqrt, 1/2) and the draws' (mean, standard error)) per
    eigenvalue. psi(W_d W_x) = W_x^-1/2 psi(S) W_x^1/2 with S = W_x^1/2 W_d W_x^1/2 symmetric (a non-symmetric product
    of a singular W_d is defective in floating point)."""
    rows, cols, c = (np.repeat(v, np.array(n) * scale) for v, n in (KERNEL_ROWS, KERNEL_COLS, KERNEL_POPULATION))
    law = spectral_law(Spectrum.of(KERNEL_POPULATION[0], np.array(KERNEL_POPULATION[1]) * scale),
                       (Spectrum.of(KERNEL_ROWS[0], np.array(KERNEL_ROWS[1]) * scale),
                        Spectrum.of(KERNEL_COLS[0], np.array(KERNEL_COLS[1]) * scale)))
    rng = np.random.default_rng(seed)
    groups = np.array([c == v for v in law.population.values], dtype=float)
    groups /= groups.sum(axis=1, keepdims=True)
    diagonals = np.empty((KERNEL_DRAWS, len(c)))
    for i in range(KERNEL_DRAWS):
        z, x = rng.standard_normal((len(rows), len(c))), rng.standard_normal((len(cols), len(c))) * np.sqrt(c)
        w_x = x.T @ (cols[:, None] * x)
        values, vectors = np.linalg.eigh(w_x)
        root = (vectors * np.sqrt(values)) @ vectors.T
        lam, v = np.linalg.eigh(root @ (z.T @ (rows[:, None] * z)) @ root)
        psi = np.where(lam > 1e-9 * lam.max(), np.abs(lam) ** -0.5, 0.0)
        diagonals[i] = np.diag(z.T @ z @ root @ ((v * psi) @ v.T) @ root)
    drawn = diagonals @ groups.T
    energy = rows.sum() * cols.sum() * c.sum()
    return (math.sqrt(energy) * law.carried(np.sqrt, 0.5), math.sqrt(energy) * (np.sqrt(law.tau) @ law.weights)
            / np.array(law.population.counts)), drawn


def kernel_comparison(flat_kernel: bool) -> list[tuple[list[float], list[tuple[float, float]]]]:
    """Per population eigenvalue: the law's (or the flat kernel's) values and the draws' (mean, standard error) at s, 2s, 4s."""
    runs = [response_kernel_draws(scale, 7 + i) for i, scale in enumerate(SIZES)]
    return [([run[0][flat_kernel][k] for run in runs],
             [(run[1][:, k].mean(), run[1][:, k].std() / math.sqrt(KERNEL_DRAWS)) for run in runs])
            for k in range(len(KERNEL_POPULATION[0]))]


def test_the_rows_response_kernel_has_the_shape_of_the_mean_response_of_nonflat_rows():
    """E[W_d0 W_x psi(W_d W_x)] (the polar map, chi = sqrt) along each population eigenvector is the law's
    sqrt(E ||G||_F^2) carried(sqrt, 1/2): its gap falls with the size (a convergence statement at s, 2s, 4s, resolved at
    s), for strongly non-flat rows where the first moment alone does not fix the kernel."""
    for laws, estimates in kernel_comparison(flat_kernel=False):
        assert resolved(laws, estimates)
        assert convergence_excess(laws, estimates) <= 0.0


def test_the_response_kernel_check_fails_for_the_flat_kernel():
    """Planted: the carried density without the rows' theta (what the law would give were the rows flat) is far from
    the draws at every size."""
    for laws, estimates in kernel_comparison(flat_kernel=True):
        assert convergence_excess(laws, estimates) > 0.0
        assert all(abs(law - mean) / law > 0.1 for law, (mean, _) in zip(laws, estimates))


# `_norm_rule`'s worst relative error over the checks below (mass, E x, E x^2, E sqrt x at the shapes of the test) was
# 1.25e-6 (E x^2 at shape 1/2); the bound is one power of ten above it: 24 Gauss-Legendre nodes over 14 widths of a
# smooth, Gaussian-like density in the root
NORM_RULE_ACCURACY = 1e-5
NORM_SHAPES = (0.5, 1.0, 1.5, 2.0, 8.0, 64.0, 2000.0)


def norm_rule_error(shape: float) -> float:
    """The rule's worst relative error against Gamma(shape) / shape's mass 1, mean 1, E x^2 = 1 + 1 / shape and
    E sqrt(x) = Gamma(shape + 1/2) / (Gamma(shape) sqrt(shape))."""
    x, w = SL._norm_rule(shape)
    root = math.exp(gammaln(shape + 0.5) - gammaln(shape)) / math.sqrt(shape)
    return max(abs(w.sum() - 1.0), abs(w @ x - 1.0), abs(w @ x ** 2 / (1.0 + 1.0 / shape) - 1.0),
               abs(w @ np.sqrt(x) / root - 1.0))


@pytest.mark.parametrize("shape", NORM_SHAPES)
def test_the_norm_rule_integrates_the_gamma_moments(shape):
    assert norm_rule_error(shape) <= NORM_RULE_ACCURACY


def test_the_norm_rule_check_fails_for_a_rule_of_six_nodes(monkeypatch):
    """Planted: 6 nodes instead of 24 leave the half-shape density's moments off by far more than the bound."""
    monkeypatch.setattr(SL, "NORM_NODES", 6)
    assert norm_rule_error(0.5) > NORM_RULE_ACCURACY


@pytest.mark.parametrize("shape", NORM_SHAPES)
def test_two_moments_enclose_every_laws_moment(shape):
    """`moment_bounds`: the law on {0, 1 + 1 / shape} of mean 1 and variance 1 / shape attains the end away from 1,
    a Gamma's moment lies strictly inside off the two fixed orders, where both ends are the known moment, and a fixed
    x has both ends 1 at any order."""
    top = 1 + 1 / shape
    atoms = ((0.0, 1 - 1 / top), (top, 1 / top))

    def moment(power):
        return sum(mass * value ** power for value, mass in atoms)
    assert (moment(1), moment(2)) == pytest.approx((1.0, top), rel=1e-12)       # variance 1 / shape
    for power in (0.25, 0.5, 1.5):
        lower, upper = SL.moment_bounds(shape, power)
        assert moment(power) == pytest.approx(lower if power < 1 else upper, rel=1e-12)
        assert (upper if power < 1 else lower) == 1.0 and lower < SL._gamma_moment(shape, power) < upper
    assert SL.moment_bounds(shape, 1.0) == (1.0, 1.0) and SL.moment_bounds(shape, 2.0) == (top, top)
    assert SL.moment_bounds(math.inf, 3.0) == (1.0, 1.0)
    with pytest.raises(ValueError, match=r"p in \[0, 2\] only"):
        SL.moment_bounds(shape, 2.5)


def rank_one(*sizes: int) -> SL.SpectralLaw:
    """One population eigenvalue, once, and flat Gaussian factors of the given sizes."""
    return spectral_law(Spectrum.of([1.0]), tuple(flat(size) for size in sizes))


def rank_one_gaps(law: SL.SpectralLaw, sizes: tuple[int, ...]) -> list[float]:
    """The relative gaps of the single value's sums to their closed forms, per unit of its mass (the law holds it to
    `SINGLE` of one): ||G||_F = |a_1| |a_2|, so E ||G||_F sum_j sqrt(tau_j) = E sqrt(xi) = prod E chi_k / sqrt(k); tau = 1
    whatever xi, so f(tau) is f(1) (f(0) = 0: mass outside the value sits at tau ~ 0) and E ||G||_F^2 tau = E xi = 1."""
    mass = float(law.weights[law.single].sum())
    root = math.prod(chi_mean(k) / math.sqrt(k) for k in sizes)

    def wave(tau):
        return np.sin(3.0 * tau) + tau ** 2

    return [abs(law.sum(np.sqrt, 0.5) / mass / root - 1.0), abs(law.sum(lambda tau: tau, 1.0) / mass - 1.0),
            abs(law.sum(wave, 0.0) / mass / (math.sin(3.0) + 1.0) - 1.0)]


@pytest.mark.parametrize("sizes", [(4, 4), (12, 20), (1, 7), (200, 300), (9,), (1,)])
def test_a_rank_one_gradient_is_exact_under_the_norm_motion(sizes):
    """One eigenvalue and flat factors: a single value at tau = 1; the factors' Gaussian norms enter in closed form
    (the chi^2 moments), to rounding."""
    law = rank_one(*sizes)
    assert law.single.sum() == 1 and abs(law.weights[law.single].sum() - 1.0) < SL.SINGLE
    assert law.tau[law.single][0] == pytest.approx(1.0, rel=SL.CHECKED, abs=0.0)
    assert max(rank_one_gaps(law, sizes)) <= 1e-12


def test_a_rank_one_gradient_over_a_factor_of_less_than_one_coordinate_is_refused():
    """A factor whose form has effective size 0.04 (a coordinate of multiplicity 0.01 holds it) is no Gamma: the closed
    form refuses it as the rule does; the same factor at multiplicity 1 (effective size 1.02) reads its matched Gamma's
    E sqrt(x)."""
    with pytest.raises(FirstStepRefused, match="effective size 0.0396 < 1"):
        spectral_law(Spectrum.of([1.0]), (Spectrum.of([1.0, 100.0], [1.0, 0.01]),)).sum(np.sqrt, 0.5)
    law = spectral_law(Spectrum.of([1.0]), (Spectrum.of([1.0, 100.0]),))
    (shape,) = law.norms
    assert shape == pytest.approx(101.0 ** 2 / (2 * 10001.0))
    root = math.exp(gammaln(shape + 0.5) - gammaln(shape)) / math.sqrt(shape)
    assert law.sum(np.sqrt, 0.5) == pytest.approx(root, rel=SL.SINGLE)


def test_the_rank_one_check_fails_without_the_norm_motion():
    """Planted: the unmoved law reads E sqrt(xi) as 1, off by the factors' Jensen gap (1 - chi_4^2 / 4 = 0.12)."""
    law = rank_one(4, 4)
    unmoved = float(law.weights.sum(axis=1) @ np.sqrt(law.tau))
    assert abs(unmoved / (chi_mean(4) ** 2 / 4.0) - 1.0) > 0.1


def test_every_population_eigenvalue_carries_one_singular_value_when_the_uses_are_the_rank():
    """Uses 20 < rows, cols: no population direction has an atom at zero, so each carries mass one (to the law's
    mass check)."""
    base = Spectrum.of([2.0, 1.0, 0.3], [5, 10, 5])
    law = spectral_law(base, (flat(60), Spectrum.of([0.5, 2.0], [40, 40])))
    assert law.rank == 20.0
    np.testing.assert_allclose(law.carried(lambda tau: np.ones_like(tau)), 1.0, rtol=RELATIVE, atol=0.0)


def test_a_rank_deficient_ensemble_carries_less_than_one_per_direction():
    """Uses 20 > rows 5: the carried mass of a direction is the part of it the rank holds, at most rank / uses
    on average (an exact identity: the weights' total is the rank)."""
    base = Spectrum.of([2.0, 1.0, 0.3], [5, 10, 5])
    law = spectral_law(base, (flat(5), flat(80)))
    carried = law.carried(lambda tau: np.ones_like(tau))
    assert np.dot(base.counts, carried) == pytest.approx(5.0, rel=RELATIVE, abs=0.0)
    assert np.all(carried < 1.0) and np.all(carried > 0.0)


def test_spectrum_keeps_every_positive_mode_and_merges_equal_eigenvalues():
    assert Spectrum.of([1.0, 1e-13, 2.0, 1.0]) == Spectrum((1e-13, 1.0, 2.0), (1.0, 2.0, 1.0))
    assert Spectrum.of([1.0, 0.0, -1e-17, 1.0]) == Spectrum((1.0,), (2.0,))
    assert Spectrum.of([3.0, 1.0, 3.0], [2.0, 5.0, 4.0]) == Spectrum((1.0, 3.0), (5.0, 6.0))
    assert Spectrum.of([1.0, 2.0], [0.0, 3.0]) == Spectrum((2.0,), (3.0,))
    assert Spectrum.of([]) == Spectrum((), ())
    assert Spectrum.of([1.0, 2.0], [2.0, 2.0]).moment(2) == pytest.approx((1 * 2 + 4 * 2) / 4)
    assert Spectrum.of([1.0, 2.0], [2.0, 2.0]).size == 4.0


@pytest.mark.parametrize("values,counts", [([1.0, 2.0], [1.0]), ([1.0, math.nan], None), ([1.0, 2.0], [1.0, -1.0])])
def test_spectrum_refuses_inconsistent_input(values, counts):
    with pytest.raises(ValueError, match="finite eigenvalues with nonnegative counts"):
        Spectrum.of(values, counts)


@pytest.mark.parametrize("base,factors", [(Spectrum.of([]), (flat(5),)), (flat(3), (Spectrum.of([]),)),
                                          (flat(3), (flat(5), Spectrum.of([])))])
def test_an_empty_population_or_factor_is_refused(base, factors):
    with pytest.raises(ValueError, match="nonzero population and nonzero factor covariances"):
        spectral_law(base, factors)


def test_a_closed_form_that_disagrees_with_the_solved_law_is_refused(monkeypatch, fresh):
    real = SL._moments
    monkeypatch.setattr(SL, "_moments", lambda base, factors: (1.001 * real(base, factors)[0], real(base, factors)[1]))
    with pytest.raises(FirstStepRefused, match="misses its closed-form mass, mean or second moment by 0.001"):
        spectral_law(flat(30), (flat(60),))


def test_a_law_that_does_not_settle_is_refused(monkeypatch, fresh):
    monkeypatch.setattr(SL, "PASSES", 1)
    with pytest.raises(FirstStepRefused, match="did not settle in 1 refinement passes"):
        spectral_law(flat(30), (flat(60),))


def test_a_smoothed_real_axis_is_refused_by_the_moment_check(monkeypatch, fresh):
    """Planted: the density read 1e-3 off the real axis is Cauchy smoothed; the closed-form moments catch it."""
    assert mp_gap(100, 400) <= 1.0
    spectral_law.cache_clear()
    monkeypatch.setattr(SL, "REAL_AXIS", 1e-3)
    with pytest.raises(FirstStepRefused, match="misses its closed-form mass, mean or second moment"):
        spectral_law(flat(100), (flat(400),))


class Draws:
    """``count`` draws of G = R^1/2 Z1 M Z2^T B^1/2 (``root`` = M, rows x K and cols x K Gaussian factors) or of
    G = R^1/2 Z B^1/2 (``root`` None), as the per-draw statistics of its singular values the law predicts: their sum,
    their squares' sum (the energy), their fourth powers', the top one squared over the energy, and the weight of the
    top right singular vector off the first column (meaningful for cols <= rows, as in the spike)."""

    def __init__(self, rows, cols, root, count, seed):
        rng = np.random.default_rng(seed)
        self.root_energy, self.energy, self.fourth, self.top, self.leak = (np.empty(count) for _ in range(5))
        for i in range(count):
            if root is None:
                matrix = rng.standard_normal((len(rows), len(cols)))
            else:
                matrix = rng.standard_normal((len(rows), len(root))) @ root @ rng.standard_normal((len(cols), len(root))).T
            matrix = np.sqrt(rows)[:, None] * matrix * np.sqrt(cols)[None, :]
            gram = matrix.T @ matrix if len(cols) <= len(rows) else matrix @ matrix.T
            squares, vectors = np.linalg.eigh(gram)        # the nonzero squared singular values, ascending
            squares = np.clip(squares, 0.0, None)
            self.root_energy[i], self.energy[i], self.fourth[i] = np.sqrt(squares).sum(), squares.sum(), (squares ** 2).sum()
            self.top[i], self.leak[i] = squares[-1] / self.energy[i], 1.0 - vectors[0, -1] ** 2


def ratio_estimate(numerator: np.ndarray, energy: np.ndarray, power: float) -> tuple[float, float]:
    """mean(numerator) / mean(energy)^power and its standard error (delta method: the influence of each draw)."""
    top, bottom = numerator.mean(), energy.mean()
    influence = (numerator - top) / bottom ** power - power * top * (energy - bottom) / bottom ** (power + 1)
    return float(top / bottom ** power), float(influence.std(ddof=1) / math.sqrt(len(numerator)))


def mean_estimate(values: np.ndarray) -> tuple[float, float]:
    return float(values.mean()), float(values.std(ddof=1) / math.sqrt(len(values)))


def convergence_excess(laws: list[float], estimates: list[tuple[float, float]]) -> float:
    """By how much the relative gap at the largest size (4s) exceeds its O(1/size) allowance: half the gap at the
    smallest (s), plus SIGMAS standard errors of the former and half as many (the weight of the latter's) of the
    latter. <= 0 passes. The true gap falls as 1/size, a quarter, so half leaves room; a bias that does not fall
    exceeds it."""
    gaps = [abs(law - draw) / law for law, (draw, _) in zip(laws, estimates)]
    errors = [error / law for law, (_, error) in zip(laws, estimates)]
    return gaps[-1] - (gaps[0] / 2 + SIGMAS * errors[-1] + SIGMAS / 2 * errors[0])


def resolved(laws: list[float], estimates: list[tuple[float, float]]) -> bool:
    """The gap at the smallest size is above SIGMAS standard errors: the draws can see the finite-size effect."""
    return abs(laws[0] - estimates[0][0]) > SIGMAS * estimates[0][1]


def population_of_correlated_uses() -> tuple[np.ndarray, np.ndarray]:
    """C = C_d^1/2 C_x C_d^1/2 (6 uses: T = 2 tokens, B = 3 blocks), C_d = I_B (x) D, C_x = I_B (x) E + 1 1^T (x) F:
    its distinct eigenvalues (rounded to 10 digits: equal ones merge) and the symmetric root of C."""
    d_root = np.diag(np.sqrt([0.5, 2.0]))
    e = np.linalg.inv(d_root) @ np.array([[1.5, 0.5], [0.5, 1.5]]) @ np.linalg.inv(d_root)
    cd_root = np.kron(np.eye(3), d_root)
    c = cd_root @ (np.kron(np.eye(3), e) + np.kron(np.ones((3, 3)), e / 3)) @ cd_root
    values, vectors = np.linalg.eigh(c)
    return np.round(values, 10), vectors @ np.diag(np.sqrt(values)) @ vectors.T


class Ensemble:
    """An ensemble at sizes s, 2s, 4s: the law's arguments and the draws, kept per size."""

    def __init__(self, spectra: Callable, draws_at: Callable, seed: int):
        self.laws = [spectral_law(*spectra(scale)) for scale in SIZES]
        self.draws = [draws_at(scale, 100 * seed + i) for i, scale in enumerate(SIZES)]

    def statistic(self, law_of: Callable, estimate_of: Callable) -> tuple[list[float], list[tuple[float, float]]]:
        return [law_of(law) for law in self.laws], [estimate_of(draws) for draws in self.draws]


ROW_VALUES, COL_VALUES = (0.3, 2.5), (0.5, 2.5)
DRAW_COUNT = 2000


def two_factor_spectra(scale: int):
    values, _ = population_of_correlated_uses()
    uniq, counts = np.unique(values, return_counts=True)
    return (Spectrum.of(uniq, counts * scale), (Spectrum.of(ROW_VALUES, [3 * scale, 6 * scale]),
                                                 Spectrum.of(COL_VALUES, [4 * scale, 4 * scale])))


def two_factor_draws(scale: int, seed: int) -> Draws:
    _, root = population_of_correlated_uses()
    return Draws(np.repeat(ROW_VALUES, [3 * scale, 6 * scale]), np.repeat(COL_VALUES, [4 * scale, 4 * scale]),
                 np.kron(root, np.eye(scale)), DRAW_COUNT, seed)


def one_factor_spectra(scale: int):
    return (Spectrum.of([0.5, 1.0, 2.5], [4 * scale, 5 * scale, 3 * scale]),
            (Spectrum.of([0.3, 1.5], [10 * scale, 14 * scale]),))


def one_factor_draws(scale: int, seed: int) -> Draws:
    return Draws(np.repeat([0.3, 1.5], [10 * scale, 14 * scale]),
                 np.repeat([0.5, 1.0, 2.5], [4 * scale, 5 * scale, 3 * scale]), None, DRAW_COUNT, seed)


SPIKE = 50.0
SPIKE_DRAWS = 4000


def spike_spectra(scale: int):
    return Spectrum.of([SPIKE, 1.0], [1, 20 * scale - 1]), (flat(40 * scale),)


def spike_draws(scale: int, seed: int) -> Draws:
    return Draws(np.ones(40 * scale), np.r_[SPIKE, np.ones(20 * scale - 1)], None, SPIKE_DRAWS, seed)


@pytest.fixture(scope="module")
def two_factor() -> Ensemble:
    return Ensemble(two_factor_spectra, two_factor_draws, 1)


@pytest.fixture(scope="module")
def one_factor() -> Ensemble:
    return Ensemble(one_factor_spectra, one_factor_draws, 2)


@pytest.fixture(scope="module")
def spiked() -> Ensemble:
    return Ensemble(spike_spectra, spike_draws, 3)


POWER_STATISTICS = {
    "sum of singular values": (lambda law: law.sum(np.sqrt), lambda d: ratio_estimate(d.root_energy, d.energy, 0.5)),
    "sum of fourth powers": (lambda law: law.sum(square_tau), lambda d: ratio_estimate(d.fourth, d.energy, 2.0)),
}


@pytest.mark.parametrize("name", POWER_STATISTICS)
@pytest.mark.parametrize("ensemble", ["two_factor", "one_factor"])
def test_the_law_converges_to_the_draws_at_order_one_over_size(ensemble, name, request):
    """Relative gap to E Sum sqrt(lambda) / sqrt(E Sum lambda) (and the fourth-power analogue) at sizes s, 2s, 4s:
    4s's is at most half of s's plus its noise (the finite-size error of the deterministic equivalent is O(1/size))."""
    law_of, estimate_of = POWER_STATISTICS[name]
    laws, estimates = request.getfixturevalue(ensemble).statistic(law_of, estimate_of)
    assert resolved(laws, estimates), "the smallest size's finite-size gap is below the draws' noise: nothing is tested"
    assert convergence_excess(laws, estimates) <= 0.0


@pytest.mark.parametrize("name", POWER_STATISTICS)
def test_the_convergence_check_fails_for_a_law_with_half_the_rows(name, two_factor):
    """Planted: the same draws against the law of an ensemble at twice the aspect (half the rows)."""
    law_of, estimate_of = POWER_STATISTICS[name]
    wrong = []
    for scale in SIZES:
        base, (rows, cols) = two_factor_spectra(scale)
        wrong.append(spectral_law(base, (Spectrum.of(rows.values, np.array(rows.counts) / 2), cols)))
    laws = [law_of(law) for law in wrong]
    estimates = [estimate_of(draws) for draws in two_factor.draws]
    assert convergence_excess(laws, estimates) > 0.0


def top_point(law: SL.SpectralLaw) -> float:
    return float(law.tau[-1])


def test_the_spike_is_a_single_point_at_the_mean_of_its_squared_singular_value(spiked):
    """One eigenvalue 50 times the rest is a component of one singular value: a point holding mass one."""
    for law in spiked.laws:
        assert abs(law.weights[-1].sum() - 1.0) < SL.SINGLE
        assert law.tau[-1] > law.tau[-2]
    laws = [top_point(law) for law in spiked.laws]
    estimates = [mean_estimate(draws.top) for draws in spiked.draws]
    assert resolved(laws, estimates)
    assert convergence_excess(laws, estimates) <= 0.0


def test_the_spike_carries_its_eigenvector_overlap(spiked):
    """The top point's response weight at the spike's eigenvalue is E (top singular vector . e_spike)^2,
    strictly between 0 and 1; its leak 1 - overlap is compared (the overlap itself is within 1e-3 of 1)."""
    laws, estimates = [], []
    for law, draws in zip(spiked.laws, spiked.draws):
        overlap = law.response[np.flatnonzero(law.single)[-1], law.population.values.index(SPIKE)]
        assert 0.0 < overlap < 1.0
        laws.append(1.0 - float(overlap))
        estimates.append(mean_estimate(draws.leak))
    assert resolved(laws, estimates)
    assert convergence_excess(laws, estimates) <= 0.0


def test_the_spike_checks_fail_for_a_wrong_aspect_and_a_wrong_spike(spiked):
    """Planted: the leak against the law of half the rows (twice the aspect), the location against the law of a spike
    of half the size (the location hardly depends on the aspect: the spike dominates the energy)."""
    leak, location = [], []
    for scale in SIZES:
        base, (rows,) = spike_spectra(scale)
        half_rows = spectral_law(base, (flat(rows.size / 2),))
        leak.append(1.0 - float(half_rows.response[np.flatnonzero(half_rows.single)[-1], 1]))
        weak = spectral_law(Spectrum.of([SPIKE / 2, 1.0], base.counts), (rows,))
        location.append(top_point(weak))
    assert convergence_excess(leak, [mean_estimate(d.leak) for d in spiked.draws]) > 0.0
    assert convergence_excess(location, [mean_estimate(d.top) for d in spiked.draws]) > 0.0


def bumpy(tau):
    """A statistic sensitive to where the top value sits: sqrt(tau) cos(6 sqrt(tau)), turning twice over [0, 1]."""
    return np.sqrt(tau) * np.cos(6.0 * np.sqrt(tau))


class MovedDraws:
    """``count`` draws of G = Z1 M Z2^T (rows x K, cols x K Gaussian, M = diag(sqrt(c))): per draw the energy and
    Sum_j bumpy(tau_j), tau_j the squared singular values over the energy (from the K x K factor of G's QR)."""

    def __init__(self, rows, cols, population, count, seed):
        rng = np.random.default_rng(seed)
        root = np.sqrt(population)
        self.energy, self.total = np.empty(count), np.empty(count)
        for i in range(count):
            left = np.linalg.qr(rng.standard_normal((rows, len(root))) * root, mode="r")
            right = np.linalg.qr(rng.standard_normal((cols, len(root))), mode="r")
            squares = np.linalg.svd(left @ right.T, compute_uv=False) ** 2
            self.energy[i] = squares.sum()
            self.total[i] = bumpy(squares / self.energy[i]).sum()


def moved_spectra(scale: int):
    return Spectrum.of([SPIKE, 1.0], [1, 20 * scale - 1]), (flat(40 * scale), flat(60 * scale))


def moved_draws(scale: int, seed: int) -> MovedDraws:
    return MovedDraws(40 * scale, 60 * scale, np.r_[SPIKE, np.ones(20 * scale - 1)], SPIKE_DRAWS, seed)


@pytest.fixture(scope="module")
def moved() -> Ensemble:
    return Ensemble(moved_spectra, moved_draws, 4)


MOVED_STATISTICS = {
    "normalised": (0.0, lambda d: mean_estimate(d.total)),
    "with the Frobenius norm": (0.5, lambda d: ratio_estimate(d.total * np.sqrt(d.energy), d.energy, 0.5)),
}


@pytest.mark.parametrize("name", MOVED_STATISTICS)
def test_the_single_value_law_converges_to_the_draws_at_order_one_over_size(name, moved):
    """E Sum_j bumpy(tau_j) (power 0) and E (||G||_F / sqrt(E ||G||_F^2)) Sum_j bumpy(tau_j) (power 1/2) of a spiked
    two-factor ensemble, at sizes s, 2s, 4s: the law with the single value's motion (`SpectralLaw.sum`)."""
    power, estimate_of = MOVED_STATISTICS[name]
    laws = [law.sum(bumpy, power) for law in moved.laws]
    estimates = [estimate_of(draws) for draws in moved.draws]
    assert resolved(laws, estimates), "the smallest size's finite-size gap is below the draws' noise: nothing is tested"
    assert convergence_excess(laws, estimates) <= 0.0


@pytest.mark.parametrize("name", MOVED_STATISTICS)
def test_the_unmoved_law_is_farther_from_the_draws_at_the_smallest_size(name, moved):
    """Planted: the same sum without the motion (the law's limit) is off by more than the moved law's gap and the
    draws' noise, so the check above can tell the difference."""
    power, estimate_of = MOVED_STATISTICS[name]
    law, (draw, error) = moved.laws[0], estimate_of(moved.draws[0])
    unmoved = float(law.weights.sum(axis=1) @ bumpy(law.tau))
    assert abs(unmoved - draw) - abs(law.sum(bumpy, power) - draw) > SIGMAS * error


def test_a_response_that_misses_its_closed_form_first_moment_is_refused(monkeypatch, fresh):
    """Planted: the rows' response scaled by 1.01 (non-flat rows, where it is solved rather than the carried density)."""
    real = SL._Equations.response
    monkeypatch.setattr(SL._Equations, "response", lambda self, x, y: 1.01 * real(self, x, y))
    with pytest.raises(FirstStepRefused, match="mean response of a .* misses its closed-form first moment by 0.01"):
        spectral_law(*nonflat(1))


def test_resolved_drops_what_the_eigensolver_cannot_tell_from_zero_and_keeps_the_rest():
    """A value at most len * eps of the largest (`numpy.linalg.matrix_rank`'s rule) is zero, one above it (1e-13 of the
    largest, a real mode) is kept, negative rounding is zero, and an empty input stays empty."""
    eps = np.finfo(float).eps
    cut = 5 * eps * 2.0
    out = SL.resolved([2.0, cut, cut * (1 + 1e-9), 1e-13, 0.0])
    np.testing.assert_array_equal(out, [2.0, 0.0, cut * (1 + 1e-9), 1e-13, 0.0])
    np.testing.assert_array_equal(SL.resolved([1.0, -1e-3, 4e-16]), [1.0, 0.0, 0.0])
    assert SL.resolved([]).size == 0


def test_a_population_mode_far_below_the_rest_still_counts_toward_the_rank():
    """Population (1, 1e-13) on flat 64 x 64 factors is two uses: rank 2 (an eigenvalue dropped below 1e-12 of the
    largest would give rank 1, and the exact inverse step's gain, the rank, 1)."""
    law = spectral_law(Spectrum.of([1.0, 1e-13]), (flat(64), flat(64)))
    assert law.rank == 2.0
    assert float(law.weights.sum()) == pytest.approx(2.0, rel=RELATIVE, abs=0.0)


@pytest.mark.parametrize("base,shapes,matched", [(flat(8), (4.0, 32.0), False), (Spectrum.of([1.0, 3.0], [4, 4]), (3.2, 32.0), True)])
def test_a_single_row_over_several_uses_takes_its_norms_from_the_uses_and_the_columns(base, shapes, matched):
    """One row: the gradient is rank one and ||G||_F^2 over its mean is the product of the uses' and the columns' Gaussian
    quadratic forms (the row's Gaussian is the vector it projects on): their Gamma shapes size m1^2 / (2 m2), not the size-1
    row's 1/2; exact only where both are flat."""
    law = spectral_law(base, (flat(1), flat(64)))
    assert law.rank == 1.0 and law.norms == pytest.approx(shapes, rel=1e-12)
    assert 0.5 not in law.norms
    assert law.matched is matched


BBP_DRAWS = 1000


def bbp_tau(n: int, d: int, theta: float) -> float:
    """The outlier's squared singular value over ||G||_F^2, Baik-Ben Arous-Peche: the sample covariance of d vectors with
    one population eigenvalue theta among n - 1 ones, at ratio r = n / d, has its outlier at theta (1 + r / (theta - 1))
    (units of the unit eigenvalue's Marchenko-Pastur bulk) above theta = 1 + sqrt(r); ||G||_F^2 / d is theta + n - 1."""
    return theta * (1.0 + n / d / (theta - 1.0)) / (theta + n - 1.0)


def spiked_lookup_law(n: int, d: int, theta: float) -> SL.SpectralLaw:
    return spectral_law(Spectrum.of([theta, 1.0], [1, n - 1]), (flat(d),))


def top_support(law: SL.SpectralLaw) -> float:
    return float(law.tau[law.weights.sum(axis=1) > 0].max())


@functools.cache
def top_share_draws(n: int, d: int, theta: float, seed: int) -> tuple[float, float]:
    """E s_1^2 / ||G||_F^2 and its standard error over draws of the d x n Gaussian matrix with one column of variance theta."""
    rng = np.random.default_rng(seed)
    scale = np.sqrt(np.r_[theta, np.ones(n - 1)])
    top = np.empty(BBP_DRAWS)
    for i in range(BBP_DRAWS):
        s2 = np.linalg.svd(rng.standard_normal((d, n)) * scale, compute_uv=False) ** 2
        top[i] = s2[0] / s2.sum()
    return mean_estimate(top)


BBP_ABOVE, BBP_SIZES = 4.0, (64, 128, 256)


def test_well_above_the_bbp_threshold_the_law_has_one_single_value_at_the_outlier():
    """Ratio 1/2 (threshold 1 + sqrt(1/2) = 1.71), theta = 4: one single value, matched, which the draws agree with
    inside their standard errors at every size. It is not the BBP location to CHECKED: the equivalent has the spike as
    one of its n modes (mass 1 / n of the population), not a finite-rank perturbation, so its relative gap to that
    location falls as 1 / n, the same multiple of 1 / n at every size (1 / 7 here, measured)."""
    gaps = []
    for n in BBP_SIZES:
        law = spiked_lookup_law(n, 2 * n, BBP_ABOVE)
        assert law.single.sum() == 1 and abs(law.weights[law.single].sum() - 1.0) < SL.SINGLE and law.matched
        gaps.append(abs(law.tau[law.single][0] / bbp_tau(n, 2 * n, BBP_ABOVE) - 1.0))
        draw, error = top_share_draws(n, 2 * n, BBP_ABOVE, n)
        assert abs(law.tau[law.single][0] - draw) <= bands.z(tests=len(BBP_SIZES)) * error
    assert gaps[0] > gaps[1] > gaps[2]
    assert [gap * n for gap, n in zip(gaps, BBP_SIZES)] == pytest.approx([gaps[0] * BBP_SIZES[0]] * 3, rel=1e-4)


def test_the_bbp_location_check_fails_for_a_wrong_aspect():
    """Planted: the BBP location at twice the ratio lies outside the draws' standard errors."""
    n = 128
    draw, error = top_share_draws(n, 2 * n, BBP_ABOVE, n)
    assert abs(bbp_tau(n, n, BBP_ABOVE) - draw) > bands.z(tests=len(BBP_SIZES)) * error


@pytest.mark.parametrize("n", [64, 128])
def test_below_the_bbp_threshold_the_law_has_no_single_value(n):
    """Theta = 1 + 0.8 sqrt(r): no outlier in the sample covariance, none in the law (and not a single-value reading)."""
    law = spiked_lookup_law(n, 2 * n, 1.0 + 0.8 * math.sqrt(0.5))
    assert not law.single.any() and not law.matched


NEAR_SIZES = ((32, 64), (128, 256))


def near_gap(n: int, d: int) -> tuple[float, float]:
    """The law's top squared singular value over ||G||_F^2 (the top of its support) at theta = 1 + 1.2 sqrt(r) against
    the draws', relative, and the draws' relative standard error."""
    theta = 1.0 + 1.2 * math.sqrt(n / d)
    law = spiked_lookup_law(n, d, theta)
    assert not law.single.any()
    draw, error = top_share_draws(n, d, theta, n)
    return top_support(law) / draw - 1.0, error / draw


def test_just_above_the_bbp_threshold_the_laws_top_reading_converges_to_the_draws():
    """Theta = 1 + 1.2 sqrt(r) is above the threshold but the outlier is not separated from the bulk at these sizes: the
    law holds no single value (the component joins the bulk) and its top reading is the support's edge, above the
    draws' mean (BBP's location agrees with the draws; measured: law / draws - 1 = +12% at 32 x 64, +4.9% at 128 x
    256). Asserted: the gap is resolved at the small size and shrinks with it."""
    (small, small_error), (large, large_error) = (near_gap(n, d) for n, d in NEAR_SIZES)
    assert small > SIGMAS * small_error
    assert abs(large) + SIGMAS * (large_error + small_error) < small
