import math

import numpy as np
import pytest
from scipy import stats

from experiments import coupling_stats as cs
from experiments import verdicts
from experiments.release import coord, seeds
from tests import bands

RATIOS = (1.0, 1.25, 1.5, 1.75, 2.0)
R = np.asarray(RATIOS)
LAW = 1 + 2 / R**2    # RMS^2 = a + b r^-2: e 0, power 2, one drop of 1
EXPONENTS = [0.0, -2.0]
LEVEL = 0.05
REPS = 2000
AXIS = [8.0, 9.0, 10.0, 11.0]    # log2 widths 256..2048
OFFSETS = [0.0, 0.25, -0.25, 0.5]
TAU = 0.125


def ar1(rho, sd, widths):
    return sd**2 * rho ** np.abs(np.subtract.outer(range(widths), range(widths)))


def equicorrelated(rho, sd, widths):
    return sd**2 * ((1 - rho) * np.eye(widths) + rho)


def test_variances_are_the_contrast_quadratic_forms():
    sigma = ar1(0.7, 0.1, 5) + np.diag([0.01, 0.02, 0.0, 0.03, 0.01])
    columns = np.hstack([cs.difference_contrasts(5), cs.slope_contrast(RATIOS)])
    assert cs.variances(sigma, columns) == pytest.approx([c @ sigma @ c for c in columns.T], rel=1e-12)
    values = np.random.default_rng(0).standard_normal((7, 5))
    cov, corr = cs.covariance(values)
    centred = values - values.mean(axis=0)
    assert cov == pytest.approx(centred.T @ centred / 6, rel=1e-12)
    assert corr == pytest.approx(cov / np.sqrt(np.outer(np.diag(cov), np.diag(cov))), rel=1e-12)


def test_reduction_factors_match_their_closed_forms():
    """AR(1): a successive difference's variance 2σ²(1 − ρ), so the factor is 1 / (1 − ρ); equicorrelation leaves every
    contrast (Σc = 0) and the lack-of-fit trace at (1 − ρ) of the independent design's."""
    rho, sd = 0.9, 0.03
    independent = sd**2 * np.eye(5)
    differences = cs.difference_contrasts(5)
    assert (cs.variances(independent, differences) / cs.variances(ar1(rho, sd, 5), differences)
            == pytest.approx(1 / (1 - rho), rel=1e-12))
    q = coord.lack_of_fit_basis(EXPONENTS, RATIOS, LAW)
    for columns in (differences, cs.slope_contrast(RATIOS), q):
        assert (cs.variances(independent, columns).sum() / cs.variances(equicorrelated(rho, sd, 5), columns).sum()
                == pytest.approx(1 / (1 - rho), rel=1e-12))


def test_low_side_t_holds_its_level_under_coupling():
    """No leading term (a = 0) under AR(1) ρ = 0.9: the per-seed a's t-test passes at its level, no change needed."""
    rng = np.random.default_rng(6)
    threshold = stats.t.isf(LEVEL, 5)
    passes = 0
    for _ in range(REPS):
        rms = np.sqrt(2 / R**2 * (1 + rng.multivariate_normal(np.zeros(5), ar1(0.9, 0.03, 5), size=6)))
        fit = coord.low_side(0.0, 2.0, [1.0], RATIOS, rms)
        passes += fit["a"] / fit["se"] >= threshold
    assert abs(passes / REPS - LEVEL) <= bands.proportion(REPS, LEVEL)


@pytest.mark.parametrize("sigma, slope, seed", [(ar1(0.9, 0.05, 4), TAU, 7), (ar1(0.9, 0.05, 4), -TAU, 9),
                                                 (ar1(-0.8, 0.05, 4), TAU, 8)])
def test_drift_per_seed_tost_holds_its_level_on_smooth_and_rough_noise(sigma, slope, seed):
    """The per-seed slope's t is exact at any covariance across widths: its rate at the tolerance is the level."""
    rates = cs.drift_rates(sigma, AXIS, OFFSETS, slope, TAU, 8, LEVEL, REPS, np.random.default_rng(seed))
    assert abs(rates["per_seed"][0] - LEVEL) <= bands.proportion(REPS, LEVEL)


def test_t_count_is_the_power_crossing():
    level = 0.004
    n = cs.t_count(0.5, 0.4, level)
    assert seeds.power(0.5, 0.4, n, level) >= seeds.POWER > seeds.power(0.5, 0.4, n - 1, level)
    assert cs.t_count(1.0, 0.8, level) == n    # only a / spread enters
    assert cs.t_count(0.5, 0.2, level) < n < cs.t_count(0.5, 0.8, level)


def _monotone_power(n):
    return 1 - math.exp(-n / 10)    # reaches 0.95 first at n = 30


def test_estimate_bands_a_monotone_crossing_and_passes_its_neighbourhood():
    """Exactly monotone: the count is the crossing, the band the crossings of 0.95 ∓ 2 se, the neighbourhood
    consistent."""
    reps, target = 2000, 0.95
    se = math.sqrt(target * (1 - target) / reps)
    found = cs.estimate(_monotone_power, target, reps, 2)
    crossing = [math.ceil(-10 * math.log(1 - p)) for p in (target, target - 2 * se, target + 2 * se)]
    assert [found["n"], *found["band"]] == crossing and found["monotone"] is True and found["se"] == se
    assert found["band"][0] < found["n"] < found["band"][1]
    assert cs.estimate(_monotone_power, target, reps, 2, cap=29) is None
    assert cs.estimate(_monotone_power, target, reps, 2, cap=31)["band"][1] is None    # beyond the cap
    with pytest.raises(ValueError, match="too few"):
        cs.estimate(_monotone_power, target, 50, 2)


def test_estimate_reports_a_planted_non_monotone_neighbourhood():
    """A dip below 0.95 at n + 1, which the bisection never evaluates: the count stays 30, flagged non-monotone."""
    found = cs.estimate(lambda n: 0.5 if n == 31 else _monotone_power(n), 0.95, 2000, 2)
    assert found["n"] == 30 and found["monotone"] is False


def test_drift_count_is_the_registered_rule_at_its_level():
    assert cs.drift_count(TAU, 0.1, verdicts.LEVEL) == verdicts.seed_count(TAU, 0.1)
    assert cs.drift_count(TAU, 0.05, 0.01) < cs.drift_count(TAU, 0.1, 0.01) < cs.drift_count(TAU, 0.2, 0.01)


def test_nested_prediction_reproduces_the_exact_empirical_mean_model():
    """v_j = s² / n_j: Cov = s² / max(n_j, n_l), so a pair's difference keeps (q − p) / (q + p) of the independent
    variance (eq. 12) and c = (1, 1, −2) over N, 2N, 100N goes from 77 s² / 50N to 123 s² / 50N (eq. 13)."""
    s2, n = 0.7, 3.0
    widths = np.array([n, 2 * n, 100 * n])
    sigma = cs.nested_prediction(s2 / widths, widths)
    assert sigma == pytest.approx(s2 / np.maximum.outer(widths, widths), rel=1e-12)
    pair = np.array([[-1.0], [1.0], [0.0]])
    assert cs.variances(sigma, pair)[0] / cs.variances(np.diag(s2 / widths), pair)[0] == pytest.approx(1 / 3, rel=1e-12)
    c = np.array([[1.0], [1.0], [-2.0]])
    assert cs.variances(np.diag(s2 / widths), c)[0] == pytest.approx(77 * s2 / (50 * n), rel=1e-12)
    assert cs.variances(sigma, c)[0] == pytest.approx(123 * s2 / (50 * n), rel=1e-12)


def test_control_adjust_keeps_the_mean_and_leaves_its_conditional_covariance():
    """Coordinate 0: a control correlated ρ with Y and a useless one; coordinate 1: two useless ones. Given the pilot's
    B, each adjusted coordinate has Y's mean and variance σ²(1 − ρ²) + |B_j − β*_j|² (eq. 22 at V_C = I): the useful
    control removes ρ² of it, useless ones only add the pilot's fitting error."""
    rng = np.random.default_rng(11)
    rho, sd, mu, pilot, seeds = 0.9, 0.5, np.array([3.0, -1.0]), 40, 20000
    controls = rng.standard_normal((pilot + seeds, 2, 2))
    noise = sd * np.stack([rho * controls[:, 0, 0] + math.sqrt(1 - rho**2) * rng.standard_normal(pilot + seeds),
                           rng.standard_normal(pilot + seeds)], axis=1)
    adjusted, b = cs.control_adjust(mu + noise, controls, pilot)
    optimal = np.array([[rho * sd, 0.0], [0.0, 0.0]])
    predicted = sd**2 * np.array([1 - rho**2, 1.0]) + ((b - optimal) ** 2).sum(axis=1)
    measured = adjusted.var(axis=0, ddof=1)
    assert adjusted.shape == (seeds, 2)
    assert (np.abs(adjusted.mean(axis=0) - mu) <= 4 * np.sqrt(predicted / seeds)).all()
    assert (np.abs(measured - predicted) <= 4 * predicted * math.sqrt(2 / (seeds - 1))).all()
    assert measured[0] < 0.25 * sd**2    # 1 − ρ² = 0.19 plus the pilot's error: the useful control fires
    assert measured[1] >= sd**2 * (1 - 4 * math.sqrt(2 / (seeds - 1)))    # useless controls never reduce it


Z = np.array([8.0, 9.0, 10.0, 11.0])    # log2 widths 256..2048
KAPPA = np.full(4, 2.0)


def _dk_cov(curvature_sd):
    return np.block([[ar1(0.8, 0.2, 4), np.zeros((4, 4))], [np.zeros((4, 4)), ar1(0.8, curvature_sd, 4)]])


def _draw(rng, slope, n, curvature_sd=0.3):
    """n seeds of (D, K) with optima slope (z − z̄) about the reference."""
    mean = np.concatenate([-slope * (Z - Z.mean()) * KAPPA, KAPPA])
    draw = rng.multivariate_normal(mean, _dk_cov(curvature_sd), size=n)
    return draw[:, :4], draw[:, 4:]


@pytest.mark.parametrize("slope", [TAU, -TAU])
def test_the_plug_in_derivative_tost_is_liberal_at_a_noisy_curvature(slope):
    """At a true drift ±τ the derivative TOST divides by the seed-mean curvature, so its noise (sd 0.3 / √12 of κ = 2)
    costs level."""
    reps = 4000    # the excess is small: this many draws to detect it beyond the rate's band
    derivative = 0
    rng = np.random.default_rng(16)
    for _ in range(reps):
        derivative += cs.derivative_drift(*_draw(rng, slope, 12), Z, TAU, LEVEL)["fixed"]
    assert derivative / reps > LEVEL + bands.proportion(reps, LEVEL)


@pytest.mark.parametrize("slope", [TAU, -TAU])
def test_derivative_tost_holds_level_at_a_precise_curvature(slope):
    """Curvature sd 0.05 / √12 of κ = 2: κ̂ ≈ κ, so U's t is (nearly) exact and holds its level at ±τ."""
    rng = np.random.default_rng(17)
    hits = sum(cs.derivative_drift(*_draw(rng, slope, 12, 0.05), Z, TAU, LEVEL)["fixed"] for _ in range(REPS))
    assert abs(hits / REPS - LEVEL) <= bands.proportion(REPS, LEVEL)


def test_derivative_variance_is_eq_66():
    """The per-seed U's variance converges to wᵀ diag(κ)⁻¹ Cov(D) diag(κ)⁻¹ w, w the OLS slope weights."""
    zc = Z - Z.mean()
    w = zc / (zc @ zc) / KAPPA
    predicted = w @ _dk_cov(0.05)[:4, :4] @ w
    seeds = 20000
    test = cs.derivative_drift(*_draw(np.random.default_rng(18), 0.0, seeds, 0.05), Z, TAU, LEVEL)
    assert abs(test["variance"] - predicted) <= 4 * predicted * math.sqrt(2 / (seeds - 1)) + 1e-4 * predicted
    assert abs(test["slope"]) <= bands.gaussian_mean(seeds, math.sqrt(predicted), tests=2)


def test_derivative_count_is_the_exact_t_form_of_eq_67():
    """TOST at a true slope 0 passes when both one-sided tests do, each missing with β / 2: the normal count
    v (z_{1−α} + z_{1−β/2})² / τ² is a lower bound that the t count approaches at many seeds."""
    for spread in (0.1, 0.5):
        normal = spread**2 * (stats.norm.isf(LEVEL) + stats.norm.isf((1 - verdicts.POWER) / 2)) ** 2 / TAU**2
        count = cs.drift_count(TAU, spread, LEVEL)
        assert count >= math.ceil(normal)
    assert count <= 1.02 * normal

