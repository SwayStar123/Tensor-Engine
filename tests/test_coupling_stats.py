import math

import numpy as np
import pytest
from scipy import stats

from experiments import coupling_stats as cs
from experiments import verdicts
from experiments.release import coord, seeds

RATIOS = (1.0, 1.25, 1.5, 1.75, 2.0)
R = np.asarray(RATIOS)
LAW = 1 + 2 / R**2    # RMS^2 = a + b r^-2: e 0, power 2, one drop of 1
EXPONENTS = [0.0, -2.0]
LEVEL = 0.05
REPS = 2000
MC = 3 * math.sqrt(LEVEL * (1 - LEVEL) / REPS)    # three Monte Carlo se of a rate at the nominal level
AXIS = [8.0, 9.0, 10.0, 11.0]    # log2 widths 256..2048
OFFSETS = [0.0, 0.25, -0.25, 0.5]
TAU = 0.125


def ar1(rho, sd, widths):
    return sd**2 * rho ** np.abs(np.subtract.outer(range(widths), range(widths)))


def equicorrelated(rho, sd, widths):
    return sd**2 * ((1 - rho) * np.eye(widths) + rho)


def _fit(remainder=0.0):
    """A pilot fit exactly on LAW, as `coord.low_side` records it (noise: the independent design's per-width
    variance)."""
    return {"exponents": EXPONENTS, "ratios": list(RATIOS), "curve": LAW.tolist(), "power": 2.0,
            "remainder": remainder, "noise": 0.03**2, "F_df": [len(RATIOS) - len(EXPONENTS), 0]}


def _naive_ratio(sigma):
    """E[the naive F's numerator] / E[its pure error] under ``sigma``: < 1 conservative, > 1 liberal."""
    q = cs.lack_of_fit_basis(EXPONENTS, RATIOS, LAW)
    return cs.variances(sigma, q).sum() / q.shape[1] / (np.trace(sigma) / len(RATIOS))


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
    q = cs.lack_of_fit_basis(EXPONENTS, RATIOS, LAW)
    for columns in (differences, cs.slope_contrast(RATIOS), q):
        assert (cs.variances(independent, columns).sum() / cs.variances(equicorrelated(rho, sd, 5), columns).sum()
                == pytest.approx(1 / (1 - rho), rel=1e-12))


def test_basis_reproduces_low_side_F():
    """n |Qᵀ1|² / p over the pure error is exactly `coord.low_side`'s F, Q at the seed means."""
    rng = np.random.default_rng(1)
    rms = np.sqrt(LAW * (1 + 0.03 * rng.standard_normal((6, 5))) * R ** -0.3)
    fit = coord.low_side(0.0, 2.0, [1.0], RATIOS, rms)
    q = cs.lack_of_fit_basis(EXPONENTS, RATIOS, (rms**2).mean(axis=0))
    assert 6 * (q.sum(axis=0) ** 2).sum() / q.shape[1] / fit["noise"] == pytest.approx(fit["F"], rel=1e-10)


def test_hotelling_is_the_squared_t_at_one_df():
    """At p = 1 the residual is scalar: T² is the one-sample t² of the seeds' residuals, F = T²."""
    ratios = RATIOS[:4]
    rms = np.sqrt((1 + 2 / np.asarray(ratios) ** 2) * (1 + 0.03 * np.random.default_rng(2).standard_normal((5, 4))))
    fit = coord.low_side(0.0, 2.0, [1.0, 2.0], ratios, rms)
    test = cs.hotelling(rms, fit, LEVEL)
    z = (rms**2 / (rms**2).mean(axis=0)) @ cs.lack_of_fit_basis(fit["exponents"], ratios, (rms**2).mean(axis=0))
    t = z.mean() / (z.std(ddof=1) / math.sqrt(5))
    assert test["F_df"] == [1, 4]
    assert test["T2"] == pytest.approx(t**2, rel=1e-10)
    assert test["F"] == pytest.approx(t**2, rel=1e-10)
    assert test["p"] == pytest.approx(2 * stats.t.sf(abs(t), 4), rel=1e-10)    # no remainder: the central F's tail


@pytest.mark.parametrize("sigma", [ar1(0.9, 0.03, 5), equicorrelated(0.9, 0.03, 5)], ids=["ar1", "equicorrelated"])
def test_hotelling_holds_its_level_where_the_naive_F_is_conservative(sigma):
    """Smooth or common noise sits in the law's span, so the lack-of-fit contrasts see less than the pure error: the
    naive F rarely fires; Hotelling's is exact."""
    assert _naive_ratio(sigma) < 0.2
    rates = cs.lack_of_fit_rates(sigma, LAW, 0.0, 2.0, [1.0], RATIOS, 6, LEVEL, REPS, np.random.default_rng(3), 0.0)
    assert abs(rates["hotelling"][0] - LEVEL) <= MC
    assert rates["naive"][0] < LEVEL - MC


def test_naive_F_fires_above_nominal_on_rough_noise():
    """Neighbouring widths anticorrelated: rough noise, so the lack-of-fit contrasts see more than the pure error."""
    sigma = ar1(-0.8, 0.03, 5)
    assert _naive_ratio(sigma) > 1.3
    rates = cs.lack_of_fit_rates(sigma, LAW, 0.0, 2.0, [1.0], RATIOS, 6, LEVEL, REPS, np.random.default_rng(4), 0.0)
    assert rates["naive"][0] > LEVEL + MC
    assert abs(rates["hotelling"][0] - LEVEL) <= MC


def test_hotelling_power_against_a_decay_matches_its_noncentral_F():
    """The law times n^-DECAY: simulated rejection matches `cs.decay_power` (λ = n eᵀΣ_z⁻¹e) within MC error."""
    sigma = ar1(0.9, 0.03, 5)
    predicted = cs.decay_power(_fit(), sigma, 6, LEVEL)
    assert 0.3 < predicted < 0.7    # an operating point where a wrong λ would show
    decayed = LAW * R ** (-coord.DECAY * 2)
    rate, se = cs.lack_of_fit_rates(sigma, decayed, 0.0, 2.0, [1.0], RATIOS, 6, LEVEL, REPS,
                                    np.random.default_rng(5), 0.0)["hotelling"]
    assert abs(rate - predicted) <= 3 * se


@pytest.mark.parametrize("n", [6, 40])
def test_hotelling_holds_its_level_at_the_remainder_bound(n):
    """The law off by |b|² = B along Σ_z's smallest eigenvector, the null's largest λ = n B / λ_min(Σ_z): the
    plug-in bound n B / λ_min(S_z) still errs at most at the level."""
    sigma, remainder = ar1(0.9, 0.03, 5), 4e-5
    q = cs.lack_of_fit_basis(EXPONENTS, RATIOS, LAW)
    worst = np.linalg.eigh(q.T @ sigma @ q)[1][:, 0]
    rates = cs.lack_of_fit_rates(sigma, LAW * (1 + math.sqrt(remainder) * q @ worst), 0.0, 2.0, [1.0], RATIOS, n,
                                 LEVEL, REPS, np.random.default_rng(9), remainder)
    assert rates["hotelling"][0] <= LEVEL + MC


def test_hotelling_count_under_a_remainder_reaches_its_power():
    """B > 0: the count is where the simulated `hotelling` first reaches POWER, and the shipped path (`coord.low_side`
    then `hotelling`, independent draws) rejects the decay there at the predicted rate within Monte Carlo error."""
    sigma = ar1(0.9, 0.03, 5)
    shift, per_unit = cs.decay_noncentrality(_fit(remainder=1.0), sigma)
    fit = _fit(remainder=0.25 * shift / per_unit)
    count = cs.decay_count(fit, sigma, LEVEL, REPS)
    n, (low, high) = count["n"], count["band"]
    predicted = cs.decay_power(fit, sigma, n, LEVEL, REPS)
    assert predicted >= coord.POWER > cs.decay_power(fit, sigma, n - 1, LEVEL, REPS)
    assert low <= n <= high and count["monotone"]
    assert n > cs.decay_count(_fit(), sigma, LEVEL)["n"]    # the remainder costs seeds
    decayed = LAW * R ** (-coord.DECAY * 2)
    rate, se = cs.lack_of_fit_rates(sigma, decayed, 0.0, 2.0, [1.0], RATIOS, n, LEVEL, REPS,
                                    np.random.default_rng(10), fit["remainder"])["hotelling"]
    assert abs(rate - predicted) <= 3 * math.hypot(se, math.sqrt(predicted * (1 - predicted) / REPS))


def test_low_side_t_holds_its_level_under_coupling():
    """No leading term (a = 0) under AR(1) ρ = 0.9: the per-seed a's t-test passes at its level, no change needed."""
    rng = np.random.default_rng(6)
    threshold = stats.t.isf(LEVEL, 5)
    passes = 0
    for _ in range(REPS):
        rms = np.sqrt(2 / R**2 * (1 + rng.multivariate_normal(np.zeros(5), ar1(0.9, 0.03, 5), size=6)))
        fit = coord.low_side(0.0, 2.0, [1.0], RATIOS, rms)
        passes += fit["a"] / fit["se"] >= threshold
    assert abs(passes / REPS - LEVEL) <= MC


def _naive_drift_ratio(sigma):
    """E[`verdicts.drift_bounds`'s se²] / Var(its slope) under ``sigma``: < 1 liberal, > 1 conservative."""
    w = np.diag([verdicts.vertex_weight(d) for d in OFFSETS])
    x = np.stack([np.ones(4), AXIS], axis=1)
    hat = w @ x @ np.linalg.solve(x.T @ w @ x, x.T @ w)
    centred = np.asarray(AXIS) - np.trace(w @ np.diag(AXIS)) / np.trace(w)
    sxx = centred @ w @ centred
    c = w @ centred / sxx
    return np.trace((w - hat) @ sigma) / 2 / sxx / (c @ sigma @ c)


@pytest.mark.parametrize("slope", [TAU, -TAU])
def test_drift_per_seed_tost_holds_level_where_naive_is_liberal(slope):
    """Smooth noise across widths moves the slope but not the residuals: the naive se is too small, so it declares a
    drift at the tolerance fixed too often; the per-seed slope's t is exact."""
    sigma = ar1(0.9, 0.05, 4)
    assert _naive_drift_ratio(sigma) < 0.3
    rates = cs.drift_rates(sigma, AXIS, OFFSETS, slope, TAU, 8, LEVEL, REPS, np.random.default_rng(7))
    assert abs(rates["per_seed"][0] - LEVEL) <= MC
    assert rates["naive"][0] > LEVEL + MC


def test_drift_naive_is_conservative_on_rough_noise():
    sigma = ar1(-0.8, 0.05, 4)
    assert _naive_drift_ratio(sigma) > 1.3
    rates = cs.drift_rates(sigma, AXIS, OFFSETS, TAU, TAU, 8, LEVEL, REPS, np.random.default_rng(8))
    assert abs(rates["per_seed"][0] - LEVEL) <= MC
    assert rates["naive"][0] < LEVEL - MC


def test_t_count_is_the_power_crossing():
    level = 0.004
    n = cs.t_count(0.5, 0.4, level)
    assert seeds.power(0.5, 0.4, n, level) >= coord.POWER > seeds.power(0.5, 0.4, n - 1, level)
    assert cs.t_count(1.0, 0.8, level) == n    # only a / spread enters
    assert cs.t_count(0.5, 0.2, level) < n < cs.t_count(0.5, 0.8, level)


def test_drift_count_is_the_registered_rule_at_its_level():
    assert cs.drift_count(TAU, 0.1, verdicts.LEVEL) == verdicts.seed_count(TAU, 0.1)
    assert cs.drift_count(TAU, 0.05, 0.01) < cs.drift_count(TAU, 0.1, 0.01) < cs.drift_count(TAU, 0.2, 0.01)


def test_decay_noncentrality_is_the_registered_shift_at_independent_widths():
    """Σ = noise I: eᵀΣ_z⁻¹e is `seeds.decay_shift` and B / λ_min the naive null's per-seed |b|² / noise."""
    fit = _fit(remainder=1e-5)
    shift, null = cs.decay_noncentrality(fit, fit["noise"] * np.eye(5))
    assert shift == pytest.approx(seeds.decay_shift(fit), rel=1e-10)
    assert null == pytest.approx(fit["remainder"] / fit["noise"], rel=1e-10)


def test_decay_counts():
    level = 0.004
    fit = _fit()
    for sigma in (ar1(0.9, 0.03, 5), 0.03**2 * np.eye(5)):
        exact = cs.decay_count(fit, sigma, level)
        n = exact["n"]
        assert exact["band"] is None and exact["monotone"] is None    # remainder 0: the noncentral F
        assert cs.decay_power(fit, sigma, n, level) >= coord.POWER
        assert n == 4 or cs.decay_power(fit, sigma, n - 1, level) < coord.POWER    # p + 1 = 4: the first count
        shipped = cs.shipped_decay_count(fit, sigma, level, REPS)
        assert (cs.shipped_decay_power(fit, sigma, shipped["n"], level, REPS) >= coord.POWER
                > cs.shipped_decay_power(fit, sigma, shipped["n"] - 1, level, REPS))
        assert shipped["band"][0] <= shipped["n"] <= shipped["band"][1]
    assert cs.decay_count(fit, ar1(0.9, 0.03, 5), level)["n"] < cs.decay_count(fit, ar1(0.9, 0.06, 5), level)["n"]


def _monotone_power(n):
    return 1 - math.exp(-n / 10)    # reaches 0.95 first at n = 30


def test_estimate_bands_a_monotone_crossing_and_passes_its_neighbourhood():
    """Exactly monotone: the count is the crossing, the band the crossings of POWER ∓ 2 se, the neighbourhood consistent."""
    reps = 2000
    se = math.sqrt(coord.POWER * (1 - coord.POWER) / reps)
    found = cs.estimate(_monotone_power, coord.POWER, reps, 2)
    crossing = [math.ceil(-10 * math.log(1 - p)) for p in (coord.POWER, coord.POWER - 2 * se, coord.POWER + 2 * se)]
    assert [found["n"], *found["band"]] == crossing and found["monotone"] is True
    assert found["band"][0] < found["n"] < found["band"][1]
    assert cs.estimate(_monotone_power, coord.POWER, reps, 2, cap=29) is None
    assert cs.estimate(_monotone_power, coord.POWER, reps, 2, cap=31)["band"][1] is None    # beyond the cap
    with pytest.raises(ValueError, match="too few"):
        cs.estimate(_monotone_power, coord.POWER, 50, 2)


def test_estimate_reports_a_planted_non_monotone_neighbourhood():
    """A dip below POWER at n + 1, which the bisection never evaluates: the count stays 30, flagged non-monotone."""
    found = cs.estimate(lambda n: 0.5 if n == 31 else _monotone_power(n), coord.POWER, 2000, 2)
    assert found["n"] == 30 and found["monotone"] is False


def test_shipped_lack_of_fit_is_coord_low_side_and_fit_passes():
    """Per draw, the vectorised F, null λ0 and decision are `coord.low_side`'s and `coord.fit_passes`' F part."""
    rng = np.random.default_rng(20)
    ys = LAW * R ** -0.6 * (1 + 0.03 * rng.standard_normal((40, 7, 5)))
    f, lambda0, rejected = cs.shipped_lack_of_fit(ys, _fit(remainder=1e-4), LEVEL)
    for k, y in enumerate(ys):
        fit = coord.low_side(0.0, 2.0, [1.0], RATIOS, np.sqrt(y), 1e-4)
        coord.fit_passes(fit, LEVEL)
        assert (f[k], lambda0[k]) == pytest.approx((fit["F"], fit["lambda0"]), rel=1e-10)
        assert rejected[k] == (fit["F"] > fit["F_threshold"])
    assert 0 < rejected.sum() < len(ys)    # both decisions occur


@pytest.mark.parametrize("n", [4, 10])
def test_shipped_decay_power_is_the_registered_noncentral_F_at_independent_widths(n):
    """Σ = noise I, no remainder: the simulated rate is `seeds.decay_power`'s noncentral F within Monte Carlo error."""
    fit = _fit()
    predicted = seeds.decay_power(fit, n, LEVEL)
    rate = cs.shipped_decay_power(fit, fit["noise"] * np.eye(5), n, LEVEL, REPS)
    assert 0.1 < predicted < 0.9
    assert abs(rate - predicted) <= 3 * math.sqrt(predicted * (1 - predicted) / REPS)


def test_shipped_decay_power_departs_from_the_registered_one_under_coupling():
    """AR(1) ρ = 0.9 puts the noise in the law's span: the pure error the F divides by keeps it, the numerator does
    not, so the shipped F rejects the decay less often than the independent-width noncentral F predicts."""
    fit, sigma = _fit(), ar1(0.9, 0.03, 5)
    assert _naive_ratio(sigma) < 0.2
    predicted = seeds.decay_power(fit, 6, LEVEL)
    assert cs.shipped_decay_power(fit, sigma, 6, LEVEL, REPS) < predicted - 3 * math.sqrt(predicted * (1 - predicted) / REPS)


def test_decay_count_needs_the_decay_past_the_null_bound():
    """None exactly where eᵀΣ_z⁻¹e ≤ B / λ_min(Σ_z): no count separates the decay from the stated remainder (a count
    below the bound: `test_hotelling_count_under_a_remainder_reaches_its_power`)."""
    level, sigma = 0.004, ar1(0.9, 0.03, 5)
    shift, per_unit = cs.decay_noncentrality(_fit(remainder=1.0), sigma)    # per_unit: 1 / λ_min
    assert cs.decay_count(_fit(remainder=shift / per_unit), sigma, level) is None
    unpowered = _fit(remainder=2 * seeds.decay_shift(_fit()) * 0.03**2)
    with pytest.raises(ValueError, match="within its stated remainder"):
        cs.shipped_decay_count(unpowered, sigma, level, REPS)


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


def _t2(D, K, t0s, tau, z=Z):
    """Thm 21's T² at each (t0, τ), t0 over ``t0s``, straight from its definition."""
    r = D + (np.asarray(t0s)[:, None, None] + tau * z) * K
    centre = r.mean(axis=1)
    deviations = r - centre[:, None]
    s = np.einsum("tsi,tsj->tij", deviations, deviations) / (len(D) - 1)
    return len(D) * np.einsum("ti,ti->t", centre, np.linalg.solve(s, centre[..., None])[..., 0])


def test_ratio_free_projection_matches_a_brute_force_grid():
    """Every τ a fine (t0, τ) grid accepts lies in the projection, and the grid's accepted range reaches the
    projection's endpoints to within its spacing."""
    D, K = _draw(np.random.default_rng(12), 0.05, 12)
    test = cs.ratio_free(D, K, Z, TAU, LEVEL)
    [[low, high]] = test["projection"]
    assert test["df"] == [4, 8]
    taus, step = np.linspace(low - 0.05, high + 0.05, 201, retstep=True)
    t0s = np.linspace(-6, 6, 6001)    # the accepted t0 sit near −τ z̄, within ±3 here
    accepted = taus[[_t2(D, K, t0s, tau).min() <= test["T2_threshold"] for tau in taus]]
    assert low <= accepted.min() < low + 2 * step
    assert high - 2 * step < accepted.max() <= high
    inside = -TAU < low and high < TAU
    assert (test["fixed"], test["reason"]) == ((None, cs.UNCERTIFIED) if inside else (False, None))
    assert not test["unresolved"]


def test_ratio_free_reports_an_unbounded_projection_on_flat_basins():
    """Curvatures indistinguishable from 0: the set runs to τ = ±∞ (weak identification), so nothing is fixed."""
    rng = np.random.default_rng(13)
    D, K = 0.2 * rng.standard_normal((8, 4)), 0.3 * rng.standard_normal((8, 4))
    test = cs.ratio_free(D, K, Z, TAU, LEVEL)
    assert test["projection"][0][0] == -math.inf and test["projection"][-1][1] == math.inf
    assert test["fixed"] is False


def test_ratio_free_critical_tau_resolve_a_planted_narrow_component():
    """The resultant's roots are the τ where {P ≥ 0} starts or ends: for two disks, one of radius 1e-5, their
    tangent u = a ± r, however narrow."""
    disks = [(0.3, 0.5, 0.0), (4.0, 1e-5, 2.0)]

    def planted(w):
        w0, u, v = w[..., 0], w[..., 1], w[..., 2]
        return math.prod(r**2 * w0**2 - (u - a * w0) ** 2 - (v - b * w0) ** 2 for a, r, b in disks), None
    roots = cs._critical(planted, 2)
    for a, r, _ in disks:
        assert np.abs(roots[:, None] - [a - r, a + r]).min(axis=0).max() < 1e-8


def _two_basins(sign):
    """7 seeds whose Hotelling set has a second basin near τ = ±2 (``sign``), its T² minimum just under c_α at
    level 0.0853812."""
    rng = np.random.default_rng(471)
    return rng.standard_normal((7, 4)), rng.standard_normal((7, 4)) + rng.uniform(0, 2), sign * Z


@pytest.mark.parametrize("sign", [1, -1])
def test_ratio_free_finds_a_narrow_far_component(sign):
    """At level 0.08537 the far basin is a τ-component ~0.03 wide (a 256-point grid in arctan τ missed it and
    declared fixed); every accepted τ of a brute-force (t0, τ) grid lies in the projection, so it is not fixed."""
    D, K, z = _two_basins(sign)
    test = cs.ratio_free(D, K, z, 1.0, 0.08537)
    [main, far] = sorted(test["projection"], key=lambda span: abs(span[0]))
    low, high = sorted(abs(t) for t in far)
    assert -1 < main[0] < main[1] < 1 and 1.9 < low < 2 < high < 2.1 and high - low < 0.04
    assert test["fixed"] is False and not test["unresolved"]
    taus, step = np.linspace(1.9, 2.1, 81, retstep=True)
    t0s = np.linspace(-30, -5, 5001)    # the far basin's t0 sit near −17
    accepted = sign * taus[[_t2(D, K, t0s, sign * tau, z).min() <= test["T2_threshold"] for tau in taus]]
    assert min(far) <= accepted.min() and accepted.max() <= max(far)
    assert accepted.max() - accepted.min() > abs(far[1] - far[0]) - 2 * step


@pytest.mark.parametrize("sign", [1, -1])
def test_ratio_free_decides_a_narrow_component_at_the_tolerance(sign):
    """The far component, [1.9815, 2.0120] at level 0.08537: a tolerance below its end leaves a witness beyond it (not
    fixed); one past it leaves none, which is uncertified, never fixed."""
    D, K, z = _two_basins(sign)
    assert cs.ratio_free(D, K, z, 1.98, 0.08537)["fixed"] is False
    assert cs.ratio_free(D, K, z, 1.995, 0.08537)["fixed"] is False
    beyond = cs.ratio_free(D, K, z, 2.013, 0.08537)
    assert (beyond["fixed"], beyond["reason"]) == (None, cs.UNCERTIFIED)


def test_ratio_free_reports_an_unsigned_tangency_as_unresolved():
    """Level 0.08538123: the far basin's T² minimum is within rounding of c_α, so its margin is unsigned; beyond the
    tolerance that is unresolved (None), never fixed."""
    D, K, z = _two_basins(1)
    test = cs.ratio_free(D, K, z, 1.0, 0.08538123)
    assert test["fixed"] is None and test["reason"].startswith("unresolved")
    assert all(1.99 < low <= high < 2.0 for low, high in test["unresolved"]) and test["unresolved"]
    beyond = cs.ratio_free(D, K, z, 2.5, 0.08538123)
    assert (beyond["fixed"], beyond["reason"]) == (None, cs.UNCERTIFIED)


def test_ratio_free_never_declares_fixed():
    """Easy draws (40 seeds, slope 0) whose projection is one resolved interval inside ±τ, which the roots alone would
    call fixed: every one is uncertified (None), none fixed; τ = 0 is witnessed in the set, so not rejected."""
    rng = np.random.default_rng(22)
    for _ in range(20):
        test = cs.ratio_free(*_draw(rng, 0.0, 40), Z, TAU, LEVEL)
        [[low, high]] = test["projection"]
        assert -TAU < low < high < TAU and not test["unresolved"]
        assert (test["fixed"], test["reason"], test["common_rejected"]) == (None, cs.UNCERTIFIED, False)


RATE_REPS = 300
RATE_MC = 3 * math.sqrt(LEVEL * (1 - LEVEL) / RATE_REPS)


@pytest.mark.parametrize("slope", [0.0, 0.5])
def test_ratio_free_covers_the_truth_and_witnesses_a_common_optimum_only_without_drift(slope):
    """The projection holds the true τ at rate ≥ 1 − α (eq. 64; 0 ∈ projection is eq. 65's acceptance, so at slope 0
    this is its level); eq. 65's rejection is never affirmed, but at a drift of 0.5 per doubling τ = 0 is witnessed in
    the set (common_rejected False) at rate < 0.1."""
    rng = np.random.default_rng(14)
    covered = witnessed = 0
    for _ in range(RATE_REPS):
        test = cs.ratio_free(*_draw(rng, slope, 12), Z, TAU, LEVEL)
        covered += any(low <= slope <= high for low, high in test["projection"])
        assert test["common_rejected"] in (False, None)
        witnessed += test["common_rejected"] is False
    assert covered / RATE_REPS >= 1 - LEVEL - RATE_MC
    if slope:
        assert witnessed / RATE_REPS < 0.1
    else:
        assert witnessed == covered


@pytest.mark.parametrize("slope", [TAU, -TAU])
def test_the_plug_in_derivative_tost_is_liberal_at_a_noisy_curvature(slope):
    """At a true drift ±τ the derivative TOST divides by the seed-mean curvature, so its noise (sd 0.3 / √12 of κ = 2)
    costs level."""
    reps = 4000    # the excess is small: this many draws to detect it at three Monte Carlo se
    derivative = 0
    rng = np.random.default_rng(16)
    for _ in range(reps):
        derivative += cs.derivative_drift(*_draw(rng, slope, 12), Z, TAU, LEVEL)["fixed"]
    assert derivative / reps > LEVEL + 3 * math.sqrt(LEVEL * (1 - LEVEL) / reps)


@pytest.mark.parametrize("slope", [TAU, -TAU])
def test_derivative_tost_holds_level_at_a_precise_curvature(slope):
    """Curvature sd 0.05 / √12 of κ = 2: κ̂ ≈ κ, so U's t is (nearly) exact and holds its level at ±τ."""
    rng = np.random.default_rng(17)
    hits = sum(cs.derivative_drift(*_draw(rng, slope, 12, 0.05), Z, TAU, LEVEL)["fixed"] for _ in range(REPS))
    assert abs(hits / REPS - LEVEL) <= MC


def test_derivative_variance_is_eq_66():
    """The per-seed U's variance converges to wᵀ diag(κ)⁻¹ Cov(D) diag(κ)⁻¹ w, w the OLS slope weights."""
    zc = Z - Z.mean()
    w = zc / (zc @ zc) / KAPPA
    predicted = w @ _dk_cov(0.05)[:4, :4] @ w
    seeds = 20000
    test = cs.derivative_drift(*_draw(np.random.default_rng(18), 0.0, seeds, 0.05), Z, TAU, LEVEL)
    assert abs(test["variance"] - predicted) <= 4 * predicted * math.sqrt(2 / (seeds - 1)) + 1e-4 * predicted
    assert abs(test["slope"]) <= 4 * math.sqrt(predicted / seeds)


def test_derivative_count_is_the_exact_t_form_of_eq_67():
    """TOST at a true slope 0 passes when both one-sided tests do, each missing with β / 2: the normal count
    v (z_{1−α} + z_{1−β/2})² / τ² is a lower bound that the t count approaches at many seeds."""
    for spread in (0.1, 0.5):
        normal = spread**2 * (stats.norm.isf(LEVEL) + stats.norm.isf((1 - verdicts.POWER) / 2)) ** 2 / TAU**2
        count = cs.drift_count(TAU, spread, LEVEL)
        assert count >= math.ceil(normal)
    assert count <= 1.02 * normal


def test_ratio_free_rate_survives_draws_without_a_derivative_test():
    """Curvature 0.05 with sd 0.3 / √12 per width: many draws have a non-positive seed-mean K, so no derivative test;
    those count as not fixed, and the ratio-free undecided rate is still its own decision on every draw."""
    kappa, reps = np.full(4, 0.05), 200
    rates = cs.ratio_free_rates(np.zeros(4), kappa, _dk_cov(0.3), Z, 0.0, TAU, 12, LEVEL, reps,
                                np.random.default_rng(19))
    draws = cs._dk_draws(np.zeros(4), kappa, _dk_cov(0.3), Z, 0.0, 12, reps, np.random.default_rng(19))
    fixed = [cs.ratio_free(d[:, :4], d[:, 4:], Z, TAU, LEVEL)["fixed"] for d in draws]
    undefined = sum(not (d[:, 4:].mean(axis=0) > 0).all() for d in draws)
    assert undefined > reps / 4
    assert True not in fixed
    assert rates["ratio_free_undecided"][0] == fixed.count(None) / reps
    assert rates["derivative_undefined"][0] == undefined / reps
    assert rates["derivative"][0] <= 1 - undefined / reps
