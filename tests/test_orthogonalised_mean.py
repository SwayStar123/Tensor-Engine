"""`orthogonalised_mean`'s deterministic equivalent against Monte Carlo through the shipped `newton_schulz.polar` and
`newton_schulz.orthogonalise`, and its exact limits.

Tolerance per direction: Z_MAX standard errors of the Monte Carlo mean plus the equivalent's finite-size error
FINITE_SIZE / N. Its order 1 / N is the dropped integration-by-parts term (on q(s) = s^3 exactly theta / F^3 of
(n + m + 1) theta / F^3: `test_contour_reproduces_the_exact_cubic_moment`); its constant is measured, not derived.
"""
import math

import numpy as np
import pytest
import torch

from tensor_engine import orthogonalised_mean as sr
from tensor_engine.calculus import Momentum
from tensor_engine.newton_schulz import (NEWTON_SCHULZ_EPS, Orthogonaliser, newton_schulz_polynomial,
                                        orthogonal_linear_fraction)

pytestmark = pytest.mark.usefixtures("one_thread")

Z_MAX = 4.5             # per-direction standard errors (up to 256 directions per case: family-wise ~0.2 %)
NOISE = 0.7
# max N |MC - equivalent| beyond 2 SE (2000 draws; 20 000 at 4-16): 0.55 at 64x128 and 128x64 (quintic, power law
# alpha = 1 at RMS ratio 0.2), 0.28 at 32x32 (quintic, spike 8 theta_c), <= 0.18 at 4x4-16x16, MC-limited at 256x256
FINITE_SIZE = 0.6


def finite_size(rows, cols):
    return FINITE_SIZE / min(rows, cols)


def spectra(rows, cols):
    """Rank-1 spikes below, at and above theta_c, four spikes across it, power laws at RMS ratio 0.2 and 5."""
    n = min(rows, cols)
    critical = sr.bbp_threshold(rows, cols, NOISE)
    out = {}
    for ratio in (0.5, 1.0, 2.0, 8.0):
        out[f"spike-{ratio}"] = np.r_[ratio * critical, np.zeros(n - 1)]
    out["spikes-4"] = np.r_[np.array([4.0, 2.0, 1.0, 0.5]) * critical, np.zeros(n - 4)]
    for alpha in (0.5, 1.0):
        shape = np.arange(1, n + 1) ** -alpha
        for rms in (0.2, 5.0):
            out[f"power-{alpha}-rms-{rms}"] = shape * rms * NOISE * math.sqrt(rows * cols) / np.linalg.norm(shape)
    return out


def monte_carlo(spectrum, orthogonaliser, draws, seed=0):
    """Mean and standard error of u_k^T Phi(M + Z) v_k, M = U diag(theta) V^T in a random basis."""
    rows, cols = spectrum.rows, spectrum.cols
    gen = torch.Generator().manual_seed(seed)
    u = torch.linalg.qr(torch.randn(rows, rows, generator=gen, dtype=torch.float64))[0][:, :len(spectrum.theta)]
    v = torch.linalg.qr(torch.randn(cols, cols, generator=gen, dtype=torch.float64))[0][:, :len(spectrum.theta)]
    mean = (u * torch.tensor(spectrum.theta)) @ v.T
    out = np.empty((draws, len(spectrum.theta)))
    for i in range(draws):
        step = orthogonaliser(mean + spectrum.noise * torch.randn(rows, cols, generator=gen, dtype=torch.float64))
        out[i] = ((u.T @ step) * v.T).sum(1).numpy()
    return out.mean(0), out.std(0, ddof=1) / math.sqrt(draws)


def check_against_monte_carlo(rows, cols, draws):
    for name, theta in spectra(rows, cols).items():
        spectrum = sr.Spectrum(theta, rows, cols, NOISE)
        for orthogonaliser in Orthogonaliser:
            predicted = sr.expected_step(spectrum, orthogonaliser)
            mean, se = monte_carlo(spectrum, orthogonaliser, draws)
            bound = Z_MAX * se + finite_size(rows, cols) + predicted.quadrature_error
            assert np.all(np.abs(mean - predicted.phi) <= bound), (name, orthogonaliser,
                                                                   np.abs(mean - predicted.phi).max())


@pytest.mark.parametrize("shape", [(32, 32), (64, 128), (128, 64)])
def test_deterministic_equivalent_matches_the_executed_step(shape):
    check_against_monte_carlo(*shape, draws=400)


@pytest.mark.slow
def test_deterministic_equivalent_matches_the_executed_step_at_256():
    check_against_monte_carlo(256, 256, draws=200)


def test_contour_reproduces_the_exact_cubic_moment():
    """q(s) = s gives E X / F = M / F exactly; q(s) = s^3 gives E[X X^T X] / F^3 = (theta^3 + (n + m + 1) theta) / F^3
    up to the equivalent's dropped theta / F^3."""
    rows, cols = 48, 80
    spectrum = sr.Spectrum(np.r_[30.0, 12.0, 4.0, np.zeros(45)], rows, cols, 1.0)
    theta = spectrum.theta
    kernel = sr._directions(theta)
    norm = spectrum.frobenius + NEWTON_SCHULZ_EPS
    linear, error = sr._contour_integral(spectrum, kernel, lambda s: s)
    assert linear == pytest.approx(theta / norm, abs=1e-9 + error)
    cubic, error = sr._contour_integral(spectrum, kernel, lambda s: s ** 3)
    assert cubic == pytest.approx((theta ** 3 + (rows + cols) * theta) / norm ** 3, abs=1e-9 + error)


@pytest.mark.parametrize("shape", [(32, 32), (64, 128), (100, 30)])
def test_noise_dominant_limit_is_the_susceptibility(shape):
    """A vanishing spike responds chi theta: the closed form for the polar factor, the contour's for the quintic."""
    rows, cols = shape
    tiny = 1e-6 * sr.bbp_threshold(rows, cols, NOISE)
    spectrum = sr.Spectrum(np.r_[tiny, np.zeros(min(shape) - 1)], rows, cols, NOISE)
    for orthogonaliser in Orthogonaliser:
        step = sr.expected_step(spectrum, orthogonaliser)
        chi = sr.susceptibility(spectrum, orthogonaliser)
        assert step.phi[0] == pytest.approx(chi * tiny, rel=1e-5)
        assert step.regimes(0.01)[0] is sr.Regime.NOISE_DOMINANT


@pytest.mark.parametrize("shape", [(32, 32), (64, 128)])
def test_susceptibility_is_the_mean_response_to_pure_noise(shape):
    """chi = E<Phi(Z), Z> / (s^2 n m) by invariance; Monte Carlo through the shipped maps."""
    rows, cols = shape
    gen = torch.Generator().manual_seed(1)
    spectrum = sr.Spectrum(np.zeros(min(shape)), rows, cols, NOISE)
    for orthogonaliser in Orthogonaliser:
        draws = []
        for _ in range(400):
            z = NOISE * torch.randn(rows, cols, generator=gen, dtype=torch.float64)
            draws.append((orthogonaliser(z) * z).sum().item() / (NOISE ** 2 * rows * cols))
        se = np.std(draws, ddof=1) / math.sqrt(len(draws))
        chi = sr.susceptibility(spectrum, orthogonaliser)
        assert abs(np.mean(draws) - chi) <= Z_MAX * se + chi * finite_size(rows, cols)


def test_polar_susceptibility_closed_form_is_the_marchenko_pastur_mean():
    """chi sqrt(M) s is the Marchenko-Pastur mean singular value I: 8 / (3 pi) square; off the square shape
    `orthogonal_linear_fraction`'s c1 = m (E s)^2 / E 1 = I^2 for the polar factor (its quadrature is exact enough
    only away from the square shape's 1 / lambda edge)."""
    assert sr.polar_susceptibility(64, 64, 1.0) * 8 == pytest.approx(8 / (3 * math.pi))
    for rows, cols in ((64, 128), (100, 30)):
        c1 = orthogonal_linear_fraction(rows, cols, Orthogonaliser.EXACT_POLAR)
        assert sr.polar_susceptibility(rows, cols, 1.0) * math.sqrt(max(rows, cols)) == pytest.approx(math.sqrt(c1),
                                                                                                     rel=1e-9)


@pytest.mark.parametrize("shape", [(32, 32), (64, 128)])
def test_strongly_dominant_polar_step_is_the_mean_direction(shape):
    rows, cols = shape
    theta = np.r_[1e3, 5e2, np.zeros(min(shape) - 2)] * sr.bbp_threshold(rows, cols, NOISE)
    step = sr.expected_step(sr.Spectrum(theta, rows, cols, NOISE), Orthogonaliser.EXACT_POLAR)
    assert step.phi[:2] == pytest.approx(1, abs=1e-5)
    assert step.regimes(1e-4)[:2] == [sr.Regime.MEAN_DOMINANT] * 2
    assert step.alignment == pytest.approx(theta[:2].sum() / (math.sqrt(2) * np.linalg.norm(theta)), abs=1e-5)


def test_regimes_cross_over_at_the_threshold():
    rows, cols = 64, 128
    theta = np.r_[100.0, 1.0, 0.01, np.zeros(61)] * sr.bbp_threshold(rows, cols, NOISE)
    for orthogonaliser in Orthogonaliser:
        step = sr.expected_step(sr.Spectrum(theta, rows, cols, NOISE), orthogonaliser)
        assert step.regimes(0.05)[:3] == [sr.Regime.MEAN_DOMINANT, sr.Regime.CROSSOVER, sr.Regime.NOISE_DOMINANT]


def test_outlier_meets_the_edge_at_the_threshold_and_matches_the_top_singular_value():
    rows, cols = 128, 256
    critical = sr.bbp_threshold(rows, cols, NOISE)
    assert sr.outlier(critical, rows, cols, NOISE) == pytest.approx(sr.bulk_edge(rows, cols, NOISE))
    gen = torch.Generator().manual_seed(2)
    theta = 3 * critical
    spike = torch.zeros(rows, cols, dtype=torch.float64)
    spike[0, 0] = theta
    tops = [torch.linalg.matrix_norm(spike + NOISE * torch.randn(rows, cols, generator=gen, dtype=torch.float64),
                                     2).item() for _ in range(200)]
    se = np.std(tops, ddof=1) / math.sqrt(len(tops))
    expected = sr.outlier(theta, rows, cols, NOISE)
    assert abs(np.mean(tops) - expected) <= Z_MAX * se + expected * finite_size(rows, cols)


def test_filtered_state_of_nesterov_muon():
    """Nesterov at mu = 0.95: sum h = 20, sum h^2 = (1 + mu)^2 + mu^4 / (1 - mu^2) = 12.16."""
    mu = 0.95
    filt = Momentum.NESTEROV.filter(mu)
    state = sr.filtered_state(filt, 2.0, 16, np.r_[0.5, np.zeros(31)], 32, 64)
    assert state.theta[0] == pytest.approx(0.5 * 20)
    assert state.noise ** 2 == pytest.approx(4 * ((1 + mu) ** 2 + mu ** 4 / (1 - mu * mu)) / 16)


def test_small_shapes():
    """Polar at every shape and the quintic where the equivalent's support stays in q's bounded band match the shipped
    maps; the quintic refuses shapes whose equivalent puts singular values past it (the true s <= 1 always)."""
    for shape, theta in (((1, 1), [2.0]), ((5, 1), [1.0]), ((1, 5), [1.0]), ((4, 4), [3.0, 0, 0, 0]),
                         ((8, 8), [3.0] + [0] * 7)):
        spectrum = sr.Spectrum(np.array(theta) * NOISE, *shape, NOISE)
        for orthogonaliser in Orthogonaliser:
            if orthogonaliser is Orthogonaliser.NEWTON_SCHULZ and min(shape) == 1:
                with pytest.raises(ArithmeticError, match="past the map's bounded band"):
                    sr.expected_step(spectrum, orthogonaliser)
                continue
            predicted = sr.expected_step(spectrum, orthogonaliser)
            mean, se = monte_carlo(spectrum, orthogonaliser, 4000)
            assert np.all(np.abs(mean - predicted.phi) <= Z_MAX * se + finite_size(*shape)), (shape, orthogonaliser)


def test_quadrature_budget_holds_on_phi_at_a_tiny_noise():
    """At s = 1e-9 the quintic's step is q(theta / ||theta||); the budget binds phi, not the integral before its
    F / s scale (before: phi = [0.594, 0.955] with error 0.58)."""
    theta = np.r_[9.0, 3.0, np.zeros(30)]
    step = sr.expected_step(sr.Spectrum(theta, 32, 64, 1e-9), Orthogonaliser.NEWTON_SCHULZ)
    assert step.quadrature_error <= sr.TOLERANCE
    assert step.phi[:2] == pytest.approx(newton_schulz_polynomial(theta[:2] / np.linalg.norm(theta)), abs=1e-6)


def test_second_moment_matches_the_executed_step():
    """E ||Phi||_F^2: the polar factor's rank, the quintic's trace contour (g = S_n / (1 - S_n)) against Monte Carlo."""
    rows, cols = 32, 64
    for theta in (np.zeros(32), np.r_[40.0, 10.0, np.zeros(30)], np.full(32, 3.0)):
        spectrum = sr.Spectrum(theta * NOISE, rows, cols, NOISE)
        gen = torch.Generator().manual_seed(3)
        mean = torch.zeros(rows, cols, dtype=torch.float64)
        mean[range(32), range(32)] = torch.tensor(spectrum.theta)
        for orthogonaliser in Orthogonaliser:
            draws = [orthogonaliser(mean + NOISE * torch.randn(rows, cols, generator=gen, dtype=torch.float64))
                     .square().sum().item() for _ in range(300)]
            se = np.std(draws, ddof=1) / math.sqrt(len(draws))
            predicted = sr.second_moment(spectrum, orthogonaliser)
            assert abs(np.mean(draws) - predicted) <= Z_MAX * se + predicted * finite_size(rows, cols)


def test_null_slope_is_a_vanishing_directions_response():
    """`OrthogonalisedStep.null_slope`: phi of a direction of theta -> 0 over theta / s, the rest held; None with no
    null direction."""
    rows, cols = 32, 64
    for orthogonaliser in Orthogonaliser:
        theta = np.r_[30.0, 8.0, np.zeros(30)]
        step = sr.expected_step(sr.Spectrum(theta, rows, cols, NOISE), orthogonaliser)
        tiny = 1e-6
        probe = sr.expected_step(sr.Spectrum(np.r_[30.0, 8.0, tiny, np.zeros(29)], rows, cols, NOISE), orthogonaliser)
        assert step.null_slope == pytest.approx(probe.phi[2] / (tiny / NOISE), rel=1e-4)
        assert sr.expected_step(sr.Spectrum(np.full(32, 3.0), 32, 32, NOISE), orthogonaliser).null_slope is None


def test_the_quintics_regime_needs_the_delta_methods_conditions():
    """P125 referee c4: along RMS 0.25 to 4 a rank-one 32x32 mean's quintic response oscillates about q(1), so
    proximity alone read most points mean-dominant; the delta method's conditions (n m s^2 << ||M||^2, |q'| over the
    reached band) put none in the regime until both are small. The polar factor is monotone: read by proximity."""
    steps = {rms: sr.expected_step(sr.Spectrum(np.r_[rms * 32, np.zeros(31)], 32, 32, 1.0),
                                   Orthogonaliser.NEWTON_SCHULZ) for rms in (0.25, 0.5, 1.0, 2.0, 4.0)}
    near = [rms for rms, step in steps.items() if abs(step.phi[0] - step.at_mean()[0]) <= 0.1 * step.phi[0]]
    assert len(near) >= 3
    assert all(step.regimes(0.1)[0] is not sr.Regime.MEAN_DOMINANT for step in steps.values())
    strong = sr.expected_step(sr.Spectrum(np.r_[300 * 32, np.zeros(31)], 32, 32, 1.0), Orthogonaliser.NEWTON_SCHULZ)
    normaliser, band = strong.delta_conditions()
    assert normaliser <= 0.1 and band[0] <= 0.1 and strong.regimes(0.1)[0] is sr.Regime.MEAN_DOMINANT


def test_square_flat_mean_at_the_triple_root():
    """theta^2 = n on a square flat mean puts a triple root of the equivalent's equation at z -> 0, where zeta alone
    converges only to its cube root's precision; the solve converges on the terms it feeds (before: refused)."""
    step = sr.expected_step(sr.Spectrum(np.full(32, math.sqrt(32)), 32, 32, 1.0), Orthogonaliser.EXACT_POLAR)
    gen = torch.Generator().manual_seed(4)
    mean = math.sqrt(32) * torch.eye(32, dtype=torch.float64)
    draws = [torch.diagonal(sr.Orthogonaliser.EXACT_POLAR(mean + torch.randn(32, 32, generator=gen,
                                                                                dtype=torch.float64))).mean().item()
             for _ in range(400)]
    se = np.std(draws, ddof=1) / math.sqrt(len(draws))
    assert abs(np.mean(draws) - step.phi[0]) <= Z_MAX * se + finite_size(32, 32)


def test_polar_error_bound_bounds_the_equivalents_error():
    """P125 Cor 10 (7.2) bounds |phi - equivalent| per direction; Monte Carlo's error sits inside it. At 32 x 32 it is
    vacuous (0.6 to 2) and it tightens with the shape (P125 referee: valid, useless at the operating point); the
    quintic's (6.2) floor tightens likewise."""
    theta = np.r_[60.0, 20.0, np.zeros(30)]
    spectrum = sr.Spectrum(theta, 32, 32, 1.0)
    bound = sr.polar_error_bound(spectrum)
    mean, se = monte_carlo(spectrum, Orthogonaliser.EXACT_POLAR, 400)
    assert np.all(np.abs(mean - sr.expected_step(spectrum, Orthogonaliser.EXACT_POLAR).phi) <= bound + Z_MAX * se)
    large = sr.polar_error_bound(sr.Spectrum(np.r_[60.0 * 4, np.zeros(511)], 512, 512, 1.0))
    assert large[0] < bound[0] and np.all(bound > 0)
    wide = sr.Spectrum(np.r_[theta * 8, np.zeros(224)], 256, 256, 1.0)
    assert 0 < sr.quintic_dilation(wide) < sr.quintic_dilation(spectrum)
