"""`spectral_response`'s deterministic equivalent against Monte Carlo through the shipped `newton_schulz.polar` and
`newton_schulz.orthogonalise`, and its exact limits.

Tolerance per direction: Z_MAX standard errors of the Monte Carlo mean plus the deterministic equivalent's finite-size
term 1 / N. The equivalent drops Gaussian integration by parts' s^2 E[Q^2 X] against s^2 E[tr Q] E[Q X], a relative
1 / N (on q(s) = s^3 the dropped part is exactly theta / F^3 of (n + m + 1) theta / F^3:
`test_contour_reproduces_the_exact_cubic_moment`), and |phi_k| <= 1.13 for both maps.
"""
import math

import numpy as np
import pytest
import torch

from tensor_engine import spectral_response as sr
from tensor_engine.calculus import Momentum
from tensor_engine.newton_schulz import NEWTON_SCHULZ_EPS, Orthogonaliser

pytestmark = pytest.mark.usefixtures("one_thread")

Z_MAX = 4.5             # per-direction standard errors (up to 256 directions per case: family-wise ~0.2 %)
NOISE = 0.7


def finite_size(rows, cols):
    return 1 / min(rows, cols)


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
    kernel = lambda zeta: theta / (theta * theta + zeta[:, None])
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
    """chi sqrt(M) s is the Marchenko-Pastur mean singular value: 8 / (3 pi) square, and the quadrature otherwise."""
    assert sr.polar_susceptibility(64, 64, 1.0) * 8 == pytest.approx(8 / (3 * math.pi))
    for rows, cols in ((64, 128), (100, 30)):
        c = min(rows, cols) / max(rows, cols)
        lo, hi = (1 - math.sqrt(c)) ** 2, (1 + math.sqrt(c)) ** 2
        t = np.linspace(0, math.pi, 200001)
        lam = lo + (hi - lo) * (1 - np.cos(t)) / 2
        density = np.sqrt((hi - lam) * (lam - lo)) / (2 * math.pi * c * lam) * (hi - lo) * np.sin(t) / 2
        mean = np.trapezoid(density * np.sqrt(lam), t)
        assert sr.polar_susceptibility(rows, cols, 1.0) * math.sqrt(max(rows, cols)) == pytest.approx(mean, rel=1e-8)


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
