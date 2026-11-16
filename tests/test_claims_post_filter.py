"""Executable checks for the post-filter momentum certificates."""
import math

import numpy as np
import pytest
import torch
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.special import ndtr

from tensor_engine import newton_schulz
from tensor_engine.calculus import Orthogonal
from tensor_engine.step_correlation import filter_gram


def _closed_moments(mu: float) -> tuple[float, float, float]:
    return tuple(
        (1 - mu**2) ** p + (1 - mu) ** p * mu ** (2 * p) / (1 - mu**p)
        for p in (2, 3, 4)
    )


def _gaussian_sign_mean(shift: float, scale: float) -> float:
    def density(x: float) -> float:
        return math.exp(-0.5 * (x / scale) ** 2) / (math.sqrt(2 * math.pi) * scale)

    split = -shift
    negative = quad(density, -math.inf, split, epsabs=1e-12)[0]
    positive = quad(density, split, math.inf, epsabs=1e-12)[0]
    return positive - negative


def _sign_integrated_covariance(delta: float) -> float:
    beta = 1 - delta
    cutoff = math.ceil(math.log(1e-10) / math.log(beta))
    nodes, weights = leggauss(256)
    nodes = 8 * nodes
    weights = 8 * weights
    density = np.exp(-nodes**2 / 2) / math.sqrt(2 * math.pi)
    correlations = beta ** np.arange(1, cutoff)
    conditional_means = 2 * ndtr(
        np.outer(nodes, correlations / np.sqrt(1 - correlations**2))
    ) - 1
    lag_covariances = (weights * density * np.sign(nodes)) @ conditional_means
    return 1 + 2 * math.fsum(lag_covariances)


def test_gaussian_sign_response_and_covariance_exponents():
    deltas = np.array([2.0**-k for k in range(6, 11)])
    scales = np.sqrt(deltas / (2 - deltas))
    shifts = scales * 1e-3
    susceptibilities = [
        (_gaussian_sign_mean(shift, scale) - _gaussian_sign_mean(-shift, scale)) / (2 * shift)
        for shift, scale in zip(shifts, scales)
    ]
    covariances = [_sign_integrated_covariance(delta) for delta in deltas]

    susceptibility_exponent = np.polyfit(np.log(deltas), np.log(susceptibilities), 1)[0]
    covariance_exponent = np.polyfit(np.log(deltas), np.log(covariances), 1)[0]
    assert susceptibility_exponent == pytest.approx(-0.5, abs=2e-3)
    assert covariance_exponent == pytest.approx(-1, abs=1e-2)


@pytest.mark.parametrize("mu", [0.0, 0.5, 0.9, 0.99, 0.999])
def test_muon_nesterov_filter_power_sums_match_executed_filter(mu, monkeypatch):
    """Closed moments and lag correlations use the transform's complete taps."""
    transform = Orthogonal(momentum=mu)
    filt = transform.momentum_filter(None)
    captured = []

    def capture(value, *, eps):
        captured.append(value.detach().clone())
        return value

    monkeypatch.setattr(newton_schulz, "orthogonalise", capture)
    state = {}
    for step in range(6):
        gradient = torch.tensor([[1.0 if step == 0 else 0.0]], dtype=torch.double)
        transform.execute(gradient, state, step + 1, (mu, 0.0), 1e-8)
    executed_taps = [value.item() for value in captured]
    assert executed_taps == pytest.approx([1 + mu] + [mu * mu**j for j in range(1, 6)])
    assert executed_taps == pytest.approx(list(filt(np.arange(6))))

    count = 6 if mu == 0 else max(6, math.ceil(math.log(1e-14) / math.log(mu)))
    taps = list((1 - mu) * filt(np.arange(count)))
    brute = [math.fsum(w**p for w in taps) for p in (2, 3, 4)]
    closed = _closed_moments(mu)
    assert taps[0] == pytest.approx(1 - mu**2)
    assert taps[1:5] == pytest.approx([(1 - mu) * mu ** (j + 1) for j in range(1, 5)])
    assert brute == pytest.approx(closed, rel=2e-12, abs=1e-15)
    tau = closed[1] / closed[0] ** 1.5
    n_cov_per_batch = closed[0] ** 2 / closed[2]
    assert tau == pytest.approx(math.fsum(w**3 for w in taps) / math.fsum(w**2 for w in taps) ** 1.5)
    assert n_cov_per_batch == pytest.approx(math.fsum(w**2 for w in taps) ** 2 / math.fsum(w**4 for w in taps))

    rho = filt.autocorrelation()
    for lag in (1, 2, 5):
        direct = math.fsum(taps[j] * taps[j + lag] for j in range(len(taps) - lag)) / brute[0]
        assert direct == pytest.approx(rho(lag), rel=2e-11, abs=1e-15)

    start, stop = 20_000, 20_006
    indices = np.arange(stop - start)
    distances = np.abs(np.subtract.outer(indices, indices))
    stationary = rho(distances)
    np.testing.assert_allclose(filter_gram(filt, start, stop), stationary, rtol=2e-12, atol=1e-15)


@pytest.mark.parametrize("beta", [0.5, 0.95])
def test_the_nesterov_filter_of_the_engine_has_the_claimed_closed_forms(beta):
    """`Momentum.NESTEROV.filter` is w_0 = 1 + beta, w_j = beta^(j+1): its dc gain, power sum, first moment and
    amplification squared are `nesterov_filter_constants`' stationary values (rho^2 = 12/7 at 1/2, 156000/4741 at 19/20)."""
    from tensor_engine.calculus import Momentum
    filter_ = Momentum.NESTEROV.filter(beta)
    taps = np.array([filter_(k) for k in range(4000)])
    assert taps[0] == pytest.approx(1 + beta) and taps[1:5] == pytest.approx(beta ** np.arange(2, 6))
    assert filter_.dc_gain == pytest.approx(1 / (1 - beta), rel=1e-12)
    assert filter_.power_sum(2) == pytest.approx((1 + 2 * beta - 2 * beta ** 3) / (1 - beta ** 2), rel=1e-12)
    assert (np.arange(4000) * taps).sum() == pytest.approx(beta ** 2 / (1 - beta) ** 2, rel=1e-9)
    rho2 = filter_.dc_gain ** 2 / filter_.power_sum(2)
    assert rho2 == pytest.approx({0.5: 12 / 7, 0.95: 156000 / 4741}[beta], rel=1e-12)


def test_the_quintic_claims_hold_for_the_executed_coefficients_in_exact_arithmetic():
    """`quintic_h_deriv_rational`, `quintic_deriv_rational` and `ns_universal_damping_301` at the engine's own
    (a, b, c) = `NEWTON_SCHULZ` and its step count: the recurrences, h'(1/2) in the claimed enclosure, K0 < 90000."""
    from fractions import Fraction
    from tensor_engine.newton_schulz import NEWTON_SCHULZ, NEWTON_SCHULZ_STEPS, QUINTIC_DECREASING_AT
    a, b, c = map(Fraction, NEWTON_SCHULZ)

    def products(r):
        u = v = Fraction(1)
        x = r
        for _ in range(NEWTON_SCHULZ_STEPS):
            u, v = u * (a + b * x + c * x * x), v * (a + 3 * b * x + 5 * c * x * x)
            x = x * (a + b * x + c * x * x) ** 2
        return u, v

    u, v = products(Fraction(1, 2))
    assert Fraction(-156672, 10 ** 6) < (u + v) / 2 < Fraction(-156670, 10 ** 6)
    assert all(products(1 / Fraction(h))[1] < 0 for h in (2, 4, 1 / QUINTIC_DECREASING_AT ** 2))
    k0 = 3 * -b / a * sum(a ** (2 * j) for j in range(NEWTON_SCHULZ_STEPS))
    assert k0 < 90000 and 301 ** 4 - 90000 * 302 ** 2 == 181201


@pytest.mark.parametrize("beta, table", [(0.95, (32.90445, 8.11555, 3.85402)), (0.5, (1.71429, 1.01302, 1.00037))])
def test_the_engine_s_nesterov_lag_sums_give_the_hermite_multipliers(beta, table):
    """`nesterov_hermite_multiplier` against `Momentum.NESTEROV.filter`'s own taps: lag sums sum_j h_j h_(j+l) = v r_1
    beta^(l-1), and A_q = 1 + 2 sum_l r_l^q for q = 1, 3, 5."""
    from tensor_engine.calculus import Momentum
    filter_ = Momentum.NESTEROV.filter(beta)
    taps = np.array([filter_(k) for k in range(6000)])
    v = filter_.power_sum(2)
    r = np.array([(taps[:-lag] * taps[lag:]).sum() / v for lag in range(1, 400)])
    assert r[1:] / r[:-1] == pytest.approx(beta, rel=1e-9)
    for q, expected in zip((1, 3, 5), table):
        assert 1 + 2 * (r ** q).sum() == pytest.approx(expected, abs=5e-6)
