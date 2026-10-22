"""Executable checks for the post-filter momentum certificates."""
import math

import numpy as np
import pytest
import torch
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.special import ndtr

from tensor_engine import EngineOptimizer, newton_schulz, walk
from tensor_engine.calculus import Elementwise, Orthogonal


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


def _executed_adam_samples(delta1: float, *, force: float, seed: int) -> torch.Tensor:
    torch.manual_seed(seed)
    width = 2048
    parameter = torch.nn.Parameter(torch.zeros(width, dtype=torch.double))
    delta2 = delta1**2
    optimizer = EngineOptimizer([{"params": [parameter], "lr": 1.0, "transform": Elementwise()}],
                                betas=(1 - delta1, 1 - delta2), eps=1e-3)
    burn = math.ceil(7 / delta2)
    samples = []
    for step in range(burn + math.ceil(8 / delta1)):
        parameter.grad = torch.randn_like(parameter).add_(force)
        before = parameter.detach().clone()
        optimizer.step()
        if step >= burn:
            samples.append(before - parameter.detach())
    return torch.stack(samples)


def _integrated_covariance(samples: torch.Tensor) -> float:
    centred = samples - samples.mean()
    variance = float(centred.square().mean())
    total = variance
    for lag in range(1, samples.shape[0] // 2):
        covariance = float((centred[:-lag] * centred[lag:]).mean())
        total += 2 * covariance
    return total


@pytest.mark.slow
def test_executed_adam_concentrated_denominator_exponents():
    """Exact EngineOptimizer steps approach delta1^0 response and covariance laws."""
    deltas = (0.2, 0.1, 0.05)
    force = 2e-3
    susceptibilities = []
    covariances = []
    for index, delta in enumerate(deltas):
        positive = _executed_adam_samples(delta, force=force, seed=100 + index)
        negative = _executed_adam_samples(delta, force=-force, seed=100 + index)
        zero = _executed_adam_samples(delta, force=0.0, seed=300 + index)
        susceptibilities.append(float((positive.mean() - negative.mean()) / (2 * force)))
        covariances.append(_integrated_covariance(zero))

    response_slope = np.polyfit(np.log(deltas), np.log(susceptibilities), 1)[0]
    covariance_slope = np.polyfit(np.log(deltas), np.log(covariances), 1)[0]
    assert response_slope == pytest.approx(0, abs=0.12)
    assert covariance_slope == pytest.approx(0, abs=0.2)


@pytest.mark.parametrize("mu", [0.0, 0.5, 0.9, 0.99, 0.999])
def test_muon_nesterov_filter_power_sums_match_executed_filter(mu, monkeypatch):
    """Closed moments and walk correlations use the transform's complete taps."""
    transform = Orthogonal(momentum=mu)
    filt = walk.momentum_filter(transform, None)
    a, c, r = filt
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
    assert executed_taps == pytest.approx([a] + [c * r**j for j in range(1, 6)])

    count = 6 if mu == 0 else max(6, math.ceil(math.log(1e-14) / math.log(mu)))
    taps = [(1 - mu) * a]
    taps.extend((1 - mu) * c * r**j for j in range(1, count))
    brute = [math.fsum(w**p for w in taps) for p in (2, 3, 4)]
    closed = _closed_moments(mu)
    assert taps[0] == pytest.approx(1 - mu**2)
    assert taps[1:5] == pytest.approx([(1 - mu) * mu ** (j + 1) for j in range(1, 5)])
    assert brute == pytest.approx(closed, rel=2e-12, abs=1e-15)
    tau = closed[1] / closed[0] ** 1.5
    n_cov_per_batch = closed[0] ** 2 / closed[2]
    assert tau == pytest.approx(math.fsum(w**3 for w in taps) / math.fsum(w**2 for w in taps) ** 1.5)
    assert n_cov_per_batch == pytest.approx(math.fsum(w**2 for w in taps) ** 2 / math.fsum(w**4 for w in taps))

    kappa, ratio = walk.lag_correlation(*filt)
    for lag in (1, 2, 5):
        direct = math.fsum(taps[j] * taps[j + lag] for j in range(len(taps) - lag)) / brute[0]
        assert direct == pytest.approx(kappa * ratio**lag, rel=2e-11, abs=1e-15)

    start, stop = 20_000, 20_006
    indices = np.arange(stop - start)
    distances = np.abs(np.subtract.outer(indices, indices))
    stationary = np.where(distances == 0, 1.0, kappa * ratio**distances)
    np.testing.assert_allclose(walk.filter_gram(filt, start, stop), stationary, rtol=2e-12, atol=1e-15)
