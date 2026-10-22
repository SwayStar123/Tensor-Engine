import math

import pytest
import torch

from experiments.fixed_filter_response import (integrated_covariance, measure,
                                                normalized_split_skew, response, slopes)
from tensor_engine import ADAM, MUON


def _batch_means(batch, repetitions, coordinates, generator, asymmetric):
    shape = (repetitions, batch, coordinates)
    if asymmetric:
        tokens = torch.empty(shape, dtype=torch.float64).exponential_(1, generator=generator) - 1
    else:
        tokens = torch.randn(shape, dtype=torch.float64, generator=generator)
    return tokens.mean(1)


def test_normalized_skew_is_calibrated_on_null_and_known_alternative():
    batch, repetitions, coordinates = 16, 30_000, 3
    values = []
    for asymmetric in (False, True):
        generator = torch.Generator().manual_seed(817 + asymmetric)
        g1 = _batch_means(batch // 2, repetitions, coordinates, generator, asymmetric)
        g2 = _batch_means(batch // 2, repetitions, coordinates, generator, asymmetric)
        independent = _batch_means(batch, repetitions, coordinates, generator, asymmetric)
        values.append(float(normalized_split_skew(g1, g2, independent, batch)))
    assert values[0] == pytest.approx(0.0, abs=0.025)
    assert values[1] == pytest.approx(2 / math.sqrt(batch), abs=0.04)
    assert values[1] > values[0] + 0.35


def test_response_and_integrated_covariance_calibrate_on_known_processes():
    generator = torch.Generator().manual_seed(93)
    noise = torch.randn(20_000, 4, generator=generator, dtype=torch.float64)
    force, gain = 0.2, 1.7
    assert float(response(noise + gain * force, noise - gain * force, force)) == pytest.approx(gain)
    assert float(integrated_covariance(noise, 0)) == pytest.approx(1.0, abs=0.025)

    rho = 0.7
    innovations = torch.randn(40_000, 2, generator=generator, dtype=torch.float64)
    process = torch.zeros_like(innovations)
    for index in range(1, len(process)):
        process[index] = rho * process[index - 1] + innovations[index]
    # Bartlett weighting has a small finite-window bias even after the AR tail is negligible.
    assert float(integrated_covariance(process[1_000:], 80)) == pytest.approx(
        1 / (1 - rho) ** 2, rel=0.1)


def test_batch_slope_recovers_known_response_and_covariance_powers():
    from experiments.fixed_filter_response import FilterEstimate

    batches = (4, 8, 16, 32)
    estimates = [FilterEstimate(batch ** -0.5, batch ** 0.5, batch ** 0.25) for batch in batches]
    assert slopes(estimates, batches).tolist() == pytest.approx([-0.5, 0.5, 0.25], abs=1e-12)


@pytest.mark.parametrize("optimizer", [ADAM, MUON])
def test_traced_engine_optimizer_path_produces_finite_filter_estimates(optimizer):
    result = measure(4, 0, optimizer, steps=8, burnin=4, repetitions=16)
    assert math.isfinite(result.skew)
    assert result.response > 0
    assert result.integrated_covariance > 0


def test_estimator_errors_name_the_contract():
    sample = torch.zeros(4, 2)
    with pytest.raises(ValueError, match="positive even integer"):
        normalized_split_skew(sample, sample, sample, 3)
    with pytest.raises(ValueError, match="max_lag"):
        integrated_covariance(sample, 4)
    with pytest.raises(ValueError, match="force must be positive"):
        response(sample, sample, 0)
