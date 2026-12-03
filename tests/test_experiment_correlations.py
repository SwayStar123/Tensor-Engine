"""Experiment diagnostics against scalar high-precision calculations and exact identities."""
import math

import mpmath as mp
import numpy as np
import pytest
import torch

from experiments import step_correlation
from experiments.attn_seq_nonlazy import linear_positions
from experiments.step_correlation import CHUNK, MeasuredMap, chunk_seed, sample_correlations


def test_linear_positions_matches_scalar_covariance_reference():
    values = [[1, 2], [-2, 3], [4, 1]]
    signals = [[2, -1, 3], [1, 4, -2], [3, 2, 1]]
    with mp.workdps(60):
        covariance = [[mp.fsum(a * b for a, b in zip(x, y)) for y in values] for x in values]
        coherences = []
        for q in range(len(values)):
            for column in zip(*signals):
                overlap = mp.fsum(covariance[q][k] * column[k] for k in range(len(values)))
                energy = mp.fsum(column[j] * covariance[j][k] * column[k]
                                 for j in range(len(values)) for k in range(len(values)))
                coherences.append(overlap ** 2 / (covariance[q][q] * energy))
        expected = float(len(coherences) / mp.fsum(coherences))
    actual = linear_positions(torch.tensor(values), torch.tensor(signals)).item()
    assert actual == pytest.approx(expected, rel=1e-14, abs=0)


@pytest.mark.parametrize("values, signals, expected", [
    ([[1, 0], [0, 1]], [[1, 0], [0, 1]], 2.0),
    ([[1, 1], [1, 1]], [[1], [1]], 1.0),
    ([[1, 0], [0, 0]], [[1, 0], [0, 1]], 4.0),
    ([[1], [1]], [[1], [-1]], math.inf),
])
def test_linear_positions_exact_identities(values, signals, expected):
    actual = linear_positions(torch.tensor(values), torch.tensor(signals)).item()
    assert actual == expected


def test_sample_correlations_match_high_precision_scalar_cosines():
    grid = np.array([0.25, 0.5, 0.75])
    values = sample_correlations(lambda value: value, 2, 3, grid, 1)
    draws = torch.randn(CHUNK * 12, generator=torch.Generator().manual_seed(chunk_seed(1))).reshape(CHUNK, 2, 6)
    expected = []
    with mp.workdps(60):
        for pair in draws:
            first, noise = pair[0].tolist(), pair[1]
            row = []
            for rho in grid:
                second = (float(rho) * pair[0] + math.sqrt(1 - float(rho) ** 2) * noise).tolist()
                dot = mp.fsum(mp.mpf(a) * b for a, b in zip(first, second))
                norm = mp.sqrt(mp.fsum(mp.mpf(a) ** 2 for a in first) * mp.fsum(mp.mpf(b) ** 2 for b in second))
                row.append(float(dot / norm))
            expected.append(row)
    np.testing.assert_allclose(values, expected, rtol=1e-14, atol=1e-15)


def test_sample_correlations_draw_one_batch_at_a_time(monkeypatch):
    drawn = []
    randn = torch.randn

    def recorded(*shape, **kwargs):
        drawn.append(math.prod(shape))
        return randn(*shape, **kwargs)

    monkeypatch.setattr(step_correlation, "BATCH", 12, raising=False)
    monkeypatch.setattr(torch, "randn", recorded)
    values = sample_correlations(lambda value: value, 2, 3, np.array([0.5]), 1)
    assert values.shape == (CHUNK, 1)
    assert sum(drawn) == CHUNK * 2 * 6
    assert max(drawn) == 2 * 12


def test_measured_map_is_the_base_plus_the_piecewise_linear_correction():
    grid = np.array([0.25, 0.5, 0.75])
    values = np.array([[0.25, 0.5, 0.75], [0.5, 0.75, 1.0]])         # means 0.375, 0.625, 0.875 against the base rho
    measured = MeasuredMap(lambda rho: np.asarray(rho), grid, values)
    points = np.array([-1.0, -0.5, 0.0, 0.125, 0.5, 0.625, 1.0])
    # the correction is 0 at 0 and 1 and 0.125 at the knots, odd in rho
    expected = np.array([-1.0, -0.625, 0.0, 0.125 + 0.0625, 0.625, 0.625 + 0.125, 1.0])
    np.testing.assert_allclose(measured(points), expected, rtol=0, atol=1e-15)
    assert measured.standard_error == 0.125         # each column's sample std 0.25 / sqrt(2) over sqrt(2) samples


@pytest.mark.parametrize("direction", ["adam", "muon"])
def test_equilibrium_experiment_uses_explicit_direction_maps(monkeypatch, direction):
    from types import SimpleNamespace
    from experiments import wd_momentum_equilibrium as experiment
    from tensor_engine.calculus import Elementwise, Orthogonal

    beta = 0.5
    transform = Orthogonal(momentum=beta) if direction == "muon" else Elementwise()
    group = {"transform": transform, "betas": (beta, 0.99)}
    monkeypatch.setattr(experiment, "make_optimizer", lambda *args: SimpleNamespace(param_groups=[group]))
    measured = []

    def linear_measurement(measured_transform, rows, cols, error):
        measured.append((measured_transform, rows, cols))
        return lambda rho: rho

    monkeypatch.setattr(experiment, "measure", linear_measurement)
    with mp.workdps(60):
        a, mu = mp.mpf(experiment.A), mp.mpf(beta)
        if direction == "adam":
            expected = float((1 + a * mu) / (1 - a * mu))
        else:       # Nesterov momentum's coefficients on the gradient sequence: (1 + mu), mu^2, mu^3, ...
            taps = [1 + mu] + [mu ** (k + 1) for k in range(1, 300)]
            energy = sum(c * c for c in taps)
            lags = (sum(taps[i] * taps[i + d] for i in range(len(taps) - d)) / energy for d in range(200))
            expected = float(1 + 2 * sum(a ** d * r for d, r in enumerate(lags) if d))
    actual = experiment.predicted_factor(direction, beta)
    assert actual == pytest.approx(expected, rel=1e-14, abs=0)
    assert measured == ([(transform, experiment.ROWS, experiment.COLS)] if direction == "muon" else [])


def test_post_filter_prediction_matches_high_precision_finite_covariance(monkeypatch):
    from types import SimpleNamespace
    from experiments import sde_post_filter as experiment
    from tensor_engine.calculus import Orthogonal

    beta = 0.5
    transform = Orthogonal(momentum=beta)
    group = {"transform": transform, "betas": (beta, 0.99), "lr": 0.5, "weight_decay": 0.5}
    condition = SimpleNamespace(weight=torch.empty(2, 3), group=group)
    monkeypatch.setattr(experiment, "_condition", lambda batch, tokens: condition)

    class LinearMeasurement:
        standard_error = 0.125
        interpolation_error = 0.0

        def __call__(self, rho):
            return rho

    def measure(measured_transform, rows, cols, error):
        assert (measured_transform, rows, cols, error) == (transform, 2, 3, experiment.MAP_ERROR)
        return LinearMeasurement()

    monkeypatch.setattr(experiment, "measure", measure)
    with mp.workdps(60):
        retain, lr, mu = mp.mpf(3) / 4, mp.mpf(1) / 2, mp.mpf(beta)
        taps = [1 + mu] + [mu ** (k + 1) for k in range(1, 4)]       # Nesterov momentum on the gradient sequence
        coefficients = [[taps[i - j] if j <= i else mp.mpf(0) for j in range(4)] for i in range(4)]
        norms = [mp.sqrt(mp.fsum(value ** 2 for value in row)) for row in coefficients]
        gram = [[mp.fsum(a * b for a, b in zip(x, y)) / (norms[i] * norms[j])
                 for j, y in enumerate(coefficients)] for i, x in enumerate(coefficients)]
        expected = []
        for shift in (-mp.mpf(1) / 8, mp.mpf(0), mp.mpf(1) / 8):
            energies = [lr ** 2 * mp.fsum(retain ** (2 * t - i - j) * (gram[i][j] + (shift if i != j else 0))
                                        for i in range(t + 1) for j in range(t + 1)) for t in (2, 3)]
            expected.append(float(mp.fsum(energies) / 2))
    actual = experiment.predicted_tail_energy(1, 4)
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=0)
