"""Experiment diagnostics against scalar high-precision calculations and exact identities."""
import math

import mpmath as mp
import numpy as np
import pytest
import torch

from experiments.attn_seq_nonlazy import linear_positions
from experiments.step_correlation import MeasuredMap, MeasuredMapView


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
    assert actual != pytest.approx(expected + 0.1, rel=1e-14, abs=0)


@pytest.mark.parametrize("values, signals, expected", [
    ([[1, 0], [0, 1]], [[1, 0], [0, 1]], 2.0),
    ([[1, 1], [1, 1]], [[1], [1]], 1.0),
    ([[1, 0], [0, 0]], [[1, 0], [0, 1]], 4.0),
    ([[1], [1]], [[1], [-1]], math.inf),
])
def test_linear_positions_exact_identities(values, signals, expected):
    actual = linear_positions(torch.tensor(values), torch.tensor(signals)).item()
    assert actual == expected
    assert actual != (1.0 if math.isinf(expected) else expected + 1.0)


def test_sample_correlations_match_high_precision_scalar_cosines(monkeypatch):
    from experiments import step_correlation

    monkeypatch.setattr(step_correlation, "MAP_GRID", (0.25, 0.5, 0.75))
    source = MeasuredMap(lambda value: value, 2, 3, lambda rho: rho)
    draws = torch.randn(source.chunk_size * 12, generator=torch.Generator().manual_seed(source._chunk_seed(0)))
    samples = draws.reshape(source.chunk_size, 2, 6).tolist()
    expected = []
    with mp.workdps(60):
        for first, noise in samples:
            row = []
            for rho in source.grid:
                scale = math.sqrt(1 - rho * rho)
                second = (float(rho) * torch.tensor(first, dtype=draws.dtype)
                          + scale * torch.tensor(noise, dtype=draws.dtype)).tolist()
                dot = mp.fsum(mp.mpf(a) * b for a, b in zip(first, second))
                norm = mp.sqrt(mp.fsum(mp.mpf(a) ** 2 for a in first) * mp.fsum(mp.mpf(b) ** 2 for b in second))
                row.append(float(dot / norm))
            expected.append(row)
    np.testing.assert_allclose(source.values, expected, rtol=1e-14, atol=1e-15)
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(source.values, np.asarray(expected) + 0.01, rtol=1e-14, atol=1e-15)
    source.batch_size = 3
    np.testing.assert_array_equal(source._draw_chunks([0])[0], source.values)


def test_map_view_is_an_immutable_prefix_with_exact_linear_interpolation():
    source = MeasuredMap.__new__(MeasuredMap)
    source.grid = np.array([0.25, 0.5, 0.75])
    source.base = lambda rho: np.asarray(rho)
    source.chunk_size = 4
    source._chunks = [np.tile([0.125, 0.25, 0.625], (4, 1))]
    view = source.refine(1.0)
    points = np.array([-1.0, -0.625, -0.5, 0.0, 0.375, 0.5, 0.625, 1.0])
    expected = np.array([-1.0, -0.4375, -0.25, 0.0, 0.1875, 0.25, 0.4375, 1.0])
    np.testing.assert_array_equal(view(points), expected)
    assert view.standard_error == 0.0
    assert view.interpolation_error == 1 / 32
    source._chunks.append(np.ones((4, 3)))
    np.testing.assert_array_equal(view(points), expected)
    assert len(view.values) == 4
    with pytest.raises(AssertionError):
        np.testing.assert_array_equal(view(points), points)
    assert not np.array_equal(MeasuredMapView(source, 8)(points), expected)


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

    class LinearMeasurement:
        def __init__(self, step, rows, cols, base):
            measured.append(step)
            assert (rows, cols) == (experiment.ROWS, experiment.COLS)

        def refine(self, error):
            return lambda rho: rho

    monkeypatch.setattr(experiment, "MeasuredMap", LinearMeasurement)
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
    assert actual != pytest.approx(2 * expected, rel=1e-14, abs=0)
    assert measured == ([transform.stateless_step()] if direction == "muon" else [])


def test_post_filter_prediction_matches_high_precision_finite_covariance(monkeypatch):
    from types import SimpleNamespace
    from experiments import sde_post_filter as experiment
    from tensor_engine.linear_filter import Filter

    transform = SimpleNamespace(momentum_filter=lambda betas: Filter.ema(0.5), stateless_step=lambda: torch.neg)
    group = {"transform": transform, "betas": (0.5, 0.99), "lr": 0.5, "weight_decay": 0.5}
    condition = SimpleNamespace(weight=torch.empty(2, 3), group=group)
    monkeypatch.setattr(experiment, "_condition", lambda batch, tokens: condition)

    class LinearMeasurement:
        standard_error = 0.125
        interpolation_error = 0.0

        def __init__(self, step, rows, cols, base):
            assert step is torch.neg
            assert (rows, cols) == (2, 3)

        def refine(self, error):
            return self

        def __call__(self, rho):
            return rho

    monkeypatch.setattr(experiment, "MeasuredMap", LinearMeasurement)
    with mp.workdps(60):
        retain, lr = mp.mpf(3) / 4, mp.mpf(1) / 2
        coefficients = [[mp.mpf(2) ** (j - i) if j <= i else mp.mpf(0) for j in range(4)] for i in range(4)]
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
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(actual, [2 * value for value in expected], rtol=1e-14, atol=0)
