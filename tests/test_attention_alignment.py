"""Finite-width checks of the attention score-change slope."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from tensor_engine import SGD, derive_for, parameterize
from tensor_engine.tp import BASE_EPS
from tensor_engine.tp.finite import finite_trace, rms
from tests.tp_models import attention_graph

RATIOS = np.array((1.0, 4.0, 16.0))
STEP = 4
SEEDS = range(3)
BASE = {"vocab": 16, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32, "ctx": 4}


def _slope(values) -> float:
    return float(np.polyfit(np.log(RATIOS), np.log(values), 1)[0])


def _controlled_slope(seed: int, exponent: float) -> float:
    generator = np.random.default_rng(seed)
    changes = [r ** exponent * float(np.sqrt(np.mean(np.exp(generator.normal(size=(2, 2, 4, 4)))))) for r in RATIOS]
    return _slope(changes)


@pytest.fixture(scope="module")
def sgd_slopes():
    graph = attention_graph(scale_heads=False)
    derivation = derive_for(graph, SGD)
    rules = parameterize(derivation, SGD)
    generator = torch.Generator().manual_seed(0)
    tokens = torch.randint(0, BASE["vocab"], (2, 4), generator=generator)
    targets = torch.randint(0, BASE["vocab"], (2, 4), generator=generator)

    def measure(base_lr: float, lr_exponent: float = 0.0):
        slopes = []
        for seed in SEEDS:
            changes = []
            for ratio in RATIOS:
                values = finite_trace(
                    graph,
                    derivation,
                    rules,
                    SGD,
                    BASE,
                    {"width": ratio},
                    tokens,
                    targets,
                    STEP,
                    base_lr=base_lr * ratio ** lr_exponent,
                    base_eps=BASE_EPS,
                    seed=seed,
                )["values"]
                changes.append(rms(values[STEP][("scores", 0)] - values[0][("scores", 0)]))
            slopes.append(_slope(changes))
        return np.asarray(slopes)

    return {(lr, exponent): measure(lr, exponent)
            for lr, exponent in ((0.05, 0.0), (0.5, 0.0), (5.0, 0.0), (0.05, -0.5))}


def test_score_change_slope_detector_on_held_out_data():
    """Reject or accept the zero score-change slope using a held-out calibrated threshold."""
    calibration = np.array([_controlled_slope(seed, 0.0) for seed in range(64)])
    threshold = float(np.quantile(np.abs(calibration), 0.95, method="higher"))
    null = np.array([_controlled_slope(seed, 0.0) for seed in range(1000, 1100)])
    alternative = np.array([_controlled_slope(seed, -0.5) for seed in range(2000, 2100)])

    false_positive_rate = float(np.mean(np.abs(null) > threshold))
    power = float(np.mean(np.abs(alternative) > threshold))
    assert float(np.mean(null)) == pytest.approx(0.0, abs=0.03)
    assert float(np.mean(alternative)) == pytest.approx(-0.5, abs=0.03)
    assert false_positive_rate <= 0.1, (threshold, false_positive_rate)
    assert power >= 0.9, (threshold, power)


@pytest.mark.slow
def test_wrong_lr_exponent_moves_shipped_score_change_slope(sgd_slopes):
    baseline = sgd_slopes[(0.05, 0.0)]
    alternative = sgd_slopes[(0.05, -0.5)]
    shifts = alternative - baseline
    assert list(shifts) == pytest.approx([-0.5] * len(shifts), abs=0.08), (baseline, alternative)


@pytest.mark.slow
def test_sgd_score_change_slope_depends_on_base_lr(sgd_slopes):
    means = {lr: float(np.mean(sgd_slopes[(lr, 0.0)])) for lr in (0.05, 0.5, 5.0)}
    assert means[0.05] == pytest.approx(-0.392, abs=0.03)
    assert means[0.5] == pytest.approx(-0.189, abs=0.03)
    assert means[5.0] == pytest.approx(1.097, abs=0.08)
    assert means[0.05] < means[0.5] < 0 < means[5.0], means
