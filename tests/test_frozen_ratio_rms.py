"""`filtered step RMS` for Adam's ratio step (claim `frozen_ratio_rms`): the discharge's guard, the measured sandwich
through the shipped `Elementwise.execute`, and the executed controls just outside the guard."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, Mono, derive
from tensor_engine.calculus import Elementwise, Sphere
from tensor_engine.claims import FROZEN_RATIO_RMS
from tensor_engine.model_zoo.models import mlp
from tensor_engine.sde import FILTERED_RMS, EpsilonResponse, INNOVATION_MODEL, Innovations, TrainingScale, schedule

WEAK = TrainingScale.weak_force()
BASE = (0.9, 0.99)
R_MEAN, SIGMA = 0.3, 1.0


def _measure(factor, eps, innovations="gaussian", replicas=4000, steps=200, seed=0):
    """E u^2 of the executed step at step n over independent frozen-parameter gradient histories, with the base
    betas' gaps scaled by ``factor`` (the clock transfer) and n = steps / factor; also A = E m^2, s, M0, n and b2."""
    b1, b2 = (1 - factor * (1 - b) for b in BASE)
    n = round(steps / factor)
    generator = torch.Generator().manual_seed(seed)
    if innovations == "gaussian":
        xi = torch.randn(n, replicas, 1, generator=generator, dtype=torch.float64)
    else:
        xi = torch.distributions.Cauchy(0.0, 1.0).sample((n, replicas, 1)).double()
    transform, state = Elementwise(), {}
    for t in range(1, n + 1):
        u = transform.execute(R_MEAN + SIGMA * xi[t - 1], state, t, (b1, b2), eps)
    lags = np.arange(n)
    a = (1 - b1) * b1 ** lags / (1 - b1 ** n)
    mean_square = R_MEAN ** 2 + SIGMA ** 2 * float(np.sum(a * a))
    s = math.sqrt(R_MEAN ** 2 + SIGMA ** 2)
    m0 = 2 * (1 - b1 ** 2) / (b2 - b1 ** 2)
    return (u ** 2).mean().item(), mean_square, s, m0, n, b2


FACTORS = (1.0, 0.5, 0.25, 0.125)


@pytest.mark.parametrize("eps", [1e-2, 1.0, 10.0])
def test_measured_step_lies_in_the_proved_sandwich_across_clock_transfers(eps):
    ratios = []
    for factor in FACTORS:
        second, mean_square, s, m0, n, b2 = _measure(factor, eps)
        assert 2 * max(1 / n, 1 - b2) <= 3 / 128        # the claim's hypothesis, at this factor
        scale = mean_square / (s + eps) ** 2
        assert scale / 8 <= second <= (4 + 15 * m0) * scale
        ratios.append(second / scale)
    assert max(ratios) / min(ratios) < 1.25      # the reading is uniform along the transfer (measured ~ 1)


def test_the_discharge_fires_on_grid_adam_and_states_the_innovation_model():
    found = [a for a in schedule(Elementwise(), WEAK, betas=BASE, eps=1e-8).assumes if a.name == FILTERED_RMS.name]
    assert [a.proved for a in found] == [(FROZEN_RATIO_RMS.name,)]
    assumes = schedule(Elementwise(), WEAK, betas=BASE, eps=1e-8).assumes
    assert any(a.name == INNOVATION_MODEL for a in assumes)
    assert FROZEN_RATIO_RMS.discharges == (FILTERED_RMS.name,)
    d = derive(mlp())
    data = ADAM.rule_data_for(d.params["W_h1"].param, d.params["W_h1"].geometry)
    grid = [a for a in schedule(data, WEAK, betas=BASE, eps=1e-8).assumes if a.name == FILTERED_RMS.name]
    assert [a.proved for a in grid] == [(FROZEN_RATIO_RMS.name,)]


def _proved(transform, scale=WEAK, **kwargs):
    return [a.proved for a in schedule(transform, scale, **kwargs).assumes if a.name == FILTERED_RMS.name]


def test_the_guard_keeps_the_statement_outside_its_hypotheses():
    assert _proved(Elementwise(), betas=BASE) == [()]                                   # eps not given
    assert _proved(Elementwise(), betas=BASE, eps=0.0) == [()]
    assert _proved(Elementwise(), eps=1e-8) == [()]                                     # base betas not given
    assert _proved(Elementwise(), betas=(0.99, 0.9), eps=1e-8) == [()]                  # b1 >= b2
    assert _proved(Elementwise(memory_class="hybrid"), betas=BASE, eps=1e-8) == [()]   # first clock fixed
    sign_symmetric = TrainingScale.weak_force()
    object.__setattr__(sign_symmetric, "innovations", Innovations.SIGN_SYMMETRIC)
    assert _proved(Elementwise(), sign_symmetric, betas=BASE, eps=1e-8) == [()]
    fixed_dominant = replace(WEAK, epsilon_response=EpsilonResponse.FIXED_DOMINANT)   # the engine reads eps >> s
    assert _proved(Elementwise(), fixed_dominant, betas=BASE, eps=1e-8) == [()]


def _param(name):
    d = derive(mlp())
    return d.params[name].param, d.params[name].geometry


@pytest.mark.parametrize("step", ["normalized", "raw"])
def test_a_weight_manifold_mapping_the_step_is_not_discharged(step):
    data = Sphere(ADAM, step=step).rule_data_for(*_param("W_h1"))
    assert data.projected
    assert (FROZEN_RATIO_RMS.name,) not in _proved(data, betas=BASE, eps=1e-8)


def test_heavy_tailed_innovations_break_the_reading_through_the_shipped_step():
    """Cauchy gradients (no mean, no variance; sign-symmetric, so outside the Gaussian guard): m is not a
    sqrt(sum a^2)-sized average, and the measured step falls below the sandwich's lower bound as the clock moves,
    while the same scalings under Gaussian innovations stay inside it (above)."""
    ratios = []
    for factor in FACTORS:
        second, mean_square, s, *_ = _measure(factor, 1e-2, innovations="cauchy")
        ratios.append(second / (mean_square / (s + 1e-2) ** 2))
    assert ratios[-1] < 1 / 8 and ratios[0] / ratios[-1] > 3
    sign_symmetric = TrainingScale.weak_force()
    object.__setattr__(sign_symmetric, "innovations", Innovations.SIGN_SYMMETRIC)
    assert _proved(Elementwise(), sign_symmetric, betas=BASE, eps=1e-8) == [()]


def test_gradient_coupled_l2_is_not_discharged():
    assert _proved(Elementwise(), betas=BASE, eps=1e-8) == [(FROZEN_RATIO_RMS.name,)]
    assert _proved(Elementwise(), betas=BASE, eps=1e-8, parameter_scale=Mono()) == [()]
