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
        xi = torch.empty(n, replicas, 1, dtype=torch.float64).cauchy_(generator=generator)
    transform, state = Elementwise(), {}
    for t in range(1, n + 1):
        u = transform.execute(R_MEAN + SIGMA * xi[t - 1], state, t, (b1, b2), eps)
    lags = np.arange(n)
    a = (1 - b1) * b1 ** lags / (1 - b1 ** n)
    mean_square = R_MEAN ** 2 + SIGMA ** 2 * float(np.sum(a * a))
    s = math.sqrt(R_MEAN ** 2 + SIGMA ** 2)
    m0 = 2 * (1 - b1 ** 2) / (b2 - b1 ** 2)
    square = u ** 2
    return square.mean().item(), mean_square, s, m0, n, b2, (square.std() / math.sqrt(replicas)).item()


FACTORS = (1.0, 0.5, 0.25, 0.125)


@pytest.mark.parametrize("eps", [1e-2, 1.0, 10.0])
def test_measured_step_lies_in_the_proved_sandwich_across_clock_transfers(eps):
    for factor in FACTORS:
        second, mean_square, s, m0, n, b2, error = _measure(factor, eps)
        assert 2 * max(1 / n, 1 - b2) <= 3 / 128        # the claim's hypothesis, at this factor
        scale = mean_square / (s + eps) ** 2
        # the true E u^2 is in the proved sandwich at this finite scale; the estimate is within 4 standard errors of it
        assert scale / 8 - 4 * error <= second <= (4 + 15 * m0) * scale + 4 * error


def test_the_discharge_fires_on_grid_adam_and_states_the_innovation_model():
    found = [a for a in schedule(Elementwise(), WEAK, betas=BASE, eps=1e-8).assumes if a.name == FILTERED_RMS.name]
    assert [a.proved for a in found] == [(FROZEN_RATIO_RMS.name,)]
    assumes = schedule(Elementwise(), WEAK, betas=BASE, eps=1e-8).assumes
    assert any(a.name == INNOVATION_MODEL.name for a in assumes)
    assert FROZEN_RATIO_RMS.discharges == (FILTERED_RMS.name,)
    d = derive(mlp())
    data = ADAM.rule_data_for(d.params["W_h1"].param, d.params["W_h1"].geometry)
    grid = [a for a in schedule(data, WEAK, betas=BASE, eps=1e-8).assumes if a.name == FILTERED_RMS.name]
    assert [a.proved for a in grid] == [(FROZEN_RATIO_RMS.name,)]


def _discharged(transform, scale=WEAK, **kwargs):
    return [a.proved for a in schedule(transform, scale, **kwargs).assumes if a.name == FILTERED_RMS.name]


def test_a_base_before_the_tail_is_discharged_only_for_the_tail():
    """Base betas (0.9, 0.95) miss 1 - b2 <= 3/256, which the moving slow clock reaches along the scaling: the exponent
    is proved, and the text claims nothing for scales before that tail."""
    (item,) = [a for a in schedule(Elementwise(), WEAK, betas=(0.9, 0.95), eps=1e-8).assumes
               if a.name == FILTERED_RMS.name]
    assert item.proved == (FROZEN_RATIO_RMS.name,)
    assert "nothing is claimed for scales before it" in item.statement


def _tail_rms_squares(z, replicas=2000):
    """u^2 of the executed step at step 200 z, betas (0.9, 0.95) transferred by the duration factor z at fixed batch
    (gaps / z), frozen iid gradients 2 / sqrt(z) + N(0, 1): the scale below, past the theorem's tail start z = 64/15."""
    betas = tuple(1 - (1 - b) / z for b in (0.9, 0.95))
    generator, transform, state = torch.Generator().manual_seed(0), Elementwise(), {}
    for t in range(1, 200 * z + 1):
        gradient = 2 / math.sqrt(z) + torch.randn(replicas, 1, generator=generator, dtype=torch.float64)
        step = transform.execute(gradient, state, t, betas, 1e-8)
    return step.flatten().numpy() ** 2


def test_a_regime_that_ends_before_the_tail_keeps_the_statement():
    """Negative control: mean-dominated over the declared range (A / sigma = 2 at tokens in [1, 2]), the engine reads
    update - lr = 1, but A / sigma = 2 / sqrt(z) falls below 1 at z = 4, before the theorem's tail; there the executed
    step RMS falls (leading quantity sqrt(E m^2) / (s + eps), E m^2 ~ 1/z, s^2 = 1 + 4/z: slope -0.40). The
    discharge needs the dominance read to hold on the tail, so the assumption stays stated."""
    scale = TrainingScale(mean_gradient=Mono.of(tokens="-1/2"), mean_noise_ratio=2,
                          axis_ranges=(("batch", 1, 1), ("tokens", 1, 2)))
    used = schedule(Elementwise(), scale, betas=(0.9, 0.95), eps=1e-8)
    assert used.update - used.lr == Mono()
    assert [a.proved for a in used.assumes if a.name == FILTERED_RMS.name] == [()]
    low, high = (_tail_rms_squares(z) for z in (8, 32))
    span = math.log(32 / 8)
    slope = (math.log(high.mean()) - math.log(low.mean())) / (2 * span)
    # standard error of log RMS per point is SE(mean u^2) / (2 mean u^2); the slope's SE combines both points
    se = math.hypot(*(x.std() / math.sqrt(len(x)) / (2 * x.mean()) for x in (low, high))) / span
    assert slope + 4 * se < 0


def test_the_guard_keeps_the_statement_outside_its_hypotheses():
    assert _discharged(Elementwise(), betas=BASE) == [()]                                   # eps not given
    assert _discharged(Elementwise(), betas=BASE, eps=0.0) == [()]
    assert _discharged(Elementwise(), eps=1e-8) == [()]                                     # base betas not given
    assert _discharged(Elementwise(), betas=(0.99, 0.9), eps=1e-8) == [()]                  # b1 >= b2
    assert _discharged(Elementwise(memory_class="hybrid"), betas=BASE, eps=1e-8) == [()]   # first clock fixed
    sign_symmetric = replace(WEAK, innovations=Innovations.SIGN_SYMMETRIC)
    assert _discharged(Elementwise(), sign_symmetric, betas=BASE, eps=1e-8) == [()]
    fixed_dominant = replace(WEAK, epsilon_response=EpsilonResponse.FIXED_DOMINANT)   # the engine reads eps >> s
    assert _discharged(Elementwise(), fixed_dominant, betas=BASE, eps=1e-8) == [()]


def _param(name):
    d = derive(mlp())
    return d.params[name].param, d.params[name].geometry


@pytest.mark.parametrize("step", ["normalized", "raw"])
def test_a_weight_manifold_mapping_the_step_is_not_discharged(step):
    data = Sphere(ADAM, step=step).rule_data_for(*_param("W_h1"))
    assert data.projected
    assert (FROZEN_RATIO_RMS.name,) not in _discharged(data, betas=BASE, eps=1e-8)


def test_heavy_tailed_innovations_break_the_reading_through_the_shipped_step():
    """Cauchy gradients (no mean, no variance; sign-symmetric, so outside the Gaussian guard): at the finest clock the
    measured E u^2 lies below the proved lower bound 1/8 of A / (s + eps)^2 (A, s at the Gaussian law of the same
    scale) by more than 4 standard errors; the Gaussian runs at the same scalings stay inside (above)."""
    second, mean_square, s, *_, se = _measure(FACTORS[-1], 1e-2, innovations="cauchy")
    scale = mean_square / (s + 1e-2) ** 2
    assert second + 4 * se < scale / 8
    sign_symmetric = replace(WEAK, innovations=Innovations.SIGN_SYMMETRIC)
    assert _discharged(Elementwise(), sign_symmetric, betas=BASE, eps=1e-8) == [()]


def test_gradient_coupled_l2_is_not_discharged():
    assert _discharged(Elementwise(), betas=BASE, eps=1e-8) == [(FROZEN_RATIO_RMS.name,)]
    assert _discharged(Elementwise(), betas=BASE, eps=1e-8, parameter_scale=Mono()) == [()]


def _step_squares(batch, steps, eps, betas):
    """u^2 of the executed step at step ``steps`` over 4000 frozen-parameter replicas of a weak-force gradient (mean
    R_MEAN D^-1/2, noise SIGMA / sqrt(B), D = steps * B), with BASE's gaps on the clock (B / D)."""
    betas = tuple(1 - 200 / steps * (1 - b) for b in betas)
    generator = torch.Generator().manual_seed(0)
    transform, state = Elementwise(), {}
    for t in range(1, steps + 1):
        gradient = R_MEAN * (steps * batch) ** -0.5 + SIGMA / math.sqrt(batch) * torch.randn(
            4000, 1, generator=generator, dtype=torch.float64)
        step = transform.execute(gradient, state, t, betas, eps)
    return step.flatten().numpy() ** 2


def test_an_eps_declared_dominant_that_is_not_breaks_the_reading_and_stays_stated():
    """Negative control: under a declared eps >> s the engine reads the per-lr step RMS as B^0 D^-1/2. With eps = 1e-8
    << s the executed step m / (sqrt(v) + eps) is scale-invariant, and both the mean (R_MEAN D^-1/2) and the noise
    (SIGMA B^-1/2) scale by B^-1/2 at fixed steps n = D / B: the step's law depends on n alone. So at fixed n, batch 1
    and batch 64 give the same E u^2 (up to eps / s ~ 1e-8 and sampling, here the same draws), where the engine's
    reading predicts a factor 64^-1/2 in RMS. The engine keeps the statement."""
    scale = replace(WEAK, epsilon_response=EpsilonResponse.FIXED_DOMINANT)
    used = schedule(Elementwise(), scale, betas=BASE, eps=1e-8)
    assert [a.proved for a in used.assumes if a.name == FILTERED_RMS.name] == [()]
    engine = used.update - used.lr
    assert (float(engine.get("batch")), float(engine.get("tokens"))) == (0.0, -0.5)
    for steps in (200, 800):
        small, large = (_step_squares(batch, steps, 1e-8, BASE) for batch in (1, 64))
        measured = 0.5 * math.log(large.mean() / small.mean())          # log RMS(64, n) - log RMS(1, n)
        se = 0.5 * math.hypot(*(x.std() / math.sqrt(len(x)) / x.mean() for x in (small, large)))
        predicted = float(engine.get("batch") + engine.get("tokens")) * math.log(64)   # D = n B grows with B
        assert abs(measured) <= 4 * se
        assert abs(predicted - measured) > 4 * se


def test_a_second_moment_that_does_not_concentrate_breaks_the_sandwich_and_stays_stated():
    """Negative control: fixed clocks with b2 = 0, so v is the current g^2 and u = m / (|g_n| + eps) with
    m = a_n g_n + R, R independent of g_n (mean r sum_{k<n} a_k, variance sigma^2 sum_{k<n} a_k^2). Its exact
    E u^2 = E_g[((a_n g + mu_R)^2 + var_R) / (|g| + eps)^2] (one-dimensional quadrature over g ~ N(r, sigma^2)) grows
    like 1/eps while the sandwich's scale A / (s + eps)^2 stays bounded; the executed step matches it within 4 standard
    errors at every eps, and the engine keeps the statement."""
    from scipy import integrate, stats
    betas = (0.5, 0.0)
    used = schedule(Elementwise(memory_class="fixed"), WEAK, betas=betas, eps=1e-2)
    assert [a.proved for a in used.assumes if a.name == FILTERED_RMS.name] == [()]
    steps, replicas = 60, 20000
    weights = (1 - betas[0]) * betas[0] ** np.arange(steps)[::-1] / (1 - betas[0] ** steps)   # a_k, k = 1 .. n
    a_n, rest = weights[-1], weights[:-1]
    mu_rest, var_rest = R_MEAN * rest.sum(), SIGMA ** 2 * float(np.sum(rest ** 2))
    mean_square = R_MEAN ** 2 + SIGMA ** 2 * float(np.sum(weights ** 2))
    law = stats.norm(R_MEAN, SIGMA)
    ratios = []
    for eps in (1.0, 1e-1, 1e-2):
        exact = sum(integrate.quad(lambda g: ((a_n * g + mu_rest) ** 2 + var_rest) / (abs(g) + eps) ** 2 * law.pdf(g),
                                   *span, limit=200)[0]
                    for span in ((-np.inf, 0.0), (0.0, np.inf)))
        generator = torch.Generator().manual_seed(0)
        transform, state = Elementwise(), {}
        for t in range(1, steps + 1):
            step = transform.execute(R_MEAN + SIGMA * torch.randn(replicas, 1, generator=generator,
                                                                  dtype=torch.float64), state, t, betas, eps)
        square = (step ** 2).flatten().numpy()
        assert abs(square.mean() - exact) <= 4 * square.std() / math.sqrt(replicas)
        ratios.append(exact / (mean_square / (math.sqrt(R_MEAN ** 2 + SIGMA ** 2) + eps) ** 2))
    assert ratios[0] < ratios[1] < ratios[2]       # exact values; E[1 / (|g| + eps)^2] ~ 2 p(0) / eps as eps -> 0
