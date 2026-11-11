"""The frozen linear filter's step RMS (claim `sde_frozen_filter_rms`): the engine drops `FILTERED_RMS` for a linear
first-moment readout of iid Gaussian innovations, and the executed op meets the identity it rests on."""
from __future__ import annotations

import math
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine import Assumptions, Mono, MultiplierFree, TrainingScale, derive_for, parameterize
from tensor_engine.calculus import SGD, Elementwise, Identity, MemoryClocks, Momentum, transform_rule_data
from tensor_engine.claims import CLAIMS, FROZEN_RATIO_RMS, SDE_FROZEN_FILTER_RMS, SDE_FROZEN_LIFETIME
from tensor_engine.filter_transforms import Corrected
from tensor_engine.model_zoo import models as M
from tests.frozen_filter_guard import outside_the_guard
from tensor_engine.sde import FILTERED_RMS, INNOVATION_MODEL, Innovations, _filter_gain, _filter_rms, schedule

WEAK = TrainingScale.weak_force()
SAMPLES = 200_000


def _run(transform, noise, *, steps, betas, mean, sigma, seed=0, samples=SAMPLES):
    """The executed first moment after ``steps`` updates of gradients mean + sigma * noise(t), one row per sample."""
    generator = torch.Generator().manual_seed(seed)
    state = {}
    for t in range(1, steps + 1):
        g = mean + sigma * noise(generator, samples)
        out = transform.execute(g, state, t, betas, 0.0)
    return out.flatten()


def _iid(generator, samples):
    return torch.randn(samples, 1, generator=generator, dtype=torch.float64)


def _second_moment(m):
    """E m^2 and its standard error over the samples."""
    square = m ** 2
    return square.mean().item(), (square.std() / math.sqrt(len(square))).item()


def _heavy_ball(beta, steps):
    """(P, V): the heavy ball's partial sum and squared sum of weights beta^j over ``steps`` steps."""
    powers = beta ** np.arange(steps)
    return powers.sum(), (powers ** 2).sum()


def test_claim_discharges_the_assumption_it_is_read_by():
    assert SDE_FROZEN_FILTER_RMS.name in CLAIMS
    assert SDE_FROZEN_FILTER_RMS.discharges == (FILTERED_RMS.name,)


def test_heavy_ball_second_moment_is_the_identity():
    """E m^2 = P^2 r^2 + s^2 V on the shipped SGD op, to 4 standard errors; reading the noise through the partial sum
    (P^2 s^2) or dropping the mean misses it by far more."""
    beta, steps, mean, sigma = 0.9, 30, 0.7, 1.3
    measured, error = _second_moment(_run(Identity(), _iid, steps=steps, betas=(beta, 0.99), mean=mean, sigma=sigma))
    partial, squared = _heavy_ball(beta, steps)
    assert abs(measured - (partial ** 2 * mean ** 2 + sigma ** 2 * squared)) < 4 * error
    assert abs(measured - partial ** 2 * (mean ** 2 + sigma ** 2)) > 20 * error
    assert abs(measured - sigma ** 2 * squared) > 20 * error


@pytest.mark.parametrize("gaussian", [True, False])
def test_the_engine_discharges_on_a_grid_model_with_sgd(gaussian):
    d = derive_for(M.mlp(2), SGD, Assumptions())
    training = replace(WEAK, innovations=Innovations.GAUSSIAN if gaussian else None)
    rules = parameterize(d, SGD, MultiplierFree(), training)
    for name, rule in rules.items():
        stated = {item.name: item for item in rule.assumes}
        assert (stated[FILTERED_RMS.name].proved == (SDE_FROZEN_FILTER_RMS.name,)) == gaussian, name
        assert (INNOVATION_MODEL.name in stated) == gaussian, name


FROZEN_CLAIMS = {SDE_FROZEN_FILTER_RMS.name, SDE_FROZEN_LIFETIME.name, FROZEN_RATIO_RMS.name}


@pytest.mark.parametrize("transform, betas, eps", [(Identity(), None, None), (Identity(), (0.9, 0.99), None),
                                                   (Elementwise(), (0.9, 0.99), 1e-8)])
def test_a_frozen_filter_discharge_never_outlives_its_innovation_model(transform, betas, eps):
    """Each discharge by a frozen-filter claim carries the innovation model at the same use, and its proved text names
    it, so removing the model alone would leave the family with no stated premise."""
    assumes = schedule(transform, WEAK, betas=betas, eps=eps).assumes
    proved = [item for item in assumes if FROZEN_CLAIMS & set(item.proved)]
    assert proved
    assert sum(item.name == INNOVATION_MODEL.name for item in assumes) == 1
    assert all(f"`{INNOVATION_MODEL.name}` at this use" in item.statement for item in proved)


def test_the_engines_exponents_are_the_theorems_orders():
    """On a clock (B/D)^p the engine reads sqrt(V) as D^(p/2) and the partial sum P as D^p: the log slopes of the
    proved closed forms over the run's N steps with 1 - beta = N^-p."""
    low, high = 1e6, 1e10
    for p in (Fraction(1, 2), Fraction(1)):
        clock = Mono.of(batch=p, tokens=-p)
        data = transform_rule_data(Identity(), memory_clocks=MemoryClocks(clock, Mono()))
        gain, error = _filter_gain(data, (clock, Mono()), None)
        rms, error, _ = _filter_rms(WEAK, clock, Mono(), gain)
        assert error is None
        slopes = []
        for steps in (low, high):
            beta = 1 - steps ** -float(p)
            partial = (1 - beta ** steps) / (1 - beta)
            squared = (1 - beta ** (2 * steps)) / (1 - beta ** 2)
            slopes.append((math.log(partial), math.log(math.sqrt(squared))))
        measured = [(b - a) / math.log(high / low) for a, b in zip(*slopes)]
        assert gain.get("tokens") == p and abs(float(gain.get("tokens")) - measured[0]) < 0.02
        assert rms.get("tokens") == p / 2 and abs(float(rms.get("tokens")) - measured[1]) < 0.02


def _ar1(rho):
    """Unit-variance AR(1) noise of lag correlation rho, stationary from its first draw."""
    state = {}

    def noise(generator, samples):
        fresh = torch.randn(samples, 1, generator=generator, dtype=torch.float64)
        state["x"] = fresh if "x" not in state else rho * state["x"] + math.sqrt(1 - rho ** 2) * fresh
        return state["x"]
    return noise


def test_correlated_noise_breaks_the_identity_by_a_factor_that_grows_with_the_clock():
    """Negative control: AR(1) noise (correlation the filter's own) through the same shipped heavy-ball op. With the
    stationary start Cov(x_j, x_k) = beta^|j-k|, so E m^2 = sum_{j,k<n} beta^(j+k+|j-k|) = sum_{k<n} (2k+1) beta^(2k)
    exactly, against the identity's V = sum_{k<n} beta^(2k): the factor grows with the clock (-> (1 + beta^2) /
    (1 - beta^2)); declaring no iid law (innovations=None) leaves the assumption stated."""
    factors = []
    for beta in (0.9, 0.99, 0.999):
        steps = int(3 / (1 - beta))
        measured, error = _second_moment(_run(Identity(), _ar1(beta), steps=steps, betas=(beta, 0.99), mean=0.0,
                                              sigma=1.0, samples=20_000))
        k = np.arange(steps)
        exact = ((2 * k + 1) * beta ** (2 * k)).sum()
        assert abs(measured - exact) < 4 * error        # the exact finite-n expectation, to 4 standard errors
        factors.append(exact / _heavy_ball(beta, steps)[1])
    assert factors[0] > 5 and factors[1] > 5 * factors[0] and factors[2] > 5 * factors[1]
    data = transform_rule_data(Identity())
    for innovations in (None, Innovations.SIGN_SYMMETRIC):
        stated = schedule(data, replace(WEAK, innovations=innovations)).assumes
        assert FILTERED_RMS in stated and not any(item.name == INNOVATION_MODEL.name for item in stated)


def test_another_executed_filter_stays_stated():
    """Negative control: SGD on MARS's corrected gradient (a linear prefilter, shipped op) has the same mean gain but
    its noise sum differs from the heavy ball's V by far more than the sampling error, and the engine states it."""
    beta, steps, gain = 0.9, 200, 3.0
    transform = Corrected(Identity(), gain=gain)
    measured, error = _second_moment(_run(transform, _iid, steps=steps, betas=(beta, 0.99), mean=0.0, sigma=1.0))
    filt = transform.momentum_filter((beta, 0.99))
    assert abs(measured - (filt(np.arange(steps)) ** 2).sum()) < 4 * error      # the exact identity, its own weights
    assert measured > 2 * _heavy_ball(beta, steps)[1]                           # not the heavy ball's V
    assert FILTERED_RMS in schedule(transform, WEAK).assumes


def test_an_uncorrected_ema_stays_stated(monkeypatch):
    """Negative control: SGD's slot run as the shipped uncorrected EMA (`Momentum.EMA`): early in the run its mean is
    r (1 - beta^k), not the bias-corrected r the identity reads, and its leading weight (1 - beta) keeps the discharge
    off."""
    monkeypatch.setattr(Identity, "momentum_filter", lambda self, betas: Momentum.EMA.filter(betas[0]))
    monkeypatch.setattr(Identity, "execute",
                        lambda self, g, state, t, betas, eps, *, weight=None: Momentum.EMA.step(g, state, betas[0]).clone())
    beta, steps, mean, sigma = 0.99, 5, 1.0, 0.1
    measured, error = _second_moment(_run(Identity(), _iid, steps=steps, betas=(beta, 0.99), mean=mean, sigma=sigma))
    partial, squared = _heavy_ball(beta, steps)
    assert abs(measured - (1 - beta) ** 2 * (partial ** 2 * mean ** 2 + sigma ** 2 * squared)) < 4 * error
    # (1 - beta)^2 (P^2 r^2 + s^2 V) = 1e-4 (4.9^2 + 0.01 * 4.9) ~ 2.4e-3 < 0.01 r^2, with P ~ 4.9 and V ~ 4.9
    assert measured < 0.01 * mean ** 2
    assert FILTERED_RMS in schedule(Identity(), WEAK).assumes


def test_a_step_that_is_not_the_filtered_gradient_alone_keeps_the_family_stated():
    for name, (transform, kwargs) in outside_the_guard().items():
        used = schedule(transform, WEAK, **kwargs)
        assert not any(a.proved for a in used.assumes if a.name == FILTERED_RMS.name), name
