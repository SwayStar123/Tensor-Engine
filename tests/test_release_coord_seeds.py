"""Gate 1a.1's seed count (`coord.CONFORMANCE_SEEDS`): the null law of its noisiest checks, a scalar parameter's
step-0 gradient, measured on the shipped path; the gate's family-wise criterion over the checks it measured; and its
power against a planted miss."""
import argparse
import math
from dataclasses import replace

import numpy as np
import pytest
import torch
from scipy import special, stats
from torch import nn

from experiments.release import coord
from experiments.release.coord import CONFORMANCE_SEEDS, FAMILY_WISE_MISS, TOLERANCE, miss
from tensor_engine import ADAM, Mono, derive, parameterize
from tensor_engine.frontend import trace
from tensor_engine.validate import BASE_EPS, Check, _module_measure, _slope_se, module_conformance
from tests.test_module_conformance import EXAMPLE, BiaslessMLP

X = np.log([1.0, 2.0, 4.0])         # the gate's width / experts ratios; depth's (2, 4, 8) give the same weights
W = (X - X.mean()) / np.sum((X - X.mean()) ** 2)


class GatedMLP(BiaslessMLP):
    """A scalar gain on the hidden layer, like DeepSeek's mHC gates: its step-0 gradient is one sum per seed."""

    def __init__(self, width):
        super().__init__(width)
        self.gain = nn.Parameter(torch.ones(()))

    def forward(self, x):
        return self.down(torch.relu(self.up(x)) * self.gain)


def _gate_slopes(nu, k, draws, rng):
    """The gate's statistic (slope of the root of the seed-mean mean square) under the chi^2_nu null."""
    return 0.5 * np.log(rng.chisquare(nu, (draws, len(X), k)).mean(2) / nu) @ W


def test_the_f_law_is_the_null_of_the_gate_statistic_and_check_se_understates_it_at_three_seeds():
    """#49's 30-50% null misses of the scalar gates at 3 seeds are the F law (0.39); `Check.se` from 3 seeds has
    median 0.32 against the 0.49 true spread (a 6-degree-of-freedom variance of chi^2_1 values, and the delta method's
    linearisation of log chi^2_3), so its Gaussian reading (21%) is the understatement."""
    rng = np.random.default_rng(0)
    for k in (3, 12):
        slopes = _gate_slopes(1, k, 100000, rng)
        rate = np.mean(np.abs(slopes) > TOLERANCE)
        assert abs(rate - miss(1, k)) < 4 * math.sqrt(miss(1, k) / 100000), (k, rate, miss(1, k))
    assert 0.38 < miss(1, 3) < 0.40
    draws = rng.chisquare(1, (4000, len(X), 3))
    se = np.median([_slope_se(("param", "gain"), d, X) for d in draws])
    true_sd = 0.5 * math.sqrt(2 * special.polygamma(1, 1.5)) * W[-1]
    assert se < 0.7 * true_sd, (se, true_sd)
    assert 2 * stats.norm.sf(TOLERANCE / se) < 0.6 * miss(1, 3)


def test_a_mean_square_over_correlated_entries_misses_less_than_a_scalars():
    """The chi^2_1 bound the seed count rests on, for weighted chi^2 per-seed laws (a Gaussian gradient's mean square
    over correlated entries; eigenvalue weights): the gate statistic misses less often at 12 seeds."""
    rng = np.random.default_rng(1)
    for weights in ((0.77, 0.23), (0.5, 0.5), (0.7, 0.1, 0.1, 0.1)):
        values = sum(w * rng.chisquare(1, (100000, len(X), 12)) for w in weights)
        rate = np.mean(np.abs(0.5 * np.log(values.mean(2)) @ W) > TOLERANCE)
        assert rate < miss(1, 12) - 4 * math.sqrt(miss(1, 12) / 100000), (weights, rate)


@pytest.mark.parametrize("extra", [0, 1])
def test_the_gate_fails_when_its_seeds_are_too_few_for_the_parameter_checks_it_measured(monkeypatch, extra):
    """Boole's inequality over the measured parameter checks, each bounded by chi^2_1 per seed (a Gaussian gradient's
    mean square over any number of correlated entries has relative variance at most 2, attained by a scalar): planted
    conforming checks, as many as keep P(any null check misses) <= FAMILY_WISE_MISS at CONFORMANCE_SEEDS, pass; one
    more fails the gate."""
    most = math.floor(FAMILY_WISE_MISS / miss(1, CONFORMANCE_SEEDS))
    checks = {"width": [Check("param", f"p{i}", 0.0, 0.0, 0.1) for i in range(most + extra)],
              "depth": [Check("grad", "x", 0.0, 0.0, 0.1)]}
    monkeypatch.setattr(coord, "engine_conformance", lambda *args, **kwargs: checks)
    args = argparse.Namespace(arch="llama", device="cpu", log2_lr=-8, steps=10)
    failures = coord.conformance_failures(args, [128, 256])
    assert failures == ([] if extra == 0 else [
        f"{most + 1} parameter checks at {CONFORMANCE_SEEDS} seeds: a null miss among them has probability up to "
        f"{(most + 1) * miss(1, CONFORMANCE_SEEDS):.3f} > {FAMILY_WISE_MISS} (raise CONFORMANCE_SEEDS)"])


def test_the_gate_fails_when_its_ratios_are_not_the_seed_bounds_design(monkeypatch):
    """`miss` reads the slope over three sizes each twice the last; any other depth design fails the gate."""
    monkeypatch.setattr(coord, "engine_conformance", lambda *args, **kwargs: {})
    monkeypatch.setattr(coord, "DEPTH_RATIOS", (2, 4, 16))
    args = argparse.Namespace(arch="llama", device="cpu", log2_lr=-8, steps=10)
    assert coord.conformance_failures(args, [128, 256]) == ["the seed bound (`miss`) reads three sizes each twice the last"]


def _gated():
    traced = trace(GatedMLP, EXAMPLE, (16, 32), {"x": "BF"})
    derivation = derive(traced.graph)
    return traced, derivation, parameterize(derivation, ADAM)


def test_a_scalar_parameters_step0_gradient_is_chi_square_one_on_the_shipped_path():
    """The per-seed mean square of the gain's gradient, scaled by its mean at each size, is chi^2_1 (KS, p > 0.001),
    and chi^2_2 (two independent dimensions' worth, half the spread) is rejected (p < 0.001), so the test can fire."""
    traced, derivation, rules = _gated()
    data = _module_measure(GatedMLP, EXAMPLE, traced, derivation, rules, ADAM, "width", (1, 2, 4), base_lr=1e-3,
                           base_eps=BASE_EPS, seeds=80, steps=1, device="cpu", stack_sizes={})
    pooled = np.concatenate([np.array(data[r]["param", "gain"]) / np.mean(data[r]["param", "gain"]) for r in data])
    assert stats.kstest(pooled, stats.chi2(1).cdf).pvalue > 1e-3
    assert stats.kstest(pooled, stats.chi2(2, scale=0.5).cdf).pvalue < 1e-3


def test_the_gate_catches_a_planted_miss_at_its_seed_count():
    """``down`` drawn width^-1 smaller than the rules say shifts the gain's gradient slope by -1 (the F law catches a
    deviation of 1 with probability > 0.9999 at this count); the unplanted gain check passes: its step-0 gradient is
    read at the init gradient scale (`validate._reading`)."""
    assert 1 - miss(1, CONFORMANCE_SEEDS, deviation=-1.0) < 1e-4
    traced, derivation, rules = _gated()
    planted = {**rules, "down.weight": replace(rules["down.weight"],
                                               init_std=rules["down.weight"].init_std + Mono.of(width=-1))}
    for used, error in ((rules, 0.0), (planted, -1.0)):
        checks = module_conformance(GatedMLP, EXAMPLE, traced, derivation, used, ADAM, seeds=CONFORMANCE_SEEDS)
        gain = next(c for c in checks["width"] if (c.quantity, c.name) == ("param", "gain"))
        assert abs(gain.error - error) < TOLERANCE, gain
        assert gain.exceeds(TOLERANCE) == (error != 0.0), gain
