"""The standard error of each conformance slope (`validate._slope_se`, `Check.se`)."""
import math

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, derive, parameterize
from tensor_engine.frontend import trace
from tensor_engine.model_zoo.models import mlp
from tensor_engine.validate import (BASE_EPS, Check, _aggregate, _module_measure, _slope_se, conformance,
                                    module_conformance)
from tests.test_conformance import MLP
from tests.test_module_conformance import EXAMPLE, PRENORM_EXAMPLE, BiaslessMLP, PreNormStack, _prenorm_case

X = np.log([1.0, 2.0, 8.0])
SEEDS, REPETITIONS, SIGMA = 3, 6000, 0.15


@pytest.mark.parametrize("quantity", ["forward", "param"])
def test_se_matches_the_monte_carlo_sd_of_the_slope(quantity):
    """Per-seed values are lognormal with log-sd SIGMA around a power law; the SE (root mean square over draws, since
    each draw's variance estimate is unbiased) must match the sd of the fitted slope over draws.
    The sd of ``R`` slopes is exact to 1/sqrt(2R) and the mean of the draws' variance estimates (6 degrees of freedom) to
    sqrt(2 / 6R), so the ratio of sds is within 0.5 sqrt((2 + 1/3) / R) (1 sigma); the test allows 5 of those plus 2%
    for the delta method's second-order bias at this SIGMA."""
    rng = np.random.default_rng(0)
    key = (quantity, "w")
    slopes, variances = [], []
    for _ in range(REPETITIONS):
        # a mean square for a parameter, whose root is the aggregate; the power law is arbitrary
        per_ratio = [np.exp(0.7 * x * (2 if quantity == "param" else 1) + SIGMA * rng.standard_normal(SEEDS))
                     for x in X]
        slopes.append(np.polyfit(X, np.log([_aggregate(key, v) for v in per_ratio]), 1)[0])
        variances.append(_slope_se(key, per_ratio, X) ** 2)
    ratio = math.sqrt(np.mean(variances)) / np.std(slopes, ddof=1)
    assert abs(ratio - 1) < 5 * 0.5 * math.sqrt((2 + 1 / 3) / REPETITIONS) + 0.02, ratio


def test_se_is_not_estimable_from_one_seed():
    assert math.isnan(_slope_se(("forward", "w"), [[1.0], [2.0], [4.0]], X))
    assert "± nan" in str(Check("forward", "w", 0.0, 0.1, math.nan))
    assert "± 0.25" in str(Check("forward", "w", 0.0, 0.1, 0.25))


def _assert_se(checks, seeds, deterministic=()):
    """``deterministic``: checks whose value is the same for every seed (the summed loss's gradient is 1), whose
    spread, hence SE, is exactly 0."""
    assert checks
    for check in checks:
        if seeds == 1:
            assert math.isnan(check.se), check
        elif (check.quantity, check.name) in deterministic:
            assert check.se == 0, check
        else:
            assert math.isfinite(check.se) and check.se > 0, check


def test_a_stacked_parameters_gradient_is_one_value_per_seed():
    """The blocks of one seed share its draw, so they are one sample of the seed spread, not several: each seed
    contributes the mean over the name's blocks of their gradient mean squares (read off each built model's last
    gradient, which with one step is the measured step-0 one)."""
    traced, derivation, rules = _prenorm_case()
    built = []

    def build(width, depth):
        built.append(PreNormStack(width, depth))
        return built[-1]

    seeds, ratios = 3, (2, 4)
    data, _ = _module_measure(build, PRENORM_EXAMPLE, traced, derivation, rules, ADAM, "depth", ratios, base_lr=1e-3,
                              base_eps=BASE_EPS, seeds=seeds, steps=1, device="cpu", stack_sizes={"depth": 2})
    models = iter(built[1:])          # built[0] is the base build for node positions
    expected = {ratio: {} for ratio in ratios}
    for ratio in ratios:
        for _ in range(seeds):
            squares = {}
            for torch_name, p in next(models).named_parameters():
                squares.setdefault(traced.engine_name(torch_name), []).append(p.grad.pow(2).mean().item())
            for name, values in squares.items():
                expected[ratio].setdefault(name, []).append(np.mean(values))
    for ratio in ratios:
        params = {name: v for (quantity, name), v in data[ratio].items() if quantity == "param"}
        assert params.keys() == expected[ratio].keys()
        for name, values in params.items():
            assert values == pytest.approx(expected[ratio][name], rel=1e-12), name


@pytest.mark.parametrize("seeds", [1, 4])
def test_graph_conformance_reports_the_slope_se(seeds):
    _assert_se(conformance(mlp(), ADAM, "width", **{**MLP, "seeds": seeds}), seeds)


@pytest.mark.parametrize("seeds", [1, 4])
def test_module_conformance_reports_the_slope_se(seeds):
    torch.manual_seed(0)
    traced = trace(BiaslessMLP, EXAMPLE, (16, 32), {"x": "BF"})
    derivation = derive(traced.graph)
    result = module_conformance(BiaslessMLP, EXAMPLE, traced, derivation, parameterize(derivation, ADAM), ADAM,
                                seeds=seeds)
    for checks in result.values():
        _assert_se(checks, seeds, deterministic={("grad", "down.weight")})
