"""The standard error of each conformance slope (`validate._slope_se`, `Check.se`)."""
import math

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, derive, parameterize
from tensor_engine.frontend import trace
from tensor_engine.model_zoo.models import mlp
from tensor_engine.validate import Check, _aggregate, _slope_se, conformance, module_conformance
from tests.test_conformance import MLP
from tests.test_module_conformance import EXAMPLE, BiaslessMLP

X = np.log([1.0, 2.0, 8.0])
SEEDS, REPETITIONS, SIGMA = 3, 6000, 0.15


@pytest.mark.parametrize("quantity", ["forward", "param"])
def test_se_matches_the_monte_carlo_sd_of_the_slope(quantity):
    """Per-seed values are lognormal with log-sd SIGMA around a power law; the SE (root mean square over draws, since
    each draw's variance estimate is unbiased) must match the sd of the fitted slope over draws.
    The sd of ``R`` slopes is exact to 1/sqrt(2R) and the mean of the draws' variance estimates (6 degrees of freedom) to
    sqrt(2 / 6R), so the ratio of sds is within 0.5 sqrt((2 + 1/3) / R) (1 sigma); the test allows 5 of those (over 12
    seeds the ratio's sd matched that sigma and the delta method's second-order bias was -1.2 sigma). It can fire: the
    other quantity's reading (a parameter's root halves the log spread) is off by a factor 2."""
    rng = np.random.default_rng(0)
    key, other = (quantity, "w"), ("forward" if quantity == "param" else "param", "w")
    slopes, variances, others = [], [], []
    for _ in range(REPETITIONS):
        # a mean square for a parameter, whose root is the aggregate; the power law is arbitrary
        per_ratio = [np.exp(0.7 * x * (2 if quantity == "param" else 1) + SIGMA * rng.standard_normal(SEEDS))
                     for x in X]
        slopes.append(np.polyfit(X, np.log([_aggregate(key, v) for v in per_ratio]), 1)[0])
        variances.append(_slope_se(key, per_ratio, X) ** 2)
        others.append(_slope_se(other, per_ratio, X) ** 2)
    band = 5 * 0.5 * math.sqrt((2 + 1 / 3) / REPETITIONS)
    ratio, wrong = (math.sqrt(np.mean(v)) / np.std(slopes, ddof=1) for v in (variances, others))
    assert abs(ratio - 1) < band and abs(wrong - 1) > band, (ratio, wrong)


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
