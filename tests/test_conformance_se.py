"""The standard error of each conformance slope (`validate.fit`, `Check.se`)."""
import math

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, derive, parameterize
from tensor_engine.frontend import trace
from tensor_engine.model_zoo.models import mlp
from tensor_engine.validate import Check, conformance, fit, module_conformance
from tests.test_conformance import MLP
from tests.test_module_conformance import EXAMPLE, BiaslessMLP

X = np.log([1.0, 2.0, 8.0])
SEEDS, REPETITIONS, SIGMA = 3, 6000, 0.15


@pytest.mark.parametrize("power", [1, 2])
def test_se_matches_the_monte_carlo_sd_of_the_slope(power):
    """Per-seed values are lognormal with log-sd SIGMA around a power law (a mean square for power 2, a parameter
    gradient's); the SE (root mean square over draws, since each draw's variance estimate is unbiased) must match the
    sd of the fitted slope over draws.
    The sd of ``R`` slopes is exact to 1/sqrt(2R) and the mean of the draws' variance estimates (S - 1 = 2 degrees of
    freedom) to sqrt(2 / (2R)), so the ratio of sds is within 0.5 sqrt((2 + 2 / (S - 1)) / R) = 0.5 sqrt(3 / R) (1
    sigma); the test allows 5 of those. It can fire: the other power's reading (a parameter's root halves the log
    spread) is off by a factor 2."""
    rng = np.random.default_rng(0)
    other = 3 - power
    slopes, variances, wrong = [], [], []
    for _ in range(REPETITIONS):
        # the power law is arbitrary
        values = np.exp(0.7 * X[:, None] * power + SIGMA * rng.standard_normal((len(X), SEEDS)))
        read = fit(X, values, power)
        slopes.append(read.slope)
        variances.append(read.se ** 2)
        wrong.append(fit(X, values, other).se ** 2)
    band = 5 * 0.5 * math.sqrt((2 + 2 / (SEEDS - 1)) / REPETITIONS)
    ratio, off_by = (math.sqrt(np.mean(v)) / np.std(slopes, ddof=1) for v in (variances, wrong))
    assert abs(ratio - 1) < band and abs(off_by - 1) > band, (ratio, off_by)


def test_se_is_not_estimable_from_one_seed():
    assert math.isnan(fit(X, [[1.0], [2.0], [4.0]], 1).se)
    assert "se nan" in str(Check("forward", "w", 0.0, 0.1, math.nan))
    assert "se 0.250" in str(Check("forward", "w", 0.0, 0.1, 0.25))


def _assert_se(checks, seeds, deterministic=()):
    """``deterministic``: checks whose slope is the same for every seed, whose spread, hence SE, is exactly 0: on the
    module path the loss input's gradient is the conformance objective's targets (`CONFORMANCE_OBJECTIVE`), drawn
    from the seed, so the same at every width."""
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
