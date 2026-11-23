"""The standard error of each conformance slope (`validate.fit`, `Check.se`)."""
import math

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, derive, parameterize
from tensor_engine.frontend import trace
from tensor_engine.model_zoo.models import mlp
from tensor_engine.validate import (ERROR_RATE, SMALL_SIZES, STACK_RATIOS, Check, conformance, fit, fit_pooled,
                                    module_conformance)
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


RELEASE_SEEDS, RELEASE_CHECKS = 48, 2712    # `tests/test_release_checks.SEEDS`, DeepSeek-V4.1's checks (its Bonferroni)
EXPONENT, PLANTED = -2.0, -1.0              # the null's RMS exponent along depth (arbitrary), and a wrong one


def _stack_gradient(rng, exponent: float, entries: int, null: int) -> np.ndarray:
    """A stacked parameter's gradient mean square per seed at each depth of STACK_RATIOS: Gaussian entries of RMS
    exactly depth^exponent, ``entries`` per block, averaged over the blocks but the first ``null`` (chi-square with
    entries x live blocks degrees of freedom)."""
    counts = [entries * (depth - null) for depth in STACK_RATIOS]
    return np.stack([depth ** (2 * exponent) * rng.chisquare(k, RELEASE_SEEDS) / k
                     for depth, k in zip(STACK_RATIOS, counts)])


def _fails(read, level: float) -> bool:
    """Whether the gate fails ``read`` against EXPONENT at SMALL_SIZES."""
    return Check("param", "p", EXPONENT, read.slope, read.se, RELEASE_SEEDS).failure(SMALL_SIZES, level) is not None


@pytest.mark.parametrize("entries, null", [(1, 1), (1, 0), (4, 0), (64, 0)])
def test_a_pooled_slope_holds_its_null_where_a_seed_averages_few_entries(entries, null):
    """`fit_pooled`'s null at the release check's operating point (`_stack_gradient`: a scalar gate with a copy-null
    first block averages 1, 3, 7 squares per seed at depths 2, 4, 8). Over REPETITIONS draws: the slope's mean is the
    exponent within 5 Monte Carlo standard errors, its SE matches its sd as
    `test_se_matches_the_monte_carlo_sd_of_the_slope`'s (S - 1 = 47 degrees of freedom), and the gate at SMALL_SIZES
    and the release Bonferroni level fails no draw. It fires: a planted exponent fails 99% of the draws, and `fit` (a
    mean of per-seed log-slopes) sits off the same null by its Jensen shift, the slope of digamma(k / 2) - log(k / 2)
    over the counts k, beyond SMALL_SIZES for the scalar with a null block. (The t interval alone, no allowance,
    rejected 5.7% and 6.1% of the scalar rows' draws at a nominal 5%, 4.9% and 5.2% of the others', over 4000 draws:
    the chi-square's skew.)"""
    from scipy import special
    rng = np.random.default_rng(0)
    x = np.log(np.array(STACK_RATIOS, dtype=float))
    w = (x - x.mean()) / ((x - x.mean()) ** 2).sum()
    level = ERROR_RATE / RELEASE_CHECKS
    slopes, variances, of_logs, failed, fired = [], [], [], 0, 0
    for _ in range(REPETITIONS):
        seeds = _stack_gradient(rng, EXPONENT, entries, null)
        read = fit_pooled(x, seeds, 2)
        slopes.append(read.slope)
        variances.append(read.se ** 2)
        of_logs.append(fit(x, seeds, 2).slope)
        failed += _fails(read, level)
        fired += _fails(fit_pooled(x, _stack_gradient(rng, PLANTED, entries, null), 2), level)
    sd = np.std(slopes, ddof=1)
    assert abs(np.mean(slopes) - EXPONENT) < 5 * sd / math.sqrt(REPETITIONS)
    band = 5 * 0.5 * math.sqrt((2 + 2 / (RELEASE_SEEDS - 1)) / REPETITIONS)
    assert abs(math.sqrt(np.mean(variances)) / sd - 1) < band
    assert failed == 0 and fired > 0.99 * REPETITIONS
    jensen = sum(wi * (special.digamma(k / 2) - math.log(k / 2))
                 for wi, k in zip(w, [entries * (depth - null) for depth in STACK_RATIOS])) / 2
    assert abs(np.mean(of_logs) - EXPONENT - jensen) < 5 * np.std(of_logs, ddof=1) / math.sqrt(REPETITIONS)
    assert (jensen > SMALL_SIZES) == ((entries, null) == (1, 1))


def test_rows_pooling_a_block_count_that_changes_along_the_axis_are_fitted_pooled():
    """Along a stack's depth every block row's seed value pools as many blocks as the stack has (a parameter's: its
    live ones), so `_checks` fits it by `fit_pooled`; along width the count is fixed and every row is `fit`'s."""
    from tensor_engine import validate
    from tensor_engine.primitives.hyper_residual import conformance_graph
    from tensor_engine.roles import blocks
    graph, ratios = conformance_graph(), (1, 2, 4)
    kwargs = dict(base={"vocab": 64, "d": 32, "n": 4, "d_ff": 64}, base_depth={"stream": 2}, batch=2, seq=4, seeds=3,
                  init_independent_of=())
    (block,) = blocks(graph).values()
    inside = {op.output.name for op in block.ops} | {op.param.name for op in block.ops if op.param is not None}
    for axis, pooled in (("depth", True), ("width", False)):
        d, rules, data, executed = validate.measure(graph, ADAM, axis, ratios, **kwargs)
        assert {name for _, name in executed.pooled} == (inside if pooled else set())
        x = np.array(executed.x)
        for c in validate._checks(d.graph, d, rules, axis, ratios, data, "init", executed, step=1):
            estimator = fit_pooled if (c.quantity, c.name) in executed.pooled else fit
            assert (c.measured, c.se) == estimator(x, [data[r][c.quantity, c.name] for r in ratios],
                                                   2 if c.quantity == "param" else 1), c


def test_se_is_not_estimable_from_one_seed():
    assert math.isnan(fit(X, [[1.0], [2.0], [4.0]], 1).se)
    assert "se nan" in str(Check("forward", "w", 0.0, 0.1, math.nan))
    assert "se 0.250" in str(Check("forward", "w", 0.0, 0.1, 0.25))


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
