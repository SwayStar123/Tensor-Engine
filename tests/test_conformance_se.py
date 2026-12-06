"""The standard error of each conformance slope (`validate.fit`, `Check.se`)."""
import math

import numpy as np
from scipy import special
import pytest
import torch

from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.frontend import trace
from tensor_engine.model_zoo.models import mlp
from tensor_engine.validate import (ERROR_RATE, SMALL_SIZES, Check, conformance, fit, module_conformance, seed_mean,
                                    seed_slopes)
from tests import bands
from tests.test_conformance import MLP
from tests.test_module_conformance import EXAMPLE, BiaslessMLP

pytestmark = pytest.mark.on_change("tensor_engine/validate.py", "tensor_engine/measurable.py",
                                   "tensor_engine/torch_ops.py", "tensor_engine/torch_bridge.py",
                                   "tensor_engine/torch_optim.py", "tensor_engine/calculus.py",
                                   "tensor_engine/frontend.py", "tests/known_misses.py", "tests/slope_null.py")

X = np.log([1.0, 2.0, 8.0])
SEEDS, REPETITIONS, SIGMA = 3, 6000, 0.15


@pytest.mark.parametrize("power", [1, 2])
def test_se_matches_the_monte_carlo_sd_of_the_slope(power):
    """Per-seed values are lognormal with log-sd SIGMA around a power law (a mean square for power 2, a parameter
    gradient's); the SE (root mean square over draws, since each draw's variance estimate is unbiased) must match the
    sd of the fitted slope over draws.
    The sd of ``R`` slopes is exact to 1/sqrt(2R) and the mean of the draws' variance estimates (S - 1 = 2 degrees of
    freedom) to sqrt(2 / (2R)), so the ratio of sds is within 0.5 sqrt((2 + 2 / (S - 1)) / R) = 0.5 sqrt(3 / R) (1
    sigma); the band is `bands.z` of those. It can fire: the other power's reading (a parameter's root halves the log
    spread) is off by a factor 2."""
    rng = np.random.default_rng(0)
    other = 3 - power
    slopes, variances, wrong = [], [], []
    for _ in range(REPETITIONS):
        # the power law is arbitrary
        values = np.exp(0.7 * X[:, None] * power + SIGMA * rng.standard_normal((len(X), SEEDS)))
        read = fit(X, values, power, varying=False)
        slopes.append(read.slope)
        variances.append(read.se ** 2)
        wrong.append(fit(X, values, other, varying=False).se ** 2)
    band = bands.z() * 0.5 * math.sqrt((2 + 2 / (SEEDS - 1)) / REPETITIONS)
    ratio, off_by = (math.sqrt(np.mean(v)) / np.std(slopes, ddof=1) for v in (variances, wrong))
    assert abs(ratio - 1) < band, ratio
    assert abs(off_by - 1) > band, off_by


def test_a_varying_copy_count_reads_the_jackknife_of_the_seeds_rms_slope():
    """`fit` on a row pooling a copy count that varies along the axis: the least-squares log-slope of the seeds' RMS
    (`seed_mean`), jackknifed over the seeds paired across ratios (the pseudo-values' mean and spread over sqrt(S)),
    at Kish's effective share of the seeds' mean masses."""
    rng = np.random.default_rng(0)
    seeds = np.exp(np.outer(X, rng.normal(1.0, 0.1, 12)) + rng.normal(0, 0.3, (3, 12)))
    for power, quantity in ((1, "forward"), (2, "param")):
        def slope(columns):
            return np.polyfit(X, np.log([seed_mean(quantity, row) for row in seeds[:, columns]]), 1)[0]
        pseudo = np.array([12 * slope(range(12)) - 11 * slope([j for j in range(12) if j != i]) for i in range(12)])
        mass = (seeds ** (2 / power) / (seeds ** (2 / power)).mean(axis=1, keepdims=True)).mean(axis=0)
        assert fit(X, seeds, power, varying=True) == pytest.approx(
            (pseudo.mean(), pseudo.std(ddof=1) / math.sqrt(12), mass.sum() ** 2 / (12 * (mass ** 2).sum())))


def _law(rng, seeds: int, e: float, entries: bool, scale: float):
    """Per depth L of `DEPTHS`, each seed's mean square of a row at L^e: with ``entries``, of one Gaussian scalar per
    block over its L blocks (its pooled copies vary along the axis); with ``scale``, times a seed's own lognormal scale
    shared across the depths (log-sd ``scale`` on the mean square) and a per-depth lognormal noise (log-sd 0.3)."""
    shared = np.exp(scale * rng.standard_normal(seeds))
    return [shared * L ** (2 * e) * (((rng.standard_normal((seeds, L))) ** 2).mean(axis=1) if entries else
                                     np.exp(0.3 * rng.standard_normal(seeds))) for L in DEPTHS]


def _read(law, varying: bool, runs: int, e: float = -2.0, allowance: float = 0.0, levels=(ERROR_RATE,)):
    """The slopes `fit` reads on ``runs`` draws of ``law`` at 48 seeds and, per level of ``levels``, the rate the gate at
    ``allowance`` fails them against the exponent -2."""
    rng, x = np.random.default_rng(0), np.log(np.array(DEPTHS, dtype=float))
    slopes, fails = [], np.zeros(len(levels))
    for _ in range(runs):
        f = fit(x, law(rng, 48, e), 2, varying=varying)
        slopes.append(f.slope)
        check = Check("param", "g", -2.0, f.slope, f.se, 48, share=f.share)
        fails += [check.failure(allowance, level) is not None for level in levels]
    return slopes, fails / runs


DEPTHS, RUNS = (2, 4, 8), 20000
SPLIT = ERROR_RATE / 50         # the gate's split level at 50 tests, as low as RUNS resolves (20 expected fails)


def _band(level: float) -> float:
    return 3.5 * math.sqrt(level * (1 - level) / RUNS)     # 3.5 binomial sd at RUNS


@pytest.mark.parametrize("entries, scale, varying", [(True, 0.0, True), (False, 1.0, False)],
                         ids=["few entries, pooled copies varying", "shared seed scale, copies fixed"])
def test_each_reading_is_centred_at_its_level_in_its_regime(entries, scale, varying):
    """`seed_slopes`' rule on its two laws (48 seeds, depths 2-8): a row whose pooled copies vary along the axis (one
    Gaussian scalar per block, a gate's gradient) through the seeds' mean square; a row with a seed scale shared across
    the depths (lognormal, log-sd 1 on the mean square) through the paired per-seed slope, which cancels it. Each is
    centred on the exponent (`bands.mean`) and fails the gate at no allowance at ERROR_RATE and at
    the split level `SPLIT`; a law one power off fails the gate at SMALL_SIZES in every run."""
    slopes, rates = _read(lambda rng, n, e: _law(rng, n, e, entries, scale), varying, RUNS, levels=(ERROR_RATE, SPLIT))
    assert abs(np.mean(slopes) + 2.0) < bands.mean(slopes, 3), np.mean(slopes)
    assert all(abs(rate - level) < _band(level) for rate, level in zip(rates, (ERROR_RATE, SPLIT))), rates
    off_by_one = _read(lambda rng, n, e: _law(rng, n, e, entries, scale), varying, 200, -1.0, SMALL_SIZES)[1]
    assert off_by_one.tolist() == [1.0]


@pytest.mark.slow
def test_the_pooled_reading_s_tails_run_above_the_level_under_a_shared_seed_scale():
    """Why a pooled row is marked (`Check.pooled`, `POOLED_TAILS`): pooled copies varying along the axis and a seed
    scale shared across the depths (log-sd 1, the 99th percentile of real rows), 48 seeds, 200000 runs. At 1e-3 the
    pooled reading fails above the level by more than 3.5 binomial sd (measured 1.6x; 1.7x at the split level 1.25e-4,
    which 200000 runs resolve to about 1.1 sd, so it is reported, not asserted)."""
    runs, level = 200000, 1e-3
    (rate,) = _read(lambda rng, n, e: _law(rng, n, e, True, 1.0), True, runs, levels=(level,))[1]
    assert rate > level + 3.5 * math.sqrt(level / runs), rate / level


def test_the_pooled_leave_one_out_keeps_a_tiny_seed():
    """The jackknife's leave-one-out mean of (1.0, 1e-20) leaving 1.0 out is 1e-20, not a cancellation's zero: the
    pseudo-values match an exact (`math.fsum`) leave-one-out and are finite."""
    x, squares = np.log([1.0, 2.0]), np.array([[1.0, 1e-20], [2.0, 3e-20]])
    w = (x - x.mean()) / ((x - x.mean()) ** 2).sum()
    left = np.array([[math.fsum(np.delete(row, j)) for j in range(2)] for row in squares])
    expected = 2 * (w @ np.log(squares.mean(axis=1))) / 2 - (w @ np.log(left)) / 2
    slopes = seed_slopes(x, squares, 2, varying=True)
    assert np.isfinite(slopes).all() and slopes == pytest.approx(expected, rel=1e-12), slopes


def test_the_paired_slope_leaves_its_regime_when_pooled_copies_vary():
    """Where a row's pooled copies vary along the axis the paired per-seed slope is biased by half the slope over log L
    of E log(chi2_L / L) = psi(L/2) - log(L/2), so it fails the gate far above ERROR_RATE (why such rows take the seeds'
    mean square)."""
    x = np.log(np.array(DEPTHS, dtype=float))
    bias = np.polyfit(x, [special.digamma(L / 2) - math.log(L / 2) for L in DEPTHS], 1)[0] / 2
    slopes, (rate,) = _read(lambda rng, n, e: _law(rng, n, e, True, 0.0), False, 2000)
    assert abs(np.mean(slopes) + 2.0 - bias) < bands.mean(slopes) and rate > 0.5, (bias, rate)


def test_se_is_not_estimable_from_one_seed():
    assert math.isnan(fit(X, [[1.0], [2.0], [4.0]], 1, varying=False).se)
    assert "se nan" in str(Check("forward", "w", 0.0, 0.1, math.nan))
    assert "se 0.250" in str(Check("forward", "w", 0.0, 0.1, 0.25))


def _assert_se(checks, seeds, deterministic=()):
    """``deterministic``: checks whose value is the same for every seed (the summed loss's gradient is 1), whose
    spread, hence SE, is exactly 0."""
    checks = [c for c in checks if isinstance(c, Check)]     # a deterministic `Finding` has no SE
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
    derivation = derive_for(traced.graph, ADAM)
    result = module_conformance(BiaslessMLP, EXAMPLE, traced, derivation, parameterize(derivation, ADAM), ADAM,
                                seeds=seeds)
    for checks in result.values():
        _assert_se(checks, seeds, deterministic={("grad", "down.weight")})
