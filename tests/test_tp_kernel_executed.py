"""`tp.kernel`'s exact first-order gain a against the executed first step (`kappa.executed`: `GraphModel` +
`EngineOptimizer`, float64) at finite width, for the cases of `test_tp_kernel`.

The check is fit-free and has the finite-width term's rate from theory. At init the first-order gain of one draw
fluctuates at O(1/sqrt n) around its limit with mean zero, so its seed average has bias c/n (the first correction to a
limit of a smooth functional of the width-n Gaussian fields is the second order, 1/n). The executed a at widths N and
4N therefore extrapolates by (4 a(4N) - a(N)) / 3, whose bias is O(1/n^2): that value against the exact a is the main
assertion. The rate is asserted too, jointly with the exact a: d(4N) = a(4N) - exact against d(N) / 4 (an error delta
in the exact a shifts d(4N) - d(N) / 4 by -3 delta / 4).

Both use the executed a over blocks of `BLOCK` seeds, each paired with the exact a's mean over the same seeds (the same
step and held-out batches: `kernel.first_order_gains` replicas and `kappa.executed` seeds draw them alike), because the
batch scatter of a, which dominates an unpaired standard error, is then common to both. The standard error of the
paired quantity is over the blocks, z the Student-t quantile at `kappa.TAIL` for its degrees of freedom, and the exact
a's own error bound is added to the band."""
import math
from functools import lru_cache

import numpy as np
import pytest
from scipy import stats

from tensor_engine.tp import kappa
from tensor_engine.tp.kernel import ExactGain, first_order_gains

from .test_tp_kappa import MLP_BASE, PROBE, _model
from .test_tp_kernel import CASES

WIDTH = 256         # the smaller executed width; 4 WIDTH the larger
SEEDS, BLOCK = 64, 4
BLOCKS = SEEDS // BLOCK
Z = float(stats.t.ppf(1 - kappa.TAIL, BLOCKS - 1))


def _executed_blocks(build, optimizer, group: str, width: int) -> np.ndarray:
    """`kappa.executed`'s a per block of BLOCK consecutive seeds, at ``width`` for the growing dimensions."""
    model = _model(build(), optimizer, MLP_BASE, width / MLP_BASE["hidden"])
    return np.array([kappa.executed(model, optimizer, group, **PROBE, seeds=range(i, i + BLOCK)).a
                     for i in range(0, SEEDS, BLOCK)])


@lru_cache(maxsize=None)
def _case(name: str) -> tuple:
    build, optimizer = CASES[name]
    exact = first_order_gains(_model(build(), optimizer, MLP_BASE), optimizer, **PROBE, replicas=SEEDS)
    out = {}
    for h, found in exact.items():
        assert isinstance(found, ExactGain), (h, found)
        blocks = np.array(found.per_replica).reshape(BLOCKS, BLOCK).mean(axis=1)
        out[h] = (found, _executed_blocks(build, optimizer, h, WIDTH) - blocks,
                  _executed_blocks(build, optimizer, h, 4 * WIDTH) - blocks)
    return out


def _miss(d: np.ndarray, allowance: float = 0.0) -> float:
    """How far the mean of the per-block differences ``d`` lies beyond Z standard errors plus ``allowance`` (> 0:
    outside)."""
    return abs(d.mean()) - Z * d.std(ddof=1) / math.sqrt(len(d)) - allowance


def _extrapolated(small: np.ndarray, large: np.ndarray) -> np.ndarray:
    """The 1/n extrapolation of per-block differences at N and 4N."""
    return (4 * large - small) / 3


CASE_PARAMS = [pytest.param(n, marks=pytest.mark.slow) if n == "normed-sgd" else n for n in CASES]


@pytest.mark.parametrize("name", CASE_PARAMS)
def test_the_exact_gain_is_the_width_limit_of_the_executed_first_step(name):
    """The 1/n-extrapolated executed a of every group is within Z standard errors (paired over blocks) plus the exact
    a's error bound of the exact a."""
    for h, (found, small, large) in _case(name).items():
        assert _miss(_extrapolated(small, large), found.error) <= 0, (h, found.a, _extrapolated(small, large).mean())


@pytest.mark.parametrize("name", CASE_PARAMS)
def test_the_finite_width_term_decays_as_one_over_n(name):
    """d(4N) = d(N) / 4 within Z standard errors plus 3/4 of the exact a's error bound: the rate the extrapolation
    assumes (a 1/sqrt n term would leave d(4N) = d(N) / 2), not independent of the exact a (its error delta shifts
    d(4N) - d(N) / 4 by -3 delta / 4)."""
    for h, (found, small, large) in _case(name).items():
        assert _miss(large - small / 4, 0.75 * found.error) <= 0, (h, small.mean(), large.mean())


@pytest.mark.parametrize("name", CASE_PARAMS)
def test_the_extrapolated_check_fires_on_a_wrong_exact_gain(name):
    """A twenty percent lr error (a is linear in the lr: SGD's step and Adam's first step are) or another group's exact
    a falls outside the extrapolated band, and the real value is inside it."""
    cases = _case(name)
    for h, (found, small, large) in cases.items():
        real = _extrapolated(small, large)
        assert _miss(real, found.error) <= 0, h
        assert _miss(real - 0.2 * found.a, found.error) > 0, (h, "20% lr error")
        for other, (wrong, *_) in cases.items():
            if abs(wrong.a - found.a) > 0.2 * found.a:
                assert _miss(real + found.a - wrong.a, wrong.error) > 0, (h, other)
