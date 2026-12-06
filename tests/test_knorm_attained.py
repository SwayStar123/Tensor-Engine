"""The q/k-norm gains' stated broadcast gradient mean is attained at finite width under SGD (findings 2026-11-07): after
one step the coherent part over heads of the k-norm gain's gradient keeps the derived order, the incoherent part
(the mean-zero reading's order) falls, and at init there is no coherent part."""
import math

import numpy as np
import pytest
import torch
from scipy import stats

from experiments._context import default_dtype
from experiments.damping_regime import TF, data
from experiments.tied_knorm import CASES, parts, trained
from tensor_engine import SGD, derive_for, parameterize
from tensor_engine.bounds import LOWER, Bound
from tensor_engine.model_zoo.models import deep_transformer
from tensor_engine.onset import common_parts, orders
from tensor_engine.exponents import AxisRatios
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.validate import ERROR_RATE, SMALL_SIZES, Check, fired, gate

RATIOS = (16, 64)
SEEDS = 24      # the power rule (`validate.gate`) needs 21 at the measured spread
DEPTH = 2
GAIN = "k_norm"


def measured(steps: int) -> np.ndarray:
    """(ratio, seed, layer, coherent / incoherent) parts of the gain's squared gradient after ``steps`` SGD steps."""
    g = deep_transformer(**CASES["untied"])
    d = derive_for(g, SGD)
    rules = parameterize(d, SGD)
    tokens, targets = data(TF["vocab"], 2, TF["ctx"])
    out = []
    with torch.random.fork_rng(), default_dtype(torch.float64):
        for r in RATIOS:
            runs = []
            for seed in range(SEEDS):
                torch.manual_seed(seed)
                shape = Shape(TF, AxisRatios({"width": r}), {"stream": DEPTH})
                runs.append(parts(trained(GraphModel(g, d, rules, shape), SGD, tokens, targets, steps), tokens,
                                  targets, GAIN)[0])
            out.append(runs)
    return np.array(out)


def slope_checks(values: np.ndarray, part: int, engine: float, what: str, attained: bool) -> list[Check]:
    """Per layer, the log-log slope of the seed mean of one part over ``RATIOS`` (delta-method standard error) against
    ``engine``; ``attained``: gated from below only (the engine's gradient order is a stated upper bound, its
    attainment tested), else two-sided."""
    x = np.log(np.array(RATIOS, dtype=float))
    w = (x - x.mean()) / ((x - x.mean()) ** 2).sum()
    checks = []
    for layer in range(values.shape[2]):
        v = values[:, :, layer, part]
        mean, se = v.mean(1), v.std(1, ddof=1) / math.sqrt(SEEDS)
        assert (mean > 0).all(), (layer, what, mean)       # a log-log slope needs positive means
        slope = float((w * np.log(mean)).sum())
        checks.append(Check("grad", f"{GAIN}@{layer} {what}", engine, slope,
                            float(np.sqrt(((w * se / mean) ** 2).sum())), SEEDS,
                            bound=Bound(LOWER, "a stated upper bound, its attainment tested") if attained else None))
    return checks


@pytest.mark.slow
def test_the_k_norm_gains_common_part_is_attained_after_one_sgd_step():
    """The coherent part's slope is twice the gain gradient's derived order after one step (`onset.orders`, the gradient
    at theta_1), told positive at every width; the incoherent part, at twice the mean-zero reading's order, fails the
    same gate (power), and at init the coherent part is not told from zero at any width."""
    d = derive_for(deep_transformer(**CASES["untied"]), SGD)
    (part,) = [p for p in common_parts(d) if GAIN in p.params]
    with_mean = 2 * float(orders(d, SGD, True).at("grad", GAIN, 2).gradient.get("width"))
    without = 2 * float(orders(d, SGD, True, reading=part.without).at("grad", GAIN, 2).gradient.get("width"))
    assert without < with_mean - 2 * SMALL_SIZES

    after = measured(1)
    coherent = after[..., 0]
    positive = float(stats.t.ppf(1 - ERROR_RATE / (coherent.size // SEEDS), SEEDS - 1))     # Bonferroni, one-sided
    z = coherent.mean(1) / (coherent.std(1, ddof=1) / math.sqrt(SEEDS))
    assert (z > positive).all(), z
    assert gate(slope_checks(after, 0, with_mean, "coherent", True), SMALL_SIZES) == ([], [])
    incoherent = slope_checks(after, 1, with_mean, "incoherent", True)
    assert len(fired(incoherent, SMALL_SIZES)) == len(incoherent)
    assert gate(slope_checks(after, 1, without, "incoherent", False), SMALL_SIZES) == ([], [])

    init = measured(0)[..., 0]
    z0 = init.mean(1) / (init.std(1, ddof=1) / math.sqrt(SEEDS))
    assert (z0 < positive).all(), z0
