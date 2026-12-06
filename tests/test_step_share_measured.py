"""`Rule.step_share` (`decay_reading.step_shares`) against the shipped executor: one Adam step of `EngineOptimizer` on
`GraphModel`'s param groups at a fixed batch, then each use's own change (its op re-run on the step's recorded inputs
with the stepped weight) over the larger of its output's size before and the change. The derived share reads the
change over the parameter's own init contribution (`decay_reading.own_init`); the two coincide where that
contribution is the use's whole forward, asserted for every measured use (`led`). A copy's share is its use's, the
group's the mean over its copies, a parameter's the least over its uses, as `step_shares` takes them. Stepping every
group at once measures each one's own change exactly, since the re-run holds the use's inputs at the pre-step values.
The log-log slope of the measured share along the axis is compared with the derived exponent along it."""
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, Mono, derive_for, parameterize
from tensor_engine.decay_reading import own_init
from tensor_engine.model_zoo import models as M
from tensor_engine.solve import _EvalContext
from tensor_engine.exponents import AxisRatios
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.validate import _inputs
from tests.derivation_grid import BASE, BASE_BUILDS, GRAPHS
from tests.known_misses import listed

SEEDS = 8
BLOCKS = (8, 16, 32, 64, 128)
BATCH, SEQ = 4, 16
BASE_LR, BASE_EPS = 1e-2, 1e-8
# The band on a group's seed-mean slope: BAND_SIGMAS standard errors, where the standard deviation is the largest
# seed-to-seed spread of the slope among groups whose derived share along depth is 1 (the null: true exponent 0), so
# it is the measured noise of this very statistic. The L^-1/2 groups must lie further than the band from slope 0
# (`test_the_band_separates_the_derived_exponents`), so it can fire.
BAND_SIGMAS = 4


def shares(graph, base, base_depth, axes, ratios, seeds=SEEDS):
    """{parameter: array[seed, ratio]} of the measured step share; parameters with no use that carries a change are
    absent."""
    d = derive_for(graph, ADAM)
    # a routed eps's selection tail is not what a step share reads: on a graph recording no positions per step it is
    # unlocated (`route.SelectionTail`) and refuses any move of N, granularity's included
    rules = {name: replace(rule, past_crossover=tuple(p for p in rule.past_crossover if p.tail is None))
             for name, rule in parameterize(d, ADAM).items()}
    out = {}
    for j, ratio in enumerate(ratios):
        for seed in range(seeds):
            torch.manual_seed(seed)
            shape = Shape(base, AxisRatios({a: float(ratio) for a in axes}), base_depth)
            model = GraphModel(graph, d, rules, shape).double()
            inputs = {k: v.double() if v.is_floating_point() else v
                      for k, v in _inputs(graph, shape, BATCH, SEQ).items()}
            opt = EngineOptimizer(param_groups(model, BASE_LR, BASE_EPS, optimizer=ADAM, base_betas=(0.9, 0.99)))
            model.tape = []
            logits, _ = model(None, inputs=inputs)
            targets = torch.randint(0, logits[0].shape[-1], logits[0].shape[:-1])
            opt.zero_grad()
            loss_fn(logits, targets).backward()
            tape, model.tape = model.tape, None
            opt.step()
            uses = {}
            with torch.no_grad():
                for op, layer, xs, y in tape:
                    if op.param is None:
                        continue
                    change = (model.execute(op, xs, layer) - y).pow(2).mean().sqrt().item()
                    forward = y.pow(2).mean().sqrt().item()
                    uses.setdefault((op.param.name, op.output.name), []).append(change / max(forward, change))
            for name in {n for n, _ in uses}:
                least = min(np.mean(v) for (n, _), v in uses.items() if n == name)
                out.setdefault(name, np.zeros((seeds, len(ratios))))[seed, j] = least
    return d, rules, out


def led(d) -> dict[str, bool]:
    """By use output, whether its parameter's own init contribution is its whole forward (the measured denominator); a
    zero-init parameter's uses are not keyed (its share is ONE by definition, its stored weight being its steps)."""
    ctx = _EvalContext(d.graph, d.assumptions, d.evaluated_factors)
    return {op.output.name: own_init(op, d, ctx) == d.forward[op.output.name] for op in d.graph.ops
            if op.param is not None and op.param.name in d.params and d.params[op.param.name].sigma is not None}


def slopes(measured, ratios):
    """The log-log slope of each seed's share along ``ratios``."""
    x = np.log(np.asarray(ratios, float))
    return {name: np.array([np.polyfit(x, np.log(row), 1)[0] for row in v]) for name, v in measured.items()}


def derived_exponent(rule, axes=("depth",)):
    """The share's exponent along the ray of ``axes`` scaled together."""
    return float(rule.step_share.at({a: Fraction(1) for a in axes}))


@pytest.fixture(scope="module")
def deep():
    """The alpha = 1/2 transformer along depth: derivation, rules, measured shares and their slopes."""
    graph = M.deep_transformer(branch_scale=Mono.of(depth="-1/2"))
    d, rules, measured = shares(graph, BASE, {"stream": BLOCKS[0]}, ("depth",), [b / BLOCKS[0] for b in BLOCKS])
    return d, rules, measured, slopes(measured, BLOCKS)


def test_unmeasurable_parameters_are_the_listed_ones(deep):
    """A parameter with a derived share is skipped only for a stated reason: a zero init (share ONE by definition, its
    stored weight is its steps), or no use carrying its change. Here neither occurs."""
    d, rules, measured, _ = deep
    skipped = {name for name, r in rules.items() if r.step_share is not None and name not in measured}
    zero_init = {name for name, r in d.params.items() if r.mu is not None and r.sigma is None}
    reasons = {name: "zero init" if name in zero_init else "no use carries its change" for name in skipped}
    assert reasons == {}, reasons
    assert zero_init == set()


def band(sl, rules, axes=("depth",)):
    """The calibrated band (`BAND_SIGMAS`) from the share-1 groups' slope spread over seeds."""
    spread = max(sl[n].std(ddof=1) for n, r in rules.items() if n in sl and derived_exponent(r, axes) == 0)
    assert spread > 0
    return BAND_SIGMAS * spread / np.sqrt(SEEDS)


def test_measured_slopes_along_depth_are_the_derived_exponents(deep):
    """Each group's mean slope of the measured share along depth (blocks 8 .. 128) is within the calibrated band of
    the derived `step_share` exponent."""
    d, rules, _, sl = deep
    assert all(led(d).values()), led(d)
    b = band(sl, rules)
    misses = {n: (sl[n].mean(), derived_exponent(r)) for n, r in rules.items()
              if n in sl and abs(sl[n].mean() - derived_exponent(r)) > b}
    assert not misses, (b, misses)


def test_the_band_separates_the_derived_exponents(deep):
    """The test can fire: every group whose derived share falls as L^-1/2 measures further than the band from slope 0
    (what a share of 1 would give) and the share-1 groups further than the band from -1/2."""
    _, rules, _, sl = deep
    b = band(sl, rules)
    falling = [n for n, r in rules.items() if n in sl and derived_exponent(r) == -0.5]
    assert {"W_v", "W_o", "W_up", "W_down", "ln_attn"} <= set(falling)
    for n in falling:
        assert abs(sl[n].mean() - 0) > b, (n, sl[n].mean(), b)
    for n, r in rules.items():
        if n in sl and derived_exponent(r) == 0:
            assert abs(sl[n].mean() + 0.5) > b, (n, sl[n].mean(), b)


GRANULARITY = (1, 2, 4)
STEP_SHARE_MISSES = listed("step share")


def test_moe_expert_down_share_along_granularity():
    """The MoE block's W_down share along granularity (derived min(1, granularity^-1/2 n^1/2): -1/2), band calibrated on
    its share-1 groups' slope spread as above. A slope outside the band is a failure unless listed
    (`tests/known_misses.py`), and a listed miss that is now inside the band fails."""
    base, base_depth = BASE_BUILDS["moe"]
    d, rules, measured = shares(GRAPHS["moe"](), base, base_depth, ("granularity",), GRANULARITY)
    assert all(led(d).values()), led(d)
    sl = slopes(measured, GRANULARITY)
    b = band(sl, rules, ("granularity",))
    derived = derived_exponent(rules["W_down"], ("granularity",))
    assert derived == -0.5
    missed = abs(sl["W_down"].mean() - derived) > b
    key = ("moe", "W_down", "granularity")
    assert missed == (key in STEP_SHARE_MISSES), (sl["W_down"].mean(), derived, b, key in STEP_SHARE_MISSES)
    others = {n: sl[n].mean() for n, r in rules.items() if n in sl and n != "W_down"
              and abs(sl[n].mean() - derived_exponent(r, ("granularity",))) > b}
    assert not others, (b, others)
