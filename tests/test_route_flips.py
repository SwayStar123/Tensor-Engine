"""Selection flips in top-k routing (`experiments/route_flips.py`, through the public API) against the engine's
derivation and p22 (unverified): a step's routed change is H (selection held) + J (flips), with the flip fraction
p ~ r / G (beta = 1, Gaussian logits) and ||J|| ~ sqrt(p) x contrast.

Expected exponents come from the derivation (`derive_for` along width, `route_flips.scheduled` along tokens under the
engine's batch / duration schedule); a slope passes when its 95% seed interval (the null at the operating point) widened
by the finite-size allowance `validate.SMALL_SIZES` holds the prediction and, where a competing prediction exists, the
whole interval lies on the prediction's side of their midpoint."""
from __future__ import annotations

import functools

import numpy as np
import pytest

from experiments import route_flips
from tensor_engine.onset import invariant_params
from tensor_engine.validate import SMALL_SIZES

pytestmark = pytest.mark.slow

SEEDS = 5
# fixed a priori: the reading p ~ r / G counts the positions whose margin is within the step (Lemma 3: 2 r); it is
# linear while 2 r is a small part of the margin's scale, 2 r / G <= 1/4
RATIO_BOUND = 1 / 8
ROUTER = "router.weight"                # the router's use: its output is the logits


@functools.cache
def duration():
    """(the engine's forward and change exponents along tokens, its held reading's, the table and its token ratios) on
    the ratios whose measured r / G (seed mean) is at most RATIO_BOUND."""
    full, held, table = route_flips.duration_case(SEEDS)
    kept = (table["score_step"] / table["gap"]).mean(0) <= RATIO_BOUND
    assert kept.sum() >= 3, (table["score_step"] / table["gap"]).mean(0)
    return full, held, {f: v[:, kept] for f, v in table.items()}, tuple(np.asarray(route_flips.TOKEN_RATIOS)[kept])


@functools.cache
def width(top: int):
    return route_flips.width_case(SEEDS, top=top)


def _along(m, axis: str) -> float:
    return float(m.get(axis))


def _check(sizes, values, expected: float, competitor: float | None = None):
    mean, low, high = route_flips.slope(sizes, values)
    where = f"slope {mean:+.3f} [{low:+.3f}, {high:+.3f}], expected {expected:+.3f}"
    assert low - SMALL_SIZES <= expected <= high + SMALL_SIZES, where
    if competitor is not None:
        middle = (expected + competitor) / 2
        assert (high < middle) if expected < competitor else (low > middle), f"{where}, competitor {competitor:+.3f}"


def _duration_exponents():
    """(r, G, the routed change, its held reading) along tokens, as the engine derives them."""
    (forward, delta), (_, held), _, _ = duration()
    return (_along(delta[ROUTER], "tokens"), _along(forward[ROUTER], "tokens"), _along(delta["route"], "tokens"),
            _along(held["route"], "tokens"))


def test_the_schedule_shrinks_the_score_step_over_a_fixed_gap():
    r, gap, _, _ = _duration_exponents()
    assert r < gap == 0
    _, _, table, ratios = duration()
    _check(ratios, table["score_step"], r)
    _check(ratios, table["gap"], gap)


def test_the_held_part_is_linear_in_the_step():
    """H, the change at the selection held, follows the engine's held reading (`Assumptions.held_selection`: the
    routed sum times the step over the margin, claims.ROUTE_WEIGHT_CHANGE), below its change, which the flips set."""
    r, gap, routed, held = _duration_exponents()
    assert held == _along(duration()[0][0]["route"], "tokens") + r - gap
    _, _, table, ratios = duration()
    _check(ratios, table["held"], held, competitor=routed)


def test_flips_follow_p22_along_duration():
    r, gap, routed, held = _duration_exponents()
    _, _, table, ratios = duration()
    _check(ratios, table["flip_fraction"], r - gap)
    _check(ratios, table["flips"], (r - gap) / 2, competitor=held)


def test_routed_change_follows_the_engine_along_duration():
    """The flips' part J (claims.ROUTE_FLIP) dominates the held one along a vanishing step over a fixed margin: the
    routed change reads half the step's exponent, not the held reading's (the step's)."""
    r, gap, routed, held = _duration_exponents()
    assert routed == (r - gap) / 2 and held == r - gap
    _, _, table, ratios = duration()
    _check(ratios, table["delta"], routed, competitor=held)


def test_width_rules_set_the_gap_the_step_and_the_routed_change():
    """The engine's router (init n^-1, a Theta(1) logit step): G ~ n^-1/2 against a Theta(1) step, so p grows toward
    saturation (between 0 and the exponent of r / G, p22) instead of vanishing, and the routed change keeps the
    engine's exponent."""
    derivation, table = width(2)
    r, gap = _along(derivation.delta[ROUTER], "width"), _along(derivation.forward[ROUTER], "width")
    _check(route_flips.WIDTHS, table["gap"], gap)
    _check(route_flips.WIDTHS, table["score_step"], r)
    _check(route_flips.WIDTHS, table["delta"], _along(derivation.delta["route"], "width"))
    mean, low, high = route_flips.slope(route_flips.WIDTHS, table["flip_fraction"])
    assert low <= r - gap and high >= 0 and 0 <= mean <= r - gap, (mean, low, high)


@pytest.mark.parametrize("case", ["duration", "width"])
def test_flip_fraction_is_linear_in_the_step_over_the_gap(case):
    """p ~ (r / G)^beta with beta = 1 for Gaussian logits (p22): the slope of p against that of r / G, per seed,
    nearer 1 than the alternatives 1/2 and 2 (inside their midpoints) at every seed."""
    if case == "duration":
        _, _, table, sizes = duration()
    else:
        sizes, table = route_flips.WIDTHS, width(2)[1]
    ratio = table["score_step"] / table["gap"]
    x = np.log(np.asarray(sizes, float))
    beta = [np.polyfit(x, np.log(p), 1)[0] / np.polyfit(x, np.log(q), 1)[0]
            for p, q in zip(table["flip_fraction"], ratio)]
    assert 0.75 < min(beta) and max(beta) < 1.5, beta


def test_normalised_top1_router_is_loss_invariant_with_zero_gradient():
    traced, derivation, _ = route_flips.traced_rules(1)
    assert ROUTER in invariant_params(traced.graph) and ROUTER not in invariant_params(traced.graph, finite=True)
    # the derivation still sizes its lr, and says so
    assert any("identically zero" in issue for issue in derivation.issues), derivation.issues
    gradients = route_flips.router_gradients()
    assert gradients[2] > 1e-6 and gradients[1] < 1e-12 * gradients[2], gradients


@pytest.mark.xfail(strict=True, reason="the derivation steps a loss-invariant router (onset.invariant_params): its own "
                   "update gives the logits a Theta(1) change, while executed its gradient is 0 and the logits move "
                   "only through the input (the init's CLT action, n^-1/2). Fixed when the derivation gives an "
                   "invariant parameter no own change")
def test_top1_router_logits_change_as_derived():
    derivation, table = width(1)
    router = next(op for op in derivation.graph.ops if op.param is not None and op.param.name == ROUTER)
    source = router.inputs[0].name
    through_input = _along(derivation.forward[ROUTER] + derivation.delta[source] - derivation.forward[source], "width")
    _check(route_flips.WIDTHS, table["score_step"], _along(derivation.delta[ROUTER], "width"), competitor=through_input)


def test_top1_routed_change_keeps_the_engines_exponent():
    derivation, table = width(1)
    _check(route_flips.WIDTHS, table["delta"], _along(derivation.delta["route"], "width"))
