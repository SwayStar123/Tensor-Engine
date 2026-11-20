"""Selection flips in top-k routing (`experiments/route_flips.py`, through the public API) against the engine's
derivation and p22 (unverified): a step's routed change is H (selection held) + J (flips), with the flip fraction
p ~ (r / G)^beta and ||J|| ~ sqrt(p) x contrast.

Expected exponents come from the derivation (`derive_for` along width, `route_flips.scheduled` along tokens under the
engine's batch / duration schedule; beta read from its routed change). A check takes one slope per seed of SEEDS and
passes when their mean lies in the expected exponent's Student-t band at 99.7% (`slope_null.Mean`). Calibration, by
the test itself: the band's false-positive rate on the null where the derived law holds exactly, built from HELD_OUT
seeds (never checked): their slopes' deviations from their mean, drawn len(SEEDS) at a time with random signs
(symmetric noise) and placed on the expected exponent, at most FPR over DRAWS draws. Each competing prediction is
rejected by SEEDS with power >= POWER (`Mean.rejects`), and planted as a defect in the held-out measurement (values x
size^(competitor - expected)) is rejected in at least POWER of the draws.

Finite size: along tokens the fit window is fixed a priori (RATIO_BOUND). Inside it a quantity's slope is fitted with
the law's first relative correction, one factor of the step over the margin (its exponent derived), where the held-out
seeds resolve that correction (its coefficient's band excludes 0), and without it where they do not (`_slopes`)."""
from __future__ import annotations

import functools

import numpy as np
import pytest

from experiments import route_flips
from experiments.route_flips import ROUTER, step_over_margin
from tensor_engine.assumptions import LOSS_INVARIANT_PARAMETER
from tensor_engine.onset import invariant_params
from tests.known_misses import listed
from tests.slope_null import POWER, Mean, expected_miss

pytestmark = pytest.mark.slow

SEEDS, HELD_OUT = range(6), range(6, 16)
DRAWS = 2000
FPR = 0.01      # the most the band may reject of the held-out null (its nominal rate: 0.3%)
# fixed a priori: the reading p ~ r / G counts the positions whose margin is within the step (Lemma 3: 2 r); it is
# linear while 2 r is a small part of the margin's scale, 2 r / G <= 1/4
RATIO_BOUND = 1 / 8
# the top-2 router's misses along width at CPU widths (tests/known_misses.py)
WIDTH_MISSES = listed("route flips width")


@functools.cache
def duration():
    """(the engine's forward and change exponents along tokens, its held reading's, the unscheduled rule's change, the
    checked and held-out tables, their token ratios) on the ratios whose measured r / G (checked seeds' mean) is at
    most RATIO_BOUND."""
    full, held, table = route_flips.duration_case(SEEDS)
    kept = (table["score_step"] / table["gap"]).mean(0) <= RATIO_BOUND
    assert kept.sum() >= 4, (table["score_step"] / table["gap"]).mean(0)
    ratios = tuple(np.asarray(route_flips.TOKEN_RATIOS)[kept])
    _, _, held_out = route_flips.duration_case(HELD_OUT, ratios)
    _, derivation, rules = route_flips.traced_rules(pinned=True)
    unscheduled = route_flips.scheduled(derivation, rules)[1]
    return full, held, unscheduled, {f: v[:, kept] for f, v in table.items()}, held_out, ratios


@functools.cache
def width(top: int):
    """(derivation, checked table, held-out table)."""
    derivation, table = route_flips.width_case(SEEDS, top=top)
    return derivation, table, route_flips.width_case(HELD_OUT, top=top)[1]


def _along(m, axis: str) -> float:
    return float(m.get(axis))


def _draws(slopes, centre: float) -> list[Mean]:
    """DRAWS means of len(SEEDS) of ``slopes``' deviations from their mean, with random signs, placed on ``centre``."""
    rng = np.random.default_rng(0)
    deviations = slopes - slopes.mean()
    return [Mean.of(centre + rng.choice([-1, 1], len(SEEDS)) * rng.choice(deviations, len(SEEDS), replace=False))
            for _ in range(DRAWS)]


def _slopes(sizes, values, held_out, correction: float | None = None):
    """(checked, held-out) per-seed slopes, fitted with the ``correction`` term where the held-out seeds resolve it."""
    if correction is not None and Mean.of(route_flips.fit(sizes, held_out, correction)[2]).within(0):
        correction = None
    return route_flips.fit(sizes, values, correction)[1], route_flips.fit(sizes, held_out, correction)[1]


class OffBand(AssertionError):
    """The checked seeds' mean slope outside the expected exponent's band, the band calibrated."""


def _check(sizes, values, held_out, expected: float, competitors=(), correction: float | None = None):
    """The calibrated check (module docstring); ``competitors``: the exponents competing predictions give."""
    sizes = np.asarray(sizes, float)
    checked, held = _slopes(sizes, values, held_out, correction)
    measured = Mean.of(checked)
    where = f"slope {measured.value:+.4f} (band {measured.band:.4f}), expected {expected:+.4f}"
    fpr = np.mean([not d.within(expected) for d in _draws(held, expected)])
    assert fpr <= FPR, f"{where}: false-positive rate {fpr:.4f} on the held-out null"
    if not measured.within(expected):
        raise OffBand(where)
    for competitor in competitors:
        assert measured.rejects(competitor, at=expected), f"{where}, competitor {competitor:+.4f}"
        planted = _slopes(sizes, values, held_out * sizes ** (competitor - expected), correction)[1]
        power = np.mean([not d.within(expected) for d in _draws(planted, planted.mean())])
        assert power >= POWER, f"{where}: planted competitor {competitor:+.4f} rejected in {power:.3f} of the draws"


def _duration_exponents():
    """(r, G, the routed change, its held reading, the routed output's scale, beta) along tokens, as the engine derives
    them; beta from the routed change (J ~ sqrt(p) x the outputs' scale, p ~ (r / G)^beta)."""
    (forward, delta), (_, held), _, _, _, _ = duration()
    r, gap, routed = (_along(m, "tokens") for m in (delta[ROUTER], forward[ROUTER], delta["route"]))
    scale = _along(forward["route"], "tokens")
    return r, gap, routed, _along(held["route"], "tokens"), scale, 2 * (routed - scale) / (r - gap)


def _duration_check(field: str, expected: float, competitors=()):
    (forward, delta), _, _, table, held_out, ratios = duration()
    _check(ratios, table[field], held_out[field], expected, competitors, step_over_margin(forward, delta, "tokens"))


def test_the_schedule_shrinks_the_score_step_over_a_fixed_gap():
    """r follows the scheduled lr (against the unscheduled rule's step); the gap stays (no competing prediction: a
    calibrated check without a detector)."""
    r, gap, _, _, _, _ = _duration_exponents()
    assert r < gap == 0
    unscheduled = _along(duration()[2][ROUTER], "tokens")
    assert unscheduled != r
    _duration_check("score_step", r, [unscheduled])
    _duration_check("gap", gap)


def test_the_held_part_is_linear_in_the_step():
    """H, the change at the selection held, follows the engine's held reading (`Assumptions.held_selection`: the
    routed sum times the step over the margin, claims.ROUTE_WEIGHT_CHANGE), below its change, which the flips set."""
    r, gap, routed, held, scale, _ = _duration_exponents()
    assert held == scale + r - gap != routed
    _duration_check("held", held, [routed])


def test_flips_follow_p22_along_duration():
    """p ~ (r / G)^beta against the wrong margin exponents beta / 2 and 2 beta; J ~ sqrt(p) against the held reading."""
    r, gap, routed, held, scale, beta = _duration_exponents()
    _duration_check("flip_fraction", beta * (r - gap), [beta / 2 * (r - gap), 2 * beta * (r - gap)])
    _duration_check("flips", routed, [held])


def test_routed_change_follows_the_engine_along_duration():
    """The flips' part J (claims.ROUTE_FLIP) dominates the held one along a vanishing step over a fixed margin: the
    routed change reads the flips' exponent, not the held reading's (the step's)."""
    _, _, routed, held, _, _ = _duration_exponents()
    assert routed > held
    _duration_check("delta", routed, [held])


def test_width_rules_set_the_gap():
    """The engine's router (init n^-1) has G ~ n^-1/2, against the pinned router's Theta(1) gap; with a Theta(1) step
    p grows toward saturation instead of vanishing (its law: `test_flip_fraction_follows_the_margin_law`)."""
    derivation, table, held_out = width(2)
    pinned = route_flips.traced_rules(pinned=True)[1]
    gap, fixed = _along(derivation.forward[ROUTER], "width"), _along(pinned.forward[ROUTER], "width")
    assert gap < fixed
    _check(route_flips.WIDTHS, table["gap"], held_out["gap"], gap, [fixed])


@pytest.mark.parametrize("field", ["score_step", "delta"])
def test_width_rules_set_the_step_and_the_routed_change(field):
    """A listed miss (tests/known_misses.py) xfails while it misses and fails once it passes."""
    derivation, table, held_out = width(2)
    expected = _along((derivation.delta[ROUTER] if field == "score_step" else derivation.delta["route"]), "width")
    try:
        _check(route_flips.WIDTHS, table[field], held_out[field], expected)
        missed = []
    except OffBand as miss:
        missed = [str(miss)]
    if field in WIDTH_MISSES:
        expected_miss(missed, f"{field} along width (tests/known_misses.py)")
    assert missed == []


@pytest.mark.parametrize("case", ["duration", "width"])
def test_flip_fraction_follows_the_margin_law(case):
    """p ~ (r / G)^beta (p22): per seed, the slope of p over that of r / G, against beta / 2 and 2 beta."""
    beta = _duration_exponents()[5]
    if case == "duration":
        (forward, delta), _, _, table, held_out, sizes = duration()
        correction = step_over_margin(forward, delta, "tokens")
    else:
        (_, table, held_out), sizes, correction = width(2), route_flips.WIDTHS, None

    flips = _slopes(sizes, table["flip_fraction"], held_out["flip_fraction"], correction)
    ratio = _slopes(sizes, table["score_step"] / table["gap"], held_out["score_step"] / held_out["gap"], correction)
    measured, held = Mean.of(flips[0] / ratio[0]), flips[1] / ratio[1]
    fpr = np.mean([not d.within(beta) for d in _draws(held, beta)])
    assert fpr <= FPR and measured.within(beta), (measured, beta, fpr)
    for competitor in (beta / 2, 2 * beta):
        assert measured.rejects(competitor, at=beta), (measured, competitor)
        power = np.mean([not d.within(beta) for d in _draws(held * competitor / beta, held.mean() * competitor / beta)])
        assert power >= POWER, (competitor, power)


def test_normalised_top1_router_is_loss_invariant_with_zero_gradient():
    traced, derivation, _ = route_flips.traced_rules(1)
    assert ROUTER in invariant_params(traced.graph) and ROUTER not in invariant_params(traced.graph, finite=True)
    # the derivation does not step it
    assert derivation.unstepped[ROUTER][0] is LOSS_INVARIANT_PARAMETER and derivation.scales[ROUTER].mu is None
    gradients = route_flips.router_gradients()
    assert gradients[2] > 1e-6 and gradients[1] < 1e-12 * gradients[2], gradients


def test_top1_router_logits_change_as_derived():
    """The loss-invariant router is not stepped and no backward reaches it: the logits change only through its input,
    across its init map (CLT), which is the change the derivation reads (the through-input reading coincides)."""
    derivation, table, held_out = width(1)
    router = next(op for op in derivation.graph.ops if op.param is not None and op.param.name == ROUTER)
    source = router.inputs[0].name
    through_input = _along(derivation.forward[ROUTER] + derivation.delta[source] - derivation.forward[source], "width")
    expected = _along(derivation.delta[ROUTER], "width")
    assert through_input == expected
    aligned = expected + 0.5        # the same contraction over the width read coherent (LLN), not CLT
    _check(route_flips.WIDTHS, table["score_step"], held_out["score_step"], expected, [aligned])


def test_top1_routed_change_keeps_the_engines_exponent():
    """No competing prediction: a calibrated check without a detector."""
    derivation, table, held_out = width(1)
    _check(route_flips.WIDTHS, table["delta"], held_out["delta"], _along(derivation.delta["route"], "width"))
