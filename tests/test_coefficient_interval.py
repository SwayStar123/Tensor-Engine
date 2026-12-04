"""A step coefficient's interval and safe end (`coefficient_interval`) on the zoo MoE block."""
from dataclasses import replace
from fractions import Fraction
from functools import cache

import pytest

from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.assumptions import DECAY_STEP_STATIONARITY, SAFE_END
from tensor_engine.coefficient_interval import render
from tensor_engine.errors import OpenBranchConstants
from tensor_engine.exponents import Mono
from tensor_engine.primitives.route import moe_block

BASE = {"width": 1, "experts": 1, "granularity": 1}


@cache
def _rules():
    return parameterize(derive_for(moe_block(), ADAM), ADAM)


@pytest.mark.parametrize("experts", [2, 32])
def test_a_routed_members_lr_along_experts_renders_its_count_laws_low_end(experts):
    """Regression: a routed member's lr is one monomial with no experts power, yet its constant rests on P_eff = 1 + n q
    whose tokens per expert move by (1 + n q / e) / (1 + n q), in [1/e, 1]: its coherent branch (lr ~ P_eff^1/2) moves
    by a factor in [e^-1/2, 1], rendered at e^-1/2 (it rendered 1: 1.11x too large at x2, 2.9x at x32 by the law)."""
    rule = _rules()["W_up"]
    ratios = {**BASE, "experts": experts}
    found = render(rule, "lr", ratios, "W_up.lr")
    assert found.stated == (SAFE_END,) and not found.limit
    assert found.bounds(ratios) == pytest.approx((experts ** -0.5, 1.0))
    assert found.value.value(ratios) == pytest.approx(experts ** -0.5)
    decay = render(rule, "weight_decay", ratios, "W_up.weight_decay")
    assert found.value.value(ratios) * decay.value.value(ratios) == pytest.approx(
        rule.lr.value(ratios) * rule.weight_decay.value(ratios))       # lr wd keeps its rule's exponent
    with pytest.raises(OpenBranchConstants, match="W_up.lr"):
        render(rule, "lr", ratios, "W_up.lr", strict=True)


def test_an_lr_envelope_renders_its_smaller_branch_and_says_when_it_is_not_the_limits():
    """W_down's lr min(g^1/2 n^-1/2, g n^-1): along width x4 its branches move by 1/2 and 1/4, so it executes 1/4, the
    branch the min selects in the limit; along experts x4 both stay, but its coherent branch's count variant
    (experts^-1/2 g n^-1) moves by 1/2: it executes 1/2, not the limit's 1."""
    rule = _rules()["W_down"]
    wide = {**BASE, "width": 4}
    found = render(rule, "lr", wide, "W_down.lr")
    assert found.bounds(wide) == pytest.approx((0.25, 0.5)) and found.limit and found.stated == (SAFE_END,)
    assert found.value == Mono.of(granularity=1, width=-1)
    routed = {**BASE, "experts": 4}
    found = render(rule, "lr", routed, "W_down.lr")
    assert found.bounds(routed) == pytest.approx((0.5, 1.0)) and not found.limit
    assert found.value == Mono.of(experts=Fraction(-1, 2), granularity=1, width=-1)


def test_a_coefficient_moving_as_one_monomial_has_no_interval():
    """A shared expert's lr n^-1 reads no count: one point, nothing stated."""
    ratios = {**BASE, "width": 8, "experts": 32}
    found = render(_rules()["W_shared_up"], "lr", ratios, "W_shared_up.lr")
    assert found.stated == () and found.low == found.high and found.value.value(ratios) == pytest.approx(1 / 8)


def test_a_decay_off_its_step_stationary_equilibrium_does_not_follow_the_lr():
    """Without `DECAY_STEP_STATIONARITY` (e.g. gradient-coupled L2) W_up's decay moves as its own rule, not as lr wd
    kept: along experts x4 its factor stays 1 while its lr executes 1/2."""
    rule = _rules()["W_up"]
    free = replace(rule, assumes=tuple(a for a in rule.assumes if a is not DECAY_STEP_STATIONARITY))
    ratios = {**BASE, "experts": 4}
    assert render(free, "lr", ratios, "W_up.lr").value.value(ratios) == pytest.approx(0.5)
    decay = render(free, "weight_decay", ratios, "W_up.weight_decay")
    assert decay.value == free.weight_decay and decay.stated == ()
    assert render(rule, "weight_decay", ratios, "W_up.weight_decay").value.value(ratios) == pytest.approx(2.0)
