"""A routed router's gradient along the experts at fixed k (`experiments/route_selection_gradient.py`): the support
factor the rules read times the selection's order-statistic factor, by quadrature on the shipped route, against the
gradients measured on `route.moe_block` (128 seeds)."""
import pytest

from experiments.route_selection_gradient import MEMBERS, RATIOS, ROUTER, _built, law, law_misses, measured
from tensor_engine.validate import engine_slope

NORMALISED = ("sqrt_softplus", "exp", "sigmoid")
SCALE = 1e-3        # the vanishing logits' RMS over the rule's: the law is its limit to first order in it


@pytest.mark.parametrize("router", NORMALISED)
def test_the_law_is_the_rules_exponent_at_vanishing_logits(router):
    """As the logits vanish the selected members are any k of N: the law's slopes are the derivation's exponents (the
    route's exposure k / N alone), within the quadrature's error and the logits' remaining scale."""
    d, _, _ = _built(router, True, "experts")
    found = law(router, init=SCALE)
    for row, name in ((ROUTER, ROUTER), (MEMBERS, "W_gate")):
        assert found[row].se <= 0.005
        assert abs(found[row].value - engine_slope(d.params[name].grad, "experts", RATIOS)) <= 3 * found[row].se + SCALE


def test_the_order_statistic_moves_the_router_by_its_score_maps_slope_at_the_selected_logits():
    """At the predicted logit RMS the router's slope leaves -1/2 by the score map: below it where phi' / phi falls up
    the logits' tail (sqrt-softplus, sigmoid), above it where it is constant and only the selected weights' spread
    moves (exp: a softmax over the selected members). The members' own rows stay within 0.03 of it."""
    slopes = {router: law(router) for router in NORMALISED}
    assert slopes["sigmoid"][ROUTER].value < slopes["sqrt_softplus"][ROUTER].value < -0.6
    assert -0.5 < slopes["exp"][ROUTER].value < -0.4
    assert all(abs(found[MEMBERS].value + 0.5) < 0.03 for found in slopes.values())


@pytest.mark.slow
@pytest.mark.parametrize("router, init", [("sqrt_softplus", 1.0), ("sqrt_softplus", 0.1), ("exp", 1.0),
                                          ("sigmoid", 1.0)])
def test_the_measured_gradients_follow_the_law(router, init):
    """The router's and the members' measured gradient slopes along the experts meet the law within the band of their
    difference (the seeds' spread and the quadrature's error), at the rule's logits and at a tenth of them."""
    for row in (ROUTER, "W_gate", "W_up", "W_down"):
        assert not law_misses(router, init=init, row=row), (row, measured(router, init=init)[row], law(router, init=init))


@pytest.mark.slow
@pytest.mark.parametrize("router", ["sqrt_softplus", "sigmoid"])
def test_the_support_factor_alone_misses_the_router_and_meets_the_members(router):
    """Where the score map's slope falls up the tail, the measured router row excludes the rules' -1/2 while the
    members' rows include it: the offset is the router's selection factor, not the exposure both share."""
    found = measured(router)
    assert not found[ROUTER].within(-0.5), found[ROUTER]
    assert found["W_down"].within(-0.5), found["W_down"]
