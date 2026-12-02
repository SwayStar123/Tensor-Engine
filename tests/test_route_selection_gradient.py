"""A routed router's gradient along the experts at fixed k (`experiments/route_selection_gradient.py`): the support
factor the rules read times the selection's order-statistic factor, by quadrature on the shipped route, against the
gradients measured on `route.moe_block` (128 seeds)."""
import math

import pytest

from experiments.route_selection_gradient import MEMBERS, RATIOS, ROUTER, _built, law, law_misses, measured
from tensor_engine.validate import engine_slope

NORMALISED = ("sqrt_softplus", "exp", "sigmoid")
# the vanishing logits' RMS over the rule's: the law is continuous in it, so its distance from its limit there is
# bounded by it (measured: 1.5e-3 for the router, within its quadrature error; 6e-9 for the members)
SCALE = 1e-3


def _exponent(router: str, name: str) -> float:
    """The derivation's slope along the experts of parameter ``name``'s gradient in the ``router`` block."""
    return engine_slope(_built(router, True, "experts")[0].params[name].grad, "experts", RATIOS)


@pytest.mark.parametrize("router", NORMALISED)
def test_the_law_is_the_rules_exponent_at_vanishing_logits(router):
    """As the logits vanish the selected members are any k of N: the law's slopes are the derivation's exponents (the
    route's exposure k / N alone), within the quadrature's error and the logits' remaining scale."""
    found = law(router, True, "experts", SCALE)
    for row, name in ((ROUTER, ROUTER), (MEMBERS, "W_gate")):
        assert found[row].se <= 0.005
        assert abs(found[row].value - _exponent(router, name)) <= 3 * found[row].se + SCALE


def test_the_order_statistic_moves_the_router_by_its_score_maps_slope_at_the_selected_logits():
    """At the predicted logit RMS the router's law leaves the derivation's exponent by more than three quadrature
    errors, by the score map: below it where phi' / phi falls up the logits' tail (sqrt-softplus, sigmoid further),
    above it where it is constant and only the selected weights' spread moves (exp: a softmax over the selected)."""
    offsets = {router: law(router)[ROUTER].value - _exponent(router, ROUTER) for router in NORMALISED}
    errors = {router: 3 * law(router)[ROUTER].se for router in NORMALISED}
    assert offsets["sqrt_softplus"] < -errors["sqrt_softplus"] and offsets["exp"] > errors["exp"], offsets
    assert offsets["sigmoid"] < offsets["sqrt_softplus"] - math.hypot(errors["sigmoid"], errors["sqrt_softplus"])


@pytest.mark.slow
@pytest.mark.parametrize("router, init", [("sqrt_softplus", 1.0), ("sqrt_softplus", 0.1), ("exp", 1.0),
                                          ("sigmoid", 1.0)])
def test_the_measured_gradients_follow_the_law(router, init):
    """The router's and the members' measured gradient slopes along the experts meet the law within the band of their
    difference (the seeds' spread and the quadrature's error), at the rule's logits and at a tenth of them."""
    for row in (ROUTER, "W_gate", "W_up", "W_down"):
        assert not law_misses(router, True, "experts", init, row), (
            row, measured(router, True, "experts", init)[row], law(router, True, "experts", init))


@pytest.mark.slow
@pytest.mark.parametrize("router", ["sqrt_softplus", "sigmoid"])
def test_the_support_factor_alone_misses_the_router_and_meets_the_members(router):
    """Where the score map's slope falls up the tail, the measured router row excludes the derivation's exponent while
    a members' row includes its own: the offset is the router's selection factor, not the exposure both share."""
    found = measured(router, True, "experts", 1.0)
    assert not found[ROUTER].within(_exponent(router, ROUTER)), found[ROUTER]
    assert found["W_down"].within(_exponent(router, "W_down")), found["W_down"]
