"""The regular-update hypothesis R (`calculus.Regularity`, `Optimizer.regular_update`; claim `moe_regular_updates`) and
its use: on `moe_topk_two_scale`'s single-router layer (`route.single_router_layer`) `TWO_SCALE_SELECTION` is decided
where every trained parameter's update is regular, and its failure recorded where one is not."""
from __future__ import annotations

from dataclasses import replace

import pytest

from tensor_engine import ADAM, MUON, SGD, Graph, derive_for
from tensor_engine.assumptions import BOUNDARY_AVOIDANCE, EPS_BELOW_TRAINED_GRADIENT, TWO_SCALE_SELECTION, Decision
from tensor_engine.calculus import LION, Assignment
from tensor_engine.exponents import Mono
from tensor_engine.filter_transforms import ADEMAMIX, MARS
from tensor_engine.objectives import MSE
from tensor_engine.param_geometry import both_fans_grow, fixed_fan_in
from tensor_engine.primitives.route import single_router_layer


def lean_layer(fault: str | None = None) -> Graph:
    """`claims.topk_limit.MODEL`'s layer as data: h = tanh(U x), x in R^2; scores sigmoid(Q h) over 4 members, top 2,
    normalised; members W2 tanh(W h) on the stream; a scalar readout v under MSE. ``fault`` breaks one condition: a
    residual around the route, kinked (relu) maps, or route scale 1.5."""
    g = Graph()
    n, members, top = g.dim("n", width=1), g.dim("members", base_size=4), g.dim("top", base_size=2)
    act = "relu" if fault == "kink" else "tanh"
    h = g.act(g.linear(g.input("x", g.dim("in", base_size=2), encoding="dense"), n, "U"), act, "h")
    scores = g.act(g.linear(h, members, "Q"), "sigmoid", "scores")
    values = g.grouped(g.act(g.grouped(h, members, n, "W"), act, "hidden"), members, n, "W2")
    routed = g.route(scores, values, members, top, "routed", base_scale=1.5 if fault == "scale" else 1.0)
    read = g.add(h, routed, "res") if fault == "residual" else routed
    g.loss(g.linear(read, g.dim("out", base_size=1), "v"), MSE)
    return g


# the Lean model's optimizer `moeAdamVecOpt`: Adam on U, Q, v and heavy ball on the n x n W, W2
ADAM_VEC = Assignment([(both_fans_grow, SGD, None), (lambda p, g: True, ADAM, None)], "adam_vec")


def _decided(d, name: str, outcome: Decision) -> list[str]:
    return [o.reason for o in d.decided if o.name == name and o.outcome is outcome]


@pytest.mark.parametrize("opt, explicit, grown", [
    (SGD, True, True), (ADAM, True, False), (LION, False, False), (MUON, None, None), (ADEMAMIX, True, False),
    (MARS, True, False)], ids=lambda v: getattr(v, "name", str(v)))
def test_verdict_per_transform_on_an_explicit_and_a_grown_parameter(opt, explicit, grown):
    """P432's verdicts at eps on the trained gradient: a fixed linear filter is R everywhere; Adam's entrywise map (and
    its linear prefilters, AdEMAMix and MARS) only where one fan grows; a sign nowhere; Muon undecided."""
    d = derive_for(lean_layer(), SGD)
    router, member = d.params["Q"], d.params["W"]
    assert not both_fans_grow(router.param, router.geometry) and both_fans_grow(member.param, member.geometry)
    assert opt.regular_update(router, router.grad)[0] is explicit
    assert opt.regular_update(member, member.grad)[0] is grown


def test_muon_vector_rule_and_the_eps_placement():
    """Muon's vector rule is Adam's: R exactly at eps on the trained gradient, not below or above it, undecided where
    no eps size is derived."""
    g = Graph()
    n = g.dim("n", width=1)
    h = g.norm(g.linear(g.input("x", g.dim("in", base_size=2), encoding="dense"), n, "A"), "ln")
    g.loss(g.linear(h, g.dim("out", base_size=1), "v"), MSE)
    gain = derive_for(g, SGD).params["ln"]
    assert gain.geometry.vector
    below, above = gain.grad - Mono.of(width=1), gain.grad + Mono.of(width=1)
    assert [MUON.regular_update(gain, eps)[0] for eps in (gain.grad, below, above, None)] == [True, False, False, None]
    assert "below its trained gradient" in MUON.regular_update(gain, below)[1]


def test_sgd_decides_two_scale_selection_on_the_lean_layer():
    """The layer under SGD: its router's init margin vanishes (two-scale regime), every update is R, so two-scale
    selection is decided by `moe_topk_two_scale`; boundary avoidance (its strict-cutoff premise) stays stated."""
    g = lean_layer()
    assert single_router_layer(g.tensors["routed"].producer, g)
    d = derive_for(g, SGD)
    assert TWO_SCALE_SELECTION not in d.stated and BOUNDARY_AVOIDANCE in d.stated
    assert all(TWO_SCALE_SELECTION not in s for s in d.param_stated.values())
    assert _decided(d, TWO_SCALE_SELECTION.name, Decision.DERIVED) == [
        "routed: `moe_topk_two_scale`'s layer under regular updates (R)"]
    assert not _decided(d, TWO_SCALE_SELECTION.name, Decision.FAILED)


def test_a_regular_hybrid_decides_two_scale_selection():
    """Adam on the fixed-fan-in input layer, heavy ball elsewhere: the input layer's eps is sized at its trained
    gradient (no eps below it), so every update is R and two-scale selection is decided."""
    opt = Assignment([(fixed_fan_in, ADAM, None), (lambda p, g: True, SGD, None)], "adam_input")
    d = derive_for(lean_layer(), opt)
    assert opt.transform_for(d.params["U"].param, d.params["U"].geometry).name == "adam"
    assert not any(EPS_BELOW_TRAINED_GRADIENT in s for s in d.param_stated.values())
    assert TWO_SCALE_SELECTION not in d.stated and BOUNDARY_AVOIDANCE in d.stated
    assert _decided(d, TWO_SCALE_SELECTION.name, Decision.DERIVED) and not _decided(
        d, TWO_SCALE_SELECTION.name, Decision.FAILED)


@pytest.mark.parametrize("opt", [ADAM, ADAM_VEC], ids=lambda o: o.name)
def test_an_eps_below_the_routers_trained_gradient_keeps_two_scale_selection_stated(opt):
    """Under Adam on the router the engine sizes its eps at the onset reading, below its trained gradient: R fails
    there (P432: its first step is order one and random), so two-scale selection stays stated and the failure names
    the router. The failed parameters are exactly those whose update the final derivation (its eps sizes) does not
    decide regular; under plain Adam they include the n x n members."""
    d = derive_for(lean_layer(), opt)
    assert TWO_SCALE_SELECTION in d.stated and not _decided(d, TWO_SCALE_SELECTION.name, Decision.DERIVED)
    assert EPS_BELOW_TRAINED_GRADIENT in d.param_stated["Q"]
    verdicts = {name: opt.regular_update(r, r.eps_gradient or r.grad) for name, r in d.params.items()}
    (failure,) = _decided(d, TWO_SCALE_SELECTION.name, Decision.FAILED)
    assert failure == "routed: `moe_topk_two_scale`'s layer, but not every update is regular (R): " + "; ".join(
        reason for regular, reason in verdicts.values() if regular is not True)
    assert verdicts["Q"][0] is False and "below its trained gradient" in verdicts["Q"][1]
    assert {name for name, (regular, _) in verdicts.items() if regular is not True} == (
        {"Q", "W", "W2"} if opt is ADAM else {"Q"})


@pytest.mark.parametrize("fault", ["residual", "kink", "scale"])
def test_a_graph_off_the_lean_layer_keeps_two_scale_selection_stated(fault):
    """Planted faults for `single_router_layer`: a residual around the route, kinked maps, route scale 1.5. Each keeps
    the vanishing-margin trigger, so two-scale selection is stated and neither decided nor refused."""
    g = lean_layer(fault)
    assert not single_router_layer(g.tensors["routed"].producer, g)
    d = derive_for(g, SGD)
    assert TWO_SCALE_SELECTION in d.stated and BOUNDARY_AVOIDANCE in d.stated
    assert not [o for o in d.decided if o.name == TWO_SCALE_SELECTION.name]


def test_regular_update_reads_no_manifold_step():
    """A sphere retraction is not among R's maps: undecided, whatever the transform."""
    from tensor_engine.calculus import Sphere
    d = derive_for(lean_layer(), SGD)
    member = d.params["W"]
    sphere = Sphere(SGD)
    assert sphere.manifold_for(member.param, member.geometry) is not None
    assert sphere.regular_update(replace(member), member.grad)[0] is None
