"""The regular-update hypothesis R (`calculus.Regularity`, `Optimizer.regular_update`; claim `moe_regular_updates`) and
its use: on `moe_topk_two_scale`'s single-router layer (`route.single_router_layer`) `TWO_SCALE_SELECTION` is decided
where every trained parameter's executed update is a Lean instance of R, and its failure recorded where one is not."""
from __future__ import annotations

from dataclasses import replace

import pytest

from tensor_engine import ADAM, MUON, SGD, Graph, derive_for
from tensor_engine.assumptions import BOUNDARY_AVOIDANCE, EPS_BELOW_TRAINED_GRADIENT, TWO_SCALE_SELECTION, Decision
from tensor_engine.calculus import LION, Assignment, Chain, Identity, Sphere
from tensor_engine.exponents import Mono
from tensor_engine.filter_transforms import ADEMAMIX, MARS
from tensor_engine.objectives import MSE
from tensor_engine.param_geometry import both_fans_grow, fixed_fan_in
from tensor_engine.primitives.route import single_router_layer

ROUTER = "Q"


def lean_layer(fault: str | None = None) -> Graph:
    """`claims.topk_limit.MODEL`'s layer as data: h = tanh(U x), x in R^2; scores sigmoid(Q h) over 4 members, top 2,
    normalised; members W2 tanh(W h) on the stream; a scalar readout v under MSE. ``fault`` breaks one condition."""
    g = Graph()
    n, members, top = g.dim("n", width=1), g.dim("members", base_size=4), g.dim("top", base_size=2)
    act = "relu" if fault == "kink" else "tanh"
    h = g.act(g.linear(g.input("x", g.dim("in", base_size=2), encoding="dense"), n, "U"), act, "h")
    scores = g.act(g.linear(h, members, ROUTER), "sigmoid", "scores")
    values = g.grouped(g.act(g.grouped(h, members, n, "W"), act, "hidden"), members, n, "W2")
    routed = g.route(scores, values, members, top, "routed", base_scale=1.5 if fault == "scale" else 1.0)
    read = g.add(h, routed, "res") if fault == "residual" else routed
    out = g.dim("out", base_size=2 if fault == "vector readout" else 1)
    scale = Mono.of(width=-1) if fault == "factor" else Mono()
    g.loss(g.linear(read, out, "v", zero_init=fault == "zero init", scale=scale), MSE)
    if fault == "tied":
        g.params["W2"].tied = True
    if fault == "frozen":
        g.freeze("W2")
    return g


# the Lean model's optimizer `moeAdamVecOpt`: Adam on U, Q, v and heavy ball on the n x n W, W2
ADAM_VEC = Assignment([(both_fans_grow, SGD, None), (lambda p, g: True, ADAM, None)], "adam_vec")


def _decided(d, name: str, outcome: Decision) -> list[str]:
    return [o.reason for o in d.decided if o.name == name and o.outcome is outcome]


def _routed(d):
    return next(op for op in d.graph.ops if op.kind == "route")


@pytest.mark.parametrize("opt, explicit, grown", [
    (SGD, True, True), (ADAM, True, False), (LION, False, False), (MUON, None, None), (ADEMAMIX, None, None),
    (MARS, None, None)], ids=lambda v: getattr(v, "name", str(v)))
def test_verdict_per_transform_on_an_explicit_and_a_grown_parameter(opt, explicit, grown):
    """Only Lean's instances are credited, at eps on the trained gradient: heavy ball everywhere, Adam's entrywise map
    where the fans do not both grow; a sign step is outside R; Muon and the wrappers (AdEMAMix, MARS) are undecided."""
    d = derive_for(lean_layer(), SGD)
    router, member = d.params[ROUTER], d.params["W"]
    assert not both_fans_grow(router.param, router.geometry) and both_fans_grow(member.param, member.geometry)
    assert opt.regular_update(router, router.grad)[0] is explicit
    assert opt.regular_update(member, member.grad)[0] is grown


def test_matrix_adam_reads_both_fans_growing_on_any_axis():
    """Matrix Adam is outside R wherever both fans grow, on a non-width axis too."""
    member = derive_for(lean_layer(), SGD).params["W"]
    grown = Mono.of(experts=1)
    moved = replace(member, geometry=replace(member.geometry, fan_in=grown, fan_out=grown))
    assert both_fans_grow(moved.param, moved.geometry)
    regular, reason = ADAM.regular_update(moved, moved.grad)
    assert regular is False and "both of whose fans grow" in reason


def test_muon_vector_rule_and_the_eps_placement():
    """Muon's vector rule is Adam's: an instance exactly at eps on the trained gradient (given 0 < beta2 < 1), outside R
    below it, undecided above it or where no eps size is derived."""
    g = Graph()
    n = g.dim("n", width=1)
    h = g.norm(g.linear(g.input("x", g.dim("in", base_size=2), encoding="dense"), n, "A"), "ln")
    g.loss(g.linear(h, g.dim("out", base_size=1), "v"), MSE)
    gain = derive_for(g, SGD).params["ln"]
    assert gain.geometry.vector
    below, above = gain.grad - Mono.of(width=1), gain.grad + Mono.of(width=1)
    assert [MUON.regular_update(gain, eps)[0] for eps in (gain.grad, below, above, None)] == [True, False, None, None]
    assert "0 < beta2 < 1" in MUON.regular_update(gain, gain.grad)[1]
    assert "outside R (width-dependent eps)" in MUON.regular_update(gain, below)[1]


def test_sgd_decides_two_scale_selection_on_the_lean_layer():
    """The layer under SGD: its router's init margin vanishes (two-scale regime), every update is heavy ball, so
    two-scale selection is decided by `moe_topk_two_scale`; boundary avoidance (the strict cutoff) stays stated."""
    d = derive_for(lean_layer(), SGD)
    assert single_router_layer(_routed(d), d)
    assert TWO_SCALE_SELECTION not in d.stated and BOUNDARY_AVOIDANCE in d.stated
    assert all(TWO_SCALE_SELECTION not in s for s in d.param_stated.values())
    (reason,) = _decided(d, TWO_SCALE_SELECTION.name, Decision.DERIVED)
    assert "B6's fine-field convergence derived" in reason and "`NoReachableSplit`" in reason
    assert not _decided(d, TWO_SCALE_SELECTION.name, Decision.FAILED)


def test_a_regular_hybrid_decides_two_scale_selection():
    """Adam on the fixed-fan-in input layer, heavy ball elsewhere: the input layer's eps is sized at its trained
    gradient, so every update is an instance of R and two-scale selection is decided."""
    opt = Assignment([(fixed_fan_in, ADAM, None), (lambda p, g: True, SGD, None)], "adam_input")
    d = derive_for(lean_layer(), opt)
    u = d.params["U"]
    assert opt.transform_for(u.param, u.geometry).name == "adam" and opt.regular_update(u, u.eps_gradient)[0]
    assert TWO_SCALE_SELECTION not in d.stated and BOUNDARY_AVOIDANCE in d.stated
    assert _decided(d, TWO_SCALE_SELECTION.name, Decision.DERIVED)
    assert not _decided(d, TWO_SCALE_SELECTION.name, Decision.FAILED)


def _failure_matches_final_verdicts(d, opt) -> dict:
    """The recorded failure lists, in order, every trained parameter whose update the final derivation's eps sizes do
    not decide regular; returns those verdicts."""
    verdicts = {name: opt.regular_update(r, r.eps_gradient) for name, r in d.params.items() if r.mu is not None}
    failing = [reason for regular, reason in verdicts.values() if regular is not True]
    assert failing
    assert _decided(d, TWO_SCALE_SELECTION.name, Decision.FAILED) == [
        "routed: `moe_topk_two_scale`'s layer, but not every update is decided regular (R): " + "; ".join(failing)
        + ". A jointly convergent frozen comparison expansion with a consistent zero pattern and a strict reached cut "
        "would transfer it (`route_multiscale_history_transfer`), not derived here"]
    assert TWO_SCALE_SELECTION in d.stated and not _decided(d, TWO_SCALE_SELECTION.name, Decision.DERIVED)
    return verdicts


@pytest.mark.parametrize("opt", [ADAM, ADAM_VEC], ids=lambda o: o.name)
def test_an_onset_sized_router_eps_keeps_two_scale_selection_stated(opt):
    """Under Adam on the router the engine sizes its eps at the onset reading, below its trained gradient: outside R,
    so two-scale selection stays stated with the router named; under plain Adam the matrices fail too (matrix Adam)."""
    d = derive_for(lean_layer(), opt)
    verdicts = _failure_matches_final_verdicts(d, opt)
    assert EPS_BELOW_TRAINED_GRADIENT in d.param_stated[ROUTER]
    assert verdicts[ROUTER][0] is False and "outside R (width-dependent eps)" in verdicts[ROUTER][1]
    matrices = {name for name, r in d.params.items() if both_fans_grow(r.param, r.geometry)}
    assert matrices and all((verdicts[name][0] is False) == (opt is ADAM) for name in matrices)


def test_coupled_l2_off_the_router_refuses_the_credit():
    """Gradient-coupled L2 on the members only (the router keeps its rows): the layer matches, but coupled L2 is no
    instance of R, so two-scale selection stays stated."""
    opt = Assignment([(both_fans_grow, Chain(Identity(), "sgd_l2", gradient_coupled_l2=True), None),
                      (lambda p, g: True, SGD, None)], "sgd_member_l2")
    d = derive_for(lean_layer(), opt)
    assert single_router_layer(_routed(d), d)
    verdicts = _failure_matches_final_verdicts(d, opt)
    assert {verdicts[name][0] for name, r in d.params.items() if both_fans_grow(r.param, r.geometry)} == {None}


@pytest.mark.parametrize("fault", ["residual", "kink", "scale", "tied", "zero init", "factor", "vector readout",
                                   "frozen"])
def test_a_graph_off_the_lean_layer_is_not_credited(fault):
    """Planted faults for `single_router_layer`, one condition each; the clean layer matches
    (`test_sgd_decides_two_scale_selection_on_the_lean_layer`). Two-scale selection is never decided on them."""
    d = derive_for(lean_layer(fault), SGD)
    assert not single_router_layer(_routed(d), d)
    assert not [o for o in d.decided if o.name == TWO_SCALE_SELECTION.name]


def test_a_frozen_router_is_not_credited():
    """A frozen router keeps no trained rows: no two-scale reading at all, nothing decided."""
    g = lean_layer()
    g.freeze(ROUTER)
    d = derive_for(g, SGD)
    assert not single_router_layer(_routed(d), d) and not _decided(d, TWO_SCALE_SELECTION.name, Decision.DERIVED)


def test_regular_update_reads_no_manifold_step():
    """A sphere retraction is not among R's instances: undecided."""
    member = derive_for(lean_layer(), SGD).params["W"]
    sphere = Sphere(SGD)
    assert sphere.manifold_for(member.param, member.geometry) is not None
    assert sphere.regular_update(member, member.grad)[0] is None
