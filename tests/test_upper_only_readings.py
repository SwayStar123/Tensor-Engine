"""The solve reads an upper_only ATTAINS entry (`claims.positivity`) at full value, and states it where it does
(`attainment.unproved`): the coefficients read from a gradient whose order rests on one (`solve.unproved_gradients`,
`assumptions.upper_gradients_read`), and the desideratum readings resting on one (`assumptions.upper_bounds_read`).
Validators keep testing such a reading two-sided: that is what tests the assumption (`bounds` marks cuts only)."""
from __future__ import annotations

from dataclasses import replace
from unittest import mock

import pytest

from tensor_engine import ADAM, Graph, Mono, derive_for, parameterize
from tensor_engine.bounds import bounds
from tensor_engine.claims import ACT_BACKWARD, ACT_LIPSCHITZ, SINKHORN_STEP_DERIVATIVE, attainment, positivity
from tensor_engine.model_zoo import models as M
from tensor_engine.graph import DENSE
from tensor_engine.model_zoo.models import CROSS_ENTROPY
from tensor_engine.solve import _init_structure, _unproved_claims, unproved_gradients

GELU_BACKWARD = ('act', 'backward', 'act_backward', 0, 'gelu: in0: g')


def derived(act: str):
    return derive_for(M.mlp(2, act, biases=False), ADAM)


@pytest.fixture
def planted():
    """gelu's backward entry read upper_only (its lower theorem withheld)."""
    attainment._by_source.cache_clear()
    with mock.patch.dict(positivity.ATTAINS, {GELU_BACKWARD: "upper_only: planted"}):
        yield
    attainment._by_source.cache_clear()


def test_unproved_reads_the_op_variant_and_slot():
    graph = M.mlp(2, "gelu_tanh", biases=False)
    init = _init_structure(graph, set())
    (act, *_) = [op for op in graph.ops if op.kind == "act"]
    assert attainment.unproved(act, "backward", ACT_BACKWARD.name, init, "0") == (
        "act_backward#0: act_backward_lower does not cover gelu_tanh (no input-law statement)",)
    assert attainment.unproved(act, "backward", ACT_BACKWARD.name, init, "1") is None    # no such slot
    assert attainment.unproved(act, "delta", ACT_LIPSCHITZ.name, init)[0].startswith("act_lipschitz#0: Lipschitz bound")
    gelu = next(op for op in M.mlp(2, "gelu", biases=False).ops if op.kind == "act")
    assert attainment.unproved(gelu, "backward", ACT_BACKWARD.name, init, "0") == ()     # act_gelu_backward_lower
    assert _unproved_claims(act, [SINKHORN_STEP_DERIVATIVE], "backward", init) == {}     # unattained: cut, not stated


@pytest.mark.parametrize("act", ["gelu_tanh", "sin"])
def test_an_upper_only_backward_makes_the_gradients_behind_it_one_sided(act):
    d = derived(act)
    unproved, tensors = unproved_gradients(d)
    assert {name for name, refs in unproved.items() if "act_backward#0" in refs} == {"W_in", "W_h1"}
    assert "h0" in tensors
    (stated,) = [s for s in d.stated if s.name == "gradients read at upper bounds"]
    assert "W_h1: eps (act_backward#0)" in stated.statement
    rules = parameterize(d, ADAM)
    assert stated in rules["W_h1"].assumes and stated not in rules["W_out"].assumes
    assert ("param", "W_h1") not in bounds(d, d, "width", None)       # assumed attained: validated two-sided


@pytest.mark.parametrize("act", ["gelu", "relu", "leaky_relu"])
def test_an_attained_backward_charges_nothing(act):
    unproved, _ = unproved_gradients(derived(act))
    assert not any("act_backward#0" in refs for refs in unproved.values())


def test_a_planted_upper_only_backward_is_charged(planted):
    d = derived("gelu")
    unproved, _ = unproved_gradients(d)
    assert unproved["W_h1"] == ("act_backward#0",)


def test_the_exponents_do_not_move_with_the_charge(planted):
    planted_rules = parameterize(derived("gelu"), ADAM)
    attainment._by_source.cache_clear()
    with mock.patch.dict(positivity.ATTAINS, {GELU_BACKWARD: "lower: act_gelu_backward_lower"}):
        clean = parameterize(derived("gelu"), ADAM)
    assert {name: replace(r, assumes=(), verification=None) for name, r in planted_rules.items()} == {
        name: replace(r, assumes=(), verification=None) for name, r in clean.items()}


@pytest.mark.parametrize("act, charged", [("relu", True), ("leaky_relu", False)])
def test_the_non_lazy_desideratum_names_the_upper_only_changes_it_reads(act, charged):
    d = derived(act)
    (stated,) = [s for s in d.stated if s.name == "non_lazy reads upper bounds as attained"]
    assert ("act_lipschitz#0 at h0, h1" in stated.statement) == charged
    assert "propagation_split#1 at W_in, W_h1, W_out" in stated.statement


def test_an_update_action_is_charged_too():
    """The update's action has no constant uniform in N (the Pairing area's first step only): upper_only, charged."""
    from tensor_engine.claims import ALIGNED_UPDATE_ACTION
    graph = M.mlp(2, "relu", biases=False)
    linear = next(op for op in graph.ops if op.kind == "linear")
    reasons = attainment.unproved(linear, "delta", ALIGNED_UPDATE_ACTION.name, _init_structure(graph, set()))
    assert reasons and all(r.startswith("aligned_update_action#0: ") for r in reasons)


def test_a_passthrough_upper_bound_is_charged():
    """A term built from the inputs alone (unfold's padded entries) is no claim the rule logs: read all the same."""
    from tensor_engine.primitives.unfold import conformance_graph
    d = derive_for(conformance_graph(), ADAM)
    assert d.unproved["unfold"]["forward"][0].startswith("passthrough#0: ")
    assert unproved_gradients(d)[0]["W_in"] == ("passthrough#0",)


def test_an_attained_path_of_lower_order_attains_nothing():
    """A skip of order n^-1 beside an upper_only backward does not make the gradient's order attained."""
    g = Graph()
    vocab, d, out = g.dim("vocab"), g.dim("d", width=1), g.dim("out")
    h = g.linear(g.input("tokens", vocab, encoding=DENSE), d, "embed")
    b = g.linear(g.act(h, "gelu_tanh", name="a"), d, "W_a")
    g.loss(g.linear(g.add(b, g.scale(h, Mono.of(width=-1), name="c"), "s"), out, "W_out"), CROSS_ENTROPY)
    assert unproved_gradients(derive_for(g, ADAM))[0]["embed"] == ("act_backward#0",)
