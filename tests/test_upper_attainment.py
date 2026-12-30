"""An UPPER claim's reading is unattained where its ATTAINS entries say so (`attainment.Unattained`): the backward cut
that makes gradients one-sided, and the attained change that leaves out the unattained terms."""
from dataclasses import replace

import pytest

from tensor_engine import ADAM, CROSS_ENTROPY, Assumptions, Graph, derive_for, parameterize
from tensor_engine.assumptions import GradientScale
from tensor_engine.bounds import UPPER, bounds
from tensor_engine.claims.attainment import attains_table
from tensor_engine.model_zoo.models import mlp
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.solve import evaluate_resolved, resolve_assumptions, unattained_paths
from tests.cached import cache


_BACKWARD = {"softplus": "act_softplus_backward", "sqrt_softplus": "act_softplus_backward", "relu": "act_backward"}


@pytest.mark.parametrize("act, how, weak", [("softplus", "upper_only", {"W_in", "W_h1"}),
                                            ("sqrt_softplus", "upper_only", {"W_in", "W_h1"}),
                                            ("relu", "lower", set())])
def test_upper_backward_cuts_the_upstream_gradient(act, how, weak):
    """The first layer's gradient flows through both activations' backward: softplus's and sqrt_softplus's
    (`act_softplus_backward`) entries are upper_only, so the weights upstream of an activation read one-sided
    coefficients; relu's is a lower bound (`act_backward_lower`), so none does."""
    assert attains_table()[("act", "backward", _BACKWARD[act], 0, f"{act}: in0: g")][0] == how
    d = derive_for(mlp(2, act, biases=False), ADAM)
    assert d.unattained_grads[0] == weak
    stated = [s for s in d.stated if s.name == "one-sided gradient coefficients"]
    assert all(name in stated[0].at for name in weak) if weak else not stated


@pytest.mark.parametrize("act, claim, how", [("relu6", "act_lipschitz", "upper_only"),
                                             ("relu", "act_relu_change", "lower"),
                                             ("identity", "act_lipschitz", "exact")])
def test_attained_change_excludes_the_unattained_act_term(act, claim, how):
    """An activation's change is its change claim's term on the input's change (relu's `act_relu_change`, the others'
    `act_lipschitz`): relu6's entry is upper_only, so the attained change leaves it out (none is left) and it bounds the
    rest; relu's is a lower bound and the identity's exact, so both attain it (the input layer's change too, their
    backward entries being attained)."""
    assert attains_table()[("act", "delta", claim, 0, f"{act}: dx0")][0] == how
    d = derive_for(mlp(2, act, biases=False), ADAM)
    if how == "upper_only":
        assert d.attained_delta.get("h0") is None and d.unattained_delta["h0"] == d.delta["h0"]
    else:
        assert d.attained_delta["W_in"] == d.delta["W_in"] and d.attained_delta["h0"] == d.delta["h0"]


def _init_width(g):
    d = derive_for(g, ADAM, init_independent_of=())
    init = evaluate_resolved(g, d.scales, replace(d.assumptions, gradient_scale=GradientScale.INIT),
                             d.evaluated_factors)
    return bounds(d, init, "width", None)


@cache
def _single_reader_bounds():
    return _init_width(conformance_graph())


@pytest.mark.parametrize("act, how", [("softplus", "upper_only"), ("relu", "lower")])
def test_an_independence_reading_needs_every_other_cut_of_its_reader_counted(act, how):
    """The mixing B's gradient reads `COEFFICIENT_GRADIENT` (counted, discounted at init along width: two-sided there,
    `bound_types._independence_counts`). A second reader of B whose backward entry is upper_only (softplus's
    `act_softplus_backward`) cuts it by an uncounted source, so the reading is an upper bound; an attained one
    (relu's) leaves it two-sided."""
    assert ("grad", "B") not in _single_reader_bounds()
    assert attains_table()[("act", "backward", _BACKWARD[act], 0, f"{act}: in0: g")][0] == how
    g = conformance_graph()
    g.loss(g.linear(g.act(g.tensors["B"], act, name="read_B"), g.dim("extra"), "W_extra"))
    found = _init_width(g)
    if how == "upper_only":
        assert found[("grad", "B")].side == UPPER
    else:
        assert ("grad", "B") not in found


@pytest.mark.parametrize("reader", ["stop_gradient", "act_then_stop_gradient"])
def test_a_reader_sending_no_gradient_leaves_the_independence_reading_two_sided(reader):
    """B's two-sided independence reading (above) is unchanged by a reader that sends B no gradient: one cutting its
    input (a stop_gradient, `backward_cuts`) or one whose output gets none (`onset.gradient_reach`)."""
    g = conformance_graph()
    b = g.tensors["B"]
    read = (g.act(g.stop_gradient(b, "sg_B"), "tanh", name="read_B") if reader == "stop_gradient"
            else g.stop_gradient(g.act(b, "tanh", name="read_B"), "sg_B"))
    g.loss(g.linear(read, g.dim("extra"), "W_extra"))
    assert ("grad", "B") not in _init_width(g)


def _readout(zero_init: bool) -> Graph:
    """An MLP whose readout may be zero at init, beside a parameter no loss reads."""
    g = Graph()
    d_in, width = g.dim("in"), g.dim("hidden", width=1)
    h = g.act(g.linear(g.input("x", d_in), width, "W_in"), "relu", name="h")
    g.linear(g.input("x_dead", d_in), width, "W_dead")
    g.loss(g.linear(h, g.dim("out"), "W_out", zero_init=zero_init), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("zero_init", [False, True])
def test_unattained_paths_skip_what_no_gradient_reaches(zero_init):
    """`unattained_paths` reads only what a gradient reaches (`onset.gradient_reach`): never the unreached W_dead or its
    input. Upstream of a zero-init readout the gradient arrives once the readout grows: there it is a live bound, so
    W_in keeps its lr and eps."""
    g = _readout(zero_init)
    d = derive_for(g, ADAM)
    # on the whole graph, its assumptions resolved there (`d`'s are its stepped graph's, W_dead pruned)
    paths = unattained_paths(g, resolve_assumptions(g, Assumptions()), {"W_out"} if zero_init else set())
    weak = {"W_in"} if zero_init else set()
    assert paths.weak == paths.unwitnessed == weak
    assert {t.name for t in paths.tensors} == {t.name for t in paths.unreached} == ({"x", "h", "W_in"} if zero_init
                                                                                    else set())
    assert d.unattained_grads == (frozenset(weak), frozenset({t.name for t in paths.tensors}))
    rule = parameterize(d, ADAM)["W_in"]
    assert d.params["W_in"].mu is not None and rule.lr is not None and rule.eps is not None
