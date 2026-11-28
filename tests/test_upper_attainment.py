"""An UPPER claim's reading is unattained where its ATTAINS entries say so (`attainment.Unattained`): the backward cut
that makes gradients one-sided, and the attained change that leaves out the unattained terms."""
from dataclasses import replace

import pytest

from tensor_engine import ADAM, derive_for
from tensor_engine.assumptions import GradientScale
from tensor_engine.bounds import UPPER, bounds
from tensor_engine.claims.attainment import attains_table
from tensor_engine.model_zoo.models import mlp
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.solve import evaluate_resolved


@pytest.mark.parametrize("act, how, weak", [("gelu_tanh", "upper_only", {"W_in", "W_h1"}),
                                            ("relu6", "upper_only", {"W_in", "W_h1"}), ("relu", "lower", set())])
def test_upper_backward_cuts_the_upstream_gradient(act, how, weak):
    """The first layer's gradient flows through both activations' backward (`act_backward`): gelu_tanh's and relu6's
    entries are upper_only, so the weights upstream of an activation read one-sided coefficients; relu's is a lower
    bound (`act_backward_lower`), so none does."""
    assert attains_table()[("act", "backward", "act_backward", 0, f"{act}: in0: g")][0] == how
    d = derive_for(mlp(2, act, biases=False), ADAM)
    assert d.unattained_grads[0] == weak
    stated = [s for s in d.stated if s.name == "one-sided gradient coefficients"]
    assert all(f"{name}: " in stated[0].statement for name in weak) if weak else not stated


@pytest.mark.parametrize("act, how", [("relu", "upper_only"), ("identity", "exact")])
def test_attained_change_excludes_the_unattained_act_term(act, how):
    """An activation's change is its `act_lipschitz` term on the input's change: relu's entry is upper_only, so the
    attained change leaves it out (none is left) and it bounds the rest; the identity's is exact. Both backward entries
    are attained, so the input layer's change is."""
    assert attains_table()[("act", "delta", "act_lipschitz", 0, f"{act}: dx0")][0] == how
    d = derive_for(mlp(2, act, biases=False), ADAM)
    assert d.attained_delta["W_in"] == d.delta["W_in"]
    if how == "exact":
        assert d.attained_delta["h0"] == d.delta["h0"]
    else:
        assert d.attained_delta.get("h0") is None and d.unattained_delta["h0"] == d.delta["h0"]


def _init_width(g):
    d = derive_for(g, ADAM, init_independent_of=())
    init = evaluate_resolved(g, d.scales, replace(d.assumptions, gradient_scale=GradientScale.INIT),
                             d.evaluated_factors)
    return bounds(d, init, "width", None)


@pytest.mark.parametrize("act, how", [("relu6", "upper_only"), ("relu", "lower")])
def test_an_independence_reading_needs_every_other_cut_of_its_reader_counted(act, how):
    """The mixing B's gradient reads `COEFFICIENT_GRADIENT` (counted, discounted at init along width: two-sided there,
    `bound_types._independence_counts`). A second reader of B whose backward entry is upper_only (relu6's `act_backward`)
    cuts it by an uncounted source, so the reading is an upper bound; an attained one (relu's) leaves it two-sided."""
    assert ("grad", "B") not in _init_width(conformance_graph())
    assert attains_table()[("act", "backward", "act_backward", 0, f"{act}: in0: g")][0] == how
    g = conformance_graph()
    g.loss(g.linear(g.act(g.tensors["B"], act, name="read_B"), g.dim("extra"), "W_extra"))
    found = _init_width(g)
    if how == "upper_only":
        assert found[("grad", "B")].side == UPPER
    else:
        assert ("grad", "B") not in found
