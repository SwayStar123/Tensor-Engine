"""An UPPER claim's reading is unattained where its ATTAINS entries say so (`attainment.Unattained`): the backward cut
that makes gradients one-sided, and the attained change that leaves out the unattained terms."""
import pytest

from tensor_engine import ADAM, derive_for
from tensor_engine.claims import CLAIMS
from tensor_engine.claims.attainment import attains_table
from tensor_engine.claims.core import Bounds
from tensor_engine.model_zoo.models import mlp

ATTAINED = ("exact", "lower")


def _attained(direction: str, claim: str, role: str) -> bool:
    assert CLAIMS[claim].bounds is Bounds.UPPER and not CLAIMS[claim].unattained
    return attains_table()[("act", direction, claim, 0, role)][0] in ATTAINED


@pytest.mark.parametrize("act", ["gelu_tanh", "relu6", "relu"])
def test_upper_backward_cuts_the_upstream_gradient(act):
    """The first layer's gradient flows through both activations' backward (act_backward): where its entry is
    upper_only the weights upstream of an activation read one-sided coefficients, where a lower bound attains it not."""
    d = derive_for(mlp(2, act, biases=False), ADAM)
    weak = set() if _attained("backward", "act_backward", f"{act}: in0: g") else {"W_in", "W_h1"}
    assert d.unattained_grads[0] == weak
    stated = [s for s in d.stated if s.name == "one-sided gradient coefficients"]
    assert all(f"{name}: " in stated[0].statement for name in weak) if weak else not stated


@pytest.mark.parametrize("act", ["relu", "identity"])
def test_attained_change_excludes_the_unattained_act_term(act):
    """An activation's change is its act_lipschitz term on the input's change (attained: the identity's, an exact
    row); where that term is upper_only the attained change leaves it out (none is left) and it bounds the rest. Both
    backward entries are attained, so the input layer's change is."""
    assert _attained("backward", "act_backward", f"{act}: in0: g")
    d = derive_for(mlp(2, act, biases=False), ADAM)
    assert d.attained_delta["W_in"] == d.delta["W_in"]
    if _attained("delta", "act_lipschitz", f"{act}: dx0"):
        assert d.attained_delta["h0"] == d.delta["h0"]
    else:
        assert d.attained_delta.get("h0") is None and d.unattained_delta["h0"] == d.delta["h0"]


def test_an_independence_reading_needs_every_other_cut_of_its_reader_counted(monkeypatch):
    """The mixing B's gradient reads `COEFFICIENT_GRADIENT` (counted, discounted at init along width: two-sided there,
    `bounds._independence_reading`). Another unattained source on the same reader edge (here an upper-only term of
    an UPPER claim read for B) makes that reading an upper bound too."""
    from dataclasses import replace

    from tensor_engine.bounds import UPPER, bounds
    from tensor_engine.claims import attainment
    from tensor_engine.primitives.hyper_residual import conformance_graph
    from tensor_engine.assumptions import GradientScale
    from tensor_engine.solve import evaluate_resolved

    def init_width(g):
        d = derive_for(g, ADAM, init_independent_of=())
        init = evaluate_resolved(g, d.scales, replace(d.assumptions, gradient_scale=GradientScale.INIT),
                                 d.evaluated_factors)
        return bounds(d, init, "width", None)
    g = conformance_graph()
    assert ("grad", "B") not in init_width(g)
    (op,) = (op for op in g.ops if op.kind == "hyper_residual")
    upper = attainment.Unattained.upper

    def extra(self, claim, at, direction):         # an uncounted cut of the same edge (op, B)
        found = upper(self, claim, at, direction)
        if at is op and direction == "backward" and claim.name == "weighted_sum_orthogonal":
            found |= {attainment.Key(op.kind, direction, claim.name, 0, "in1: g+x0")}
        return found
    monkeypatch.setattr(attainment.Unattained, "upper", extra)
    assert init_width(g)[("grad", "B")].side == UPPER
