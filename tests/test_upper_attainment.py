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
