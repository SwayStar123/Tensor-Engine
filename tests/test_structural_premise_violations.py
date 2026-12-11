"""The returned coefficients must not silently rely on a refuted premise."""
import pytest

from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.assumptions import BOUNDED_CENTRED_SHARE, LAYER_NORM_UNCORRELATED, Decision
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import ONE
from tensor_engine.parameterization import rule_for
from tensor_engine.primitives import of
from tensor_engine.primitives.base import UndeclaredSums
from tensor_engine.primitives.residual import UNCORRELATED_WRITES
from tests.plants.premise_violations import model


@pytest.mark.parametrize("written,eps,residue,premise", [
    (False, 0, True, BOUNDED_CENTRED_SHARE),
    (False, 1e-6, True, BOUNDED_CENTRED_SHARE),
    (True, 0, True, UNCORRELATED_WRITES),
    (True, 0, False, UNCORRELATED_WRITES),
])
def test_refuted_premise_refuses_rules(written, eps, residue, premise):
    d = derive_for(model(written=written, eps=eps, residue=residue), ADAM)
    assert premise not in d.stated
    if not written:
        assert LAYER_NORM_UNCORRELATED not in d.stated
    assert any(p.name == premise.name and p.outcome is Decision.FAILED and p.reason.startswith("y:")
               for p in d.decided)
    op = d.graph.tensors["y"].producer
    with pytest.raises(UndeclaredSums, match=premise.name):
        of(op).accumulations(op, d)
    rules = parameterize(d, ADAM)
    for name in ("W_in", "W_out", "step" if written else "y"):
        assert premise not in rules[name].assumes
        with pytest.raises(DerivationError, match=f"refuted premise: {premise.name}"):
            rule_for(rules, name, trainable=True)


@pytest.mark.parametrize("written", [False, True])
def test_equal_scale_remainder_does_not_prove_a_violation(written):
    d = derive_for(model(written=written, shrink=ONE), ADAM)
    assert not d.refuted_premises
    assert not any(rule.refused for rule in parameterize(d, ADAM).values())


def test_refutation_does_not_remove_another_norms_open_premise():
    g = model()
    d_in, d, d_out = g.tensors["data"].dims[0], g.tensors["W_in"].dims[0], g.loss_inputs[0].dims[0]
    x = g.linear(g.input("other", d_in, encoding="dense"), d, "W_clean")
    y = g.norm(x, "clean", kind="layer")
    g.loss(g.linear(y, d_out, "clean_head"), g.objectives[g.loss_inputs[0]])
    d = derive_for(g, ADAM)
    rules = parameterize(d, ADAM)
    assert BOUNDED_CENTRED_SHARE in d.stated
    assert BOUNDED_CENTRED_SHARE in rules["W_clean"].assumes
    assert BOUNDED_CENTRED_SHARE not in rules["W_in"].assumes
    assert not rules["W_clean"].refused
