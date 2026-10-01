"""Area Linear: the engine's linear rules compute from the claims in tensor_engine/claims/linear.py.

Per claim: (a) the claim's exponent equals what the current rule computes; (b) changing the claim's coefficient
changes the rule's output (tests marked ``needs rule integration`` fail until the rule is routed through the
claim: the rule must read ``rules.<CLAIM_NAME>``; see the integration snippets in the worker report).
"""
from fractions import Fraction

import pytest

from tensor_engine import Mono, rules
from tensor_engine.claims import (ALIGNED_UPDATE_ACTION, LINEAR_BACKWARD_ADJOINT, LINEAR_BACKWARD_ALIGNED,
                                  LINEAR_BACKWARD_RANDOM, SUM_OF_MEAN_PLUS_NOISE)
from tensor_engine.exponents import mono_max
from tensor_engine.graph import Graph
from tests.models import transformer

F = Fraction


def _with_terms(claim, terms):
    return claim.__class__(**{**claim.__dict__, "terms": terms})


def _linear_ops():
    """Linear ops of a small transformer with different fans (fan_in != fan_out somewhere)."""
    ops = [op for op in transformer(n_layers=1).ops if op.kind == "linear"]
    assert any(Graph.fans(op)[0] != Graph.fans(op)[1] for op in ops)
    return ops


X, G, K = Mono.of(width=F(1, 3)), Mono.of(width=F(-1, 2), depth=F(1, 5)), Mono.of(depth=-1)
SIGMA, GROWN = Mono.of(width=F(-1, 2)), Mono.of(width=F(-1), depth=F(-1, 2))


def test_backward_claims_have_no_extra_terms():
    """One term each, with the coefficients the engine's reading needs: sum of fan_out random terms (CLT: 1/2),
    coherent sum over fan_out for the aligned grown part (the update action with swapped fans)."""
    assert len(LINEAR_BACKWARD_RANDOM.terms) == 1 and len(LINEAR_BACKWARD_ALIGNED.terms) == 1
    assert LINEAR_BACKWARD_ADJOINT.terms == ()
    assert LINEAR_BACKWARD_RANDOM.coef(0, "fan_out") == SUM_OF_MEAN_PLUS_NOISE.coef(1, "size")
    assert LINEAR_BACKWARD_ALIGNED.coef(0, "fan_out") == ALIGNED_UPDATE_ACTION.coef(0, "fan_in")
    for claim, params in [(LINEAR_BACKWARD_RANDOM, ("sigma", "g", "factor")),
                          (LINEAR_BACKWARD_ALIGNED, ("grown", "g", "factor"))]:
        for name in params:
            assert claim.coef(0, name) == 1


def test_claim_exponent_equals_rule_backward_random_part():
    """rules.backward (random part): g + factor + sigma + init_gain(fan_out) is the claim's exponent."""
    for op in _linear_ops():
        _, fo = Graph.fans(op)
        p = rules.ParamScales(SIGMA, None)
        (got,) = rules.backward(op, [X], G, p, K, rules.Assumptions(gradient_scale="init"))
        (claim,) = LINEAR_BACKWARD_RANDOM.exponent(sigma=SIGMA, fan_out=fo, g=G, factor=K)
        assert got == claim, op.output.name


def test_claim_exponent_equals_rule_backward_aligned_part():
    """rules.backward (grown part, aligned update structure; zero init so only the grown part acts):
    g + factor + grown + update_gains(fan_out, fan_in) is the claim's exponent."""
    for op in _linear_ops():
        _, fo = Graph.fans(op)
        p = rules.ParamScales(None, None, GROWN)
        (got,) = rules.backward(op, [X], G, p, K, rules.Assumptions(update_alignment="aligned"))
        (claim,) = LINEAR_BACKWARD_ALIGNED.exponent(grown=GROWN, fan_out=fo, g=G, factor=K)
        assert got == claim, op.output.name


def test_backward_is_the_max_of_both_parts():
    for op in _linear_ops():
        _, fo = Graph.fans(op)
        p = rules.ParamScales(SIGMA, None, GROWN)
        (got,) = rules.backward(op, [X], G, p, K, rules.Assumptions())
        parts = (LINEAR_BACKWARD_RANDOM.exponent(sigma=SIGMA, fan_out=fo, g=G, factor=K)
                 + LINEAR_BACKWARD_ALIGNED.exponent(grown=GROWN, fan_out=fo, g=G, factor=K))
        assert got == mono_max(parts)


# needs rule integration
def test_backward_random_claim_drives_the_rule(monkeypatch):
    op = next(op for op in _linear_ops() if Graph.fans(op)[1] != Mono())
    _, fo = Graph.fans(op)
    p = rules.ParamScales(SIGMA, None)
    a = rules.Assumptions(gradient_scale="init")
    changed = _with_terms(LINEAR_BACKWARD_RANDOM, ((("sigma", F(1)), ("fan_out", F(1, 3)), ("g", F(1)),
                                                    ("factor", F(1))),))
    monkeypatch.setattr(rules, "LINEAR_BACKWARD_RANDOM", changed, raising=False)
    assert rules.backward(op, [X], G, p, K, a) == [SIGMA + fo / 3 + G + K]


# needs rule integration
def test_backward_aligned_claim_drives_the_rule(monkeypatch):
    op = next(op for op in _linear_ops() if Graph.fans(op)[1] != Mono())
    _, fo = Graph.fans(op)
    p = rules.ParamScales(None, None, GROWN)
    changed = _with_terms(LINEAR_BACKWARD_ALIGNED, ((("grown", F(1)), ("fan_out", F(1, 2)), ("g", F(1)),
                                                     ("factor", F(1))),))
    monkeypatch.setattr(rules, "LINEAR_BACKWARD_ALIGNED", changed, raising=False)
    assert rules.backward(op, [X], G, p, K, rules.Assumptions()) == [GROWN + fo / 2 + G + K]
