"""Area Attention: the rules for contract / softmax / attend compute what their claims (tensor_engine/claims/attention.py)
say.

(a) ``test_*_matches_rule``: the claim's exponent reading reproduces what the current rule computes (passes with or
    without the routing change).
(b) ``test_*_drives_rule``: changing the claim's coefficient changes the rule's output, i.e. the rule computes from
    the claim (no literal of its own). These need the rule routing reported with the claims (rules.py importing and
    using the claims) and fail until it is integrated.
"""
from fractions import Fraction as F

import pytest

from tensor_engine import Mono, rules
from tensor_engine.claims import (ATTEND_BACKWARD_PROBS, ATTEND_BACKWARD_VALUES, CONTRACT_BACKWARD_KEYS,
                                  CONTRACT_BACKWARD_QUERIES, CONTRACT_INIT_FORWARD, CONTRACT_SELF_DIAGONAL,
                                  SOFTMAX_DERIVATIVE, SOFTMAX_UNIFORM_INIT)
from tensor_engine.exponents import mono_max
from tensor_engine.graph import Graph, total_size

N = Mono.of(width=1)
X_A, X_B = Mono.of(width=F(1, 2)), Mono.of(width=F(-1, 2))    # distinct input scales, so a and b are told apart
G = Mono.of(width=F(-1))                                         # an output-gradient scale
FACTOR = Mono.of(width=F(-1))

ASSUMPTIONS = [rules.Assumptions(), rules.Assumptions(gradient_scale="init"),
               rules.Assumptions(gradient_scale="init", value_independence="1/2"),
               rules.Assumptions(gradient_scale="init", value_independence="0"),
               rules.Assumptions(value_independence="1/2")]


class _Ctx:
    """Minimal evaluation context for calling a forward/delta rule directly."""
    channel = "shared"

    def __init__(self, assumptions=rules.Assumptions()):
        self.assumptions = assumptions

    def factor(self, op):
        return FACTOR

    def exact(self, op, x):
        return x

    def require_le(self, *args):
        pass

    def emit(self, *args):
        pass


def _op(graph, kind):
    return next(op for op in graph.ops if op.kind == kind)


def _with_terms(claim, terms):
    return claim.__class__(**{**claim.__dict__, "terms": terms})


def _block(self_contract: bool = False) -> Graph:
    """One attention block over a growing number of positions (seq axis) with a width-scaled head_dim, so every
    count the rules use is nontrivial; ``self_contract``: scores = q . q (a self-contraction)."""
    g = Graph(seq=Mono.of(seq=1))
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = g.dim("heads"), g.dim("head_dim", width=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    a = g.norm(h, "ln")
    q, k, v = (g.linear(a, (heads, head_dim), f"W_{c}") for c in "qkv")
    scores = g.contract(q, q if self_contract else k, over=head_dim, name="scores", scale=None)
    o = g.reshape(g.attend(g.softmax(scores, "probs"), v, "attn"), (d,), "merge")
    h = g.add(h, g.linear(o, d, "W_o"), "res")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"))
    return g


def _common(count, a, coherent_otherwise):
    """Relative size (exponent) of the part of a summed operand aligned with the fixed factor, as the rules
    take it: all of it in training, else 1/sqrt(K_eff)."""
    how = "aligned" if a.gradient_scale == "training" else coherent_otherwise
    return -rules._effective_count(count, how) / 2


# ----- (a) the claims reproduce the current rules ------------------------------------------------------------------

def test_contract_forward_matches_rule():
    op = _op(_block(), "contract")
    size = total_size(op.attrs["over"])
    assert size == N
    (claimed,) = CONTRACT_INIT_FORWARD.exponent(a=X_A, b=X_B, size=size, factor=FACTOR)
    assert rules.forward(op, [X_A, X_B], None, _Ctx()) == [claimed]
    assert claimed == X_A + X_B + rules.init_gain(size) + FACTOR


def test_contract_self_forward_matches_rule():
    op = _op(_block(self_contract=True), "contract")
    a, b = op.inputs
    assert a is b
    size = total_size(op.attrs["over"])
    assert size == N
    (claimed,) = CONTRACT_SELF_DIAGONAL.exponent(a=X_A, b=X_A, size=size, factor=FACTOR)
    assert rules.forward(op, [X_A, X_A], None, _Ctx()) == [claimed]
    assert claimed == X_A * 2 + N + FACTOR


def test_softmax_forward_and_delta_match_rule():
    op = _op(_block(), "softmax")
    keys = op.attrs["keys"]
    assert keys == Mono.of(seq=1)
    assert rules.forward(op, [Mono()], None, _Ctx()) == SOFTMAX_UNIFORM_INIT.exponent(keys=keys) == [-keys]
    dx = Mono.of(width=F(-1, 2))
    assert rules.delta(op, [Mono()], [dx], None, _Ctx()) == SOFTMAX_DERIVATIVE.exponent(v=dx, keys=keys)
    assert rules.delta(op, [Mono()], [None], None, _Ctx()) == []


@pytest.mark.parametrize("a", ASSUMPTIONS, ids=lambda a: f"{a.gradient_scale}-beta{a.value_independence}")
def test_softmax_backward_matches_rule(a):
    op = _op(_block(), "softmax")
    assert rules.backward(op, [Mono()], G, None, None, a) == SOFTMAX_DERIVATIVE.exponent(v=G, keys=op.attrs["keys"])


@pytest.mark.parametrize("a", ASSUMPTIONS, ids=lambda a: f"{a.gradient_scale}-beta{a.value_independence}")
def test_contract_backward_matches_rule(a):
    op = _op(_block(), "contract")
    keys = op.attrs["keys"]
    common = _common(keys, a, a.value_independence)
    expected = [mono_max(claim.exponent(grad=G, factor=FACTOR, count=keys, mean=other + common, noise=other))
                for claim, other in ((CONTRACT_BACKWARD_KEYS, X_B), (CONTRACT_BACKWARD_QUERIES, X_A))]
    assert rules.backward(op, [X_A, X_B], G, None, FACTOR, a) == expected


@pytest.mark.parametrize("a", ASSUMPTIONS, ids=lambda a: f"{a.gradient_scale}-beta{a.value_independence}")
def test_attend_backward_matches_rule(a):
    op = _op(_block(), "attend")
    probs, v = op.inputs
    keys, summed = op.attrs["keys"], v.size - probs.size
    d_probs = ATTEND_BACKWARD_PROBS.exponent(grad=G, count=summed, mean=X_B + _common(summed, a, "independent"),
                                             noise=X_B)
    d_values = ATTEND_BACKWARD_VALUES.exponent(weight=X_A, count=keys, mean=G + _common(keys, a, a.value_independence),
                                               noise=G)
    assert rules.backward(op, [X_A, X_B], G, None, None, a) == [mono_max(d_probs), mono_max(d_values)]


def test_backward_regimes():
    """The readings reproduce the rules' two regimes: coherent (training, + count) and independent (init with
    beta = 1, + count/2)."""
    op = _op(_block(), "contract")
    keys = op.attrs["keys"]
    da_train, _ = rules.backward(op, [X_A, X_B], G, None, FACTOR, rules.Assumptions())
    da_init, _ = rules.backward(op, [X_A, X_B], G, None, FACTOR, rules.Assumptions(gradient_scale="init"))
    assert da_train == G + FACTOR + X_B + keys
    assert da_init == G + FACTOR + X_B + keys / 2


# ----- (b) the rules compute from the claims (need the routing in rules.py) -----------------------------------------

# needs rule integration
def test_contract_forward_drives_rule(monkeypatch):
    op = _op(_block(), "contract")
    size = total_size(op.attrs["over"])
    monkeypatch.setattr(rules, "CONTRACT_INIT_FORWARD", _with_terms(
        CONTRACT_INIT_FORWARD, ((("a", F(1)), ("b", F(1)), ("size", F(1, 3)), ("factor", F(1))),)))
    assert rules.forward(op, [X_A, X_B], None, _Ctx()) == [X_A + X_B + size / 3 + FACTOR]
    self_op = _op(_block(self_contract=True), "contract")
    monkeypatch.setattr(rules, "CONTRACT_SELF_DIAGONAL", _with_terms(
        CONTRACT_SELF_DIAGONAL, ((("a", F(1)), ("b", F(1)), ("size", F(2)), ("factor", F(1))),)))
    assert rules.forward(self_op, [X_A, X_A], None, _Ctx()) == [X_A * 2 + N * 2 + FACTOR]


# needs rule integration
def test_softmax_drives_rule(monkeypatch):
    op = _op(_block(), "softmax")
    keys = op.attrs["keys"]
    dx = Mono.of(width=F(-1, 2))
    monkeypatch.setattr(rules, "SOFTMAX_UNIFORM_INIT", _with_terms(SOFTMAX_UNIFORM_INIT, ((("keys", F(-2)),),)))
    monkeypatch.setattr(rules, "SOFTMAX_DERIVATIVE", _with_terms(SOFTMAX_DERIVATIVE,
                                                                 ((("v", F(1)), ("keys", F(-3))),)))
    assert rules.forward(op, [Mono()], None, _Ctx()) == [keys * -2]
    assert rules.delta(op, [Mono()], [dx], None, _Ctx()) == [dx - keys * 3]
    assert rules.backward(op, [Mono()], G, None, None, rules.Assumptions()) == [G - keys * 3]


# needs rule integration
def test_contract_backward_drives_rule(monkeypatch):
    op = _op(_block(), "contract")
    keys = op.attrs["keys"]

    def doubled(claim):          # the coherent term's count coefficient 1 -> 2
        return _with_terms(claim, ((("grad", F(1)), ("factor", F(1)), ("count", F(2)), ("mean", F(1))),
                                   claim.terms[1]))
    monkeypatch.setattr(rules, "CONTRACT_BACKWARD_KEYS", doubled(CONTRACT_BACKWARD_KEYS))
    da, db = rules.backward(op, [X_A, X_B], G, None, FACTOR, rules.Assumptions())
    assert (da, db) == (G + FACTOR + X_B + keys * 2, G + FACTOR + X_A + keys)
    monkeypatch.setattr(rules, "CONTRACT_BACKWARD_QUERIES", doubled(CONTRACT_BACKWARD_QUERIES))
    _, db = rules.backward(op, [X_A, X_B], G, None, FACTOR, rules.Assumptions())
    assert db == G + FACTOR + X_A + keys * 2


# needs rule integration
def test_attend_backward_drives_rule(monkeypatch):
    op = _op(_block(), "attend")
    probs, v = op.inputs
    keys, summed = op.attrs["keys"], v.size - probs.size
    monkeypatch.setattr(rules, "ATTEND_BACKWARD_PROBS", _with_terms(
        ATTEND_BACKWARD_PROBS, ((("grad", F(1)), ("count", F(1)), ("mean", F(1))),
                                (("grad", F(1)), ("count", F(3, 4)), ("noise", F(1))))))
    monkeypatch.setattr(rules, "ATTEND_BACKWARD_VALUES", _with_terms(
        ATTEND_BACKWARD_VALUES, ((("weight", F(1)), ("count", F(2)), ("mean", F(1))),
                                 (("weight", F(1)), ("count", F(1, 2)), ("noise", F(1))))))
    init = rules.Assumptions(gradient_scale="init")
    dp, _ = rules.backward(op, [X_A, X_B], G, None, None, init)
    assert dp == G + X_B + summed * F(3, 4)    # init: the noise term (count 3/4) now dominates the rule's 1/2
    _, dv = rules.backward(op, [X_A, X_B], G, None, None, rules.Assumptions())
    assert dv == G + X_A + keys * 2
