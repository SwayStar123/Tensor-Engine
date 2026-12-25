"""context_count: along a growing seq, a stepped parameter whose cotangent mixes positions has its step refused where
seq moves (its other axes and its forward kept); the others read the declared count, stated."""
from fractions import Fraction

import pytest

from tensor_engine import ADAM, CROSS_ENTROPY, Graph, derive_for, parameterize
from tensor_engine import context_count as cc
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import Envelope, Mono
from tensor_engine.graph import DENSE
from tensor_engine.parameterization import STEP_FIELDS, require_branch

SEQ, FIXED = Mono.of(seq=1), Mono()


def _block(positions, uses, *, shared=False):
    """The pre-norm causal attention block; ``shared``: one projection giving both keys and values."""
    g = Graph(seq=SEQ, positions=positions, uses=uses)
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = g.dim("heads"), g.dim("head_dim", width=1)
    h = g.input("x", d, encoding=DENSE)
    a = g.norm(h, "ln")
    if shared:
        q, k = (g.linear(a, (heads, head_dim), name) for name in ("W_q", "W_kv"))
        v = k
    else:
        q, k, v = (g.linear(a, (heads, head_dim), f"W_{c}") for c in "qkv")
    scores = g.contract(q, k, over=head_dim, name="scores", scale=None, free_axes=("width",))
    o = g.linear(g.reshape(g.attend(g.softmax(scores, "probs", mask="causal"), v, "attn"), (d,), "merge"), d, "W_o")
    g.loss(g.linear(g.norm(g.add(h, o, "res"), "ln_f", kind="layer"), vocab, "unembed"), CROSS_ENTROPY)
    return g


def test_every_parameter_a_mixing_read_reaches_is_limited_along_seq_and_only_those():
    growth, mixed = cc.context_reading(_block(SEQ, SEQ))
    assert growth == SEQ
    assert set(mixed) == {"ln", "W_k", "W_v"}       # the gain reaches both through q, k and v
    assert "key side at scores" in mixed["W_k"] and "across positions at attn" in mixed["W_v"]


def test_a_projection_shared_by_keys_and_values_is_limited_through_both_reads():
    why = cc.context_reading(_block(SEQ, SEQ, shared=True))[1]["W_kv"]
    assert "key side at scores" in why and "across positions at attn" in why


def test_a_fixed_context_reads_no_context_rule():
    g = Graph()
    d_model = g.dim("d_model", width=1)
    g.loss(g.linear(g.input("x", d_model, encoding=DENSE), d_model, "W"), CROSS_ENTROPY)
    assert cc.context_reading(g) == (Mono(), {})


@pytest.mark.parametrize("positions", [SEQ, FIXED])
def test_a_limited_step_keeps_its_exponents_and_is_refused_only_where_seq_moves(positions):
    g = _block(positions, SEQ)
    rules = parameterize(derive_for(g, ADAM), ADAM)
    key, query = rules["W_k"], rules["W_q"]
    assert key.lr == query.lr and query.lr.at({"seq": Fraction(1), "width": Fraction(1)}) == (
        -1 if positions == FIXED else Fraction(-1, 2))       # min(seq^1/2 n^-1, n^-1/2) with the declared P_eff = seq
    assert key.init_std == query.init_std and not key.refused and not query.step_limits
    assert [limit.growth for limit in key.step_limits] == [SEQ]
    require_branch(key, {"width": 4.0}, STEP_FIELDS)                     # width alone: its step holds
    require_branch(key, {"width": 4.0, "seq": 8.0}, ("init_std",))       # its forward holds where seq moves
    with pytest.raises(DerivationError, match="key side"):
        require_branch(key, {"width": 4.0, "seq": 8.0}, STEP_FIELDS)
    require_branch(query, {"width": 4.0, "seq": 8.0}, STEP_FIELDS)


def test_the_declared_count_is_stated_only_where_a_step_reads_seq_and_the_clocks_where_there_are_clocks():
    for positions in (SEQ, FIXED):
        rules = parameterize(derive_for(_block(positions, SEQ), ADAM), ADAM)
        for rule in rules.values():
            reads = any(isinstance(c, Mono | Envelope) and "seq" in c.axes for c in (rule.lr, rule.eps, rule.weight_decay))
            assert (cc.CONTEXT_JOINT_COUNT in rule.assumes) == (cc.CONTEXT_IN_BATCH in rule.assumes) == (
                reads and not rule.step_limits)
            assert (cc.CONTEXT_CLOCKS in rule.assumes) == (rule.lr is not None)
        assert cc.CONTEXT_JOINT_COUNT in rules["W_q"].assumes and cc.CONTEXT_JOINT_COUNT not in rules["W_k"].assumes
        assert rules["W_k"].one_minus_beta1.at({"seq": Fraction(1)}) == 0       # the clock's seq exponent: not derived
