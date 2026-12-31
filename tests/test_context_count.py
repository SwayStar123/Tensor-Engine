"""context_count: along a growing seq, a stepped parameter whose cotangent mixes positions has its step refused where
seq moves (its other axes and its forward kept); the others read the declared count, stated."""
from dataclasses import replace
from fractions import Fraction

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, CROSS_ENTROPY, Graph, derive_for, parameterize
from tensor_engine import context_count as cc
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import Envelope, Mono
from tensor_engine.frontend import trace
from tensor_engine.graph import DENSE
from tensor_engine.parameterization import STEP_FIELDS, require_branch
from tensor_engine.torch_optim import DEFAULT_BETAS

SEQ, FIXED = Mono.of(seq=1), Mono()


def _block(positions, uses, *, shared=False, temperature=False):
    """The pre-norm causal attention block; ``shared``: one projection giving both keys and values; ``temperature``: a
    learned per-head gain on the scores."""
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
    if temperature:
        scores = g.gain(scores, "tempered", (heads,), "temperature")
    o = g.linear(g.reshape(g.attend(g.softmax(scores, "probs", mask="causal"), v, "attn"), (d,), "merge"), d, "W_o")
    g.loss(g.linear(g.norm(g.add(h, o, "res"), "ln_f", kind="layer"), vocab, "unembed"), CROSS_ENTROPY)
    return g


def test_every_parameter_a_mixing_read_reaches_is_limited_along_seq_and_only_those():
    growths, mixed = cc.context_reading(_block(SEQ, SEQ))
    assert growths == (SEQ,)
    assert set(mixed) == {"ln", "W_k", "W_v"}       # the gain reaches both through q, k and v
    assert "key side at scores" in mixed["W_k"] and "across positions at attn" in mixed["W_v"]
    assert "coupling" not in mixed["W_k"]       # the softmax couples one query's keys; a score's query sums them


def test_a_projection_shared_by_keys_and_values_is_limited_through_both_reads():
    why = cc.context_reading(_block(SEQ, SEQ, shared=True))[1]["W_kv"]
    assert "key side at scores" in why and "across positions at attn" in why


def test_a_fixed_context_reads_no_context_rule():
    g = Graph()
    d_model = g.dim("d_model", width=1)
    g.loss(g.linear(g.input("x", d_model, encoding=DENSE), d_model, "W"), CROSS_ENTROPY)
    assert cc.context_reading(g) == ((), {})


@pytest.mark.parametrize("positions", [SEQ, FIXED])
def test_a_limited_step_keeps_its_exponents_and_is_refused_only_where_seq_moves(positions):
    g = _block(positions, SEQ)
    rules = parameterize(derive_for(g, ADAM), ADAM)
    key, query = rules["W_k"], rules["W_q"]
    assert key.lr == query.lr and query.lr.at({"seq": Fraction(1), "width": Fraction(1)}) == (
        -1 if positions == FIXED else Fraction(-1, 2))       # min(seq^1/2 n^-1, n^-1/2) with the declared P_eff = seq
    assert key.init_std == query.init_std and not key.refused and not query.step_limits
    assert [limit.growth for limit in key.step_limits] == [SEQ, -SEQ]
    require_branch(key, {"width": 4.0}, STEP_FIELDS)                     # width alone: its step holds
    require_branch(key, {"width": 4.0, "seq": 8.0}, ("init_std",))       # its forward holds where seq moves
    for seq in (8.0, 0.25):                                              # refused growing and shrinking
        with pytest.raises(DerivationError, match="key side"):
            require_branch(key, {"width": 4.0, "seq": seq}, STEP_FIELDS)
        require_branch(query, {"width": 4.0, "seq": seq}, STEP_FIELDS)
    with pytest.raises(DerivationError, match="key side"):               # a reference off base is refused too
        require_branch(key, {"width": 4.0}, STEP_FIELDS, reference={"seq": 0.5})


def test_a_gain_on_the_scores_is_limited_by_the_softmax_coupling_its_keys_and_the_query_is_not():
    mixed = cc.context_reading(_block(SEQ, SEQ, temperature=True))[1]
    assert "a coupling across keys at probs" in mixed["temperature"] and "W_q" not in mixed


class _Attention(nn.Module):
    """Causal attention traced along width and seq; ``temperature``: a learned scalar on the scores."""
    def __init__(self, width, seq, temperature=False):
        super().__init__()
        self.seq, self.temperature = seq, nn.Parameter(torch.ones(())) if temperature else None
        self.q, self.k, self.v, self.o = (nn.Linear(width, width, bias=False) for _ in range(4))

    def forward(self, x):
        if self.temperature is None:
            return self.o(nn.functional.scaled_dot_product_attention(self.q(x), self.k(x), self.v(x), is_causal=True))
        return self.o(torch.softmax(self.q(x) @ self.k(x).transpose(-1, -2) * self.temperature, -1) @ self.v(x))


def _traced(temperature=False):
    return trace(lambda width, seq: _Attention(width, seq, temperature),
                 lambda m: (torch.randn(2, m.seq, m.q.in_features),), None, {"x": "BTF"},
                 axes={"width": (16, 32), "seq": (4, 8)}, objective=CROSS_ENTROPY)


def test_a_traced_attentions_key_step_is_refused_where_its_seq_extent_moves_and_its_query_is_not():
    traced = _traced()
    assert traced.graph.counts.seq == Mono()             # the trace's seq growth is its input's position extent
    rules = parameterize(derive_for(traced.graph, ADAM), ADAM)
    assert rules["k.weight"].step_limits and not rules["q.weight"].step_limits
    for seq in (8, 2):
        scale = {"width": 16.0, "seq": float(seq)}
        model = _Attention(16, seq)
        traced.init_(model, rules, scale)
        with pytest.raises(DerivationError, match="key side"):
            traced.param_groups(model, rules, scale, 1e-3, 1e-8, optimizer=ADAM, base_betas=DEFAULT_BETAS,
                                reference=traced.bases)
    unlimited = {name: replace(rule, step_limits=()) if name in ("k.weight", "v.weight") else rule
                 for name, rule in rules.items()}     # the query side alone holds where seq moves
    model = _Attention(16, 8)
    traced.init_(model, unlimited, {"width": 16.0, "seq": 8.0})
    assert traced.param_groups(model, unlimited, {"width": 16.0, "seq": 8.0}, 1e-3, 1e-8, optimizer=ADAM,
                               base_betas=DEFAULT_BETAS, reference=traced.bases)


def test_a_traced_temperature_on_the_scores_is_limited_by_the_softmax_coupling():
    mixed = cc.context_reading(_traced(temperature=True).graph)[1]
    assert set(mixed) == {"k.weight", "v.weight", "temperature"}
    assert "a coupling across keys at softmax" in mixed["temperature"]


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


def _stream_block():
    """A pre-norm transformer layer repeated along depth: its stream update feeds the next layer's attention."""
    g = Graph(seq=SEQ, positions=SEQ, uses=SEQ)
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim, d_ff = g.dim("heads"), g.dim("head_dim", width=1), g.dim("d_ff", width=1)
    h = g.stream(g.linear(g.input("tokens", vocab), d, "embed"), "stream", depth=Mono.of(depth=1))
    a = g.norm(h, "ln_attn")
    q, k, v = (g.linear(a, (heads, head_dim), f"W_{c}") for c in "qkv")
    scores = g.contract(q, k, over=head_dim, name="scores", scale=None, free_axes=("width",))
    o = g.attend(g.softmax(scores, "probs", mask="causal"), v, "attn")
    h = g.residual(h, g.linear(g.reshape(o, (d,), "merge"), d, "W_o"), "res_attn")
    h = g.residual(h, g.linear(g.act(g.linear(g.norm(h, "ln_mlp"), d_ff, "W_up"), "gelu", name="act"), d, "W_down"),
                   "res_mlp")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"), CROSS_ENTROPY)
    return g


def test_a_stream_update_reaches_the_next_layers_mixing_reads():
    mixed = cc.context_reading(_stream_block())[1]
    assert {"W_q", "W_o", "ln_mlp", "W_up", "W_down"} <= set(mixed)
    assert "unembed" not in mixed and "ln_f" not in mixed      # read after the last layer, at its own position


def _pooled(positions, uses):
    """A projection pooled over a sequence whose length grows only as the declared P_eff or use count."""
    g = Graph(positions=positions, uses=uses)
    x = g.input("x", g.dim("feature", width=1), encoding=DENSE)
    pooled = g.position_reduce(g.linear(x, g.dim("hidden", width=1), "W"), "pooled", keepdim=True)
    g.loss(g.linear(pooled, g.dim("out"), "head"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("positions,uses", [(SEQ, FIXED), (FIXED, SEQ), (SEQ, Mono.of(seq=1, batch=1))])
def test_a_context_growing_only_as_the_declared_counts_limits_the_pooled_step(positions, uses):
    growths, mixed = cc.context_reading(_pooled(positions, uses))
    assert growths == (SEQ,) and "across positions at pooled" in mixed["W"] and "head" not in mixed


def test_without_the_core_every_trained_parameter_is_limited_along_a_moving_context(monkeypatch):
    from tensor_engine import core
    g = _block(SEQ, SEQ)        # attention's key views need the core to build
    monkeypatch.setattr(core, "_LIB", None)
    mixed = cc.context_reading(g)[1]
    assert set(mixed) == {op.param.name for op in g.ops if op.param is not None and op.param.trainable}
    assert all(core.UNAVAILABLE.name in why for why in mixed.values())
