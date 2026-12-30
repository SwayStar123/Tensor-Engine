"""Normaliser facts at the term, graph and executed-kernel boundaries."""
from types import SimpleNamespace

import pytest
import torch

from tensor_engine import SGD, Assumptions, Graph, Mono, core, derive, derive_for, parameterize
from tensor_engine.assumptions import KEY_COUNT_SCORE_RATE
from tensor_engine.defn import term as t
from tensor_engine.defn.queries import composed_moment
from tensor_engine.defn.run import interpret
from tensor_engine.errors import DerivationError
from tensor_engine.graph import AVERAGED
from tensor_engine.model_zoo.models import attention_block
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.parameterization import PRODUCT_COEFFICIENTS, rule_for
from tensor_engine.primitives import of
from tensor_engine.primitives.base import UNIT, count_rate_stated


def test_without_logit_evidence_attention_cannot_substitute_the_probability_scale(monkeypatch):
    g = attention_block(grow="head_dim", seq=Mono.of(width=2), vocab=Mono.of(width=3))
    a = Assumptions(mean_collisions=(), value_independence="1",
                    init_coherent=((g.tensors["attn"], (AVERAGED,)),), across_overlaps=(("attn", Mono()),))
    d = derive(g, a)
    assert d.forward["attn"] - d.forward["W_v"] == d.forward["scores"] == Mono.of(width="-1/2")
    core.clear_cache()
    monkeypatch.setattr(core, "_LIB", None)
    with pytest.raises(DerivationError, match="verified source of the weights' logits"):
        derive(g, a)


def test_an_interpolated_broadcast_reads_its_branch_scale():
    g = Graph()
    d = g.dim("d", base_size=3)
    x = g.stream(g.input("x", d, encoding="dense"), "s", depth=Mono())
    b = g.input("b", d, encoding="dense")
    x.layout = ("batch", g.counts.seq, d)
    b.layout = ("batch", d)
    op = g.residual(x, b, "res", normalized="step").producer
    assert of(op).eps_moment(op, [Mono(), Mono.of(width=-1)], [None, None]) == (
        Mono.of(width=-2), 1e-12, UNIT)


def test_a_padded_mixture_has_no_source_floor():
    g = Graph()
    x = g.input("x", g.dim("d"), encoding="dense")
    op = g.depth_read(g.depth_stack(x, "stack"), "read").producer
    out = of(op).defn(op).out
    values = out.args[1]
    axis = values.labels[2]
    padded = t.move(values.labels, t.Aff(axis, axis, lo=1), values)
    square = t.red("mean", values.labels[3:], t.co("sq", padded))
    keys = t.co("mul", padded, t.co("rsqrt", t.co("add", square, t.Const((), 1e-6))))
    weights = t.softmax(t.red("sum", values.labels[3:], keys), axis)
    bad = t.ein(out.labels, weights, padded)
    assert composed_moment(out, op, [Mono()]) is not None
    assert composed_moment(bad, op, [Mono()]) is None


@pytest.mark.parametrize("plant", ["negate twice", "square", "ineligible maximum"])
def test_a_mask_cannot_be_laundered_into_a_positive_window(monkeypatch, plant):
    g = Graph()
    d = g.dim("d", base_size=2)
    x, z = (g.input(name, d, encoding="dense") for name in ("x", "z"))
    op = g.pool(x, z, g.dim("block", base_size=2), "pool", bias=False).producer
    rule = of(op)
    assert rule.forward_zero(op, [True, False], None)
    out = rule.defn(op).out
    weights, values = out.arg.args
    scores = weights.args[0].args[0].args[0]
    axis, = out.over
    never = t.pred(("<", axis, axis))
    if plant == "ineligible maximum":
        maximum = t.red("max", (axis,), scores, first=never)
        e = t.co("exp", t.co("sub", scores, t.Stop(maximum)))
        weights = t.co("div", e, t.red("sum", (axis,), e))
    else:
        hidden = t.co("where", never, scores, t.Const((), -torch.inf))
        z = t.co("sq", hidden) if plant == "square" else t.co("neg", t.co("neg", hidden))
        weights = t.softmax(z, axis)
    bad = t.Defn(t.red("sum", (axis,), t.co("mul", weights, values)))
    ctx = SimpleNamespace(size=lambda dim: dim.base_size, dtype=torch.float64)
    xs = [torch.zeros(1, 2, 2), torch.ones(1, 2, 2)]
    assert interpret(bad, op, xs, None, ctx).isnan().all()
    monkeypatch.setattr(type(rule), "defn", lambda self, op: bad)
    assert not rule.divisor_nonzero(op, [True, False])
    assert not rule.forward_zero(op, [True, False], None)


def test_a_fold_write_defeats_the_singleton_even_without_a_role(monkeypatch):
    g = Graph()
    x = g.input("x", g.dim("d"), encoding="dense")
    stack = g.depth_stack(x, "stack")
    op = g.depth_read(stack, "read").producer
    assert of(op).flat_at(op, [None], g)[1]
    push = g.depth_push(stack, x, "write").producer
    monkeypatch.setattr(type(of(push)), "stream_role", None)
    assert not of(op).flat_at(op, [None], g)[1]


def test_common_scalar_and_nonconstant_table_have_different_row_directions(monkeypatch):
    g = Graph()
    x = g.input("x", g.dim("d", base_size=2), encoding="dense")
    op = g.scale(x, Mono()).producer
    rule = of(op)
    arg = rule.defn(op).out.args[0]
    for gain, kept in ((t.Const((), -2), True), (t.Const((), 0), False),
                       (t.Const(arg.labels, torch.tensor([1., -1.])), False)):
        definition = t.Defn(t.co("mul", arg, gain))
        monkeypatch.setattr(type(rule), "defn", lambda self, op: definition)
        assert rule.row_multiple(op, x.dims) is kept


def test_unknown_row_analysis_keeps_the_score_rate(monkeypatch):
    g = Graph()
    x = g.input("x", g.dim("d"), encoding="dense")
    scores = g.contract(x, x, x.dims, "scores")
    op = g.softmax(scores, "weights", mask="none").producer
    rule = of(op)
    assert not count_rate_stated(op)
    out = rule.defn(op).out
    z = out.args[0].args[0].args[0]
    axis, = out.args[1].over
    pair = t.co("add", out, t.softmax(z, axis))
    monkeypatch.setattr(type(rule), "defn", lambda self, op: t.Defn(pair))
    assert KEY_COUNT_SCORE_RATE in count_rate_stated(op)


def test_order_requires_a_shared_shift_and_divisor(monkeypatch):
    g = Graph()
    d = g.dim("d", base_size=2)
    x = g.input("x", d, encoding="dense")
    op = g.gain(x, "w", (d,)).producer
    rule = of(op)
    axis = t.feature(d)
    scores = t.Input((axis,), 0)
    z = torch.tensor([0., 1.])
    for sink, w in ((t.Param((), start=rule.initial), torch.tensor(0.)),
                    (t.Param((axis,), start=rule.initial), torch.tensor([0., 20.]))):
        definition = t.Defn(t.softmax(scores, axis, sink=sink))
        monkeypatch.setattr(type(rule), "defn", lambda self, op: definition)
        y = interpret(definition, op, [z], w, None)
        assert bool(y[0] < y[1]) == (not sink.labels)
        assert rule.order_preserving(op, d) == bool(y[0] < y[1])


_RESPELLINGS = {
    "pow": lambda e, total: t.co("mul", e, t.co("pow", total, t.Const((), -1))),
    "reciprocal": lambda e, total: t.co("mul", t.co("reciprocal", total), e),
    "log": lambda e, total: t.co("exp", t.co("sub", e.args[0], t.co("log", total))),
}


def _per_key_softmax():
    g = Graph(seq=Mono.of(seq=1))
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = g.dim("heads", width=1), g.dim("head_dim")
    h = g.linear(g.input("tokens", vocab), d, "embed")
    weights = g.softmax(g.linear(h, heads, "W_score"), "probs", mask="none")
    pooled = g.attend(weights, g.linear(h, (heads, head_dim), "W_v"), "pool")
    g.loss(g.linear(g.reshape(pooled, (d,), "merge"), vocab, "unembed"), CROSS_ENTROPY)
    return g, weights.producer


def _feature_softmax():
    g = Graph()
    vocab, d, experts = g.dim("vocab"), g.dim("d", width=1), g.dim("experts", base_size=4, experts=1)
    x = g.linear(g.input("tokens", vocab), d, "embed")
    p = g.feature_softmax(g.linear(x, experts, "W_router"), experts, "p")
    g.loss(g.linear(p, vocab, "W_out"))
    return g, p.producer


def _respell(monkeypatch, op, spelling):
    canonical = type(of(op)).defn
    monkeypatch.setattr(type(of(op)), "defn",
                        lambda self, op: t.Defn(_RESPELLINGS[spelling](*canonical(self, op).out.args)))


def _derived(g):
    d = derive_for(g, SGD)
    rules = parameterize(d, SGD)
    coefficients = {name: [getattr(rule_for(rules, name, trainable=True), f) for f in PRODUCT_COEFFICIENTS]
                    for name in g.params}
    return coefficients, sorted(map(str, d.stated))


@pytest.fixture(scope="module", params=[_per_key_softmax, _feature_softmax])
def canonical_row(request):
    model = request.param
    return model, _derived(model()[0])


@pytest.mark.parametrize("spelling", _RESPELLINGS)
def test_a_respelled_softmax_derives_as_the_canonical_one(monkeypatch, canonical_row, spelling):
    """The core reads the row through its product laws (`rowAt`), and every term reading sees the certified spelling."""
    model, expected = canonical_row
    _respell(monkeypatch, model()[1], spelling)
    assert _derived(model()[0]) == expected


@pytest.mark.parametrize("spelling", _RESPELLINGS)
def test_without_the_core_a_respelled_attention_softmax_refuses_as_the_canonical_one(monkeypatch, spelling):
    """The canonical refusal: `test_without_logit_evidence_attention_cannot_substitute_the_probability_scale`."""
    g, op = _per_key_softmax()
    _respell(monkeypatch, op, spelling)
    core.clear_cache()
    monkeypatch.setattr(core, "_LIB", None)
    with pytest.raises(DerivationError, match="verified core unavailable: .*verified source of the weights' logits"):
        derive_for(g, SGD)
