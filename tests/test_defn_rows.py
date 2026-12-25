"""Normaliser facts at the term, graph and executed-kernel boundaries."""
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import SGD, Assumptions, Graph, Mono, core, derive, derive_for, parameterize
from tensor_engine.assumptions import KEY_COUNT_SCORE_RATE
from tensor_engine.defn import rows, term as t
from tensor_engine.defn.memo import term_for
from tensor_engine.defn.queries import composed_moment
from tensor_engine.defn.rows import candidate
from tensor_engine.defn.run import interpret
from tensor_engine.errors import DerivationError, FrontendError
from tensor_engine.frontend import trace
from tensor_engine.graph import AVERAGED
from tensor_engine.model_zoo.models import attention_block
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.parameterization import PRODUCT_COEFFICIENTS, rule_for
from tensor_engine.primitives import of
from tensor_engine.primitives.base import UNIT, count_rate_stated, weights_logits
from tensor_engine.primitives.route import moe_block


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


@pytest.mark.parametrize("model", [_per_key_softmax, _feature_softmax])
@pytest.mark.parametrize("spelling", _RESPELLINGS)
def test_a_respelled_softmax_derives_as_the_canonical_one(monkeypatch, model, spelling):
    """The core reads the row through its product laws (`rowAt`), and every term reading sees the certified spelling."""
    expected = _derived(model()[0])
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


def _number(v):
    return t.Const((), v)


# exact softmaxes e / total with no quotient: the core's row reading has none of them (`rowAt`)
_UNREAD_SOFTMAXES = {
    "root of a square": lambda e, total: t.co("mul", e, t.co("rsqrt", t.co("sq", total))),
    "two roots": lambda e, total: t.co("mul", t.co("mul", e, t.co("rsqrt", total)), t.co("rsqrt", total)),
    "squared root": lambda e, total: t.co("mul", e, t.co("sq", t.co("rsqrt", total))),
    "negated log": lambda e, total: t.co("mul", e, t.co("exp", t.co("neg", t.co("log", total)))),
    "added log": lambda e, total: t.co("exp", t.co("add", e.args[0], t.co("neg", t.co("log", total)))),
    "inverse of the inverse ratio": lambda e, total: t.co("reciprocal", t.co("mul", total, t.co("reciprocal", e))),
}


def _normalisers(x):
    axis = x.labels[-1]

    def total(e):
        return t.red("sum", (axis,), e)

    def exp():
        return t.co("exp", x)
    mask, top = t.pred(("<=", x.labels[1], axis)), t.Sel(x.labels, x, axis, 2)
    two = t.co("pow", _number(2.), x)
    masked = t.co("where", mask, exp(), _number(0.))
    soft = t.co("softplus", x)
    square = t.red("mean", (axis,), t.co("sq", x))
    return {
        "softmax": t.softmax(x, axis),
        **{k: f(exp(), total(exp())) for k, f in _UNREAD_SOFTMAXES.items()},
        "literal base": t.co("div", two, total(two)),
        "literal base, reciprocal": t.co("mul", two, t.co("reciprocal", total(two))),
        "square root": t.co("div", t.co("sqrt", exp()), total(t.co("sqrt", exp()))),
        "masked": t.co("div", t.co("mul", exp(), mask), total(t.co("mul", exp(), mask))),
        "masked, reciprocal": t.co("mul", t.co("mul", exp(), mask), t.co("reciprocal", total(t.co("mul", mask, exp())))),
        "top-k": t.co("div", t.co("mul", exp(), top), total(t.co("mul", exp(), top))),
        "top-k, negative power": t.co("mul", t.co("mul", exp(), top),
                                      t.co("pow", total(t.co("mul", exp(), top)), _number(-1))),
        "where": t.co("div", masked, total(masked)),
        "where, reciprocal": t.co("mul", masked, t.co("reciprocal", t.co("add", total(masked), _number(1e-6)))),
        "sigmoid weights": t.co("div", t.co("sigmoid", x), total(t.co("sigmoid", x))),
        "softplus weights": t.co("mul", soft, t.co("reciprocal", total(soft))),
        "squares over their sum": t.co("sq", t.co("mul", x, t.co("rsqrt", total(t.co("sq", x))))),
        "log-sum-exp": t.co("exp", t.co("sub", x, t.co("log", total(exp())))),
        "reciprocal first": t.co("mul", t.co("reciprocal", total(exp())), exp()),
        "negative power": t.co("mul", exp(), t.co("pow", total(exp()), _number(-1))),
        # not weight rows, and not proved so: an exponential beside a singular node, a sum inverted to a full power
        "exp over another sum": t.co("div", exp(), total(x)),
        "exp beside a norm": t.co("mul", exp(), t.co("rsqrt", t.co("add", square, _number(1e-6)))),
        "softplus, spelled": t.co("log", t.co("add", _number(1.), exp())),
        "inverse of a sum of squares": t.co("mul", x, t.co("pow", t.red("mean", (axis,), t.co("mul", x, x)), _number(-1))),
        "inverse of an unknown function of a sum": t.co("mul", x, t.co("reciprocal", t.co("tanh", total(soft)))),
        "inverse of an unknown function of the scores": t.co("reciprocal", soft),    # x is another op's contraction
    }


def _others(x):
    """Proved no weight row: the sums are inverted to less than a full power, or what is inverted is no sum of entries."""
    axis = x.labels[-1]
    square = t.red("mean", (axis,), t.co("sq", x))
    centred = t.co("sub", x, t.red("mean", (axis,), x))
    count = t.red("sum", (axis,), t.pred(("<=", x.labels[1], axis)))
    return {
        "rms norm": t.co("mul", x, t.co("rsqrt", t.co("add", square, _number(1e-6)))),
        "layer norm": t.co("mul", centred, t.co("rsqrt", t.co("add", t.red("mean", (axis,), t.co("sq", centred)),
                                                              _number(1e-6)))),
        "l2 normalize": t.co("div", x, t.co("max", t.co("sqrt", t.red("sum", (axis,), t.co("sq", x))), _number(1e-12))),
        "quotient by a norm": t.co("div", x, t.co("sqrt", t.red("sum", (axis,), t.co("mul", x, x)))),
        "mean over a count": t.co("div", t.red("sum", (axis,), x), count),
        "quotient by a literal": t.co("div", t.co("softplus", x), _number(3.)),
    }


def _scores():
    """A softmax over untrained scores, and its input as its term reads it."""
    g = Graph()
    x = g.input("x", g.dim("d"), encoding="dense")
    op = g.softmax(g.contract(x, x, x.dims, "scores"), "weights", mask="none").producer
    return op, of(op).defn(op).out.args[0].args[0].args[0]


@pytest.mark.parametrize("form", [*_normalisers(_scores()[1]), *_others(_scores()[1])])
def test_a_term_not_proved_free_of_weight_rows_keeps_the_premise_and_the_refusal(monkeypatch, form):
    """A rule's term in each spelling: the core reads the plain softmax (untrained logits: no premise); every other
    term the structure does not prove free of a weight row keeps the score-rate premise and the weights refusal."""
    op, x = _scores()
    proved = form in _others(x)
    definition = t.Defn({**_normalisers(x), **_others(x)}[form])
    monkeypatch.setattr(type(of(op)), "defn", lambda self, op: definition)
    assert candidate(op, definition) != proved
    if proved or form == "softmax":
        assert KEY_COUNT_SCORE_RATE not in count_rate_stated(op)
        assert weights_logits(op.output) == (None if proved else op.inputs[0])
    else:
        assert KEY_COUNT_SCORE_RATE in count_rate_stated(op)
        with pytest.raises(DerivationError, match="unknown weight row"):
            weights_logits(op.output)


@pytest.mark.parametrize("normalize", [True, False])
def test_a_renormalised_top_k_route_states_the_score_rate(normalize):
    """The shipped router's s * sel / (sum(s * sel) + eps) is a weight row (unread by the core); unnormalised it is not."""
    op = next(o for o in moe_block(normalize=normalize).ops if o.kind == "route")
    assert (KEY_COUNT_SCORE_RATE in count_rate_stated(op)) == normalize


def _split(monkeypatch, divisor, weight):
    """An op reading bounded entries h, e = exp(h) and another op's output, whose term is ``divisor(h)``, with term
    ``weight(h, e, that output)``."""
    g = Graph()
    vocab, d, experts = g.dim("vocab"), g.dim("d", width=1), g.dim("experts", base_size=4, experts=1)
    h = g.act(g.linear(g.linear(g.input("tokens", vocab), d, "embed"), experts, "W_router"), "tanh", "bounded")
    e, made = g.act(h, "exp", "e"), g.act(h, "tanh", "divisor")
    definition = t.Defn(divisor(t.Input((t.B, t.P, *t.features(h.dims)), 0)))
    monkeypatch.setattr(rows, "term_for", lambda rule, p: definition if p is made.producer else term_for(rule, p))
    op = SimpleNamespace(inputs=(h, e, made))
    x, y = (t.Input((t.B, t.P, *t.features(v.dims)), i) for i, v in enumerate((h, e)))
    return candidate(op, t.Defn(weight(x, y, t.Input((t.B, t.P), 2))))


def _sum_exp(x):
    return t.red("sum", x.labels[-1:], t.co("exp", x))


@pytest.mark.parametrize("divisor, weight, expected", [
    (_sum_exp, lambda h, e, s: t.co("mul", e, t.co("reciprocal", s)), True),
    (_sum_exp, lambda h, e, s: t.co("mul", t.co("softplus", h), t.co("pow", s, _number(-1))), True),
    (lambda x: t.co("log", _sum_exp(x)), lambda h, e, s: t.co("exp", t.co("sub", h, s)), True),
    (lambda x: t.co("log", _sum_exp(x)), lambda h, e, s: t.co("pow", _number(2.), t.co("sub", h, s)), True),
    (lambda x: t.co("sqrt", t.red("sum", x.labels[-1:], t.co("sq", x))),
     lambda h, e, s: t.co("mul", h, t.co("reciprocal", s)), False),
], ids=["sum", "sum, another numerator", "log-sum-exp", "log-sum, literal base", "norm"])
def test_a_divisor_made_by_another_op_is_read_through_its_producer(monkeypatch, divisor, weight, expected):
    """A split definition: the sum a row divides by is another op's output, read below the inverting node."""
    assert _split(monkeypatch, divisor, weight) == expected


class _HandSoftmax(nn.Module):
    def __init__(self, width, form):
        super().__init__()
        self.form = form
        self.embed = nn.Embedding(32, width)
        self.router = nn.Linear(width, 4, bias=False)
        self.head = nn.Linear(4, 32, bias=False)

    def forward(self, tokens):
        h = self.embed(tokens)
        z = self.router(F.rms_norm(h, h.shape[-1:]))
        if self.form == "literal base":
            e = 2.0 ** z
            return self.head(e / e.sum(-1, keepdim=True))
        if self.form == "split":
            e = z.exp()
            return self.head(e * e.sum(-1, keepdim=True).reciprocal())
        return self.head(F.log_softmax(z, -1).exp())


@pytest.mark.parametrize("form, refusal", [("literal base", r"Co\(exp\).*need a bounded range law"),
                                           ("split", "reciprocal does not handle"),
                                           ("log-sum-exp", "_log_softmax.*has no scalar law")])
def test_a_traced_hand_softmax_is_refused_before_any_derivation(form, refusal):
    """No traced spelling of a normaliser reaches `derive_for` with the row analysis skipped."""
    with pytest.raises(FrontendError, match=refusal):
        trace(lambda width: _HandSoftmax(width, form), lambda _m: (torch.randint(0, 32, (2, 4)),), (8, 16),
              {"tokens": "BT"})
