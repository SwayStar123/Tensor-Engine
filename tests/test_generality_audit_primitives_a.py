"""Generality audit 2, primitives (base .. linear), ids GA2-P-n: strict xfails asserting the general behaviour."""
import pytest

from tensor_engine.errors import DerivationError
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine import ADAM, SGD, Graph, Mono, derive_for, parameterize
from tensor_engine.exponents import ONE, mono_max
from tensor_engine.onset import invariant_params
from tensor_engine.primitives import of
from tensor_engine.primitives.base import SCALE, weight_gradient
from tensor_engine.primitives.route import support_stated


def _homogeneous_ops() -> dict:
    g = Graph()
    d, d2, one, copies = g.dim("d", width=1), g.dim("d2", width=1), g.dim("one", base_size=1), g.dim("copies")
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "linear")
    r = g.act(h, "relu", "relu")
    v = g.gain(r, "vector_gain", dims=(d,))
    m = g.feature_reduce(v, d, one, "mean", "mean", (2,), True)
    e = g.expand(v, (copies, d), "expand", new=(0,))
    g.loss(g.linear(m, d2, "W_m"), CROSS_ENTROPY)
    g.loss(g.linear(g.reshape(e, (g.dim("flat", width=1),), "flat"), d2, "W_e"), CROSS_ENTROPY)
    return {op.output.name: op for op in g.ops}


@pytest.mark.parametrize("name", ["linear", "relu", "vector_gain", "mean", "expand"])
def test_degree_one_position_wise_ops_pass_scale(name):
    """A position-keeping op of degree one in input 0 (its `Rescaling`) passes a per-position rescaling (SCALE) through."""
    op = _homogeneous_ops()[name]
    assert of(op).rescaling(op).degrees.get(0) == 1
    assert SCALE in of(op).derived_invariance(op, frozenset({SCALE}), [frozenset()] * len(op.inputs))[0]


def _linear_attention(memory) -> Graph:
    g = Graph(seq=Mono.of(seq=1))
    d, heads, dk, dv, hv = (g.dim("d", width=1), g.dim("heads"), g.dim("dk", width=1), g.dim("dv", width=1),
                            g.dim("hv", width=1))
    h = g.norm(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in"), "h")
    q, k = (g.norm(g.linear(h, (heads, dk), n), f"{n}_l2", gain=False, over=(dk,), kind="l2") for n in ("W_q", "W_k"))
    o = g.delta_rule(q, k, g.linear(h, (heads, dv), "W_v"), None, None, "o", memory=memory, erase=False)
    g.loss(g.linear(g.reshape(o, (hv,), "merge"), g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


def test_undecayed_unerased_scan_memory_is_the_sequence():
    """With no decay or erasure S_t sums every s <= t, so the default memory equals the explicit memory=seq one, and
    `EFFECTIVE_MEMORY` (its premise absent) is not stated."""
    default, explicit = (derive_for(_linear_attention(m), ADAM) for m in (None, Mono.of(seq=1)))
    assert (default.params["W_v"].sigma, default.params["W_v"].mu) == (explicit.params["W_v"].sigma,
                                                                       explicit.params["W_v"].mu)
    assert "effective memory" not in {s.name for s in default.stated}


def test_undecayed_unerased_scan_refuses_a_memory_other_than_the_sequence():
    """Structure fixes the memory of a scan with no decay and no erasure: a contradicting declaration raises."""
    with pytest.raises(ValueError, match="memory is structural"):
        _linear_attention(Mono())


def _attention(temperature: bool, head_gain: bool = False, second: bool = False) -> Graph:
    g = Graph(seq=Mono.of(seq=1))
    d, heads, hd = g.dim("d", width=1), g.dim("heads", width=1), g.dim("hd")
    h = g.norm(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in"), "h")
    q, k, v = (g.linear(h, (heads, hd), n) for n in ("W_q", "W_k", "W_v"))
    s = g.contract(q, k, over=hd, name="scores")
    if second:
        e = g.dim("e", width=1)
        q2, k2 = (g.linear(h, (heads, e), n) for n in ("W_q2", "W_k2"))
        s = g.add(s, g.contract(q2, k2, over=e, name="scores2"), "scores_sum")
    if head_gain:
        s = g.gain(s, "temp", dims=(heads,))
    if temperature:
        s = g.scale(s, Mono(), "temperature")
    g.loss(g.linear(g.attend(g.softmax(s, "probs", mask="causal"), v, "attn"), g.dim("out"), "W_o"), CROSS_ENTROPY)
    return g


def test_head_averaged_scores_stated_through_a_score_scale():
    """A fixed factor 1 between the contraction and the softmax changes no scale, so the statement survives it."""
    assert "head-averaged scores" in [s.name for s in derive_for(_attention(False), ADAM).stated]
    assert "head-averaged scores" in [s.name for s in derive_for(_attention(True), ADAM).stated]


def test_head_averaged_scores_stated_through_a_per_head_gain_and_a_second_contraction():
    """The condition reads sizes: a per-head gain keeps the statement of the control, and so does a second contraction
    behind the scores (over e at width 1, heads at width 1, hd fixed) whose own size does not need it."""
    def stated(**kw):
        return {s.name for s in derive_for(_attention(False, **kw), ADAM).stated}
    control = "head-averaged scores" in stated()
    assert control
    assert ("head-averaged scores" in stated(head_gain=True)) == control
    assert ("head-averaged scores" in stated(second=True)) == control


def _score_bias(temperature: bool) -> Graph:
    g = Graph()
    heads, head_dim = g.dim("heads", width=1), g.dim("head_dim")
    hidden = g.linear(g.input("x", g.dim("features"), encoding="dense"), (heads, head_dim), "hidden")
    s = g.contract(hidden, hidden, over=head_dim, name="scores")
    if temperature:
        s = g.scale(s, Mono(), "temperature")
    g.loss(g.softmax(g.bias(s, "score_shift", dims=(heads,)), "probabilities", mask="causal"), CROSS_ENTROPY)
    return g


def test_per_head_score_bias_behind_a_scale_is_invariant():
    """A per-head bias is key-constant (claims.KEY_POSITION_NULL), with or without a factor before it."""
    assert invariant_params(_score_bias(False)) == {"score_shift"}
    assert invariant_params(_score_bias(True)) == {"score_shift"}


def _routed(parameterised) -> Graph:
    g = Graph()
    vocab, d, ff = g.dim("vocab"), g.dim("d_model", width=1), g.dim("ff", width=1)
    experts, topk = g.dim("experts", base_size=1, experts=1), g.dim("topk", base_size=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    x = g.norm(h, "ln")
    scores = g.act(g.linear(x, experts, "W_router"), "sigmoid", "scores")
    y = g.grouped(g.act(g.grouped(x, experts, ff, "W_up"), "silu", "a"), experts, d, "W_down")
    routed = g.route(scores, parameterised(g, y, (experts, d)), experts, topk, "routed")
    g.loss(g.linear(g.norm(g.add(h, routed, "res"), "ln_f"), vocab, "unembed"))
    return g


_PARAMETERISED = {
    "b_down": lambda g, y, dims: g.bias(y, "b_down", dims=dims),
    "g_down": lambda g, y, dims: g.gain(y, "g_down", dims=dims),
    "mix": lambda g, y, dims: g.lerp(y, g.act(y, "silu", "y_act"), "mix", "mix", dims),
}


def _gradient(graph, d, param):
    op = next(o for o in graph.ops if o.param is not None and o.param.name == param)
    (gradient,) = [a for a in of(op).accumulations(op, d) if a.what == "weight gradient"]
    return gradient


@pytest.mark.parametrize("name", _PARAMETERISED)
def test_routed_weight_gradient_counts_its_members_share(name):
    """A routed per-expert parameter and W_down[e] read one output gradient (nonzero at k / N of positions), so their
    gradients sum the B hard terms times k / N = 1 / experts of them (k fixed), at least the selected member's one
    nonzero term, and rest on the routing's balance."""
    graph = _routed(_PARAMETERISED[name])
    d = derive_for(graph, ADAM)
    expected = mono_max([Mono.of(batch=1, experts=-1), ONE])
    for param in (name, "W_down"):
        gradient = _gradient(graph, d, param)
        assert gradient.length == expected, (param, gradient.length)
        assert {"balanced exposure", "spread routing weights"} <= {s.name for s in gradient.assumes}


@pytest.mark.parametrize("opt", [ADAM, SGD], ids=["adam", "sgd"])
@pytest.mark.parametrize("kind", ["rms", "layer", "l2"])
def test_routed_norm_gain_gradient_counts_its_members_share(kind, opt):
    """A routed gain multiplies every slot its statistic spans (the hard uses); only the nonzero terms, k / N of them,
    are summed, at least the selected member's one."""
    graph = _routed(lambda g, y, dims: g.norm(y, "routed_norm", over=(dims[-1],), gain_dims=dims, kind=kind))
    d = derive_for(graph, opt)
    gain = next(o for o in graph.ops if o.output.name == "routed_norm")
    assert any(a.what == "weight gradient" for a in of(gain).accumulations(gain, d))
    assert _gradient(graph, d, gain.param.name).length == mono_max([Mono.of(batch=1, experts=-1), ONE])


def _gram_roundtrip(trained_input: bool) -> Graph:
    """z = W^T (W c) through one shared W (code -> n), then a norm and a readout; c a graph input or a trained V1 x."""
    g = Graph()
    code, n = g.dim("code"), g.dim("hidden", width=1)
    c = (g.linear(g.input("x", g.dim("in"), encoding="dense"), code, "V1") if trained_input
         else g.input("x", code, encoding="dense"))
    z = g.linear(g.linear(c, n, "W"), code, "Wt", shared="W")
    g.loss(g.linear(g.norm(z, "nrm", gain=False), g.dim("out"), "U"))
    return g


def test_gram_roundtrip_on_a_trained_input_keeps_ws_rule():
    """E W^T W = n sigma^2 I whatever produced c, so a trained c changes no rule of W (control: c a graph input)."""
    control, trained = (parameterize(derive_for(_gram_roundtrip(t), SGD), SGD)["W"] for t in (False, True))
    assert (trained.lr, trained.weight_decay) == (control.lr, control.weight_decay)


def _routed_lookup(top: str, normalize: bool) -> Graph:
    """A lookup E_routed (vocab -> experts x d) whose rows a route selects: k / N shrinking ("top-k"), a constant
    fraction 2 / 4 ("half"), or every member ("every")."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    experts = g.dim("experts", base_size=4, experts=1)
    sizes = {"top-k": dict(base_size=1), "half": dict(base_size=2, experts=1)}
    k = experts if top == "every" else g.dim("topk", **sizes[top])
    tok = g.input("tok", vocab, encoding="one_hot")
    h = g.linear(tok, d, "embed")
    x = g.norm(h, "ln")
    scores = g.act(g.linear(x, experts, "W_router"), "sigmoid", "scores")
    values = g.add(g.linear(tok, (experts, d), "E_routed"), g.grouped(x, experts, d, "W_down"), "vals")
    routed = g.route(scores, values, experts, k, "routed", normalize=normalize)
    g.loss(g.linear(g.norm(g.add(h, routed, "res"), "ln_f"), vocab, "unembed"))
    return g


def _row_gradient(g, d):
    op = next(o for o in g.ops if o.output.name == "E_routed")
    return of(op).accumulations(op, d)


@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("top", ["top-k", "half"])
def test_routed_lookup_refuses_its_row_gradient(top, normalize):
    """A routed lookup's id share times k / N needs the routing's dependence on the id, which structure does not give,
    whether k / N shrinks or is a constant fraction below one."""
    g = _routed_lookup(top, normalize)
    with pytest.raises(DerivationError, match="routing's dependence on the looked-up id"):
        _row_gradient(g, derive_for(g, ADAM))


@pytest.mark.parametrize("normalize", [True, False])
def test_a_lookup_routed_to_every_member_keeps_the_lookup_law(normalize):
    """Exposure exactly one (k = N at every size) selects every member at every position: the routing carries no
    dependence on the id, so the row gradient is the unrouted lookup's (count, gain and lookup premises), resting
    besides only on the route's own support statements."""
    g = _routed_lookup("every", normalize)
    op = next(o for o in g.ops if o.output.name == "E_routed")
    (row,) = _row_gradient(g, derive_for(g, ADAM))
    control = Graph()
    vocab, d = control.dim("vocab"), control.dim("d_model", width=1)
    h = control.linear(control.input("tok", vocab, encoding="one_hot"), d, "embed")
    control.loss(control.linear(control.norm(h, "ln_f"), vocab, "unembed"))
    embed = next(o for o in control.ops if o.output.name == "embed")
    (expected,) = of(embed).accumulations(embed, derive_for(control, ADAM))
    assert (row.what, row.length, row.gain) == (expected.what, expected.length, expected.gain)
    assert set(row.assumes) == set(expected.assumes) | set(support_stated(op))


def test_weight_gradient_checks_spans_only_where_a_rule_supplies_them():
    """Only a primitive whose rule gives the slots a parameter multiplies at once (a norm gain's statistic) has its
    hard count checked against them: a linear map over shrinking broadcast copies (copies ~ compression^-1) keeps its
    count, batch x copies (at least one term). No real graph reaches this: `param_geometry` refuses a shrinking hard
    use count at build, so the count is set on the derived op, which only the weight-gradient rule reads."""
    g = Graph()
    g.loss(g.linear(g.input("x", g.dim("d", width=1), encoding="dense"), g.dim("out", width=1), "W",
                        positions=Mono.of(compression=-1)), CROSS_ENTROPY)
    derivation = derive_for(g, SGD)
    op = next(o for o in g.ops if o.output.name == "W")
    op.attrs["uses"] = Mono.of(compression=-1)
    (gradient,) = [a for a in of(op).accumulations(op, derivation) if a.what == "weight gradient"]
    assert gradient.length == mono_max([Mono.of(batch=1, compression=-1), ONE])
    with pytest.raises(ValueError, match="statistic spans"):
        weight_gradient(op, derivation, op.attrs["uses"], spans=(ONE,))
