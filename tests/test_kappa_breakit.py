"""Break-it regressions for `tp.kappa`'s normaliser tail (`norm._tail_guard`, `Primitive.vanishing_order`).

Each case is a normaliser over a fixed statistic of 8 entries whose input vanishes with order <= 4 (measured on the
executed model: P(||x|| <= rho) ~ rho^k, `test_vanishing_order.order`) behind a producer that is not the delta rule
(a gated product, a sum, a reshape, an act): the order is derived along the producers, so the gradient through the
normaliser is refused. The control (a plain projection, Gaussian over 8 entries) stays stated only."""

import pytest
import torch

from tensor_engine import ADAM, Graph, derive_for, parameterize
from tensor_engine.assumptions import NORMALISER_TAIL
from tensor_engine.primitives.norm import Orders
from tensor_engine.torch_model import GraphModel
from tensor_engine.tp import kappa
from tensor_engine.tp.kappa import first_steps
from tensor_engine.tp.program import LimitModel

from .test_tp_kappa import PROBE, _model, refused
from .test_vanishing_order import order
from .tp_checks import data

BASE = {"in": 16, "d": 16, "heads": 4, "dk": 8, "dv": 8, "dv2": 8, "hv": 32, "out": 8}
ROWS = 100_000


def _stages(variant: str):
    g = Graph()
    heads, dk, dv, d = g.dim("heads", width=1), g.dim("dk"), g.dim("dv"), g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in")

    def gated(tag: str):
        s = g.linear(h, (heads,), f"W_s{tag}")
        return g.mul(g.linear(h, (heads, dv), f"W_v{tag}"), g.expand(s, (heads, dv), f"se{tag}", new=(1,)), f"m{tag}")

    def delta():
        q, k = (g.norm(g.linear(h, (heads, dk), f"W_{n}"), n, gain=False, over=(dk,), kind="l2") for n in "qk")
        return g.delta_rule(q, k, g.linear(h, (heads, dv), "W_v"), None, None, "o")
    match variant:
        case "gated":
            x = gated("")
        case "gated_reshape":
            x = g.reshape(gated(""), (heads, dv), "xn")
        case "gated_sum":
            x = g.add(gated("1"), gated("2"), "xn")
        case "delta_act":
            x = g.act(delta(), "tanh", name="xn")
        case "delta_linear":
            x = g.linear(delta(), (heads, g.dim("dv2")), "xn")
        case "delta_reshape":
            x = g.reshape(g.reshape(delta(), (g.dim("hv", width=1),), "merge0"), (heads, dv), "xn")
        case "control":
            x = g.linear(h, (heads, dv), "xn")
    return g, x


def build(variant: str, kind: str = "rms", clamp: bool = False) -> tuple[Graph, str]:
    g, x = _stages(variant)
    o = g.norm(x, "on", gain=False, over=(x.dims[-1],), kind=kind, clamp=clamp)
    g.loss(g.linear(g.reshape(o, (g.dim("hv_out", width=1),), "merge"), g.dim("out"), "W_out"))
    return g, x.name


def measured_order(graph: Graph, name: str) -> tuple[float, float]:
    """The executed model's order of the normaliser's input (positions = 1: the delta rule's first read)."""
    base = {**BASE, "hv_out": 32}
    model = _model(graph, ADAM, base)
    net = GraphModel(graph, model.derivation, model.rules, model.shape).double()
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(ROWS, 1, BASE["in"], generator=gen, dtype=torch.float64)
    _, recorded = net(None, record=True, inputs={"x": x})
    return order(recorded[name][0].norm(dim=-1).flatten(), 0.1, 2.0)


def limit_of(graph: Graph) -> LimitModel:
    d = derive_for(graph, ADAM)
    limit = LimitModel(graph, d, parameterize(d, ADAM), ADAM, {**BASE, "hv_out": 32}, virtual=8, sample=32, seed=0)
    tokens, _, inputs = data(positions=4, dense=8)
    limit.forward(tokens, inputs=inputs)
    return limit


CASES = [("gated", "rms", False), ("gated", "l2", False), ("gated", "l2", True), ("gated_sum", "rms", False),
         ("gated_reshape", "rms", False),
         ("delta_act", "rms", False), ("delta_linear", "rms", False), ("delta_reshape", "rms", False)]
# the order `Orders` derives: none behind a product or a sum, the delta rule's 1 through an act, a map, a reshape
DERIVED = {"gated": None, "gated_sum": None, "gated_reshape": None, "delta_act": 1, "delta_linear": 1,
           "delta_reshape": 1}


def _refused_by_on(limit: LimitModel) -> bool:
    """Whether the normaliser "on" refused a gradient (`norm._tail_guard`: through it, or through its input's
    producer's non-radial inputs, `Tape.refuse_gradient`)."""
    return any(why.startswith("on@0: ") for node in limit.values.values() for why in node.grad_refused)


@pytest.mark.parametrize("variant, kind, clamp", CASES, ids=[f"{v}-{k}{'-clamp' if c else ''}" for v, k, c in CASES])
def test_a_low_order_input_behind_any_producer_refuses_the_gradient_through_its_normaliser(variant, kind, clamp):
    """`NORMALISER_TAIL` (a bounded input density near 0 over the 8 entries) fails here: the input is a scalar score
    times a vector, or the delta rule's first read behind an act or reshape, so ||x|| vanishes with order <= 4
    (`measured_order`: 100k first-position rows, quantile 0.1 against half of it). The gradient through the normaliser
    is refused (`Tape.refuse_gradient`)."""
    graph, name = build(variant, kind, clamp)
    k, se = measured_order(graph, name)
    assert k + 3 * se <= 4, (k, se)
    assert Orders(None).of(graph.tensors[name], 8) == DERIVED[variant]
    limit = limit_of(graph)
    assert _refused_by_on(limit), (limit.refusals, [s.name for _, s in limit.stated])


def test_the_control_of_independent_vectors_vanishes_fast_and_stays_stated():
    """Negative control: x = a plain projection, Gaussian over 8 entries: order > 4 measured, the
    tail only stated, no gradient refused."""
    graph, name = build("control")
    k, se = measured_order(graph, name)
    assert k - 3 * se > 4, (k, se)
    limit = limit_of(graph)
    assert limit.refusals == [] and ("on", NORMALISER_TAIL) in limit.stated


def test_the_group_upstream_of_a_gated_product_normaliser_is_refused_for_it():
    """The kappa of a group whose gradient flows back through the low-order normaliser is refused for that reason, as
    the delta rule's is (`test_tp_kappa`)."""
    graph, _ = build("gated")
    found = first_steps(_model(graph, ADAM, {**BASE, "in": 8, "hv_out": 32}), ADAM, **PROBE, replicas=2, virtual=16,
                        groups={"W_v"})
    assert "the gradient through it reads E ||x||^-2" in refused(found["W_v"]), found


def test_a_fixed_fan_in_map_vanishes_with_its_inputs_order_over_the_fan_in():
    """A Gaussian matrix over a fixed fan-in of 4 Gaussian entries into 8 outputs: P(|Wx| <= rho) ~ rho^4 (|x| over 4
    entries, not the 8 outputs'), measured on the executed model; derived 4, so the gradient through the norm is
    refused. Over a growing fan-in the same map is stated (the control above)."""
    g = Graph()
    heads, four, dv = g.dim("heads", width=1), g.dim("four"), g.dim("dv")
    x = g.linear(g.input("x", g.dim("in"), encoding="dense"), (heads, four), "W_x")
    y = g.linear(x, dv, "xn", over=(four,))
    o = g.norm(y, "on", gain=False, over=(dv,))
    g.loss(g.linear(g.reshape(o, (g.dim("hv_out", width=1),), "merge"), g.dim("out"), "W_out"))
    base = {**BASE, "four": 4, "hv_out": 32}
    d = derive_for(g, ADAM)
    model = GraphModel(g, d, parameterize(d, ADAM), _model(g, ADAM, base).shape).double()
    _, recorded = model(None, record=True, inputs={"x": torch.randn(ROWS // 4, 1, BASE["in"], dtype=torch.float64,
                                                                     generator=torch.Generator().manual_seed(2))})
    k, se = order(recorded["xn"][0].norm(dim=-1).flatten(), 0.1, 2.0)
    assert k + 3 * se < 5, (k, se)     # not above 4 (the asymptotic rho^4 sets in below this quantile)
    limit = LimitModel(g, d, parameterize(d, ADAM), ADAM, base, virtual=8, sample=32, seed=0)
    assert Orders(limit.ctx).of(y, 8) == 4
    tokens, _, inputs = data(positions=4, dense=8)
    limit.forward(tokens, inputs=inputs)
    assert _refused_by_on(limit)


def _dense(qk_norm: bool) -> Graph:
    """Embedding -> RMS pre-norm over the growing width -> attention over heads of a fixed head_dim 8, q and k
    RMS-normalised over the head when ``qk_norm`` -> readout."""
    g = Graph()
    d, heads, hd = g.dim("d", width=1), g.dim("heads", width=1), g.dim("head_dim")
    a = g.norm(g.linear(g.input("x", g.dim("in")), d, "W_in"), "pre", gain=False)
    q, k, v = (g.linear(a, (heads, hd), f"W_{n}") for n in "qkv")
    if qk_norm:
        q, k = (g.norm(t, f"{n}n", gain=False, over=(hd,)) for t, n in ((q, "q"), (k, "k")))
    scores = g.contract(q, k, over=hd, name="scores", scale=None, free_axes=("width",))
    o = g.attend(g.softmax(scores, "probs"), v, "attn")
    g.loss(g.linear(g.reshape(o, (g.dim("hv", width=1),), "merge"), g.dim("out"), "W_out"))
    return g


@pytest.mark.parametrize("qk_norm", [False, True], ids=["pre-norm", "qk-norm"])
def test_dense_normalisers_refuse_no_group_at_their_tail(qk_norm):
    """Negative controls: a pre-norm over the growing width has no tail; QK-norm's input, a Gaussian map over a
    growing fan-in, vanishes with order 8 > 4 over its head (stated, `NORMALISER_TAIL`). No gradient is refused at
    init, and no group's first step is refused at a normaliser's tail (`kappa._tail_refusal`)."""
    graph = _dense(qk_norm)
    base = {"in": 8, "d": 16, "heads": 4, "head_dim": 8, "hv": 32, "out": 8}
    d = derive_for(graph, ADAM)
    limit = LimitModel(graph, d, parameterize(d, ADAM), ADAM, base, virtual=8, sample=32, seed=0)
    tokens, _, _ = data(positions=4)
    limit.forward(tokens % base["in"])
    assert not any(node.grad_refused for node in limit.values.values())
    assert {n for n in ("qn", "kn") if (n, NORMALISER_TAIL) in limit.stated} == ({"qn", "kn"} if qk_norm else set())
    model = _model(graph, ADAM, base)
    for group in graph.params:
        assert kappa._tail_refusal(model, group, ADAM, **PROBE, seed=0) is None, group
