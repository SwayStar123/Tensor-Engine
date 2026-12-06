"""Break-it regressions for `tp.kappa`'s normaliser tail (`norm._tail_guard`, `Primitive.vanishing_order`).

Each case is a normaliser over a fixed statistic of 8 entries whose input vanishes with order <= 4 (measured on the
executed model: P(||x|| <= rho) ~ rho^k, `order`) behind a producer that is not the delta rule
(a gated product, a sum, a reshape, an act): the order is derived along the producers, so at eps 0 (eps-free in the
limit) the gradient through the normaliser is refused; at a positive eps (kept by the limit at order 0) it is read
under `FIXED_EPS_PARTICLES`. The control (a plain projection, Gaussian over 8 entries) stays stated only."""

import math

import pytest
import torch

from tensor_engine.objectives import CROSS_ENTROPY

from tensor_engine import ADAM, Graph, derive_for, parameterize
from tensor_engine.assumptions import FIXED_EPS_PARTICLES, NORMALISER_TAIL
from tensor_engine.primitives.norm import Orders
from tensor_engine.torch_model import GraphModel
from tensor_engine.tp.kappa import first_steps
from tensor_engine.tp.program import LimitModel

from .tp_checks import data
from .tp_kappa_helpers import PROBE, _model, refused

BASE = {"in": 16, "d": 16, "heads": 4, "dk": 8, "dv": 8, "dv2": 8, "hv": 32, "out": 8}
ROWS = 100_000


def order(norms: torch.Tensor, quantile: float, shrink: float) -> tuple[float, float]:
    """(k, its standard error) from the counts below rho and rho / shrink, rho the norms' ``quantile`` (so the outer
    count is fixed and the inner one binomial: Var log = 1 / inner - 1 / outer)."""
    rho = norms.quantile(quantile).item()
    near, nearer = (norms <= rho).sum().item(), (norms <= rho / shrink).sum().item()
    return math.log(near / nearer) / math.log(shrink), math.sqrt(1 / nearer - 1 / near) / math.log(shrink)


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


def build(variant: str, kind: str = "rms", clamp: bool = False, eps: float = 0.0) -> tuple[Graph, str]:
    g, x = _stages(variant)
    o = g.norm(x, "on", gain=False, over=(x.dims[-1],), kind=kind, clamp=clamp, eps=eps)
    g.loss(g.linear(g.reshape(o, (g.dim("hv_out", width=1),), "merge"), g.dim("out"), "W_out"), CROSS_ENTROPY)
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
    is refused at eps 0 (`Tape.refuse_gradient`); at eps 1e-12 it rests on `FIXED_EPS_PARTICLES` instead."""
    graph, name = build(variant, kind, clamp)
    k, se = measured_order(graph, name)
    assert k + 3 * se <= 4, (k, se)
    assert Orders(None).of(graph.tensors[name], 8) == DERIVED[variant]
    limit = limit_of(graph)
    assert _refused_by_on(limit), (limit.refusals, [s.name for _, s in limit.stated])
    limit = limit_of(build(variant, kind, clamp, 1e-12)[0])
    assert not _refused_by_on(limit) and ("on", FIXED_EPS_PARTICLES) in limit.stated, limit.refusals


def test_the_control_of_independent_vectors_vanishes_fast_and_stays_stated():
    """Negative control: x = a plain projection, Gaussian over 8 entries: order > 4 measured, the
    tail only stated at eps 0, nothing at eps 1e-12 (eps kept, the order above the threshold), no gradient refused."""
    graph, name = build("control")
    k, se = measured_order(graph, name)
    assert k - 3 * se > 4, (k, se)
    limit = limit_of(graph)
    assert limit.refusals == [] and ("on", NORMALISER_TAIL) in limit.stated
    limit = limit_of(build("control", eps=1e-12)[0])
    assert limit.refusals == [] and not [s for n, s in limit.stated if n == "on"], limit.stated


def test_the_group_upstream_of_a_gated_product_normaliser_is_refused_for_it():
    """The kappa of a group whose gradient flows back through the low-order normaliser is refused for that reason, as
    the delta rule's is (`test_tp_kappa`)."""
    graph, _ = build("gated")
    found = first_steps(_model(graph, ADAM, {**BASE, "in": 8, "hv_out": 32}), ADAM, **PROBE, replicas=2, virtual=8,
                        groups={"W_v"})
    assert "the gradient through it reads E ||x||^-2" in refused(found["W_v"]), found


@pytest.mark.parametrize("eps, expected", [(0.0, float("inf")), (1e-12, 8)], ids=["eps-free", "eps"])
def test_a_norm_over_its_whole_statistic_vanishes_like_its_input_unless_eps_free(eps, expected):
    """|y| = |x| / sqrt(ms + eps): at eps 0 the root count (no zero), with eps ~ |x| / sqrt(eps) near 0, so an eps-free
    norm after it reads the input's order (8: a Gaussian map of 16 dense entries into 8), not infinity."""
    g = Graph()
    x = g.linear(g.input("x", g.dim("in"), encoding="dense"), (g.dim("heads", width=1), g.dim("dv")), "xn")
    inner = g.norm(x, "inner", gain=False, over=(x.dims[-1],), eps=eps)
    o = g.norm(inner, "on", gain=False, over=(x.dims[-1],), eps=0.0)
    g.loss(g.linear(g.reshape(o, (g.dim("hv_out", width=1),), "merge"), g.dim("out"), "W_out"))
    assert Orders(limit_of(g).ctx).of(inner, 8) == expected


def test_a_layer_norm_reads_no_input_as_radial():
    """Centring can cancel the O(|o|) bound of a radial change (a value column along the centred-out direction): behind
    an eps-free LayerNorm the delta rule's v is refused too, which an RMS norm admits (`test_tp_kappa`)."""
    g = Graph()
    heads, dk, dv = g.dim("heads", width=1), g.dim("dk"), g.dim("dv")
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("d", width=1), "W_in")
    q, k = (g.norm(g.linear(h, (heads, dk), f"W_{n}"), n, gain=False, over=(dk,), kind="l2") for n in "qk")
    o = g.delta_rule(q, k, g.linear(h, (heads, dv), "W_v"), None, None, "o")
    o = g.norm(o, "on", gain=False, over=(dv,), kind="layer", eps=0.0)
    g.loss(g.linear(g.reshape(o, (g.dim("hv_out", width=1),), "merge"), g.dim("out"), "W_out"))
    limit = limit_of(g)
    refused = [why for node in limit.values.values() for why in node.grad_refused if why.startswith("on@0: ")]
    assert refused and not any("(via " in why for why in refused), refused     # refused through the norm, v included


def test_a_fixed_fan_in_map_vanishes_with_its_inputs_order_over_the_fan_in():
    """A Gaussian matrix over a fixed fan-in of 4 Gaussian entries into 8 outputs: P(|Wx| <= rho) ~ rho^4 (|x| over 4
    entries, not the 8 outputs'), measured on the executed model; derived 4, so the gradient through the norm is
    refused. Over a growing fan-in the same map is stated (the control above)."""
    g = Graph()
    heads, four, dv = g.dim("heads", width=1), g.dim("four"), g.dim("dv")
    x = g.linear(g.input("x", g.dim("in"), encoding="dense"), (heads, four), "W_x")
    y = g.linear(x, dv, "xn", over=(four,))
    o = g.norm(y, "on", gain=False, over=(dv,), eps=0.0)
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
