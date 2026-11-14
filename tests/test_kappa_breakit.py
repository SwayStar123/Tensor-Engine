"""Break-it regressions for `tp.kappa`'s normaliser tail (`norm._tail_guard`, `Primitive.vanishing_order`).

Each case is a normaliser over a fixed statistic of 8 entries whose input vanishes with order <= 4 (measured on the
executed model: P(||x|| <= rho) ~ rho^k, `test_vanishing_order.order`) behind a producer that is not the delta rule
(a gated product, a sum, a reshape, an act): the order is derived along the producers, so the gradient through the
normaliser is refused. The control (a plain projection, Gaussian over 8 entries) stays stated only."""
import math

import pytest
import torch

from tensor_engine import ADAM, Graph, derive_for, parameterize
from tensor_engine.assumptions import NORMALISER_TAIL
from tensor_engine.primitives.norm import vanishing_order
from tensor_engine.sde import Undetermined
from tensor_engine.torch_model import GraphModel
from tensor_engine.tp.kappa import first_steps
from tensor_engine.tp.program import LimitModel

from .test_tp_kappa import PROBE, _model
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


def measured_order(graph: Graph, name: str, heads: int = BASE["heads"]) -> tuple[float, float]:
    """The executed model's order of the normaliser's input (positions = 1: the delta rule's first read)."""
    base = {**BASE, "heads": heads, "hv": 8 * heads, "hv_out": 8 * heads}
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


CASES = [("gated", "rms", False), ("gated", "l2", False), ("gated", "l2", True), ("gated_sum", "rms", False), ("gated_reshape", "rms", False),
         ("delta_act", "rms", False), ("delta_reshape", "rms", False)]


@pytest.mark.parametrize("variant, kind, clamp", CASES, ids=[f"{v}-{k}{'-clamp' if c else ''}" for v, k, c in CASES])
def test_a_low_order_input_behind_any_producer_refuses_the_gradient_through_its_normaliser(variant, kind, clamp):
    """`NORMALISER_TAIL` (a bounded input density near 0 over the 8 entries) fails here: the input is a scalar score
    times a vector, or the delta rule's first read behind an act or reshape, so ||x|| vanishes with order <= 4
    (`measured_order`: 100k first-position rows, quantile 0.1 against half of it). The gradient through the normaliser
    is refused (`LimitModel.backward_refused`)."""
    graph, name = build(variant, kind, clamp)
    k, se = measured_order(graph, name)
    assert k + 3 * se <= 4, (k, se)
    limit = limit_of(graph)
    assert "on" in limit.backward_refused, (limit.backward_refused, [s.name for _, s in limit.stated])


def test_the_control_of_independent_vectors_vanishes_fast_and_stays_stated():
    """Negative control: x = a plain projection, Gaussian over 8 entries: order > 4 measured, the
    tail only stated, no gradient refused."""
    graph, name = build("control")
    k, se = measured_order(graph, name)
    assert k - 3 * se > 4, (k, se)
    limit = limit_of(graph)
    assert limit.backward_refused == {} and ("on", NORMALISER_TAIL) in limit.stated


def test_the_group_upstream_of_a_gated_product_normaliser_is_refused_for_it():
    """The kappa of a group whose gradient flows back through the undeclared low-order normaliser is refused for that
    reason (`its gradient flows back through what the limit refuses`), as the delta rule's is
    (`test_tp_kappa`); here the gated product's W_v is refused, if at all, for an unrelated statistical reason."""
    graph, _ = build("gated")
    found = first_steps(_model(graph, ADAM, {**BASE, "in": 8, "hv_out": 32}), ADAM, **PROBE, replicas=2, virtual=8,
                        groups={"W_v"})
    reason = found["W_v"].reason if isinstance(found["W_v"], Undetermined) else None
    assert reason is not None and reason.startswith("its gradient flows back through what the limit refuses"), found


def test_a_growing_fan_in_map_of_a_low_order_input_is_full_order_in_the_limit():
    """Not a counterexample: a matrix over the heads x dv fan-in mixes the per-head low-order reads, whose norm over the
    growing fan-in concentrates, so its image is a nondegenerate Gaussian in the limit (`Linear.vanishing_order`,
    stated). Executed, its order rises with the heads toward the statistic's count (3.2 at 4 heads)."""
    graph, name = build("delta_linear")
    assert vanishing_order(graph.tensors[name], None) == math.inf
    (few, few_se), (many, many_se) = (measured_order(graph, name, heads) for heads in (4, 32))
    assert many - few > 3 * math.hypot(few_se, many_se), (few, many)
    assert ("on", NORMALISER_TAIL) in limit_of(graph).stated
