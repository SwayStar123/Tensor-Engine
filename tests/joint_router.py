"""The joint router and its variants: test models of the feature softmax's mixed-ray and sharpness tests, and of
mixed builds."""
from __future__ import annotations

from fractions import Fraction

from tensor_engine import CROSS_ENTROPY, Graph

EMPIRICAL_RAY = dict.fromkeys(("width", "experts"), Fraction(1))
JOINT_BASE = {"vocab": 64, "source": 32, "members": 32}
SETTINGS = {"base": JOINT_BASE, "batch": 2, "seq": 16}


def joint_router(fan_experts: int | Fraction = 0, free: bool = False) -> Graph:
    """A router whose fan-in grows with the width and members with the experts, read by a vocab readout: its softmax
    has no derived mixed-ray reading."""
    g = Graph()
    vocab, members = g.dim("vocab"), g.dim("members", experts=1)
    x = g.norm(g.linear(g.input("tokens", vocab), g.dim("source", width=1, experts=fan_experts), "embed"), "ln")
    p = g.feature_softmax(g.linear(x, members, "W_logits"), members, "p")
    g.loss(g.linear(g.scale(p, name="free") if free else p, vocab, "unembed"), CROSS_ENTROPY)
    return g


def heads_fan() -> Graph:
    """in -> a -> b -> a -> out with a = width, b = width * heads: wider with fewer heads still grows b."""
    g = Graph()
    a, b = g.dim("a", width=1), g.dim("b", width=1, heads=1)
    h = g.act(g.linear(g.input("x", g.dim("in")), a, "W_in"), "relu")
    h = g.act(g.linear(g.act(g.linear(h, b, "W_ab"), "relu"), a, "W_ba"), "relu")
    g.loss(g.linear(h, g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


def with_independent_linear(graph: Graph, fan, out, *, name: str = "unrelated", loss=CROSS_ENTROPY) -> Graph:
    """A second loss with no shared tensor or parameter."""
    x = graph.input("other", fan, encoding="dense")
    graph.loss(graph.linear(x, out, name), loss)
    return graph


def frozen_input_router() -> Graph:
    """`joint_router` with its logits' input frozen (embedding and norm gain): its logits' own step is its whole
    step."""
    g = joint_router()
    g.freeze("embed", "ln")
    return g
