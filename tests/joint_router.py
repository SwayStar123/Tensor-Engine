"""The joint router and its variants: test models of the feature softmax's mixed-ray and sharpness tests."""
from __future__ import annotations

from fractions import Fraction

from tensor_engine import CROSS_ENTROPY, Graph

EMPIRICAL_RAY = dict.fromkeys(("width", "experts"), Fraction(1))
JOINT_BASE = {"vocab": 64, "source": 32, "members": 32}
SETTINGS = {"base": JOINT_BASE, "batch": 2, "seq": 16}


def joint_router(fan_experts: int | Fraction = 0, free: bool = False, tokens: str = "one_hot") -> Graph:
    """A router whose fan-in grows with the width and members with the experts, read by a vocab readout: its softmax
    has no derived mixed-ray reading."""
    g = Graph()
    vocab, members = g.dim("vocab"), g.dim("members", experts=1)
    source = g.dim("source", width=1, experts=fan_experts)
    x = g.norm(g.linear(g.input("tokens", vocab, encoding=tokens), source, "embed"), "ln")
    p = g.feature_softmax(g.linear(x, members, "W_logits"), members, "p")
    g.loss(g.linear(g.scale(p, name="free") if free else p, vocab, "unembed"), CROSS_ENTROPY)
    return g


def with_independent_linear(graph: Graph, fan, out, *, name: str = "unrelated", loss=CROSS_ENTROPY) -> Graph:
    """A second loss with no shared tensor or parameter."""
    x = graph.input("other", fan, encoding="dense")
    graph.loss(graph.linear(x, out, name), loss)
    return graph


def frozen_input_router() -> Graph:
    """`joint_router` with its logits' input frozen (embedding and norm gain): its logits' own step is its whole
    step. Dense tokens: no two positions collide (rho 0, the closed-form correlation; one-hot ids' rho 1 / vocab is an
    untabulated cell of many minutes' quadrature, which no asserted quantity reads)."""
    g = joint_router(tokens="dense")
    g.freeze("embed", "ln")
    return g
