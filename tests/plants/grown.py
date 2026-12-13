"""Plants of the grown-input refusals (`measurable.Facts.grown`), of a reshape's injective selection
(`measurable.selects_once`) and of reading a stream's start as executed (`Graph.executed`)."""
from __future__ import annotations

from tensor_engine import Mono, measurable
from tensor_engine.graph import Graph
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives.contract import _distinct_sources
from tests.plants import Plant


def _read(certificate, grown: bool, reader):
    """``certificate`` at the op ``reader(g, h)`` returns, h = W1 x (+ b, zero-init, where ``grown``)."""
    g = Graph()
    h = g.linear(g.input("x", g.dim("din", width=1), encoding="dense"), g.dim("w", width=1), "W1")
    read = reader(g, g.bias(h, "b") if grown else h)
    g.loss(g.linear(read, g.dim("y"), "W_out"), CROSS_ENTROPY)
    return certificate(measurable.analyse(g), read.producer)


def _contract(grown: bool):
    """`contract._distinct_sources` at contract(Wq x, Wk x), Wq zero-init where ``grown``."""
    g = Graph()
    d, hd = g.dim("d", width=1), g.dim("hd", width=1)
    x = g.input("x", d, encoding="dense")
    q, k = g.linear(x, hd, "Wq", zero_init=grown), g.linear(x, hd, "Wk")
    scores = g.contract(q, k, over=hd, name="scores", scale=None)
    g.loss(scores)
    return _distinct_sources(measurable.analyse(g), scores.producer)


def _selection(index):
    """`measurable.selects_once` at a position selection by ``index`` of a dense input."""
    g = Graph()
    width = g.dim("width")
    picked = g.slice(g.input("x", width, encoding="dense"), (width,), "selected", position_index=(1, index))
    g.loss(picked)
    return measurable.selects_once(measurable.analyse(g), picked.producer)


def _stream(both: bool):
    """The executed graph of a stream whose start is a loss (and, where ``both``, its block's output too)."""
    g = Graph()
    d = g.dim("d", width=1)
    s = g.stream(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in"), "A", depth=Mono.of(depth=1))
    h = g.residual(s, g.linear(g.norm(s, "n1", gain=False), d, "W"), "res", scale=Mono.of(depth=-1))
    g.loss(s, CROSS_ENTROPY)
    if both:
        g.loss(h, CROSS_ENTROPY)
    return g._executed()


PLANTS = {
    "tensor_engine.measurable:independent_where_read": Plant(
        lambda: _read(measurable.independent_where_read, True, lambda g, h: g.linear(h, g.dim("out"), "W2")),
        lambda: _read(measurable.independent_where_read, False, lambda g, h: g.linear(h, g.dim("out"), "W2"))),
    "tensor_engine.measurable:symmetric_input": Plant(
        lambda: _read(measurable.symmetric_input, True, lambda g, h: g.act(h, "relu", name="a")),
        lambda: _read(measurable.symmetric_input, False, lambda g, h: g.act(h, "relu", name="a"))),
    "tensor_engine.measurable:selects_once": Plant(lambda: _selection((0, 1, 1)), lambda: _selection((0, 1))),
    "tensor_engine.primitives.contract:_distinct_sources": Plant(lambda: _contract(True), lambda: _contract(False)),
    "tensor_engine.graph:Graph._executed": Plant(lambda: _stream(True), lambda: _stream(False), raises=ValueError),
}
