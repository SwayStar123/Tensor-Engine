"""Plants of the grown-input refusals (`measurable.Facts.grown`), of uncorrelated entries over several axes
(`measurable.uncorrelated_over`), of uncorrelated summands (`measurable.uncorrelated_inputs`), of a reshape's
injective selection (`measurable.selects_once`) and of reading a stream's start as executed (`Graph.executed`)."""
from __future__ import annotations

from dataclasses import replace

from tensor_engine import Mono, measurable
from tensor_engine.graph import Graph
from tensor_engine.objectives import CROSS_ENTROPY
from tests.plants import Plant


def _read(certificate, grown: bool, reader):
    """``certificate`` at the op ``reader(g, h)`` returns, h = W1 x (+ b, zero-init, where ``grown``)."""
    g = Graph()
    h = g.linear(g.input("x", g.dim("din", width=1), encoding="dense"), g.dim("w", width=1), "W1")
    read = reader(g, g.bias(h, "b") if grown else h)
    g.loss(g.linear(read, g.dim("y"), "W_out"), CROSS_ENTROPY)
    return certificate(measurable.analyse(g), read.producer)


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


def _over(sliced_both: bool, axes=(0, 1), grown: bool = False):
    """`measurable.uncorrelated_over` ``axes``: a projection's output over both (plus a zero-init bias where
    ``grown``), else a vector broadcast along the second (only the projection's axis is sliced by a certified flip)."""
    g = Graph()
    d_in, a, b = g.dim("in"), g.dim("a", width=1), g.dim("b", width=1)
    h = g.linear(g.input("x", d_in, encoding="dense"), (a,), "V")
    t = g.linear(h, (a, b), "W") if sliced_both else g.expand(h, (a, b), "t", new=(1,))
    t = g.bias(t, "b") if grown else t
    g.loss(g.linear(t, g.dim("out"), "head"))
    return measurable.uncorrelated_over(measurable.analyse(g), t, axes)


def _unsettled(certificate):
    """``certificate`` at W2 h, h's atoms unknown (as a stream unsettled within the sweep budget leaves them)."""
    def unknown(facts, op):
        return certificate(replace(facts, atoms={**facts.atoms, op.inputs[0].name: None}), op)
    return _read(unknown, False, lambda g, h: g.linear(h, g.dim("out"), "W2"))


def _summed(shape: str):
    """`measurable.uncorrelated_inputs` of h = W1 x plus a branch: ``stream`` relu(h) (no flip is the branch's alone),
    ``scalar`` h times a fixed-size scalar k = W3 h (the flip W3 is shared by every term of the width average: the cross
    average is k E h^2, O(1) and random per model), or ``fresh`` a fresh weight W2 times relu(h) (silent)."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("din", width=1), encoding="dense"), d, "W1")
    if shape == "scalar":
        k = g.linear(h, g.dim("one"), "W3")
        branch = g.mul(h, g.expand(k, (d,), "k_wide", new=()), "xj")
    else:
        branch = g.act(h, "relu", name="a")
        branch = g.linear(branch, d, "W2") if shape == "fresh" else branch
    out = g.add(h, branch, "sum")
    g.loss(g.linear(out, g.dim("y"), "W_out"), CROSS_ENTROPY)
    return measurable.uncorrelated_inputs(measurable.analyse(g), out.producer, (0, 1))


PLANTS = {
    "tensor_engine.measurable:uncorrelated_inputs": (Plant(lambda: _summed("stream"), lambda: _summed("fresh")),
        Plant(lambda: _summed("scalar"), lambda: _summed("fresh"))),
    "tensor_engine.measurable:uncorrelated_over": (
        Plant(lambda: _over(False), lambda: _over(True)),
        Plant(lambda: _over(False, (1,)), lambda: _over(True, (1,))),
        Plant(lambda: _over(True, grown=True), lambda: _over(True))),
    "tensor_engine.measurable:independent_where_read": tuple(
        Plant(fault, lambda: _read(measurable.independent_where_read, False, lambda g, h: g.linear(h, g.dim("out"),
                                                                                                   "W2")))
        for fault in (
            lambda: _read(measurable.independent_where_read, True, lambda g, h: g.linear(h, g.dim("out"), "W2")),
            lambda: _read(measurable.independent_where_read, False, lambda g, h: g.add(h, h, "doubled")),
            lambda: _unsettled(measurable.independent_where_read))),
    "tensor_engine.measurable:symmetric_input": Plant(
        lambda: _read(measurable.symmetric_input, True, lambda g, h: g.act(h, "relu", name="a")),
        lambda: _read(measurable.symmetric_input, False, lambda g, h: g.act(h, "relu", name="a"))),
    "tensor_engine.measurable:selects_once": Plant(lambda: _selection((0, 1, 1)), lambda: _selection((0, 1))),
    "tensor_engine.graph:Graph._executed": Plant(lambda: _stream(True), lambda: _stream(False), raises=ValueError),
}
