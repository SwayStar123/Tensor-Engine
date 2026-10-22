"""Small isolated graphs shared only by primitive conformance declarations."""
from __future__ import annotations

from fractions import Fraction

from ..exponents import Mono
from ..graph import Graph
from ..validate import ConformanceCase


BASE = {"in": 32, "width": 32, "wide": 64, "heads": 2, "head": 16, "out": 16}


def case(kind: str, graph, axes=("width",), expected=(), **kwargs) -> ConformanceCase:
    options = {"base": BASE, "ratios": (2, 8, 32), "batch": 2, "seq": 4, "seeds": 4}
    options.update(kwargs)
    return ConformanceCase(graph, axes=axes, optimizers=("adam",), tol=0.25,
                           kwargs=tuple(options.items()), expected=expected, target=kind)


def dims(g):
    return g.dim("in"), g.dim("width", width=1), g.dim("wide", width=1), g.dim("out")


def trunk(g):
    d_in, width, wide, out = dims(g)
    x = g.input("x", d_in, encoding="dense")
    return width, wide, out, g.linear(x, width, "W_in")


def readout(g, x, out):
    g.loss(g.linear(x, out, "W_out"))
    return g


def act_graph():
    g = Graph()
    width, _, out, x = trunk(g)
    a = g.act(x, "relu", "relu")
    a = g.add(a, g.act(x, "tanh", "tanh"), "activations")
    return readout(g, a, out)


def add_graph():
    g = Graph()
    width, _, out, x = trunk(g)
    y = g.linear(g.input("y", g.dims["in"], encoding="dense"), width, "W_y")
    return readout(g, g.add(x, y, "sum"), out)


def bias_graph():
    g = Graph()
    width, _, out, x = trunk(g)
    return readout(g, g.bias(x, "bias", dims=(width,), zero_init=False), out)


def dropout_graph():
    g = Graph()
    _, _, out, x = trunk(g)
    a = g.dropout(x, p=.2, name="coordinate", per="coordinate")
    b = g.dropout(x, p=.4, name="example", per="example")
    return readout(g, g.add(a, b, "dropouts"), out)


def gain_graph():
    g = Graph()
    width, _, out, x = trunk(g)
    return readout(g, g.gain(x, "gain", (width,)), out)


def lerp_graph():
    g = Graph()
    width, _, out, x = trunk(g)
    y = g.linear(g.input("y", g.dims["in"], encoding="dense"), width, "W_y")
    return readout(g, g.lerp(x, y, "blend", "weight", (width,)), out)


def mul_graph():
    g = Graph()
    width, _, out, x = trunk(g)
    y = g.linear(g.input("y", g.dims["in"], encoding="dense"), width, "W_y")
    return readout(g, g.mul(x, y, "product"), out)


def norm_graph():
    g = Graph()
    width, _, out, x = trunk(g)
    a = g.norm(x, "rms", over=(width,), eps=1e-5, kind="rms")
    b = g.norm(x, "l2", gain=False, over=(width,), eps=1e-3, kind="l2")
    return readout(g, g.add(a, b, "norms"), out)


def offset_graph():
    g = Graph()
    _, _, out, x = trunk(g)
    return readout(g, g.offset(x, "offset", value=2.0), out)


def scale_graph():
    g = Graph()
    _, _, out, x = trunk(g)
    a = g.scale(x, Mono.of(width=-1), "inverse_width")
    return readout(g, a, out)


def reshape_graph():
    g = Graph()
    width, _, out, x = trunk(g)
    heads, head = g.dim("heads"), g.dim("head", width=1)
    # width and heads*head have the same monomial and matching base sizes.
    split = g.reshape(x, (heads, head), "split")
    joined = g.reshape(split, (width,), "join")
    return readout(g, joined, out)


def expand_graph():
    g = Graph()
    width, _, out, x = trunk(g)
    heads = g.dim("heads", heads=1)
    expanded = g.expand(x, (heads, width), "expanded")
    return readout(g, expanded, out)


def linear_graph():
    g = Graph()
    d_in, width, _, out = dims(g)
    x = g.input("x", d_in, encoding="dense")
    return readout(g, g.linear(x, width, "target_linear"), out)


def concat_graph():
    g = Graph()
    width, wide, out, x = trunk(g)
    y = g.linear(g.input("y", g.dims["in"], encoding="dense"), width, "W_y")
    return readout(g, g.concat([x, y], (wide,), "parts"), out)


def contract_graph():
    g = Graph()
    width, _, out, x = trunk(g)
    y = g.linear(g.input("y", g.dims["in"], encoding="dense"), width, "W_y")
    scores = g.contract(x, y, width, "scores", scale=Mono.of(width=Fraction(-1, 2)))
    probs = g.softmax(scores, "probs", mask="none", keys=Mono.of(seq=1))
    return readout(g, g.attend(probs, y, "average", keys=Mono.of(seq=1)), out)


def softmax_graph():
    g = Graph()
    width, _, out, x = trunk(g)
    keys = g.linear(g.input("keys", g.dims["in"], encoding="dense"), width, "W_keys")
    values = g.linear(g.input("values", g.dims["in"], encoding="dense"), width, "W_values")
    scores = g.contract(x, keys, width, "scores", scale=Mono.of(width=-1))
    probs = g.softmax(scores, "target_softmax", mask="none", keys=Mono.of(seq=1))
    return readout(g, g.attend(probs, values, "average", keys=Mono.of(seq=1)), out)


def attend_graph():
    g = Graph()
    width, _, out, x = trunk(g)
    keys = g.linear(g.input("keys", g.dims["in"], encoding="dense"), width, "W_keys")
    values = g.linear(g.input("values", g.dims["in"], encoding="dense"), width, "W_values")
    scores = g.contract(x, keys, width, "scores", scale=Mono.of(width=-1))
    probs = g.softmax(scores, "probs", mask="none", keys=Mono.of(seq=1))
    return readout(g, g.attend(probs, values, "target_attend", keys=Mono.of(seq=1)), out)


def rope_graph():
    g = Graph()
    width, _, out, x = trunk(g)
    return readout(g, g.rope(x, "target_rope", width, position_scale=2), out)


def stream_graph():
    g = Graph()
    width, _, out, x = trunk(g)
    stream = g.stream(x, "target_stream", Mono.of(depth=1))
    return readout(g, stream, out)


def residual_graph():
    g = Graph()
    width, _, out, x = trunk(g)
    stream = g.stream(x, "stream", Mono.of(depth=1))
    branch = g.linear(stream, width, "W_branch")
    updated = g.residual(stream, branch, "target_residual", scale=Mono.of(depth=-1))
    return readout(g, updated, out)
