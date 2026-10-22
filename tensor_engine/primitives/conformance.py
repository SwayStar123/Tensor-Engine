"""Small, primitive-local numerical conformance graphs."""
from __future__ import annotations

from fractions import Fraction

from ..exponents import Mono, ONE
from ..graph import Graph
from ..validate import ConformanceCase


BASE = {"in": 12, "width": 16, "heads": 2, "head_dim": 8, "out": 8, "merged": 32}
KW = (("ratios", (1, 2, 4)), ("base", BASE), ("batch", 2), ("seq", 8), ("seeds", 2),
      ("gradient_scale", "init"))


def _start():
    g = Graph()
    width = g.dim("width", width=1)
    x = g.linear(g.input("x", g.dim("in"), encoding="dense"), width, "W_in")
    return g, width, x


def _end(g, x):
    g.loss(g.linear(x, g.dim("out"), "W_out"))
    return g


def _unary(kind):
    g, width, x = _start()
    if kind == "act":
        x = g.act(g.act(x, "relu", "relu"), "sin", "sin")
    elif kind == "bias":
        x = g.bias(g.bias(x, "zero_bias", dims=(width,)), "random_bias", dims=(width,), zero_init=False)
    elif kind == "dropout":
        x = g.dropout(g.dropout(x, p=.2, name="coordinate"), p=.35, name="example", per="example")
    elif kind == "gain":
        x = g.gain(g.gain(x, "scalar_gain", ()), "vector_gain", (width,))
    elif kind == "norm":
        x = g.norm(g.norm(g.norm(x, "rms", kind="rms", eps=1e-5), "layer", kind="layer", eps=1e-4),
                   "l2", kind="l2", eps=1e-3)
    elif kind == "offset":
        x = g.offset(g.offset(x, "one", value=1.), "two", value=2.)
    elif kind == "rope":
        x = g.rope(g.rope(x, "rope", width, position_scale=.5), "inverse_rope", width,
                   inverse=True, position_scale=2.)
    elif kind == "scale":
        x = g.scale(g.scale(x, Mono.of(width=-1), "scaled_down"), ONE, "fixed_scale")
    elif kind == "reshape":
        heads, head_dim = g.dim("heads"), g.dim("head_dim", width=1)
        x = g.reshape(x, (heads, head_dim), "split")
        x = g.reshape(x, (width,), "merge")
    elif kind == "expand":
        heads = g.dim("heads")
        x = g.expand(x, (heads, width), "expanded")
        x = g.reshape(x, (g.dim("merged", width=1),), "merged")
    else:
        raise KeyError(kind)
    return _end(g, x)


def _binary(kind):
    g, width, a = _start()
    b = g.linear(g.input("z", g.dims["in"], encoding="dense"), width, "W_other")
    if kind == "add":
        y = g.add(a, b, "sum")
    elif kind == "mul":
        y = g.mul(a, b, "product")
    elif kind == "lerp":
        y = g.lerp(a, b, "interpolation", "weight", dims=(width,))
    elif kind == "concat":
        y = g.concat([a, b], (g.dim("merged", width=1),), "parts")
    else:
        raise KeyError(kind)
    return _end(g, y)


def _attention(kind):
    g = Graph()
    heads = g.dim("heads", heads=1)
    head_dim = g.dim("head_dim", width=1)
    model = g.dim("width", width=1, heads=1)
    x = g.input("x", model, encoding="dense")
    q = g.linear(x, (heads, head_dim), "W_q")
    k = g.linear(x, (heads, head_dim), "W_k")
    v = g.linear(x, (heads, head_dim), "W_v")
    scores = g.contract(q, k, head_dim, "scores", scale=Mono.of(width=Fraction(-1, 2)))
    probs = g.softmax(scores, "probs", mask="none")
    context = g.attend(probs, v, "context")
    return _end(g, g.reshape(context, (model,), "merge"))


def _stream(kind):
    g, width, x = _start()
    stream = g.stream(x, "stream", Mono.of(depth=1))
    branch = g.act(g.linear(stream, width, "W_branch"), "relu", "branch")
    y = g.residual(stream, branch, "residual", scale=Mono.of(depth=-1))
    return _end(g, y)


def graph(kind):
    if kind in {"act", "bias", "dropout", "expand", "gain", "norm", "offset", "reshape", "rope", "scale",
                }:
        return _unary(kind)
    if kind in {"add", "concat", "lerp", "mul"}:
        return _binary(kind)
    if kind in {"attend", "contract", "softmax"}:
        return _attention(kind)
    if kind == "linear":
        g, _, x = _start()
        return _end(g, x)
    if kind in {"residual", "stream"}:
        return _stream(kind)
    raise KeyError(kind)


def case(kind):
    if kind in {"residual", "stream"}:
        axes = ("width", "depth")
        kwargs = KW + (("base_depth", {"stream": 2}),)
    elif kind in {"attend", "contract"}:
        axes = ("width", "heads", "seq")
        kwargs = KW
    elif kind == "softmax":
        axes = ("seq",)
        kwargs = KW
    else:
        axes = ("width",)
        kwargs = KW
    expected = ((
        ("delta", "W_out"), "small readout approaches its asymptotic update from below"
    ),) if kind in {"attend", "contract"} else ()
    tol = .7 if kind == "dropout" else .55 if kind in {"lerp", "residual", "stream"} else .35
    return ConformanceCase(lambda: graph(kind), axes=axes, optimizers=("adam",), tol=tol, kwargs=kwargs, expected=expected)
