"""Helpers of the minimum-width tests: the residual MLP and its model."""
from fractions import Fraction

from tensor_engine import SGD, derive_for, parameterize
from tensor_engine.exponents import Mono
from tensor_engine.graph import Graph
from tensor_engine.torch_model import GraphModel, Shape


def residual_mlp(depth, act, alpha=Fraction(1, 2), dense=False, biases=False):
    """The residual MLP of `residual_init_window`, unrolled: an embedding (lookup or dense), then per block act, one
    matrix, the multiplier depth^-alpha and the add to the stream, and a head."""
    g = Graph()
    d = g.dim("hidden", width=1)
    source = g.input("x", g.dim("in"), encoding="dense") if dense else g.input("tokens", g.dim("vocab"))
    h = g.linear(source, d, "embed")
    for l in range(depth):
        branch = g.linear(g.act(h, act, name=f"a{l}"), d, f"W{l}")
        if biases:
            branch = g.bias(branch, f"b{l}", zero_init=True)
        a = alpha[l] if isinstance(alpha, (list, tuple)) else alpha
        h = g.add(h, g.scale(branch, Mono.of(depth=-Fraction(a)), name=f"s{l}"), f"h{l + 1}")
    g.loss(g.linear(h, g.dim("out"), "W_out"))
    return g


def residual_model(depth, act, alpha=Fraction(1, 2), width=64, dense=False, base_std=None, **kwargs):
    graph = residual_mlp(depth, act, alpha, dense, **kwargs)
    d = derive_for(graph, SGD)
    shape = Shape({"in": 8, "hidden": width, "out": 4, "vocab": 50}, {"width": 1.0, "depth": float(depth)}, {})
    return GraphModel(graph, d, parameterize(d, SGD), shape, base_std=base_std).double()
