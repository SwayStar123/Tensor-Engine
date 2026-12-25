"""Shared builders: a corpus-style graph model, its certificate and recorded values (as `tests.test_lipschitz.graph_case`),
and the attained / certified ratio of one op at two chosen points (`OpCheck._measure`)."""
import math

import torch

from tensor_engine import Graph, lipschitz as L
from tensor_engine.activations import ACTIVATIONS
from tensor_engine.validate import draw_inputs
from tests.lipschitz_harness import SEQ, OpCheck, build


def make(graph, base=None, seq=SEQ, seed=0):
    model = build(graph, base, seed=seed).train(False)
    torch.manual_seed(0)
    inputs = draw_inputs(model, 2, seq)
    _, recorded = model(None, record=True, inputs=inputs)
    values = {**inputs, **{name: per_layer[0] for name, per_layer in recorded.items()}}
    return model, L.certify(model, seq), values


def check(made, name, seq=SEQ):
    model, cert, values = made
    op = next(o for o in model.graph.ops if o.output.name == name)
    return OpCheck(model, op, values, cert, seq)


def ratio(c, xs, xs2, w=None, w2=None):
    """attained change / certified change at the two points (the bound at the radii they reach)."""
    w = c.w0 if w is None else w
    w2 = c.w0 if w2 is None else w2
    change, allowed, _ = c._measure(xs, xs2, w, w2)
    return float(change) / float(allowed) if float(allowed) > 0 else math.nan


def acts_graph(fns):
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in")
    y = h
    for fn in fns:
        y = g.add(y, g.act(h, fn, f"act_{fn}"), f"sum_{fn}")
    g.loss(g.linear(y, g.dim("out"), "W_out"))
    return g


def unfloored():
    return [fn for fn, a in ACTIVATIONS.items() if not a.floored]
