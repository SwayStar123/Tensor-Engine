"""Conformance graphs for width-scaled terms between dense linear maps."""
from functools import wraps

from ..graph import DENSE, Graph
from ..objectives import CROSS_ENTROPY
from .program import dims


def width_probe(*, width="width", side=None):
    """Give each exercised result a loss through a matrix over all the feature labels that survive its term."""
    def wrap(exercise):
        @wraps(exercise)
        def graph():
            from ..primitives import of
            g = Graph()
            d = g.dim(width, width=1)
            h = g.linear(g.input("x", g.dim("in"), encoding=DENSE), d, "W_in")
            if side is not None:
                h = g.reshape(h, h.dims, "spatial")
                h.producer.attrs.update(physical_shape=("batch", d, side, side), source_batch_axis=0)
            out = g.dim("out")
            for value, name in exercise(g, h, d):
                op = value.producer
                over = dims(of(op).defn(op).out)
                g.loss(g.linear(value, out, name, over=over), CROSS_ENTROPY)
            return g
        return graph
    return wrap
