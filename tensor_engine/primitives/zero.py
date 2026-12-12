"""zero: an exact zero tensor with the shape and layout of an activation."""
from __future__ import annotations


from ..defn.probe import width_probe
from ..graph import Graph, Tensor
from ..defn import pointwise, term
from ..defn import rules as exponents
from .base import Dependence, OwnGains, Primitive, Sums


def _expression(x):
    return term.Const(x.labels, 0.0, like=x)


class Zero(Primitive):
    kind = "zero"
    rule_set, assumes, own_stated = exponents.declare(kind, exponents.zero())
    builders = ("zero",)

    def defn(self, op):
        x, = pointwise.inputs(op)
        out = _expression(x)
        return term.Defn(out, lambda xs, w, ctx: xs[0].new_zeros(xs[0].shape))

    sums = Sums.NONE  # a constant

    @staticmethod
    def zero(graph: Graph, x: Tensor, name: str | None = None) -> Tensor:
        return graph._op(Zero.kind, (x,), x.dims, name or f"zero({x.name})")

    def dependence(self, op):
        return Dependence()     # an exact zero

    def lineage(self, op, ins, sweep):
        return {}                           # an exact zero reads nothing

    def own_gains(self, op):
        return OwnGains(lambda xs, y, a: (None,) * len(xs))

    def constants(self, op, step):
        import torch
        return torch.zeros(step.out_shape, dtype=torch.float64)

    def predict(self, op, xs, ctx):
        return 0.0, 0.0


    def conformance_case(self):
        from ..validate import SMALL_SIZES, ConformanceCase
        return ConformanceCase(conformance_graph, allowance=SMALL_SIZES, optimizers=("adam",),
                               kwargs=(("base", {"in": 16, "width": 32, "out": 8}),
                                       ("seq", 3), ("batch", 2), ("seeds", 8)))


@width_probe()
def conformance_graph(g, h, width):
    yield g.add(h, g.zero(h, "zero"), "with_zero"), "W_out"
