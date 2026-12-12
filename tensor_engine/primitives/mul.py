"""mul: the elementwise product a * b of two activations (e.g. a GLU gate)."""
from __future__ import annotations


from ..graph import Graph, Tensor
from ..defn import pointwise, term
from ..defn import rules as exponents
from .base import Dependence, OwnGains, Primitive, Sums


def _expression(a, b):
    return term.co("mul", a, b)


class Mul(Primitive):
    kind = "mul"
    rule_set, assumes, own_stated = exponents.declare(kind, exponents.binary("mul"))
    claims = rule_set.claims()
    builders = ("mul",)

    def defn(self, op):
        out = _expression(*pointwise.inputs(op))
        return term.Defn(out, lambda xs, w, ctx: xs[0] * xs[1])

    sums = Sums.NONE  # elementwise

    @staticmethod
    def mul(graph: Graph, a: Tensor, b: Tensor, name: str | None = None) -> Tensor:
        """Elementwise product of two activations (e.g. a GLU gate)."""
        graph._same(a, b)
        return graph._op(Mul.kind, (a, b), a.dims, name or f"{a.name}*{b.name}")


    def dependence(self, op):
        return Dependence(((0, 1),))   # claims.MUL_FORWARD, `predict`, the first step's products

    def own_gains(self, op):
        return OwnGains(lambda xs, y, a: (xs[1], xs[0]), "times the other operand, a random factor")

    def scalar_function(self, op):
        return ()

    def predict(self, op, xs, ctx):
        (x, rho), (y, sigma) = xs
        return x * y, rho * sigma
