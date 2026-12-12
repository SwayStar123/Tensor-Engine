"""mul: the elementwise product a * b of two activations (e.g. a GLU gate)."""
from __future__ import annotations


from .. import provenance, rules
from ..exponents import mono_max
from ..graph import Graph, Tensor
from ..defn import pointwise, term
from ..defn import rules as exponents
from .base import (first_order, NARROWED, ZERO, Dependence, OwnGains, Primitive, Sums, rescaled)


def _expression(a, b):
    return term.co("mul", a, b)


class Mul(Primitive):
    kind = "mul"
    rule_set, assumes, own_stated = exponents.declare(kind, exponents.binary("mul"))
    claims = rule_set.claims()
    sums_operands = False
    gradient_order = first_order
    equivariant = True

    builders = ("mul",)

    def defn(self, op):
        out = _expression(*pointwise.inputs(op))
        return term.Defn(out, lambda xs, w, ctx: xs[0] * xs[1])

    sums = Sums.NONE  # elementwise

    def multiplicative_inputs(self, op):
        return ((0, 1), (1, 0))

    def exchangeable_inputs(self, op):
        return (0, 1)           # a b = b a

    @staticmethod
    def mul(graph: Graph, a: Tensor, b: Tensor, name: str | None = None) -> Tensor:
        """Elementwise product of two activations (e.g. a GLU gate)."""
        graph._same(a, b)
        return graph._op(Mul.kind, (a, b), a.dims, name or f"{a.name}*{b.name}")

    def copy_backward(self, op, xs, g, p, factor, a, numeric_scales, sym):
        """Centre each product VJP exactly to first order: ``d(g b) = dg b + g db``."""
        grads = rules.backward(op, xs, g, p, factor, a)
        centered = [{}, {}]
        for i, other in ((0, 1), (1, 0)):
            for axis in sym.axes[i]:
                terms = []
                part = sym.centered.get(axis)
                if part is not None:
                    terms.append(part + xs[other])
                dev = sym.devs[other].get(axis)
                if dev is not None:
                    terms.append(g + dev)
                centered[i][axis] = mono_max(terms) if terms else None
        return grads, centered

    def rescaling(self, op):
        return rescaled(op, {0: 1, 1: 1})

    def hidden_after(self, op, hidden):
        return NARROWED if hidden == ZERO else None     # 0 y = 0 for a finite y, as is w 0; -inf y has y's sign

    def linear_inputs(self, op):
        return (0, 1)

    def carried(self, op):
        return op.inputs

    def dependence(self, op):
        return Dependence(((0, 1),))   # claims.MUL_FORWARD, `predict`, the first step's products

    def own_gains(self, op):
        return OwnGains(lambda xs, y, a: (xs[1], xs[0]), "times the other operand, a random factor")

    def init_parity(self, op, xs, sweep):
        return provenance.par_mul(xs[0], xs[1])

    def constants(self, op, step):
        a, b = step.constants
        return (a * b).where((a != 0) & (b != 0), 0.0)

    def scalar_function(self, op):
        return ()

    def jet(self, op, xs):
        return xs[0] * xs[1]

    def predict(self, op, xs, ctx):
        (x, rho), (y, sigma) = xs
        return x * y, rho * sigma
