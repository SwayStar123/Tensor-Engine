"""add: a + b of two activations with the same dims."""
from __future__ import annotations


from ..graph import Graph, Tensor
from ..defn import pointwise, term
from ..defn import rules as exponents
from .base import BaseValue, Dependence, InitRows, Primitive, Sums, mix, own_sum, released_zeros_stated


def _expression(a, b):
    return term.co("add", a, b)


class Add(BaseValue, InitRows, Primitive):
    kind = "add"
    rule_set, assumes, own_stated = exponents.declare(kind, exponents.binary("add"))
    claims = rule_set.claims()
    builders = ("add",)

    def defn(self, op):
        out = _expression(*pointwise.inputs(op))
        return term.Defn(out, lambda xs, w, ctx: xs[0] + xs[1])

    sums = Sums.NONE  # two operands: an O(1) sum, not an accumulation

    @staticmethod
    def add(graph: Graph, a: Tensor, b: Tensor, name: str | None = None) -> Tensor:
        graph._same(a, b)
        return graph._op(Add.kind, (a, b), a.dims, name or f"{a.name}+{b.name}")

    stated = released_zeros_stated

    def dependence(self, op):
        # claims.ADD_FORWARD's orthogonal parts, `mix`, the first step's sum_kurtosis
        return Dependence(((0, 1),), sum=True)

    def coherence_sign(self, op, own):
        # the coefficient is linear in the change; a sum fed to a trained matrix has no sign rule for x . x'
        return f"{op.output.name} feeds a trained matrix and has no sign rule" if own else None

    def own_gains(self, op):
        return own_sum()

    def scalar_function(self, op):
        return ()

    def predict(self, op, xs, ctx):
        return mix(xs[0], xs[1])
