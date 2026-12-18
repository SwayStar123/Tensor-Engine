"""mul: the elementwise product a * b of two activations (e.g. a GLU gate)."""
from __future__ import annotations

from dataclasses import replace

from .. import provenance
from ..assumptions import JOINT_CAPTURE_INDEPENDENCE, JointLaw
from ..capture import Law
from ..graph import Graph, Tensor
from ..defn import pointwise, term
from ..defn.scalar import powers
from ..defn import rules as exponents
from .base import (NARROWED, ZERO, Dependence, Primitive, Sums, heavier,
                   rescaled, scaled_tail, subgaussian)


def _expression(a, b):
    return term.co("mul", a, b)


class Mul(Primitive):
    kind = "mul"
    rule_set, assumes, _ = exponents.declare(kind, exponents.binary("mul"))
    claims = rule_set.claims()
    sums_operands = False
    unit_constant = False
    equivariant = True

    builders = ("mul",)

    def defn(self, op):
        out = _expression(*pointwise.inputs(op))
        return term.Defn(out, lambda xs, w, ctx: xs[0] * xs[1], origins=pointwise.sources(op, out))

    sums = Sums.NONE  # elementwise

    def index_map(self, op):
        from . import of
        # a gate with a structurally zero part (a `zero` below it) reads nothing of the other factor there: no read
        # through either operand is certain
        decl = super().index_map(op)
        if not any(of(o).forward_zero(o, [False] * len(o.inputs), None if o.param is None else False)
                   for o in Graph.upstream_ops(op.inputs)):      # an op that is zero whatever its inputs
            return decl
        return replace(decl, inputs=tuple(replace(m, passes=False, unsure=True) for m in decl.inputs))

    def multiplicative_inputs(self, op):
        return ((0, 1), (1, 0))

    def exchangeable_inputs(self, op):
        return (0, 1)           # a b = b a

    @staticmethod
    def mul(graph: Graph, a: Tensor, b: Tensor, name: str | None = None) -> Tensor:
        """Elementwise product of two activations (e.g. a GLU gate)."""
        graph._same(a, b)
        return graph._op(Mul.kind, (a, b), a.dims, name or f"{a.name}*{b.name}")

    def entry_tail(self, op, tails):
        # a bounded factor keeps the other's tail (`heavier`: independent where both are, if their random sources are
        # disjoint); two sub-Gaussian ones make a sub-exponential (h * h)
        return scaled_tail(op, heavier(op, *tails)) if sum(map(subgaussian, tails)) <= 1 else None

    def capture_law(self, op, laws, scales):
        if Law.UNKNOWN in laws:
            return Law.UNKNOWN
        counts = powers(op.inputs)
        if Law.DIFFUSE in laws and counts is None:
            return Law.UNKNOWN
        if Law.DIFFUSE in laws and counts[0]:
            # a product of powers of shared factors: of even powers it is >= 0 with a Theta(1) mean share (x * x has
            # mean E x^2); else its law is not derived (x^3 of a symmetric x is centred, of a skewed one not)
            return Law.MEAN if counts[1] else Law.UNKNOWN
        if Law.DIFFUSE not in laws:
            return Law.FRAME if laws == [Law.FRAME, Law.FRAME] else Law.MEAN
        return Law.DIFFUSE if scales.assumptions.capture_joint_law is JointLaw.INDEPENDENT else Law.UNKNOWN

    def capture_stated(self, op, laws, scales):
        used = Law.DIFFUSE in laws and self.capture_law(op, laws, scales) is Law.DIFFUSE
        return (JOINT_CAPTURE_INDEPENDENCE,) if used else ()

    def copy_backward(self, op, xs, g, p, factor, a, numeric_scales, sym):
        """Centre each product VJP exactly to first order: ``d(g b) = dg b + g db``."""
        from ..copies import bilinear_centered
        return bilinear_centered(self, op, xs, g, p, factor, a, sym)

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

    def init_parity(self, op, xs, sweep):
        return provenance.par_mul(xs[0], xs[1])

    def scalar_function(self, op):
        return ()

    def jet(self, op, xs):
        return xs[0] * xs[1]

    def limit(self, op, model, xs, layer, name):
        a, b = xs       # the broadcast operand's axes, as `Tape.add`'s (a pairwise score tensor's keep "K")
        return model.tape.bilinear(model.fn(op), a, b, a.axes if len(a.axes) >= len(b.axes) else b.axes, name=name)
