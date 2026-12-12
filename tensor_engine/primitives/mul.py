"""mul: the elementwise product a * b of two activations (e.g. a GLU gate)."""
from __future__ import annotations

from collections import Counter

from .. import provenance, rules
from ..assumptions import JOINT_CAPTURE_INDEPENDENCE, JointLaw
from ..capture import Law
from ..exponents import mono_max
from ..graph import Graph, Tensor
from ..lipschitz import OpBound, least
from ..defn import pointwise, term
from ..defn import rules as exponents
from .base import (first_order, CARRIES, NARROWED, ZERO, Dependence, OwnGains, Primitive, Sums, heavier,
                   rescaled, scaled_tail, subgaussian)


def _expression(a, b):
    return term.co("mul", a, b)


class Mul(Primitive):
    kind = "mul"
    rule_set, assumes, own_stated = exponents.declare(kind, exponents.binary("mul"))
    claims = rule_set.claims()
    sums_operands = False
    unit_constant = False
    gradient_order = first_order
    first_step_profile = CARRIES  # `Stat.profile`: elementwise, per input of the output's dims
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

    def entry_tail(self, op, tails):
        # a bounded factor keeps the other's tail (`heavier`: independent where both are, if their random sources are
        # disjoint); two sub-Gaussian ones make a sub-exponential (h * h)
        return scaled_tail(op, heavier(op, *tails)) if sum(map(subgaussian, tails)) <= 1 else None

    def capture_law(self, op, laws, scales):
        if Law.UNKNOWN in laws:
            return Law.UNKNOWN
        powers = sum((_powers(x) for x in op.inputs), Counter())
        if Law.DIFFUSE in laws and max(powers.values()) > 1:
            # a product of powers of shared factors: of even powers it is >= 0 with a Theta(1) mean share (x * x has
            # mean E x^2); else its law is not derived (x^3 of a symmetric x is centred, of a skewed one not)
            return Law.MEAN if all(k % 2 == 0 for k in powers.values()) else Law.UNKNOWN
        if Law.DIFFUSE not in laws:
            return Law.FRAME if laws == [Law.FRAME, Law.FRAME] else Law.MEAN
        return Law.DIFFUSE if scales.assumptions.capture_joint_law is JointLaw.INDEPENDENT else Law.UNKNOWN

    def capture_stated(self, op, laws, scales):
        used = Law.DIFFUSE in laws and self.capture_law(op, laws, scales) is Law.DIFFUSE
        return (JOINT_CAPTURE_INDEPENDENCE,) if used else ()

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

    def lipschitz_layouts(self, op):
        return True                    # entrywise

    def lipschitz(self, op, xs, weight, ctx):
        # |ab - a'b'| <= |a - a'| |b| + |a'| |b - b'| entrywise: each RMS change times the other's largest entry
        a, b = xs
        size = least(a.size_in("rms") * b.size_in("max"), a.size_in("max") * b.size_in("rms"))
        return OpBound(("rms", "rms"), (b.size_in("max"), a.size_in("max")), size)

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

    def limit(self, op, model, xs, layer, name):
        a, b = xs       # the broadcast operand's axes, as `Tape.add`'s (a pairwise score tensor's keep "K")
        return model.tape.bilinear(model.fn(op), a, b, a.axes if len(a.axes) >= len(b.axes) else b.axes, name=name)


def _powers(t, seen=None) -> Counter:
    """The factors of a chain of `mul` ops ending at ``t`` (each a tensor no `mul` produced) with their powers."""
    seen = {} if seen is None else seen
    if t.producer is None or t.producer.kind != Mul.kind:
        return Counter({t.name: 1})
    if t.name not in seen:
        seen[t.name] = sum((_powers(x, seen) for x in t.producer.inputs), Counter())
    return seen[t.name]
