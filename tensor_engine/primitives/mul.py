"""mul: the elementwise product a * b of two activations (e.g. a GLU gate)."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace

from .. import provenance, rulelang, rules
from ..assumptions import JOINT_CAPTURE_INDEPENDENCE, PRODUCT_CHANGE_MOMENTS, JointLaw
from ..capture import Law
from ..exponents import mono_max
from ..graph import Graph, Tensor
from ..lipschitz import OpBound, least
from ..rulelang import DX, G, X, Change, Input, claim, present
from ..index_maps import position_wise
from .base import (first_order, CARRIES, NARROWED, NONNEGATIVE, ZERO, Dependence, OwnGains, Primitive, Sums, heavier,
                   rescaled, scaled_tail, subgaussian, weaker, same_axes, NONPOSITIVE)


class Mul(Primitive):
    kind = "mul"
    sums_operands = False
    unit_constant = False
    gradient_order = first_order
    first_step_profile = CARRIES  # `Stat.profile`: elementwise, per input of the output's dims
    elementwise = True
    layout_preserving = True
    equivariant = True

    def keeps_entries(self, op):
        return False

    def axis_links(self, op):
        return same_axes(op, [0, 1])

    builders = ("mul",)
    assumes = (PRODUCT_CHANGE_MOMENTS,)     # its change: `rules._product_delta` (claims.MUL_DELTA)

    sums = Sums.NONE  # elementwise

    def index_map(self, op):
        from . import of
        # a gate with a structurally zero part (a `zero` below it) reads nothing of the other factor there: no read
        # through either operand is certain
        decl = position_wise(op)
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

    def entry_floor(self, op, floors):
        # a product of even powers of shared factors is nonnegative (h * h); of floored factors, at least their floors'
        if op.has_factor:
            return None
        if all(k % 2 == 0 for k in _powers(op.output).values()):
            return weaker(*floors) if None not in floors else NONNEGATIVE
        return weaker(*floors)

    def entry_ceiling(self, op, floors, ceilings):
        # a product of one-signed factors, an odd number of them nonpositive
        signs = [1 if f is not None else -1 if c is not None else None for f, c in zip(floors, ceilings)]
        if op.has_factor or None in signs:
            return None
        return NONPOSITIVE if signs.count(-1) % 2 else None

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

    # ----- theory --------------------------------------------------------------------------------------------------
    # its change: da b + a db + da db (claims.MUL_DELTA)
    rule_set = rulelang.RuleSet(
        "mul", forward=claim("MUL_FORWARD", a=X, b=Input(1)),
        delta=present("MUL_DELTA", a=X, da=DX, b=Input(1), db=Change(1)),
        backward=(claim("MUL_BACKWARD", g=G, other=Input(1)), claim("MUL_BACKWARD", g=G, other=X)))
    claims = rule_set.claims()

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

    # ----- structural zeros: a * b ---------------------------------------------------------------------------------
    def forward_zero(self, op, z, pz):
        return z[0] or z[1]

    def backward_zero(self, op, z, pz):
        return [z[1], z[0]], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return (d[0] and not z1[1]) or (not z0[0] and d[1])     # da b1 + a0 db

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

    def run(self, op, xs, w, ctx):
        return xs[0] * xs[1]

    def predict(self, op, xs, ctx):
        (x, rho), (y, sigma) = xs
        return x * y, rho * sigma

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        from dataclasses import replace

        from ..along import elementwise_size, product
        from ..step_constants import StepRule, product_stat
        from ..use_kernels import Uses
        a, b = xs
        ua, ub = sc.uses_of(a), sc.uses_of(b)
        # independent factors: the correlation of the product across uses is the product of the factors' (claims.MUL_FORWARD)
        out = Uses(ua.within * ub.within, ua.across_matrix * ub.across_matrix)
        # and so are their second moments along fixed axes (`Graph.mul` takes operands of the output's dims)
        size = elementwise_size(op, (a.along, b.along), sc.ctx)

        def backward(g):
            # claims.MUL_FORWARD / MUL_BACKWARD: independent factors; the gradient of one factor is g times the other.
            # (g o b) . a = g . y with E y^2 = E a^2 E b^2: each factor's gradient keeps g's radial share exactly, its
            # lost direction y o b (oblique)
            gsize = elementwise_size(op, (g.along, a.along, b.along), sc.ctx)
            return tuple(replace(product_stat(sc, to, g, other), along=product(g.along, other.along, gsize),
                                 oblique=g.projected)
                         for to, other in zip(op.inputs, (b, a)))
        # E|ab| = E|a| E|b|
        return StepRule(backward, abs_mean=a.abs * b.abs, kurt=a.kurt * b.kurt, uses=out, structured=True,
                        along=product(a.along, b.along, size))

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
