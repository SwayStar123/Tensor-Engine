"""mul: the elementwise product a * b of two activations (e.g. a GLU gate)."""
from __future__ import annotations

import math
from collections import Counter

from .. import provenance, rulelang, rules
from ..assumptions import JOINT_CAPTURE_INDEPENDENCE, PRODUCT_CHANGE_MOMENTS, JointLaw
from ..capture import Law
from ..checks import Fired
from ..exponents import mono_max
from ..graph import Graph, Tensor
from ..lipschitz import OpBound, least
from ..rulelang import DX, G, X, Change, Input, claim, present
from ..index_maps import position_wise
from .base import (first_order, CARRIES, NARROWED, NONNEGATIVE, ZERO, Dependence, OwnGains, Primitive, Sums, heavier,
                   rescaled, scaled_tail, subgaussian, weaker, same_axes, NONPOSITIVE)


class Mul(Primitive):
    first_step_requires_lost = True
    kind = "mul"
    reads_moments = True    # E|ab| = E|a| E|b| and the kurtoses' product, of operands proven independent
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
        return position_wise(op)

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

        import numpy as np

        from .. import lost
        from ..along import Along, elementwise_size, fixed_size, identical_axes, nonnegative, product
        from ..step_constants import (GaussianProduct, StepRule, gaussian_factors, product_stat, scaled,
                                      shared_factor_of)
        from ..use_kernels import Uses
        a, b = xs
        ua, ub = sc.uses_of(a), sc.uses_of(b)
        # independent factors: the correlation of the product across uses is the product of the factors' (claims.MUL_FORWARD)
        out = Uses(ua.within * ub.within, ua.across_matrix * ub.across_matrix)
        # and so are their second moments along fixed axes (`Graph.mul` takes operands of the output's dims)
        size = elementwise_size(op, (a.along, b.along), sc.ctx)
        scales = tuple(shared_factor_of(x, identical_axes(x.along, op.output.dims, sc.ctx)) for x in (b, a))
        along = product(a.along, b.along, size)
        mean_square = (float(np.diag(a.along.second(size) * b.along.second(size)).mean())
                       if size > 1 and along is not None else 1.0)

        def backward(g):
            gsize = elementwise_size(op, (g.along, a.along, b.along), sc.ctx)
            unknown = g.lost is not None and g.lost.unknown     # carried: the product's lost direction is g's times b
            rows = fixed_size(op.output.dims, sc.ctx) if g.lost is not None and not unknown and not g.lost.empty else 0
            out = []
            for to, other, scale in zip(op.inputs, (b, a), scales):
                moments = g.lost if unknown else lost.only_if_empty(g.lost)
                reason = g.lost_reason or "the product does not transport these lost directions"
                grad = product_stat(sc, to, g, other, shared=g.shared_scale + scale)
                if rows and other.gated and other.value is None:
                    reason = "per-use product factors are unconditioned"
                elif (rows and not g.lost.own_only and not g.lost.stored and g.lost.psi.shape[1:] == (rows, rows)
                      and lost.supported(rows) and mean_square > 0
                      and (rows == 1 or other.along is not None and other.along.mean is not None
                           and g.along is not None)):
                    # Coordinate overlaps concentrate unless the factor is a realised row constant.
                    second = np.ones((1, 1)) if rows == 1 else other.along.second(rows)
                    if other.value is not None and other.rms:
                        second = np.outer(other.value, other.value) / other.rms ** 2
                    sigma = np.ones((1, 1)) if rows == 1 else Along(0.0, g.along.cov).second(rows)
                    base_ms = float((sigma.diagonal() * second.diagonal()).mean())
                    if base_ms > 0:
                        pair = other.rms * second / math.sqrt(mean_square)
                        moments = lost.transformed(g.lost, lambda m: m * pair)
                        if g.lost.deficit is not None:
                            moments = replace(moments, deficit=g.lost.deficit * second * other.rms ** 2)
                        base = g.base_ms * base_ms * other.rms ** 2
                        removed = moments.removed_ms
                        magnitude = abs(base) + (float(np.abs(moments.deficit.diagonal()).mean())
                                                 if moments.deficit is not None else 0.0)
                        energy = nonnegative(base - removed, magnitude, rows + 7, "the product's gradient mean square")
                        grad = scaled(grad, math.sqrt(energy) / grad.rms if grad.rms else 0.0)
                out.append(replace(grad, along=product(g.along, other.along, gsize),
                                   lost=moments, lost_reason=reason if moments is None else None))
            return tuple(out)
        # E|ab| = E|a| E|b|
        rms = a.rms * b.rms * math.sqrt(mean_square)
        # a row law times realised values (a latent draw's, the same along the growing dims) is kept, rescaled per
        # fixed entry as `along` says (one constant keeps `GAUSSIAN_ROWS`); the product of independent factors' entries
        # is a product of their Gaussians
        row = None
        if not _no_row_law(a, b):
            for x, other in ((a, b), (b, a)):
                if gaussian_factors(x) and other.value is not None:
                    row = x.row if np.ptp(other.value) == 0 else GaussianProduct(gaussian_factors(x))
            row = row or GaussianProduct(gaussian_factors(a) + gaussian_factors(b))
        return StepRule(backward, abs_mean=a.abs * b.abs, kurt=a.kurt * b.kurt, uses=out, structured=True,
                        along=along, rms=rms, row=row)

    def limit(self, op, model, xs, layer, name):
        a, b = xs       # the broadcast operand's axes, as `Tape.add`'s (a pairwise score tensor's keep "K")
        return model.tape.bilinear(model.fn(op), a, b, a.axes if len(a.axes) >= len(b.axes) else b.axes, name=name)


def _no_row_law(a, b) -> Fired:
    """Whether the entries of the product of independent ``a`` and ``b`` have no derived row law: neither is a row law
    (`gaussian_factors`) times realised values (`Stat.value`), nor are both products of Gaussians."""
    from ..step_constants import gaussian_factors
    realised = any(gaussian_factors(x) and other.value is not None for x, other in ((a, b), (b, a)))
    return not realised and (gaussian_factors(a) is None or gaussian_factors(b) is None)


def _powers(t, seen=None) -> Counter:
    """The factors of a chain of `mul` ops ending at ``t`` (each a tensor no `mul` produced) with their powers."""
    seen = {} if seen is None else seen
    if t.producer is None or t.producer.kind != Mul.kind:
        return Counter({t.name: 1})
    if t.name not in seen:
        seen[t.name] = sum((_powers(x, seen) for x in t.producer.inputs), Counter())
    return seen[t.name]
