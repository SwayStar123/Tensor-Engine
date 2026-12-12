"""lerp: a + w (b - a) with a learned (O(1)) interpolation weight w, e.g. hourglass skips. The weight is a vector
parameter of dims ``dims`` (a suffix of the operands' dims, or one scalar)."""
from __future__ import annotations

import math

from .. import provenance
from ..capture import join_scaled, leading_indices
from ..exponents import mono_max
from ..graph import Dim, Graph, Tensor
from ..defn import pointwise, term
from ..defn import rules as exponents
from .base import (first_order, Dependence, Primitive, equal, own_sum, rescaled, weight_gradient, weight_std,
                   per_entry_support, use_positions)


def _expression(a, b, w):
    return term.co("add", a, term.co("mul", w, term.co("sub", b, a)))


class Lerp(Primitive):
    kind = "lerp"
    rule_set, assumes, own_stated = exponents.declare(kind, exponents.summary(exponents.interpolate, 2))
    claims = rule_set.claims()
    unit_constant = False
    gradient_order = first_order
    affine = True
    sums_operands = True

    builders = ("lerp",)

    def defn(self, op):
        out = _expression(*pointwise.inputs(op), pointwise.weight(op))
        return term.Defn(out, lambda xs, w, ctx: xs[0] + w * (xs[1] - xs[0]))

    def sum_rule(self, op, d):
        """Two operands (no growing sum); the weight gradient over its uses, P_eff the graph's positions."""
        return (weight_gradient(op, d, use_positions(op, d.graph)),) if op.param.trainable else ()

    @staticmethod
    def lerp(graph: Graph, a: Tensor, b: Tensor, name: str, param_name: str, dims: tuple[Dim, ...] = ()) -> Tensor:
        """``a + w * (b - a)`` with a learned (O(1)) interpolation weight w, e.g. hourglass skips."""
        graph._same(a, b)
        dims = graph._suffix(a, dims) if dims else ()        # broadcast against a's trailing axes when executed
        p = graph._param(param_name, dims, shared=True)
        return graph._op(Lerp.kind, (a, b), a.dims, name, param=p,
                         uses=graph._parameter_uses(a, dims, name=param_name))

    def capture_law(self, op, laws, scales):
        return join_scaled(laws, [scales[t.name] for t in op.inputs])

    def parameter_multiplied_inputs(self, op):
        return (0, 1)

    def capture_inputs(self, op, laws, scales):
        return leading_indices([scales[t.name] for t in op.inputs])

    def copy_backward(self, op, xs, g, p, factor, a, numeric_scales, sym):
        """Centre ``(1 - w) g`` and ``w g`` without losing the cancellation in the first Jacobian."""
        from .. import rules

        grads = rules.backward(op, xs, g, p, factor, a)
        centered = [{}, {}]
        for i in range(2):
            for axis in sym.axes[i]:
                if axis not in sym.out_axes:
                    centered[i][axis] = grads[i]
                    continue
                part = sym.centered.get(axis)
                terms = [] if part is None else [rules.backward(op, xs, part, p, factor, a)[i]]
                relative = sym.param_relative.get(axis)
                if relative is not None:
                    terms.append(grads[1] + relative)
                centered[i][axis] = mono_max(terms) if terms else None
        return grads, centered

    def param_roles(self, op):
        return ("diag",) * len(op.param.shape)              # w (b - a): one scalar map per entry

    def gradient_support(self, op):
        return per_entry_support(op)

    def rescaling(self, op):
        return rescaled(op, {0: 1, 1: 0}, equal(0, 1))     # a + w (b - a): w pinned

    def carried(self, op):
        return op.inputs

    def dependence(self, op):
        # claims.LERP_FORWARD's orthogonal ends, `predict`, the first step's sum_kurtosis
        return Dependence(((0, 1),), sum=True)

    def own_gains(self, op):
        return own_sum("its interpolation weights' coefficients are not derived")

    def init_parity(self, op, xs, sweep):
        return provenance.par_merge(xs[0], xs[1])

    def constants(self, op, step):
        a, b = step.constants
        return a.where((a == 0) & (b == 0), float("nan"))

    def predict(self, op, xs, ctx):
        """(1 - w) a + w b with a random weight of std s independent of a and b, and a and b uncorrelated at a position
        (an approximation): E[out^2] = (1 + s^2) a^2 + s^2 b^2."""
        (ra, pa), (rb, pb) = xs
        s2 = weight_std(op, ctx) ** 2
        power = (1 + s2) * ra * ra + s2 * rb * rb
        return math.sqrt(power), ((1 + s2) * ra * ra * pa + s2 * rb * rb * pb) / power
