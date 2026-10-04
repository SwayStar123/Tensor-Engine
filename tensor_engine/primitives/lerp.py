"""lerp: a + w (b - a) with a learned (O(1)) interpolation weight w, e.g. hourglass skips. The weight is a vector
parameter of dims ``dims`` (a suffix of the operands' dims, or one scalar)."""
from __future__ import annotations

import math

from .. import provenance, rules
from ..claims import GAIN_PARAM_GRADIENT, LERP_BACKWARD, LERP_DELTA, LERP_FORWARD
from ..exponents import ONE, mono_max
from ..graph import Dim, Graph, Tensor
from .base import Primitive


class Lerp(Primitive):
    kind = "lerp"
    sums_operands = True

    claims = ("LERP_FORWARD", "LERP_DELTA", "LERP_BACKWARD", "GAIN_PARAM_GRADIENT")

    builders = ("lerp",)

    @staticmethod
    def lerp(graph: Graph, a: Tensor, b: Tensor, name: str, param_name: str, dims: tuple[Dim, ...] = ()) -> Tensor:
        """``a + w * (b - a)`` with a learned (O(1)) interpolation weight w, e.g. hourglass skips."""
        graph._same(a, b)
        p = graph.params.get(param_name) or graph._param(param_name, dims)
        return graph._op(Lerp.kind, (a, b), a.dims, name, param=p)

    # ----- theory --------------------------------------------------------------------------------------------------
    def forward(self, op, xs, p, ctx):
        return LERP_FORWARD.exponent(a=xs[0], b=xs[1], sigma=p.sigma)

    def delta(self, op, xs, dxs, p, ctx):
        (a, b), (da, db) = xs, dxs
        return rules._present(LERP_DELTA, da=da, db=db, sigma=p.sigma, mu=p.mu if p else None, a=a, b=b,
                              grown=p.grown)

    def backward(self, op, xs, g, p, factor, a):
        # to the end: claims.LERP_BACKWARD (g + sigma); to the start: dy (1 - w), at most max(g, g + sigma)
        (to_end,) = LERP_BACKWARD.exponent(g=g, sigma=p.sigma)
        return [g.max(to_end), to_end]

    def param_activation(self, op, xs, a, factor=ONE):
        return rules._pick(GAIN_PARAM_GRADIENT.exponent(copies=rules._broadcast(op), x=xs[0].max(xs[1]), mean=ONE,
                                                        noise=ONE), a)

    def carried(self, op):
        return op.inputs

    def own_through(self, op, ins, fwd, scales, ctx):
        return mono_max([v for v in ins if v is not None])

    # ----- structural zeros: (1 - w) a + w b -----------------------------------------------------------------------
    def forward_zero(self, op, z, pz):
        return z[0] and (z[1] or pz)

    def backward_zero(self, op, z, pz):
        return [False, bool(pz)], z[0] and z[1]                 # d a = (1 - w) g, d b = w g, d w = g (b - a)

    def changes(self, op, d, z0, z1, dp, pz0):
        return d[0] or (dp and not (z1[0] and z1[1])) or (not pz0 and d[1])   # da + dw (b1 - a1) + w0 (db - da)

    def init_parity(self, op, xs, sweep):
        return provenance.par_merge(xs[0], xs[1])

    # ----- execution -------------------------------------------------------------------------------------------------
    def run(self, op, xs, w, ctx):
        return xs[0] + w * (xs[1] - xs[0])

    def predict(self, op, xs, ctx):
        """(1 - w) a + w b with a random weight of std s independent of a and b, and a and b uncorrelated at a position
        (an approximation): E[out^2] = (1 + s^2) a^2 + s^2 b^2."""
        from .base import weight_std
        (ra, pa), (rb, pb) = xs
        s2 = weight_std(op, ctx) ** 2
        power = (1 + s2) * ra * ra + s2 * rb * rb
        return math.sqrt(power), ((1 + s2) * ra * ra * pa + s2 * rb * rb * pb) / power

    def limit(self, op, model, xs, layer, name):
        """a + w (b - a): the difference (linear), its product with the weight (bilinear, the weight broadcast over the
        operands' other dims: its backward sums over them), the sum."""
        from ..tp.series import Scalar
        tape = model.tape
        a, b = xs
        axes = model.act_axes(op.output.dims)
        step = tape.bilinear(lambda w, diff: w * diff, model.param(op, layer),
                             tape.add(b, tape.scale(a, Scalar(-1.0))), axes)
        return tape.add(a, step, name)
