"""scale: x times a constant ``factor`` (fixed, or None: a free multiplier the engine derives)."""
from __future__ import annotations

from .. import rules
from ..claims import GAIN_BACKWARD, GAIN_FORWARD
from .base import Primitive


class Scale(Primitive):
    kind = "scale"
    output_factor = True
    keeps_entries = True

    claims = ("GAIN_FORWARD", "GAIN_BACKWARD")

    # ----- theory: a fixed (or free) multiplier --------------------------------------------------------------------
    def forward(self, op, xs, p, ctx):
        return GAIN_FORWARD.exponent(sigma=ctx.factor(op), x=xs[0])

    def delta(self, op, xs, dxs, p, ctx):
        return rules._present(GAIN_FORWARD, sigma=ctx.factor(op), x=dxs[0])     # linear: the change is scaled alike

    def backward(self, op, xs, g, p, factor, a):
        return GAIN_BACKWARD.exponent(g=g, sigma=factor)

    def carried(self, op):
        return op.inputs

    def own_through(self, op, ins, fwd, scales, ctx):
        return ins[0] + ctx.factor(op)

    def forward_zero(self, op, z, pz):
        return z[0]

    def backward_zero(self, op, z, pz):
        return [False], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

    def init_parity(self, op, xs, sweep):
        return xs[0]

    def run(self, op, xs, w, ctx):
        return xs[0] * ctx.factor(op)

    def predict(self, op, xs, ctx):
        return xs[0][0] * ctx.factor(op), xs[0][1]

    def limit(self, op, model, xs, layer, name):
        return model.tape.scale(xs[0], model.factor(op), name)

    def limit_fluctuation(self, op, model, layer, exponent, coef):
        f = model.factor(op)
        return exponent + f.exp, coef * abs(f.coef)
