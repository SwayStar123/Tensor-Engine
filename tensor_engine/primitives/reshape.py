"""reshape: regroup feature dims (same entries, new dims); also a slice of the features (``slice=True``)."""
from __future__ import annotations

from .. import rules
from ..claims import RESHAPE_FORWARD
from .base import Primitive


class Reshape(Primitive):
    kind = "reshape"
    keeps_entries = True

    claims = ("RESHAPE_FORWARD",)

    # ----- theory: the same entries, regrouped -----------------------------------------------------------------------
    def forward(self, op, xs, p, ctx):
        return RESHAPE_FORWARD.exponent(x=xs[0])

    def delta(self, op, xs, dxs, p, ctx):
        return rules._present(RESHAPE_FORWARD, x=dxs[0])

    def backward(self, op, xs, g, p, factor, a):
        return RESHAPE_FORWARD.exponent(x=g)

    def carried(self, op):
        return op.inputs

    def own_through(self, op, ins, fwd, scales, ctx):
        return ins[0]

    def forward_zero(self, op, z, pz):
        return z[0]

    def backward_zero(self, op, z, pz):
        return [False], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

    def init_parity(self, op, xs, sweep):
        return xs[0]

    def run(self, op, xs, w, ctx):
        return xs[0].reshape(*xs[0].shape[:2], *[ctx.size(d) for d in op.output.dims])

    def predict(self, op, xs, ctx):
        return xs[0]

    def limit(self, op, model, xs, layer, name):
        return model.tape.linear_map(xs[0], model.fn(op), model.act_axes(op.output.dims), name)   # a fixed linear map

    def limit_fluctuation(self, op, model, layer, exponent, coef):
        return exponent, coef
