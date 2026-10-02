"""stream: starts a residual stream through ``depth`` repeated blocks; its output is the stream at a typical layer."""
from __future__ import annotations

from .. import rules
from .base import Primitive


class Stream(Primitive):
    kind = "stream"
    stream_role = "start"

    claims = ()

    # ----- theory: the identity (the stream's accumulated change is the solver's) -----------------------------------
    def forward(self, op, xs, p, ctx):
        return [xs[0]]

    def delta(self, op, xs, dxs, p, ctx):
        return rules._keep(dxs[0])

    def backward(self, op, xs, g, p, factor, a):
        return [g]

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
        return xs[0]

    def predict(self, op, xs, ctx):
        return xs[0]

    def limit(self, op, model, xs, layer, name):
        return xs[0]

    def limit_fluctuation(self, op, model, layer, exponent, coef):
        return exponent, coef
