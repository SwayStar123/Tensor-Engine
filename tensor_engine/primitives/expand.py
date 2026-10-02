"""expand: repeat x's features into more copies (e.g. grouped-query attention's shared key / value heads). Not
executed (yet)."""
from __future__ import annotations

from .base import Primitive


class Expand(Primitive):
    kind = "expand"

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

    def predict(self, op, xs, ctx):
        return xs[0]
