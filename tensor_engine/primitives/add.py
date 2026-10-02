"""add: a + b of two activations with the same dims."""
from __future__ import annotations

from .. import provenance
from ..exponents import mono_max
from .base import Primitive, mix


class Add(Primitive):
    kind = "add"
    sums_operands = True

    def carried(self, op):
        return op.inputs

    def own_through(self, op, ins, fwd, scales, ctx):
        return mono_max([v for v in ins if v is not None])

    def forward_zero(self, op, z, pz):
        return all(z)

    def backward_zero(self, op, z, pz):
        return [False] * len(op.inputs), None

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

    def init_parity(self, op, xs, sweep):
        return provenance.par_merge(xs[0], xs[1])

    def run(self, op, xs, w, ctx):
        return xs[0] + xs[1]

    def predict(self, op, xs, ctx):
        return mix(xs[0], xs[1])

    def limit(self, op, model, xs, layer, name):
        return model.tape.add(xs[0], xs[1], name)
