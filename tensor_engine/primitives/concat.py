"""concat: concatenate tensors along features, or along the implicit positions (``along="positions"``). Not
executed (yet)."""
from __future__ import annotations

from .. import provenance
from ..exponents import mono_max
from .base import Primitive


class Concat(Primitive):
    kind = "concat"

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
        out = xs[0]
        for p in xs[1:]:
            out = provenance.par_merge(out, p)
        return out
