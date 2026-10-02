"""offset: x + c with a fixed nonzero constant c (``value``), or a fixed table of O(1) entries (``table``). Not
executed (yet)."""
from __future__ import annotations

from .. import provenance
from .base import Primitive


class Offset(Primitive):
    kind = "offset"
    keeps_entries = True

    def carried(self, op):
        return op.inputs

    def own_through(self, op, ins, fwd, scales, ctx):
        return ins[0]

    def forward_zero(self, op, z, pz):
        return False                        # x + c with c != 0

    def backward_zero(self, op, z, pz):
        return [False] * len(op.inputs), None

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

    def init_parity(self, op, xs, sweep):
        return provenance.par_merge(xs[0], {})
