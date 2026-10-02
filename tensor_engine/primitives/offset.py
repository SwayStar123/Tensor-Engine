"""offset: x + c with a fixed nonzero constant c (``value``), or a fixed table of O(1) entries (``table``). Not
executed (yet)."""
from __future__ import annotations

from .. import provenance, rules
from ..claims import ADD_BACKWARD, ADD_BOUND, ADD_FORWARD
from ..exponents import ONE
from .base import Primitive


class Offset(Primitive):
    kind = "offset"
    keeps_entries = True

    claims = ("ADD_FORWARD", "ADD_BOUND", "ADD_BACKWARD")

    # ----- theory: x + c, c a fixed O(1) constant ------------------------------------------------------------------
    def forward(self, op, xs, p, ctx):
        return ADD_FORWARD.exponent(a=xs[0], b=ONE)

    def delta(self, op, xs, dxs, p, ctx):
        return rules._present(ADD_BOUND, a=dxs[0])

    def backward(self, op, xs, g, p, factor, a):
        return ADD_BACKWARD.exponent(g=g)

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
