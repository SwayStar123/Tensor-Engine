"""lerp: a + w (b - a) with a learned (O(1)) interpolation weight w, e.g. hourglass skips. Not executed (yet)."""
from __future__ import annotations

from .. import provenance
from ..exponents import mono_max
from .base import Primitive


class Lerp(Primitive):
    kind = "lerp"
    sums_operands = True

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
