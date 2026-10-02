"""attend: the attention-weighted sum of values over the key positions (probs broadcast over v's trailing dims)."""
from __future__ import annotations

from .. import provenance
from .base import Primitive


class Attend(Primitive):
    kind = "attend"
    unit_constant = True

    def carried(self, op):
        return op.inputs[1:]                # mixes the values' coordinates over positions

    # ----- structural zeros: d probs = g . v, d v = p^T g; P is never zero -----------------------------------------
    def forward_zero(self, op, z, pz):
        return z[1]

    def backward_zero(self, op, z, pz):
        return [z[1], False], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return (d[0] and not z1[1]) or d[1]                     # dP v1 + P0 dv

    def init_parity(self, op, xs, sweep):
        return provenance.par_mul(xs[0], xs[1])

    def run(self, op, xs, w, ctx):
        from .. import torch_ops
        return torch_ops.attend(*xs)

    def predict(self, op, xs, ctx):
        from ..constants import attend_out
        score_rms, mask = ctx.notes[op.inputs[0]]
        return attend_out(ctx.seq_len, score_rms, xs[1][0], xs[1][1], mask=mask)

    def limit(self, op, model, xs, layer, name):
        return model.tape.bilinear(model.fn(op), xs[0], xs[1], model.act_axes(op.output.dims), name=name)
