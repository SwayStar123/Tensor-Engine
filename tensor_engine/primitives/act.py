"""act: an elementwise nonlinearity phi(x), named by ``fn`` in the activation registry (`activations.py`)."""
from __future__ import annotations

from .. import provenance
from ..activations import ACTIVATIONS, at_zero
from .base import Primitive


class Act(Primitive):
    kind = "act"
    unit_constant = True

    def carried(self, op):
        return op.inputs

    def own_through(self, op, ins, fwd, scales, ctx):
        return ins[0]                       # taken at its slope at 0, an approximation

    # ----- structural zeros: phi(x), with phi(0) and phi'(0) of the executed function -------------------------------
    def forward_zero(self, op, z, pz):
        return z[0] and at_zero(op.attrs["fn"])[0]

    def backward_zero(self, op, z, pz):
        return [z[0] and at_zero(op.attrs["fn"])[1]], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

    def init_parity(self, op, xs, sweep):
        return xs[0] if ACTIVATIONS[op.attrs["fn"]].odd else provenance.par_generic(xs[0])

    # ----- execution -----------------------------------------------------------------------------------------------
    def run(self, op, xs, w, ctx):
        from .. import torch_ops
        return torch_ops.act(xs[0], op.attrs["fn"])

    def predict(self, op, xs, ctx):
        from ..constants import act_corr, act_rms
        x, rho = xs[0]
        return act_rms(op.attrs["fn"], x), act_corr(op.attrs["fn"], x, rho)

    def limit(self, op, model, xs, layer, name):
        return model.smooth(model.fn(op), op, xs[0], model.act_axes(op.output.dims), name)
