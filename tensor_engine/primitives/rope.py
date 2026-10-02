"""rope: rotary position embedding, rotating pairs of the last dim by position-dependent angles."""
from __future__ import annotations

from .base import Primitive


class Rope(Primitive):
    kind = "rope"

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
        from .. import torch_ops
        return torch_ops.rope(xs[0], len(op.output.dims) - 1)      # feature dims between the positions and the last

    def predict(self, op, xs, ctx):
        return xs[0][0], 0.0                # a different rotation at every position

    def limit(self, op, model, xs, layer, name):
        return model.tape.linear_map(xs[0], model.fn(op), model.act_axes(op.output.dims), name)   # a fixed linear map

    def limit_fluctuation(self, op, model, layer, exponent, coef):
        return exponent, coef
