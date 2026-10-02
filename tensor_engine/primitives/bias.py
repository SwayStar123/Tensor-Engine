"""bias: x + b with a learned vector b, shared across the dims of x it does not vary along."""
from __future__ import annotations

from .base import Primitive


class Bias(Primitive):
    kind = "bias"

    def carried(self, op):
        return op.inputs

    def own_through(self, op, ins, fwd, scales, ctx):
        return ins[0]

    # ----- structural zeros: x + b ---------------------------------------------------------------------------------
    def forward_zero(self, op, z, pz):
        return z[0] and pz

    def backward_zero(self, op, z, pz):
        return [False], False

    def changes(self, op, d, z0, z1, dp, pz0):
        return d[0] or dp

    def init_parity(self, op, xs, sweep):
        return xs[0]                        # b is deterministic at init

    # ----- execution -----------------------------------------------------------------------------------------------
    def run(self, op, xs, w, ctx):
        from .. import torch_ops
        return torch_ops.bias(xs[0], w)

    def predict(self, op, xs, ctx):
        return xs[0]

    def init(self, op, shape, scale, ctx):
        """Zero, as in practice, unless the graph declares the bias randomly initialised (zero_init=False)."""
        import torch
        return torch.zeros(shape) if op.param.zero_init else super().init(op, shape, scale, ctx)

    def limit(self, op, model, xs, layer, name):
        return model.tape.add(xs[0], model.param(op, layer), name)

    def limit_fluctuation(self, op, model, layer, exponent, coef):
        return exponent, coef
