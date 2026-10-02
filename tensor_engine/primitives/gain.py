"""gain: x * w with a learned parameter w broadcast over x (e.g. a per-head temperature)."""
from __future__ import annotations

from .base import Primitive


class Gain(Primitive):
    kind = "gain"

    def carried(self, op):
        return op.inputs

    def own_through(self, op, ins, fwd, scales, ctx):
        sigma = scales[op.param.name].sigma
        return None if sigma is None else ins[0] + sigma

    # ----- structural zeros: x * w ---------------------------------------------------------------------------------
    def forward_zero(self, op, z, pz):
        return z[0] or bool(pz)

    def backward_zero(self, op, z, pz):
        return [bool(pz)], z[0]

    def changes(self, op, d, z0, z1, dp, pz0):
        return (dp and not z1[0]) or (not pz0 and d[0])        # dw x1 + w0 dx

    def init_parity(self, op, xs, sweep):
        return xs[0]                        # w is deterministic at init

    # ----- execution -----------------------------------------------------------------------------------------------
    def run(self, op, xs, w, ctx):
        from .. import torch_ops
        return torch_ops.gain(xs[0], w)

    def predict(self, op, xs, ctx):
        return xs[0][0] * ctx.init_scale(op), xs[0][1]

    def init(self, op, shape, scale, ctx):
        import torch
        return torch.ones(shape) * scale        # gains start at their scale

    def limit(self, op, model, xs, layer, name):
        return model.tape.bilinear(model.fn(op), xs[0], model.param(op, layer), model.act_axes(op.output.dims),
                                   name=name)

    def limit_fluctuation(self, op, model, layer, exponent, coef):
        w = model.param(op, layer).value
        if w.is_zero:
            return None
        return exponent + w.lead, coef * w.terms[w.lead].coef.abs().mean().item()
