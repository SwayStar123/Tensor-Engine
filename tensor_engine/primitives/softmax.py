"""softmax: attention weights over the implicit key positions (``keys`` of them), with a ``mask``."""
from __future__ import annotations

from .. import provenance
from .base import Primitive


class Softmax(Primitive):
    kind = "softmax"

    def carried(self, op):
        return ()                           # weights over positions, not the scores' coordinates

    def forward_zero(self, op, z, pz):
        return False                        # weights summing to 1

    def backward_zero(self, op, z, pz):
        return [False] * len(op.inputs), None

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

    def init_parity(self, op, xs, sweep):
        return provenance.par_generic(xs[0])

    def run(self, op, xs, w, ctx):
        from .. import torch_ops
        return torch_ops.softmax(xs[0], _mask(op))

    def predict(self, op, xs, ctx):
        # the score RMS and the mask, for the attend that reads these probabilities
        ctx.notes[op.output] = (xs[0][0], _mask(op))
        return float("nan"), 0.0            # probabilities: not a unit-scale tensor

    def limit(self, op, model, xs, layer, name):
        return model.smooth(model.fn(op), op, xs[0], xs[0].axes, name)


def _mask(op) -> str:
    return op.attrs.get("mask", "causal")
