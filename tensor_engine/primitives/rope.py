"""rope: rotary position embedding, rotating pairs of the last dim by position-dependent angles."""
from __future__ import annotations

from ..claims import ROPE_ROTATION
from ..graph import Dim, Graph, Tensor
from .base import Primitive


class Rope(Primitive):
    kind = "rope"

    claims = ("ROPE_ROTATION",)

    builders = ("rope",)

    @staticmethod
    def rope(graph: Graph, x: Tensor, name: str, over: Dim) -> Tensor:
        """Rotary position embedding: rotate pairs of ``over`` (a suffix dim, e.g. head_dim) by
        position-dependent angles. Orthogonal at every position, so scales, changes and gradients
        pass through unchanged."""
        graph._suffix(x, (over,))
        return graph._op(Rope.kind, (x,), x.dims, name, over=over)

    # ----- theory: a fixed rotation per position, linear and norm-preserving ---------------------------------------
    def forward(self, op, xs, p, ctx):
        return ROPE_ROTATION.exponent(x=xs[0])

    def delta(self, op, xs, dxs, p, ctx):
        return [] if dxs[0] is None else ROPE_ROTATION.exponent(x=dxs[0])

    def backward(self, op, xs, g, p, factor, a):
        return [g]

    def homogeneous(self, op):
        return (0,)  # a rotation

    def coordinate_scale_input(self, op, dims):
        return 0 if op.attrs["over"] not in dims else None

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

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        from dataclasses import replace

        from ..step_constants import StepRule
        # a rotation preserves the sum of squares; it differs between positions, so a shared gradient does not stay shared
        return StepRule(lambda g: (replace(g, abs_mean=None, kurt=3.0, share=0.0),))                            # a rotation preserves the sum of squares (claim ROPE_ROTATION)

    def limit(self, op, model, xs, layer, name):
        return model.tape.linear_map(xs[0], model.fn(op), model.act_axes(op.output.dims), name)   # a fixed linear map

    def limit_fluctuation(self, op, model, layer, exponent, coef):
        return exponent, coef
