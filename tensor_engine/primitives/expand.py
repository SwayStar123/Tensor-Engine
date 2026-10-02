"""expand: repeat x's features into more copies (e.g. grouped-query attention's shared key / value heads). Not
executed (yet)."""
from __future__ import annotations

from .. import rules
from ..claims import BROADCAST_BACKWARD_SUM, EXPAND_FORWARD
from ..graph import Dim, Graph, Tensor
from .base import Primitive


class Expand(Primitive):
    kind = "expand"

    claims = ("EXPAND_FORWARD", "BROADCAST_BACKWARD_SUM")

    builders = ("expand",)

    @staticmethod
    def expand(graph: Graph, x: Tensor, dims: tuple[Dim, ...], name: str) -> Tensor:
        """Repeat x's features into more copies (e.g. key/value heads shared by several query heads
        in grouped-query attention). The gradient then sums over the copies."""
        return graph._op(Expand.kind, (x,), dims, name)

    # ----- theory --------------------------------------------------------------------------------------------------
    def forward(self, op, xs, p, ctx):
        return EXPAND_FORWARD.exponent(x=xs[0])

    def delta(self, op, xs, dxs, p, ctx):
        return rules._present(EXPAND_FORWARD, x=dxs[0])

    def backward(self, op, xs, g, p, factor, a):
        # the gradient of a repeated feature sums over its copies (claims.BROADCAST_BACKWARD_SUM)
        copies = op.output.size - op.inputs[0].size
        return [rules._pick(BROADCAST_BACKWARD_SUM.exponent(copies=copies, mean=g, noise=g), a)]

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

    def predict(self, op, xs, ctx):
        return xs[0]
