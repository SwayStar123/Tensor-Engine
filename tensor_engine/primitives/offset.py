"""offset: x + c with a fixed nonzero constant c (``value``), or a fixed table of O(1) entries (``table``). Executed
for a constant; a table is a buffer of the traced model, which the graph does not hold."""
from __future__ import annotations

import math

from .. import provenance, rules
from ..claims import ADD_BACKWARD, ADD_BOUND, ADD_FORWARD
from ..exponents import ONE
from ..graph import Graph, Tensor
from .base import Primitive


class Offset(Primitive):
    kind = "offset"

    claims = ("ADD_FORWARD", "ADD_BOUND", "ADD_BACKWARD")

    builders = ("offset",)

    @staticmethod
    def offset(graph: Graph, x: Tensor, name: str, value: float | None = None, table: str | None = None) -> Tensor:
        """``x + c`` with a fixed nonzero constant c (e.g. the 1 in AdaNorm's ``1 + scale``, an eps). At the
        level of exponents any fixed nonzero constant is O(1), whatever its magnitude (a constant factor, like
        a fixed multiplier, is below the engine's resolution): the output is max(x, 1), the constant
        dominating once x is smaller. ``value`` records c, or ``table`` names a fixed table of O(1) entries
        added instead (e.g. a buffer), for an executor (not used by the derivation)."""
        attrs = {k: v for k, v in (("value", value), ("table", table)) if v is not None}
        return graph._op(Offset.kind, (x,), x.dims, name, **attrs)

    # ----- theory: x + c, c a fixed O(1) constant ------------------------------------------------------------------
    def forward(self, op, xs, p, ctx):
        return ADD_FORWARD.exponent(a=xs[0], b=ONE)

    def delta(self, op, xs, dxs, p, ctx):
        return rules._present(ADD_BOUND, a=dxs[0])

    def backward(self, op, xs, g, p, factor, a):
        return ADD_BACKWARD.exponent(g=g)

    def keeps_entries(self, op):
        return True

    def added_table(self, op):
        return op.attrs.get("table")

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

    # ----- execution -------------------------------------------------------------------------------------------------
    def run(self, op, xs, w, ctx):
        return xs[0] + _constant(op)

    def predict(self, op, xs, ctx):
        """x + c with x of mean zero: the second moment adds c^2, and the constant is shared by every position."""
        (rms, rho), c = xs[0], _constant(op)
        power = rms * rms + c * c
        return math.sqrt(power), (rho * rms * rms + c * c) / power

    def limit(self, op, model, xs, layer, name):
        import torch
        from ..tp.series import Series
        from ..tp.tape import Node
        shape = (1,) * len(xs[0].shape)
        constant = Node(Series.of(torch.full(shape, _constant(op), dtype=model.dtype)), xs[0].axes, shape)
        return model.tape.add(xs[0], constant, name)


def _constant(op) -> float:
    """The constant an executed offset adds (a table is a buffer of the traced model, not held by the graph)."""
    if "value" not in op.attrs:
        raise NotImplementedError(f"offset {op.output.name}: a fixed table (a buffer) is not executed")
    return float(op.attrs["value"])
