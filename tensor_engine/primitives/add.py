"""add: a + b of two activations with the same dims."""
from __future__ import annotations

from .. import provenance, rules
from ..claims import ADD_BACKWARD, ADD_BOUND, ADD_FORWARD, BROADCAST_BACKWARD_SUM
from ..exponents import mono_max
from ..graph import Graph, Tensor
from .base import SHIFTS, Primitive, mix, passes


class Add(Primitive):
    kind = "add"
    equivariant = True
    sums_operands = True

    claims = ("ADD_FORWARD", "ADD_BOUND", "ADD_BACKWARD", "BROADCAST_BACKWARD_SUM")

    builders = ("add",)

    @staticmethod
    def add(graph: Graph, a: Tensor, b: Tensor, name: str | None = None) -> Tensor:
        graph._same(a, b)
        return graph._op(Add.kind, (a, b), a.dims, name or f"{a.name}+{b.name}")

    # ----- theory --------------------------------------------------------------------------------------------------
    def forward(self, op, xs, p, ctx):
        return ADD_FORWARD.exponent(a=xs[0], b=xs[1])

    def delta(self, op, xs, dxs, p, ctx):
        return rules._present(ADD_BOUND, a=dxs[0], b=dxs[1])

    def backward(self, op, xs, g, p, factor, a):
        from .base import broadcast_backward
        gradients = [*ADD_BACKWARD.exponent(g=g), *ADD_BACKWARD.exponent(g=g)]
        return [broadcast_backward(op, x, dx, a) for x, dx in zip(op.inputs, gradients)]

    def position_lengths(self, op, inputs, ctx):
        from .base import broadcast_positions
        return broadcast_positions(op, inputs, ctx)

    def carried(self, op):
        return op.inputs

    def own_through(self, op, ins, fwd, scales, ctx):
        return mono_max([v for v in ins if v is not None])

    def invariance(self, op, out, copies):
        return [passes(out, SHIFTS)] * len(op.inputs)       # a shift of one summand is a shift of the sum

    def forward_zero(self, op, z, pz):
        return all(z)

    def backward_zero(self, op, z, pz):
        return [False] * len(op.inputs), None

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

    def init_parity(self, op, xs, sweep):
        return provenance.par_merge(xs[0], xs[1])

    def run(self, op, xs, w, ctx):
        return xs[0] + xs[1]

    def predict(self, op, xs, ctx):
        return mix(xs[0], xs[1])

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        from .base import require_no_position_broadcast
        require_no_position_broadcast(op, "first-step gradients")
        from ..step_constants import StepRule, mix_uses, sum_kurtosis
        uses = mix_uses(sc, [(x, x.rms ** 2) for x in xs]) if sum(x.rms ** 2 for x in xs) > 0 else None
        return StepRule(lambda g: (g, g), kurt=sum_kurtosis(xs[0], xs[1]), uses=uses)     # claims.ADD_BACKWARD

    def limit(self, op, model, xs, layer, name):
        return model.tape.add(xs[0], xs[1], name)
