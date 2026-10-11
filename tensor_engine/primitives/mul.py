"""mul: the elementwise product a * b of two activations (e.g. a GLU gate)."""
from __future__ import annotations

from .. import provenance, rules
from ..claims import BROADCAST_BACKWARD_SUM, MUL_BACKWARD, MUL_FORWARD
from ..exponents import ONE, mono_max
from ..graph import Graph, Tensor
from .base import Primitive


class Mul(Primitive):
    kind = "mul"
    equivariant = True

    claims = ("MUL_FORWARD", "MUL_BACKWARD", "BROADCAST_BACKWARD_SUM")

    builders = ("mul",)

    @staticmethod
    def mul(graph: Graph, a: Tensor, b: Tensor, name: str | None = None) -> Tensor:
        """Elementwise product of two activations (e.g. a GLU gate)."""
        graph._same(a, b)
        return graph._op(Mul.kind, (a, b), a.dims, name or f"{a.name}*{b.name}")

    # ----- theory --------------------------------------------------------------------------------------------------
    def forward(self, op, xs, p, ctx):
        return MUL_FORWARD.exponent(a=xs[0], b=xs[1])

    def delta(self, op, xs, dxs, p, ctx):
        return rules._product_delta(xs[0], dxs[0], xs[1], dxs[1], ONE)

    def backward(self, op, xs, g, p, factor, a):
        from .base import broadcast_backward
        gradients = [*MUL_BACKWARD.exponent(g=g, other=xs[1]), *MUL_BACKWARD.exponent(g=g, other=xs[0])]
        return [broadcast_backward(op, x, dx, a) for x, dx in zip(op.inputs, gradients)]

    def homogeneous(self, op):
        return (0, 1)

    def position_lengths(self, op, inputs, ctx):
        from .base import broadcast_positions
        return broadcast_positions(op, inputs, ctx)

    def carried(self, op):
        return op.inputs

    def own_through(self, op, ins, fwd, scales, ctx):
        return mono_max([v + fwd[other] for v, other in zip(ins, reversed(op.inputs)) if v is not None])

    # ----- structural zeros: a * b ---------------------------------------------------------------------------------
    def forward_zero(self, op, z, pz):
        return z[0] or z[1]

    def backward_zero(self, op, z, pz):
        return [z[1], z[0]], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return (d[0] and not z1[1]) or (not z0[0] and d[1])     # da b1 + a0 db

    def init_parity(self, op, xs, sweep):
        return provenance.par_mul(xs[0], xs[1])

    def run(self, op, xs, w, ctx):
        return xs[0] * xs[1]

    def predict(self, op, xs, ctx):
        (x, rho), (y, sigma) = xs
        return x * y, rho * sigma

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        from .base import require_no_position_broadcast
        require_no_position_broadcast(op, "first-step gradients")
        from ..step_constants import StepRule, product_stat
        from ..use_kernels import Uses
        a, b = xs
        ua, ub = sc.uses_of(a), sc.uses_of(b)
        # independent factors: the correlation of the product across uses is the product of the factors' (claims.MUL_FORWARD)
        out = Uses(ua.within * ub.within, ua.across * ub.across)
        # claims.MUL_FORWARD / MUL_BACKWARD: independent factors; E|ab| = E|a| E|b|; the gradient of one factor is g times the other
        return StepRule(lambda g: (product_stat(sc, g, b), product_stat(sc, g, a)), abs_mean=a.abs * b.abs,
                        kurt=a.kurt * b.kurt, uses=out)

    def limit(self, op, model, xs, layer, name):
        return model.tape.bilinear(model.fn(op), xs[0], xs[1], model.act_axes(op.output), name=name)
