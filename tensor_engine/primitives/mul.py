"""mul: the elementwise product a * b of two activations (e.g. a GLU gate)."""
from __future__ import annotations

from .. import provenance, rules
from ..claims import MUL_BACKWARD, MUL_FORWARD
from ..exponents import ONE, mono_max
from ..graph import Graph, Tensor
from .base import Primitive


class Mul(Primitive):
    kind = "mul"

    claims = ("MUL_FORWARD", "MUL_BACKWARD")      # its change: `rules._product_delta` (claims.MUL_DELTA)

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
        return [*MUL_BACKWARD.exponent(g=g, other=xs[1]), *MUL_BACKWARD.exponent(g=g, other=xs[0])]

    def homogeneous(self, op):
        return (0, 1)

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
        from dataclasses import replace

        from ..step_constants import StepRule
        from ..use_kernels import Uses, mean_offdiagonal
        a, b = xs
        ua, ub = sc.uses_of(a), sc.uses_of(b)
        # independent factors: the correlation of the product across uses is the product of the factors' (claims.MUL_FORWARD)
        out = Uses(ua.within * ub.within, ua.across * ub.across)

        def other(g, x, ux):                # the gradient of one factor: g times the other
            gu = sc.uses_of(g)
            within, across = gu.within * ux.within, gu.across * ux.across
            return replace(g, rms=g.rms * x.rms, abs_mean=g.abs * x.abs, kurt=g.kurt * x.kurt, rho=mean_offdiagonal(within),
                           rho_across=across, uses=Uses(within, across), share=g.share * sc.pair_correlation(x),
                           rows_sum_zero=False)
        # claims.MUL_FORWARD / MUL_BACKWARD: independent factors; E|ab| = E|a| E|b|
        return StepRule(lambda g: (other(g, b, ub), other(g, a, ua)), abs_mean=a.abs * b.abs, kurt=a.kurt * b.kurt, uses=out)

    def limit(self, op, model, xs, layer, name):
        return model.tape.bilinear(model.fn(op), xs[0], xs[1], model.act_axes(op.output.dims), name=name)
