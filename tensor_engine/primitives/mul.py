"""mul: the elementwise product a * b of two activations (e.g. a GLU gate)."""
from __future__ import annotations

from .. import provenance, rules
from ..capture import Law
from ..claims import MUL_BACKWARD, MUL_FORWARD
from ..exponents import ONE, mono_max
from ..graph import Graph, Tensor
from .base import Primitive


class Mul(Primitive):
    kind = "mul"
    equivariant = True

    claims = ("MUL_FORWARD", "MUL_BACKWARD")      # its change: `rules._product_delta` (claims.MUL_DELTA)

    builders = ("mul",)

    @staticmethod
    def mul(graph: Graph, a: Tensor, b: Tensor, name: str | None = None) -> Tensor:
        """Elementwise product of two activations (e.g. a GLU gate)."""
        graph._same(a, b)
        return graph._op(Mul.kind, (a, b), a.dims, name or f"{a.name}*{b.name}")

    def capture_law(self, op, laws, scales):
        if Law.UNKNOWN in laws:
            return Law.UNKNOWN
        if Law.DIFFUSE not in laws:
            return Law.FRAME if laws == [Law.FRAME, Law.FRAME] else Law.MEAN
        # Separate parameters can become correlated after a shared-loss update; no joint law is recorded here.
        return Law.UNKNOWN

    # ----- theory --------------------------------------------------------------------------------------------------
    def forward(self, op, xs, p, ctx):
        return MUL_FORWARD.exponent(a=xs[0], b=xs[1])

    def delta(self, op, xs, dxs, p, ctx):
        return rules._product_delta(xs[0], dxs[0], xs[1], dxs[1], ONE)

    def backward(self, op, xs, g, p, factor, a):
        return [*MUL_BACKWARD.exponent(g=g, other=xs[1]), *MUL_BACKWARD.exponent(g=g, other=xs[0])]

    def copy_backward(self, op, xs, g, p, factor, a, numeric_scales, sym):
        """Centre each product VJP exactly to first order: ``d(g b) = dg b + g db``."""
        grads = rules.backward(op, xs, g, p, factor, a)
        centered = [{}, {}]
        for i, other in ((0, 1), (1, 0)):
            for axis in sym.axes[i]:
                terms = []
                part = sym.centered.get(axis)
                if part is not None:
                    terms.append(part + xs[other])
                dev = sym.devs[other].get(axis)
                if dev is not None:
                    terms.append(g + dev)
                centered[i][axis] = mono_max(terms) if terms else None
        return grads, centered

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
        from ..coordinate_moments import common_source_product
        from ..step_constants import StepRule, product_stat
        from ..use_kernels import Uses, across_mean
        a, b = xs
        ua, ub = sc.uses_of(a), sc.uses_of(b)
        a_sources = (*a.product_sources, *((a.lineage[0],) if a.lineage is not None else ()))
        b_sources = (*b.product_sources, *((b.lineage[0],) if b.lineage is not None else ()))
        shared_sources = [left for left in a_sources for right in b_sources if left is right]
        same_source = a.lineage is not None and b.lineage is not None and a.lineage[0] is b.lineage[0]
        if shared_sources and not same_source:
            raise NotImplementedError(f"{op.output.name}: product operands share a source whose joint law is unsupported")
        if same_source:
            product = common_source_product(sc, a, b, op.output.name)
            out = product.uses
            rms, absolute, kurt = product.rms, product.abs, product.kurt
        else:
            out = Uses(ua.within * ub.within, ua.across * ub.across)
            rms, absolute, kurt = None, a.abs * b.abs, a.kurt * b.kurt
        # claims.MUL_FORWARD / MUL_BACKWARD: independent factors; E|ab| = E|a| E|b|; the gradient of one factor is g times the other
        return StepRule(lambda g: (product_stat(sc, g, b), product_stat(sc, g, a)), abs_mean=absolute,
                        kurt=kurt, uses=out, rms=rms, rho=out.mean, rho_across=across_mean(out),
                        lineage=product.lineage if same_source else None,
                        source_power=product.source_power if same_source else None,
                        source_uses=product.source_uses if same_source else None,
                        product_sources=tuple({id(source): source for source in (*a_sources, *b_sources)}.values()))

    def limit(self, op, model, xs, layer, name):
        return model.tape.bilinear(model.fn(op), xs[0], xs[1], model.act_axes(op.output.dims), name=name)
