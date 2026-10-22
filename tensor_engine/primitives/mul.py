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
        import math

        import numpy as np

        from ..step_constants import StepRule, product_stat
        from ..use_kernels import Uses, across_mean, across_matrix
        a, b = xs
        ua, ub = sc.uses_of(a), sc.uses_of(b)
        same_source = a.lineage is not None and b.lineage is not None and a.lineage[0] is b.lineage[0]
        if same_source:
            source_ua = sc.uses_of(a.table_base) if a.table_base is not None else ua
            source_ub = sc.uses_of(b.table_base) if b.table_base is not None else ub
            if (not np.allclose(source_ua.within, source_ub.within)
                    or not np.allclose(across_matrix(source_ua), across_matrix(source_ub))):
                raise ValueError(f"{op.output.name}: common coordinate source has inconsistent use correlations")
            law_a, law_b = a.lineage[1], b.lineage[1]
            if law_a != law_b:
                raise ValueError(f"{op.output.name}: common coordinate source has inconsistent laws")
            pa, pb = a.lineage[2], b.lineage[2]
            wa, wb = a.lineage[3], b.lineage[3]

            if law_a in ("one_hot", "position_index"):
                if not np.array_equal(pa, pb):
                    raise NotImplementedError(
                        f"{op.output.name}: product of differently permuted indicator coordinates")
                products = wa * wb
                if law_a == "position_index":
                    if products.shape[0] > products.shape[1]:
                        raise ValueError(f"{op.output.name}: position-index source has fewer features than positions")
                    selected = products[np.arange(products.shape[0]), np.arange(products.shape[0])]
                    normalizer = float(np.mean(selected ** 2))
                    normalized = selected / math.sqrt(normalizer) if normalizer else np.zeros_like(selected)
                    gram = normalized[:, None] * normalized[None, :]
                    gram_across = gram
                    absolute = a.rms * b.rms * float(np.mean(np.abs(selected)))
                    fourth = float(np.mean(selected ** 4))
                else:
                    probabilities = a.lineage[4]
                    if ((probabilities is None) != (b.lineage[4] is None)
                            or probabilities is not None and not np.array_equal(probabilities, b.lineage[4])):
                        raise ValueError(f"{op.output.name}: common coordinate source has inconsistent categorical laws")
                    if probabilities is None:
                        normalizer = float(np.mean(products ** 2))
                        absolute = a.rms * b.rms * float(np.mean(np.abs(products)))
                        fourth = float(np.mean(products ** 4))
                        normalized = products / math.sqrt(normalizer) if normalizer else np.zeros_like(products)
                        gram = np.mean(normalized[:, None, :] * normalized[None, :, :], axis=2)
                    else:
                        measure = probabilities[pa]
                        normalizer = float(np.mean(np.sum(measure * products ** 2, axis=1)))
                        absolute = a.rms * b.rms * float(np.mean(np.sum(measure * np.abs(products), axis=1)))
                        fourth = float(np.mean(np.sum(measure * products ** 4, axis=1)))
                        collision = float(np.sum(probabilities ** 2))
                        joint = probabilities[pa[:, None, :, None]] * probabilities[pa[None, :, None, :]]
                        same = pa[:, None, :, None] == pa[None, :, None, :]
                        gram = np.sum(
                            same * joint * products[:, None, :, None] * products[None, :, None, :], axis=(2, 3),
                        ) / (collision * normalizer) if normalizer else np.zeros((pa.shape[0], pa.shape[0]))
                        gram_across = gram.copy()
                        if normalizer:
                            np.fill_diagonal(gram, np.sum(measure * products ** 2, axis=1) / normalizer)
                    if probabilities is None:
                        gram_across = gram
                within = source_ua.within * gram
                across = across_matrix(source_ua) * gram_across
                out = Uses(within, across)
                rms = a.rms * b.rms * math.sqrt(normalizer)
                kurt = fourth / normalizer ** 2 if normalizer else 0.0
                return StepRule(lambda g: (product_stat(sc, g, b), product_stat(sc, g, a)),
                                abs_mean=absolute, kurt=kurt, uses=out, rms=rms,
                                rho=out.mean, rho_across=across_mean(out))
            if law_a != "gaussian":
                raise ValueError(f"{op.output.name}: unsupported common coordinate law {law_a!r}")

            def wick_kernel(correlation):
                out = np.empty_like(correlation)
                for q in range(pa.shape[0]):
                    for r in range(pa.shape[0]):
                        c = correlation[q, r]
                        weights = wa[q] * wb[q] * wa[r] * wb[r]
                        first = ((pa[q] == pa[r]) & (pb[q] == pb[r])) * c * c
                        paired = (pa[q] == pb[q]) & (pa[r] == pb[r])
                        crossed = ((pa[q] == pb[r]) & (pb[q] == pa[r])) * c * c
                        out[q, r] = np.mean(weights * (first + paired + crossed))
                return out

            raw_within = wick_kernel(source_ua.within)
            diagonal = np.diag(raw_within)
            if not np.allclose(diagonal, diagonal[0]):
                raise ValueError(f"{op.output.name}: correlated permutations give position-dependent variance")
            normalizer = float(diagonal[0])
            within = raw_within / normalizer if normalizer else np.zeros_like(raw_within)
            across = (wick_kernel(across_matrix(source_ua)) / normalizer
                      if normalizer else np.zeros_like(raw_within))
            out = Uses(within, across)
            rms = a.rms * b.rms * math.sqrt(normalizer)
            same = pa == pb
            products = wa * wb
            absolute = a.rms * b.rms * float(np.mean(np.abs(products) * np.where(same, 1.0, 2.0 / math.pi)))
            fourth = float(np.mean(products ** 4 * np.where(same, 105.0, 9.0)))
            kurt = fourth / normalizer ** 2 if normalizer else 0.0
        else:
            out = Uses(ua.within * ub.within, ua.across * ub.across)
            rms, absolute, kurt = None, a.abs * b.abs, a.kurt * b.kurt
        # claims.MUL_FORWARD / MUL_BACKWARD: independent factors; E|ab| = E|a| E|b|; the gradient of one factor is g times the other
        return StepRule(lambda g: (product_stat(sc, g, b), product_stat(sc, g, a)), abs_mean=absolute,
                        kurt=kurt, uses=out, rms=rms, rho=out.mean, rho_across=across_mean(out))

    def limit(self, op, model, xs, layer, name):
        return model.tape.bilinear(model.fn(op), xs[0], xs[1], model.act_axes(op.output.dims), name=name)
