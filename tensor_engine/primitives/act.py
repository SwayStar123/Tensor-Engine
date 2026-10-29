"""act: an elementwise nonlinearity phi(x), named by ``fn`` in the activation registry (`activations.py`)."""
from __future__ import annotations

from fractions import Fraction

from .. import claims as all_claims
from .. import provenance, rules
from ..activations import ACTIVATIONS
from ..capture import Law
from ..claims import ACT_BACKWARD, ACT_LIPSCHITZ
from ..exponents import ONE, mono_max
from ..graph import Graph, Tensor
from ..lipschitz import OpBound, const, least
from .base import Primitive, RegimeRead, Sums
from .dependence import pointwise


class Act(Primitive):
    kind = "act"
    elementwise = True
    equivariant = True
    unit_constant = True

    # and the activations' own claims (`Activation.forward_claim`, ``lipschitz_claim``, ``backward_claim``), read from
    # the claims package by name
    claims = ("ACT_LIPSCHITZ", "ACT_BACKWARD") + tuple(sorted({
        name for a in ACTIVATIONS.values() for name in (a.forward_claim, a.lipschitz_claim, a.backward_claim)
        if name is not None}))

    builders = ("act",)

    sums = Sums.NONE  # elementwise

    @staticmethod
    def act(graph: Graph, x: Tensor, fn: str, name: str | None = None) -> Tensor:
        """An elementwise nonlinearity from the activation registry (`activations.ACTIVATIONS`)."""
        if fn not in ACTIVATIONS:
            raise ValueError(f"unsupported activation {fn!r}")
        return graph._op(Act.kind, (x,), x.dims, name or f"{fn}({x.name})", fn=fn)

    def output_layout(self, op):
        return op.inputs[0].physical_layout

    def capture_law(self, op, laws, scales):
        """A frame or a mean passes; on a diffuse (centred, symmetric) law an odd phi keeps it centred, and a phi with
        a nonzero Gaussian mean share (E phi)^2 / E phi^2 at its Theta(1) input gives every coordinate that mean (ReLU:
        1 / pi)."""
        if laws[0] is not Law.DIFFUSE:
            return laws[0]
        a = ACTIVATIONS[op.attrs["fn"]]
        if a.odd:
            return Law.DIFFUSE
        if a.scale != "homogeneous" and scales[op.inputs[0].name] != ONE:
            return Law.UNKNOWN
        return Law.MEAN if a.gaussian_mean_nonzero else Law.UNKNOWN

    # ----- theory --------------------------------------------------------------------------------------------------
    def regime_reads(self, op):
        return (RegimeRead(0, "input"),) if ACTIVATIONS[op.attrs["fn"]].scale == "bounded_input" else ()

    def forward(self, op, xs, p, ctx):
        activation = ACTIVATIONS[op.attrs["fn"]]
        if activation.forward_claim is None:        # output ~ input (identity; sin at an O(1) input)
            return [xs[0]]
        # read at call time from the claims package, so a patched claim is seen
        return getattr(all_claims, activation.forward_claim).exponent(x=xs[0])

    def delta(self, op, xs, dxs, p, ctx):
        dx = dxs[0]
        if dx is not None and ACTIVATIONS[op.attrs["fn"]].scale == "bounded_input":
            rules._bounded(ctx, op, dx, "input change")
        own = ACTIVATIONS[op.attrs["fn"]].lipschitz_claim
        return rules._present(ACT_LIPSCHITZ if own is None else getattr(all_claims, own), dx=dx)

    def backward(self, op, xs, g, p, factor, a):
        own = ACTIVATIONS[op.attrs["fn"]].backward_claim
        return (ACT_BACKWARD if own is None else getattr(all_claims, own)).exponent(g=g)

    def copy_backward(self, op, xs, g, p, factor, a, numeric_scales, sym):
        """First-order centering of ``phi'(x) g``: ``phi'(x) dg + phi''(x) dx g``."""

        grads = rules.backward(op, xs, g, p, factor, a)
        centered = [{}]
        for axis in sym.axes[0]:
            terms = []
            part = sym.centered.get(axis)
            if part is not None:
                terms.extend(rules.backward(op, xs, part, p, factor, a))
            dev = sym.devs[0].get(axis)
            activation = ACTIVATIONS[op.attrs["fn"]]
            if dev is not None and not activation.preserves_values:
                # Smooth phi' varies linearly in dx/x.  At a kink, a fraction dx/x of entries cross it, so the
                # RMS derivative difference is its square root (the input law has bounded density there).
                relative = dev - xs[0]
                power = Fraction(1, 2) if activation.breakpoints else Fraction(1)
                terms.append(g + relative * power)
            centered[0][axis] = mono_max(terms) if terms else None
        return grads, centered

    def variant(self, op):
        return op.attrs["fn"]

    def contraction_certificate(self, op):
        return ACTIVATIONS[op.attrs["fn"]].float32_contraction

    def value_preserving_inputs(self, op):
        return (0,) if ACTIVATIONS[op.attrs["fn"]].preserves_values else ()

    def noncancelling(self, op):
        return ACTIVATIONS[op.attrs["fn"]].strictly_positive

    def carried(self, op):
        return op.inputs

    def own_through(self, op, ins, fwd, scales, ctx):
        return ins[0]                       # taken at its slope at 0, an approximation

    # ----- structural zeros: phi(x), with phi(0) and phi'(0) of the executed function (declared, `activations`) -----
    def forward_zero(self, op, z, pz):
        return z[0] and ACTIVATIONS[op.attrs["fn"]].zero_at_zero

    def backward_zero(self, op, z, pz):
        return [z[0] and ACTIVATIONS[op.attrs["fn"]].flat_at_zero], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

    def init_parity(self, op, xs, sweep):
        return xs[0] if ACTIVATIONS[op.attrs["fn"]].odd else provenance.par_generic(xs[0])

    # ----- Lipschitz certificate: entrywise |phi(x) - phi(x')| <= L |x - x'|, |phi(x)| <= min(a + b |x|, cap) ------
    def lipschitz_layouts(self, op):
        return True                    # entrywise

    def lipschitz(self, op, xs, weight, ctx):
        act, (x,) = ACTIVATIONS[op.attrs["fn"]], xs
        norm = "max" if x.norm == "max" else "rms"        # an entrywise bound holds in either; l1 is read as rms
        a, b, cap = act.magnitude

        def size(n):
            bound = a + b * x.size_in(n)
            return bound if cap is None else least(bound, cap)
        return OpBound((norm,), (const(act.lipschitz),), size(norm), norm, also={"max": size("max")})

    # ----- execution -----------------------------------------------------------------------------------------------
    def constants(self, op, step):
        c = step.constants[0]
        return self.run(op, [c.nan_to_num(0.0)], None, step.ctx).where(c.isfinite(), float("nan"))

    def demand(self, op, step, out):
        return pointwise(step, out), None

    def run(self, op, xs, w, ctx):
        from .. import torch_ops
        return torch_ops.act(xs[0], op.attrs["fn"])

    def predict(self, op, xs, ctx):
        from ..constants import act_corr, act_rms
        x, rho = xs[0]
        return act_rms(op.attrs["fn"], x), act_corr(op.attrs["fn"], x, rho)

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        from dataclasses import replace

        import numpy as np

        from ..constants import (act_abs, act_corr_map, act_derivative_abs, act_derivative_kurtosis, act_derivative_rms,
                                 act_kurtosis)
        from ..step_constants import StepRule
        from ..use_kernels import Uses, mean_offdiagonal
        fn, r = op.attrs["fn"], xs[0].rms
        h, hd = act_corr_map(fn, r), act_corr_map(fn, r, derivative=True)
        z = sc.uses_of(xs[0])

        def with_unit_diagonal(m):
            m = np.array(m, dtype=float)
            np.fill_diagonal(m, 1.0)
            return m
        # the output's correlation across uses is the activation's Mehler map of its input's; two uses that held the same index
        # (correlation 1) still do, two that did not now share only the mean of the activation (h(0)): the spread shrinks
        spread = None if z.spread_within is None else (1.0 - float(h(0.0))) ** 2 * z.spread_within
        out = Uses(with_unit_diagonal(h(z.within)), h(z.across_matrix), spread,
                   (1.0 - float(h(0.0))) ** 2 * z.spread_across)

        def backward(g):
            # the backward map multiplies by fn'(x), independent of the gradient: ms x E fn'(z)^2, mean |.| x E |fn'(z)|,
            # kurtosis x the kurtosis of fn'(z), z ~ N(0, r^2); the correlation of two uses' gradients is multiplied by that of
            # their fn' factors (Mehler's map of the derivative), so a shared (mean) gradient keeps (E fn')^2 / E fn'^2 = hd(0)
            gu = sc.uses_of(g)
            # (a use's fn' factor is fully correlated with itself: the gradient's own diagonal, its position variances, stays)
            within, across = gu.within * with_unit_diagonal(hd(z.within)), gu.across_matrix * hd(z.across_matrix)
            return (replace(g, rms=g.rms * act_derivative_rms(fn, r), abs_mean=g.abs * act_derivative_abs(fn, r),
                            kurt=g.kurt * act_derivative_kurtosis(fn, r), rho=mean_offdiagonal(within),
                            rho_across=float(across.mean()),
                            uses=Uses(within, across), share=g.share * float(hd(0.0)), score_rows=None),)
        return StepRule(backward, abs_mean=act_abs(fn, r), kurt=act_kurtosis(fn, r), uses=out)

    def limit(self, op, model, xs, layer, name):
        return model.smooth(model.fn(op), op, xs[0], model.act_axes(op.output), name)
