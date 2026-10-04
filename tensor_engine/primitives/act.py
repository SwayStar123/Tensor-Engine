"""act: an elementwise nonlinearity phi(x), named by ``fn`` in the activation registry (`activations.py`)."""
from __future__ import annotations

from .. import claims as all_claims
from .. import provenance, rules
from ..activations import ACTIVATIONS
from ..claims import ACT_BACKWARD, ACT_LIPSCHITZ
from ..graph import Graph, Tensor
from .base import Primitive


class Act(Primitive):
    kind = "act"
    unit_constant = True

    # and the activations' own claims (`Activation.forward_claim`, ``lipschitz_claim``, ``backward_claim``), read from
    # the claims package by name
    claims = ("ACT_LIPSCHITZ", "ACT_BACKWARD") + tuple(sorted({
        name for a in ACTIVATIONS.values() for name in (a.forward_claim, a.lipschitz_claim, a.backward_claim)
        if name is not None}))

    builders = ("act",)

    @staticmethod
    def act(graph: Graph, x: Tensor, fn: str, name: str | None = None) -> Tensor:
        """An elementwise nonlinearity from the activation registry (`activations.ACTIVATIONS`)."""
        if fn not in ACTIVATIONS:
            raise ValueError(f"unsupported activation {fn!r}")
        return graph._op(Act.kind, (x,), x.dims, name or f"{fn}({x.name})", fn=fn)

    # ----- theory --------------------------------------------------------------------------------------------------
    def forward(self, op, xs, p, ctx):
        activation = ACTIVATIONS[op.attrs["fn"]]
        if activation.scale == "bounded_input":
            rules._bounded(ctx, op, xs[0], "input")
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

    def variant(self, op):
        return op.attrs["fn"]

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

    # ----- execution -----------------------------------------------------------------------------------------------
    def run(self, op, xs, w, ctx):
        from .. import torch_ops
        return torch_ops.act(xs[0], op.attrs["fn"])

    def predict(self, op, xs, ctx):
        from ..constants import act_corr, act_rms
        x, rho = xs[0]
        return act_rms(op.attrs["fn"], x), act_corr(op.attrs["fn"], x, rho)

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        from ..constants import act_abs, act_derivative_abs, act_derivative_kurtosis, act_derivative_rms, act_kurtosis
        from ..step_constants import Stat, StepRule
        fn, r = op.attrs["fn"], xs[0].rms
        # the backward map multiplies by fn'(x), independent of the gradient: ms x E fn'(z)^2, mean |.| x E |fn'(z)|,
        # kurtosis x the kurtosis of fn'(z), z ~ N(0, r^2)
        return StepRule(lambda g: (Stat(g.rms * act_derivative_rms(fn, r), 0.0, g.abs * act_derivative_abs(fn, r),
                                        g.kurt * act_derivative_kurtosis(fn, r)),),
                        abs_mean=act_abs(fn, r), kurt=act_kurtosis(fn, r))

    def limit(self, op, model, xs, layer, name):
        return model.smooth(model.fn(op), op, xs[0], model.act_axes(op.output.dims), name)
