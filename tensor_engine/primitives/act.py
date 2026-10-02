"""act: an elementwise nonlinearity phi(x), named by ``fn`` in the activation registry (`activations.py`)."""
from __future__ import annotations

from .. import provenance, rules
from ..activations import ACTIVATIONS, at_zero
from ..claims import ACT_BACKWARD, ACT_BOUNDED_FORWARD, ACT_LIPSCHITZ, ACT_RELU_FORWARD, ACT_SIGMOID_FORWARD  # noqa: F401
from ..graph import Graph, Tensor
from .base import Primitive


class Act(Primitive):
    kind = "act"
    unit_constant = True

    # ACT_*_FORWARD: the activations' own forward claims (`Activation.forward_claim`)
    claims = ("ACT_LIPSCHITZ", "ACT_BACKWARD") + tuple(sorted({a.forward_claim for a in ACTIVATIONS.values()
                                                               if a.forward_claim is not None}))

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
        # read through this module's globals (the claim imported by name), so a patched claim is seen
        return globals()[activation.forward_claim].exponent(x=xs[0])

    def delta(self, op, xs, dxs, p, ctx):
        dx = dxs[0]
        if dx is not None and ACTIVATIONS[op.attrs["fn"]].scale == "bounded_input":
            rules._bounded(ctx, op, dx, "input change")
        return rules._present(ACT_LIPSCHITZ, dx=dx)

    def backward(self, op, xs, g, p, factor, a):
        return ACT_BACKWARD.exponent(g=g)

    def carried(self, op):
        return op.inputs

    def own_through(self, op, ins, fwd, scales, ctx):
        return ins[0]                       # taken at its slope at 0, an approximation

    # ----- structural zeros: phi(x), with phi(0) and phi'(0) of the executed function -------------------------------
    def forward_zero(self, op, z, pz):
        return z[0] and at_zero(op.attrs["fn"])[0]

    def backward_zero(self, op, z, pz):
        return [z[0] and at_zero(op.attrs["fn"])[1]], None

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

    def limit(self, op, model, xs, layer, name):
        return model.smooth(model.fn(op), op, xs[0], model.act_axes(op.output.dims), name)
