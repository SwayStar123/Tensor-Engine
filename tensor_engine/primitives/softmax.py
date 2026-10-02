"""softmax: attention weights over the implicit key positions (``keys`` of them), with a ``mask``."""
from __future__ import annotations

from .. import provenance, rules
from ..assumptions import Stated
from ..claims import SOFTMAX_DERIVATIVE, SOFTMAX_UNIFORM_INIT
from ..exponents import Mono
from ..graph import Graph, Tensor
from .base import Primitive


# docs/findings.md 2026-10-02 "Two unstated assumptions found by formalization"
SPREAD_ATTENTION = Stated(
    "spread attention",
    "attention weights are spread over the keys: the effective number of keys 1 / sum_k p_k^2 is Theta(keys) (a "
    "score range O(1), as at init), so the weights are ~1/keys and the softmax derivative's exponent is v - keys; "
    "sharp heads or attention sinks (K_eff ~ O(1)) make the rules under-estimate")


MASKS = ("causal", "none")      # `Graph.softmax`

class Softmax(Primitive):
    kind = "softmax"
    assumes = (SPREAD_ATTENTION,)

    claims = ("SOFTMAX_UNIFORM_INIT", "SOFTMAX_DERIVATIVE")

    builders = ("softmax",)

    @staticmethod
    def softmax(graph: Graph, x: Tensor, name: str, mask: str = "causal", keys: Mono | None = None) -> Tensor:
        """Softmax over the implicit key positions (``keys`` of them; default: the graph's ``seq``). ``mask``:
        "causal" (each query sees itself and earlier positions) or "none" (every query sees every key)."""
        if mask not in MASKS:
            raise ValueError(f"unknown softmax mask {mask!r}; one of {MASKS}")
        return graph._op(Softmax.kind, (x,), x.dims, name, keys=graph.seq if keys is None else keys, mask=mask)

    # ----- theory --------------------------------------------------------------------------------------------------
    def forward(self, op, xs, p, ctx):
        rules._bounded(ctx, op, xs[0], "input")
        # T weights summing to 1: uniform at init, within e^{+-2M}/T for a score range <= 2M (spread attention: assumed)
        return SOFTMAX_UNIFORM_INIT.exponent(keys=op.attrs["keys"])

    def delta(self, op, xs, dxs, p, ctx):
        dx = dxs[0]
        if dx is not None:
            rules._bounded(ctx, op, dx, "input change")
        # d p_k = p_k (d s_k - <p, d s>): the backward map applied to ds (claims.SOFTMAX_DERIVATIVE)
        # within e^{+-4M} of v/K for a score range <= 2M (spread attention, assumed); sharp attention (range ~ ln K)
        # gives O(v)
        return [] if dx is None else SOFTMAX_DERIVATIVE.exponent(v=dx, keys=op.attrs["keys"])

    def backward(self, op, xs, g, p, factor, a):
        # within e^{+-4M} of v/K for a score range <= 2M (spread attention, assumed); sharp attention (range ~ ln K)
        # gives O(v)
        return SOFTMAX_DERIVATIVE.exponent(v=g, keys=op.attrs["keys"])

    def carried(self, op):
        return ()                           # weights over positions, not the scores' coordinates

    def forward_zero(self, op, z, pz):
        return False                        # weights summing to 1

    def backward_zero(self, op, z, pz):
        return [False] * len(op.inputs), None

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

    def init_parity(self, op, xs, sweep):
        return provenance.par_generic(xs[0])

    def run(self, op, xs, w, ctx):
        from .. import torch_ops
        return torch_ops.softmax(xs[0], _mask(op))

    def predict(self, op, xs, ctx):
        # the score RMS and the mask, for the attend that reads these probabilities
        ctx.notes[op.output] = (xs[0][0], _mask(op))
        return float("nan"), 0.0            # probabilities: not a unit-scale tensor

    def limit(self, op, model, xs, layer, name):
        return model.smooth(model.fn(op), op, xs[0], xs[0].axes, name)


def _mask(op) -> str:
    return op.attrs.get("mask", "causal")
