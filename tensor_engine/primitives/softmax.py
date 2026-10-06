"""softmax: attention weights over the implicit key positions (``keys`` of them), with a ``mask``."""
from __future__ import annotations

from .. import provenance, rules
from ..assumptions import SPREAD_ATTENTION
from ..claims import SOFTMAX_DERIVATIVE, SOFTMAX_UNIFORM_INIT
from ..exponents import Mono
from ..graph import Graph, Tensor
from .base import KEYS, Primitive, passes, visible_keys

MASKS = ("causal", "none")      # which keys a query sees (`Graph.softmax`)


class Softmax(Primitive):
    kind = "softmax"
    assumes = (SPREAD_ATTENTION,)

    claims = ("SOFTMAX_UNIFORM_INIT", "SOFTMAX_DERIVATIVE")

    builders = ("softmax",)

    @staticmethod
    def softmax(graph: Graph, x: Tensor, name: str, mask: str = "causal", keys: Mono | None = None) -> Tensor:
        """Softmax over the implicit key positions (``keys`` of them; default: the visible keys of a key-restricted
        input (`Primitive.visible_keys`), else the graph's ``seq``). ``mask``: "causal" (each query sees itself and
        earlier positions) or "none" (every query sees every key, or every key a restricted input leaves visible)."""
        if mask not in MASKS:
            raise ValueError(f"unknown softmax mask {mask!r}; one of {MASKS}")
        return graph._op(Softmax.kind, (x,), x.dims, name, keys=softmax_keys(graph, x, mask, keys), mask=mask)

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

    def visible_keys(self, op):
        return op.attrs["keys"]             # its probabilities are spread over these (an attend sums over them)

    def carried(self, op):
        return ()                           # weights over positions, not the scores' coordinates

    def invariance(self, op, out, copies):
        return [passes(out) | {KEYS}]       # softmax(s + c) = softmax(s) for any c constant along the keys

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
        # the score RMS and the mask (or the key restriction its input's producer noted), for the attend that reads
        # these probabilities
        restricted = ctx.notes.get(op.inputs[0])
        ctx.notes[op.output] = (xs[0][0], restricted if hasattr(restricted, "moments") else _mask(op))
        return float("nan"), 0.0            # probabilities: not a unit-scale tensor

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        from ..claims import SOFTMAX_BACKWARD_SECOND_MOMENT        # a first-step claim: not a rule claim of `claims`
        from ..constants import softmax_backward_energy
        from dataclasses import replace

        from ..step_constants import StepRule, mixed_gaussian
        score_rms, mask = sc.ctx.notes[op.output]
        back = softmax_backward_energy(sc.seq_len, score_rms, SOFTMAX_BACKWARD_SECOND_MOMENT.formula, mask)

        def backward(gp):
            # the weight gradient's mean square per entry -> the score gradient's row-summed mean square (claim
            # SOFTMAX_BACKWARD_SECOND_MOMENT, averaged over i.i.d. Gaussian scores); every row of it sums to zero along
            # the keys (dS = p (dP - <p, dP>): shifting all of a query's scores leaves the softmax unchanged)
            return (replace(mixed_gaussian(gp, gp.rms ** 2 * back), rows_sum_zero=True),)
        return StepRule(backward)

    limit_masked = True

    def limit(self, op, model, xs, layer, name):
        x = xs[0]
        fn = model.fn(op)
        if x.mask is not None:          # the scores' key mask: those entries are -inf, their weights exactly 0
            masked, plain = x.mask, fn
            fn = lambda s: plain(s.masked_fill(masked, float("-inf")))
        return model.smooth(fn, op, x, x.axes, name)


def _mask(op) -> str:
    return op.attrs.get("mask", "causal")


def softmax_keys(graph: Graph, x: Tensor, mask: str, keys: Mono | None) -> Mono:
    """The keys a softmax over ``x`` normalises over: given, else a key-restricted input's visible keys
    (`Primitive.visible_keys`), else the graph's ``seq``. A restricted input already sets which keys each query sees,
    so its softmax takes no mask of its own."""
    visible = visible_keys(x)
    if visible is not None and mask != "none":
        raise ValueError(f"softmax of {x.name}: its keys are restricted upstream; use mask='none'")
    if keys is not None:
        return keys
    return graph.seq if visible is None else visible
