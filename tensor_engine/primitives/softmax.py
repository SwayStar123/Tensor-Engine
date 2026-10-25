"""softmax: attention weights over the implicit key positions (``keys`` of them), with a ``mask``."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .. import provenance, rules
from ..assumptions import SPREAD_ATTENTION
from ..claims import SOFTMAX_DERIVATIVE, SOFTMAX_UNIFORM_INIT
from ..exponents import Mono, mono_max
from ..graph import Graph, Tensor
from ..lipschitz import OpBound, const
from .base import KEYS, Primitive, RegimeRead, count_attrs, finite_keys, passes, visible_keys

MASKS = ("causal", "none")      # which keys a query sees (`Graph.softmax`)


class Softmax(Primitive):
    kind = "softmax"
    layout_preserving = True
    assumes = (SPREAD_ATTENTION,)

    claims = ("SOFTMAX_UNIFORM_INIT", "SOFTMAX_DERIVATIVE")

    builders = ("softmax",)

    @staticmethod
    def softmax(graph: Graph, x: Tensor, name: str, mask: str = "causal", keys: Mono | None = None,
                key_count=None) -> Tensor:
        """Softmax over the implicit key positions (``keys`` of them; default: the visible keys of a key-restricted
        input (`Primitive.visible_keys`), else the graph's ``seq``). ``mask``: "causal" (each query sees itself and
        earlier positions) or "none" (every query sees every key, or every key a restricted input leaves visible).
        ``key_count``: the finite key-count expression when it is not the queries'."""
        if mask not in MASKS:
            raise ValueError(f"unknown softmax mask {mask!r}; one of {MASKS}")
        return graph._op(Softmax.kind, (x,), x.dims, name, keys=softmax_keys(graph, x, mask, keys), mask=mask,
                         **count_attrs(key_count))

    # ----- theory --------------------------------------------------------------------------------------------------
    def local_along(self, op, dim, index):
        return True       # normalises a query's scores over its keys: the query position is kept

    def regime_reads(self, op):
        return (RegimeRead(0, "input"),)

    def forward(self, op, xs, p, ctx):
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

    def copy_backward(self, op, xs, g, p, factor, a, numeric_scales, sym):
        """First-order centering of the smooth softmax Jacobian applied to the cotangent."""

        grads = rules.backward(op, xs, g, p, factor, a)
        centered = [{}]
        for axis in sym.axes[0]:
            part = sym.centered.get(axis)
            terms = [] if part is None else rules.backward(op, xs, part, p, factor, a)
            dev = sym.devs[0].get(axis)
            if dev is not None:
                terms.append(grads[0] + dev - xs[0])
            centered[0][axis] = mono_max(terms) if terms else None
        return grads, centered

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

    def lipschitz(self, op, xs, weight, ctx):
        # per (query, feature) row over its visible keys, dp = p (ds - <p, ds>): ||dp||_1 is ds's mean absolute
        # deviation under p, at most (max - min) / 2 <= max |ds| (a convex domain: the bound integrates); rows sum to 1
        return OpBound(("max",), (const(1.0),), const(1.0), "keys_l1", keys=finite_keys(op, ctx, ctx.seq_len),
                       also={"max": const(1.0)})

    def constants(self, op, step):
        from .dependence import softmax_constants
        return softmax_constants(readable(_mask(op), step.constants[0]), 2)

    def demand(self, op, step, out):
        from .dependence import softmax_rows
        return [softmax_rows(out, readable(_mask(op), step.constants[0]), 2)], None

    def run(self, op, xs, w, ctx):
        return softmax(xs[0], _mask(op))

    def predict(self, op, xs, ctx):
        # the score RMS and the mask (or the key restriction its input's producer noted), for the attend that reads
        # these probabilities
        restricted = ctx.notes.get(op.inputs[0])
        ctx.notes[op.output] = (xs[0][0], restricted if hasattr(restricted, "moments") else _mask(op))
        return float("nan"), 0.0            # probabilities: not a unit-scale tensor

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        from ..claims import SOFTMAX_BACKWARD_SECOND_MOMENT        # a first-step claim: not a rule claim of `claims`
        from dataclasses import replace

        from ..step_constants import StepRule, mixed_gaussian
        score_rms, mask = sc.ctx.notes[op.output]
        keys = finite_keys(op, sc.ctx, sc.seq_len)
        back = softmax_backward_energy(sc.seq_len, score_rms, SOFTMAX_BACKWARD_SECOND_MOMENT.formula, mask, keys)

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


def causal_softmax(scores):
    """Softmax over keys (dim 2), each query attending to itself and earlier positions."""
    import torch
    queries, keys = scores.shape[1:3]
    allowed = torch.ones(queries, keys, dtype=torch.bool, device=scores.device).tril()
    allowed = allowed.view(1, queries, keys, *([1] * (scores.dim() - 3)))
    return torch.softmax(scores.masked_fill(~allowed, float("-inf")), dim=2)


def softmax(scores, mask: str = "causal"):
    """Softmax over keys (dim 2), causally masked or unmasked."""
    import torch
    if mask == "causal":
        return causal_softmax(scores)
    if mask == "none":
        return torch.softmax(scores, dim=2)
    raise ValueError(f"unknown softmax mask {mask!r}")


def softmax_draws(keys: int, score_rms: float, samples: int = 20000) -> np.ndarray:
    """Fixed-seed draws of softmax weights for i.i.d. Gaussian scores."""
    s = np.random.default_rng(0).standard_normal((samples, keys)) * score_rms
    p = np.exp(s - s.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)


@lru_cache(maxsize=None)
def mean_sum_p2(keys: int, score_rms: float, samples: int = 20000) -> float:
    """Expected sum of squared softmax weights for i.i.d. Gaussian scores."""
    if keys == 1:
        return 1.0
    return float((softmax_draws(keys, score_rms, samples) ** 2).sum(axis=1).mean())


def _row_mean(per_row, seq_len: int, mask, key_count: int | None) -> float:
    if not isinstance(mask, str):
        visible = mask.mask(seq_len, key_count).sum(axis=1)
        if np.any(visible == 0):
            raise ValueError("attention visibility has a query row with no visible keys")
        return float(np.mean([per_row(int(k)) for k in visible]))
    if mask == "none":
        key_count = seq_len if key_count is None else key_count
        return per_row(key_count)
    if mask != "causal":
        raise ValueError(f"unknown softmax mask {mask!r}")
    key_count = seq_len if key_count is None else key_count
    return float(np.mean([per_row(min(k + 1, key_count)) for k in range(seq_len)]))


def softmax_forward_energy(seq_len: int, score_rms: float, mask="causal", key_count: int | None = None) -> float:
    """Position-averaged squared-weight energy of Gaussian-score softmax rows."""
    score_rms = round(score_rms, 3)

    def row(keys: int) -> float:
        if keys == 1:
            return 1.0
        if score_rms < 1e-6:
            return 1.0 / keys
        return mean_sum_p2(keys, score_rms)
    return _row_mean(row, seq_len, mask, key_count)


def softmax_backward_energy(seq_len: int, score_rms: float, row_energy, mask="causal",
                            key_count: int | None = None) -> float:
    """Position-averaged score-gradient energy of Gaussian-score softmax rows."""
    score_rms = round(score_rms, 3)

    def row(keys: int) -> float:
        if keys == 1:
            return 0.0
        if score_rms < 1e-6:
            return float(row_energy(np.full(keys, 1.0 / keys)))
        return float(row_energy(softmax_draws(keys, score_rms)).mean())
    return _row_mean(row, seq_len, mask, key_count)


def readable(mask: str, constants):
    """The scores (batch, queries, keys, *lead) a softmax row reads (not -inf), from the scores' structural
    ``constants``, under the causal mask (key <= query) or none."""
    import torch
    if mask not in ("causal", "none"):
        raise ValueError(f"unknown softmax mask {mask!r}")
    finite = constants != float("-inf")
    if mask == "none":
        return finite
    queries, keys = constants.shape[1:3]
    causal = torch.ones(queries, keys, dtype=torch.bool).tril()
    return finite & causal.reshape(1, queries, keys, *[1] * (finite.dim() - 3))
