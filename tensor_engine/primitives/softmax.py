"""softmax: attention weights over the implicit key positions (``keys`` of them), with a ``mask``."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .. import provenance, rules
from ..assumptions import SPREAD_ATTENTION, Stated
from ..claims import SOFTMAX_DERIVATIVE, SOFTMAX_UNIFORM_INIT
from ..exponents import Mono, mono_max
from ..graph import Graph, Tensor
from .base import KEYS, Primitive, RegimeRead, count_attrs, finite_keys, passes, require_square_first_step, visible_keys

MASKS = ("causal", "none")      # which keys a query sees (`Graph.softmax`)


SCORE_ROWS = Stated(
    "independent score rows",
    "first-step covariances of a softmax score gradient's operand gradients (`ScoreRows`): each row's scores i.i.d. "
    "Gaussian at the predicted score RMS, rows independent across queries and sequences (the self-attended score q_t . k_t "
    "is not exchangeable with the others), values exchangeable over positions (equicorrelated within a sequence, constant "
    "between sequences), and the gradient independent of the queries and keys it multiplies")


class Softmax(Primitive):
    kind = "softmax"
    assumes = (SPREAD_ATTENTION,)
    first_step_assumes = (SCORE_ROWS,)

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
        require_square_first_step(op, keys, sc.seq_len)
        back = softmax_backward_energy(sc.seq_len, score_rms, SOFTMAX_BACKWARD_SECOND_MOMENT.formula, mask)
        rows = score_rows(sc.seq_len, score_rms, SOFTMAX_BACKWARD_SECOND_MOMENT.formula, mask)

        def backward(gp):
            # the weight gradient's mean square per entry -> the score gradient's row-summed mean square (claim
            # SOFTMAX_BACKWARD_SECOND_MOMENT, averaged over i.i.d. Gaussian scores); every row of it sums to zero along
            # the keys (dS = p (dP - <p, dP>): shifting all of a query's scores leaves the softmax unchanged)
            return (replace(mixed_gaussian(gp, gp.rms ** 2 * back), rows_sum_zero=True, score_rows=rows),)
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


def _row_mean(per_row, seq_len: int, mask) -> float:
    if not isinstance(mask, str):
        visible = mask.mask(seq_len).sum(axis=1)
        if np.any(visible == 0):
            raise ValueError("attention visibility has a query row with no visible keys")
        return float(np.mean([per_row(int(k)) for k in visible]))
    if mask == "none":
        return per_row(seq_len)
    if mask != "causal":
        raise ValueError(f"unknown softmax mask {mask!r}")
    return float(np.mean([per_row(k + 1) for k in range(seq_len)]))


def _forward_row_energy(keys: int, score_rms: float) -> float:
    """E Sum p^2 of one Gaussian-score softmax row of ``keys`` keys."""
    if keys == 1:
        return 1.0
    if score_rms < 1e-6:
        return 1.0 / keys
    return mean_sum_p2(keys, score_rms)


def softmax_forward_energy(seq_len: int, score_rms: float, mask="causal") -> float:
    """Position-averaged squared-weight energy of Gaussian-score softmax rows."""
    score_rms = round(score_rms, 3)
    return _row_mean(lambda keys: _forward_row_energy(keys, score_rms), seq_len, mask)


def _backward_row_energy(keys: int, score_rms: float, row_energy) -> float:
    """Score-gradient energy of one Gaussian-score softmax row of ``keys`` keys."""
    if keys == 1:
        return 0.0
    if score_rms < 1e-6:
        return float(row_energy(np.full(keys, 1.0 / keys)))
    return float(row_energy(softmax_draws(keys, score_rms)).mean())


def softmax_backward_energy(seq_len: int, score_rms: float, row_energy, mask="causal") -> float:
    """Position-averaged score-gradient energy of Gaussian-score softmax rows."""
    score_rms = round(score_rms, 3)
    return _row_mean(lambda keys: _backward_row_energy(keys, score_rms, row_energy), seq_len, mask)


@dataclass(frozen=True)
class ScoreRows:
    """Second moments of a score gradient dS_t = P_t (dP_t - <P_t, dP_t>) for weight gradients dP_ts = dO_t . v_s with values
    exchangeable over positions (their common part cancels): E[dS_t dS_t'^T] = Lambda_tt' D_tt' (Lambda: the correlation of dO
    over the query rows). Rows are independent across queries and sequences and exchangeable over their visible keys A_t (n_t of
    them), with Pi_t the centring projector on A_t: D_tt = beta_t Pi_t, beta_t = (row energy) / (n_t - 1) (claim
    SOFTMAX_BACKWARD_SECOND_MOMENT averaged over the score law), and D_tt' = gamma_t gamma_t' Pi_t Pi_t' (t != t'), from
    E[diag(p)(I - 1 p^T)] = gamma_t Pi_t, gamma_t = (1 - E Sum p^2) / (n_t - 1). Between sequences D vanishes (values constant
    across sequences cancel in Pi)."""
    visible: np.ndarray                 # (queries, keys)
    beta: np.ndarray
    gamma: np.ndarray

    @property
    def energy(self) -> float:
        """The position-averaged row energy (`softmax_backward_energy`): the scale of `query` and `source` at Lambda = I."""
        return float((self.beta * (self.visible.sum(axis=1) - 1)).mean())

    def _coefficients(self) -> np.ndarray:
        c = np.outer(self.gamma, self.gamma)
        np.fill_diagonal(c, self.beta)
        return c

    def query(self, weights: np.ndarray, keys: np.ndarray) -> np.ndarray:
        """Cov(Sum_s dS_ts k_s, Sum_s dS_t's k_s) = weights_tt' tr(D_tt' K): the query-axis covariance of a contraction's
        query gradient, for query-row correlation ``weights`` and the keys' position covariance K = ``keys``."""
        m = self.visible.astype(float)
        n = m.sum(axis=1)
        mixed = m @ (m.T * (keys @ m.T)) / n[None, :]           # 1_{A cap B}^T K 1_B / n_B
        trace = ((m * np.diag(keys)) @ m.T - mixed - mixed.T
                 + (m @ m.T) * (m @ keys @ m.T) / np.outer(n, n))  # tr(Pi_t Pi_t' K)
        return weights * self._coefficients() * trace

    def source(self, weights: np.ndarray) -> np.ndarray:
        """Sum_tt' weights_tt' D_tt': the key-axis covariance of Sum_t dS_ts q_t for weights Lambda o Q (Q: the queries'
        position covariance)."""
        m = self.visible.astype(float)
        mean = m / m.sum(axis=1)[:, None]
        w = weights * self._coefficients()
        mixed = ((m.T @ w) * mean.T) @ m                        # Sum w_tt' 1_{A_t}(s) 1_{A_t'}(s) 1_{A_t'}(s') / n_t'
        return np.diag(np.diag(m.T @ w @ m)) - mixed - mixed.T + mean.T @ (w * (m @ m.T)) @ mean


def score_rows(seq_len: int, score_rms: float, row_energy, mask="causal") -> ScoreRows | None:
    """The `ScoreRows` of Gaussian-score softmax rows over ``mask``'s visible keys; None if no row has two visible keys."""
    score_rms = round(score_rms, 3)
    visible = _visible(seq_len, mask)
    counts = visible.sum(axis=1)
    if not (counts > 1).any():
        return None
    rank = np.maximum(counts - 1, 1)
    beta = np.array([_backward_row_energy(int(n), score_rms, row_energy) for n in counts]) / rank
    gamma = np.array([1.0 - _forward_row_energy(int(n), score_rms) for n in counts]) / rank
    return ScoreRows(visible, beta, gamma)


def _visible(seq_len: int, mask) -> np.ndarray:
    if not isinstance(mask, str):
        return mask.mask(seq_len)
    if mask == "none":
        return np.ones((seq_len, seq_len), dtype=bool)
    if mask != "causal":
        raise ValueError(f"unknown softmax mask {mask!r}")
    return np.arange(seq_len)[None, :] <= np.arange(seq_len)[:, None]
