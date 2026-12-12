"""An affine window of value and score entries, normalised and contracted over the tap.
A repeated window reads the adjacent channel halves independently and folds their adjoints."""
from __future__ import annotations

import collections
import functools
import math
from dataclasses import replace

import numpy as np

from ..assumptions import Stated
from ..graph import Graph, Tensor
from ..primitives.base import UnsupportedFirstStepError, stored_std, weight_std
from ..primitives.gaussian_input import covariance_moments, gaussian_widths, shared_map_input
from .step_pointwise import constant_gradient


POOLED_FIRST_STEP = Stated(
    "pooled first-step law",
    "a pool's first step (`Pool.first_step`) reads each output as a softmax row over its block's slots "
    "(`softmax.SCORE_ROWS`), its values independent of its logits; the kurtoses of its output and gradients at values "
    "independent across slots; the overlap's two channel halves and the positional bias's slots at their "
    "energy-weighted mean law (exact for second moments: a sign step's gain reads their mean variance, high by the "
    "Jensen gap of their unequal variances)")
POOLED_SHARED_INPUT = Stated(
    "pooled values and logits of one input",
    "Conditional on the realised h from a dense Gaussian input through Gaussian maps, fresh value and logit maps "
    "are independent Gaussian (zero logits are allowed). With independent equal-variance output gradients independent "
    "of the forward draw, the logit map's energy factor is exact at zero logits; random logits are refused. The "
    "independent readings for output moments, raw logit and bias gradients, and value-map gradients have no derived "
    "error bound. A sign step reads the factor as a uniform variance scale, high by the Jensen gap.")

USE_ROUNDOFF = 8 * np.finfo(np.float64).eps  # float64 covariance normalisation and transport


class _SlotKeys:
    """Each output's pool slots as keys of one softmax row: key (h, t) is position t of the values and logits in
    channel half h (one half without overlap; with it, half 0 is read by the next block's output)."""

    def __init__(self, ratio: int, overlap: bool, positions: int):
        self.ratio, self.halves, self.positions = ratio, 2 if overlap else 1, positions
        self.rows = positions // ratio
        self.visible = np.zeros((self.rows, self.halves * positions), dtype=bool)
        current = (self.halves - 1) * positions
        for i in range(self.rows):
            self.visible[i, current + i * ratio:current + (i + 1) * ratio] = True
            if overlap and i:
                self.visible[i, (i - 1) * ratio:i * ratio] = True

    def lift(self, m: np.ndarray) -> np.ndarray:
        """A position covariance on the keys: the halves are distinct channels (independent)."""
        return np.kron(np.eye(self.halves), m)

    def fold(self, m: np.ndarray) -> np.ndarray:
        """A key covariance on the positions, its halves' mean (each holds half the channels)."""
        t = self.positions
        return sum(m[h * t:(h + 1) * t, h * t:(h + 1) * t] for h in range(self.halves)) / self.halves

    def per_slot(self, m: np.ndarray) -> np.ndarray:
        """A key covariance on the blocks, its mean over the slots and halves (a bias entry's blocks)."""
        starts = [h * self.positions + j for h in range(self.halves) for j in range(self.ratio)]
        blocks = np.arange(self.rows) * self.ratio
        return sum(m[np.ix_(s + blocks, s + blocks)] for s in starts) / len(starts)


def _slot_kurtoses(law, variances: np.ndarray, kappa: float) -> tuple[float, float, float]:
    """The kurtoses of the output, of the weights p_s and of p_s (v_s - out) over ``law``'s keys, for values independent
    across keys of kurtosis ``kappa`` and the keys' relative ``variances`` (claims.WEIGHTED_SUM_FOURTH_MOMENT for fixed
    weights, the variances in the coefficients; claims.SOFTMAX_BACKWARD_SECOND_MOMENT's p_s^2 (1 - 2 p_s + Sum p^2) per
    slot at unit variances), averaged exactly over each row's weights (`softmax_moments.expect`). The gradients' are over
    every key: one no row reads has an exactly zero gradient."""
    from ..claims import WEIGHTED_SUM_FOURTH_MOMENT
    from ..softmax_moments import KEY as p, VARIANCE as v, expect
    fourth = WEIGHTED_SUM_FOURTH_MOMENT.formula
    if law.constant.any():
        raise ValueError("constant keys are not exchangeable with the Gaussian ones: the slots' variances cannot be "
                         "sorted")
    a = p ** 2 * v                                  # c^2 for the output's c = p sigma
    s2, s4 = a.sum(), (a ** 2).sum()
    energy = a * (1 - 2 * p) + p ** 2 * s2          # Sum_k c_k^2 for slot s: c = p_s (e_s - p) sigma
    quartic = a ** 2 * ((1 - p) ** 4 - p ** 4) + p ** 4 * s4
    polys = ((s2, fourth(s2, s4, kappa)), ((p ** 2).sum(), (p ** 4).sum()),
             (energy.sum(), fourth(energy, quartic, kappa).sum()))
    moments = np.zeros((3, 2))      # (output, weight, logit factor) x (second, fourth moment), summed over the rows
    rows = collections.Counter((c, tuple(sorted(variances[seen]))) for c, seen in zip(law.compositions, law.visible))
    for ((gaussian, constant, rms), row_variances), count in rows.items():
        moments += count * np.array([[expect(poly, gaussian, constant, rms, v=row_variances)[0] for poly in pair]
                                     for pair in polys])
    keys = law.visible.shape[1]
    return tuple(float(n * m4 / m2 ** 2) for n, (m2, m4) in zip((len(law.compositions), keys, keys), moments))


def _shared_input(op, sc, keys: _SlotKeys, logit_rms: float):
    """Ratio of the logit map's gradient energy to the independent score-row baseline's (exact at zero logits)."""
    from ..step_constants import Coupling

    def refuse(why):
        raise UnsupportedFirstStepError("pool", op, f"values and logits of one input: {why}")
    h = shared_map_input(*op.inputs, sc, linear_right=logit_rms == 0)
    if h is None:
        logits = "a fresh Gaussian logit map" if logit_rms != 0 else "a plain linear zero-logit map"
        refuse(f"requires a fresh Gaussian value map and {logits} of one tensor "
               "(their joint law through a shared input or weight is not derived)")
    widths = gaussian_widths(h, sc, refuse)
    counts = keys.visible.reshape(keys.rows, keys.halves, keys.positions).sum(axis=-1)
    layouts = collections.Counter(tuple(int(n) for n in row if n) for row in counts)
    if logit_rms != 0:
        refuse("the joint law of the normalised Gram and the softmax of logits read through it has no closed form or "
               "certified enclosure derived: its exact reduction to softmax moments under a chi-product scale "
               "(results/pro_answers/P471, refereed) lacks a certified evaluation at these sizes "
               "(results/pro_prompts/P475)")

    a, b = covariance_moments(widths)
    energy = paired = 0.0
    for layout, count in layouts.items():
        slots = sum(layout)
        diagonal = (slots - 1) / slots ** 2       # both P_ii and tr(P^2) at uniform weights
        energy += count * diagonal
        paired += count * sum((n * diagonal) ** 2 + n * diagonal ** 2 + n * (n - 1) / slots ** 4 for n in layout)
    return Coupling(h, a + b * paired / energy)


def _sources(t: Tensor) -> set:
    """The graph inputs (itself if it is one) and the parameters' names a tensor is computed from."""
    ops = list(Graph.upstream_ops((t,)))
    return ({x for x in (t, *(i for op in ops for i in op.inputs)) if x.producer is None} |
            {op.param.name for op in ops if op.param is not None})


def weighted_window(d, frame, overlap):
    """Each output a softmax row over its block's slots (`_SlotKeys`): the attend's transports over these rows
    carry the values' gradient p g, `softmax.ScoreRows` the logits' p (v - out) g; the bias's gradient is the
    logits' summed over each slot's blocks."""

    from ..claims import SOFTMAX_BACKWARD_SECOND_MOMENT
    from ..step_constants import Stat, StepRule
    from ..use_kernels import Uses
    from ..primitives.attend import (ATTEND_DEGREE, attend_across, attend_between_sequence_covariance,
                         attend_output_correlation, attend_value_covariance)
    from ..primitives.softmax import SCORE_ROWS, build_score_rows, centred_share, row_law
    op, sc = d.op, d.sc
    values, logits = d.xs
    if op.param is not None and weight_std(op, sc.ctx) != 0.0:
        raise UnsupportedFirstStepError(op.kind, op, "a random positional bias is shared by every block, so the "
                                                       "blocks' weights are dependent rows: their joint law is not "
                                                       "derived")
    keys = _SlotKeys(sc.ctx.size(frame.kernel), overlap, sc.extent(values))
    if keys.rows == 0:
        raise UnsupportedFirstStepError(op.kind, op, "no complete block: the output has no position")
    z, v = sc.uses_of(logits), sc.uses_of(values)
    variances = np.diag(z.within)
    if not np.allclose(variances, variances[0], rtol=USE_ROUNDOFF, atol=0.0):
        raise UnsupportedFirstStepError(op.kind, op, "unequal per-position logit variances: a block's logits are "
                                                       "not exchangeable")
    visible = keys.visible
    rms = logits.rms * np.sqrt(centred_share(visible, keys.lift(z.within)))
    sc.state(SCORE_ROWS)
    sc.state(POOLED_FIRST_STEP)
    rows = build_score_rows(visible, rms, SOFTMAX_BACKWARD_SECOND_MOMENT.formula)
    coupled = None
    if rows is not None and _sources(op.inputs[0]) & _sources(op.inputs[1]):
        coupled = _shared_input(op, sc, keys, logits.rms)
        sc.state(POOLED_SHARED_INPUT)
    law = row_law(visible, rms, ATTEND_DEGREE)
    within, across = keys.lift(v.within), keys.lift(v.across_matrix)
    if not (visible & (np.diag(within) > 0)).any(axis=1).all():
        raise UnsupportedFirstStepError(op.kind, op, "a block of zero values: its output is exactly zero, so its "
                                                       "correlations are undefined")
    correlation, power = attend_output_correlation(law, within)
    rows = None if rows is None else replace(rows, values=within)
    out_kurt, value_kurt, logit_kurt = _slot_kurtoses(law, np.diag(within), values.kurt)

    def to_values(w, a):            # dv_s = p_s g: the attend's transport of its query signals onto its keys
        return attend_value_covariance(law, w), attend_between_sequence_covariance(law, a)

    def to_logits(w, a):            # dz_s = p_s (v_s - out) g: the score rows' (`softmax.ScoreRows`)
        return rows.source(w), rows.between(a, across)

    def normalised(cov):
        scale = float(np.diag(cov[0]).mean())
        return scale, (Uses(cov[0] / scale, cov[1] / scale) if scale > 0 else None)

    def silent(g, positions):
        return replace(g, rms=0.0, uses=None, loss_kernel=None, positions=positions, score_rows=None, key_uses=None)

    def carried(g, unit, transport, gather, kurt, share):
        # g's covariance and loss kernel mapped onto the slots by ``transport``, gathered onto an axis
        if g.loss_kernel is None:
            raise UnsupportedFirstStepError(op.kind, op, "its gradient carries no loss kernel to transport")
        u = sc.uses_of(g)
        cov = [gather(m) for m in transport(u.within, u.across_matrix)]
        scale, uses = normalised(cov)
        if uses is None:
            return silent(g, len(cov[0]))
        kernel = Uses(*(gather(m) / scale for m in transport(g.loss_kernel.within, g.loss_kernel.across_matrix)))
        return replace(g, rms=math.sqrt(unit * scale), abs_mean=None, kurt=kurt * g.kurt, rho=uses.mean,
                       rho_across=uses.across_mean, uses=uses, positions=len(cov[0]), loss_kernel=kernel,
                       share=share, score_rows=None, key_uses=None)

    @functools.cache
    def logit_share():
        # a gradient shared by every output stays shared on the logits in proportion to the pair correlation of
        # their factor p (v - out) (as `step_constants.product_stat`'s); on the values the weights keep it (as the
        # attend's)
        ones = np.ones((keys.rows, keys.rows))
        _, factor = normalised([keys.fold(m) for m in to_logits(ones, ones)])
        return sc.pair_correlation(Stat(1.0, uses=factor, positions=keys.positions))

    def logit_gradient(g, gather):
        if rows is None:            # one slot per output: its weight is 1, whatever its logit
            return silent(g, len(gather(within)))
        return carried(g, g.rms ** 2 * values.rms ** 2, to_logits, gather, logit_kurt, g.share * logit_share())

    def backward(g):
        if coupled is not None:
            uses = sc.uses_of(g, keys.rows)
            variance = np.diag(uses.within)
            correlated = (not np.allclose(uses.within, np.diag(variance), rtol=0.0, atol=USE_ROUNDOFF)
                          or not np.allclose(uses.across_matrix, 0.0, rtol=0.0, atol=USE_ROUNDOFF))
            if correlated:
                raise UnsupportedFirstStepError(op.kind, op, "shared-input logit gradient requires zero "
                                                "output gradient correlations within and between sequences")
            if not np.allclose(variance, 1.0, rtol=USE_ROUNDOFF, atol=0.0):
                raise UnsupportedFirstStepError(op.kind, op, "shared-input logit gradient requires equal "
                                                "per-row output gradient variances")
        return (carried(g, g.rms ** 2, to_values, keys.fold, value_kurt, g.share),
                replace(logit_gradient(g, keys.fold), coupled=coupled))

    def gradient(g):
        # claims.BROADCAST_BACKWARD_SUM per slot: a bias entry sums the logits' gradient over its slot's blocks
        delta = logit_gradient(g, keys.per_slot)
        uses = sc.batch * keys.rows
        return constant_gradient(op, sc, delta, keys.rows, uses, stored_std(op, sc.ctx))
    return StepRule(backward, kurt=out_kurt, gradient=None if op.param is None else gradient,
                    uses=Uses(correlation, attend_across(law, across, power)), positions=keys.rows,
                    rms=values.rms * math.sqrt(power.mean()))
