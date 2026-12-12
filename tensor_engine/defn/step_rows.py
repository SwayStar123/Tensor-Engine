"""Normalised exponential rows and the two contractions around them.

The adjoint of the key sum carries the values' Gram on the key axis. Differentiating a normaliser
needs the joint row law, not independent numerator and denominator moments. The query/key product
can then transport that same law onto each operand's own positions.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from ..assumptions import Stated
from ..graph import total_size
from ..primitives import softmax
from ..primitives.attend import (ACROSS_COVARIANCE_ROUNDOFF, ATTEND_DEGREE, attend_across, attend_output_correlation,
                                 attend_overlap, attend_value_covariance, attend_between_sequence_covariance,
                                 mean_cosine)
from ..primitives.base import UnsupportedFirstStepError, finite_keys, first_step_keys, weights_logits
from ..primitives.gaussian_input import covariance_moments, gaussian_widths, nearest_map_inputs, shared_map_input
from ..primitives.softmax import (RowLaw, ScoreClasses, ScoreRows, build_score_rows, classified,
                                  first_step_visibility, row_law)
from ..step_constants import StepRule, population_gradient
from . import contractions, term
from .step_pointwise import broadcast_uses, constant_gradient


INDEPENDENT_ROWS = Stated(
    "independent contraction rows",
    "first-step covariances of a contraction's operand gradients when its gradient has no softmax row moments (linear "
    "attention, a soft-capped score, a score read by several paths): rows independent on both operands' position axes, "
    "the key side's loss kernel its own covariance")


SINK_ROWS = Stated(
    "sink rows",
    "first-step sink attention: `SCORE_ROWS` with a sink slot at the sink's init logit 0 in every row's normaliser, "
    "keys and values uncorrelated across positions (checked); the sink logit's gradient -p_sink <p, dP> per use read "
    "Gaussian at the row law's second moments (claim `sink_softmax_backward_second_moment`), plus its population part "
    "(`sink_shrink` through `step_constants.population_gradient`: derived, its linearised softmax and isotropic "
    "Jacobian not proved; no claim), its spread over the init not read")
CORRELATED_KEYS = ("keys correlated across positions: their common score part shifts every key against the sink logit, "
                   "which the row law (key-centred scores) does not carry")


def _correlated(cov: np.ndarray) -> bool:
    return bool((np.abs(cov - np.diag(np.diag(cov))) > 1e-12).any())


def _uncorrelated_values(op, g) -> None:
    """A sink row passes the values' common part (A_t 1 = p_sink,t p_t != 0), which `ScoreRows.query` reads at the
    values' variances: refuse correlated values."""
    if g.key_uses is not None and _correlated(g.key_uses):
        raise UnsupportedFirstStepError(op.kind, op, "values correlated across positions: a sink row passes their "
                                                     "common part, which the query side's row moments drop")


def _with_sink(expect, left: str, right: str) -> np.ndarray:
    """``expect`` of row t's weights at ``left`` and row u's at ``right``, each times its sink weight 1 - Sum_a p_a."""
    return sum(a * b * expect(l, r) for a, l in ((1, left), (-1, "a" + left)) for b, r in ((1, right), (-1, "b" + right)))


def sink_moments(law: RowLaw, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(M, M_x): M_tu = E[p_sink,t p_sink,u p_t^T V p_u] over row pairs of one sequence (V the values' key covariance;
    rows t != u independent) and M_x the same over two sequences' independently drawn rows at V = I: the sink logit's
    per-use signals u_t = -p_sink,t <p_t, dP_t> have covariance Lambda_tu M_tu for dP_ts = dO_t . v_s at row
    correlation Lambda (claim `sink_softmax_backward_second_moment`, part 2, on its diagonal)."""
    within = _with_sink(lambda l, r: law.pairs(l, r, [(values, "kl")], "tu"), "k", "l")
    eye = np.eye(law.visible.shape[1])
    across = _with_sink(lambda l, r: law.expect((("t", l), ("u", r)), [(eye, "kl")], "tu"), "k", "l")
    return within, across


def sink_shrink(law: RowLaw, values: np.ndarray) -> np.ndarray:
    """E[p_sink,t Sum_k V_kk p_tk^2] per row t: minus the derivative in the sink logit of half the row's weight energy
    at the values' variances, the energy derivative `step_constants.population_gradient` reads (derived, not proved:
    no claim covers it; stated in `SINK_ROWS`)."""
    diagonal = np.diag(np.diag(values))
    return sum(sign * law.within(left, "l", [(diagonal, "kl")], "t") for sign, left in ((1, "k"), (-1, "ak")))


def _values(g, law: RowLaw) -> np.ndarray:
    """The values' key covariance the weights' gradient carries (`Stat.key_uses`; none: independent unit values)."""
    return np.eye(law.visible.shape[1]) if g.key_uses is None else g.key_uses


def sink_signal(sc, to, g, law: RowLaw):
    """The sink logit's per-use signal, formed for ``to``, from its weights' gradient ``g`` (`sink_moments`): a sum over
    the keys (Gaussian, `mixed_gaussian`) whose covariance and loss kernel over the queries are g's times M at the
    signals' mean variance, its Jacobian Gram (`Stat.gram`) the same at its own (every `Uses` at unit mean diagonal)."""
    from ..use_kernels import Uses
    from ..step_constants import mixed_gaussian
    within, across = sink_moments(law, _values(g, law))

    def carried(u, scale=None):
        scale = float(np.diag(u.within * within).mean()) if scale is None else scale
        return Uses(u.within * within / scale, u.across_matrix * across / scale)
    gu = sc.uses_of(g)
    scale = float(np.diag(gu.within * within).mean())
    uses = carried(gu, scale)
    return replace(mixed_gaussian(sc, to, g, scale * g.rms ** 2), uses=uses, rho=uses.mean, rho_across=uses.across_mean,
                   loss_kernel=None if g.loss_kernel is None else carried(g.loss_kernel, scale),
                   gram=None if g.gram is None else carried(g.gram),
                   share=g.share * mean_cosine(within, np.diag(within), 0.0))


def _require_independent_rows(op, classes: ScoreClasses | None, queries: int, keys: int) -> None:
    """Reject operands the independent rows (`INDEPENDENT_ROWS`) do not cover."""
    if classes is not None and not classes.one_law:
        raise UnsupportedFirstStepError(
            op.kind, op, "its score gradient carries no softmax row moments (no softmax, an elementwise map of the "
                         "scores, or several readers' gradients merged), and the independent rows that replace them "
                         "need its operands' positions at one law: these have zero positions or unequal per-position "
                         "query variances")
    if queries != keys:
        raise UnsupportedFirstStepError(
            op.kind, op, f"independent score rows with {queries} queries and {keys} keys: without softmax row moments "
                         "the score gradient does not record which queries see each key, so the key gradient's per-key "
                         "profile is not derived")


def _normalised(within: np.ndarray) -> np.ndarray:
    """A position covariance over its mean variance (all zero for a zero operand)."""
    mean = np.diag(within).mean()
    return within / mean if mean > 0 else np.zeros_like(within)


def _shares(within: np.ndarray) -> np.ndarray:
    """Each position's variance over the mean (all zero for a zero operand)."""
    return np.diag(_normalised(within))


def _score_classes(query_share: np.ndarray, keys: np.ndarray) -> ScoreClasses | None:
    """The score rows' classes of operands with these query variance shares and normalised key covariance (None: every
    position at one law, independent keys of one variance): a zero key is a constant key (score 0), a zero query a row
    of score RMS 0. The softmax law reads them (`softmax.classified`, which rejects what it has no class for)."""
    key_share = np.diag(keys)
    constant = key_share <= 1e-12
    nonzero = key_share[~constant]
    # the predicted score RMS averages over every (query, key) pair: the score variance at (t, s) is it times
    # query_share_t key_share_s, so a row's Gaussian keys sit at sqrt(query_share_t * the nonzero keys' share) times it
    # (their key-centred part: `softmax.classified`)
    classes = ScoreClasses(np.sqrt(query_share * (nonzero.mean() if nonzero.size else 0.0)), constant, keys)
    return None if classes.one_law and np.allclose(keys, np.eye(len(keys)), rtol=0.0, atol=1e-12) else classes


def _transport_uses(uses, law: RowLaw, scale):
    """Push a query-axis covariance through the attention Jacobian, over the signals' mean source variance ``scale``."""
    from ..use_kernels import Uses
    within = attend_value_covariance(law, uses.within)
    across = attend_between_sequence_covariance(law, uses.across_matrix)
    return Uses(within / scale, across / scale)


def _shared_weight_noise(op, ctx, score_rms, shared_draw: bool) -> bool:
    """Whether the output's per-head factor p^T G p keeps weight noise shared along a growing value axis (a random
    Gram G, `Stat.random_gram`, gates in the caller whatever p). Zero logits at init (the executed ``score_rms``) are
    read first and stay ungated. Heads are independent (a copied q / k / v gates upstream) unless the logits read a
    fixed-size draw (``shared_draw``): then gated unless the logits' init scale (`GraphModel.forward_scale`; none read:
    gated) vanishes; otherwise gated unless it vanishes along each growing value axis. The logits' RMS stands for their
    noise: Theta(1) deterministic logits (ALiBi, positional) gate too, conservatively. A growing key count never
    reaches here: correlated p and v over growing keys are refused earlier. The logits are read through the weights'
    chain (`weights_logits`) without mix's direct-input test: dropout on attention weights is refused earlier."""
    from ..step_constants import vanishes
    probs, values = op.inputs
    grows = [axis for axis, power in total_size(values.dims[len(probs.dims):]).powers if power > 0]
    if not (grows or shared_draw) or not np.any(np.asarray(score_rms) > 0):
        return False
    logits = weights_logits(probs)
    scale = None if logits is None or ctx.forward_scale is None else ctx.forward_scale(logits.name)
    if scale is None:
        return True
    return not vanishes(ctx, scale) if shared_draw else any(scale.get(axis) >= 0 for axis in grows)


def first_step_rows(op, xs, sc, row_energy) -> ScoreRows | None:
    """The `ScoreRows` of a softmax-like op's first step at its scores' classes and the visibility it noted (with its
    sink, if any); ``row_energy``: the claim's row energy of fixed weights."""
    score_rms, mask = sc.ctx.notes[op.output]
    visible = first_step_visibility(op, mask, sc.extent(xs[0]), finite_keys(op, sc.ctx), sc.seq_len)
    classes = xs[0].score_classes
    row_rms, constant = classified(op, classes, score_rms, visible)
    rows = build_score_rows(visible, row_rms, row_energy, constant, mask.sink)
    return None if rows is None else replace(rows, classes=classes)


def score_backward(sc, scores, rows: ScoreRows | None):
    """The weights' gradient -> the gradient formed for ``scores``: its mean square per entry -> the score gradient's
    row-summed mean square (the claim's row energy averaged over the row law, at the values' covariance), carrying
    ``rows``."""
    from ..step_constants import mixed_gaussian

    def backward(gp):
        if rows is None:
            return (replace(mixed_gaussian(sc, scores, gp, 0.0), score_rows=None),)
        valued = replace(rows, values=gp.key_uses)
        return (replace(mixed_gaussian(sc, scores, gp, gp.rms ** 2 * valued.energy), score_rows=valued),)
    return backward


def pairs(direction):
    from dataclasses import replace

    from ..step_constants import StepRule, gaussian_read, wishart_inv_width
    from ..use_kernels import Uses, equicorrelated
    op, xs, sc = direction.op, direction.xs, direction.sc
    f = sc.ctx.factor(op)
    # a score gradient is carried as the row-summed mean square of its entries (`softmax`'s rule gives it that way):
    # dq_c = f Sum_k dS_qk k_kc, so ms(dq) = f^2 ms(k) Sum_k E dS_qk^2, likewise dk (claims.CONTRACT_BACKWARD_KEYS /
    # _QUERIES, independent keys); the position average of the row sums is that of the column sums when queries == keys
    a, b = xs
    queries = sc.extent(a)
    keys = first_step_keys(op, sc, b)
    classes = _score_classes(_shares(sc.uses_of(a).within), _normalised(sc.uses_of(b).within))
    query_independent = Uses(equicorrelated(queries, 0.0), 0.0)
    key_independent = Uses(equicorrelated(keys, 0.0), 0.0)

    # the other operand acts on each operand as a random map, block-diagonal over the free dims (heads): the Jacobian's
    # anisotropy adds the total fan-in, the operand's own size (a head's bottleneck is averaged over the heads)
    sizes = [sc.ctx.numel([l.dim for l in direction.adjoint[i].labels if l.sort == term.FEATURE])
             for i in range(len(xs))]

    def passed(g, i, other, uses, fan_in):
        return gaussian_read(sc, op.inputs[i], replace(
            g, rms=abs(f) * other.rms * g.rms, rho=uses.mean, rho_across=uses.across_mean, uses=uses, mixed=True,
            inv_width=wishart_inv_width(g.inv_width, fan_in), positions=uses.seq, score_rows=None))

    def through_rows(g, i, other, transport, fan_in):
        # a score gradient's rows (`softmax.ScoreRows`) carry its query-row correlations (signals, loss kernel) to an
        # operand's gradient; its mean variance relative to the rows' energy, which g.rms holds, rescales it
        raw = transport(sc.uses_of(g).within)
        scale = float(np.diag(raw).mean())
        if scale <= 0:
            raise UnsupportedFirstStepError(op.kind, op,
                                            "a score gradient with energy carries no covariance to an operand")
        kernel = None if g.loss_kernel is None else Uses(transport(g.loss_kernel.within) / scale, 0.0)
        out = passed(g, i, other, Uses(raw / scale, 0.0), fan_in)
        return replace(out, rms=out.rms * math.sqrt(scale / g.score_rows.energy), loss_kernel=kernel)

    def backward(g):
        rows = g.score_rows
        if rows is None:            # no softmax row moments (linear attention, a soft-capped score, ...)
            if g.rms > 0:           # else dS = 0 (every row sees one key): dq = dk = 0, nothing read
                _require_independent_rows(op, classes, queries, keys)
                sc.state(INDEPENDENT_ROWS)
            return (passed(g, 0, b, query_independent, sizes[0]),
                    replace(passed(g, 1, a, key_independent, sizes[1]), loss_kernel=key_independent))
        # dq_t = f Sum_s dS_ts k_s and dk_s = f Sum_t dS_ts q_t: the rows' second moments (`softmax.ScoreRows`; the key
        # side against the queries' position covariance Q); no between-sequence part
        if rows.visible.shape != (queries, keys):
            raise ValueError(f"score rows' visibility {rows.visible.shape} against ({queries}, {keys}) "
                             "queries and keys")
        if rows.classes is not classes:
            raise UnsupportedFirstStepError(
                op.kind, op, "its score rows were not built on its operands' zero or unequal per-position variances "
                             "(an op between it and the softmax is not position-wise: it drops `Stat.score_classes`)")
        for statement in (rows.stated, *rows.unconfirmed):
            sc.state(statement)
        query = rows.query
        if rows.value_source is not None:
            values, cotangent_across = rows.value_source
            keys_operand = op.inputs[1]
            shared = shared_map_input(keys_operand, values, sc)
            if shared is not None or nearest_map_inputs(keys_operand) & nearest_map_inputs(values):
                if rows.classes is not None and (rows.visible & rows.classes.constant).any():
                    reason = "rows see constant keys"
                elif not rows.uniform:
                    reason = "rows lack uniform sink-free weights"
                elif shared is None or (widths := gaussian_widths(shared, sc)) is None:
                    reason = "keys and values lack distinct Gaussian maps of a Gaussian chain"
                else:
                    if cotangent_across:
                        raise UnsupportedFirstStepError(op.kind, op, "uniform query Gram pairing requires zero "
                                                        "between-sequence cotangent covariance: the term "
                                                        "b tr(J_t) tr(J_u) is not carried between sequences")
                    traces = rows.uniform_query_traces(*covariance_moments(widths))
                    query = lambda weights: weights * traces
                    sc.state(softmax.QUERY_SHARED_INPUT)
                    reason = None
                if reason is not None:
                    detail = f"{op.output.name} drops the shared-input Gram term because {reason}."
                    sc.state(replace(rows.stated, statement=detail))
        q = sc.uses_of(a).within
        return (through_rows(g, 0, b, query, sizes[0]),
                through_rows(g, 1, a, lambda lam: rows.source(lam * q), sizes[1]))
    return StepRule(backward, positions=queries, classes=classes)


def average(direction):
    from ..step_constants import StepRule, mixed_gaussian
    from ..use_kernels import Uses
    op, xs, sc = direction.op, direction.xs, direction.sc
    score_rms, mask = sc.ctx.notes[op.inputs[0]]
    t = sc.extent(xs[0])                                            # the queries
    keys = first_step_keys(op, sc, xs[1])
    visible = first_step_visibility(op, mask, t, keys, sc.seq_len)
    # the rows' classes the softmax read (`softmax.ScoreClasses`); the values' zero positions enter through their
    # covariance; the output's rms and uses follow this key-centred law, `predict` the uncentred score RMS
    score_rms, constant = classified(op, xs[0].score_classes, score_rms, visible)
    law = row_law(visible, score_rms, ATTEND_DEGREE, constant, mask.sink)
    probs, v = op.inputs
    d = sc.ctx.numel([l.dim for l in contractions.summed(direction.adjoint[0]) if l.sort == term.FEATURE])
    ms_v = xs[1].rms ** 2
    value_uses = sc.uses_of(xs[1])
    overlap = attend_overlap(law)
    dead = np.flatnonzero(~(visible & (np.diag(value_uses.within) > 0)).any(axis=1))
    if dead.size:
        raise UnsupportedFirstStepError(op.kind, op, f"query row {dead[0]} sees only zero-value positions: its output "
                                                     "is exactly zero, so its correlations are undefined")
    # a correlation: the positions' unequal powers are dropped (`SCORE_ROWS` reads them at their mean)
    correlation, power = attend_output_correlation(law, value_uses.within)
    out = Uses(correlation, attend_across(law, value_uses.across_matrix, power))
    value_across = float(np.diag(value_uses.across_matrix).mean())

    def backward(g):
        # dv_s = Sum_t p_ts g_t: its covariance is P^T G P on the source axis, and so is that of the loss kernel;
        # dprobs_ts = g_t . v_s has g's correlation over the query rows (times the values' between sequences) and the
        # values' over the keys (`softmax.ScoreRows` reads both)
        if g.loss_kernel is None:
            raise UnsupportedFirstStepError(op.kind, op, "its gradient carries no loss kernel to transport")
        gu = sc.uses_of(g)
        across = gu.across_matrix
        correlated_across = not np.all(np.abs(across) <= ACROSS_COVARIANCE_ROUNDOFF)
        rows = Uses(gu.within, across * value_across)
        # the map V's input per query is its probs row: the keys (per head)
        dprobs = replace(
            mixed_gaussian(sc, probs, g, d * g.rms ** 2 * ms_v, keys * sc.ctx.numel(probs.dims)),
            uses=rows, rho=rows.mean, rho_across=rows.across_mean, share=g.share * overlap,
            key_uses=value_uses.within, key_source=(v, correlated_across))
        raw = attend_value_covariance(law, gu.within)
        scale = float(np.diag(raw).mean())
        if scale <= 0:
            raise UnsupportedFirstStepError(op.kind, op, "a value gradient with no energy carries no covariance")
        between = attend_between_sequence_covariance(law, across)
        values = Uses(raw / scale, between / scale)
        # the values' features are the output's: a mix over positions keeps their profile
        return (dprobs, replace(
            mixed_gaussian(sc, v, g, scale * g.rms ** 2), rho=values.mean, rho_across=values.across_mean,
            uses=values, positions=keys, loss_kernel=_transport_uses(g.loss_kernel, law, scale),
            profile=g.profile))
    noisy = xs[1].random_gram or _shared_weight_noise(op, sc.ctx, score_rms, xs[0].random_gram)
    return StepRule(backward, uses=out, positions=t, rms=xs[1].rms * math.sqrt(power.mean()),
                    gated=True if noisy else None,
                    random_gram=xs[1].random_gram)     # the weights' noise is the gate's, not a Gram's


def members(axis, x, sc):
    from ..primitives.feature_softmax import LOGIT_LAW, member_moments, correlation_map
    from ..step_constants import StepRule, mapped_signal, mapped_uses, sign_mean
    sc.state(LOGIT_LAW)
    n, rms = sc.ctx.size(axis.dim), x.law().rms
    m = member_moments(n, rms)
    z = sc.uses_of(x)

    def backward(g):
        # dx_e = p_e (g_e - <p, g>): given the weights, Gaussian of variance sigma^2 w_e (claim
        # `softmax_backward_second_moment`, w_e its energy per entry) over the logits' law
        if m.energy == 0.0:                                 # one entry: p = 1, so dx = g - g
            return (replace(g, rms=0.0, abs_mean=0.0, kurt=0.0),)
        return (mapped_signal(sc, g, z, correlation_map(n, rms, backward=True), math.sqrt(m.energy / n),
                              sign_mean() * g.rms * m.root / n, 3.0 * n * m.energy_sq / m.energy ** 2),)
    # every weight is positive with mean 1/N (N exchangeable weights summing to 1, claims.BLOCK_SOFTMAX_WEIGHTS)
    return StepRule(backward, abs_mean=1.0 / n, kurt=n * m.sum_p4 / m.sum_p2 ** 2,
                    uses=mapped_uses(z, correlation_map(n, rms)))


def key_rows(d, extra):
    from ..claims import SOFTMAX_BACKWARD_SECOND_MOMENT, SINK_SOFTMAX_BACKWARD_SECOND_MOMENT
    op, xs, sc = d.op, d.xs, d.sc
    classes = xs[0].score_classes
    energy = SOFTMAX_BACKWARD_SECOND_MOMENT.formula
    if extra is not None:
        if not op.param.zero_init:
            raise UnsupportedFirstStepError(op.kind, op, "a drawn sink logit enters every row's normaliser at its own "
                                                        "value per head; the row law reads one sink logit, 0")
        if classes is not None and _correlated(classes.keys):
            raise UnsupportedFirstStepError(op.kind, op, CORRELATED_KEYS)
        sc.state(SINK_ROWS)
        energy = SINK_SOFTMAX_BACKWARD_SECOND_MOMENT.formula
    rows = first_step_rows(op, xs, sc, energy)
    scores = score_backward(sc, op.inputs[0], rows)
    if extra is None:
        return StepRule(scores, classes=classes)

    def backward(g):
        _uncorrelated_values(op, g)
        return scores(g)

    def gradient(g):
        _uncorrelated_values(op, g)
        u = sink_signal(sc, op.output, g, rows.law)
        energy = -sc.batch * float(sink_shrink(rows.law, _values(g, rows.law)).sum())
        mean = population_gradient(sc, g, energy, sc.ctx.multiplier(op))
        return constant_gradient(op, sc, u, xs[0].positions, broadcast_uses(op, xs[0], sc), mean=mean)

    return StepRule(backward, gradient=gradient, classes=classes)
