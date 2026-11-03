"""attend: the attention-weighted sum of values over the key positions (probs broadcast over v's trailing dims)."""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .. import provenance, rules
from ..assumptions import (ALIGNED_HEAD_CHANGE, COEFFICIENT_GRADIENT_INDEPENDENCE, SPREAD_ATTENTION,
                           TRAINED_GAIN_READING, VALUES_GRADIENT_INDEPENDENCE)
from ..capture import averaged
from ..claims import (ATTEND_BACKWARD_PROBS, ATTEND_BACKWARD_VALUES, ATTEND_MEAN_PLUS_NOISE,
                      ATTENTION_AVERAGE_ENERGY, ATTENTION_VALUE_WEIGHT_GRADIENT)
from ..claims.core import gradient_of, read_under
from ..errors import DerivationError
from ..exponents import Mono, mono_max
from ..graph import Graph, Tensor, total_size
from ..lipschitz import OpBound, extent, least, spread
from .base import (RELEASED, ZERO, Accumulation, Averaging, Dependence, Primitive, RegimeRead, Sums,
                   UnsupportedFirstStepError, count_attrs, finite_keys, first_step_keys, rescaled)
from .softmax import RowLaw, classified, first_step_visibility, keys_of, plain_rows, row_law, softmax_of, visible_rows


class Attend(Primitive):
    kind = "attend"
    sums = Sums.DECLARED
    assumes = (SPREAD_ATTENTION,)           # the average over keys at init
    unit_constant = True

    claims = ("ATTEND_MEAN_PLUS_NOISE", "ATTEND_BACKWARD_PROBS", "ATTEND_BACKWARD_VALUES",   # change: claims.MUL_DELTA
              "ATTENTION_VALUE_WEIGHT_GRADIENT", "ATTENTION_AVERAGE_ENERGY")

    builders = ("attend",)

    def stated(self, op, assumptions=None):
        return self.assumes + (() if assumptions is None else rules.value_change_stated(op.attrs["keys"], assumptions))

    def multiplicative_inputs(self, op):
        return ((1, 0),)

    def declared_regime_reads(self, op):
        # covers only scores that are a contraction behind a softmax; other score producers are not read
        softmax = softmax_of(op.inputs[0])
        if softmax is None:
            return ()
        scores = softmax.inputs[0]
        contract = scores.producer
        if contract is None or contract.kind != "contract":
            return ()
        contracted, retained = total_size(contract.attrs["over"]), total_size(scores.dims)
        if not any(power > 0 and retained.get(axis) == 0 for axis, power in contracted.powers):
            return ()       # no ray grows the contracted size while the retained (head) axes stay fixed
        return (RegimeRead(None, "head-specific score part", False, assumes=(ALIGNED_HEAD_CHANGE,),
                           ratio_of=scores, diagnostic=True),)

    def averaging(self, op, i):
        # the claims are about `Ops.causalSoftmaxRow`s: softmax rows over a prefix of the keys, summing to 1
        # (`softmax_of`), i.e. the rows of a softmax's own mask (`softmax.plain_rows`); zero keys keep it
        softmax = softmax_of(op.inputs[0])
        if i != 1 or softmax is None or not plain_rows(softmax.inputs[0]):
            return None
        return Averaging(op.output.name, op.attrs["keys"], op.inputs[0].dims, ATTENTION_VALUE_WEIGHT_GRADIENT,
                         ATTENTION_AVERAGE_ENERGY, "attended_input_correlation", "attention_conditional_law",
                         "probabilities", "keys")

    def copy_backward(self, op, xs, g, p, factor, a, numeric_scales, sym):
        from ..copies import bilinear_centered
        return bilinear_centered(self, op, xs, g, p, factor, a, sym)

    @staticmethod
    def attend(graph: Graph, probs: Tensor, v: Tensor, name: str, keys: Mono | None = None,
               key_count=None) -> Tensor:
        """Attention-weighted sum of values over key positions (``keys`` of them; default: the keys its probabilities
        are spread over (`Primitive.visible_keys` of their softmax), else the graph's ``seq``); probs broadcast over v's
        trailing dims."""
        if v.dims[:len(probs.dims)] != probs.dims:
            raise ValueError(f"attend: probs dims {probs.dims} must prefix value dims {v.dims}")
        return graph._op(Attend.kind, (probs, v), v.dims, name, keys=keys_of(graph, probs, keys, ZERO),
                         **count_attrs(key_count))

    def capture_law(self, op, laws, scales):
        return averaged(laws[1])             # an average of the values over the keys

    def capture_inputs(self, op, laws, scales):
        return (1,)

    # ----- theory --------------------------------------------------------------------------------------------------
    def forward(self, op, xs, p, ctx):
        # At init the weights (scale xs[0]) are spread over the T keys; how much the average shrinks
        # depends on how independent the values (scale xs[1]) are: T^beta effectively independent ones,
        # i.e. a common part of relative size T^-beta/2 (claims.ATTEND_MEAN_PLUS_NOISE); weights meeting the values
        # make it their coherent end, the values' scale (claims.ATTEND_COHERENT_BOUND, `rules.average_coherence`)
        keys = op.attrs["keys"]
        a = ctx.assumptions
        common = -rules._effective_count(keys, rules.average_coherence(op, a, a.value_independence)) / 2
        return rules._prune(ATTEND_MEAN_PLUS_NOISE.exponent(size=keys, weight=xs[0], mean=xs[1] + common,
                                                            noise=xs[1]))

    def delta(self, op, xs, dxs, p, ctx):
        # the probabilities' change and the weights on the values' change (`rules.averaged_product_delta`)
        return rules.averaged_product_delta(xs[0], dxs[:1], xs[1], dxs[1], op.attrs["keys"], ctx.assumptions)

    def backward(self, op, xs, g, p, factor, a):
        probs, v = op.inputs
        # d(probs) sums g * v over v's trailing dims (claims.ATTEND_BACKWARD_PROBS): aligned in training, else
        # independent terms
        summed = v.size - probs.size
        with gradient_of(0):
            read_under(COEFFICIENT_GRADIENT_INDEPENDENCE, over=summed)
            v_common = rules.gradient_common(summed, a)
            d_probs = ATTEND_BACKWARD_PROBS.exponent(grad=g, count=summed, mean=xs[1] + v_common, noise=xs[1])
        # d(v) sums weight * g over the queries attending to it (claims.ATTEND_BACKWARD_VALUES): aligned in
        # training, else a common part of relative size T^-beta/2 (value_independence)
        keys = op.attrs["keys"]
        with gradient_of(1):
            read_under(VALUES_GRADIENT_INDEPENDENCE)    # ungated: its sum is over the queries per key, not represented
            g_common = rules.gradient_common(keys, a, a.value_independence)
            d_values = ATTEND_BACKWARD_VALUES.exponent(weight=xs[0], count=keys, mean=g + g_common, noise=g)
        return [mono_max(d_probs), mono_max(d_values)]

    def hidden_after(self, op, hidden):
        return RELEASED if hidden == ZERO else None     # the weights are summed over the keys: no key axis is left

    def rescaling(self, op):
        return rescaled(op, {0: 1, 1: 1})  # sum_k p_k v_k: bilinear

    def linear_inputs(self, op):
        return (0, 1)  # sum_k p_k v_k: bilinear in the probabilities and values

    def sum_rule(self, op, d):
        """Trained readings: the values weighted over the keys; backward, a value's gradient over the queries (the
        graph's positions, `Graph.seq`) and the weights' gradient over the value dims."""
        probs, v = op.inputs
        out, trained = op.output.name, (TRAINED_GAIN_READING,)
        sums = [Accumulation("values", op.attrs["keys"], d.trained(out) - d.trained(probs.name) - d.trained(v.name),
                             trained)]
        g = d.grad.get(out)
        if g is not None and d.grad.get(v.name) is not None:
            sums.append(Accumulation("value gradient", d.graph.seq, d.grad[v.name] - d.trained(probs.name) - g,
                                     trained))
        if g is not None and d.grad.get(probs.name) is not None:
            sums.append(Accumulation("probability gradient", v.size - probs.size,
                                     d.grad[probs.name] - g - d.trained(v.name), trained))
        return tuple(sums)

    def carried(self, op):
        return op.inputs[1:]                # mixes the values' coordinates over positions

    def dependence(self, op):
        # claims.ATTEND_MEAN_PLUS_NOISE: the weights fixed given the values (and, over a fixed count, the input they
        # share), averaged over the keys
        keys = op.attrs["keys"]
        return Dependence(((0, 1),), averaged=keys, given_input=not provenance.count_grows(keys))

    # ----- structural zeros: d probs = g . v, d v = p^T g; P is never zero -----------------------------------------
    def forward_zero(self, op, z, pz):
        return z[1]

    def backward_zero(self, op, z, pz):
        return [z[1], False], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return (d[0] and not z1[1]) or d[1]                     # dP v1 + P0 dv

    def init_parity(self, op, xs, sweep):
        return provenance.par_mul(xs[0], xs[1])

    def lipschitz(self, op, xs, weight, ctx):
        # per query and head h, ||sum_k p_kh u_kh|| <= ||p_.h||_1 max_k ||u_kh|| (u: a value or its change), and
        # sum_h max_k ||u_kh||^2 <= s^2 N max_k RMS(u_k)^2 over the N features, s^2 = H at worst or the spread premise:
        # RMS at most s ||p|| RMS(u); entrywise at most ||p|| max |u|. dout = dp v + p' dv
        p, v = xs
        s = extent(ctx, op.inputs[0].dims) ** 0.5
        if self.spread_heads(op):
            s = least(s, spread(op))
        mass, values = p.size_in("keys_l1"), least(s * v.size_in("rms"), v.size_in("max"))
        return OpBound(("keys_l1", "rms"), (values, s * mass), mass * values, also={"max": mass * v.size_in("max")})

    def spread_heads(self, op):
        return {1: op.inputs[0].dims} if op.inputs[0].dims else {}      # a value's features per probability (head)

    def constants(self, op, step):
        import torch
        p, v = _factors(step)
        return torch.where((p & v).any(2), float("nan"), 0.0).to(torch.float64)

    def demand(self, op, step, out):
        # out = sum over keys of p v: a weight is read where its value is not an exact zero and v.v. (a masked key's
        # weight is exactly zero)
        from .dependence import summed_product
        dp, dv = summed_product(out, *_factors(step), (2,))
        return [dp.reshape(step.shapes[0]), dv.squeeze(1)], None

    def run(self, op, xs, w, ctx):
        return attend(*xs)

    def predict(self, op, xs, ctx):
        score_rms, mask = ctx.notes[op.inputs[0]]
        return attend_out(ctx.seq_len, finite_keys(op, ctx), score_rms, xs[1][0], xs[1][1], mask)

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        from dataclasses import replace

        from ..step_constants import StepRule, mixed_gaussian
        from ..use_kernels import Uses
        score_rms, mask = sc.ctx.notes[op.inputs[0]]
        t = sc.extent(xs[0])                                            # the queries
        keys = first_step_keys(op, sc, xs[1])
        visible = first_step_visibility(op, mask, t, keys, sc.seq_len)
        # the rows' classes the softmax read (`softmax.ScoreClasses`); the values' zero positions enter through their
        # covariance; the output's rms and uses follow this key-centred law, `predict` the uncentred score RMS
        score_rms, constant = classified(op, xs[0].score_classes, score_rms, visible)
        law = row_law(visible, score_rms, ATTEND_DEGREE, constant)
        probs, v = op.inputs
        d = sc.ctx.numel(v.dims[len(probs.dims):])                   # the value dims dp sums over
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
            rows = Uses(gu.within, gu.across_matrix * value_across)
            # the map V's input per query is its probs row: the keys (per head)
            dprobs = replace(
                mixed_gaussian(g, d * g.rms ** 2 * ms_v, keys * sc.ctx.numel(probs.dims)),
                uses=rows, rho=rows.mean, rho_across=rows.across_mean, share=g.share * overlap, key_uses=value_uses.within)
            raw = attend_value_covariance(law, gu.within)
            scale = float(np.diag(raw).mean())
            if scale <= 0:
                raise UnsupportedFirstStepError(op.kind, op, "a value gradient with no energy carries no covariance")
            between = attend_between_sequence_covariance(law, gu.across_matrix)
            values = Uses(raw / scale, between / scale)
            return (dprobs, replace(
                mixed_gaussian(g, scale * g.rms ** 2), rho=values.mean, rho_across=values.across_mean, uses=values,
                positions=keys, loss_kernel=_transport_uses(g.loss_kernel, law, scale)))
        return StepRule(backward, uses=out, positions=t, rms=xs[1].rms * math.sqrt(power.mean()))

    def limit(self, op, model, xs, layer, name):
        return model.tape.bilinear(model.fn(op), xs[0], xs[1], model.act_axes(op.output), name=name)


def _factors(step):
    """The nonzero masks of the weights and values laid out as `attend` multiplies them."""
    p, v = step.nonzero(0), step.nonzero(1)
    return p.reshape(*p.shape, *[1] * (v.dim() - (p.dim() - 1))), v.unsqueeze(1)


def attend(p, v):
    """Weighted sum of values over key positions."""
    extra = v.dim() - (p.dim() - 1)
    p = p.reshape(*p.shape, *([1] * extra))
    return (p * v.unsqueeze(1)).sum(2)


ATTEND_DEGREE = 2       # the most weights of one row the attend's moments read (E p_i p_j)


def weight_moments(visible: np.ndarray, score_rms, sink: float | None = None,
                   constant: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(S_t, M_tu, R_tu) under the row law (`softmax.row_law`) of each query row's ``visible`` keys (a sink slot of logit
    ``sink``, ``constant`` keys): M_tu = E[p_t . p_u] (independent rows for t != u), S_t = M_tt = E Sum_k p_tk^2, and
    the row masses' R_tu = E[m_t m_u], m_t = Sum_k p_tk (1 without a sink; below it, and 0 on a keyless row, with one)."""
    return _moments(row_law(visible, score_rms, ATTEND_DEGREE, constant, sink))


def _moments(law: RowLaw) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    overlap = law.pairs("a", "a", [], "tu")
    # without a sink a row's mass is exactly 1: softmax rows sum to 1 and `visible_rows` raises on a keyless row
    mass = np.ones_like(overlap) if law.sink is None else law.pairs("a", "b", [], "tu")
    return np.diag(overlap).copy(), overlap, mass


@lru_cache(maxsize=None)
def attend_moments(queries: int, keys: int, score_rms: float, mask) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`weight_moments` under ``mask`` (a `keymask.Visibility`) at an extent."""
    return weight_moments(visible_rows(mask, queries, keys), score_rms, mask.sink)


# The first-step transports below read one `RowLaw` (`softmax.row_law` at `ATTEND_DEGREE`) of the attend's rows.

def attend_output_correlation(law: RowLaw, value_cov):
    """(correlation, variance) over the queries of Sum_s p_ts v_s for values with position covariance ``value_cov``."""
    cov = law.pairs("a", "b", [(np.asarray(value_cov), "ab")], "tu")
    power = np.diag(cov)
    corr = cov / np.sqrt(np.outer(power, power))
    if np.abs(corr).max() > 1 + 1e-9:
        raise ValueError(f"attend_output_correlation: value_cov is not a covariance (output correlation "
                         f"{np.abs(corr).max()})")
    return np.clip(corr, -1.0, 1.0), power      # a correlation (Cauchy-Schwarz): rounding may give 1 + 1 ulp


def attend_value_covariance(law: RowLaw, query_corr):
    """Covariance on the source keys of Sum_t p_ts g_t for query signals g with correlation ``query_corr``: independent rows'
    mean weights carry the cross-row terms, a row's own second moments its variance; a key no row sees has none."""
    return law.pairs("a", "b", [(np.asarray(query_corr), "tu")], "ab")


def attend_between_sequence_covariance(law: RowLaw, query_corr):
    """Covariance on source positions for two sequences, whose independently drawn weights have their row means."""
    return law.expect((("t", "a"), ("u", "b")), [(np.asarray(query_corr), "tu")], "ab")


def _transport_uses(uses, law: RowLaw, scale):
    """Push a query-axis covariance through the attention Jacobian, over the signals' mean source variance ``scale``."""
    from ..use_kernels import Uses
    within = attend_value_covariance(law, uses.within)
    across = attend_between_sequence_covariance(law, uses.across_matrix)
    return Uses(within / scale, across / scale)


def _mean_cosine(cov: np.ndarray, power: np.ndarray, single: float) -> float:
    """The rows' mean off-diagonal covariance over their mean power, as consumers read it (exact for equal live powers):
    the mean cosine over distinct rows of nonzero power (a zero row has no direction and no covariance) times
    (L - 1) / (T - 1) for L such rows of T; ``single`` for one row."""
    live = np.flatnonzero(power > 0)
    if not live.size:
        raise DerivationError("every query row's output is exactly zero: its correlation is undefined")
    if len(power) == 1:
        return single
    cos = cov[np.ix_(live, live)] / np.sqrt(np.outer(power[live], power[live]))
    return float((cos.sum() - np.trace(cos)) / (len(live) * (len(power) - 1)))


def attend_overlap(law: RowLaw) -> float:
    overlap = law.pairs("a", "a", [], "tu")
    return _mean_cosine(overlap, np.diag(overlap), 0.0)


def attend_out(queries, keys, score_rms, value_rms, value_rho, mask):
    # values with a common part of share value_rho: a row's output is its own weights' noise plus the common part times
    # its row mass (below 1 with a sink)
    energy, overlap, mass = attend_moments(queries, keys, round(score_rms, 3), mask)
    power = (1 - value_rho) * energy + value_rho * np.diag(mass)
    return value_rms * math.sqrt(float(power.mean())), _mean_cosine((1 - value_rho) * overlap + value_rho * mass,
                                                                     power, 1.0)


def attend_across(law: RowLaw, value_across, power):
    """Mean correlation of the outputs of two sequences (independently drawn weights, at their row means) for values with
    between-sequence covariance ``value_across`` and outputs of variance ``power``."""
    cov = law.expect((("t", "a"), ("u", "b")), [(np.asarray(value_across), "ab")], "tu")
    return float((cov / np.sqrt(np.outer(power, power))).mean())
