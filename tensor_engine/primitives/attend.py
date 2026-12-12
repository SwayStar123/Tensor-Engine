"""attend: the attention-weighted sum of values over the key positions (probs broadcast over v's trailing dims)."""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .. import provenance
from ..assumptions import ALIGNED_HEAD_CHANGE
from ..defn import key_sum, rules as exponents
from ..defn.key_sum import grows_apart, score_sizes
from ..capture import averaged
from ..claims import ATTENTION_AVERAGE_ENERGY, ATTENTION_VALUE_WEIGHT_GRADIENT
from ..errors import DerivationError
from ..exponents import Mono
from ..graph import Graph, Tensor
from ..lipschitz import OpBound, extent, least, spread
from ..overlap import Carry, Role
from ..defn import term
from .base import (MAPS, ZERO, Averaging, Dependence, Primitive, RegimeRead,
                   count_attrs, rescaled, weights_logits)
from .softmax import (RowLaw, pairs_of, plain_rows, row_law, softmax_of,
                      visible_rows)


def _expression(key, query, heads, tail):
    values = heads + tail
    return term.ein((term.B, query, *values), term.Input((term.B, query, key, *heads), 0),
                    term.Input((term.B, key, *values), 1), name="values")


ACROSS_COVARIANCE_ROUNDOFF = 8 * np.finfo(float).eps  # covariances are normalized to unit average variance


class Attend(Primitive):
    kind = "attend"
    sums_operands = False
    first_step_profile = MAPS  # `Stat.profile`: the values keep it, the probs sum it
    carries_copies = True                   # the key weights are shared by every slice of the value axes
    rule_set, assumes, own_stated = exponents.declare(kind, exponents.summary(key_sum.key_sum, 2))
    unit_constant = True

    def defn(self, op):
        """sum over the keys a query's row shows of its weight times the value there (probs broadcast over the values'
        trailing dims)."""
        probs, v = op.inputs
        key = term.Label("k", term.KEY, count=op.attrs["keys"])
        query = term.position(op.attrs["queries"])
        values = term.features(v.dims)
        split = len(probs.dims)
        out = _expression(key, query, values[:split], values[split:])
        return term.Defn(out, lambda xs, w, ctx: attend(*xs))

    builders = ("attend",)


    def overlap_carry(self, op, i):
        return Carry((Role.WEIGHTS, Role.VALUES)[i])

    def declared_regime_reads(self, op):
        # covers only scores that are contractions behind a softmax; other score producers are not read
        sizes = score_sizes(op)
        if sizes is None:
            return ()
        scores, contracted, retained = sizes
        # the statement is needed if any contraction behind the scores needs it
        if not any(grows_apart(c, retained) for c in contracted):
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

    @staticmethod
    def attend(graph: Graph, probs: Tensor, v: Tensor, name: str, keys: Mono | None = None,
               queries: Mono | None = None, key_count=None) -> Tensor:
        """Attention-weighted sum of values over key positions (``keys`` of them per query, ``queries`` per key;
        default: those of its weights, `softmax.pairs_of`, else the graph's ``seq``); probs broadcast over v's
        trailing dims."""
        if v.dims[:len(probs.dims)] != probs.dims:
            raise ValueError(f"attend: probs dims {probs.dims} must prefix value dims {v.dims}")
        shown = pairs_of(graph, probs, keys, queries, ZERO)
        return graph._op(Attend.kind, (probs, v), v.dims, name, keys=shown.keys, queries=shown.queries,
                         **count_attrs(key_count))

    def capture_law(self, op, laws, scales):
        return averaged(laws[1])             # an average of the values over the keys

    def capture_inputs(self, op, laws, scales):
        return (1,)

    # the averaging's claims (`averaging`)
    claims = rule_set.claims() + ("ATTENTION_VALUE_WEIGHT_GRADIENT", "ATTENTION_AVERAGE_ENERGY")

    def rescaling(self, op):
        return rescaled(op, {0: 1, 1: 1})  # sum_k p_k v_k: bilinear

    def carried(self, op):
        return op.inputs[1:]                # mixes the values' coordinates over positions

    def dependence(self, op):
        # claims.ATTEND_MEAN_PLUS_NOISE: the weights fixed given the values (and, over a fixed count, the input they
        # share), averaged over the keys. Weights and values of one input meet across the keys through its Gram:
        # o = mean(v) + Cov_s(z_s, v_s) + ..., read coherent, attained at Theta(1) scores (findings 2026-11-08); weights
        # of no derived logits are read at their own scale
        keys = op.attrs["keys"]
        return Dependence(((0, 1),), averaged=keys, given_input=not provenance.count_grows(keys), across=((0, 1),),
                          logits=weights_logits(op.inputs[0]) or op.inputs[0], across_moment=True, means=(1,))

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
        # a term is an exact zero where a factor is, the other finite (0 * inf is NaN)
        p, v = _factors(step)
        reached = (p != 0) & (v != 0) | p.isinf() | v.isinf()
        return torch.where(reached.any(2), float("nan"), 0.0).to(torch.float64)

    def limit(self, op, model, xs, layer, name):
        return model.tape.bilinear(model.fn(op), xs[0], xs[1], model.act_axes(op.output), name=name)


def _factors(step):
    """The weights' and values' known entries (NaN: not known) laid out as `attend` multiplies them."""
    p, v = step.constants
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


def mean_cosine(cov: np.ndarray, power: np.ndarray, single: float) -> float:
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
    return mean_cosine(overlap, np.diag(overlap), 0.0)


def query_gram(queries, keys, score_rms, value_rho, mask):
    """Output Gram per unit input power: overlap on the independent part, mass on the common part."""
    _, overlap, mass = attend_moments(queries, keys, score_rms, mask)
    return (1 - value_rho) * overlap + value_rho * mass


def output_moments(value_rms, cov):
    power = np.diag(cov)
    return value_rms * math.sqrt(float(power.mean())), mean_cosine(cov, power, 1.0)


def attend_out(queries, keys, score_rms, value_rms, value_rho, mask):
    return output_moments(value_rms, query_gram(queries, keys, score_rms, value_rho, mask))


def attend_across(law: RowLaw, value_across, power):
    """Mean correlation of the outputs of two sequences (independently drawn weights, at their row means) for values with
    between-sequence covariance ``value_across`` and outputs of variance ``power``."""
    cov = law.expect((("t", "a"), ("u", "b")), [(np.asarray(value_across), "ab")], "tu")
    return float((cov / np.sqrt(np.outer(power, power))).mean())
