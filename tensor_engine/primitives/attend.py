"""attend: the attention-weighted sum of values over the key positions (probs broadcast over v's trailing dims)."""
from __future__ import annotations

import math
from dataclasses import replace
from functools import lru_cache

import numpy as np

from .. import provenance, rulelang, rules
from ..assumptions import (ALIGNED_HEAD_CHANGE, COEFFICIENT_GRADIENT_INDEPENDENCE, GAUSSIAN_SCORE_MOMENT_REGIME,
                           PRODUCT_CHANGE_MOMENTS,
                           SCORE_REMAINDER, SPREAD_ATTENTION, TRAINED_GAIN_READING, HEAD_AVERAGED_SCORES,
                           VALUES_GRADIENT_INDEPENDENCE)
from ..capture import averaged
from ..claims import ATTENTION_AVERAGE_ENERGY, ATTENTION_VALUE_WEIGHT_GRADIENT
from ..errors import DerivationError, KernelRefused
from ..exponents import Mono
from ..graph import Graph, Tensor, total_size
from ..lipschitz import OpBound, extent, least, spread
from ..overlap import Carry, Role
from ..rulelang import (COHERENT_AVERAGE, DX, G, X, Absent, Change, If, Input, Prune, Str, Sub, Sum, Under, Var,
                        Scale, averaged_product_delta, claim, common_part, semantics, trained_common)
from . import softmax
from .base import (MAPS, RELEASED, ZERO, Accumulation, Averaging, Dependence, Primitive, RegimeRead, Sums,
                   UnsupportedFirstStepError, count_attrs, finite_keys, first_step_keys, pairwise_contractions,
                   rescaled, same_axes, weights_logits)
from .softmax import (RowLaw, classified, first_step_visibility, pairs_of, plain_rows, row_law, softmax_of,
                      visible_rows)


def _grows_apart(grows, fixed) -> bool:
    """Some axis grows the size ``grows`` while ``fixed`` stays fixed along it. Sizes only: a factor between the
    contraction and the softmax (a scale, a per-head gain, a softcap) has entries on one scale exponent; their spread
    across heads is what `HEAD_AVERAGED_SCORES` assumes."""
    return any(power > 0 and fixed.get(axis) == 0 for axis, power in grows.powers)


SUMMED = Sub(Var("output_size"), Var("input_size"))     # the output has the values' dims: those the probabilities lack
VALUES_COMMON = common_part(softmax.VISIBLE, Str("value_independence"))     # the values' common part over the keys
OVERLAP_COMMON = Scale("EQUICORRELATED_SUM", "effective", Var("across_effective_count"), term=0)


class Attend(Primitive):
    kind = "attend"
    first_step_profile = MAPS  # `Stat.profile`: the values keep it, the probs sum it
    carries_copies = True                   # the key weights are shared by every slice of the value axes
    sums = Sums.DECLARED
    assumes = (SPREAD_ATTENTION, PRODUCT_CHANGE_MOMENTS)    # keys averaged at init; the change (claims.MUL_DELTA)
    unit_constant = True

    def axis_links(self, op):
        links = same_axes(op, [1])                       # the output has v's dims; probs prefix them
        for k in range(len(op.inputs[0].dims)):
            links[k].append(("in", 0, k))
        return links

    builders = ("attend",)

    def own_stated(self, op, assumptions=None):
        sizes = self._score_sizes(op)
        # a retained (head) axis grows at a fixed contracted size; the statement is needed if any contraction behind
        # the scores needs it
        heads = sizes is not None and any(_grows_apart(sizes[2], contracted) for contracted in sizes[1])
        values = () if assumptions is None else rules.value_change_stated(op.attrs["keys"], assumptions)
        # the overlap read's claim regime (claims.ATTENTION_SCORE_SCALE_MOMENT)
        overlap = assumptions is not None and op.output.name in dict(assumptions.across_overlaps or ())
        return (self.assumes + ((HEAD_AVERAGED_SCORES,) if heads else ()) + values
                + ((SCORE_REMAINDER, GAUSSIAN_SCORE_MOMENT_REGIME) if overlap else ()))

    def multiplicative_inputs(self, op):
        return ((1, 0),)

    def overlap_carry(self, op, i):
        return Carry((Role.WEIGHTS, Role.VALUES)[i])

    @staticmethod
    def _score_sizes(op):
        """(scores, contracted sizes, retained size) when the scores are contractions behind a softmax, else None."""
        softmax = softmax_of(op.inputs[0])
        if softmax is None:
            return None
        scores = softmax.inputs[0]
        contractions = pairwise_contractions(scores)
        if not contractions:
            return None
        return scores, [total_size(c.attrs["over"]) for c in contractions], total_size(scores.dims)

    def declared_regime_reads(self, op):
        # covers only scores that are contractions behind a softmax; other score producers are not read
        sizes = self._score_sizes(op)
        if sizes is None:
            return ()
        scores, contracted, retained = sizes
        # the statement is needed if any contraction behind the scores needs it
        if not any(_grows_apart(c, retained) for c in contracted):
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

    # ----- theory --------------------------------------------------------------------------------------------------
    rule_set = rulelang.RuleSet(
        "attend",
        # At init the weights (scale xs[0]) are spread over the T keys; how much the average shrinks
        # depends on how independent the values (scale xs[1]) are: T^beta effectively independent ones,
        # i.e. a common part of relative size T^-beta/2 (claims.ATTEND_MEAN_PLUS_NOISE); weights meeting the values
        # make it their coherent end, the values' scale (claims.ATTEND_COHERENT_BOUND, `rules.average_coherence`), or,
        # across one input's derived overlap, that part or sd(logits) P^1/2 (claims.attention_score_scale_moment)
        forward=Prune(claim("ATTEND_MEAN_PLUS_NOISE", size=softmax.VISIBLE, weight=X, noise=Input(1), mean=Sum(
            Input(1), If(COHERENT_AVERAGE, If(Absent(Var("across_overlap")), common_part(softmax.VISIBLE, "aligned"),
                                              claim("ATTENTION_SCORE_SCALE_MOMENT", common=OVERLAP_COMMON,
                                                    logits=Input(2), overlap=Var("across_overlap"))),
                         VALUES_COMMON)))),
        # the probabilities' change and the weights on the values' change (`averaged_product_delta`)
        delta=averaged_product_delta(X, DX, Input(1), Change(1), softmax.VISIBLE),
        backward=(
            # d(probs) sums g * v over v's trailing dims (claims.ATTEND_BACKWARD_PROBS): aligned in training, else
            # independent terms
            Under((COEFFICIENT_GRADIENT_INDEPENDENCE,),
                  claim("ATTEND_BACKWARD_PROBS", grad=G, count=SUMMED, noise=Input(1),
                        mean=Sum(Input(1), common_part(SUMMED, Str("gradient_coherence")))), SUMMED),
            # d(v) sums weight * g over the queries attending to it (claims.ATTEND_BACKWARD_VALUES): aligned in
            # training, else a common part of relative size T^-beta/2 (value_independence)
            Under((VALUES_GRADIENT_INDEPENDENCE,),
                  claim("ATTEND_BACKWARD_VALUES", weight=X, count=softmax.ATTENDING, noise=G,
                        mean=Sum(G, trained_common(softmax.ATTENDING, Str("value_independence")))),
                  softmax.ATTENDING)),
        reads_logits=True)
    # the averaging's claims (`averaging`)
    claims = rule_set.claims() + ("ATTENTION_VALUE_WEIGHT_GRADIENT", "ATTENTION_AVERAGE_ENERGY")

    def hidden_after(self, op, hidden):
        return RELEASED if hidden == ZERO else None     # the weights are summed over the keys: no key axis is left

    def rescaling(self, op):
        return rescaled(op, {0: 1, 1: 1})  # sum_k p_k v_k: bilinear

    def linear_inputs(self, op):
        return (0, 1)  # sum_k p_k v_k: bilinear in the probabilities and values

    def sum_rule(self, op, d):
        """Trained readings: the values weighted over the keys each query sees; backward, a value's gradient over the
        queries that see it and the weights' gradient over the value dims."""
        probs, v = op.inputs
        out, trained = op.output.name, (TRAINED_GAIN_READING,)
        sums = [Accumulation("values", semantics.quantity(softmax.VISIBLE, op),
                             d.trained(out) - d.trained(probs.name) - d.trained(v.name), trained)]
        g = d.grad.get(out)
        if g is not None and d.grad.get(v.name) is not None:
            sums.append(Accumulation("value gradient", semantics.quantity(softmax.ATTENDING, op),
                                     d.grad[v.name] - d.trained(probs.name) - g, trained))
        if g is not None and d.grad.get(probs.name) is not None:
            sums.append(Accumulation("probability gradient", v.size - probs.size,
                                     d.grad[probs.name] - g - d.trained(v.name), trained))
        return tuple(sums)

    def carried(self, op):
        return op.inputs[1:]                # mixes the values' coordinates over positions

    def dependence(self, op):
        # claims.ATTEND_MEAN_PLUS_NOISE: the weights fixed given the values (and, over a fixed count, the input they
        # share), averaged over the keys. Weights and values of one input meet across the keys through its Gram:
        # o = mean(v) + Cov_s(z_s, v_s) + ..., read coherent, attained at Theta(1) scores (findings 2026-11-08); weights
        # of no derived logits are read at their own scale
        keys = op.attrs["keys"]
        return Dependence(((0, 1),), averaged=keys, given_input=not provenance.count_grows(keys), across=((0, 1),),
                          logits=weights_logits(op.inputs[0]) or op.inputs[0], across_moment=True)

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
        from ..step_constants import StepRule, mixed_gaussian
        from ..use_kernels import Uses
        score_rms, mask = sc.ctx.notes[op.inputs[0]]
        t = sc.extent(xs[0])                                            # the queries
        keys = first_step_keys(op, sc, xs[1])
        visible = first_step_visibility(op, mask, t, keys, sc.seq_len)
        # the rows' classes the softmax read (`softmax.ScoreClasses`); the values' zero positions enter through their
        # covariance; the output's rms and uses follow this key-centred law, `predict` the uncentred score RMS
        score_rms, constant = classified(op, xs[0].score_classes, score_rms, visible)
        law = row_law(visible, score_rms, ATTEND_DEGREE, constant, mask.sink)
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
                mixed_gaussian(sc, probs, g, d * g.rms ** 2 * ms_v, keys * sc.ctx.numel(probs.dims)),
                uses=rows, rho=rows.mean, rho_across=rows.across_mean, share=g.share * overlap, key_uses=value_uses.within)
            raw = attend_value_covariance(law, gu.within)
            scale = float(np.diag(raw).mean())
            if scale <= 0:
                raise UnsupportedFirstStepError(op.kind, op, "a value gradient with no energy carries no covariance")
            between = attend_between_sequence_covariance(law, gu.across_matrix)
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

    def limit(self, op, model, xs, layer, name):
        return model.tape.bilinear(model.fn(op), xs[0], xs[1], model.act_axes(op.output), name=name)

    def value_number(self, op, numbering, xs, layer):
        """sum_u A(t, u) v(u) over the visible keys: each weight times its key's row."""
        from ..tp.atoms import Undecided, combine, rows_of
        p, v = xs
        if p.ndim != 3 or op.attrs["keys"] != op.attrs["queries"] or "position_count" in op.attrs:
            raise Undecided(f"attend {op.output.name}: values off the plain self-attention layout")
        v = rows_of(v, op.output.name)
        out = np.empty(v.shape, dtype=object)
        for i, t in np.ndindex(v.shape):
            out[i, t] = combine(*((1, numbering.product(p[i, t, u], v[i, u], ("scalar",)))
                                  for u in range(v.shape[1]) if p[i, t, u] is not None))
        return out

    def kernel(self, op, model, xs, layer, name):
        """sum_u A(t, u) v(u): with A deterministic a fixed linear map over positions of v's law (a Gaussian v's joint
        law over positions A Sigma_v A^T)."""
        p, v = xs
        pairs = _kernel_pairs(op, model, p, name)
        return model.reduce(model.onto(p, pairs) * model.paired(v, pairs, "K"), model.axes(op.output)).merged()

    def kernel_backward(self, op, model, xs, g, layer):
        """A^T g into v; sum_d g(t, d) v(u, d) into A: its LLN part, else (zero) a placeholder (`Recursion.underived`)
        at the order of what leads instead (`Recursion.fluctuation`): the sum's finite-width mean correction is of the
        CLT order and not derived."""
        p, v = xs
        pairs = _kernel_pairs(op, model, p, f"{op.output.name}@{layer}")
        gp = model.paired(g, pairs, "P")

        def weights():
            x = gp * model.paired(v, pairs, "K")
            ga = model.lln(x, p.axes)
            if ga is not None:
                return ga
            order = model.fluctuation(g, v)
            return model.underived(p.axes, order, (
                f"attend {op.output.name}@{layer}: its weights' gradient sum_d g v' has a zero LLN part, so what leads "
                f"(order r^{order}: its CLT fluctuation, the sum's finite-width mean correction of that order, or the "
                "LLN term of parts of g and v their laws do not carry) is not derived"))
        return model.slots(weights, lambda: model.reduce(model.onto(p, pairs) * gp, ("B", "K", *pairs[3:]))
                           .renamed("K", "P").merged())


def _kernel_pairs(op, model, p, name: str) -> tuple:
    """The (query, key) pair axes of the values; refused for random weights or off the plain layout."""
    v = op.inputs[1]
    if p.grow is not None or not p.constant_terms or p.axes != ("B", "P", "K", *op.inputs[0].dims):
        raise KernelRefused(f"attend {name}: weights not deterministic over (query, key) positions: no kernel map")
    if model.axes(v) != ("B", "P", *v.dims) or op.attrs["keys"] != op.attrs["queries"] or "position_count" in op.attrs:
        raise KernelRefused(f"attend {name}: values off the plain self-attention layout: no kernel map")
    return ("B", "P", "K", *v.dims)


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


def attend_out(queries, keys, score_rms, value_rms, value_rho, mask):
    # values with a common part of share value_rho: a row's output is its own weights' noise plus the common part times
    # its row mass (below 1 with a sink)
    energy, overlap, mass = attend_moments(queries, keys, round(score_rms, 3), mask)
    power = (1 - value_rho) * energy + value_rho * np.diag(mass)
    return value_rms * math.sqrt(float(power.mean())), mean_cosine((1 - value_rho) * overlap + value_rho * mass,
                                                                     power, 1.0)


def attend_across(law: RowLaw, value_across, power):
    """Mean correlation of the outputs of two sequences (independently drawn weights, at their row means) for values with
    between-sequence covariance ``value_across`` and outputs of variance ``power``."""
    cov = law.expect((("t", "a"), ("u", "b")), [(np.asarray(value_across), "ab")], "tu")
    return float((cov / np.sqrt(np.outer(power, power))).mean())
