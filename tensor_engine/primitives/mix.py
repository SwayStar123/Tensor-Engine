"""mix: a data-dependent weighted sum over one dim, y[..., *targets, *rest] = scale * sum_i w[..., i, *targets] x[..., i, *rest].

The weights are an activation with the summed dims (one weight per position and term), optionally followed by target
dims (one weighted sum per target: y_k = sum_i w_ik x_i, e.g. mixing n streams into n streams); the values carry the
summed dims followed by the rest. Uses: reading a multi-stream residual (mHC's A X, the output head's collapse of the
streams), a head sum with learned per-position weights (the lightning indexer's I = sum_h w_h ReLU(q_h . k)), any
gated mixture of a fixed number of candidate vectors. With ``keys`` the values are per (query, key) pair of positions
(e.g. attention scores) while the weights are per query position: the executor broadcasts each weight over the keys,
and the weights' gradient also sums over them.

Theory: a sum of n = size(over) terms of scale weight + x. For a fixed n non-negative cross moments of the terms pin it
within the constant [1, n]. A growing sum is coherent at init (a law-of-large-numbers sum) when the weights and the
values share a random source, else orthogonal terms (CLT), decided by the provenance analysis as for a contraction
(`provenance`, `Assumptions.init_coherent`).
Changes of the weights or values are aligned with what they mix in training (activation_alignment); the weights'
gradient sums g x over the values' other coordinates (CLT at init, aligned in training), the values' gradient is
scale w g.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from .. import lineage, provenance, rulelang, rules
from ..along import Along, cancelled, fluctuation, of_second
from ..errors import DerivationError, FirstStepRefused
from ..assumptions import RATIO_READING
from ..assumptions import (COEFFICIENT_GRADIENT_INDEPENDENCE, PRODUCT_CHANGE_MOMENTS, UNCORRELATED_TERMS,
                           VALUES_GRADIENT_INDEPENDENCE, Check, Coherence, Stated, Unverifiable)
from ..capture import averaged
from ..claims import COEFFICIENT_GRADIENT
from ..exponents import ONE, Mono, mono_max
from ..graph import Dim, Graph, Tensor, as_dims
from ..lipschitz import OpBound, extent, factor, feature_axes, least
from ..rulelang import (COHERENT_SIZE, DX, G, INIT_COHERENT, K, NOTHING, X, Absent, Attr, Cat, Change,
                        DeviatingAlong, Deviation, FixedSums, Flag, If, Input, Item, Let, OnCopies, Ref, Str, Sub, Sum,
                        SumGains, Under, Var, activation_gain, aligned_gain, claim, common_part, present, semantics,
                        str_eq)
from ..rulelang.vocabulary import fixes_sums
from .base import (ALL, POSITION_WISE, SCALE, Dependence, OwnGains, PositionMap, Primitive, Sums,
                   UnsupportedFirstStepError, attr_axes, backward_sum, derived_factor, gradient_formed, grown_attr_axes,
                   passes, product_sum, rescaled, weights_logits)

ORTHOGONAL_TERMS_BEYOND_SAMPLE = Stated(
    "orthogonal mixed terms beyond the sample",
    "the rows and inputs the init check does not sample keep a weighted sum's terms pairwise orthogonal at init",
    unverifiable=Unverifiable.UNSAMPLED)
ORTHOGONAL_TERMS = Stated(
    "orthogonal mixed terms",
    "a weighted sum over a growing dim read as not coherent at init (the weights' and values' product odd under some "
    "random source) takes its terms w_i x_i pairwise orthogonal (E[w_i x_i w_j x_j] = 0 for i != j, "
    "claims.WEIGHTED_SUM_ORTHOGONAL), as a contraction takes its coordinates; the parity analysis shows only "
    "E[w_i x_i] = 0, and terms built from rows of one random matrix are orthogonal, others need not be. Checked at "
    "init at the base build on the sampled rows: the terms' correlations across independent seeds have mean 0 pair by "
    "pair, or hold by a row-flip symmetry of the init law (`premise_checks.uncorrelated_terms`); " + RATIO_READING,
    check=UNCORRELATED_TERMS, remainder=ORTHOGONAL_TERMS_BEYOND_SAMPLE)
NONNEGATIVE_TERMS_BEYOND_SAMPLE = Stated(
    "non-negative mixed cross moments beyond the sample",
    "the rows, inputs and widths the init check does not read keep a fixed-size weighted sum's summed cross moments "
    "non-negative at init. Their sign rests on the weighted products, which can move with width: gates "
    "(1, -1 + N^-beta) on two copies x have zero cross moment at the base build and give y = N^-beta x beyond it, "
    "beta below the rule's exponent", unverifiable=Unverifiable.LIMIT)
NONNEGATIVE_TERMS = Stated(
    "non-negative mixed cross moments",
    "a weighted sum over bounded summed dims takes the raw cross moments of its terms u_i = w_i x_i non-negative in "
    "sum at init given each init draw's term second moments (sum over i != j of E[u_i u_j | D] >= 0, D = "
    "sum_i E[u_i^2 | draw], the expectation also over the draw's sampled rows and a uniformly drawn output entry, as "
    "the rule reads the output's mean square: e.g. copies read with positive weights), so unconditionally too and its "
    "second moment is at least the terms' sum s^2 sum_i E[u_i^2] (and at most n times it, for every joint law: "
    "claims.WEIGHTED_SUM_NONNEGATIVE). Checked at init at the base build on the sampled rows, each seed one draw: the "
    "summed cross moments over the seeds' largest D (within [-1, n - 1]) have mean at least 0, each draw weighted by "
    "its D as the raw moments weigh it (`premise_checks.nonnegative_terms`, exact given the draws' D)",
    check=Check("nonnegative_terms"), remainder=NONNEGATIVE_TERMS_BEYOND_SAMPLE)
TERM_MOMENTS_BEYOND_WIDTHS = Stated(
    "mixed term second moments beyond the two widths",
    "the widths, rows and inputs the two-width check does not read, and training, keep a fixed-size weighted sum's "
    "term second moments within width-independent constants of N^(2 (weight + x)): two widths bound a slope within a "
    "finite-size allowance, not constants uniform in N", unverifiable=Unverifiable.LIMIT)
TERM_MOMENTS = Stated(
    "mixed term second moments",
    "a weighted sum over bounded summed dims takes each term's second moment E[(s w_i x_i)^2] within width-independent "
    "constants of N^(2 (factor + weight + x)), both sides (claims.WEIGHTED_SUM_NONNEGATIVE's uniform-bounds conjunct): the "
    "operands' scales alone do not give it, as two O(1)-RMS operands, each small where the other is large, have a "
    "product of order N^-1. Checked at init at the base build and a wider one on the sampled rows: each term's "
    "mean-square slope along width is within the finite-size allowance of the derived one "
    "(`premise_checks.term_moments`)", consequence=("weighted_sum_nonnegative",), check=Check("term_moments"),
    remainder=TERM_MOMENTS_BEYOND_WIDTHS)

STREAM_MOMENTS = Stated(
    "stream second moments",
    "a weighted sum over a fixed-size axis whose values are correlated along it (copies, mixed streams) is read from "
    "second moments: weights independent of the values' coordinates (they read them through a fresh map's "
    "contraction: the width limit), entries' moments along fixed axes separable from those across uses "
    "(`along.Along`: exact for copies and independent entries), a sum of several terms Gaussian, and the gradient of "
    "a normalised read orthogonal to it at each use with the ratio of expectations over the weights for its "
    "projection (exact for copies)", unverifiable=Unverifiable.IDEALISED)


def _streamed(op, xs) -> bool:
    """Whether a mix's first step reads its operands' second moments along the summed axis (`mixed_stream`): fixed
    summed and target dims, growing other value dims, weights and values with derived means, and values correlated
    along the summed axis, one source (the sum is its own scaled copy) or target dims to feed."""
    w, x = (t.along for t in xs)
    fixed = all(not d.size.powers for d in (*op.attrs["over"], *op.attrs["targets"]))
    rest = op.inputs[1].dims[len(op.attrs["over"]):]
    return (fixed and all(d.size.powers for d in rest) and "values_order" not in op.attrs and op.attrs.get("keys") is None
            and w is not None and w.mean is not None and x is not None and x.mean is not None
            and (x.cov is not None or all(d.extent == 1 for d in op.attrs["over"]) or bool(op.attrs["targets"])))


def mixed_stream(sc, op, w, x, over: int, targets: int, rest: int, scale: float):
    """y[t, r] = scale sum_o w[o, t] x[o, r] from second moments (`STREAM_MOMENTS`): w over (over, targets) and x over
    (over) carry their `along.Along`, x's ``rest`` other coordinates are independent. Returns the output's `Stat` and
    the backward map g -> (dw, dx); ``op`` is the op its refusals name."""
    from ..step_constants import UNPROJECTED, Stat, _correlation, inherited_atoms, product_stat, scaled, varies
    from ..use_kernels import Uses
    mw, mx = w.along.mean, x.along.mean
    w2 = w.along.second(over * targets).reshape(over, targets, over, targets)
    x2 = x.along.second(over)
    cw, cx = w2 - mw ** 2, x2 - mx ** 2
    uw, ux = sc.uses_of(w), sc.uses_of(x)
    vw = [fluctuation(m, mw) for m in (uw.within, uw.across_matrix)]
    vx = [fluctuation(m, mx) for m in (ux.within, ux.across_matrix)]
    # E[y_t y_t'] = sum_oo' E[w_ot w_o't'] E[x_o x_o'] (units ms_w ms_x); across uses the means, the weights' and the
    # values' fluctuations weigh the fluctuation correlations
    ms, along = of_second(np.einsum("otps,op->ts", w2, x2), over * mw * mx)
    parts = (over * over * mw ** 2 * mx ** 2, mw ** 2 * cx.sum(), mx ** 2 * np.einsum("otpt->", cw) / targets,
             np.einsum("otpt,op->", cw, cx) / targets)

    def correlation(a, b):
        return (parts[0] + parts[1] * b + parts[2] * a + parts[3] * a * b) / sum(parts)
    single = over == 1 and targets == 1
    out = Stat(abs(scale) * w.rms * x.rms * math.sqrt(ms),
               abs_mean=abs(scale) * w.abs * x.abs if single else None, kurt=w.kurt * x.kurt if single else 3.0,
               uses=Uses(*(_correlation(correlation(a, b), len(parts)) for a, b in zip(vw, vx))),
               along=replace(along, mean=math.copysign(along.mean, scale)),
               gated=x.rms > 0 and (varies(w) or w.gated or x.gated),
               **inherited_atoms([w, x]))

    def backward(g):
        if g.along is None:
            raise UnsupportedFirstStepError(op.kind, op, "a weighted sum of correlated streams whose output gradient's "
                                            "correlation along fixed axes is not derived")
        cg = Along(0.0, g.along.cov).fluctuation_cov(targets)
        # values: dx_o = scale sum_t w_ot g_t (claim WEIGHTED_SUM_VJP), across uses its fluctuation part weighs the
        # weights'. Under g = h - a (h . y^) y^ dx loses W y^, over several sources not x's own direction (no share
        # bounds a directed read of it: radial None); over one (a write into the targets too) W y^ is x^, so dx keeps
        # g's share (up to its O(1 / rest) energy)
        ms_x, dx_along = of_second(np.einsum("otps,ts->op", w2, cg), 0.0)
        d0, d1 = mw ** 2 * cg.sum(), np.einsum("otos,ts->", cw, cg) / over
        factor = Uses(*((d0 + d1 * v) / (d0 + d1) for v in vw))
        dx = product_stat(sc, op.inputs[1], g,
                          Stat(w.rms * math.sqrt(ms_x), abs_mean=w.abs, kurt=w.kurt, uses=factor))
        if targets > 1:                                     # a sum over the targets
            dx = replace(dx, abs_mean=None, kurt=3.0, mixed=True)
        # weights: dw_ot = scale sum_r g_tr x_or over the rest (claim COEFFICIENT_GRADIENT). A gradient g = h - a (h . y^) y^
        # with radial share q = (1 - a)^2 along the output y (h of covariance cg over the targets) loses its terms
        # along y: -a [(cg A) (x) A + A (x) (cg A)] / Y + a^2 A (x) A Z / Y^2 with A_to = y_t . x_o, Y = |y|^2,
        # Z = sum cg_ss' y_s . y_s', read at the ratio of expectations over the weights (exact for copies)
        if g.radial is None:
            raise UnsupportedFirstStepError(op.kind, op, "a gradient whose orthogonality to the weighted sum (a later "
                                            "normalisation's, through summands of underived means or per group) is not "
                                            "derived")
        if g.oblique:
            raise UnsupportedFirstStepError(op.kind, op, "a gradient whose orthogonality was lost along another "
                                            "direction than the weighted sum (`Stat.oblique`): its share along it is "
                                            "not derived")
        a = 1.0 - math.sqrt(g.radial)
        main = np.einsum("ts,op->otps", cg, x2)
        projected = np.einsum("oa,atbs,bp->otps", x2, w2, x2)
        trace = np.einsum("otpt,po->", w2, x2)
        shared = np.einsum("asbu,ba,su->", w2, x2, cg)
        crossed = np.einsum("ts,ospu->otpu", cg, projected) + np.einsum("us,otps->otpu", cg, projected)
        removed, kept = a * crossed / trace, a * a * projected * shared / trace ** 2
        # exactly 0 where the terms cancel to their rounding (a normalised read of copies; `cancelled`, its longest sum)
        size = over * targets
        dw2 = cancelled((main - removed + kept).reshape(size, size),
                        (np.abs(main) + np.abs(removed) + np.abs(kept)).reshape(size, size), size * size + 3)
        energy = rest * targets / (rest * targets - (2 * a - a * a) * shared / trace)     # g's energy over h's
        ms_w, dw_along = of_second(dw2, 0.0)
        dw = product_stat(sc, op.inputs[0], g, replace(x, rms=x.rms * math.sqrt(energy * ms_w)), rest)
        return (replace(scaled(dw, abs(scale)), along=dw_along, **UNPROJECTED),
                replace(scaled(dx, abs(scale)), along=dx_along,
                        radial=g.radial if over == 1 or not g.projected else None))
    return out, backward


VALUES, OVER = Input(1), Var("over_size")
FIXED_OVER = Flag("bounded_over")   # every summed dim bounded on every axis: a fixed executed term count
AXIS = "copy_axis"                  # the summed dim, when it is one (`Mix.mix`)
# the coordinates the weights' gradient sums over: the values' other dims, and the keys for pair values
REST = Sub(Item("size", "values"), OVER)
SUMMED = If(Absent(Attr("keys")), REST, Sum(REST, Attr("keys")))
# a sum of n terms, changes aligned with what they mix (activation_alignment), times the multiplier
GAIN = Sum(activation_gain(OVER), K)
# the product's change (claims.MUL_DELTA), summed; its part through the values' change alone
CHANGE = Sum(present("MUL_DELTA", a=X, da=DX, b=VALUES, db=Change(1)), Ref("gain"))
VALUES_CHANGE = Sum(present("MUL_DELTA", a=X, b=VALUES, db=Change(1)), Ref("gain"))


def annihilated(seen):
    """The change when the weights' sums over the summed dim stay fixed and the values are copies along it: the weights'
    change acts on the values' deviation ``seen`` only (claims.FIXED_SUM_ANNIHILATION)."""
    return Cat(VALUES_CHANGE, Sum(present("FIXED_SUM_ANNIHILATION", change=DX, deviation=seen), Ref("gain")))


def _laid_out(op, step):
    """The weights' and values' nonzero masks laid out as `mix_values` multiplies them, and the summed axes."""
    pairs, order = op.attrs.get("keys") is not None, op.attrs.get("values_order")
    n_over, n_targets = len(op.attrs["over"]), len(op.attrs["targets"])
    w = step.nonzero(0).unsqueeze(2) if pairs else step.nonzero(0)
    x = step.nonzero(1) if order is None else step.nonzero(1).permute(order)
    lead = w.dim() - n_targets - n_over
    laid_w = w.reshape(*w.shape, *[1] * (x.dim() - lead - n_over))
    laid_x = x.reshape(*x.shape[:lead + n_over], *[1] * n_targets, *x.shape[lead + n_over:])
    return laid_w, laid_x, tuple(range(lead, lead + n_over))


def mix_values(w, x, n_over: int, factor: float = 1.0, pairs: bool = False, n_targets: int = 0):
    """The executed weighted sum: w (B, T, *over, *targets), x (B, T, *over, *rest) or, with ``pairs``, x (B, Tq, Tk,
    *over, *rest) with w broadcast over the keys -> (B, T[, Tk], *targets, *rest)."""
    if pairs:
        w = w.unsqueeze(2)
    lead = w.dim() - n_targets - n_over
    extra = x.dim() - lead - n_over                           # the values' rest dims
    w = w.reshape(*w.shape, *([1] * extra))
    x = x.reshape(*x.shape[:lead + n_over], *([1] * n_targets), *x.shape[lead + n_over:])
    return (w * x).sum(dim=tuple(range(lead, lead + n_over))) * factor


def _uniform(op, ctx) -> bool:
    """Whether the weights are a map of their logits (`Primitive.logits`: the producer's own input, so no op between
    adds per-use noise, as a dropout would) whose init scale vanishes: uniform weights in the limit."""
    from ..step_constants import vanishing
    weights = op.inputs[0]
    logits = weights_logits(weights)
    return logits is not None and logits in weights.producer.inputs and vanishing(ctx, logits)


def _terms_stated(op, assumptions) -> tuple[Stated, ...]:
    """The forward sum's premise on its terms, as its rule branches (`Mix.rule_set`'s forward)."""
    if semantics.condition(FIXED_OVER, op):
        return NONNEGATIVE_TERMS, TERM_MOMENTS
    size = semantics.quantity(OVER, op)
    coherent = (assumptions is not None and rules.init_coherent(op, assumptions)
                and rules.coherent_size(op, assumptions) == size)
    return () if coherent else (ORTHOGONAL_TERMS,)


def mix(weights, values):
    """torch-level weighted sum over the weights' last dim: weights (..., n), values (..., n, *rest), the leading dims
    broadcast (same count), -> (..., *rest). E.g. reading n residual streams: mix(a, X) with a (B, T, n), X (B, T, n,
    d); a per-query head sum over (query, key) scores: mix(w[:, :, None, :], scores) with scores (B, Tq, Tk, H)."""
    extra = values.dim() - weights.dim()
    w = weights.reshape(*weights.shape, *([1] * extra))
    return (w * values).sum(dim=weights.dim() - 1)


class Mix(Primitive):
    kind = "mix"
    equivariant = True                      # permuting copies jointly in the weights and values permutes the output
    assumes = (PRODUCT_CHANGE_MOMENTS,)
    output_factor = True

    def axis_links(self, op):
        # weights (*over, *targets), values (*over, *rest), output (*targets, *rest)
        over, targets = len(op.attrs["over"]), len(op.attrs["targets"])
        rest = len(op.inputs[1].dims) - over
        copy = [("attr", "copy_axis", 0)] if "copy_axis" in op.attrs else []       # over[0], when over is one dim
        return ([[("in", 0, 0), ("in", 1, 0), ("attr", "over", 0), *copy]]
                + [[("in", 0, j), ("in", 1, j), ("attr", "over", j)] for j in range(1, over)]
                + [[("out", k), ("in", 0, over + k), ("attr", "targets", k)] for k in range(targets)]
                + [[("out", targets + k), ("in", 1, over + k)] for k in range(rest)])

    rule_set = rulelang.RuleSet(
        "mix",
        # every summed dim bounded: non-negative summed cross moments, two-sided within [1, n]
        # (claims.WEIGHTED_SUM_NONNEGATIVE);
        # else coherent at init along some summed dims (`provenance`): an LLN sum over those
        # (claims.WEIGHTED_SUM_COHERENT) of CLT sums over the rest; otherwise orthogonal terms, CLT
        # (claims.WEIGHTED_SUM_ORTHOGONAL)
        forward=If(FIXED_OVER, claim("WEIGHTED_SUM_NONNEGATIVE", weight=X, x=VALUES, factor=K),
                   If(INIT_COHERENT,
                      Sum(claim("WEIGHTED_SUM_COHERENT", size=COHERENT_SIZE, weight=X, x=VALUES, factor=K),
                          SumGains(Sub(OVER, COHERENT_SIZE), "independent")),
                      claim("WEIGHTED_SUM_ORTHOGONAL", size=OVER, weight=X, x=VALUES, factor=K))),
        # weights whose sums over the summed dim stay fixed (`Primitive.fixed_sums`) change the read of values that are
        # copies along it through their deviation only: the one propagated along that axis in its deviation channel,
        # the context's in the others (another axis' deviation channel, or values off the copy flow: the values)
        delta=Let("gain", GAIN, If(FixedSums(0, AXIS),
                                   If(str_eq(Str("channel"), "deviation"),
                                      If(DeviatingAlong(AXIS), annihilated(Change(1)), CHANGE),
                                      If(OnCopies(1, AXIS), annihilated(Deviation(1, AXIS, NOTHING)), CHANGE)),
                                   CHANGE)),
        # weights: dw_i = s sum_r g_r x_ir over the values' other coordinates (and the keys for pair values):
        # claims.COEFFICIENT_GRADIENT, aligned in training, CLT at init (formula: claims.WEIGHTED_SUM_VJP); values:
        # dx_ir = s w_ik g_kr, exactly (claims.WEIGHTED_SUM_VJP), summed over the targets k: aligned in training,
        # independent terms at init
        backward=(Under((COEFFICIENT_GRADIENT_INDEPENDENCE,),
                        claim("COEFFICIENT_GRADIENT", grad=G, count=SUMMED,
                              mean=Sum(VALUES, common_part(SUMMED, Str("gradient_coherence"))), noise=VALUES, factor=K),
                        SUMMED),
                  Under((VALUES_GRADIENT_INDEPENDENCE,), Sum(claim("WEIGHTED_SUM_VJP", grad=G, weight=X, factor=K),
                                                             aligned_gain(Var("targets_size"), Str("gradient_coherence"))),
                        Var("targets_size"))))
    claims = rule_set.claims()

    builders = ("mix",)

    sums = Sums.DECLARED

    def stated(self, op, assumptions=None):
        return _terms_stated(op, assumptions) + super().stated(op, assumptions)

    def position_map(self, op):
        # with `keys`, the values at the key positions are read, not just this position's
        return POSITION_WISE if op.attrs.get("keys") is None else PositionMap()

    def position_count(self, op, counts):
        # over keys: at the weights' queries (a pairwise input's count is its queries')
        return super().position_count(op, counts) if op.attrs.get("keys") is None else counts[0]

    def sum_rule(self, op, d):
        """sum_i w_i x_i over the summed dims (`product_sum`, on `_terms_stated`); backward, the weights' sum_r g_r x_r
        over the values' other coordinates (and the keys) and the values' sum_k w_ik g_k over the targets, if any
        (`backward_sum`)."""
        w, x = op.inputs
        term = derived_factor(op, d) + d.trained(w.name) + d.trained(x.name)
        sums = (product_sum("forward", semantics.quantity(OVER, op), term, op, d, _terms_stated(op, d.assumptions)),)
        if gradient_formed(op, d, 0):
            sums += (backward_sum("weights gradient", semantics.quantity(SUMMED, op), d),)
        if op.attrs["targets"] and gradient_formed(op, d, 1):
            sums += (backward_sum("values gradient", semantics.quantity(Var("targets_size"), op), d),)
        return sums

    def multiplicative_inputs(self, op):
        return ((1, 0),)

    def linear_inputs(self, op):
        return (0, 1)  # sum_i w_i x_i: bilinear in the weights and values

    def summed_terms(self, op):
        return 1, feature_axes(op.inputs[1])[:len(op.attrs["over"])]     # the values' summed dims

    @staticmethod
    def mix(graph: Graph, weights: Tensor, values: Tensor, over: Dim | tuple[Dim, ...], name: str,
            scale: Mono | None = ONE, free_axes: tuple[str, ...] | None = None, keys: Mono | None = None) -> Tensor:
        """``scale * sum_i weights[i, *targets] * values[i, ...]`` over ``over`` (a prefix of the weights' dims, whose
        rest are the targets, and of the values'). ``keys``: the values are per (query, key) pair of positions (keys of
        them) while the weights are per query position (default None: both per position). ``scale=None``: a free
        multiplier for the engine to derive, varying only along ``free_axes``."""
        over = as_dims(over)
        if not over:
            raise ValueError(f"mix {name}: nothing to sum over")
        if weights.dims[:len(over)] != over:
            raise ValueError(f"mix {name}: the summed dims {over} must prefix the weights' dims {weights.dims}")
        if values.dims[:len(over)] != over:
            raise ValueError(f"mix {name}: the summed dims {over} must prefix the values' dims {values.dims}")
        targets = weights.dims[len(over):]
        if targets and keys is not None:
            raise DerivationError(f"mix {name}: target dims and pair values together are not supported")
        copies = {"copy_axis": over[0]} if len(over) == 1 else {}
        return graph._op(Mix.kind, (weights, values), targets + values.dims[len(over):], name, over=over,
                         targets=targets, factor=scale, free_axes=free_axes, keys=keys, slots=("weights", "values"),
                         **copies)

    def capture_law(self, op, laws, scales):
        # per position a mixture over a feature-like dim (streams, heads), or with ``keys`` an average over positions
        return averaged(laws[1]) if op.attrs.get("keys") is not None else laws[1]

    def capture_inputs(self, op, laws, scales):
        return (1,)

    def invariance(self, op, out, copies):
        """sum_i w_ik x_i of values that are identical along the summed dims is (sum_i w_ik) x: a change of the weights
        rescales the output (one sum, without targets), so read up to a rescaling the weights do not matter; with
        weights whose sums over the summed dim stay fixed (`Primitive.fixed_sums`) the output does not depend on them."""
        identical = set(range(len(op.attrs["over"]))) <= copies[1]          # the values: (*over, *rest)
        null = identical and (fixes_sums(op, 0, AXIS) or (SCALE in out and not op.attrs["targets"]))
        return [ALL if null else passes(out), passes(out)]

    def unattained_inputs(self, op, claim, graph):
        """None for claims.COEFFICIENT_GRADIENT: for values that are not copies, the weights' gradient's mean term is
        the aligned (LLN) training reading that `COEFFICIENT_GRADIENT_INDEPENDENCE` states (independent terms at init),
        a stated assumption, not an unattained bound."""
        return frozenset() if claim.name == COEFFICIENT_GRADIENT.name else super().unattained_inputs(op, claim, graph)

    # ----- theory --------------------------------------------------------------------------------------------------
    def copy_backward(self, op, xs, g, p, factor, a, numeric_scales, sym):
        """The weights' gradient <g_k, x_i> centered along a copy axis: where the axis is summed (i) its source-centered
        part <g_k, x_i - mean x> is first order in the values' deviation; where it is only a target (k) it is the output
        gradient's centered part (claims.COEFFICIENT_GRADIENT on them). Values that are copies along the summed dims
        make a read sum_i w_i x_mean + sum_i w_i dev_i: a change of its weights moves it along itself (a rescaling) and
        through the deviation, so a read the loss sees only up to a rescaling (`SCALE` among the output's invariances, a
        normalisation's input) gives the weights only that centered part (zero for exact copies). The values' gradient
        s sum_k w_ik g_k deviates as the weights do (no producer fixes the sums over the targets) and passes the
        gradient's centered part."""
        from .. import copies
        grads = rules.backward(op, xs, g, p, factor, a)
        cen = copies.centered(self, op, xs, grads, p, factor, a, sym)
        over = {d.name for d in op.attrs["over"]}
        targets = {d.name for d in op.attrs["targets"]}
        count = semantics.quantity(SUMMED, op)
        common = rules.gradient_common(count, a)       # backward's reading of the same gradient, under its regime
        for axis in sym.axes[0]:
            grad, dev = (g, sym.devs[1].get(axis)) if axis in over else (sym.centered.get(axis), xs[1])
            cen[0][axis] = None if grad is None or dev is None else mono_max(
                COEFFICIENT_GRADIENT.exponent(grad=grad, count=count, mean=dev + common, noise=dev, factor=factor))
        if not targets and over <= sym.axes[1] and SCALE in sym.invariance:
            found = [cen[0][axis] for axis in over if cen[0][axis] is not None]
            grads[0] = mono_max(found) if found else None
        for axis in over & sym.axes[1]:
            # sum_k w_ik g_k: the weights' deviation on the gradient's mean and the gradient's centered part
            dev = sym.devs[0].get(axis)
            part = sym.centered.get(axis) if axis in targets else None
            terms = ([] if dev is None else [grads[1] + dev - xs[0]]) + (
                [] if part is None else [rules.backward(op, xs, part, p, factor, a)[1]])
            cen[1][axis] = mono_max(terms) if terms else None
        return grads, cen

    def rescaling(self, op):
        return rescaled(op, {0: 1, 1: 1})  # bilinear in the weights and the values, times a fixed factor

    def carried(self, op):
        return op.inputs[1:]                # the values' other coordinates

    def dependence(self, op):
        # `predict`'s orthogonal terms, each of independent weight and value
        return Dependence(((0, 1),), along=tuple((1, axis) for axis in attr_axes(self, op, 1, "over")))

    def own_gains(self, op):
        # an own component present in every term (copies) adds coherently: the weights' sum times it
        return OwnGains(lambda xs, y, a: (None, a.mul(xs[0], a.size(op.attrs["over"]), a.factor(op))),
                        "its weights' sum is not derived")

    # ----- structural zeros: s sum_i w_i x_i -----------------------------------------------------------------------
    def forward_zero(self, op, z, pz):
        return z[0] or z[1]

    def backward_zero(self, op, z, pz):
        return [z[1], z[0]], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return (d[0] and not z1[1]) or (not z0[0] and d[1])     # dw x1 + w0 dx

    # ----- parities and coherence --------------------------------------------------------------------------------
    def init_parity(self, op, xs, sweep):
        out = provenance.par_mul(xs[0], xs[1])                  # each term's parity, kept by the sum
        axes = [grown_attr_axes(self, op, i, "over") for i in (0, 1)]     # linked pairwise (`axis_links`)
        if axes[0]:
            w, v = op.inputs
            grown = tuple(w.dims[k] for k in axes[0])
            pw, pv = (provenance.summed_parity(x, sweep.out) for x in xs)
            # per axis, CLT where the product is odd under a source each term shares with boundedly few others
            # (`provenance.product_coherence`), the sides laid out together as (*over, *targets, *rest)
            n_over, n_targets = len(op.attrs["over"]), len(op.attrs["targets"])
            n_rest = len(v.dims) - n_over
            laid = [lineage.copied(sweep.out.lineage[w.name], (*range(n_over + n_targets), *(None,) * n_rest)),
                    lineage.copied(sweep.out.lineage[v.name],
                                   (*range(n_over), *(None,) * n_targets, *range(n_over, n_over + n_rest)))]
            along, shared, _, thin = provenance.product_coherence(op.inputs, laid, (pw, pv),
                                                                  list(zip(grown, axes[0])), sweep.out)
            # sides sharing no source but through a norm are independent given it: terms differing along an axis have
            # E[w_i w_j] E[x_i x_j], zero unless each side reads one entry at both or may have a mean
            reads = [lineage.unnormed(sweep.out.lineage[t.name]).keys() for t in op.inputs]
            if provenance.odd_product(pw, pv) and not reads[0] & reads[1]:
                repeated = [provenance.repeated_axes(sweep.out.lineage[t.name], t, ks)
                            for t, ks in zip(op.inputs, axes)]
                mean = [not provenance.zero_mean(t.name, sweep.out) for t in op.inputs]
                meets = [all(r[j] or m for r, m in zip(repeated, mean)) for j in range(len(grown))]
                along, thin = (tuple(on and ok for on, ok in zip(flags, meets)) for flags in (along, thin))
                shared = tuple(frozenset().union(*parts) for parts in zip(*repeated))
            coherent, diluted = (tuple(d for d, on in zip(grown, flags) if on) for flags in (along, thin))
            read = sorted(set().union(*(s for s, on in zip(shared, along) if on)))
            if read:
                names = ", ".join(dict.fromkeys(d.name for d in coherent))
                reason = f"terms read {', '.join(read)} at several coordinates" + f" along {names}" * (
                    coherent != grown)
            elif coherent:
                reason = provenance.coherent_reason("weights and values", *xs, sweep.out.pretrained)
            else:
                reason = "odd under " + ", ".join(provenance.odd_sources(pw, pv))
            sweep.out.contractions.append(provenance.Contraction(op.output.name, self.kind, grown, coherent, coherent,
                                                                 reason, diluted=diluted))
        return out

    def change_coherence(self, op, trained, assumptions, zero):
        if not provenance.grows(op.attrs["over"]):
            return None
        w, x = op.inputs
        derived = Coherence.ALIGNED if (trained[w.name] or trained[x.name]) else Coherence.INDEPENDENT
        reason = "dw ~ sum_r g_r x_r, dx ~ w g" if derived == Coherence.ALIGNED else "operands not trained"
        return provenance.ChangeCoherence(op.output.name, "activation_alignment", derived,
                                          assumptions.activation_alignment, reason)

    def constants(self, op, step):
        from .dependence import zero_unless
        w, x, axes = _laid_out(op, step)
        return zero_unless((w & x).any(axes), step.out_shape)

    # ----- execution -----------------------------------------------------------------------------------------------
    def lipschitz(self, op, xs, weight, ctx):
        # per slot (a pairwise X: per key pair) y = c W^T X, W terms x targets, X terms x rest: ||W^T X||_F <= ||W||_F
        # ||X||_F, bilinear, so each factor's change times the other's bound; an entry is at most
        # |c| max_t sum_i |W_it| max |X|
        w, x = xs
        c = factor(ctx, op)
        r = c / extent(ctx, op.output.dims) ** 0.5
        column = least(w.size_in("l1"), extent(ctx, op.attrs["over"]) * w.size_in("max"))
        return OpBound(("rms", "rms"), (r * w.numel ** 0.5 * x.l2(), r * w.l2() * x.numel ** 0.5),
                       r * w.l2() * x.l2(), keys=x.keys, also={"max": c * column * x.size_in("max")})

    def run(self, op, xs, w, ctx):
        values = xs[1]
        if "values_order" in op.attrs:
            values = values.permute(op.attrs["values_order"])
        return mix_values(xs[0], values, len(op.attrs["over"]), ctx.factor(op), pairs=op.attrs.get("keys") is not None,
                          n_targets=len(op.attrs["targets"]))

    def predict(self, op, xs, ctx):
        """Orthogonal terms (CLT): sqrt(n) w x; correlations across positions multiply. Operands correlated along the
        summed dims (streams that are copies, up to sqrt(n) more) never reach it: `GraphModel.unpredicted` refuses."""
        (rw, pw), (rx, px) = xs
        return rw * rx * math.sqrt(ctx.numel(op.attrs["over"])) * ctx.factor(op), pw * px

    def first_step_reads_along(self, op, xs):
        streamed = _streamed(op, xs) and xs[1].along.cov is not None
        return frozenset((1, d.name) for d in op.attrs["over"]) if streamed else frozenset()

    def first_step(self, op, xs, y, sc):
        from ..step_constants import StepRule, product_stat, scaled, varies
        from ..use_kernels import Uses
        if op.attrs.get("keys") is not None:
            raise FirstStepRefused("first-step coefficients of mix over pair values: the weights are shared over the keys")
        if _streamed(op, xs):
            from . import of
            producer = op.inputs[0].producer
            if op.attrs["targets"] and (producer is None or of(producer).mixing_bound(
                    producer, op.attrs["over"][0].name) is None):
                raise UnsupportedFirstStepError(self.kind, op, "streams mixed by weights whose sums over the sources "
                                                "are not bounded (`Primitive.mixing_bound`): the streams' coefficients "
                                                "vary per use, and a later normalisation's orthogonality reaches the "
                                                "mixing through them, which second moments do not carry")
            ctx = sc.ctx
            sc.state(STREAM_MOMENTS)
            out, backward = mixed_stream(sc, op, *xs, ctx.numel(op.attrs["over"]), ctx.numel(op.attrs["targets"]),
                                         ctx.numel(op.inputs[1].dims[len(op.attrs["over"]):]), ctx.factor(op))
            return StepRule(backward, rms=out.rms, abs_mean=out.abs_mean, kurt=out.kurt, uses=out.uses,
                            structured=True, along=out.along, gated=out.gated, atom=out.atom,
                            row_atom=out.row_atom, random_gram=xs[1].random_gram)
        if op.attrs["targets"]:
            raise FirstStepRefused("first-step coefficients of mix with target dims: each value feeds every target")
        w, x = xs
        s = sc.ctx.factor(op)
        n = sc.ctx.numel(op.attrs["over"])
        rest = sc.ctx.numel(op.inputs[1].dims) / n
        uw, ux = sc.uses_of(w), sc.uses_of(x)
        # weights over a fixed number of values that vary per use weigh each use's mean square (`Stat.gated`) unless
        # their logits' init scale vanishes (uniform weights in the limit); a random Gram reaches the output through the
        # values only (the weights' noise is the gate's)
        fixed_over = not any(d.size.powers for d in op.attrs["over"])
        # y_r = s Sum_i w_i x_ir over n independent terms (claim WEIGHTED_SUM_ORTHOGONAL): Gaussian, the correlation of two
        # uses is the product of the factors'; a single term is the product itself
        out = Uses(uw.within * ux.within, uw.across_matrix * ux.across_matrix)
        single = n == 1
        # claim COEFFICIENT_GRADIENT: dw_i = s Sum_r g_r x_ir over the values' other coordinates; claim WEIGHTED_SUM_VJP:
        # dx_ir = s w_i g_r
        return StepRule(lambda g: (scaled(product_stat(sc, op.inputs[0], g, x, rest), abs(s)),
                                   scaled(product_stat(sc, op.inputs[1], g, w), abs(s))),
                        abs_mean=abs(s) * w.abs * x.abs if single else None, kurt=w.kurt * x.kurt if single else 3.0,
                        uses=out, gated=True if fixed_over and varies(w) and not _uniform(op, sc.ctx) else None,
                        random_gram=x.random_gram)

    # ----- the infinite-width limit ----------------------------------------------------------------------------------
    def limit(self, op, model, xs, layer, name):
        """Bilinear in the weights and values; a sum over a growing dim is a moment (as a contraction's: an odd
        integrand is exactly zero in the LLN limit and, for a fixed-size output, kept as its CLT fluctuation)."""
        weights, values = xs
        grows = tuple(d for d in op.attrs["over"] if model.layout.grows(d))
        pairs = op.attrs.get("keys") is not None
        axes = ("B", "P", "K") + tuple(op.output.dims) if pairs else model.act_axes(op.output)
        fn = model.fn(op)
        node = model.tape.bilinear(fn, weights, values, axes, moment=grows, name=name,
                                   weighted=None if grows or pairs else 0)     # a weighted sum over fixed dims
        f = model.factor(op)
        model.record_fluctuation(name, fn, weights.value, values.value, grows, f)
        return model.tape.scale(node, f, name)

    # ----- the torch frontend --------------------------------------------------------------------------------------
    def traced(self):
        return (mix,)

    def trace(self, builder, node, args):
        from ..errors import FrontendError
        from ..frontend import Value
        weights, values = args[:2]
        if weights.axes[-1].role != "feat":
            raise FrontendError(f"{node.name}: mix sums over the weights' last axis, which must be a feature axis")
        lead = len(weights.axes) - 1
        over = weights.axes[-1].dim
        if len(values.axes) <= lead or values.axes[lead].dim is not over \
                or any(a.role != "feat" for a in values.axes[lead + 1:]):
            raise FrontendError(f"{node.name}: mix weights (..., n) and values (..., n, *rest features) need the same "
                                "leading axes, the summed axis at the same place")
        # a weight broadcast (size 1) over a position axis of the values: values per (query, key) pair
        w_node, v_node = node.args[0], node.args[1]
        w_shape, v_shape = builder.shapes(w_node)[0], builder.shapes(v_node)[0]
        pairs = [k for k in range(lead) if w_shape[k] == 1 and v_shape[k] > 1]
        if any(values.axes[k].role == "feat" for k in pairs):
            raise FrontendError(f"{node.name}: mix weights broadcast over a feature axis of the values")
        keys = builder.g.seq if pairs else None
        if pairs:
            kept = [k for k in range(len(weights.axes)) if k not in pairs]
            tensor = builder.g.reshape(weights.tensor, builder.feat_dims([weights.axes[k] for k in kept]),
                                       node.name + "_broadcast_source")
            tensor.producer.attrs["source_batch_axis"] = weights.storage_axes.index("batch")
            shape = builder.physical_shape(w_node, weights.axes, kept)
            tensor.producer.attrs["physical_shape"] = tuple(shape)
            weights = Value(tensor, [weights.axes[k] for k in kept])
        y = builder.g.mix(weights.tensor, values.tensor, over, node.name, keys=keys)
        roles = [a.role for a in values.axes]
        order = [k for role in ("batch", "pos", "feat") for k, axis in enumerate(values.axes) if axis.role == role]
        if roles != [roles[k] for k in order]:
            y.producer.attrs["values_order"] = tuple(order)
        return Value(y, list(values.axes[:lead]) + list(values.axes[lead + 1:]))

    # ----- validation ----------------------------------------------------------------------------------------------
    def conformance_case(self):
        from ..validate import SMALL_SIZES, ConformanceCase
        return ConformanceCase(graph=_conformance_graph, allowance=SMALL_SIZES, axes=("width",),
                               optimizers=("adam", "muon"),
                               kwargs=(("base", {"vocab": 64, "d": 32, "n": 4, "m": 32}), ("ratios", (1, 2, 4, 8)),
                                       ("batch", 2), ("seq", 4), ("seeds", 8), ("gradient_scale", "init")))


def _conformance_graph() -> Graph:
    """Weights from a learned linear (one per term), values from another, mixed over a fixed n, read out."""
    g = Graph()
    vocab, d, n, m = g.dim("vocab"), g.dim("d", width=1), g.dim("n"), g.dim("m", width=1)
    x = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False)
    w = g.act(g.linear(x, n, "W_w"), "sigmoid", name="weights")
    v = g.linear(x, (n, m), "W_v")
    y = g.mix(w, v, n, "mix")
    g.loss(g.linear(g.norm(y, "ln_y", gain=False), vocab, "head"))
    return g
