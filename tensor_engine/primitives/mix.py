"""mix: a data-dependent weighted sum over one dim, y[..., *targets, *rest] = scale * sum_i w[..., i, *targets] x[..., i, *rest].

The weights are an activation with the summed dims (one weight per position and term), optionally followed by target
dims (one weighted sum per target: y_k = sum_i w_ik x_i, e.g. mixing n streams into n streams); the values carry the
summed dims followed by the rest. Uses: reading a multi-stream residual (mHC's A X, the output head's collapse of the
streams), a head sum with learned per-position weights (the lightning indexer's I = sum_h w_h ReLU(q_h . k)), any
gated mixture of a fixed number of candidate vectors. With ``keys`` the values are per (query, key) pair of positions
(e.g. attention scores) while the weights are per query position: the executor broadcasts each weight over the keys,
and the weights' gradient also sums over them.

Theory: a sum of n = size(over) terms of scale weight + x. At init it is coherent (a law-of-large-numbers sum) when
the weights and the values share a random source, else orthogonal terms (CLT), decided by the provenance analysis as
for a contraction (`provenance`, `Assumptions.init_coherent`); for a fixed n both readings differ by a constant only.
Changes of the weights or values are aligned with what they mix in training (activation_alignment); the weights'
gradient sums g x over the values' other coordinates (CLT at init, aligned in training), the values' gradient is
scale w g.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
from scipy.integrate import quad

from ..checks import Fired
from ..objectives import CROSS_ENTROPY
from .. import draws, lineage, lost, provenance, rulelang, rules
from ..along import Along, cancelled, fluctuation, identical_axes, nonnegative, of_second
from ..errors import DerivationError, FirstStepRefused
from ..assumptions import (COEFFICIENT_GRADIENT_INDEPENDENCE, PRODUCT_CHANGE_MOMENTS, VALUES_GRADIENT_INDEPENDENCE,
                           Coherence, Stated)
from ..capture import averaged
from ..claims import COEFFICIENT_GRADIENT
from ..exponents import ONE, Mono, mono_max
from ..graph import Dim, Graph, Tensor, as_dims
from ..lipschitz import OpBound, extent, factor, least
from ..rulelang import (COHERENT_SIZE, DX, G, INIT_COHERENT, K, NOTHING, X, Absent, Attr, Cat, Change, DeviatingAlong,
                        Deviation, FixedSums, If, Input, Item, Let, OnCopies, Ref, Str, Sub, Sum, SumGains, Under, Var,
                        activation_gain, aligned_gain, claim, common_part, present, semantics, str_eq)
from ..rulelang.vocabulary import fixes_sums
from ..index_maps import IndexMap, Map, position_wise
from .base import (first_order, ALL, AT_LEAST, EXACT, SCALE, Base, BaseValue, Dependence, OwnGains, Primitive, Sums,
                   UnsupportedFirstStepError, attr_axes, backward_sum, derived_factor, gradient_formed, grown_attr_axes,
                   passes, product_sum, rescaled, conditional_mean, shown_values, weights_logits)
from .base import ForwardSum, coherent_sum

ORTHOGONAL_TERMS = Stated(
    "orthogonal mixed terms",
    "a weighted sum read as not coherent at init (the weights' and values' product odd under some random source) "
    "takes its terms w_i x_i pairwise orthogonal (E[w_i x_i w_j x_j] = 0 for i != j, claims.WEIGHTED_SUM_ORTHOGONAL), "
    "as a contraction takes its coordinates; the parity analysis shows only E[w_i x_i] = 0, and terms built from "
    "rows of one random matrix are orthogonal, others need not be")

STREAM_MOMENTS = Stated(
    "stream second moments",
    "a weighted sum over fixed axes is read from "
    "second moments: weights independent of the values' coordinates (they read them through a fresh map's "
    "contraction: the width limit), entries' moments along fixed axes separable from those across uses "
    "(`along.Along`: exact for copies and independent entries), sums Gaussian given any shared scale, and lost moments "
    "read per use with independent paths and conditioned or deterministic weights")

ORTHOGONAL_VALUE_PROBES = Stated(
    "orthogonal weighted-sum probes",
    "For independent Gaussian value rows, conditioning on the weighted sum leaves a residual orthogonal to the "
    "unit weights. The weight VJP reads that residual independently of the cotangent and the directed component "
    "at the sum's mean power. Both VJPs share the cotangent projected on the weighted sum.")


def _streamed(op, xs) -> bool:
    """Whether a mix's first step reads its operands' second moments along the summed axis (`mixed_stream`): fixed
    summed and target dims, growing other value dims, and weights and values with derived means."""
    w, x = (t.along for t in xs)
    fixed = all(not d.size.powers for d in (*op.attrs["over"], *op.attrs["targets"]))
    rest = op.inputs[1].dims[len(op.attrs["over"]):]
    return (fixed and all(d.size.powers for d in rest) and "values_order" not in op.attrs and op.attrs.get("keys") is None
            and w is not None and w.mean is not None and x is not None and x.mean is not None)


def _not_copies(w, x, source_axes, w2: np.ndarray, ctx) -> Fired:
    """Whether a mix's targets are not one value times constants c_t = sum_o w_ot whose spread over the targets is
    known: sources that are not copies of one value, weights that vary per use, or c_t neither equal at every draw
    (E (c_t - c_s)^2 = 0 by the weights' second moments ``w2``) nor realised (`fixed_values`)."""
    from ..step_constants import fixed_values, varies
    return bool(identical_axes(x.along, source_axes, ctx) != frozenset(range(len(source_axes))) or varies(w)
                or w.gated or not (_equal_sums(w2) or fixed_values(w, w2.shape[0] * w2.shape[1]) is not None))


def _equal_sums(w2: np.ndarray) -> bool:
    """Whether every target's weight sum c_t is the same at every draw: E (c_t - c_s)^2 = 0 from E c_t c_s."""
    c2 = np.einsum("otps->ts", w2)
    return bool(np.all(np.abs(c2 - c2[0, 0]) <= 8 * np.finfo(float).eps * np.abs(c2).max()))


def mixed_stream(sc, op, operands, w, x, source_axes, target_axes, rest: int, scale: float):
    """A weighted read of fixed rows with independent growing coordinates."""
    from ..step_constants import (GaussianProduct, Stat, _correlation, fixed_values, gaussian_factors, has_zero_rows,
                                  inherited_atoms, product_stat, scaled, shared_factor_of, summed_gradient, varies)
    from ..use_kernels import Uses
    weights_tensor, values_tensor = operands
    over, targets = sc.ctx.numel(source_axes), sc.ctx.numel(target_axes)
    mw, mx = w.along.mean, x.along.mean
    w2 = w.along.second(over * targets).reshape(over, targets, over, targets)
    x2 = x.along.second(over)
    cw, cx = w2 - mw ** 2, x2 - mx ** 2
    row_cov = np.moveaxis(cw.diagonal(axis1=0, axis2=2), -1, 0)
    uw, ux = sc.uses_of(w), sc.uses_of(x)
    vw = [fluctuation(m, mw) for m in (uw.within, uw.across_matrix)]
    vx = [fluctuation(m, mx) for m in (ux.within, ux.across_matrix)]
    sources = frozenset(range(len(source_axes)))
    targets_to_sum = frozenset(range(len(target_axes)))
    identical = identical_axes(w.along, source_axes + target_axes, sc.ctx)
    weights_shared_on_targets = all(i + len(sources) in identical for i in targets_to_sum)
    # E[y_t y_t'] = sum_oo' E[w_ot w_o't'] E[x_o x_o'] (units ms_w ms_x); across uses the means, the weights' and the
    # values' fluctuations weigh the fluctuation correlations
    ms, along = of_second(np.einsum("otps,op->ts", w2, x2), over * mw * mx)
    parts = (over * over * mw ** 2 * mx ** 2, mw ** 2 * cx.sum(), mx ** 2 * np.einsum("otpt->", cw) / targets,
             np.einsum("otpt,op->", cw, cx) / targets)
    energy = sum(parts)

    def correlation(a, b):
        return (parts[0] + parts[1] * b + parts[2] * a + parts[3] * a * b) / energy if energy > 0 else np.zeros_like(a)
    single = over == 1 and targets == 1
    rms = abs(scale) * w.rms * x.rms * math.sqrt(ms)
    # copies of one value read by weights fixed across uses: target t is that value times c_t = sum_o w_ot, its entry
    # law pooled over the targets (kurtosis times E c^4 / E^2 c^2, E|.| times E|c| / E^1/2 c^2); entries a product of
    # Gaussians stay one (`GaussianProduct`), copies along the targets then read through `along`
    copies = not _not_copies(w, x, source_axes, w2, sc.ctx) and x.rms > 0
    spread = (1.0, 1.0)
    if copies and not _equal_sums(w2):
        c = fixed_values(w, over * targets).reshape(over, targets).sum(axis=0)
        power = c * c
        if np.mean(power) > 0:
            spread = (float(np.mean(power ** 2) / np.mean(power) ** 2),
                      float(np.mean(np.abs(c)) / math.sqrt(np.mean(power))))
    factors = gaussian_factors(x) if copies else None
    out = Stat(rms, row=None if factors is None else GaussianProduct(factors),
               abs_mean=abs(scale) * w.abs * x.abs if single else rms * x.abs / x.rms * spread[1] if copies else None,
               kurt=w.kurt * x.kurt if single else x.kurt * spread[0] if copies else 3.0,
               uses=Uses(*(_correlation(correlation(a, b), len(parts)) for a, b in zip(vw, vx))),
               along=replace(along, mean=along.mean * math.copysign(1.0, scale)),
               gated=x.rms > 0 and (varies(w) or w.gated or x.gated),
               **inherited_atoms([w, x]))

    def backward(g):
        moments = g.lost
        weights = fixed_values(w, over * targets) if moments is not None and not moments.empty else None
        reason = g.lost_reason if moments is None else None
        if moments is not None and not moments.empty:
            if weights is None:
                reason = "per-use weights are unconditioned"
            elif moments.own_only:
                reason = "only the gradient's own row direction is derived"
            elif has_zero_rows(out):
                reason = "a zero-valued weighted sum row has no direction"
            else:
                weights = weights.reshape(over, targets) / w.rms
        if moments is None or reason or not lost.supported(max(over, targets)):
            raise UnsupportedFirstStepError(op.kind, op, "a gradient whose lost directions for the weighted sum "
                                            f"are not derived ({reason or 'missing moments or too many fixed rows'})")
        if g.along is None:
            raise UnsupportedFirstStepError(op.kind, op, "a weighted sum whose output gradient's "
                                            "correlation along fixed axes is not derived")
        cg = Along(0.0, g.along.cov).fluctuation_cov(targets)
        # Values' VJP carries the weights' use correlations and shared scales.
        second = np.einsum("otps,ts->op", w2, cg)
        ms_x, dx_along = of_second(second, 0.0)
        d0, d1 = mw ** 2 * cg.sum(), np.einsum("ots,ts->", row_cov, cg) / over
        factor = Uses(*((d0 + d1 * v) / (d0 + d1) for v in vw)) if ms_x > 0 else None
        weight = replace(scaled(w, math.sqrt(ms_x)), uses=factor)
        dx = product_stat(sc, values_tensor, g, weight)
        common_scales = tuple(s for s in g.shared_scale if targets_to_sum <= s.axes)
        if targets > 1:
            dx = summed_gradient(sc, values_tensor, replace(dx, shared_scale=common_scales), targets_to_sum,
                                 new_axes=sources)
            if ms_x > 0.0:
                if not weights_shared_on_targets:
                    weight = _weighted_scale(sc, w, weight, cg, over)
                dx = replace(dx, abs_mean=dx.abs * weight.abs / weight.rms if weight.rms else 0.0,
                             kurt=dx.kurt * weight.kurt,
                             shared_scale=dx.shared_scale + shared_factor_of(weight, identical & sources))
            dx = replace(dx, mixed=True)
        else:
            dx = replace(dx, shared_scale=tuple(s.remap((), sources) for s in common_scales if sources)
                         + shared_factor_of(weight, identical & sources))
        # Read dw against the values' rows, first expressing the output probes in those rows.
        right = None if moments.empty else weights / math.sqrt(ms)
        in_rows = lost.mapped(moments, None, right)
        if in_rows is None:
            raise UnsupportedFirstStepError(op.kind, op,
                                            "the weighted sum cannot map its lost directions into source rows")
        sigma = cg * g.base_ms
        dw2 = lost.directed(in_rows, sigma, x2)
        size = over * targets
        magnitudes, contractions = lost.directed_bound(moments, sigma, x2, right)
        dw2 = cancelled(dw2.transpose(1, 0, 3, 2).reshape(size, size), magnitudes.T.ravel(), contractions)
        ms_w, dw_along = of_second(dw2, 0.0)
        dw = product_stat(sc, weights_tensor, g, scaled(x, math.sqrt(ms_w) / g.rms if g.rms else 0.0), rest)
        dw_lost = lost.Lost()
        dw_reason = None
        if ms_w > 0.0 and not in_rows.empty:
            gain = x.rms * math.sqrt(rest)
            base = np.kron(x2, sigma)
            dw_lost = lost.stored(in_rows, lambda a: gain * (a @ x2).transpose(0, 2, 1).reshape(-1, size, 1),
                                  gain ** 2 * base, gain ** 2 * dw2)
            if dw_lost is not None:
                _, dw_along = of_second(base, 0.0)
            else:
                dw_reason = "too many stored weight entries for lost directions"
        if ms_x == 0:
            dx_lost = lost.Lost()
        elif right is None:
            dx_lost = moments
        elif over > 1:      # dx loses W y^, over several sources not the values' own direction: no rule derives it
            dx_lost = lost.Unknown(refusal="a gradient whose orthogonality to the weighted sum (lost along W y^ by a "
                                   "read of several sources) is not derived")
        else:
            left = weights * w.rms
            dx_lost = lost.mapped(in_rows, left, None)
            if dx_lost is None:
                reason = "the weighted sum cannot map its lost directions onto the values"
            else:
                base = g.base_ms * ms_x * w.rms ** 2
                removed = dx_lost.removed_ms
                magnitude = abs(base)
                if in_rows.deficit is not None:
                    w_abs = np.abs(left)
                    magnitude += float(np.einsum("ij,jk,ik->i", w_abs, np.abs(in_rows.deficit), w_abs).mean())
                energy = nonnegative(base - removed, magnitude, 2 * targets + over + 5,
                                     "the weighted sum's value-gradient mean square")
                dx = scaled(dx, math.sqrt(energy) / dx.rms if dx.rms else 0.0)
            if has_zero_rows(x):
                dx_lost = None
                reason = "a zero-valued source row has no direction"
        dw = replace(dw, along=dw_along, lost=dw_lost, lost_reason=dw_reason)
        dx = replace(dx, along=dx_along, lost=dx_lost, lost_reason=reason)
        return tuple(scaled(d, scale if d.lost is not None and d.lost.stored else abs(scale)) for d in (dw, dx))
    return out, backward


WEIGHTED_SCALE_AT_MEAN = Stated(
    "weighted gradient scale at its mean",
    "without a derived law of the weights' quadratic variance w^T C w, the weighted gradient is read as Gaussian "
    "at its mean variance given any incoming shared scales")


def _weighted_scale(sc, w, scale, core, over):
    """Moments of sqrt(w^T C w) for the weights' derived draws."""
    from ..step_constants import GAUSSIAN_ROWS, chi_mean, fixed_values

    targets = len(core)
    samples = w.fixed_samples if w.value is None else None
    weights = samples if samples is not None else fixed_values(w, over * targets)
    if weights is not None:
        rows = weights.reshape(-1, targets) / w.rms
        q = np.einsum("ij,jk,ik->i", rows, core, rows)
        terms = np.einsum("ij,jk,ik->i", np.abs(rows), np.abs(core), np.abs(rows))
        q = nonnegative(q, terms, targets ** 2 + 2, "the weighted gradient's draw variance")
        mean = float(q.mean())
        if mean == 0:
            raise FirstStepRefused("the weighted gradient's draws have zero variance despite its positive second "
                                   "moment")
        return replace(scale, abs_mean=scale.rms * float(np.sqrt(q).mean()) / math.sqrt(mean),
                       kurt=float(np.mean(q ** 2)) / mean ** 2)
    if w.row == GAUSSIAN_ROWS and w.along.mean == 0 and w.along.cov is None:
        if np.array_equal(core, np.eye(targets)):
            return replace(scale, abs_mean=scale.rms * chi_mean(targets) / math.sqrt(targets), kurt=1 + 2 / targets)
        spectrum = nonnegative(np.linalg.eigvalsh(core), np.linalg.norm(core, ord=np.inf), targets ** 2 + 2,
                               "the weighted gradient covariance's eigenvalue")
        trace = spectrum.sum()
        if trace == 0:
            raise FirstStepRefused("the weighted gradient covariance has zero trace")
        spectrum /= trace

        def integrand(t):
            energy = 2 * spectrum * t * t
            return 2 * math.exp(-0.5 * np.log1p(energy).sum()) * float(np.sum(spectrum / (1 + energy)))

        # Integrate the Laplace transform's derivative by parts to avoid the subtraction at t = 0.
        rtol = 1e-9
        root, error, _, *failure = quad(integrand, 0, np.inf, epsabs=0.0, epsrel=rtol, full_output=True)
        if failure or not (0.0 < root < math.inf and error <= rtol * root):
            raise FirstStepRefused("the weighted gradient scale quadrature did not meet its relative error tolerance")
        root /= math.sqrt(math.pi)
        return replace(scale, abs_mean=scale.rms * root, kurt=1.0 + 2.0 * float(spectrum @ spectrum))
    sc.state(WEIGHTED_SCALE_AT_MEAN)
    return replace(scale, abs_mean=scale.rms, kurt=1.0)


VALUES, OVER = Input(1), Var("over_size")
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


def mix(weights, values):
    """torch-level weighted sum over the weights' last dim: weights (..., n), values (..., n, *rest), the leading dims
    broadcast (same count), -> (..., *rest). E.g. reading n residual streams: mix(a, X) with a (B, T, n), X (B, T, n,
    d); a per-query head sum over (query, key) scores: mix(w[:, :, None, :], scores) with scores (B, Tq, Tk, H)."""
    extra = values.dim() - weights.dim()
    w = weights.reshape(*weights.shape, *([1] * extra))
    return (w * values).sum(dim=weights.dim() - 1)


class Mix(BaseValue, Primitive):
    first_step_requires_lost = True
    kind = "mix"
    sums_operands = False
    unit_constant = False
    gradient_order = first_order
    equivariant = True                      # permuting copies jointly in the weights and values permutes the output
    assumes = (PRODUCT_CHANGE_MOMENTS,)
    output_factor = True

    def own_stated(self, op, assumptions=None):
        return super().own_stated(op, assumptions) + ((ORTHOGONAL_TERMS,) * (not coherent_sum(op, assumptions, OVER)))

    def keeps_entries(self, op):
        return False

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
        # coherent at init along some summed dims (weights and values share a random source or correlate along them,
        # `provenance`): a law-of-large-numbers sum over those (claims.WEIGHTED_SUM_COHERENT) of CLT sums over the rest;
        # otherwise orthogonal terms, CLT (claims.WEIGHTED_SUM_ORTHOGONAL)
        forward=If(INIT_COHERENT,
                   Sum(claim("WEIGHTED_SUM_COHERENT", size=COHERENT_SIZE, weight=X, x=VALUES, factor=K),
                       SumGains(Sub(OVER, COHERENT_SIZE), "independent")),
                   claim("WEIGHTED_SUM_ORTHOGONAL", size=OVER, weight=X, x=VALUES, factor=K)),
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

    def key_inputs(self, op):
        # with `keys`: per-query weights summed against per-pair values, the output keeps the values' keys
        return super().key_inputs(op) if op.attrs.get("keys") is None else (1,)

    def index_map(self, op):
        # with `keys`, the values at the key positions a weights' row shows are read (all, unrestricted)
        if op.attrs.get("keys") is None:
            return position_wise(op)
        return IndexMap((Map(keys="all"), shown_values(op.inputs[0])), None)

    def forward_sums(self, op):
        return (ForwardSum("forward", semantics.quantity(OVER, op), False),)

    def sum_rule(self, op, d):
        """sum_i w_i x_i over the summed dims (`product_sum`; orthogonal terms at init unless provenance finds them
        coherent); backward, the weights' sum_r g_r x_r over the values' other coordinates (and the keys) and the
        values' sum_k w_ik g_k over the targets, if any (`backward_sum`)."""
        w, x = op.inputs
        term = derived_factor(op, d) + d.trained(w.name) + d.trained(x.name)
        assumes = () if coherent_sum(op, d.assumptions, OVER) else (ORTHOGONAL_TERMS,)
        sums = (product_sum("forward", term, op, d, assumes),)
        if gradient_formed(op, d, 0):
            sums += (backward_sum("weights gradient", semantics.quantity(SUMMED, op), d),)
        if op.attrs["targets"] and gradient_formed(op, d, 1):
            sums += (backward_sum("values gradient", semantics.quantity(Var("targets_size"), op), d),)
        return sums

    def multiplicative_inputs(self, op):
        return ((1, 0),)

    def linear_inputs(self, op):
        return (0, 1)  # sum_i w_i x_i: bilinear in the weights and values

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

    def base_value(self, op, bases, graph):
        """One sum y = sum_i w_i x_i over n terms whose weights have a constant mean c given the values at init
        (`conditional_mean`): E[y | x] = c n mean_i x_i, so E y^2 >= c^2 n^2 E (mean_i x_i)^2: at least |c| n times the
        values' base where it bounds their mean over the summed dims (``Base.mean_over``); else not derived."""
        w, x = op.inputs
        over, base = op.attrs["over"], bases[1]
        if (op.attrs["targets"] or op.attrs.get("keys") is not None or base is None
                or base.side not in (EXACT, AT_LEAST) or not set(over) <= base.mean_over
                or any(d.base_size is None for d in over)):
            return None
        c = conditional_mean(w, x)
        return None if not c else Base(abs(c) * math.prod(d.base_size for d in over) * base.value, AT_LEAST)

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

    def upstream_stated(self, op, d, optimizer):
        # what `copy_backward`'s read "seen only up to a rescaling" rests on (a floored norm's)
        from ..onset import invariances
        found = provenance.cached(("invariances",), d.graph, lambda: invariances(d.graph))
        scaled = not op.attrs.get("targets") and SCALE in found.kinds[op.output.name]
        return tuple(found.relies[op.output.name]) if scaled else ()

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
        out = provenance.par_mul(xs[0], xs[1])                  # each term's parity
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
            out = provenance.own_mixed(out)
        return out

    def change_coherence(self, op, trained, assumptions, zero):
        if not provenance.grows(op.attrs["over"]):
            return None
        w, x = op.inputs
        derived = Coherence.ALIGNED if (trained[w.name] or trained[x.name]) else Coherence.INDEPENDENT
        reason = "dw ~ sum_r g_r x_r, dx ~ w g" if derived == Coherence.ALIGNED else "operands not trained"
        return provenance.ChangeCoherence(op.output.name, "activation_alignment", derived,
                                          rules.activation_alignment(op, assumptions), reason)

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
        """Orthogonal terms (CLT): sqrt(n) w x; correlations across positions multiply. Terms that share a source
        (streams that are copies) add coherently, up to sqrt(n) more."""
        (rw, pw), (rx, px) = xs
        return rw * rx * math.sqrt(ctx.numel(op.attrs["over"])) * ctx.factor(op), pw * px

    def first_step_reads_along(self, op, xs):
        streamed = _streamed(op, xs) and xs[1].along.cov is not None
        return frozenset((1, d.name) for d in op.attrs["over"]) if streamed else frozenset()

    def first_step(self, op, xs, y, sc):
        from ..along import INDEPENDENT, fixed_dims, structured
        from ..init_law import InitLaw
        from ..step_constants import StepRule, product_stat, scaled, shared_factor_of, undeclared_along, varies
        from ..use_kernels import Uses
        from . import of
        from .base import GatedStatistic
        if op.attrs.get("keys") is not None:
            raise FirstStepRefused("first-step coefficients of mix over pair values: the weights are shared over the keys")
        if _streamed(op, xs):
            producer = op.inputs[0].producer
            if op.attrs["targets"] and (producer is None or of(producer).mixing_bound(
                    producer, op.attrs["over"][0].name) is None):
                raise UnsupportedFirstStepError(self.kind, op, "streams mixed by weights whose sums over the sources "
                                                "are not bounded (`Primitive.mixing_bound`): the streams' coefficients "
                                                "vary per use, and a later normalisation's orthogonality reaches the "
                                                "mixing through them, which second moments do not carry")
            ctx = sc.ctx
            sc.state(STREAM_MOMENTS)
            out, backward = mixed_stream(sc, op, op.inputs, *xs, op.attrs["over"], op.attrs["targets"],
                                         ctx.numel(op.inputs[1].dims[len(op.attrs["over"]):]), ctx.factor(op))
            return StepRule(backward, rms=out.rms, abs_mean=out.abs_mean, kurt=out.kurt, uses=out.uses,
                            structured=True, fixed_directions=True, along=out.along, gated=out.gated, atom=out.atom,
                            row_atom=out.row_atom, random_gram=xs[1].random_gram, row=out.row)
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
        directed_weights = any(d.size.powers for d in op.inputs[1].dims[len(op.attrs["over"]):])
        # y_r = s Sum_i w_i x_ir over n independent terms (claim WEIGHTED_SUM_ORTHOGONAL): Gaussian, the correlation of two
        # uses is the product of the factors'; a single term is the product itself
        out = Uses(uw.within * ux.within, uw.across_matrix * ux.across_matrix)
        single = n == 1
        prefix = len(op.attrs["over"])
        source_axes = frozenset(i for i, d in enumerate(op.attrs["over"]) if not d.size.powers)
        rest_map = tuple((i, i + prefix) for i, d in enumerate(op.output.dims) if not d.size.powers)
        rest_axes = frozenset(j for _, j in rest_map)
        mapped = "values_order" not in op.attrs
        summed = tuple(i + prefix for i, d in enumerate(op.output.dims) if sc.ctx.size(d) > 1) if mapped else None
        axis_map = tuple((i, i) for i in source_axes)
        value_scale = shared_factor_of(x, identical_axes(x.along, op.inputs[1].dims, sc.ctx)) if mapped else ()
        weight_axes = rest_axes | identical_axes(w.along, op.inputs[0].dims, sc.ctx)
        weight_scale = shared_factor_of(w, weight_axes) if mapped else ()
        centred = not structured(x.along) and x.along.mean == 0
        uniform = _uniform(op, sc.ctx)
        value_op = op.inputs[1].producer
        independent = (value_op is not None and of(value_op).applies_matrix and sc.provenance is not None
                       and sc.ctx.init_law == InitLaw.GAUSSIAN and draws.private(value_op, sc.provenance, (op.inputs[0],)))
        orthogonal = (mapped and centred and directed_weights and not fixed_dims(op.output.dims)
                      and independent)
        probe_key = op.output.name, sc.layer

        def backward(g):
            moments = g.lost
            directed = lost.only_if_empty(moments) is None
            if directed_weights and directed and (not orthogonal or moments is None or moments.own_only
                                                  or moments.stored or moments.psi.shape[1:] != (1, 1)):
                reason = g.lost_reason or ("the value-probe Gram is underived" if not orthogonal
                                           else "missing row moments")
                raise UnsupportedFirstStepError(self.kind, op, f"{op.output.name}: a gradient whose lost directions "
                                                f"for the weighted sum are not derived ({reason})")
            if directed_weights and directed and fixed_over:
                raise GatedStatistic(self.kind, op, "lost directions for the weighted sum are not derived "
                                                    "with unconditioned weights")
            if directed and (not directed_weights or source_axes):
                raise UnsupportedFirstStepError(self.kind, op, "lost directions for the weighted sum are not derived")
            shared = tuple(s.remap(rest_map, source_axes) for s in g.shared_scale) if mapped else ()
            dw = product_stat(sc, op.inputs[0], g, x, rest, shared=shared + value_scale, summed=summed,
                              axis_map=axis_map)
            dx = product_stat(sc, op.inputs[1], g, w, shared=shared + weight_scale)
            along = None if structured(g.along) else INDEPENDENT
            dw, dx = replace(dw, along=along), replace(dx, along=along)
            if directed_weights and directed:
                sc.state(ORTHOGONAL_VALUE_PROBES)
                one = np.ones((1, 1))
                projection = lost.Projection(moments, g.base_ms * one, one, one)
                transverse = g.rms ** 2
                variance = (1 - 1 / n) * transverse + projection.shares().item() / n
                gain = x.rms * math.sqrt(rest)
                dw = scaled(dw, gain * math.sqrt(variance) / dw.rms if dw.rms else 0.0)
                # Keep the output's base projection shared when the two adjoints meet upstream.
                shared = projection.keyed_probe((*probe_key, 0))
                for_weights = replace(shared, deficit=np.array([[transverse - variance]]))
                for_values = replace(shared, deficit=moments.deficit, own_only=True)
                # Subtract each implicit isotropic base's variance along the shared probe.
                dw_lost = lost.with_uncorrelated(for_weights, (*probe_key, 1), one, -transverse)
                dx_lost = lost.with_uncorrelated(for_values, (*probe_key, 2), one, -g.base_ms)
                dw = replace(dw, lost=lost.scaled(dw_lost, gain), lost_reason=None)
                dx = replace(dx, lost=lost.scaled(dx_lost, w.rms), lost_reason=None)
            return scaled(dw, abs(s)), scaled(dx, abs(s))

        # claim COEFFICIENT_GRADIENT: dw_i = s Sum_r g_r x_ir over the values' other coordinates; claim WEIGHTED_SUM_VJP:
        # dx_ir = s w_i g_r
        return StepRule(backward,
                        abs_mean=abs(s) * w.abs * x.abs if single else None, kurt=w.kurt * x.kurt if single else 3.0,
                        uses=out, gated=True if fixed_over and varies(w) and not uniform else None,
                        random_gram=x.random_gram, structured=True,
                        along=INDEPENDENT if centred else undeclared_along(xs))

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
        from ..validate import SMALL_SIZES, ConformanceCase, powered_seeds
        # 9 seeds needed (the mixing weights' gradient), the first-step rows splitting the level further
        return ConformanceCase(graph=_conformance_graph, allowance=SMALL_SIZES, axes=("width",),
                               optimizers=("adam", "muon"),
                               kwargs=(("base", {"vocab": 64, "d": 32, "n": 4, "m": 32}), ("ratios", (1, 2, 4, 8)),
                                       ("batch", 2), ("seq", 4), ("seeds", powered_seeds(9)),
                                       ("gradient_scale", "init")))


def _conformance_graph() -> Graph:
    """Weights from a learned linear (one per term), values from another, mixed over a fixed n, read out."""
    g = Graph()
    vocab, d, n, m = g.dim("vocab"), g.dim("d", width=1), g.dim("n"), g.dim("m", width=1)
    x = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False)
    w = g.act(g.linear(x, n, "W_w"), "sigmoid", name="weights")
    v = g.linear(x, (n, m), "W_v")
    y = g.mix(w, v, n, "mix")
    g.loss(g.linear(g.norm(y, "ln_y", gain=False), vocab, "head"), CROSS_ENTROPY)
    return g
