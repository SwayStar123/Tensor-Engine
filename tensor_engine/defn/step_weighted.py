"""Weighted sums over feature axes. A covariance on the contracted coordinates
contributes the cross terms; a product without a bound axis is a one-source write."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from ..along import Along, cancelled, fluctuation, of_second
from ..assumptions import Stated
from ..errors import FirstStepRefused
from ..primitives.base import UnsupportedFirstStepError, weights_logits
from . import contractions, term


STREAM_MOMENTS = Stated(
    "stream second moments",
    "a weighted sum over a fixed-size axis whose values are correlated along it (copies, mixed streams) is read from "
    "second moments: weights independent of the values' coordinates (they read them through a fresh map's "
    "contraction: the width limit), entries' moments along fixed axes separable from those across uses "
    "(`along.Along`: exact for copies and independent entries), a sum of several terms Gaussian, and the gradient of "
    "a normalised read orthogonal to it at each use with the ratio of expectations over the weights for its "
    "projection (exact for copies)")


@dataclass(frozen=True)
class Product:
    weight: term.Input
    value: term.Input
    over: tuple
    targets: tuple
    rest: tuple

    def correlated(self, xs):
        w, x = xs[self.weight.index].along, xs[self.value.index].along
        return (all(not d.size.powers for d in self.over + self.targets)
                and all(d.size.powers for d in self.rest)
                and w is not None and w.mean is not None and x is not None and x.mean is not None
                and (x.cov is not None or all(d.extent == 1 for d in self.over) or bool(self.targets)))

    def apply(self, op, xs, sc, scale):
        n = sc.ctx.numel
        return mixed_stream(sc, op, xs[self.weight.index], xs[self.value.index],
                            n(self.over), n(self.targets), n(self.rest), scale)


def product(out, w, x):
    over = contractions.summed(out) if isinstance(out, term.Ein) else ()
    targets = [l for l in w.labels if l not in x.labels and l in out.labels]
    rest = [l for l in x.labels if l not in w.labels and l in out.labels]
    return Product(w, x, *(tuple(l.dim for l in axes if l.sort == term.FEATURE)
                          for axes in (over, targets, rest)))


def reads(out, op, xs):
    if isinstance(out, term.Fold) and isinstance(out.step, term.Co) and out.step.fn == "add":
        left = out.step.args[0]
        if isinstance(left, term.Ein):
            return frozenset((out.stream.index, l.dim.name) for l in contractions.summed(left))
    if isinstance(out, term.Co) and out.fn == "mul" and isinstance(out.args[0], term.Ein):
        contraction = out.args[0]
        w, x = contraction.args
        if isinstance(w, term.Input) and isinstance(x, term.Input) and not any(l.sort == term.KEY for l in out.labels):
            axes = product(contraction, w, x)
            if eligible(op, axes, xs) and xs[x.index].along.cov is not None:
                return frozenset((x.index, dim.name) for dim in axes.over)
    return frozenset()


def eligible(op, axes, xs):
    return "values_order" not in op.attrs and axes.correlated(xs)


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


def _uniform(op, ctx) -> bool:
    """Whether the weights are a map of their logits (`Primitive.logits`: the producer's own input, so no op between
    adds per-use noise, as a dropout would) whose init scale vanishes: uniform weights in the limit."""
    from ..step_constants import vanishing
    weights = op.inputs[0]
    logits = weights_logits(weights)
    return logits is not None and logits in weights.producer.inputs and vanishing(ctx, logits)


def weighted(d, contraction):
    from ..step_constants import StepRule, product_stat, scaled, varies
    from ..use_kernels import Uses
    op, xs, sc = d.op, d.xs, d.sc
    axes = product(contraction, *contraction.args)
    if any(l.sort == term.KEY for l in contraction.labels):
        raise FirstStepRefused("first-step coefficients of mix over pair values: the weights are shared over the keys")
    if eligible(op, axes, xs):
        from ..primitives import of
        producer = op.inputs[0].producer
        if axes.targets and (producer is None or of(producer).mixing_bound(
                producer, axes.over[0].name) is None):
            raise UnsupportedFirstStepError(op.kind, op, "streams mixed by weights whose sums over the sources "
                                            "are not bounded (`Primitive.mixing_bound`): the streams' coefficients "
                                            "vary per use, and a later normalisation's orthogonality reaches the "
                                            "mixing through them, which second moments do not carry")
        ctx = sc.ctx
        sc.state(STREAM_MOMENTS)
        out, backward = axes.apply(op, xs, sc, ctx.factor(op))
        return StepRule(backward, rms=out.rms, abs_mean=out.abs_mean, kurt=out.kurt, uses=out.uses,
                        structured=True, along=out.along, gated=out.gated, atom=out.atom,
                        row_atom=out.row_atom, random_gram=xs[1].random_gram)
    if axes.targets:
        raise FirstStepRefused("first-step coefficients of mix with target dims: each value feeds every target")
    w, x = xs
    s = sc.ctx.factor(op)
    n = sc.ctx.numel(axes.over)
    rest = sc.ctx.numel([l.dim for l in contractions.summed(d.adjoint[0]) if l.sort == term.FEATURE])
    uw, ux = sc.uses_of(w), sc.uses_of(x)
    # weights over a fixed number of values that vary per use weigh each use's mean square (`Stat.gated`) unless
    # their logits' init scale vanishes (uniform weights in the limit); a random Gram reaches the output through the
    # values only (the weights' noise is the gate's)
    fixed_over = not any(d.size.powers for d in axes.over)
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


def write(d, left, right):
    """Split the cotangent at the addition, then apply both weighted-sum adjoints."""
    from ..step_constants import StepRule, mix_uses, sum_flags, sum_kurtosis, summand_gradient
    from ..along import sum_rms, summand_cosines, summed
    op, xs, sc = d.op, d.xs, d.sc
    if any(x.along is None or x.along.mean is None for x in xs):
        raise UnsupportedFirstStepError(op.kind, op, "an operand's second moments along the streams are not "
                                                   "derived")
    sc.state(STREAM_MOMENTS)
    stream, mixing = left.args
    carry = product(left, mixing, stream)
    branch = product(right, *right.args)
    mixed, mix_back = carry.apply(op, xs, sc, 1.)
    written, write_back = branch.apply(op, xs, sc, sc.ctx.factor(op))
    parts = [(mixed, mixed.rms ** 2), (written, written.rms ** 2)]
    along = [(x.along, x.rms) for x, _ in parts]
    cosines = summand_cosines(along)

    def backward(g):
        signals = {}
        for node, pull, cosine in zip((carry, branch), (mix_back, write_back), cosines):
            signals[node.weight.index], signals[node.value.index] = pull(summand_gradient(g, cosine))
        return tuple(signals[i] for i in range(len(xs)))

    return StepRule(backward, rms=sum_rms(along), kurt=sum_kurtosis(mixed, written),
                    uses=mix_uses(sc, parts), structured=True, along=summed(along, sc.ctx.numel(carry.targets)),
                    **sum_flags([mixed, written]))
