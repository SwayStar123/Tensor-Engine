"""Entrywise changes. Each adjoint is an incident signal times its local multiplier.
An affine multiplier in a shared Gaussian parameter must be combined before taking moments."""
from __future__ import annotations

import math
from dataclasses import replace
from fractions import Fraction

import numpy as np

from ..along import INDEPENDENT, Along, checked_entries, fixed_dims, structured, summand_cosines
from ..errors import DerivationError, FirstStepRefused
from ..primitives.base import entry_ceiling, entry_floor, mapped_parameter, refuse_unknown_gain, weight_std
from ..step_constants import (Column, GradientLaw, Stat, StepRule, dense_columns, mix_uses, scaled, sum_flags,
                              sum_kurtosis, summand_gradient, summand_scales)
from . import structure, term as t
from .mask import Inverted


def dense_gradient(op, sc, x, g, uses, factor=1., **population):
    """The parameter tangent multiplies the indicated source entry at every broadcast use."""
    return GradientLaw(sc.ctx.numel(op.param.shape), dense_columns(1, uses, x), sc.ctx.multiplier(op) * factor,
                       g, uses, False, x, corr=sc.pair_correlation(x), coherence=sc.coherence(op, x, g), **population)


def constant_gradient(op, sc, g, positions, uses, stored=0., **population):
    ones = Stat(1., 1., 1., 1., 1., sc.constant_uses(positions), positions=positions)
    return GradientLaw(sc.ctx.numel(op.param.shape), (Column(1, uses, uses ** 0.5),), sc.ctx.multiplier(op),
                       g, uses, False, ones, stored, coherence=None if g.rms == 0 else sc.coherence(op, ones, g),
                       **population)


def broadcast_uses(op, x, sc):
    return sc.uses(op, x) * sc.ctx.numel(op.output.dims) / sc.ctx.numel(op.param.shape)


def independent_sum(op, sc, parts, *, factor=None):
    """Energy addition, including the cross term when the means on the fixed coordinates are known."""
    from ..along import elementwise_size, sum_rms, summed
    energies = [(x, x.rms ** 2) for x in parts]
    uses = mix_uses(sc, energies) if sum(e for _, e in energies) > 0 else None
    scales = None
    if any(x.random_gram for x in parts):
        names = [x.name for x in op.inputs]
        if factor is None:
            scales = summand_scales(sc.ctx, names)
        elif sc.ctx.factor_scale is not None:
            scales = summand_scales(sc.ctx, names, sc.ctx.factor_scale(op))
    moments = dict(kurt=sum_kurtosis(*parts), uses=uses, **sum_flags(parts, scales, sc.ctx))
    if factor is not None:
        return StepRule(lambda g: (g, scaled(g, factor)), **moments)
    along = [(x.along, x.rms) for x in parts]
    means = [None if a is None else a.mean for a, _ in along]
    rms = sum_rms(along) if None not in means and any(means) else None
    cosines = summand_cosines(along)
    size = elementwise_size(op, [a for a, _ in along], sc.ctx)
    return StepRule(lambda g: tuple(summand_gradient(g, c) for c in cosines),
                    structured=True, along=summed(along, size), rms=rms, **moments)


def scale(d):
    if "table_value" in d.op.attrs:
        raise FirstStepRefused(f"scale {d.op.output.name}: fixed table statistics are not implemented")
    x, = d.xs
    f = d.scalar(0)[0] if isinstance(d.out.args[0], t.Input) else d.sc.ctx.factor(d.op)
    along = x.along
    if f < 0 and along is not None and along.mean:
        along = replace(along, mean=-along.mean)
    return StepRule(lambda g: (scaled(g, f),), abs_mean=abs(f) * x.abs, kurt=x.kurt,
                    inherit=True, structured=True, along=along)


def residual(d):
    if isinstance(d.out.step, t.Co) and d.out.step.fn == "mul":
        raise FirstStepRefused(f"first-step coefficients of {d.op.output.name}: a normalised residual")
    a, b = d.xs
    k, _ = d.scalar(1)
    return independent_sum(d.op, d.sc, (a, scaled(b, k)), factor=k)


def product(d, over=(), **flags):
    """Independent product, possibly contracted. Each adjoint reads the opposite factor and
    sums exactly the labels missing from the differentiated operand."""
    from ..along import elementwise_size, product as along_product
    from ..step_constants import product_stat
    from ..use_kernels import Uses
    op, xs, sc = d.op, d.xs, d.sc
    a, b = xs
    ua, ub = sc.uses_of(a), sc.uses_of(b)
    uses = Uses(ua.within * ub.within, ua.across_matrix * ub.across_matrix)
    incident = [d.adjoint[i] for i in range(len(xs))]
    factors = [xs[edge.args[1].index] for edge in incident]
    counts = [sc.ctx.numel(dims) if (dims := d.summed(i)) else 1 for i in range(len(xs))]
    factor = abs(d.scale(0)) if over else 1.
    single = not over or sc.ctx.numel(over) == 1

    def backward(g):
        size = None if over else elementwise_size(op, (g.along, a.along, b.along), sc.ctx)
        signals = []
        for to, other, count in zip(op.inputs, factors, counts, strict=True):
            signal = product_stat(sc, to, g, other, count)
            if over:
                signal = scaled(signal, factor)
            else:
                # <g b, a> = <g, a b>: the removed direction becomes oblique.
                signal = replace(signal, along=along_product(g.along, other.along, size), oblique=g.projected)
            signals.append(signal)
        return tuple(signals)

    along = None if over else along_product(a.along, b.along, elementwise_size(op, (a.along, b.along), sc.ctx))
    return StepRule(backward, abs_mean=factor * a.abs * b.abs if single else None,
                    kurt=a.kurt * b.kurt if single else 3., uses=uses, structured=not over, along=along, **flags)


def draw(op, x, sc, noise, labels):
    from ..step_constants import StepRule
    from ..use_kernels import Uses
    import numpy as np

    if not sc.ctx.training:
        return StepRule(lambda g: (g,), abs_mean=x.abs, kurt=x.kurt, inherit=True)
    if noise.labels != labels:
        raise FirstStepRefused("first-step coefficients of dropout with one mask per example: the mask scales a whole "
                               "example's gradient at once, so the gradient entries are not independent given the mask")
    if op.inputs[0] in sc.ctx.notes:
        raise FirstStepRefused("first-step coefficients of dropout on attention probabilities: attend reads the "
                               "softmax's weights (`ctx.notes`), not the dropped ones")
    q = 1.0 - (noise.law.rate(sc.ctx) if callable(noise.law.rate) else noise.law.rate)

    def masked(stat):
        """m x / q with independent per-coordinate masks (claim DROPOUT_FORWARD): the second moment is divided by q, the
        fourth by q^3 (kurtosis / q), E|y| = E|x|; the covariance of two uses is unchanged, so against the variances
        (each divided by q) it is multiplied by q, and each position's variance stays its share."""
        u = sc.uses_of(stat)
        within = q * u.within + (1.0 - q) * np.diag(np.diag(u.within))
        across = q * u.across_matrix
        return replace(stat, rms=stat.rms / math.sqrt(q), abs_mean=stat.abs, kurt=stat.kurt / q, rho=q * stat.rho,
                       rho_across=q * (stat.rho if stat.rho_across is None else stat.rho_across),
                       uses=Uses(within, across), score_rows=None)
    out = masked(x)
    return StepRule(lambda g: (masked(g),), abs_mean=out.abs_mean, kurt=out.kurt, uses=out.uses,
                    **({} if q == 1 else _dropped(x, q)))


def _dropped(x, kept: float) -> dict:
    """A mask's atoms: entries at 0 on top of the input's per-entry mass, no floor; a row at its atom stays there only
    as the zero row (floor 0)."""
    from ..step_constants import PointMass
    held = 0.0 if x.atom is None else x.atom.mass
    return {"atom": PointMass(1.0 - kept * (1.0 - held), zero=x.atom is None or x.atom.zero),
            "row_atom": None if x.row_atom is None else PointMass(x.row_atom.mass, zero=x.row_atom.zero)}


def image(op, xs, sc, node):
    from ..constants import (act_abs, act_corr_map, act_derivative_abs, act_derivative_kurtosis, act_derivative_rms,
                             act_kurtosis, act_moment)
    from ..step_constants import PointMass, StepRule, mapped_signal, mapped_uses
    fn, r = node.fn, xs[0].law().rms
    z, hd = sc.uses_of(xs[0]), act_corr_map(fn, r, derivative=True)

    def backward(g):
        # the backward map multiplies by fn'(x), independent of the gradient: ms x E fn'(z)^2, mean |.| x E |fn'(z)|,
        # kurtosis x the kurtosis of fn'(z), z ~ N(0, r^2); the correlation of two uses' gradients is multiplied by that of
        # their fn' factors (Mehler's map of the derivative), so a shared (mean) gradient keeps (E fn')^2 / E fn'^2 = hd(0)
        return (replace(mapped_signal(sc, g, z, hd, act_derivative_rms(fn, r), g.abs * act_derivative_abs(fn, r),
                                      g.kurt * act_derivative_kurtosis(fn, r)),
                        along=_derivative_along(hd, correlation, g.along), **radial(g)),)
    # the output's correlation across uses is the activation's Mehler map of its input's, and so is that of its
    # entries along fixed axes, about the activation's mean
    activation = structure.activation(node)

    def radial(g):
        # (g o f'(x)) . x = g . f(x) for a positively homogeneous f, whose f'^2 and x^2 are independent (f' reads
        # the sign): the share is kept exactly, its lost direction now f(x)'s (oblique) unless f is the identity;
        # another activation's share is not derived
        if not g.projected:
            return {}
        if activation.scale != "homogeneous":
            return {"radial": None}
        return {"radial": g.radial, "oblique": g.oblique or not activation.preserves_values}
    h, correlation = act_corr_map(fn, r), _input_correlation(xs[0].along)
    # an odd activation of a centred Gaussian has mean zero exactly
    mean = 0.0 if activation.odd else act_moment(fn, 1, r) / math.sqrt(act_moment(fn, 2, r))
    # each input atom moves to f(its value): an RMS floor f(0)^2 from an atom at 0, else 0; a zero piece
    # adds its Gaussian mass under the input law to the entries' (`Stat.atom`); a gated statistic keeps its
    # per-use factors
    at_zero = float(activation.numpy(np.zeros(()))) ** 2
    atom, row_atom = (None if a is None else replace(a, floor=at_zero if a.zero else 0.0,
                                                     zero=a.zero and not at_zero)
                      for a in (xs[0].atom, xs[0].row_atom))
    if activation.zero_pieces and r > 0:
        share = sum(0.5 * (math.erf(hi / (r * math.sqrt(2))) - math.erf(lo / (r * math.sqrt(2))))
                    for lo, hi in activation.zero_pieces)
        held = 0.0 if atom is None else atom.mass
        atom = PointMass(held + (1.0 - held) * share, zero=atom is None or atom.zero)
    return StepRule(backward, abs_mean=act_abs(fn, r), kurt=act_kurtosis(fn, r), uses=mapped_uses(z, h),
                    structured=True, along=_forward_along(xs[0].along, correlation, h, mean), atom=atom,
                    row_atom=row_atom)


_UNDERIVED = object()


def _input_correlation(along):
    """The correlation of an activation's zero-mean input entries along its fixed axes, for its Mehler maps (None:
    independent); `_UNDERIVED` where it is not derived, the entries have a derived nonzero mean (the maps read zero-mean
    inputs; a mean not derived is read zero, as the rule reads its input) or unequal variances."""
    if along is None or along.mean:
        return _UNDERIVED
    if along.cov is None:
        return None
    if not np.allclose(np.diag(along.cov), 1.0, rtol=0.0, atol=1e-12):
        return _UNDERIVED
    return along.cov


def _forward_along(along, correlation, h, mean):
    """The output's along: independent entries stay independent (their mean the activation's of a zero-mean input, not
    derived for a nonzero one); correlated ones take the Mehler map of their correlation, less its value at 0 (the
    squared mean, read from the same map: uncorrelated entries keep covariance exactly 0)."""
    if along is None:
        return None
    if along.cov is None:
        return Along() if along.mean else Along(mean)
    if correlation is _UNDERIVED:
        return None
    second, squared = h(correlation), h(0.0)
    np.fill_diagonal(second, 1.0)
    return Along(math.copysign(math.sqrt(squared), mean), second - squared)


def _derivative_along(hd, correlation, g):
    """The along of fn'(x) g: independent where g's entries are (the factors are independent of g), else g's
    covariance times the factors' Mehler map of the input's correlation (independent inputs: their mean, hd(0))."""
    if g is None:
        return None
    if g.cov is None:
        return INDEPENDENT
    if correlation is _UNDERIVED:
        return None
    size = len(g.cov)
    factor = hd(np.eye(size) if correlation is None else correlation)
    np.fill_diagonal(factor, 1.0)
    return Along(0.0, factor * g.cov)


def shift(op, x, sc, constant):
    from ..along import Along, elementwise_size, sum_rms, summand_cosines, summed
    from ..step_constants import Stat, StepRule, affine_gaussian_moments, enclosed_midpoint, folded_mean, mix_uses
    from ..step_constants import raised, summand_gradient
    c = constant
    ms = x.rms ** 2
    positions = x.positions
    const = Stat(abs(c), 1.0, abs(c), 1.0, uses=sc.constant_uses(positions), positions=positions)
    uses = mix_uses(sc, [(x, ms), (const, c * c)]) if ms + c * c > 0 else None
    # x's mean (`Along.mean`, per RMS; else +-E|x| for a sign-definite x) shifts its law; a Gaussian Stat
    # (abs_mean None) without one is N(0, ms) by `Stat`'s convention; else E x is only bounded by E|x|
    floor, ceiling = entry_floor(op.inputs[0]), entry_ceiling(op.inputs[0])
    signed = x.along.mean * x.rms if x.along is not None and x.along.mean is not None else \
        x.abs if floor else -x.abs if ceiling else None
    derived = signed is not None
    m = min(max(signed / x.rms, -1.0), 1.0) if derived and x.rms else 0.0
    mu, sd = m * x.rms, x.rms * math.sqrt((1 - m) * (1 + m))
    gaussian = x.abs_mean is None and math.isclose(x.kurt, affine_gaussian_moments(m, 1.0, sd / x.rms)[2]
                                                   if x.rms else 1.0)
    # y = x + c (claim ADD_BACKWARD for the gradient: it passes unchanged): E|y| exact under x's carried law
    if c == 0:
        abs_mean = x.abs
    elif ms == 0:
        abs_mean = abs(c)
    elif gaussian:
        abs_mean = folded_mean(c + mu, sd)
    elif floor if c > 0 else ceiling:    # x on c's side: |x + c| = |x| + |c|
        abs_mean = x.abs + abs(c)
    else:   # ||x| - |c|| <= |x + c| <= |x| + |c| for any law of x; E|x + c| >= |E x + c| (Jensen) where E x is derived
        low = max(abs(x.abs - abs(c)), abs(mu + c) if derived else 0.0)
        abs_mean = enclosed_midpoint(f"{op.output.name}: E|x + c| of an input whose law is carried only by its RMS, "
                                     f"E|x| and kurtosis ({x.kurt:g})", low, x.abs + abs(c))
    # E y^2 = ms + c^2 + 2 c E x; E y^4 = E x^4 + 4 c E x^3 + 6 c^2 ms + 4 c^3 E x + c^4, E x^3 enclosed by
    # Cauchy-Schwarz: Cov(x, x^2)^2 <= Var x Var x^2 around E x ms (|E x x^2| <= sqrt(ms E x^4) without E x)
    fourth = x.kurt * ms ** 2
    spread = 0.0 if derived or gaussian else 2 * abs(c) * x.abs
    power = ms + c * c + 2 * c * mu
    if c == 0:
        kurt = x.kurt
    elif power - spread <= 0:
        raise FirstStepRefused(f"{op.output.name}: x + c may vanish (E y^2 down to {power - spread:g}): its "
                               "kurtosis is undefined")
    elif gaussian:
        kurt = affine_gaussian_moments(c + mu, 1.0, sd)[2] / power ** 2
    else:
        centre = fourth + 4 * c * mu * ms + 6 * c * c * ms + 4 * c ** 3 * mu + c ** 4
        third = sd * sd * max(fourth - ms * ms, 0.0) if derived else ms * fourth
        reach = 4 * abs(c) * math.sqrt(third) + 2 * c * c * spread
        kurt = enclosed_midpoint(f"{op.output.name}: the kurtosis of x + c for an input whose law is carried only "
                                 f"by its moments to order 4", (centre - reach) / (power + spread) ** 2,
                                 (centre + reach) / (power - spread) ** 2)
    # x and a deterministic constant (mean sign(c), no fluctuation): second moments along fixed axes add
    parts = [(x.along, x.rms), (Along(math.copysign(1.0, c)), abs(c))]
    along = summed(parts, elementwise_size(op, (x.along,), sc.ctx))
    # a derived mean of x adds its cross term 2 c E x to the mean square
    rms = sum_rms(parts) if x.along is not None and x.along.mean is not None else None
    cosine = summand_cosines(parts)[0]

    def backward(g):                    # x is one summand of the output, along which g's radial share is
        return (summand_gradient(g, cosine),)
    # a shift keeps a gated statistic's per-use factors (`Stat.gated`) and raises an atom's floor by c^2
    return StepRule(backward, abs_mean=abs_mean, kurt=kurt, uses=uses, structured=True, along=along, rms=rms,
                    **raised(x, c * c))


def _random_bias_along(op, x, std: float, ctx):
    """The along of x + b for a zero-mean b of entry std ``std``, independent per coordinate of its own dims and
    shared along the output's other fixed axes: second moments add (x's mean diluted)."""
    out_fixed = fixed_dims(op.output.dims)
    shared = [d for d in out_fixed if d not in op.param.shape]
    if not structured(x.along) and not shared:
        mean = x.along.mean
        return Along(None if mean is None else mean * x.rms / math.hypot(x.rms, std))
    size = math.prod(ctx.size(d) for d in out_fixed)
    if x.along is None or x.along.mean is None or not checked_entries(size):
        return None
    grid = np.indices([ctx.size(d) for d in out_fixed]).reshape(len(out_fixed), -1)
    own = grid[[i for i, d in enumerate(out_fixed) if d not in shared]]
    same = np.all(own[:, :, None] == own[:, None, :], axis=0).astype(float)      # entries sharing b's coordinate
    ms = x.rms ** 2 + std ** 2
    second = (x.rms ** 2 * x.along.second(size) + std ** 2 * same) / ms
    mean = x.along.mean * x.rms / math.sqrt(ms)
    return Along(mean, second - mean ** 2)


def translate(op, x, sc):
    from ..primitives.bias import _init_std
    from ..step_constants import raised
    stored, std = _init_std(op, sc.ctx)
    uses = broadcast_uses(op, x, sc)

    def gradient(g):
        return constant_gradient(op, sc, g, x.positions, uses, stored)

    if not std:
        return StepRule(lambda g: (g,), abs_mean=x.abs, gradient=gradient, kurt=x.kurt, inherit=True,
                        structured=True, along=x.along, atom=x.atom, row_atom=x.row_atom)
    b = Stat(abs(std), 1.0, uses=sc.constant_uses(x.positions), positions=x.positions)
    cosine = summand_cosines([(x.along, x.rms), (Along(0.), abs(std))])[0]
    return StepRule(lambda g: (summand_gradient(g, cosine),), gradient=gradient, kurt=sum_kurtosis(x, b),
                    uses=mix_uses(sc, [(x, x.rms ** 2), (b, std ** 2)]), structured=True,
                    along=_random_bias_along(op, x, std, sc.ctx), **raised(x, std * std))


def diagonal(op, x, y, sc):
    refuse_unknown_gain(op)
    w = y[0] / x.rms if x.rms else 0.

    def gradient(g):
        init = sc.ctx.init_scale(op)
        if init is not None:
            init *= sc.ctx.multiplier(op)
        derivative = mapped_parameter(op.attrs["parameter_map"], init)[1] if "parameter_map" in op.attrs else 1.
        return dense_gradient(op, sc, x, g, broadcast_uses(op, x, sc), derivative)
    return StepRule(lambda g: (scaled(g, w),), gradient=gradient, kurt=x.kurt, inherit=True,
                    structured=True, along=x.along)


def _root_mean(ma: float, mb: float, s: float) -> float:
    """E sqrt(m(w)), m(w) = (1 - w)^2 ma + w^2 mb, w ~ N(0, s^2): closed where one of ma, mb, s is 0, else the midpoint of the
    core's enclosure (`gauss_quad.expectations`) accepted by `step_constants.enclosed_midpoint`."""
    from ..constants import MOMENT_TOLERANCE
    from ..errors import FirstStepRefused
    from ..gauss_quad import Program, expectations
    from ..step_constants import enclosed_midpoint, folded_mean
    if ma + mb == 0:
        return 0.0
    if s == 0:
        return math.sqrt(ma)
    if mb == 0:
        return math.sqrt(ma) * folded_mean(1.0, s)
    if ma == 0:
        return math.sqrt(mb) * folded_mean(0.0, s)
    top = max(ma, mb)       # sqrt(top) E sqrt(((1 - s Z)^2 pa + (s Z)^2 pb)): positive, scaled to O(1), continuous at 0
    pa, pb = Fraction(ma) / Fraction(top), Fraction(mb) / Fraction(top)
    b = Program()
    z = b.scaled(Fraction(s), b.var())
    out = b.sqrt(b.add(b.scaled(pa, b.sq(b.sub(b.rat(1), z))), b.scaled(pb, b.sq(z))))
    try:
        (low, high), = expectations(b, [out], s * math.sqrt(float(pa + pb)), tolerance=MOMENT_TOLERANCE)
    except DerivationError as error:
        raise FirstStepRefused(f"a lerp's E|out| at ma {ma:g}, mb {mb:g}, s {s:g}: {error}") from error
    return math.sqrt(top) * enclosed_midpoint(f"a lerp's E|out| at ma {ma:g}, mb {mb:g}, s {s:g}", low, high)


def affine_mixture(d):
    from ..use_kernels import mean_offdiagonal
    from ..step_constants import affine_gaussian_moments, gaussian_moment, population_gradient
    op, xs, sc = d.op, d.xs, d.sc
    slopes = [d.scalar(i) for i in range(len(xs))]
    a, b = xs
    ctx = sc.ctx
    s = weight_std(op, ctx)                                           # the weight's init std (`predict`)
    ma, mb = a.rms ** 2, b.rms ** 2
    # a + w (b - a) with w independent of a, b: E out^2 = (1 + s^2) ma + s^2 mb (as `predict`); the gradient to a is
    # (1 - w) g, to b is w g (claim LERP_BACKWARD), the weight's is Sum g (b - a) (claim GAIN_PARAM_GRADIENT)
    gains = [alpha * alpha + beta * beta * s * s for alpha, beta in slopes]
    uses = mix_uses(sc, [(a, gains[0] * ma), (b, gains[1] * mb)]) if ma + mb > 0 else None
    # given w, an output entry is Gaussian of mean square m(w) = (1 - w)^2 ma + w^2 mb (a, b independent Gaussians), w
    # Gaussian over the entries: E|out| = sqrt(2/pi) E sqrt(m(w)), E out^4 = 3 E m(w)^2 (a scale mixture, not a Gaussian)
    abs_mean = math.sqrt(2 / math.pi) * _root_mean(ma, mb, s)
    # m(w) = ma - 2 ma w + (ma + mb) w^2, squared and averaged by the Gaussian moments of w
    # Coefficients of the conditional variance sum_i ms_i (alpha_i + beta_i w)^2.
    squares = [(a0 ** 2, 2 * a0 * b0, b0 ** 2) for a0, b0 in slopes]
    m_w = tuple(sum(ms * c[j] for ms, c in zip((ma, mb), squares)) for j in range(3))
    m2 = sum(ci * cj * gaussian_moment(i + j, s) for i, ci in enumerate(m_w) for j, cj in enumerate(m_w))
    kurt = 3.0 * m2 / (gains[0] * ma + gains[1] * mb) ** 2 if ma + mb > 0 else 3.0
    diff_uses = mix_uses(sc, [(a, ma), (b, mb)]) if ma + mb > 0 else None
    diff = Stat(math.sqrt(ma + mb), mean_offdiagonal(diff_uses.within) if diff_uses else 0.0, None, sum_kurtosis(a, b),
                diff_uses.across_mean if diff_uses else 0.0, diff_uses, positions=a.positions)

    def gradient(g):
        n = broadcast_uses(op, a, sc)
        # the population gradient (`step_constants.population_gradient`): the output y = a + w (b - a) has
        # d Sum |y|^2 / dw / 2 = Sum <a, b - a> + w Sum |b - a|^2, i.e. per output coordinate and use it scales -ms(a) + w (ms(a)
        # + ms(b)) (a, b independent): the skip path's own energy, summed coherently over the n terms of the weight, and a
        # part with the sign of the weight's init value w ~ N(0, s^2) (its spread)
        mean = population_gradient(sc, g, n * (m_w[1] / 2), ctx.multiplier(op))
        spread = abs(population_gradient(sc, g, n * s * m_w[2], ctx.multiplier(op)))
        return dense_gradient(op, sc, diff, g, n, mean=mean, mean_sd=spread)

    def through(g, alpha, beta):
        """g times the factor f = alpha + beta w of the Gaussian weight (the gradient to one end, claim LERP_BACKWARD): a
        scale mixture, with the second moment E f^2, E|f g| = E|f| E|g| and the kurtosis kurt_g E f^4 / (E f^2)^2."""
        m2, m1, m4 = affine_gaussian_moments(alpha, beta, s)
        return replace(g, rms=g.rms * math.sqrt(m2), abs_mean=g.abs * m1, kurt=g.kurt * m4 / m2 ** 2)
    return StepRule(lambda g: (through(g, *slopes[0]), through(g, *slopes[1])), gradient=gradient,
                    abs_mean=abs_mean, kurt=kurt, uses=uses,      # (1 - w) a + w b
                    **sum_flags([scaled(a, math.sqrt(1 + s * s)), scaled(b, s)]))


def coordinate(d):
    op, xs, sc = d.op, d.xs, d.sc
    if structure.activation(d.out):
        return image(op, xs, sc, d.out)
    match d.out:
        case t.Co(fn="add", args=(t.Input(), t.Input())):
            return independent_sum(op, sc, xs)
        case t.Co(fn="mul", args=(t.Input(), t.Input())):
            return product(d)
        case t.Co(fn="mul", args=(source, t.Draw(law=Inverted()) as draw_node)):
            return draw(op, xs[0], sc, draw_node, source.labels)
        case t.Co(fn="mul", args=(t.Input(), t.Param())):
            return diagonal(op, xs[0], d.predicted, sc)
        case t.Co(fn="mul", args=(_, t.Fac())):
            return scale(d)
        case t.Co(fn="add", args=(t.Input() as x, t.Co(fn="mul", args=(
                t.Param(), t.Co(fn="sub", args=(t.Input(), a)))))) if a is x:
            return affine_mixture(d)
        case t.Co(fn="add", args=(t.Input(), t.Param() | t.Move(args=(t.Param(),)))):
            return translate(op, xs[0], sc)
        case t.Co(fn="add", args=(t.Input(), t.Const(labels=()) as constant)) if "value" in op.attrs:
            return shift(op, xs[0], sc, constant.resolve(sc.ctx))
        case t.Co(fn="add", args=(t.Input(), t.Const() | t.Buf())):
            from ..primitives.offset import _constant
            return shift(op, xs[0], sc, _constant(op))
