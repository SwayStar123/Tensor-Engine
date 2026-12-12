"""Statistics of a projected row. The radial subtraction and the random matrix contraction
need more than the elementwise moments of their factors."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from .. import measurable
from ..assumptions import BACKWARD_CLT_CONSTANT, Stated
from ..errors import FirstStepRefused
from ..primitives.base import (UnsupportedFirstStepError, mapped_parameter, refuse_unknown_gain, stored_std,
                               weight_std)
from . import contractions, laws, structure, term as t
from .step_pointwise import broadcast_uses, dense_gradient


NORM_PROFILE_FLOOR = Stated(
    "normalisation's profile floor",
    "a normalisation's backward of a gradient with a per-coordinate scale (`Stat.profile`) gives each coordinate "
    "p_i (1 - a) + b of its mean square (`Norm._profile_floor`, to O(1/n^2)); the floor's entries (y_i <y, g> / n, a "
    "product of Gaussians at one use) are read with the gradient's own shape law")
NORM_STATISTIC_AT_MEAN = Stated(
    "normalisation statistic at its mean",
    "a normalisation's backward reads 1/(m + eps) at the mean of its statistic m over a growing group of n entries, "
    "neither Gaussian nor of a fixed statistic, independent along the group (the premise `Stat.gated` enforces): m's "
    "Jensen gap Var m / (E m + eps)^2 = (kurt - 1) / n (E m / (E m + eps))^2 is derived, the O(1/n) covariance of each "
    "entry's backward factor with its own square is not; entries with an atom of floor f (0 for a LayerNorm, which "
    "centres a constant row) are read only where eps + f >= E m, which bounds that factor (E m / (E m + eps + f))^2 by "
    "1/4, and rows at an atom with probability q (q^fan_in after a linear map of independent entries) only where the "
    "relative error q E m / (eps + f) they add is within that Jensen gap")


# the largest eps / ms at which a norm's output statistic t = m / (m + eps) counts as fixed: t varies by eps / ms times
# m's relative spread, so a downstream norm's Jensen gap Var t / (E t)^2 stays below 1e-6 times m's squared relative
# spread, and the radial part its backward leaves, (1 - t)^2 of it, below 1e-6
FIXED_EPS = 1e-3


def already_removed(g, tensor: str, dims: frozenset) -> frozenset:
    """The directions of each ``dims`` group of ``tensor``'s rows that the signal ``g`` has no part along: those a
    normalisation reading ``tensor`` removed over groups inside these (orthogonal per group, so over their union)."""
    if g.removed is None or g.removed[0] != tensor or not g.removed[1] <= dims:
        return frozenset()
    return g.removed[2]


def inverse_bounded(dof: float, eps: float, ms: float) -> bool:
    """Whether E 1/(m + eps) over chi^2_dof rows of mean ``ms`` is set by typical uses: finite without eps (dof > 2),
    or eps >= ms, which bounds 1/(m + eps) within 2x of its at-mean value at every use."""
    return dof > 2 or eps >= ms


def _concentrates(op, x, dims, eps, ms, n, kind):
    """Refuse the at-mean reading of a statistic of underived law where it does not concentrate (`Stat.gated`, an
    atom below E m - eps, a fixed-size group)."""
    name = op.output.name
    if x.gated:
        raise UnsupportedFirstStepError(
            op.kind, op, f"{name}: its rows' mean square carries per-use factors (`Stat.gated`) and varies per "
            "use, so the step is an expectation over the per-use latent, with no closed form or certified "
            "enclosure derived (todo O17(f))")
    def floor(atom):
        return 0.0 if kind == "layer" else atom.floor       # centring removes a constant row

    if x.atom is not None and eps + floor(x.atom) < ms:      # `inverse_bounded`, the floor beside eps
        raise UnsupportedFirstStepError(op.kind, op, f"{name}: its entries have an atom (`Stat.atom`) of floor "
                                        f"{floor(x.atom):.3g} below E m - eps: the statistic nears it with positive "
                                        "probability at every group size, so rare uses set E 1/(m + eps), and the "
                                        "backward shares the atom's draw; that law is not derived")
    jensen = (x.kurt - 1) / n * (ms / (ms + eps)) ** 2
    row = x.row_atom
    if row is not None and row.mass > 0 and (eps + floor(row) == 0 or row.mass * ms / (eps + floor(row)) > jensen):
        raise UnsupportedFirstStepError(op.kind, op, f"{name}: its rows sit at an atom (`Stat.row_atom`) with "
                                        f"probability {row.mass:.3g}, adding up to q E m / (eps + floor) to the "
                                        "at-mean reading's relative error, beyond its Jensen gap")
    if not any(d.size.powers for d in dims):
        raise UnsupportedFirstStepError(op.kind, op, f"{name}: its statistic over a fixed-size group of rows "
                                        "whose law is not derived: a Theta(1) Jensen gap at every width")


def _radial_share(op, g, whole):
    """g's share along the normalised rows (`Stat.radial`, the whole tensor's)."""
    if not g.projected or (whole and g.radial is not None):
        return g.radial
    raise UnsupportedFirstStepError(op.kind, op, "a gradient whose share along each group's normalised rows is "
                                    "not derived (`Stat.radial`: none, or the whole tensor's read per group)")


def _profile_floor(op, g, kind, expected, n):
    """Each coordinate's gradient mean square through the normalisation, per unit of g's: with dx_i = (g_i - [mean g]
    - y_i <y, g> / n) / rho, E y^2 = t, to O(1/n^2): (p_i (1 - a) + b) / rho^2, a = 2t / n (LayerNorm (2 + 2t) / n),
    b = t^2 / n (LayerNorm (1 + t^2) / n), whose mean over a unit-mean profile is the rule's 1 - removed; ``expected``
    averages over the statistic's law. A profile's zero rows get the floor b (`NORM_PROFILE_FLOOR`)."""
    over = op.attrs["over"]
    if over.groups != 1 or set(over.extents) != set(op.output.dims):
        raise UnsupportedFirstStepError(op.kind, op, "a gradient profile (`Stat.profile`) through a normalisation "
                                                       "over other than all of its features")
    centre = 1 / n if kind == "layer" else 0
    return g.profile * expected(1 - 2 * centre, -2 / n) + expected(centre, 0, 1 / n)


def radial(d, projection):
    from ..along import Along, fixed_dims
    from ..radial import chi2_mean
    from ..primitives.norm import _not_feature_statistics
    from ..step_constants import StepRule, Stat, scaled, with_profile
    op, sc = d.op, d.sc
    refuse_unknown_gain(op)
    if projection.summed:
        raise FirstStepRefused(f"first-step coefficients of {op.output.name}: an L2 norm")
    if why := _not_feature_statistics(op):
        raise FirstStepRefused(why)
    ctx, x = sc.ctx, d.xs[projection.source.index]
    kind = "layer" if projection.centred else "rms"
    n, eps = ctx.numel(projection.dims), projection.eps(ctx)
    source = x.law(projection.dims, n)
    row = source.rows.get(projection.dims)
    ms = projection.energy(source.rms ** 2, n)
    r = ms / (ms + eps)
    fixed_gain = abs(math.prod(g.resolve(ctx) for g in projection.gains if isinstance(g, t.Const)))
    parameter_map = op.attrs.get("parameter_map")
    init_gain = ctx.init_scale(op) if op.param is not None else 1.0
    if init_gain is not None and op.param is not None:
        init_gain *= ctx.multiplier(op)
    init_gain = 0.0 if init_gain is None else init_gain
    mapped_gain, map_derivative = (mapped_parameter(parameter_map, init_gain)
                                   if parameter_map is not None else (init_gain, 1.0))
    mapped_gain = abs(mapped_gain)
    # one statistic per position divides every entry alike, keeping the correlation along fixed axes it reduces
    # over; LayerNorm's centring removes the mean (of independent entries: they stay so; a correlation about a
    # nonzero mean is not derived); fixed axes it does not reduce over get statistics of their own, which change a
    # correlation across them
    reduced = {dim.name for dim in projection.dims}
    whole = projection.square.groups == 1 and {d.name for d in fixed_dims(op.inputs[0].dims)} <= reduced
    kept = x.along is not None and (whole or x.along.cov is None)
    if not kept or (kind == "layer" and x.along.mean and x.along.cov is not None):
        along = None
    else:
        along = Along(0.0) if kind == "layer" and x.along.mean else x.along
    # y includes epsilon attenuation.  The input Jacobian needs the gains,
    # not that attenuation a second time.
    gain = fixed_gain * mapped_gain
    dims = frozenset(projection.dims)
    grouped = projection.square.groups == 1 and len(dims) == len(projection.dims)
    # the statistic's degrees of freedom over Gaussian entries: n, centred n (1 - 1/n) (claim `centred_mean_square`)
    dof = n * projection.energy(1., n) if projection.centred else n
    gaussian = row is not None and row.gaussian
    fixed = kind == "rms" and grouped and row is not None and row.fixed
    # its output's statistic t = m / (m + eps) per group, fixed while eps is negligible against ms (`FIXED_EPS`)
    settled = grouped and eps <= FIXED_EPS * ms
    # At one statistic m the backward keeps (1 - t(2-t)/n) / (m + eps) of an uncorrelated gradient's mean square,
    # t = m/(m+eps) (claim `rms_norm_backward_lower_init`; LayerNorm also removes the constant direction:
    # (1 + t(2-t))/n, claim `layer_norm_backward_lower_init`), averaged over m's law: chi^2_dof over Gaussian rows
    # (E 1/m = dof/(dof-2) / E m, the claim's Jensen gap), m itself over a fixed statistic, else m at its mean (stated)

    if gaussian and not inverse_bounded(dof, eps, ms):
        raise UnsupportedFirstStepError(op.kind, op, f"its statistic over {dof:g} Gaussian entries (chi^2) has "
                                        "E 1/m infinite without eps, finite only through eps < E m: rare uses "
                                        "where m nears 0 set the step's moments, whose law is not derived")
    if not (gaussian or fixed):
        _concentrates(op, x, dims, eps, ms, n, kind)

    def expected(*coefficients):
        if gaussian:
            return math.fsum(c * chi2_mean(ms, dof, eps, i) for i, c in enumerate(coefficients) if c)
        return sum(c * r ** i for i, c in enumerate(coefficients)) / (ms + eps)

    def backward(g):
        if not (gaussian or fixed):
            sc.state(NORM_STATISTIC_AT_MEAN)
        if g.profile is not None:
            sc.state(NORM_PROFILE_FLOOR)
            out = with_profile(scaled(g, abs(gain)), _profile_floor(op, g, kind, expected, n))
        else:
            done = already_removed(g, op.output.name, dims)
            radial_part = 0.0 if "radial" in done else _radial_share(op, g, whole)
            centre = 1.0 / n if kind == "layer" and "constant" not in done else 0.0
            kept = expected(1 - centre, -2 * radial_part / n, radial_part / n)
            directions = frozenset({"radial", "constant"} if kind == "layer" else {"radial"})
            out = replace(scaled(g, abs(gain) * math.sqrt(kept)),
                          removed=(op.inputs[0].name, dims, directions) if settled else None)
        # the input gradient is orthogonal to the input at every use, up to the eps share (1 - r) of the radial
        # part; one statistic per fixed-axis group makes it orthogonal per group, which one share does not
        # represent; a zero input (r = 0) removes nothing
        radial = None if g.radial is None or not whole else (1 - r) ** 2 * g.radial
        return (replace(out, radial=radial, projected=g.projected or r > 0 or radial is None),)

    # a normalised row has a fixed statistic over each group; normalised Gaussian rows' entries have kurtosis
    # 3 dof / (dof + 2) (the coordinates of a uniform direction)
    kurt = 3 * dof / (dof + 2) if gaussian else x.kurt

    def gradient(g):
        uses = broadcast_uses(op, x, sc)
        xhat = Stat(math.sqrt(r), x.rho, kurt=kurt, rho_across=x.rho_across,
                    uses=x.uses, positions=x.positions, along=along)
        return dense_gradient(op, sc, xhat, g, uses, fixed_gain * map_derivative)
    return StepRule(backward, gradient=None if op.param is None else gradient, kurt=kurt, inherit=True,
                    row=dims if settled else None, structured=True, along=along)


def _row_profile(op, profile, copies, rows):
    """The weight rows' profile: the output profile's, the same on every prefix coordinate (a profile that differs
    between them gives the summed uses unequal scales, a law not derived)."""
    per_copy = profile.reshape(copies, rows)
    if not np.allclose(per_copy, per_copy[0]):
        raise UnsupportedFirstStepError(op.kind, op, "a gradient profile (`Stat.profile`) that differs between the "
                                                       "uncontracted coordinates the weight's gradient sums")
    return per_copy[0]


def projection(d):
    from ..init_law import InitLaw
    from ..along import INDEPENDENT, structured
    from ..step_constants import (GAUSSIAN_ROWS, SCALED_ROWS, UNPROJECTED, PointMass, GradientLaw, StepRule,
                                  dense_columns, mixed_gaussian, scaled, union_mass, varies, with_profile)
    op, sc = d.op, d.sc
    spec = laws.matrix(op, d.definition)
    if structure.transposed(d.out) or spec.window or op.param.group_dims:
        raise FirstStepRefused(f"first-step coefficients of {op.output.name}: a transposed (tied), convolutional or "
                               "grouped use")
    ctx, x = sc.ctx, d.xs[0]
    factor, sigma, selects = ctx.factor(op), weight_std(op, ctx), spec.lookup
    # The input adjoint sums the output slots. The weight adjoint sums all use coordinates.
    rows = ctx.numel(tuple(l.dim for l in contractions.summed(d.adjoint[0]) if l.sort == t.FEATURE))
    fan_in = ctx.numel(spec.fan)
    stored = stored_std(op, ctx)
    copies = ctx.numel(op.inputs[0].dims) // fan_in
    row = x.law(spec.fan, fan_in).rows.get(spec.fan)

    def backward(g):
        # claims.LINEAR_BACKWARD_RANDOM: E (k W^T delta)_j^2 = k^2 sigma^2 Sum_i E delta_i^2 (Gaussian: a sum over the
        # outputs); a one-hot input has no gradient
        if selects:
            return (replace(g, rms=0.0, abs_mean=0.0, kurt=0.0, profile=None, along=INDEPENDENT, **UNPROJECTED),)
        orthogonal_rows = rows if ctx.init_law == InitLaw.ORTHOGONAL else None
        mixed = mixed_gaussian(sc, op.inputs[0], g, factor ** 2 * sigma ** 2 * rows * g.rms ** 2, fan_in,
                               orthogonal_rows)
        if sc.reads(op.inputs[0], mixed):
            sc.state(BACKWARD_CLT_CONSTANT)
        if g.profile is None:
            return (mixed,)
        # the same sum per prefix coordinate: its outputs' mean profile, alike over the contracted inputs
        return (with_profile(mixed, np.repeat(g.profile.reshape(copies, rows).mean(axis=1), fan_in)),)

    def gradient(g):
        uses = sc.uses(op, x)
        columns = sc.lookup_columns(op.inputs[0], uses, g) if selects else dense_columns(fan_in, uses, x)
        if g.profile is not None:
            g = with_profile(g, _row_profile(op, g.profile, copies, rows))
        if g.coupled is not None:       # its energy against this input, F times the independent reading's
            if g.coupled.input is not op.inputs[0]:
                raise UnsupportedFirstStepError(op.kind, op, f"a gradient coupled to {g.coupled.input.name}, not "
                                                               "its input")
            g = scaled(g, math.sqrt(g.coupled.energy))
        return GradientLaw(rows, columns, factor * ctx.multiplier(op), g, uses, True, None if selects else x, stored,
                           not selects, 0.0 if selects else sc.pair_correlation(x),
                           sc.coherence(op, x, g, None if selects else fan_in))
    # independent zero-mean rows: entries independent along the output axes, whatever the input's; input axes it
    # carries (not summed) keep their correlation, not derived here
    carried = len(op.inputs[0].dims) > len(spec.fan)
    # given a summed input row of fixed mean square (one-hot, normalised), a Gaussian weight independent of it gives
    # i.i.d. Gaussian outputs of one variance
    fixed = selects or row is not None and row.fixed
    independent = ctx.init_law == InitLaw.GAUSSIAN and measurable.independent_of_weight(sc.facts, op)
    # given a summed row of i.i.d. Gaussian entries, the same outputs of a variance its mean square scales
    scaled_rows = (not fixed and row is not None and row.gaussian and set(op.inputs[0].dims) <= set(spec.fan)
                   and independent)
    # a fixed-size summed row whose mean square varies per use scales every output's variance alike (`Stat.gated`);
    # an output row is at an atom only where its whole input row is (at 0 if theirs are): mass^fan_in of
    # independent entries
    growing = any(d.size.powers for d in spec.fan)
    per_use = not fixed and not growing and varies(x)
    atoms = [a for a in (None if x.atom is None else replace(x.atom, mass=x.atom.mass ** fan_in), x.row_atom)
             if a is not None]
    row_atom = PointMass(union_mass(atoms), zero=all(a.zero for a in atoms)) if atoms else None
    return StepRule(backward, gradient=gradient, inherit=True,
                    row=GAUSSIAN_ROWS if fixed and independent else SCALED_ROWS if scaled_rows else None,
                    structured=True, along=None if carried and structured(x.along) else INDEPENDENT,
                    gated=True if per_use else None, atom=None, row_atom=row_atom)


def causal_window(op, x, sc, frame):
    from dataclasses import replace

    from ..step_constants import GradientLaw, StepRule, chi_mean, dense_columns, gaussian_read, sign_mean
    from ..primitives.base import weight_std
    ctx = sc.ctx
    taps_max, T, batch = ctx.size(frame.kernel), sc.seq_len, sc.batch
    # the window of position t holds min(t + 1, K) taps (zero padding): the mean count over positions; the input gradient's
    # window (the next K output gradients) holds the same counts mirrored
    taps = sum(min(t + 1, taps_max) for t in range(T)) / T
    s = weight_std(op, ctx)
    # given a channel's taps (shared by all its positions) the output is Gaussian of variance ||w||^2 ms_x, ||w|| = s chi_taps:
    # E|y| = sqrt(2/pi) rms s chi_mean(taps), kurtosis 3 (1 + 2 / taps) (SHORTCONV_WINDOW at random taps, Gaussian x)
    scale = s * math.sqrt(taps)
    abs_factor, kurt = sign_mean() * s * chi_mean(taps), 3.0 * (1.0 + 2.0 / taps)

    def backward(g):    # the same window law read off a Gaussian g given the taps
        read = gaussian_read(sc, op.inputs[0], g)
        return (replace(read, rms=g.rms * scale, abs_mean=abs_factor * g.rms, kurt=kurt, share=0.0),)

    def gradient(g):
        # G[c, j] = Sum_{b, t >= j} delta_{t,c} x_{t-j,c}: tap j sums B (T - j) uses of the channel
        columns = tuple(dense_columns(1, batch * (T - j), x)[0] for j in range(taps_max) if T - j > 0)
        return GradientLaw(ctx.numel(op.output.dims), columns, ctx.multiplier(op), g, float(batch * T), False, x,
                           corr=sc.pair_correlation(x))
    return StepRule(backward, abs_mean=abs_factor * x.rms, gradient=gradient, kurt=kurt, inherit=True)
