"""norm: RMSNorm / LayerNorm / unit-L2 norm over ``over`` (``norm_kind``, a `Reduction`), optionally times a learned
gain."""
from __future__ import annotations

import math
from dataclasses import replace
from fractions import Fraction
from typing import Literal, get_args

import numpy as np

from .. import core, measurable, rules
from ..along import Along
from ..assumptions import (BOUNDED_CENTRED_SHARE, CLAMP_BRANCH_PARTICLES, DELTA_RULE_ROWS, FIXED_EPS_PARTICLES,
                           LAYER_NORM_UNCORRELATED, NORMALISER_TAIL,
                           SHARED_BATCH_MEAN, Coherence, Stated)
from ..capture import Law
from ..claims import CENTRED_MEAN_SQUARE
from ..errors import DerivationError, FirstStepRefused, LimitRefusal
from ..exponents import ONE
from ..graph import Count, Dim, Graph, Reduction, Tensor
from ..tp import MOVED_TOL
from ..defn.scalar import machine_epsilon
from ..defn import accumulate, normalise as radial, pointwise, term
from ..defn import rules as exponents
from .base import (Accumulation, backward_sum, gradient_formed, ANY, FEATURES, MAPS, NORMALISED, POSITION, SCALE,
                   Dependence, Primitive, Sums, Tail,
                   UnsupportedFirstStepError, couples_slots, floor_bound, init_value, passes, refuse_unknown_gain, term_for, undeclared, unknown_value,
                   use_positions, weight_gradient)

NORM_PROFILE_FLOOR = Stated(
    "normalisation's profile floor",
    "a normalisation's backward of a gradient with a per-coordinate scale (`Stat.profile`) gives each coordinate "
    "p_i (1 - a) + b of its mean square (`Norm._profile_floor`, to O(1/n^2)); the floor's entries (y_i <y, g> / n, a "
    "product of Gaussians at one use) are read with the gradient's own shape law")
NORM_CLAMP_NEGLIGIBLE = Stated(
    "clamped L2 norm read unclamped",
    "a clamped L2 norm's rows below its floor (max(||x||, floor)) are left out of its first-step expectations: over "
    "Gaussian entries their effect is certified (`clamp_error`, closed-form chi^2 tail bounds) at most "
    "`MOMENT_TOLERANCE` relative to each expectation")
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


def _per_statistic(op, t, reduce):
    """``reduce(t, axes)`` (keepdim) over the entries of each statistic of ``t`` (shaped as the executed input, its
    group split (`Reduction.split`) unflattened), broadcast back to ``t``'s shape."""
    reduction = op.attrs["over"]
    from ..torch_ops import per_group
    return per_group(t, reduction.executed(t.dim()), reduction.split(t.dim()),
                     lambda grouped, axes: reduce(grouped, axes).expand(grouped.shape))


def _centred_single(op, shape=None) -> bool:
    """A layer norm whose statistic is over one entry: x - mean(x) is the constant 0."""
    reduction = op.attrs["over"]
    entries = (radial.fixed_entries(reduction) if shape is None else
               math.prod(shape[a] for a in reduction.executed(len(shape))) // reduction.groups)
    return op.attrs.get("norm_kind") == "layer" and entries == 1


def _eps(op, ctx=None) -> float:
    """The executed eps: the dtype's machine eps where it is the default (the traced dtype's without ``ctx``)."""
    if op.attrs.get("default_eps") and ctx is not None:
        return machine_epsilon(ctx)
    return op.attrs["eps"]


def clamp_error(n: int, ms: float, floor: float) -> tuple[float, float]:
    """(log P, log relative error) of reading a norm clamped at ``floor`` > 0 as unclamped over n > 2 Gaussian entries
    of mean square ms > 0. With u = n m / ms ~ chi^2_n (k = n/2), t = floor^2 / ms and the density's e^(-u/2) <= 1:
    P(u < t) <= (t/2)^k / Gamma(k + 1) and E[1/m; u < t] <= (n/ms) t^(k-1) / ((k - 1) 2^k Gamma(k)). On the clamped rows
    the backward is g / floor (mean square 1 / floor^2 of g's), against the rule's c / (n m), c >= 1 - 1/n (the radial
    part's removal; its profile floor's smallest, 1/n); the error relative to c E 1/m, E 1/m = n / (ms (n - 2)), is
    (n P / floor^2 + E[1/m; u < t]) / (E 1/m / n). The dimensionless moments (xhat^2, kurt) err by at most
    P (n + 2) / 3, below that. Evaluated in logs."""
    k, log_t = n / 2, 2 * math.log(floor) - math.log(ms)
    log_p = k * (log_t - math.log(2)) - math.lgamma(k + 1)
    log_inverse = math.log(n / ms) + (k - 1) * log_t - k * math.log(2) - math.lgamma(k) - math.log(k - 1)
    log_terms = max(math.log(n) + log_p - 2 * math.log(floor), log_inverse)
    log_sum = log_terms + math.log(math.exp(math.log(n) + log_p - 2 * math.log(floor) - log_terms)
                                   + math.exp(log_inverse - log_terms))
    return log_p, log_sum + math.log(ms * (n - 2))


def _rms_form(op, ctx, n) -> tuple[float, float, float]:
    """(scale, eps, floor): the op's output scale times an RMS norm at eps (x / sqrt(n m + eps) = (x / sqrt(m + eps / n))
    / sqrt(n) for an L2 norm), and a clamp's floor (max(||x||, floor)), read apart (`Norm._clamp_negligible`)."""
    eps = _eps(op, ctx)
    if op.attrs["norm_kind"] != "l2":
        return 1.0, eps, 0.0
    return (1 / math.sqrt(n), 0.0, eps) if op.attrs.get("clamp") else (1 / math.sqrt(n), eps / n, 0.0)


Kind = Literal["rms", "l2", "layer"]
KINDS = get_args(Kind)


def _labels(x, reduction, channel: int | None, name: str) -> tuple[tuple, tuple, tuple]:
    """The input labels in executed axis order (a run of position axes the reduction names is one label; without its
    rank, or without a layout, where a trailing reduction's recorded rank is unused, one absorbing run of the rest),
    the labels the statistic reduces and one label per executed axis. The kernel reduces exactly the reduction's
    executed axes (`Reduction.executed`): a named axis that does not hold its extent refuses, as does a recorded rank
    the layout does not fit."""
    if not reduction.extents:  # An empty tuple means all axes to torch, none to Red.
        raise ValueError(f"{name}: normalisation requires at least one reduced axis")
    features, layout = term.features(x.dims), x.physical_layout
    rank = reduction.rank
    if reduction.axes is None:
        if layout is None:
            rank = len(x.dims) + 2
        elif rank is None:
            rank = len(layout)
        elif not _fits(layout, rank):
            # a layout recorded before a metadata-only unsqueeze: its one position run absorbs the extra axes
            if rank <= len(layout) or sum(lab.sort == term.POSITION and lab.dim is None
                                          for lab in term.laid_out(x, features)) != 1:
                raise ValueError(f"{name}: the executed rank {rank} does not fit the layout {layout}")
            rank = len(layout)
    axes = reduction.executed(rank)
    scales = {a: e.scale for e, a in zip(reduction.extents, axes) if isinstance(e, Count) and e.expr != "batch"}
    batch = next((e.scale for e in reduction.extents if isinstance(e, Count) and e.expr == "batch"), None)
    b = term.Label("b", term.BATCH, count=batch)
    groups: list[list[int]] = []
    for a in sorted(scales):
        if groups and a == groups[-1][-1] + 1:
            groups[-1].append(a)
        else:
            groups.append([a])
    runs = {a: term.Label(f"p{g[0]}", term.POSITION, count=sum((scales[k] for k in g), ONE), width=len(g))
            for g in groups for a in g}

    def position(k: int) -> "term.Label":
        return runs.get(k) or term.Label(f"p{k}", term.POSITION, width=1)
    entries = _entries(x, reduction, channel, name, features, b, position, rank, axes)
    order = tuple(lab for k, lab in enumerate(entries) if k == 0 or lab != entries[k - 1])
    if reduction.axes is None:
        generic = term.laid_out(x, features, b, layout=layout)  # one position run absorbs any extra axes
        if sum(lab.sort == term.POSITION and lab.dim is None for lab in generic) <= 1:
            order = generic
        elif reduction.rank is None:
            raise ValueError(f"{name}: a layout with several runs of position axes needs the executed rank of the "
                             "reduction (which of them the tensor keeps is unknown)")
    over = {}
    for e, a in zip(reduction.extents, axes):
        lab = entries[a]
        held = (lab.sort == term.BATCH if isinstance(e, Count) and e.expr == "batch" else
                lab.sort == term.POSITION and lab.dim is None if isinstance(e, Count) else
                lab.dim == e and lab.sort == term.FEATURE)
        # A proposed axis link can contradict a declaration, not certify transport.
        if layout is None and x.placement is not None and isinstance(e, Dim):
            if reduction.axes is None:
                held = held and rank - a <= len(x.placement) and x.placement[a - rank] == e
            elif len(x.placement) == rank:
                held = held and x.placement[a] == e
        if not held:
            raise ValueError(f"{name}: the executed axis {a} the reduction names does not hold {e}")
        over[lab] = None
    return order, tuple(over), entries


def _fits(layout: tuple, rank: int) -> bool:
    """Whether a tensor of ``rank`` axes is the layout's, or without all its size-1 entries (the default sequence
    count among them, which a module's tensor drops)."""
    return len(layout) - rank in (0, sum(not isinstance(e, (Dim, str)) and e in (1, ONE) for e in layout))


def _entries(x, reduction, channel: int | None, name: str, features, b, position, rank: int, axes: tuple) -> tuple:
    """One label per executed axis: the recorded layout's (without its size-1 entries, the default sequence count
    among them, where a module's tensor drops them and its rank is shorter), else the engine's (batch, positions,
    *dims) as the reduction's and the channel's named axes place them (no axes named: the canonical one). Refused where
    the named axes leave the batch or the features' placement undetermined."""
    layout = x.physical_layout
    if layout is not None:
        if not _fits(layout, rank):
            raise ValueError(f"{name}: the layout {layout} does not place the {rank} executed axes")
        kept = layout if len(layout) == rank else tuple(
            e for e in layout if isinstance(e, (Dim, str)) or e not in (1, ONE))
        return term.laid_out(x, features, b, axis=position, layout=kept)
    if reduction.axes is None:
        return (b, position(1), *features)
    at = {}
    for e, a in zip(reduction.extents, axes):
        at[a] = b if isinstance(e, Count) and e.expr == "batch" else position(a) if isinstance(e, Count) else e
    if channel is not None and channel % rank not in at:
        at[channel % rank] = None
    if b not in at.values():
        if 0 in at:
            raise ValueError(f"{name}: axis 0 holds the reduction's {at[0]}, nothing places the batch")
        at[0] = b
    free = [a for a in range(rank) if a not in at]
    fixed = [a for a, lab in at.items() if lab is None or isinstance(lab, Dim)]
    need = len(x.dims) - len(fixed)
    if need < 0 or need > len(free) or (need and need != len(free)):
        raise ValueError(f"{name}: the reduction's axes do not determine where the features of {x.dims} lie "
                         f"(record the input's layout)")
    labels = dict(zip(sorted(fixed + free[len(free) - need:]), features))
    if any(isinstance(at.get(a), Dim) and at[a] != lab.dim for a, lab in labels.items()):
        raise ValueError(f"{name}: the reduction's axes do not hold the dims {x.dims} in order")
    return tuple(labels.get(a) or at.get(a) or position(a) for a in range(rank))


def _gain_labels(dims: tuple, channel: int | None, name: str, order: tuple, entries: tuple) -> tuple:
    """The labels of the axes the kernel multiplies the gain along: the trailing ones, or the channel axis."""
    gain = order[len(order) - len(dims):] if channel is None else (entries[channel % len(entries)],)
    if len(gain) != len(dims) or any(lab.dim != d for lab, d in zip(gain, dims)):
        raise ValueError(f"{name}: the axes the gain broadcasts along do not hold its dims {dims}")
    return gain


def _projection(x, reduction, channel, kind, name):
    """Build the numerator and validate the channel contract before allocating resources."""
    labels, over, entries = _labels(x, reduction, channel, name)
    y = xs = term.Input(labels, 0)
    centres = None
    if kind == "layer":
        centres = (frozenset(reduction.executed(len(x.dims))) if reduction.axes is None
                   else radial.copy_statistic_axes(x, reduction))
        mean = term.red("mean", over, xs, "mean", reduction.groups)
        y = term.co("sub", xs, mean)
    if channel is not None:
        axes = reduction.executed(len(entries))
        if channel % len(entries) not in axes and (
                centres is None or reduction.groups != 1 or len(axes) != len(entries) - 1):
            raise ValueError(f"{name}: an unreduced channel requires centring across all other axes")
    return y, over, entries, centres


class Norm(Primitive):
    kind = "norm"
    sums_operands = False
    unit_constant = False
    sums = Sums.DECLARED
    equivariant = True
    initial = term.Start.ONES

    def first_step_profile(self, op):
        return MAPS     # `Stat.profile`: its projection adds a floor to every coordinate

    def defn(self, op):
        """x (centred: x - mean x) over its root mean square (an l2 norm's root sum of squares, clamped below at eps
        or eps added to the square), over the reduction's entries (one statistic per group), times the gain."""
        reduction, kind = op.attrs["over"], op.attrs["norm_kind"]
        channel = op.attrs.get("channel_axis")
        source, = op.inputs
        y, over, entries, centres = _projection(source, reduction, channel, kind, op.output.name)
        labels = y.labels
        eps = term.Const((), machine_epsilon if op.attrs.get("default_eps") else _eps(op))
        square = term.red("sum" if kind == "l2" else "mean", over, term.co("sq", y),
                          "mean square", reduction.groups, statistic=reduction)
        if op.attrs.get("clamp"):
            y = term.co("div", y, term.co("clamp", term.co("sqrt0", square), attr=_eps(op)))
        else:
            y = term.co("mul", y, term.co("rsqrt", term.co("add", square, eps)))
        if op.param is not None:
            gain = _gain_labels(op.param.out_dims, channel, op.output.name, labels, entries)
            y = term.co("mul", y, term.Param(gain, tuple(("out_dims", j) for j in range(len(gain))),
                                              differential=pointwise.differential(op), start=self.initial))
        constant_gain = op.attrs.get("constant_gain")         # absent for a unit gain
        if constant_gain is not None:
            y = term.co("mul", y, term.Const((), constant_gain))
        return term.Defn(y, lambda xs_, w, ctx: _normalise(op, xs_[0], w, ctx),
                         origins=() if _centred_single(op) else (0,), centres=centres)

    rule_set, assumes, own_stated = exponents.declare(kind, exponents.summary(radial.normalise, 1))
    # LayerNorm's centring (predict, first_step); the slice flips an uncentred norm passes (sign_equivariant)
    claims = rule_set.claims() + ("CENTRED_MEAN_SQUARE",)

    def sum_rule(self, op, d):
        if reason := radial.centred_share_failure(op, d, radial.parts(term_for(self, op).out)):
            why, ray = reason
            where = f" on ray {ray}" if ray else ""
            undeclared(op.kind, f"{BOUNDED_CENTRED_SHARE.name}{where}: {why}")
        forward, backward = accumulate.sites(self, op, d, term_for(self, op), gradient_formed)
        sums = []
        for t, site in forward:
            law = accumulate.coherence(t)
            assumes = ()
            if law is None:
                # The centring mean: examples may share a mean, feature coordinates are assumed uncorrelated.
                if couples_slots(op):
                    law, assumes = Coherence.ALIGNED, (SHARED_BATCH_MEAN,)
                else:
                    law, assumes = Coherence.INDEPENDENT, (LAYER_NORM_UNCORRELATED,)
            sums.append(Accumulation(site.what, site.length, rules.aligned_gain(site.length, law), assumes,
                                     forward=True))
        for site in backward:
            if site.port is None:
                if not (reds := [t for t, _ in forward if isinstance(t, term.Red)]):
                    undeclared(op.kind, "parameter gradient: no statistic to span its slots")
                spans = accumulate.slot_count(reds[0])
                sums.append(weight_gradient(op, d, use_positions(op, d.graph), spans=(spans,)))
            else:
                sums.append(backward_sum(site.what, site.length, d))
        return tuple(sums)

    builders = ("norm",)

    @staticmethod
    def norm(graph: Graph, x: Tensor, name: str, gain: bool = True, over: tuple[Dim, ...] | Reduction | None = None,
             gain_dims: tuple[Dim, ...] | None = None, kind: Kind = "rms", eps: float = 1e-12,
             constant_gain: float = 1.0, default_eps: bool = False, clamp: bool = False,
             param_name: str | None = None, channel_axis: int | None = None) -> Tensor:
        """Normalise over a feature suffix ``over`` or an explicit `Reduction` over executed axes (BatchNorm's batch and
        positions, GroupNorm's channel groups and positions, `F.normalize` over any axis). ``clamp``: an l2 norm clamped
        below at its eps (`F.normalize`) instead of eps added to its square. ``param_name``: the gain's name, reused if
        declared. ``channel_axis``: the executed axis of a one-channel-dim gain."""
        if kind not in KINDS:
            raise ValueError(f"unknown norm kind {kind!r}")
        if not 0 <= eps < math.inf:
            raise ValueError(f"norm {name}: eps {eps} is not finite and >= 0 (eps = 0 is the only exactly scale-free "
                             "divisor)")
        if not math.isfinite(constant_gain):
            raise ValueError(f"{name}: normalisation requires a finite constant gain")
        if clamp and default_eps:
            raise ValueError(f"norm {name}: a clamped norm requires an explicit epsilon")
        if clamp and kind != "l2":
            raise ValueError(f"norm {name}: a clamped epsilon is defined for l2 norms only")
        if not isinstance(over, Reduction):
            over = Reduction.of(graph, graph._suffix(x, over), f"norm {name}")
        if any(isinstance(e, Count) and e.expr == "batch" and e.scale != graph.batch for e in over.extents):
            raise ValueError(f"{name}: the batch scale must be {graph.batch}")
        # a reduction the term cannot label is refused here
        if over.groups != 1:
            features = [e for e in over.extents if isinstance(e, Dim)]
            if type(over.groups) is not int or over.groups < 1 or len(features) != 1:
                raise ValueError(f"{name}: a positive group count must split one feature")
            split, = features
            if split.extent is not None and split.extent % over.groups:
                raise ValueError(f"{name}: {split} must be divisible by {over.groups}")
        numerator, _, entries, _ = _projection(x, over, channel_axis, kind, name)
        p = None
        if gain:
            dims = graph._suffix(x, gain_dims)
            _gain_labels(dims, channel_axis, name, numerator.labels, entries)
            p = graph._param(param_name or name, dims, shared=param_name is not None)
        attrs = {"clamp": True} if clamp else {}
        if default_eps:
            attrs["default_eps"] = True
        if constant_gain != 1.0:
            attrs["constant_gain"] = constant_gain
        if p is not None:
            attrs["uses"] = graph._parameter_uses(x, p.out_dims, name=name)
        if channel_axis is not None:
            attrs["channel_axis"] = channel_axis
        return graph._op(Norm.kind, (x,), x.dims, name, param=p, over=over, norm_kind=kind, eps=eps, **attrs)

    def capture_law(self, op, laws, scales):
        # a per-position rescale keeps a frame or a mean; centring removes the mean's component along all-ones
        if op.attrs["norm_kind"] == "layer" and laws[0] is Law.MEAN:
            return Law.UNKNOWN
        return laws[0]

    def invariance(self, op, out, copies):
        # x / rms(x): degree 0 in x (the gain scales the output, not the input's scale), exactly only where
        # `exactly_scale_free`: under a floor `SCALE` is the reading `rescaling` states (`onset.invariances` and
        # `liveness` carry it; the sweep's ``exact`` drops it), none on the floor-bound branch; a statistic over batch
        # or positions (BatchNorm, GroupNorm) sees a different factor per position
        # centring over features alone removes a shift the same at every feature; over batch / position entries alone
        # (one statistic per feature: BatchNorm), a shift the same at every position (a bias before it)
        position_wise = not couples_slots(op)
        if op.attrs["norm_kind"] != "layer":
            centred = set()
        elif position_wise:
            centred = {FEATURES}
        elif not any(isinstance(extent, Dim) for extent in op.attrs["over"].extents):
            centred = {POSITION}
        else:
            centred = set()
        # Keep the shipped coupling/floor reading on inferred layouts. Only a
        # recorded layout binds the physical fibres required by the ray theorem.
        source, = op.inputs
        scale = {SCALE} if position_wise and not floor_bound(op) else set()
        if scale and source.physical_layout is not None and not self._position_ray(op):
            scale.clear()
        # A centred singleton is constant only over a defined divisor.
        single = _centred_single(op)
        if single and not self.divisor_nonzero(op, [False]):
            return [passes(out)] * (1 + (op.param is not None))
        return [passes(out) | centred | scale | ({ANY} if single else set())] + [passes(out)] * (op.param is not None)

    def _position_ray(self, op):
        """The transfer binds the statistic and adjoint; ray checks the value on each fibre."""
        definition = term_for(self, op)
        transfer = radial.divisor_term(self, op)
        projection = radial.bound_projection(op, transfer.out)
        if projection is None:
            return False
        x = projection.source
        action = self.rescaling(op)
        if action.degrees.get(x.index) != 0:
            return False
        keep = tuple(l for l in x.labels if l.sort != term.FEATURE)
        if action.stated.get(x.index):
            definition = radial.without_floor(transfer, projection)
        return core.ray(op, definition, x.index, keep)

    def rescaling(self, op):
        return radial.rescaling(self, op)

    def carried(self, op):
        return op.inputs

    def dependence(self, op):
        # the gain's RMS by construction, eps's attenuation reading the centred moment as of uncorrelated entries; a
        # layer norm passes its input's cross-position correlation, which centring changes
        # (LAYER_NORM_UNCORRELATED, stated)
        return Dependence()

    def entry_tail(self, op, tails):
        # a per-position statistic over feature dims with a constant gain g bounds each group's mean square by g^2
        # whatever the input (ms / (ms + eps) <= 1; a LayerNorm's centred one too; an l2 norm's square sum by 1),
        # almost surely at init: `NORMALISED` over them. A statistic over positions or batch bounds only their mean
        over = op.attrs["over"].extents
        constant = op.param is None or not op.param.zero_init and unknown_value(op) is None
        if couples_slots(op) or not constant or not all(isinstance(extent, Dim) for extent in over):
            return None
        return Tail(NORMALISED, over=frozenset(over))


    def init_parity(self, op, xs, sweep):
        return xs[0]                        # x / rms(x) is odd; a gain multiplies, independent of x

    # ----- execution -----------------------------------------------------------------------------------------------
    def predict(self, op, xs, ctx):
        kind = op.attrs["norm_kind"]
        if kind != "l2" and (why := not_feature_statistics(op)):
            raise DerivationError(why)
        return super().predict(op, xs, ctx)

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        from ..along import fixed_dims
        from ..step_constants import (GAUSSIAN_ROWS, GradientLaw, StepRule, Stat, chi2_mean, dense_columns, scaled,
                                      with_profile)
        refuse_unknown_gain(op)
        kind = op.attrs["norm_kind"]
        if why := not_feature_statistics(op):
            raise FirstStepRefused(why)
        ctx, x = sc.ctx, xs[0]
        n = reduction_count(op, ctx)
        unit, eps, floor = _rms_form(op, ctx, n)
        # LayerNorm's expected centred mean square (claim `centred_mean_square`, of the entries' fluctuations about
        # their shared mean); RMSNorm uses the uncentred one
        mean = self._shared_mean(op, x) if kind == "layer" else 0.0
        spread = (1 - mean) * (1 + mean)
        ms = CENTRED_MEAN_SQUARE.evaluate(ms=x.rms ** 2 * spread, n=n) if kind == "layer" else x.rms ** 2
        r = ms / (ms + eps) if ms + eps else 0.0      # a zero clamped input is refused below
        fixed_gain = abs(op.attrs.get("constant_gain", 1.0))
        gain = next((t for t in term.walk(term_for(self, op).out) if isinstance(t, term.Param)), None)
        map_derivative = 1.0 if gain is None or gain.differential is None else float(gain.differential.resolve(ctx))
        mapped_gain = abs(init_value(op, ctx) if op.param is not None else 1.0)
        # one statistic per position divides every entry alike, keeping the correlation along fixed axes it reduces
        # over; LayerNorm's centring removes the mean (of independent entries: they stay so; a correlation about a
        # nonzero mean is not derived); fixed axes it does not reduce over get statistics of their own, which change a
        # correlation across them
        reduced = {d.name for d in op.attrs["over"].extents if isinstance(d, Dim)}
        whole = op.attrs["over"].groups == 1 and {d.name for d in fixed_dims(op.inputs[0].dims)} <= reduced
        kept = x.along is not None and (whole or x.along.cov is None)
        if not kept or (kind == "layer" and x.along.mean and x.along.cov is not None):
            along = None
        else:
            along = Along(0.0) if kind == "layer" and x.along.mean else x.along
        # y includes epsilon attenuation.  The input Jacobian needs the gains,
        # not that attenuation a second time.
        gain = fixed_gain * mapped_gain * unit
        over = op.attrs["over"]
        dims = frozenset(e for e in over.extents if isinstance(e, Dim))
        grouped = over.groups == 1 and len(dims) == len(over.extents)
        # the statistic's degrees of freedom over Gaussian entries: n, centred n (1 - 1/n) (claim `centred_mean_square`)
        dof = n * CENTRED_MEAN_SQUARE.evaluate(ms=1.0, n=n) if kind == "layer" else n
        gaussian = x.row == GAUSSIAN_ROWS
        fixed = kind != "layer" and grouped and isinstance(x.row, frozenset) and x.row <= dims
        if op.attrs.get("clamp"):
            self._clamp_negligible(op, ms, n, floor, gaussian, fixed, sc)
        # its output's statistic t = m / (m + eps) per group, fixed while eps is negligible against ms (`FIXED_EPS`)
        settled = grouped and eps <= FIXED_EPS * ms
        # At one statistic m the backward keeps (1 - t(2-t)/n) / (m + eps) of an uncorrelated gradient's mean square,
        # t = m/(m+eps) (claim `rms_norm_backward_lower_init`; LayerNorm also removes the constant direction:
        # (1 + t(2-t))/n, claim `layer_norm_backward_lower_init`), averaged over m's law: chi^2_dof over Gaussian rows
        # (E 1/m = dof/(dof-2) / E m, the claim's Jensen gap), m itself over a fixed statistic, else m at its mean (stated)

        if gaussian and not inverse_bounded(dof, eps, ms):
            raise UnsupportedFirstStepError(self.kind, op, f"its statistic over {dof:g} Gaussian entries (chi^2) has "
                                            "E 1/m infinite without eps, finite only through eps < E m: rare uses "
                                            "where m nears 0 set the step's moments, whose law is not derived")
        if not (gaussian or fixed):
            self._concentrates(op, x, dims, eps, ms, n, kind, lambda: self._centred_kurtosis(op, x, mean))
        # a normalised row has a fixed statistic over each group; normalised Gaussian rows' entries have kurtosis
        # 3 dof / (dof + 2) (the coordinates of a uniform direction)
        kurt = 3 * dof / (dof + 2) if gaussian else self._centred_kurtosis(op, x, mean)

        def expected(*coefficients):
            if gaussian:
                return chi2_mean(coefficients, ms, dof, eps)
            return sum(c * r ** j for j, c in enumerate(coefficients)) / (ms + eps)

        def backward(g):
            if not (gaussian or fixed):
                sc.state(NORM_STATISTIC_AT_MEAN)
            if g.profile is not None:
                sc.state(NORM_PROFILE_FLOOR)
                out = with_profile(scaled(g, abs(gain)), self._profile_floor(op, g, kind, expected, n))
            else:
                done = already_removed(g, op.output.name, dims)
                radial_part = 0.0 if "radial" in done else self._radial_share(op, g, whole)
                centre = 1.0 / n if kind == "layer" and "constant" not in done else 0.0
                kept = expected(1 - centre, -2 * radial_part / n, radial_part / n)
                directions = frozenset({"radial", "constant"} if kind == "layer" else {"radial"})
                out = replace(scaled(g, abs(gain) * math.sqrt(kept)),
                              removed=(op.inputs[0].name, dims, directions) if settled else None)
            # the input gradient is orthogonal to the input at every use, up to the eps share (1 - r) of the radial
            # part; one statistic per fixed-axis group makes it orthogonal per group, which one share does not
            # represent; a zero input (r = 0) removes nothing
            # (the centred part is ``spread`` of the input's energy)
            radial = None if g.radial is None or not whole else (1 - r) ** 2 * spread * g.radial
            return (replace(out, radial=radial, projected=g.projected or r > 0 or radial is None),)

        # centring removes the mean's share of every use correlation; the forward law (`laws._normalised`) reads the
        # moments of mean-zero entries, so a shared mean sets the output's RMS and correlations here
        centred = self._centred_uses(op, x, mean, spread) if mean else {}
        rho, rho_across = centred.get("correlations", (x.rho, x.rho_across))

        def gradient(g):
            rows = ctx.numel(op.param.shape)
            uses = sc.uses(op, x) * ctx.numel(op.output.dims) / rows
            xhat = Stat(unit * math.sqrt(r), rho, kurt=kurt, rho_across=rho_across,
                        uses=centred.get("uses", x.uses), positions=x.positions, along=along)
            multiplier = ctx.multiplier(op) * fixed_gain * map_derivative
            return GradientLaw(rows, dense_columns(1, uses, xhat), multiplier, g, uses, False, xhat,
                               corr=sc.pair_correlation(xhat), coherence=sc.coherence(op, xhat, g))
        return StepRule(backward, gradient=None if op.param is None else gradient, kurt=kurt, inherit=True,
                        row=dims if settled else None, structured=True, along=along,
                        rms=abs(gain) * math.sqrt(r) if mean else None, **centred)

    def _shared_mean(self, op, x) -> float:
        """E x / RMS of the entries a centred statistic reads: 0 for a zero input or Gaussian rows (`Stat.row`), the
        carried one (`Along.mean`), else 0 where the graph decides the input's mean at init exactly 0
        (`measurable.zero_mean`; a nonzero constant would be in the rules' units, not the executed ones).
        Refused where none is derived, or where the entries are that mean alone (`varies`): centring leaves nothing."""
        from ..step_constants import GAUSSIAN_ROWS, varies
        if x.rms == 0 or x.row == GAUSSIAN_ROWS:
            return 0.0
        if x.along is not None and x.along.mean is not None:
            mean = x.along.mean
        elif measurable.zero_mean(op.inputs[0]):
            mean = 0.0
        else:
            raise UnsupportedFirstStepError(self.kind, op, f"{op.output.name}: its entries' shared mean is not derived "
                                            "(`Along.mean`, `measurable.zero_mean`), so neither is the mean square "
                                            "its centring leaves")
        if abs(mean) >= 1 or not varies(replace(x, along=Along(mean))):
            raise UnsupportedFirstStepError(self.kind, op, f"{op.output.name}: its entries are their shared mean "
                                            f"({mean:g} RMS), which centring removes entirely")
        return mean

    def _centred_kurtosis(self, op, x, mean: float) -> float:
        """The kurtosis of x - E x from `Stat` moments of x per RMS (mean m, kurtosis k, third moment t):
        (k - 4 m t + 6 m^2 - 3 m^4) / (1 - m^2)^2; without a carried t (`Stat.third`), t = m + Cov(x, x^2) enclosed by
        Cauchy-Schwarz (Cov^2 <= Var x Var x^2 = (1 - m^2)(k - 1)), refused where wider than `ENCLOSURE_TOLERANCE`."""
        from ..step_constants import enclosed_midpoint
        if not mean:
            return x.kurt
        spread = (1 - mean) * (1 + mean)
        if x.third is not None:
            return (x.kurt - 4 * mean * x.third + 6 * mean ** 2 - 3 * mean ** 4) / spread ** 2
        centre = x.kurt + 2 * mean ** 2 - 3 * mean ** 4
        reach = 4 * abs(mean) * math.sqrt(spread * max(x.kurt - 1, 0.0))
        return enclosed_midpoint(f"{op.output.name}: the kurtosis of its centred entries, of an input whose law is "
                                 f"carried only by its mean ({mean:g} RMS) and moments to order 4, without the third",
                                 (centre - reach) / spread ** 2, (centre + reach) / spread ** 2)

    def _centred_uses(self, op, x, mean: float, spread: float) -> dict:
        """The output's use correlations where its input's entries share a mean (per RMS), as `StepRule` fields: the
        input is the centred part (energy share ``spread``) plus a constant, so `mix_uses` inverted: each uncentred
        correlation c becomes (c - mean^2) / spread, its spread over spread^2."""
        from ..use_kernels import Uses

        def centre(c):
            return (c - mean ** 2) / spread
        out = {"correlations": (centre(x.rho), centre(x.rho if x.rho_across is None else x.rho_across))}
        if (u := x.uses) is None:
            return out
        within = None if u.spread_within is None else u.spread_within / spread ** 2
        return {**out, "uses": Uses(centre(u.within), centre(np.asarray(u.across, dtype=float)), within,
                                    np.asarray(u.spread_across, dtype=float) / spread ** 2)}

    def _clamp_negligible(self, op, ms, n, floor, gaussian, fixed, sc):
        """Refuse a clamp at ``floor`` (x / max(||x||, floor)) unless its rows (n m < floor^2) change every first-step
        expectation by at most `MOMENT_TOLERANCE` relative, so the rule reads it at eps = 0 (stated,
        `NORM_CLAMP_NEGLIGIBLE`). Fixed rows are never clamped when n ms >= floor^2 (exact); below it the norm is the
        linear map x / floor, not derived. Over Gaussian rows (`clamp_error`) the error is that of a clamp at most this
        likely, read at the smallest coefficient c >= 1/n of any expectation."""
        from ..constants import MOMENT_TOLERANCE
        why = f"first-step coefficients of {op.output.name}: a clamped L2 norm divides by max(||x||, eps); "
        if floor == 0 or (fixed and n * ms >= floor ** 2):
            return
        if ms == 0 or fixed:
            raise FirstStepRefused(why + "a zero input, or rows of fixed norm below it, make it the linear map "
                                   "x / eps, not derived")
        if not (gaussian and n > 2):
            raise FirstStepRefused(why + "the law of its clamped rows is not derived")
        log_p, log_relative = clamp_error(n, ms, floor)
        if log_relative > math.log(MOMENT_TOLERANCE):
            raise FirstStepRefused(why + f"its clamped rows (probability at most {math.exp(min(log_p, 0)):.3g}) "
                                   f"change the step by up to {math.exp(min(log_relative, 700)):.3g}, beyond "
                                   f"{MOMENT_TOLERANCE:g} relative")
        sc.state(NORM_CLAMP_NEGLIGIBLE)

    def _concentrates(self, op, x, dims, eps, ms, n, kind, kurt):
        """Refuse the at-mean reading of a statistic of underived law where it does not concentrate (`Stat.gated`, an
        atom below E m - eps, a fixed-size group); ``kurt()``: the kurtosis of the entries the statistic squares."""
        name = op.output.name
        if x.gated:
            raise UnsupportedFirstStepError(
                self.kind, op, f"{name}: its rows' mean square carries per-use factors (`Stat.gated`) and varies per "
                "use, so the step is an expectation over the per-use latent, with no closed form or certified "
                "enclosure derived")
        def floor(atom):
            return 0.0 if kind == "layer" else atom.floor       # centring removes a constant row

        if x.atom is not None and eps + floor(x.atom) < ms:      # `inverse_bounded`, the floor beside eps
            raise UnsupportedFirstStepError(self.kind, op, f"{name}: its entries have an atom (`Stat.atom`) of floor "
                                            f"{floor(x.atom):.3g} below E m - eps: the statistic nears it with positive "
                                            "probability at every group size, so rare uses set E 1/(m + eps), and the "
                                            "backward shares the atom's draw; that law is not derived")
        jensen = (kurt() - 1) / n * (ms / (ms + eps)) ** 2
        row = x.row_atom
        if row is not None and row.mass > 0 and (eps + floor(row) == 0 or row.mass * ms / (eps + floor(row)) > jensen):
            raise UnsupportedFirstStepError(self.kind, op, f"{name}: its rows sit at an atom (`Stat.row_atom`) with "
                                            f"probability {row.mass:.3g}, adding up to q E m / (eps + floor) to the "
                                            "at-mean reading's relative error, beyond its Jensen gap")
        if not any(d.size.powers for d in dims):
            raise UnsupportedFirstStepError(self.kind, op, f"{name}: its statistic over a fixed-size group of rows "
                                            "whose law is not derived: a Theta(1) Jensen gap at every width")

    def _radial_share(self, op, g, whole):
        """g's share along the normalised rows (`Stat.radial`, the whole tensor's)."""
        if not g.projected or (whole and g.radial is not None):
            return g.radial
        raise UnsupportedFirstStepError(self.kind, op, "a gradient whose share along each group's normalised rows is "
                                        "not derived (`Stat.radial`: none, or the whole tensor's read per group)")

    def _profile_floor(self, op, g, kind, expected, n):
        """Each coordinate's gradient mean square through the normalisation, per unit of g's: with dx_i = (g_i - [mean g]
        - y_i <y, g> / n) / rho, E y^2 = t, to O(1/n^2): (p_i (1 - a) + b) / rho^2, a = 2t / n (LayerNorm (2 + 2t) / n),
        b = t^2 / n (LayerNorm (1 + t^2) / n), whose mean over a unit-mean profile is the rule's 1 - removed; ``expected``
        averages over the statistic's law. A profile's zero rows get the floor b (`NORM_PROFILE_FLOOR`)."""
        over = op.attrs["over"]
        if over.groups != 1 or set(over.extents) != set(op.output.dims):
            raise UnsupportedFirstStepError(self.kind, op, "a gradient profile (`Stat.profile`) through a normalisation "
                                                           "over other than all of its features")
        centre = 1 / n if kind == "layer" else 0
        return g.profile * expected(1 - 2 * centre, -2 / n) + expected(centre, 0, 1 / n)

    def limit(self, op, model, xs, layer, name):
        """The normalisation (the executor's, without its gain), then the gain as a product. An L2 norm over growing
        dims divides by a sum over them: true sum = r^power x coef x the particles' sum."""
        axes = model.act_axes(op.output)
        reduction = op.attrs["over"]
        over, clamp = reduction.extents, op.attrs.get("clamp", False)
        grows = [d for d in over if isinstance(d, Dim) and model.layout.grows(d)]
        coef, power = model.layout.sum_factor(grows)
        lead = xs[0].value.lead
        grouped = next((d for d in over if isinstance(d, Dim)), None) if reduction.groups > 1 else None
        if grouped is not None and model.layout.vsize(grouped) % reduction.groups:
            raise LimitRefusal(f"{name}: {reduction.groups} groups of {grouped.name} (particle width "
                               f"{model.layout.vsize(grouped)}): the group count must divide the particle width")
        eps = _eps(op, model.ctx)

        def normalise(a):
            return _normalise(op, a, None, model.ctx)
        held = model.eps_moments.get(op.output.name)
        held = held if lead is not None and op.attrs["norm_kind"] != "l2" else None
        dims = reduction.executed(len(axes))
        init = model.init_input(name, xs[0].value)
        rows = [d for d in op.output.dims if d not in over and model.layout.grows(d)]
        sampled = bool(rows) and not power and held is None and lead is not None and lead >= 0    # law-sampled rows
        if model.at_init:
            particles = tuple(i for i, axis in enumerate(axes[:len(axes) - len(over)])
                              if isinstance(axis, Dim) and model.layout.grows(axis)) if sampled else ()
            found = _degenerate(op, xs[0].value, xs[0].shape, coef, power, eps, held, particles)
            if found is not None and found[1] and lead is not None and _order(op, xs[0].value, power) > 0 \
                    and _outgrows(op, xs[0].value, xs[0].shape, coef, power, found[2]):
                model.refuse(f"{name}: {found[0]}")
                model.degenerate_at_init(name, None)
            elif found is not None:
                model.degenerate_at_init(name, found[0], found[2])
            else:
                model.degenerate_at_init(name, None)
        else:
            model.record_reach(name, _reach(op, xs[0].value, init, xs[0].shape, coef, power, eps))
        if clamp:
            out = _clamped_l2(op, model, xs[0], axes, dims, name, coef, power)
        elif held is not None:
            out = _held_eps(op, model, xs[0], axes, dims, name, held)
        elif op.attrs["norm_kind"] == "l2" and grows:     # eps against the particles' sum, not the true one
            out = model.smooth(lambda a: normalise(a) / math.sqrt(coef), op, xs[0], axes, name,
                               shift=Fraction(-power, 2), all_orders=True)
        else:
            out = model.smooth(normalise, op, xs[0], axes, name,
                               radial=(_share(op, eps), dims, reduction.split(len(axes))), all_orders=True)
        if sampled:
            _tail_guard(op, model, name, out, layer, _floor(op, xs[0].value, power, eps) > 0)
        if op.param is not None:
            from .. import torch_ops
            def gain(a, w):
                channel = op.attrs.get("channel_axis")
                return torch_ops.gain(a, w if channel is None else torch_ops.channel_gain(w, channel, a.dim()))
            out = model.tape.bilinear(gain, out, model.param(op, layer), axes, name=name)
        return out


STATISTICS = {"layer": "centred mean square", "rms": "mean square", "l2": "sum of squares"}


def _centred(op, a):
    """What the statistic squares: ``a`` centred per statistic for LayerNorm, else ``a``."""
    if op.attrs["norm_kind"] != "layer":
        return a
    return a - _per_statistic(op, a, lambda t, ds: t.mean(ds, keepdim=True))


def _statistic(op, a, coef, centred=None):
    """Per statistic (broadcast over its entries), what the normaliser divides by of coefficients ``a`` (an l2 norm's
    true sum: times ``coef``; a clamp's: the squared norm it compares with eps squared); ``centred``: `_centred`'s of
    ``a`` where given."""
    centred = _centred(op, a) if centred is None else centred
    l2 = op.attrs["norm_kind"] == "l2"
    return coef * _per_statistic(op, centred.pow(2), lambda t, ds: t.sum(ds, keepdim=True)) if l2 else \
        _per_statistic(op, centred.pow(2), lambda t, ds: t.mean(ds, keepdim=True))


def _order(op, x, power):
    """The true statistic's order in r: r^(2 lead + l2's growing power) times the leading coefficients' (`_statistic`)."""
    return 2 * x.lead + (power if op.attrs["norm_kind"] == "l2" else 0)


def _against(op, eps) -> float:
    """What the statistic is compared with: eps, a clamp's eps squared."""
    return eps ** 2 if op.attrs.get("clamp") else eps


def _floor(op, x, power, eps) -> float:
    """eps against the leading coefficients' statistic in the limit: it counts only at order 0 (below it eps
    dominates: `_degenerate`; above it vanishes as r grows)."""
    return _against(op, eps) if _order(op, x, power) == 0 else 0.0


CANCELLED = MOVED_TOL ** 2    # a statistic within per-entry rounding (`MOVED_TOL`) of its input's mean square
SINGULAR = "along a step its singularity in c sits at the eps scale, below what the logits resolve"


def _degenerate(op, x, shape, coef, power, eps, held, particles=()) -> tuple[str, bool, object] | None:
    """(why, whether eps-dominated, which entries: None for all) the statistic the normaliser divides by is zero or
    eps-dominated at init on some statistic (R1 / R2, `cross_arch_conversion.md` §2), or None: its input exactly zero;
    its statistic a cancellation (at most `CANCELLED` of the input's mean square, e.g. LayerNorm of entries all equal);
    or, eps not held at the statistic's scale (`_held_eps`), the true statistic of order below r^0, or at the base
    shape (r = 1, its smallest value for an order at least 0) at most eps (`_against`; a clamp's clamped rows). Both
    kinds are marked. Eps-dominated of order above r^0 the limit drops eps that the base shape's value is set by: refused
    outright (`Norm.limit`); the rest only where a step moves them. A clamp is linear (x / eps) below its threshold, so
    its zero rows are clamped, not singular. An undetermined input is refused already (`Tape.record`). Rows that are
    ``particles`` (axes) of a law are draws of it, averaged by the limit: at order 0 none is marked (eps is in the
    limit, a sub-eps draw's radius sqrt((s0 + eps) / s(u)) is positive and `_reach` reads it), unlike a fixed row,
    which eps dominates at every width; above order 0 (mass p = O(eps^(k/2)) below eps at the input's order k,
    `_tail_guard`) a slice of N is a tail draw where at most one is below eps (two or more: probability at most
    (N p)^2 / 2, a sub-population at eps, refused)."""
    import torch
    clamp = op.attrs.get("clamp")
    what = "norm" if clamp else STATISTICS[op.attrs["norm_kind"]]
    dominated = f"its {what} is eps-dominated at init"
    if x.undetermined:
        return None
    if x.lead is None:
        return (f"{dominated} (its input is exactly zero): eps sets its output", True, None) if clamp else \
            (f"its {what} is zero at init (its input is exactly zero): {SINGULAR}", False, None)
    a = x.terms[x.lead].coef.double().expand(shape)
    statistic = _statistic(op, a, coef)
    cancelled = torch.zeros_like(statistic, dtype=torch.bool) if clamp else \
        statistic <= CANCELLED * _per_statistic(op, a.pow(2), lambda t, ds: t.mean(ds, keepdim=True))
    order, at_eps = _order(op, x, power), (statistic <= _against(op, eps)) & ~cancelled
    if particles and not clamp:
        at_eps = at_eps & (at_eps.sum(particles, keepdim=True) > 1) if order > 0 else torch.zeros_like(at_eps)
    dominates = held is None and (order < 0 or bool(at_eps.any()))
    found = [f"its {what} is zero at init (a cancellation, at most {CANCELLED:g} of its input's mean square): "
             f"{SINGULAR}"] if cancelled.any() else []
    if dominates:
        then = (" at the base shape, which the limit (where the statistic outgrows eps) does not describe" if order > 0
                else ", so the loss along a step is eps-dominated")
        found.append(f"{dominated} (order r^{order}, smallest value at the base shape {statistic.min().item():.3g} "
                     f"against eps {eps:g}): eps sets its output{then}")
    if not found:
        return None
    return "; ".join(found), dominates, None if dominates and order < 0 else cancelled | at_eps & dominates


def _outgrows(op, x, shape, coef, power, rows) -> bool:
    """Whether a growing statistic's eps-dominated ``rows`` may outgrow eps in the limit: a row nonzero at an order e of x
    whose statistic grows (2 e + l2's power > 0), or on the support of a floor at such an order (its unknown part); a
    clamp's other rows stay clamped (x / eps, `_clamped_l2`). Orders the series represents (no CLT fluctuation)."""
    if not op.attrs.get("clamp"):
        return True
    import torch
    parts = [term.coef for e, term in x.terms.items() if 2 * e + power > 0]
    if x.floor is not None and 2 * x.floor.order + power > 0:
        parts.append(torch.ones(()) if x.floor.support is None else x.floor.support)
    live = torch.zeros((), dtype=torch.bool)
    for part in parts:
        live = live | (_statistic(op, (part != 0).double().expand(shape), coef) > 0)
    return bool((live & rows).any())


def _reach(op, x, init, shape, coef, power, eps):
    """The step's distance ratio rho toward the normaliser's nearest singularity in c, per entry (one per statistic): along
    x0 + c u a statistic's s(c) + eps (s `_statistic` at x0's leading order) has complex zeros at |c| = R =
    sqrt((s(x0) + eps) / s(u)), so rho = |c| / R = sqrt(s(x - x0) / (s(x0) + eps)); the normalisation is analytic in c
    on the stencil iff rho < 1 at its largest c (`cross_arch_conversion.md` §2). A clamp x / max(|x|, eps), linear below
    its threshold and smooth above: |x - x0| / ||x0| - eps|, the distance to the kink. An entry of the change the
    statistic squares (LayerNorm's centred) within `MOVED_TOL` of its statistic's largest |x0| is rounding, zeroed. Zero
    for no change; infinite for a change where the distance is zero, one outgrowing x0's order, or an undetermined
    input (its value is refused already)."""
    import torch
    if x.undetermined or init.undetermined:
        return math.inf
    e = init.lead
    if e is None or x.lead is not None and x.lead > e:
        return 0.0 if x.lead is None else math.inf
    a0 = init.terms[e].coef.double().expand(shape)
    change = _centred(op, (x.coef(e).double() if x.coef(e) is not None else torch.zeros_like(a0)) - a0)
    largest = _per_statistic(op, a0.abs(), lambda t, ds: t.amax(ds, keepdim=True))
    change = torch.where(change.abs() > MOVED_TOL * largest, change, 0.0)
    s0, ds = _statistic(op, a0, coef), _statistic(op, change, coef, centred=change)
    floor = _floor(op, init, power, eps)
    room = (s0.sqrt() - math.sqrt(floor)).abs() if op.attrs.get("clamp") else (s0 + floor).sqrt()
    return torch.where(ds > 0, ds.sqrt() / room, torch.zeros_like(ds))


def _tail_guard(op, model, name, out, layer: int, fixed: bool) -> None:
    """A normaliser over a fixed statistic of d free entries (d - 1 centred), its rows particles of a law: its leading
    gradient's RMS, E ||x||^-2, has a particle estimate of variance E ||x||^-4. Where eps vanishes in the limit (not
    ``fixed``) that is finite iff the input's vanishing order (`Orders`, at most d) exceeds 4, 8 under a step linear in
    the gradient (SGD), whose b reads it twice (`NORMALISER_TAIL`); at most that or underived, the gradient pulled back
    through ``out`` is refused (`Tape.refuse_gradient`; its forward value stands) except along the producer's inputs
    radial there (`Primitive.radial_inputs`: a change O(|x|), so J(x) times it is bounded; none under centring). Where
    the limit keeps eps (``fixed``: order 0, `_floor`) eps bounds every derivative, so every moment is finite: such an
    order is read under `FIXED_EPS_PARTICLES`. The orders are over feature entries (`Primitive.vanishing_order`)."""
    from . import of
    centred = op.attrs["norm_kind"] == "layer"
    orders = Orders(model.ctx)
    order = None if couples_slots(op) else orders.of(op.inputs[0], reduction_count(op, model.ctx) - centred)
    linear = any(h.transform is not None and h.transform.linear for h in model.hyper.values())
    threshold = 8 if linear else 4
    if order is not None and order > threshold:
        if not fixed:
            model.rests_on(op.output.name, NORMALISER_TAIL)
        for stated in orders.stated:
            model.rests_on(op.output.name, stated)
        return
    if fixed:
        model.rests_on(op.output.name, FIXED_EPS_PARTICLES)
        return
    why = "no vanishing order is derived for it" if order is None else f"it vanishes with order {order}"
    producer = op.inputs[0].producer      # centring can cancel a radial change's O(|x|) bound: none is radial
    radial = () if producer is None or centred else of(producer).radial_inputs(producer, orders, threshold)
    if not radial:
        model.tape.refuse_gradient(out, f"{name}: its input {op.inputs[0].name}: {why}: the gradient through it "
                                   "reads E ||x||^-2 and its particle estimate E ||x||^-4, eps-dominated at order "
                                   f"{threshold} or below and not sampled by the particles")
        return
    for i, t in enumerate(producer.inputs):
        if i not in radial:
            model.refuse_gradient_of(t, producer, layer, f"{name}: its input {op.inputs[0].name}: {why}: the gradient "
                                     f"through it (via {t.name}) reads E ||x||^-2 and its particle estimate "
                                     f"E ||x||^-4, eps-dominated at order {threshold} or below and not sampled by the "
                                     "particles")
    model.rests_on(op.output.name, DELTA_RULE_ROWS)


class Orders:
    """`Primitive.vanishing_order`'s view: ``of(t, n)``, a lower bound on t's order at 0 over n of its feature entries
    along its producers; a graph input: ids never vanish (one-hot), a dense one is standard normal (n); None where no
    rule derives one. ``numel``: entry counts at ``ctx``'s shape; ``stated``: what the orders read rest on."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.stated: list[Stated] = []

    def numel(self, dims) -> int:
        return self.ctx.numel(list(dims))

    def of(self, t: Tensor, n: float) -> float | None:
        from . import of
        from ..torch_ops import ENCODINGS
        if t.producer is not None:
            return of(t.producer).vanishing_order(t.producer, self, n)
        return math.inf if ENCODINGS[t.encoding].from_ids else n


def _clamped_l2(op, model, x, axes, dims, name, coef, power):
    from ..tp.select import TIED, refuse_untracked
    from ..tp.series import UNDETERMINED, Families, Scalar, Series, l2_clamp_branches, par_even
    from ..tp.tape import Node, Unknown
    import torch
    from ..torch_ops import per_group

    def square_sum(a):
        return _per_statistic(op, a, lambda t, ds: t.sum(ds, keepdim=True))

    eps = _eps(op, model.ctx)
    decision = []       # the refusals every read of the branch decision carries

    def refuse(message):
        decision.append(message)
        model.refuse(message)
    if eps > 0 and isinstance(x.noise(), Unknown):     # continuous across its threshold: no jump at the leading term
        model.rests_on(op.output.name, CLAMP_BRANCH_PARTICLES)
    else:
        refuse_untracked(x, refuse, name)
    below, branches, ties, unknown = l2_clamp_branches(x.value, square_sum, eps, Scalar(coef, power),
                                                       x.zeros(model.dtype))
    if ties:
        refuse(f"{name}: {TIED if eps > 0 else 'a zero input at a nonpositive epsilon (the divisor is zero)'}"
               f" at {ties} positions")
    if unknown:
        refuse(f"{name}: the clamp's branch: {UNDETERMINED} at {unknown} positions")
    tape, out = model.tape, None
    # A threshold decision depends on the joint input law, even when the selected branch is linear.
    parity, dependencies = par_even(x.value.parity), Families()     # (its unknown part's included)
    for part in x.value.terms.values():
        dependencies |= part.dependencies

    def masked(mask):
        if bool(mask.all()) and not decision:
            return x
        gate = Node(Series.of(mask.to(model.dtype), parity=parity, dependencies=dependencies), axes, x.shape)
        gate.set_noise(x.noise)     # decided from x's coefficients: as exact as they are
        gate.refused = frozenset(decision)
        return tape.bilinear(torch.mul, x, gate, axes)

    if bool(below.any()):
        out = tape.scale(masked(below), Scalar(1 / eps if eps > 0 else 0.0), name)
    for mask in branches:
        branch = masked(mask)

        def normalise(a, mask=mask):
            squared = coef * square_sum(a.square())
            safe = torch.where(mask & (squared != 0), squared, torch.ones_like(squared))
            return a * torch.rsqrt(safe) * mask

        radial = None
        if power == 0:
            split = op.attrs["over"].split(len(axes))
            radial = (lambda a: per_group(a, dims, split, lambda g, ds: torch.zeros_like(g.sum(ds, keepdim=True))),
                      dims, split)
        value = tape.smooth(normalise, [branch], [0], axes, shift=Fraction(-power, 2), odd=True,
                            name=name, radial=radial, all_orders=True)
        out = value if out is None else tape.add(out, value, name)
    gain = op.attrs.get("constant_gain", 1.0)
    return out if gain == 1 else tape.scale(out, Scalar(gain), name)


def _held_eps(op, model, x, axes, dims, name, held):
    """The norm with its eps held at its moment's derived scale r^held (`LimitModel.eps_moments`: the derivation's
    regime, eps a fixed fraction of the moment at every width). The input is read at its own lead (eps negligible past
    the held scale, eps itself at it); an input below the held scale (a run off the derivation) is read at it, where
    eps dominates."""
    lead = x.value.lead
    shift = -lead if 2 * lead >= held else -held / 2
    eps = _eps(op, model.ctx) if 2 * lead <= held else 0.0
    model.held.add(op.output.name)
    scaled = model.tape.smooth(lambda a: a, [x], [1], axes, shift=shift, odd=True, name=f"{name} held eps")
    return model.tape.smooth(lambda a: _normalise(op, a, None, model.ctx, eps), [scaled],
                             [0 if 2 * lead >= held else None], axes, odd=True, name=name,
                             radial=(_share(op, eps), dims, op.attrs["over"].split(len(axes))), all_orders=True)


def _share(op, eps: float):
    """`radial_share` as a map of x; None at eps = 0, where it is identically zero."""
    return None if eps == 0 else lambda a: radial_share(op, a, eps)


def radial_share(op, x, eps):
    """share = eps / (ms + eps), kept over the normalised dims: x . J^T g = share f(x) . g (J x = share f(x))."""
    from ..torch_ops import per_group
    reduction = op.attrs["over"]
    dims = reduction.executed(x.dim())
    kind = op.attrs["norm_kind"]

    def share(a, axes):
        if kind == "layer":
            a = a - a.mean(axes, keepdim=True)
        ms = a.pow(2).sum(axes, keepdim=True) if kind == "l2" else a.pow(2).mean(axes, keepdim=True)
        return eps / (ms + eps)
    return per_group(x, dims, reduction.split(x.dim()), share)


def not_feature_statistics(op) -> str | None:
    """Why the statistic is not one over the trailing feature dims (which prediction and first-step rules read), or
    None."""
    over = op.attrs["over"]
    if over.axes is not None or over.groups != 1:
        where = "" if over.axes is None else "executed axes "
        return f"norm {op.output.name} reduces {where}{over}, not its trailing feature dims as one statistic"
    return None


def _normalise(op, x, w, ctx, eps=None):
    """The executor's normalisation of ``x`` (without its gain unless ``w``); ``eps``: instead of the op's."""
    from .. import torch_ops
    reduction = op.attrs["over"]
    rank = reduction.rank
    if (channel := op.attrs.get("channel_axis")) is not None:
        source, = op.inputs
        _, _, entries = _labels(source, reduction, channel, op.output.name)
        rank = len(entries)
    if rank is not None and x.dim() != rank:
        # Metadata-only views can insert a position run without moving a trailing feature suffix.
        source, = op.inputs
        order = source.physical_layout or term.placement(source)
        width = len(reduction.extents)
        relative = channel is None or -width <= channel < 0
        if (reduction.axes is not None or not relative or not order
                or order[-width:] != reduction.extents or x.dim() < width):
            raise ValueError(f"{op.output.name}: reduction over {reduction.extents} requires rank {rank}, "
                             f"got {x.dim()}")
    out = torch_ops.norm(x, reduction.executed(x.dim()), w, eps=_eps(op, ctx) if eps is None else eps,
                         kind=op.attrs["norm_kind"], clamp=op.attrs.get("clamp", False),
                         channel_axis=op.attrs.get("channel_axis"), split=reduction.split(x.dim()))
    gain = op.attrs.get("constant_gain")            # absent for a unit gain (`norm`): no multiply by 1
    return out if gain is None else out * gain


def reduction_count(op, ctx) -> int:
    """The number of entries one statistic of the op sums over at ``ctx``'s shape (exact position counts)."""
    over = op.attrs["over"]
    return ctx.numel([e for e in over.extents if isinstance(e, Dim)]) // over.groups \
        * math.prod(ctx.position_count(e.expr) for e in over.extents if not isinstance(e, Dim))
