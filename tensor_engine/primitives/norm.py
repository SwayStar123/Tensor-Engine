"""norm: RMSNorm / LayerNorm / unit-L2 norm over ``over`` (``norm_kind``, a `Reduction`), optionally times a learned
gain."""
from __future__ import annotations

import math
from dataclasses import replace
from fractions import Fraction
from typing import Annotated, Literal, get_args

from .. import affine_lineage, lineage, provenance, rulelang, rules
from ..assumptions import (BOUNDED_CENTRED_SHARE, BOUNDED_RADIAL_SHARE, CLAMP_BRANCH_PARTICLES, DELTA_RULE_ROWS,
                           FIXED_EPS_PARTICLES, FIXED_NORM_GROUP_ENTRIES, FLOOR_ROWS_CHECK, LAYER_NORM_UNCORRELATED,
                           NORM_EPS_NEGLIGIBLE,
                           NORMALISER_TAIL,
                           SHARED_BATCH_MEAN,
                           UNCORRELATED_COPY_GRADIENTS, Coherence, Stated)
from ..capture import Law
from ..checks import Record
from ..claims import CENTRED_MEAN_SQUARE, NORM_SIGN_EQUIVARIANT
from ..errors import DerivationError, FirstStepRefused, LimitRefusal
from ..exponents import ONE, Mono, mono_max
from ..graph import SUMMED, Count, Dim, Graph, Reduction, Tensor, count_value
from ..tp import MOVED_TOL
from ..lipschitz import UNIT_BOUND, OpBound, const, extent, feature_axes, no_rule, normaliser, trailing
from ..overlap import Carry, Role
from ..rulelang import (COPIES, DX, G, NOTHING, ONE_, UPDATE, Absent, Cat, Flag, If, Input, Let, Need, Ref, Saturate,
                        Str, Sub, Sum, Term, Var, broadcast_pick, claim, str_eq)
from ..rulelang import semantics
from ..defn import term
from .base import (first_order, init_gain, ANY, AT_LEAST, AT_MOST, EXACT, FEATURES, MAPS, NORMALISED, PARAM, POSITION,
                   SCALE, UNIT, Base, BaseValue, Dependence, FloorRows, InitRows, OwnGains, Premise,
                   Primitive, RowMultiple, Sums, Tail, UnsupportedFirstStepError, backward_sum, bounding,
                   constant_start, couples_slots, floor_bound, floor_ratio, floor_read, gradient_formed,
                   mapped_parameter, passes, per_entry_support, refuse_unknown_gain, rescaled, undeclared,
                   unit_start, unknown_value, use_positions, weight_gradient)
from .base import forward_accumulation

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

# the norm kinds `NORM_SIGN_EQUIVARIANT` proves, and their facts
_SIGN_EQUIVARIANT = {"rms": "rms_sign_equivariant", "l2": "l2_sign_equivariant"}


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


def _fixed_entries(op, graph=None, undeclared: int | None = None) -> int | None:
    """Entries per statistic when every reduced extent is structurally fixed and known; ``undeclared``: the size read
    for a fixed dimension without a declared extent (None: unknown, the result None)."""
    over = op.attrs["over"]
    if any(e.scale != ONE for e in over.extents if isinstance(e, Count)):
        return None

    def fixed(expr):
        if isinstance(expr, Dim):
            size = expr.extent if expr.extent is not None or expr.size.powers else undeclared
        elif isinstance(expr, tuple) and graph is not None:
            base, scale = graph.position_extents.get(expr[1:], (None, None))
            size = base if scale == ONE else None
        else:
            size = None
        if size is None:
            raise LookupError
        return size

    try:
        return math.prod(count_value(e if isinstance(e, Dim) else e.expr, fixed) for e in over.extents) // over.groups
    except LookupError:
        return None


def _copy_statistic_axes(x, over):
    """Logical feature axes of a feature-only statistic, checked against its executed layout when known."""
    layout = x.physical_layout
    if layout is None or any(not isinstance(e, Dim) or x.dims.count(e) != 1 for e in over.extents):
        return frozenset()
    axes = over.executed(len(layout))
    if len(axes) != len(over.extents) or any(
            axis < 0 or axis >= len(layout) or layout[axis] != dim for axis, dim in zip(axes, over.extents)):
        return frozenset()
    return frozenset(x.dims.index(e) for e in over.extents)


def _copied_at_executed_depth(op, graph, recurrence, axes) -> bool:
    """Use only guaranteed block reads from the finite prefix and cycle."""
    from .. import roles
    from . import of
    x = op.inputs[0].name

    def copied(state):
        zeros, copies = state
        return not zeros[x] and axes <= copies[x]

    ancestors = Graph.upstream_ops(op.inputs)
    streams = {graph.stream_of(o.output).name for o in ancestors if of(o).stream_role is not None}
    if not streams:
        return copied(recurrence.states[0])
    if len(streams) != 1:
        return False                     # no aligned block index for two independent executions
    (name,) = streams
    block = roles.blocks(graph).get(name)
    if block is None:
        return copied(recurrence.states[0])
    depth = of(block.stream.producer).stream_depth(block.stream.producer)
    declared = graph.base_depths.get(name)
    count = max(1, declared or 1)
    if op in block.ops:
        # Nonnegative powers never execute fewer blocks than the declared reference count.
        executed = count if all(power >= 0 for _, power in depth.powers) else 1
        return any(map(copied, recurrence.states[:executed]))
    if declared is not None and depth == ONE:
        return copied(recurrence.at(count - 1))
    # An unknown final index can use only facts that hold throughout the recurrence.
    return all(map(copied, recurrence.states))


def _layer_failures(op, d) -> Annotated[dict[Stated, tuple[str, str | None]], Record]:
    """The lineage and the executed-copy recurrence are independent witnesses."""
    if op.attrs["norm_kind"] != "layer":
        return {}
    x, over = op.inputs[0], op.attrs["over"]
    axes = _copy_statistic_axes(x, over)
    fixed = (_fixed_entries(op, d.graph) or 0) if axes else 0
    found = affine_lineage.lineage(x, d, size=over.size if axes else ONE, fixed=fixed, over=over.extents)
    failures = {}
    if "share" in found:
        reason = affine_lineage.reason(x, f"{x.name}: centring removes its leading constant at init")
        failures[BOUNDED_CENTRED_SHARE] = (reason, found["share"])
    if "mean" in found:
        reason = affine_lineage.reason(x, f"{x.name}: a leading uniform mean at init")
        failures[LAYER_NORM_UNCORRELATED] = (reason, found["mean"])
    if axes:
        from ..onset import copies_at_init
        zero = frozenset(p for p, scales in d.scales.items() if scales.sigma is None)
        if (_copied_at_executed_depth(op, d.graph, copies_at_init(d.graph, zero), axes)
                and (found or affine_lineage.energy(x, d))):
            reason = f"{x.name}: every entry in each statistic is an exact copy at an executed read at init"
            failures.setdefault(BOUNDED_CENTRED_SHARE, (reason, found.get("mean")))
            if not found and (provenance.count_grows(over.size) or fixed > 1):
                failures[LAYER_NORM_UNCORRELATED] = (reason, None)
    return failures


def _require_mean_law(op, ctx):
    """Both the init prediction and the first-step sweep read the centred second moment here."""
    failed = ctx.refuted(op, LAYER_NORM_UNCORRELATED.name)
    if failed is not False:
        reason = "refuted premise" if failed else "missing derivation or rule evidence"
        raise FirstStepRefused(f"{op.output.name}: the unit constant and first-step constants read a centred "
                               f"mean square ({reason}: {LAYER_NORM_UNCORRELATED.name})")


def _centred_single(op, shape=None) -> bool:
    """A layer norm whose statistic is over one entry: x - mean(x) is the constant 0."""
    reduction = op.attrs["over"]
    entries = (_fixed_entries(op) if shape is None else
               math.prod(shape[a] for a in reduction.executed(len(shape))) // reduction.groups)
    return op.attrs.get("norm_kind") == "layer" and entries == 1


HAS_GAIN, ZERO_GAIN, FLOOR_BOUND = Flag("has_param"), Flag("zero_gain"), Flag("floor_bound")
L2, CENTRED = str_eq(Str("norm_kind"), "l2"), str_eq(Str("norm_kind"), "layer")
GAIN = If(HAS_GAIN, Need(Var("sigma"), "the norm gain's sigma"), ONE_)
# a unit-L2 norm over D entries makes each entry D^-1/2 (unit-RMS: 1) (claims.L2_NORM_OUTPUT)
L2_SHIFT = If(L2, Term(claim("L2_NORM_OUTPUT", gain=ONE_, size=Var("over_size")), 0, 1), ONE_)
# the length of a unit-L2 norm's output vector: size / 2 (unit-RMS: 1)
L2_LENGTH = Sub(ONE_, L2_SHIFT)
# its gain's (claims.RMS_NORM_OUTPUT, for any input), then the unit-L2 conversion
OUTPUT = Sum(Term(claim("RMS_NORM_OUTPUT", gain=GAIN), 0, 1), L2_SHIFT)
# the root of the moment m the floor is added to (`Norm.eps_moment`): the input's RMS, an l2 norm's vector length
ROOT = Sum(Input(0), L2_LENGTH)


def through_floor(nominal):
    """``nominal`` (the eps-free reading of a quantity with one factor 1 / D) through the divisor D^2 = m + eps or
    max(m, eps) on the branch the base moment selects: on the floor-bound branch (`floor_bound`: E m at most eps at
    the base build) D is sqrt(eps), so it is ``nominal`` times m^1/2 (y = G z / D, ms(y) = W m / D^2; the backward
    (u_perp + rho u_par) / D); else ``nominal``. The forward reading is an upper bound under every row law; that it
    is attained is `assumptions.floor_attained`. Past the branch's crossover (`solve._eps_crossovers`) the
    coefficients resting on it are undetermined (`parameterization.PastCrossover`); the limit, D^2 ~ max(m, eps), is
    not read."""
    return If(FLOOR_BOUND, Sum(nominal, ROOT), nominal)


def _eps(op, ctx=None) -> float:
    """The executed eps: the dtype's machine eps where it is the default (the traced dtype's without ``ctx``)."""
    if op.attrs.get("default_eps") and ctx is not None:
        import torch
        return torch.finfo(ctx.dtype).eps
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
        generic = term.laid_out(x, features, b)         # one position run absorbs the axes the layout leaves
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
        if not held:
            raise ValueError(f"{name}: the executed axis {a} the reduction names does not hold {e}")
        over[lab] = None
    return order, tuple(over), entries


def _fits(layout: tuple, rank: int) -> bool:
    """Whether a tensor of ``rank`` axes is the layout's, or without all its size-1 entries (the default ``g.seq``
    among them, which a module's tensor drops)."""
    return len(layout) - rank in (0, sum(not isinstance(e, (Dim, str)) and e in (1, ONE) for e in layout))


def _entries(x, reduction, channel: int | None, name: str, features, b, position, rank: int, axes: tuple) -> tuple:
    """One label per executed axis: the recorded layout's (without its size-1 entries, the default ``g.seq`` among
    them, where a module's tensor drops them and its rank is shorter), else the engine's (batch, positions, *dims) as
    the reduction's and the channel's named axes place them (no axes named: the canonical one). Refused where the
    named axes leave the batch or the features' placement undetermined."""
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


class Norm(BaseValue, FloorRows, InitRows, RowMultiple, Primitive):
    kind = "norm"
    sums_operands = False
    unit_constant = False
    gradient_order = first_order
    first_step_profile = MAPS  # `Stat.profile`: its projection adds a floor to every coordinate
    sums = Sums.DECLARED
    layout_preserving = True
    equivariant = True
    constant_param = True                   # starts at ones
    assumes = (BOUNDED_RADIAL_SHARE,)

    def keeps_entries(self, op):
        return False

    def vanishing_order(self, op, orders, n):
        """Over its whole statistic at eps 0 the output's norm is its root count: infinite; with eps (|y| ~ |x| /
        sqrt(eps) near 0) or over fewer entries, scaled by a bounded factor: the input's order there."""
        whole = n >= reduction_count(op, orders.ctx) and _against(op, _eps(op, orders.ctx)) == 0
        return math.inf if whole else orders.of(op.inputs[0], n)

    def defn(self, op):
        """x (centred: x - mean x) over its root mean square (an l2 norm's root sum of squares, clamped below at eps
        or eps added to the square), over the reduction's entries (one statistic per group), times the gain."""
        reduction, kind = op.attrs["over"], op.attrs["norm_kind"]
        labels, over, entries = _labels(op.inputs[0], reduction, op.attrs.get("channel_axis"), op.output.name)
        y = xs = term.Input(labels, 0)
        centres = None
        if kind == "layer":
            x = op.inputs[0]
            centres = (frozenset(reduction.executed(len(x.dims))) if reduction.axes is None
                       else _copy_statistic_axes(x, reduction))
            mean = term.red("mean", over, xs, "mean", reduction.groups)
            y = term.co("sub", xs, mean, grads=(None, "mean gradient"))
        eps = term.Const((), lambda ctx: _eps(op, ctx))
        square = term.red("sum" if kind == "l2" else "mean", over, term.co("sq", y), "mean square", reduction.groups)
        if op.attrs.get("clamp"):
            y = term.co("div", y, term.co("clamp", term.co("sqrt", square), attr=_eps(op)),
                        grads=(None, "radial gradient"))
        else:
            y = term.co("mul", y, term.co("rsqrt", term.co("add", square, eps)), grads=(None, "radial gradient"))
        if op.param is not None:
            gain = _gain_labels(op.param.out_dims, op.attrs.get("channel_axis"), op.output.name, labels, entries)
            y = term.co("mul", y, term.Param(gain, tuple(("out_dims", j) for j in range(len(gain)))),
                        grads=(None, "weight gradient"))
        constant_gain = op.attrs.get("constant_gain")         # absent for a unit gain
        if constant_gain is not None:
            y = term.co("mul", y, term.Const((), lambda ctx: constant_gain))
        return term.Defn(y, lambda xs_, w, ctx: _normalise(op, xs_[0], w, ctx),
                         origins=() if _centred_single(op) else (0,), centres=centres)

    rule_set = rulelang.RuleSet(
        "norm",
        forward=rulelang.Do(rulelang.Regime(0, "input", False, L2_LENGTH, divisor=True), through_floor(OUTPUT)),
        # A norm divides by its input's scale, so it passes on the *relative* change: that needs the input scale
        # exactly, not just an upper bound. Its output lies on a sphere, so the change saturates at a full rotation (the
        # output bounds any change of it): the relative change where it is below that on every axis, else the
        # saturated bound (the min of two power laws is one only when they are ordered on every axis; a componentwise
        # min would under-estimate on rays where both axes grow). The linear program, whose change is symbolic, reads
        # the relative change for an input at unit scale, else its exact minimum with the saturated bound.
        # On the floor-bound branch (`through_floor`) the divisor is sqrt(eps): the change itself, under the same cap;
        # the gain's own update acts on the normalised entries, there at m^1/2.
        # a fixed zero gain makes the output the constant 0: it never changes
        delta=If(ZERO_GAIN, NOTHING, Let("gain", OUTPUT, Cat(
            If(Absent(DX), NOTHING, Saturate(through_floor(Sub(Sum(Ref("gain"), DX), Input(0))), Ref("gain"))),
            through_floor(UPDATE)))),
        # the gradient times the gain over the divisor (claims.RMS_NORM_BACKWARD / L2_NORM_BACKWARD; a centred norm's
        # LAYER_NORM_BACKWARD, the centred divisor); exact in exponent while the gradient's share in the directions
        # the backward removes (radial, to its eps scale; centred: also the constant, exactly) stays below c < 1 (stated)
        backward=(through_floor(If(
            L2, claim("L2_NORM_BACKWARD", g=G, gain=GAIN, size=Var("over_size"), x=Input(0)),
            If(CENTRED, claim("LAYER_NORM_BACKWARD", g=G, gain=GAIN, x=Input(0)),
               claim("RMS_NORM_BACKWARD", g=G, gain=GAIN, x=Input(0))))),),
        # claims.GAIN_PARAM_GRADIENT, x = the normalised entries
        param_activation=broadcast_pick(claim("GAIN_PARAM_GRADIENT", copies=COPIES, x=through_floor(L2_SHIFT),
                                              mean=ONE_, noise=ONE_),
                                        (UNCORRELATED_COPY_GRADIENTS,)))
    # LayerNorm's centring (predict, first_step); the slice flips an uncentred norm passes (sign_equivariant)
    claims = rule_set.claims() + ("CENTRED_MEAN_SQUARE", "NORM_SIGN_EQUIVARIANT")

    builders = ("norm",)

    def copy_backward(self, op, xs, g, p, factor, a, numeric_scales, sym):
        """Centre ``J(x)g`` to first order: ``J(x) dg + dJ(x)[dx] g`` (and ``dgain * J(x)g``)."""

        grads = rules.backward(op, xs, g, p, factor, a)
        centered = [{}]
        for axis in sym.axes[0]:
            terms = []
            part = sym.centered.get(axis)
            if part is not None:
                terms.extend(rules.backward(op, xs, part, p, factor, a))
            dev = sym.devs[0].get(axis)
            if dev is not None:
                # the Jacobian is G / D times a projection: dJ / J = dD / D = (m / D^2) dx / x, m / D^2 at most
                # m / eps on the floor-bound branch
                share = semantics.quantity(ROOT, op, xs) * 2 if floor_bound(op) else ONE
                terms.append(grads[0] + dev - xs[0] + share)
            gain_dev = sym.param_relative.get(axis)
            if gain_dev is not None:
                terms.append(grads[0] + gain_dev)
            centered[0][axis] = mono_max(terms) if terms else None
        return grads, centered

    def own_stated(self, op, assumptions=None):
        centred = op.attrs["norm_kind"] == "layer"     # its backward also annihilates the constant exactly
        return (tuple(a for a in super().own_stated(op, assumptions) if not centred or a is not BOUNDED_RADIAL_SHARE)
                + ((LAYER_NORM_UNCORRELATED, BOUNDED_CENTRED_SHARE) if centred else ()))

    def upstream_stated(self, op, d, optimizer):
        return (FIXED_NORM_GROUP_ENTRIES,) if undeclared_fixed_extent(op, d.graph) else ()

    def post_solve_premises(self, op, d, readers):
        from ..solve import refute_premise
        failures = _layer_failures(op, d)
        found = tuple(item for premise, reason in failures.items()
                      for item in refute_premise(op, d, premise, reason, coefficients=premise is BOUNDED_CENTRED_SHARE))
        if BOUNDED_CENTRED_SHARE not in failures and self.floored(op):
            found += floor_read(op, d, readers)
        return found

    def row_multiple(self, op, over):
        """An uncentred norm over exactly ``over`` (its trailing feature dims, one group) with a known nonzero gain
        the same on every entry: y = c x / D."""
        reduction = op.attrs["over"]
        known = op.param is None or (unknown_value(op) is None and not op.param.zero_init)
        return (op.attrs["norm_kind"] != "layer" and reduction.axes is None and reduction.groups == 1
                and reduction.extents == over and known and op.attrs.get("constant_gain", 1.0) != 0)

    def init_rows(self, op, over, rows):
        # its row's moment is c^2 A(m), A(m) = m / D^2 increasing with A(t m) >= t A(m) for t <= 1 and E A <= A(E m)
        # (concave): m >= t E m gives A(m) >= t E A, the input's floor
        return rows.of(op.inputs[0], over) if self.row_multiple(op, over) else None

    def floor_rows(self, op):
        return op.attrs["over"].extents

    def unattained_inputs(self, op, claim, graph):
        if claim.name == f"{op.attrs['norm_kind']}_norm_backward":
            return frozenset() if backward_entries(op, graph) else frozenset({0})
        return super().unattained_inputs(op, claim, graph)

    @staticmethod
    def norm(graph: Graph, x: Tensor, name: str, gain: bool = True, over: tuple[Dim, ...] | Reduction | None = None,
             gain_dims: tuple[Dim, ...] | None = None, kind: Kind = "rms", eps: float = 1e-12,
             constant_gain: float = 1.0, default_eps: bool = False, clamp: bool = False,
             param_name: str | None = None) -> Tensor:
        """Normalise over a feature suffix ``over`` or an explicit `Reduction` over executed axes (BatchNorm's batch and
        positions, GroupNorm's channel groups and positions, `F.normalize` over any axis). ``clamp``: an l2 norm clamped
        below at its eps (`F.normalize`) instead of eps added to its square. ``param_name``: the gain's name, reused if
        declared."""
        if kind not in KINDS:
            raise ValueError(f"unknown norm kind {kind!r}")
        if eps < 0:
            raise ValueError(f"norm {name}: eps {eps} < 0 (eps >= 0: eps = 0 is the only exactly scale-free divisor)")
        if clamp and kind != "l2":
            raise ValueError(f"norm {name}: a clamped epsilon is defined for l2 norms only")
        if not isinstance(over, Reduction):
            over = Reduction.of(graph, graph._suffix(x, over), f"norm {name}")
        # a reduction the term cannot label is refused here (the gain waits for the frontend's channel axis)
        _labels(x, over, None, name)
        p = graph._param(param_name or name, graph._suffix(x, gain_dims), shared=param_name is not None) if gain else None
        attrs = {"clamp": True} if clamp else {}
        if default_eps:
            attrs["default_eps"] = True
        if constant_gain != 1.0:
            attrs["constant_gain"] = constant_gain
        if p is not None:
            attrs["uses"] = graph._parameter_uses(x, p.out_dims, name=name)
        return graph._op(Norm.kind, (x,), x.dims, name, param=p, over=over, norm_kind=kind, eps=eps, **attrs)

    def capture_law(self, op, laws, scales):
        # a per-position rescale keeps a frame or a mean; centring removes the mean's component along all-ones
        if op.attrs["norm_kind"] == "layer" and laws[0] is Law.MEAN:
            return Law.UNKNOWN
        return laws[0]

    def permutes(self, op, axis):
        """Not along a feature dim split into contiguous groups (GroupNorm): a permutation moves entries across them."""
        reduction = op.attrs["over"]
        return super().permutes(op, axis) and (
            reduction.groups == 1 or all(not isinstance(e, Dim) or e.name != axis for e in reduction.extents))

    def sign_equivariant(self, op):
        # g x / r(x), r a sum of squares over one group (`NORM_SIGN_EQUIVARIANT`; permutations with a constant gain);
        # not centring (it moves every entry), a clamp, split groups, or a batch / position statistic
        reduction = op.attrs["over"]
        plain = reduction.axes is None and reduction.groups == 1 and not op.attrs.get("clamp") and not couples_slots(op)
        proved = _SIGN_EQUIVARIANT.get(op.attrs["norm_kind"]) in NORM_SIGN_EQUIVARIANT.facts
        return frozenset(reduction.extents) if plain and proved else frozenset()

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
        scale = {SCALE} if position_wise and not floor_bound(op) else set()
        # centring one entry leaves 0 whatever it is
        single = _centred_single(op)
        return [passes(out) | centred | scale | ({ANY} if single else set())] + [passes(out)] * (op.param is not None)

    def exactly_scale_free(self, op):
        """Whether the output is exactly degree 0 in the input: the divisor has no floor. An added eps passes the
        share rho = eps / (m + eps) of a rescaling (x . dF/dx = rho F(x)), the dtype's machine eps included; a clamp is
        degree 0 only on rows strictly above it, which no certificate bounds in training."""
        return not self.floored(op)

    def parameter_multiplied_inputs(self, op):
        return (0,) if op.param is not None else ()      # the learned weight multiplies the normalised output

    def rescaling(self, op):
        # its gain scales it; degree 0 in x (`exactly_scale_free`, else while its floor is negligible). On the
        # floor-bound branch x is pinned: G x / sqrt(eps) is degree 1 only as m / eps -> 0, which no rule reads
        if floor_bound(op):
            return rescaled(op, {PARAM: 1})
        return rescaled(op, {0: 0, PARAM: 1},
                        stated=None if self.exactly_scale_free(op) else {0: (NORM_EPS_NEGLIGIBLE,)})

    def count_dims(self, op):
        counts = tuple(e.scale for e in op.attrs["over"].extents if isinstance(e, Count))
        return (Dim(SUMMED, sum(counts, ONE)),) if counts else ()

    def sum_rule(self, op, d):
        """The statistics over ``over`` (`Reduction.size`: feature dims and BatchNorm's batch / position counts): a mean
        square of nonnegative terms (aligned), a LayerNorm's mean of uncorrelated features (`LAYER_NORM_UNCORRELATED`)
        or of batch entries sharing a mean (`SHARED_BATCH_MEAN`: aligned, an upper bound); backward, the radial projection
        sum_i x_i (gain g)_i (and a LayerNorm's mean of gain g) at `backward_coherence` (its aligned reading bounds any
        sum; its init one is `weight_gradient`'s over batch entries); a gain's weight gradient."""
        size = semantics.quantity(Var("over_size"), op)
        aligned = rules.aligned_gain(size, Coherence.ALIGNED)
        layer = op.attrs["norm_kind"] == "layer"
        sums = ()
        if layer:
            failures = _layer_failures(op, d)
            if BOUNDED_CENTRED_SHARE in failures:
                why, ray = failures[BOUNDED_CENTRED_SHARE]
                where = f" on ray {ray}" if ray else ""
                undeclared(self.kind, f"{BOUNDED_CENTRED_SHARE.name}{where}: {why}")
            if LAYER_NORM_UNCORRELATED in failures:
                mean = forward_accumulation(op, "mean", aligned)
            elif couples_slots(op):
                mean = forward_accumulation(op, "mean", aligned, (SHARED_BATCH_MEAN,))
            else:
                mean = forward_accumulation(op, "mean", rules.init_gain(size), (LAYER_NORM_UNCORRELATED,))
            sums = (mean,)
        sums += (forward_accumulation(op, "mean square", aligned),)
        if gradient_formed(op, d, 0):
            gradient = (("mean gradient",) if layer else ()) + ("radial gradient",)
            sums += tuple(backward_sum(what, size, d) for what in gradient)
        if op.param is not None and op.param.trainable:
            slots = sum((e.scale for e in op.attrs["over"].extents if isinstance(e, Count)), Mono())
            # the gain multiplies every slot
            gradient = weight_gradient(op, d, use_positions(op, d.graph), spans=slots)
            sums += (gradient,)
        return sums

    def param_roles(self, op):
        return ("diag",) * len(op.param.shape)              # the gain multiplies the normalised entries

    def gradient_support(self, op):
        return per_entry_support(op, frozenset({"eps", "norm_kind", "over", "clamp", "default_eps", "constant_gain"}))

    def carried(self, op):
        return op.inputs

    def dependence(self, op):
        # the gain's RMS by construction, eps's attenuation reading the centred moment as of uncorrelated entries; a
        # layer norm passes its input's cross-position correlation, which centring changes
        # (LAYER_NORM_UNCORRELATED, stated)
        return Dependence()

    def lineage(self, op, ins, sweep):
        # a statistic over a fixed-size group of feature coordinates couples them at O(1 / size) (over a growing one it
        # is a law-of-large-numbers constant in the width limit); subtracting its mean correlates them
        if _feature_group(op) == "fixed":
            return lineage.coupled(ins[0], lineage.Coupling.CENTRED if op.attrs["norm_kind"] == "layer"
                                   else lineage.Coupling.SCALED)
        read = super().lineage(op, ins, sweep)
        return lineage.unnormed(read) if _feature_group(op) == "growing" else read   # dividing out its input's norm

    def law(self, op, ins, sweep):
        # its mean square over a feature group is fixed at every position; over a growing one a Gaussian stays one (its
        # statistic a law-of-large-numbers constant) unless a gain of unknown value multiplies it (a scale mixture)
        group = _feature_group(op)
        if group is None:
            return None
        known = op.param is None or unknown_value(op) is None
        return "gaussian" if group == "growing" and ins[0] == "gaussian" and known else "steady"

    def own_gains(self, op):
        # divides by its input's scale, times its gain's sign; a statistic over a growing count of trailing features
        # concentrates, so the coefficient is deterministic
        over = op.attrs["over"]
        exact = _feature_group(op) == "growing" and over.axes is None and over.groups == 1
        return OwnGains(lambda xs, y, a: (a.mul(a.div(y, xs[0]), a.sign(a.param(op)) if op.param else a.one),),
                        None if exact else "its statistic does not concentrate (not one over a growing count of "
                                           "its trailing features)")

    # ----- structural zeros: over a provably nonzero divisor a zero input gives a zero output and a finite Jacobian -
    def divisor_nonzero(self, op, z, step=None):
        """A floor (eps, clamp; per entry, an eps the executed dtype holds above zero), or per entry a known statistic
        in the executed dtype above its rounding, eps times the row's mean square (assuming a two-pass or Welford
        kernel, torch's; the executed centring may leave 0 where this one leaves a residue). Zero flags never prove an
        unfloored one nonzero."""
        import torch
        if step is None:
            return self.floored(op)
        if self.floored(op) and (op.attrs.get("clamp") or op.attrs.get("default_eps")
                                 or torch.tensor(op.attrs.get("eps", 1e-12), dtype=step.ctx.dtype) > 0):
            return True

        def mean(t, axes):
            return t.mean(axes, keepdim=True)
        x = step.constants[0].to(step.ctx.dtype)
        scale = _per_statistic(op, x.pow(2), mean)
        if op.attrs.get("norm_kind", "rms") == "layer":
            x = x - _per_statistic(op, x, mean)
        statistic = _per_statistic(op, x.pow(2), mean)
        rounding = torch.finfo(step.ctx.dtype).eps * torch.nan_to_num(scale, nan=0.0)
        return torch.nan_to_num(statistic, nan=0.0) > rounding

    def forward_zero(self, op, z, pz):
        if not self.divisor_nonzero(op, z):
            return False
        return _centred_single(op) or z[0] or bool(pz) or op.attrs.get("constant_gain", 1.0) == 0

    def backward_zero(self, op, z, pz):
        # dx: the gains times a Jacobian nonzero at 0; the gain's gradient: the normalised input times the fixed gain
        if not self.divisor_nonzero(op, z):
            return [False], (False if op.param is not None else None)
        fixed_zero = _centred_single(op) or op.attrs.get("constant_gain", 1.0) == 0
        return [bool(pz) or fixed_zero], ((z[0] or fixed_zero) if op.param is not None else None)

    def changes(self, op, d, z0, z1, dp, pz0):
        if not (self.divisor_nonzero(op, z0) and self.divisor_nonzero(op, z1)):
            return True
        if _centred_single(op) or op.attrs.get("constant_gain", 1.0) == 0:     # constant 0
            return False
        if op.param is None:                # a fixed map of its input
            return d[0]
        return (dp and not z1[0]) or (not pz0 and d[0])

    def entry_tail(self, op, tails):
        # a per-position statistic over feature dims with a constant gain g bounds each group's mean square by g^2
        # whatever the input (ms / (ms + eps) <= 1; a LayerNorm's centred one too; an l2 norm's square sum by 1),
        # almost surely at init: `NORMALISED` over them. A statistic over positions or batch bounds only their mean
        over = op.attrs["over"].extents
        constant = op.param is None or not op.param.zero_init and unknown_value(op) is None
        if couples_slots(op) or not constant or not all(isinstance(extent, Dim) for extent in over):
            return None
        return Tail(NORMALISED, over=frozenset(over))

    def eps_dominated(self, op, z):
        return z[0] and self.floored(op)            # 0 / sqrt(eps); without a floor 0 / 0, set by no eps

    def unit_l2_over(self, op):
        over = op.attrs["over"]
        unit = (op.attrs["norm_kind"] == "l2" and op.param is None and over.groups == 1
                and over.axes is None and op.attrs.get("constant_gain", 1.0) == 1.0)
        if not unit or floor_bound(op):        # at its floor the output is x / eps, below unit
            return None
        return over.extents, self.rescaling(op).stated.get(0, ())

    def projects_backward(self, op):
        return True         # dx = (g - [mean g] - y <y, g> / n) / rho over its group, a slot's or across slots

    def renormalises_output(self, op):
        constant = op.param is None or (not op.param.zero_init and unknown_value(op) is None)
        return (op.attrs["norm_kind"] == "rms" and op.attrs.get("constant_gain", 1.0) != 0 and constant
                and not couples_slots(op))      # its statistic over positions or batch leaves each slot's ms free

    def overlap_carry(self, op, i):
        over = op.attrs["over"]
        dims = op.output.dims
        layout = op.inputs[0].physical_layout
        executed = (dims[len(dims) - len(over.extents):] if over.axes is None
                    else None if layout is None else tuple(layout[a] for a in over.executed(len(layout))))
        if (len(op.inputs) != 1 or not self.renormalises_output(op) or over.groups != 1 or len(set(dims)) != len(dims)
                or executed != over.extents):
            return None     # one statistic per position over exactly its named axes (a repeated dim leaves one open)
        return Carry(Role.NORM, tuple(map(dims.index, over.extents)))

    def floored(self, op):
        """Whether the divisor is bounded below by a positive constant: an added epsilon or a clamp (`clamp=True`).
        The builder refuses eps < 0, so not floored is exactly eps = 0 (`exactly_scale_free`)."""
        return bool(op.attrs.get("default_eps") or op.attrs.get("eps", 1e-12) != 0)

    def eps_moment(self, op, ins, bases):
        # a clamp at eps binds where ||x||^2 ~ eps^2: the same exponent test as an added eps (both are constants)
        if not self.floored(op):
            return None
        kind, entries = op.attrs["norm_kind"], _summed_entries(op)
        moment = ins[0] * 2 + (op.attrs["over"].size if kind == "l2" else ONE)      # an L2 norm sums it over its dims
        # a centred statistic is at most the input's; a sum over undeclared sizes at least one entry's
        base, n, eps = bases[0], _row_entries(op), _against(op, _eps(op))
        if base is None:
            ratio = None
        elif kind == "layer" and base.side == AT_LEAST and n is not None and set(op.attrs["over"].extents) <= base.centred:
            # centred, uncorrelated entries: E var = (1 - 1/n) E m
            ratio, side = floor_ratio(eps, base.scaled(math.sqrt(1 - 1 / n))), AT_LEAST
        else:
            ratio = floor_ratio(eps / (entries or 1), base)
            side = bounding(base.side, AT_MOST if kind == "layer" else AT_LEAST if entries is None else EXACT)
        if ratio is None:           # not derived, or a moment past the float range: read at the unit base constant
            return moment, eps / (entries or 1), UNIT
        return moment, ratio, side

    def base_value(self, op, bases, graph):
        """c (m / D^2)^1/2 at the input's base value, an l2 norm's over its root entry count: c a gain starting at 1
        (`unit_start`) times the constant one; exact without a floor. Floored, an upper bound: E m / D^2 is at most
        its value at E m (concave), equal only where the rows' moment concentrates, which no rule derives (a row
        moment tending to Z^2 gives E Z^2 / (1 + Z^2) ~ 0.34 at E m = eps, not 0.5). Not derived for a centred
        statistic or a floored one over a fixed entry count. An input bounded from below only leaves m / D^2 <= 1: at
        most c (the moment may be far above eps)."""
        entries = _summed_entries(op)
        if entries is None or op.attrs["norm_kind"] == "layer" or not (op.param is None or unit_start(op)):
            return None
        gain = abs(op.attrs.get("constant_gain", 1.0)) / math.sqrt(entries)
        if not self.floored(op):
            return Base(gain, EXACT)
        if not provenance.count_grows(op.attrs["over"].size) or bases[0] is None or bases[0].side == UNIT:
            return None
        if bases[0].side == AT_LEAST:
            passed = 1.0
        else:
            if (ratio := floor_ratio(_against(op, _eps(op)) / entries, bases[0])) is None:
                return None     # a moment past the float range
            passed = min(1.0, 1 / ratio) if op.attrs.get("clamp") else 1 / (1 + ratio)
        # every row above eps (`FLOOR_ROWS_ABOVE_EPS`) keeps m / D^2 >= 1/2 (a clamp: 1)
        return Base(gain * math.sqrt(passed), AT_MOST, gain * (1.0 if op.attrs.get("clamp") else math.sqrt(0.5)),
                    premises=frozenset({Premise(FLOOR_ROWS_CHECK, op.output.name)}))

    def eps_statistic(self, op, xs, w, ctx):
        import torch

        from ..torch_ops import per_group
        reduction = op.attrs["over"]

        def per_statistic(t, reduce):       # one entry per statistic
            return per_group(t, reduction.executed(t.dim()), reduction.split(t.dim()), reduce)
        x, kind, eps, floor = xs[0].double(), op.attrs["norm_kind"], _eps(op), 0.0
        if kind == "layer":
            # centring n entries in the recorded dtype (unit roundoff u) errs by at most n u max|x| per entry: below
            # that squared, a statistic is indistinguishable from a constant row's zero
            size = per_statistic(x.abs(), lambda g, axes: g.amax(axes, keepdim=True))
            floor = (x.numel() // size.numel() * torch.finfo(xs[0].dtype).eps / 2 * size) ** 2
            x = x - _per_statistic(op, x, lambda g, axes: g.mean(axes, keepdim=True))
        moment = per_statistic(x.pow(2), lambda g, axes: (g.sum if kind == "l2" else g.mean)(axes, keepdim=True))
        return moment, eps * eps if op.attrs.get("clamp") else eps, floor    # a clamp compares the root with eps

    def tangential_fraction(self, op, use):
        if op.attrs["norm_kind"] == "layer":
            return None                     # a centred norm states `bounded centred share` instead
        import torch

        def total(t):                       # per statistic, broadcast back
            return _per_statistic(op, t, lambda g, axes: g.sum(axes, keepdim=True))
        x = use.inputs[0].double()
        with torch.no_grad():
            # the op at a constant input: its gain times one positive factor per statistic, which the fraction cancels
            u = use.run([torch.ones_like(use.inputs[0])]).double() * use.grad.double()
        norm_u, norm_x = total(u * u), total(x * x)
        fraction = (total((u - total(u * x) / norm_x * x) ** 2) / norm_u).sqrt()
        # a zero input leaves nothing radial to remove: u passes whole
        fraction = torch.where(norm_x > 0, fraction, 1.0)
        return torch.where(norm_u > 0, fraction, torch.nan), int(total(torch.ones_like(x)).flatten()[0])

    def init_parity(self, op, xs, sweep):
        return xs[0]                        # x / rms(x) is odd; a gain multiplies, independent of x

    def odd_slots(self, op):
        return 0, PARAM                     # every kind is odd in x (centring included); the gain is linear

    def constants(self, op, step):
        import torch
        # a statistic identically zero (eps-set) or a zero gain, over a divisor provably nonzero there
        statistic = _per_statistic(op, step.constants[0] == 0, lambda t, axes: t.all(axes, keepdim=True)) \
            | _centred_single(op, step.shapes[0])
        nonzero = torch.as_tensor(self.divisor_nonzero(op, [None], step))
        zero = nonzero & (statistic | (op.attrs.get("constant_gain", 1.0) == 0))
        return torch.where(zero, 0.0, float("nan")).expand(step.out_shape).to(torch.float64)

    # ----- execution -----------------------------------------------------------------------------------------------
    def lipschitz_layouts(self, op):
        return True                    # checks its layout: it keeps its input's

    def lipschitz(self, op, xs, weight, ctx):
        if couples_slots(op):
            return no_rule(op, "no bound derived: its statistic sums over batch or position entries, coupling the "
                               "slots, whose count is not in the shape")
        if op.attrs["over"].axes is None and feature_axes(op.inputs[0]) != trailing(op.inputs[0]):
            return no_rule(op, "no bound derived: it normalises the trailing axes, which do not hold its features")
        # the normaliser (`lipschitz.normaliser`; mean removal first for layer, a projection) per normalised group,
        # output RMS at most 1 (l2: n^-1/2); the gain then multiplies entrywise
        c = abs(op.attrs.get("constant_gain", 1.0))
        # (its groups are feature entries of one slot: the reduction holds no count); an l2 norm's output has unit l2
        # norm per group, so RMS sqrt(groups / n) over the slot's n features
        over = op.attrs["over"]
        unit = (over.groups / extent(ctx, over.extents)) ** 0.5 if op.attrs["norm_kind"] == "l2" else UNIT_BOUND
        g = const(1.0) if weight is None else weight
        return OpBound(("rms",), (c * g * normaliser(op, _eps(op, ctx)),), c * g * unit,
                       weight=None if weight is None else c * unit)

    def normalised_rms(self, op, xs, w, ctx):
        def mean(t, axes):
            return t.mean(axes, keepdim=True)
        x = xs[0] - _per_statistic(op, xs[0], mean) if op.attrs["norm_kind"] == "layer" else xs[0]
        return _per_statistic(op, x.pow(2), mean).sqrt()

    def channel_law(self, op, inner):
        """A statistic over trailing feature dims, its gain absent or ones at init, passes a widened chain's law through
        its width limit (`channel_law.ChannelLaw.normed`)."""
        over = op.attrs["over"]
        ones = op.param is None or (not op.param.zero_init and op.param.init_law is None
                                    and unknown_value(op) is None)
        if _not_feature_statistics(op) or not all(isinstance(e, Dim) for e in over.extents) or not ones:
            return None
        law = inner()
        return None if law is None else law.normed(over.extents)

    def predict(self, op, xs, ctx):
        kind = op.attrs["norm_kind"]
        if kind == "layer":
            _require_mean_law(op, ctx)
        if kind != "l2" and (why := _not_feature_statistics(op)):
            raise DerivationError(why)
        n = reduction_count(op, ctx)
        ms = CENTRED_MEAN_SQUARE.evaluate(ms=xs[0][0] ** 2, n=n) if kind == "layer" else xs[0][0] ** 2
        scale, eps, floor = _rms_form(op, ctx, n)
        if op.attrs.get("clamp"):      # x / max(||x||, floor): ||x||^2 = n ms
            attenuation = math.sqrt(ms) / max(math.sqrt(n * ms), floor) if ms else 0.0
        else:
            attenuation = scale * math.sqrt(ms / (ms + eps)) if ms else 0.0
        parameter_gain = init_gain(op, ctx) if op.param is not None else 1.0
        if op.param is not None and "parameter_map" in op.attrs:
            parameter_gain, _ = mapped_parameter(op.attrs["parameter_map"], parameter_gain)
        parameter_gain = 0.0 if parameter_gain is None else parameter_gain
        gain = attenuation * abs(parameter_gain * op.attrs.get("constant_gain", 1.0))
        return gain, xs[0][1]

    def init(self, op, shape, scale, ctx):
        return constant_start(op, shape, scale, ctx)

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        from ..along import Along, fixed_dims
        from ..step_constants import (GAUSSIAN_ROWS, GradientLaw, StepRule, Stat, chi2_mean, dense_columns, scaled,
                                      with_profile)
        refuse_unknown_gain(op)
        kind = op.attrs["norm_kind"]
        if why := _not_feature_statistics(op):
            raise FirstStepRefused(why)
        ctx, x = sc.ctx, xs[0]
        n = reduction_count(op, ctx)
        unit, eps, floor = _rms_form(op, ctx, n)
        # LayerNorm's expected centred mean square (claim `centred_mean_square`); RMSNorm uses the uncentred one
        ms = CENTRED_MEAN_SQUARE.evaluate(ms=x.rms ** 2, n=n) if kind == "layer" else x.rms ** 2
        r = ms / (ms + eps) if ms + eps else 0.0      # a zero clamped input is refused below
        fixed_gain = abs(op.attrs.get("constant_gain", 1.0))
        parameter_map = op.attrs.get("parameter_map")
        start = init_gain(op, ctx) if op.param is not None else 1.0
        start = 0.0 if start is None else start
        mapped_gain, map_derivative = (mapped_parameter(parameter_map, start)
                                       if parameter_map is not None else (start, 1.0))
        signed_gain = op.attrs.get("constant_gain", 1.0) * mapped_gain
        mapped_gain = abs(mapped_gain)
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
            self._concentrates(op, x, dims, eps, ms, n, kind)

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
            radial = None if g.radial is None or not whole else (1 - r) ** 2 * g.radial
            return (replace(out, radial=radial, projected=g.projected or r > 0 or radial is None),)

        # a normalised row has a fixed statistic over each group; normalised Gaussian rows' entries have kurtosis
        # 3 dof / (dof + 2) (the coordinates of a uniform direction)
        def moments(scale):
            if kind == "rms" and not gaussian:
                return x.entry_moments(scale / math.sqrt(ms + eps))
            return dict(kurt=3 * dof / (dof + 2) if gaussian else x.kurt)

        def gradient(g):
            rows = ctx.numel(op.param.shape)
            uses = sc.uses(op, x) * ctx.numel(op.output.dims) / rows
            xhat = Stat(unit * math.sqrt(r), x.rho, **moments(1.0), rho_across=x.rho_across,
                        uses=x.uses, positions=x.positions, along=along)
            multiplier = ctx.multiplier(op) * fixed_gain * map_derivative
            return GradientLaw(rows, dense_columns(1, uses, xhat), multiplier, g, uses, False, xhat,
                               corr=sc.pair_correlation(xhat), coherence=sc.coherence(op, xhat, g))
        return StepRule(backward, gradient=None if op.param is None else gradient, **moments(signed_gain), inherit=True,
                        row=dims if settled else None, structured=True, along=along)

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

    def _concentrates(self, op, x, dims, eps, ms, n, kind):
        """Refuse the at-mean reading of a statistic of underived law where it does not concentrate (`Stat.gated`, an
        atom below E m - eps, a fixed-size group)."""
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
        jensen = (x.kurt - 1) / n * (ms / (ms + eps)) ** 2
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


def _row_entries(op) -> float | None:
    """The entries one statistic reads at the base build (None: a size not declared)."""
    over = op.attrs["over"]
    sizes = [e.base_size if isinstance(e, Dim) else None for e in over.extents]
    return None if None in sizes else math.prod(sizes) / over.groups


def _summed_entries(op) -> float | None:
    """The entries an l2 norm's statistic sums at the base build (None: a size not declared); 1 for a mean square."""
    return _row_entries(op) if op.attrs["norm_kind"] == "l2" else 1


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


def _not_feature_statistics(op) -> str | None:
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


def backward_entries(op, graph) -> bool:
    """Room for a tangential gradient: three entries when centred, two otherwise (or a growing statistic). A fixed group
    of undeclared extent is read as having them, a stated premise (`assumptions.FIXED_NORM_GROUP_ENTRIES`)."""
    over = op.attrs["over"]
    if over.size.powers:
        # The statistic grows on some axis and shrinks on none.
        return all(over.size.get(axis) >= 0 for axis in over.size.axes)
    entries = _fixed_entries(op, graph)
    needed = 3 if op.attrs["norm_kind"] == "layer" else 2
    return undeclared_fixed_extent(op, graph) if entries is None else entries >= needed


def undeclared_fixed_extent(op, graph) -> bool:
    """Whether the statistic is over a fixed group whose only unknown is a dimension without a declared extent."""
    return _fixed_entries(op, graph) is None and _fixed_entries(op, graph, undeclared=1) is not None


def _feature_group(op) -> str | None:
    """Whether the norm's statistic is over a "fixed" or "growing" group of feature coordinates (None: other axes)."""
    over = op.attrs["over"]
    if not all(isinstance(extent, Dim) for extent in over.extents):
        return None
    return "fixed" if over.size == ONE else "growing" if provenance.grows(over.extents) else None
