"""norm: RMSNorm / LayerNorm / unit-L2 norm over ``over`` (``norm_kind``, a `Reduction`), optionally times a learned
gain."""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Literal, NamedTuple, get_args

import numpy as np

from .. import lineage, provenance, rulelang, rules
from ..assumptions import (BOUNDED_CENTRED_SHARE, BOUNDED_RADIAL_SHARE, CLAMP_BRANCH_PARTICLES, DELTA_RULE_ROWS,
                           FIXED_EPS_PARTICLES, FIXED_NORM_GROUP_ENTRIES, FLOOR_ROWS_CHECK, LAYER_NORM_UNCORRELATED,
                           NORM_EPS_NEGLIGIBLE,
                           NORMALISER_TAIL,
                           SHARED_BATCH_MEAN,
                           UNCORRELATED_COPY_GRADIENTS, Coherence, Stated)
from ..capture import Law
from ..claims import CENTRED_MEAN_SQUARE, NORM_SIGN_EQUIVARIANT
from ..errors import DerivationError, FirstStepRefused, LimitRefusal
from ..exponents import ONE, Mono, mono_max
from ..graph import Count, Dim, Graph, Reduction, Tensor, count_value
from ..tp import MOVED_TOL
from ..lipschitz import UNIT_BOUND, OpBound, const, extent, feature_axes, no_rule, normaliser, trailing
from ..overlap import Carry, Role
from ..rulelang import (COPIES, DX, G, NOTHING, ONE_, UPDATE, Absent, Cat, Flag, If, Input, Let, Need, Ref, Saturate,
                        Str, Sub, Sum, Term, Var, broadcast_pick, claim, str_eq)
from ..rulelang import semantics
from ..index_maps import IndexMap, Map, position_wise
from .base import (first_order, ANY, AT_LEAST, AT_MOST, EXACT, FEATURES, MAPS, NORMALISED, PARAM, POSITION, SCALE,
                   UNIT, Base, BaseValue, Dependence, FloorRows, GatedStatistic, InitRows, OwnGains, Premise,
                   Primitive, RowMultiple, Sums, Tail, UnsupportedFirstStepError, backward_sum, bounding,
                   constant_start, couples_slots, floor_bound, floor_ratio, floor_read, gradient_formed,
                   init_value, init_value_and_derivative, param_axes, passes, per_entry_support, refuse_unknown_gain,
                   rescaled, same_axes,
                   suffix_axes, unit_start, unknown_value, use_positions, weight_gradient)
from .base import ForwardSum, forward_accumulation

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

# the norm kinds `NORM_SIGN_EQUIVARIANT` proves, and their facts
_SIGN_EQUIVARIANT = {"rms": "rms_sign_equivariant", "l2": "l2_sign_equivariant"}


def already_removed(g, tensor: str, dims: frozenset) -> frozenset:
    """The directions of each ``dims`` group of ``tensor``'s rows that the signal ``g`` has no part along: those a
    normalisation reading ``tensor`` removed over groups inside these (orthogonal per group, so over their union)."""
    if g.removed is None or g.removed[0] != tensor or not g.removed[1] <= dims:
        return frozenset()
    return g.removed[2]


def inverse_bounded(dof: float, eps: float, ms: float) -> bool:
    """Whether E 1/divisor(m) over chi^2_dof rows of mean ``ms`` is set by typical uses, ``eps`` the divisor's floor
    (added, or a clamp's): finite without it (dof > 2), or eps >= ms, which bounds 1/divisor(m) within 2x of its
    at-mean value at every use."""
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


def _gains(op, ctx) -> tuple[float, float, float]:
    """The constant gain, the parameter's mapped gain at init and the map's derivative (1, 1 without a parameter)."""
    mapped, derivative = init_value_and_derivative(op, ctx) if op.param is not None else (1.0, 1.0)
    return op.attrs.get("constant_gain", 1.0), mapped, derivative


def _law(op, ctx, ms, dof=None) -> tuple[int, tuple]:
    """The scale and the statistic's law (`_over_law`) at mean ``ms``: per mean square m an L2 norm is n^-1/2 times
    the RMS norm of floor eps / n (a clamp's: eps^2 / n)."""
    eps, clamp = _eps(op, ctx), op.attrs.get("clamp", False)
    scale = reduction_count(op, ctx) if op.attrs["norm_kind"] == "l2" else 1
    return scale, (ms, dof, (eps * eps if clamp else eps) / scale, clamp)


def _energy_pullback(op, ctx, ms, dof, pullback, grouped, group_ms=None) -> tuple[float | None, bool]:
    """`StepRule.energy_scale` and `energy_norm_negligible` at the statistic's law (``ms``, ``dof``: `_law`): d E y^2 /
    d E m = gain^2 E[m t'(m)] / (scale E m) for t = m / divisor(m), averaged as the backward is (None: not derived
    unless ``pullback``), and whether the floor is negligible at every use of a ``grouped`` statistic."""
    constant, mapped, _ = _gains(op, ctx)
    scale, law = _law(op, ctx, ms, dof)
    _, _, floor, clamp = law
    settled = grouped and _output_moments(*law).unsettled <= FIXED_EPS ** 2
    negligible = settled and floor > 0 and (group_ms is None or floor <= FIXED_EPS * float(np.min(group_ms)))
    if floor == 0 or constant * mapped == 0:
        return 0.0, negligible
    if not pullback:
        return None, negligible

    def slope(m):       # t'(m); a clamp's branch is linear
        return float(m <= floor) / floor if clamp else floor / (m + floor) ** 2
    weighted = (lambda m: slope(m) * m / ms) if ms > 0 else slope
    return (constant * mapped) ** 2 * float(_over_law(weighted, *law)) / scale, negligible


Kind = Literal["rms", "l2", "layer"]
KINDS = get_args(Kind)


class Norm(BaseValue, FloorRows, InitRows, RowMultiple, Primitive):
    first_step_requires_lost = True
    kind = "norm"
    reads_moments = True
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

    def axis_links(self, op):
        links = same_axes(op, [0])
        if op.param is None:
            return links
        return links + suffix_axes(len(op.inputs[0].dims), param_axes(op, "out_dims"))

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

    def index_map(self, op):
        # BatchNorm / GroupNorm statistics sum over the batch (other examples' entries) or positions
        counts = [e.expr for e in op.attrs["over"].extents if isinstance(e, Count)]
        if not counts:
            return position_wise(op)
        return IndexMap((Map("across", "all") if set(counts) - {"batch"} else Map(),), None)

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
        return floor_read(op, d, readers) if self.floored(op) else ()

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

    def local_along(self, op, dim, index):
        if couples_slots(op):
            return None             # the statistics' gradient adds a small dense part at every position: not derived
        return dim not in op.attrs["over"].extents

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

    def forward_sums(self, op):
        # the statistics: normalisers that can raise one entry to the count's root (unbounded)
        size = semantics.quantity(Var("over_size"), op)
        mean = (ForwardSum("mean", size, False),) if op.attrs["norm_kind"] == "layer" else ()
        return mean + (ForwardSum("mean square", size, False),)

    def sum_rule(self, op, d):
        """The statistics over ``over`` (`Reduction.size`: feature dims and BatchNorm's batch / position counts): a mean
        square of nonnegative terms (aligned), a LayerNorm's mean of uncorrelated features (`LAYER_NORM_UNCORRELATED`)
        or of batch entries sharing a mean (`SHARED_BATCH_MEAN`: aligned, an upper bound); backward, the radial projection
        sum_i x_i (gain g)_i (and a LayerNorm's mean of gain g) at `backward_coherence` (its aligned reading bounds any
        sum; its init one is `weight_gradient`'s over batch entries); a gain's weight gradient."""
        size, layer = semantics.quantity(Var("over_size"), op), op.attrs["norm_kind"] == "layer"
        aligned = rules.aligned_gain(size, Coherence.ALIGNED)
        sums = ((forward_accumulation(op, "mean", aligned, (SHARED_BATCH_MEAN,)) if couples_slots(op) else
                 forward_accumulation(op, "mean", rules.init_gain(size), (LAYER_NORM_UNCORRELATED,))),) if layer else ()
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
        if op.attrs["norm_kind"] == "layer":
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

    def run(self, op, xs, w, ctx):
        return _normalise(op, xs[0], w, ctx)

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
        if kind != "l2" and (why := _not_feature_statistics(op)):
            raise DerivationError(why)
        n = reduction_count(op, ctx)
        ms = CENTRED_MEAN_SQUARE.evaluate(ms=xs[0][0] ** 2, n=n) if kind == "layer" else xs[0][0] ** 2
        eps = _eps(op, ctx)
        if op.attrs.get("clamp"):      # x / max(||x||, eps): ||x||^2 = n ms
            attenuation = math.sqrt(ms) / max(math.sqrt(n * ms), eps) if ms else 0.0
        else:
            denominator = n * ms + eps if kind == "l2" else ms + eps
            attenuation = math.sqrt(ms / denominator) if ms else 0.0
        parameter_gain = init_value(op, ctx) if op.param is not None else 1.0
        gain = attenuation * abs(parameter_gain * op.attrs.get("constant_gain", 1.0))
        return gain, xs[0][1]

    def init(self, op, shape, scale, ctx):
        return constant_start(op, shape, scale, ctx)

    def first_step_fixed_energy(self, op, xs, sc):
        """At the latent's fixed values: one statistic, the values' own, over every entry, or no pullback."""
        if _not_feature_statistics(op):
            return None, False
        whole = reduction_count(op, sc.ctx) == sc.ctx.numel(op.output.dims)
        kind = op.attrs["norm_kind"]
        ms = float(xs[0].value.var()) if kind == "layer" and whole else xs[0].rms ** 2
        return _energy_pullback(op, sc.ctx, ms, None, whole and kind != "layer", whole)

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        from ..step_constants import StepRule
        refuse_unknown_gain(op)
        if why := _not_feature_statistics(op):
            raise FirstStepRefused(why)
        st = self._statistic(op, xs[0], sc)
        kurt, unit_abs, direction = self._output_law(st)
        # At a constant gain the output energy is fixed at eps=0; without centring its radial derivative is
        # `_energy_pullback`'s, over m's law
        energy_scale, negligible = _energy_pullback(op, sc.ctx, st.ms, st.law[1], st.kind != "layer"
                                                    and st.row_scale is None and (st.whole or st.fixed),
                                                    st.grouped, st.group_ms)
        gain, along = st.gain, st.along
        output_along = replace(along, mean=-along.mean) if gain < 0 and along is not None and along.mean else along
        gradient = (None if op.param is None else
                    functools.partial(self._gradient, op, st, sc, kurt=kurt, unit_abs=unit_abs, direction=direction))
        return StepRule(functools.partial(self._backward, op, st, sc), gradient=gradient, kurt=kurt,
                        abs_mean=None if unit_abs is None else abs(gain) * unit_abs, inherit=True,
                        row=st.dims if st.settled else None, structured=True, fixed_directions=True,
                        along=output_along, rms=abs(gain) * st.hat_rms, energy_scale=energy_scale,
                        energy_norm_negligible=negligible, direction=direction)

    def _statistic(self, op, x, sc) -> _Statistic:
        """The statistic's law and normalisation groups as the first step reads them, refused where not derived."""
        from .. import lost
        from ..along import Along, fixed_dims, of_second
        from ..step_constants import GAUSSIAN_ROWS, gaussian_factors
        kind, ctx = op.attrs["norm_kind"], sc.ctx
        n = reduction_count(op, ctx)
        # LayerNorm's expected centred mean square (claim `centred_mean_square`); RMSNorm uses the uncentred one
        ms = CENTRED_MEAN_SQUARE.evaluate(ms=x.rms ** 2, n=n) if kind == "layer" else x.rms ** 2
        scale, (_, _, floor, clamp) = _law(op, ctx, ms)
        if _divisor(ms, floor, clamp) == 0:
            raise UnsupportedFirstStepError(self.kind, op, "its normalisation statistic and epsilon are both zero")
        constant_gain, mapped_gain, map_derivative = _gains(op, ctx)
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
        over = op.attrs["over"]
        dims = frozenset(e for e in over.extents if isinstance(e, Dim))
        axes = fixed_dims(op.inputs[0].dims)
        growing = any(d.size.powers for d in op.inputs[0].dims)
        rows = math.prod(ctx.size(d) for d in axes) if growing else 1
        # the entries' law (`GaussianProduct`) over a group's distinct entries (copies along fixed rows read once)
        factors = gaussian_factors(x)
        groups = self._lost_groups(ctx, axes, dims) if growing and lost.supported(rows) else None
        unread = None if x.row == GAUSSIAN_ROWS else _not_copies(x, groups, rows)
        distinct, row_kurt, row_abs = ((n, 1.0, 1.0) if x.row == GAUSSIAN_ROWS else (None, 1.0, 1.0) if unread
                                       else _distinct_entries(x, n, groups, rows))
        gaussian = factors == 1 and distinct is not None and (kind != "layer" or distinct == n)
        # a product of Gaussians (rms or l2, a negligible floor: t fixed, `FIXED_EPS`) reads m's exact law by Laplace
        product = (factors is not None and factors > 1 and kind != "layer" and distinct is not None
                   and floor <= FIXED_EPS * ms)
        if product and factors > PRODUCT_FACTORS:
            raise UnsupportedFirstStepError(self.kind, op, f"entries each a product of {factors} Gaussians: the nested "
                                            f"quadrature of their statistic is capped at {PRODUCT_FACTORS} factors")
        statistics = _product_statistics(factors, distinct) if product else None
        zero_mean = factors is not None if x.along is None or x.along.mean is None else x.along.mean == 0
        zero_mean = zero_mean and (x.value is None or not np.any(x.value))
        # the statistic's degrees of freedom over Gaussian entries: n, centred n (1 - 1/n) (claim `centred_mean_square`)
        dof = n * CENTRED_MEAN_SQUARE.evaluate(ms=1.0, n=n) if kind == "layer" else distinct if gaussian else n
        # its output's statistic t = m / divisor(m) over m's law: chi^2_dof over Gaussian rows, else at its mean
        law = (ms, dof if gaussian else None, floor, clamp)
        t_out = _output_moments(*law)
        groups = group_sizes = gram = row_scale = row_scale2 = group_ms = probe_scale = None
        hat_rms = math.sqrt(t_out.mean / scale)       # the output's RMS per unit gain
        # the normalised directions are the input's rows unless LayerNorm centres rows of a nonzero mean
        own_rows = kind == "rms" or zero_mean
        if not growing and whole:
            groups = np.ones((1, 1))
            group_sizes = np.ones(1)
            gram = groups if own_rows else None
        if growing and lost.supported(rows) and any(d.size.powers for d in dims):
            # Growing slices share the same limiting row Gram.
            groups = self._lost_groups(ctx, axes, dims)
            group_sizes = groups.sum(axis=0)
            if own_rows and rows == 1:
                gram = np.ones((1, 1))
            elif own_rows and x.along is not None and x.along.mean is not None:
                gram = x.along.second(rows)
            if gram is not None:
                group_ms = ms * (groups.T @ np.diag(gram)) / group_sizes
                if np.any(_divisor(group_ms, floor, clamp) == 0):
                    raise UnsupportedFirstStepError(self.kind, op,
                                                    "a normalisation group has zero statistic and epsilon")
                if not np.all(group_ms == group_ms[0]):
                    if gaussian or product:
                        raise UnsupportedFirstStepError(self.kind, op, "unequal random normalisation statistics whose "
                                                        "joint law is not derived")
                    row_scale = groups @ np.sqrt(_divisor(ms, floor, clamp) / _divisor(group_ms, floor, clamp))
                    row_scale2 = np.outer(row_scale, row_scale)
                    gram = gram * row_scale2
                    mean_square = float(np.trace(gram) / rows)
                    gram /= mean_square
                    probe_scale = row_scale / math.sqrt(mean_square)
                    hat_rms *= math.sqrt(mean_square)
                    along = of_second(gram, 0.0)[1] if zero_mean else None
                else:
                    along = x.along
        grouped = over.groups == 1 and len(dims) == len(over.extents)
        fixed = kind != "layer" and grouped and isinstance(x.row, frozenset) and x.row <= dims
        # t is fixed per group while E (1 - t)^2 is negligible (`FIXED_EPS`)
        settled = grouped and t_out.unsettled <= FIXED_EPS ** 2
        # At one statistic m the backward keeps (1 - u(2-u)/n) / divisor(m) of an uncorrelated gradient's mean square,
        # u = m / divisor(m), a clamp's 1 off its branch and 0 on it (claim `rms_norm_backward_lower_init`; LayerNorm
        # also removes the constant direction: (1 + u(2-u))/n, claim `layer_norm_backward_lower_init`), averaged over
        # m's law: chi^2_dof over Gaussian rows (E 1/m = dof/(dof-2) / E m, the claim's Jensen gap), m itself over a
        # fixed statistic, else m at its mean (stated)
        if not (gaussian or fixed or product):
            self._concentrates(op, x, dims, floor, ms, n if distinct is None else distinct, kind, clamp, unread)
        return _Statistic(
            kind=kind, n=n, ms=ms, scale=scale, floor=floor, clamp=clamp, dof=dof, law=law, t_out=t_out,
            gain=constant_gain * mapped_gain, fixed_gain=abs(constant_gain), mapped_gain=mapped_gain,
            map_derivative=map_derivative, x=x, along=along, dims=dims, whole=whole, grouped=grouped, fixed=fixed,
            settled=settled, growing=growing, rows=rows, norm=(op.output.name, sc.layer), factors=factors,
            distinct=distinct, row_kurt=row_kurt, row_abs=row_abs, gaussian=gaussian, product=product,
            statistics=statistics, zero_mean=zero_mean,
            reduces_growing=all(d in dims for d in op.inputs[0].dims if d.size.powers), groups=groups,
            group_sizes=group_sizes, gram=gram, row_scale=row_scale, row_scale2=row_scale2, group_ms=group_ms,
            probe_scale=probe_scale, hat_rms=hat_rms,
            random_groups=gaussian and groups is not None and groups.shape[1] > 1,
            fixed_gaussian_groups=(growing and gaussian and kind != "layer" and dims == frozenset(axes)
                                   and not any(d.size.powers for d in dims)))

    def _backward(self, op, st, sc, g):
        from .. import lost
        from ..along import Along, structured
        from ..step_constants import scaled, with_profile
        kind, n, ctx = st.kind, st.n, sc.ctx
        # the forward reads only t, bounded: an unbounded E 1/m refuses the gradients through the norm alone
        if st.gaussian and not inverse_bounded(st.dof, st.floor, st.ms):
            raise UnsupportedFirstStepError(self.kind, op, f"its statistic over {st.dof:g} Gaussian entries (chi^2) "
                                            "has E 1/m infinite without eps, finite only through eps < E m: rare "
                                            "uses where m nears 0 set the step's moments, whose law is not derived")
        if st.product and not inverse_bounded(st.distinct, st.floor, st.ms):
            raise UnsupportedFirstStepError(self.kind, op, f"its statistic over {st.distinct:g} entries, each a "
                                            f"product of {st.factors} Gaussians, has E 1/m infinite without eps: rare "
                                            "uses where m nears 0 set the step's moments, whose law is not derived")
        if not (st.gaussian or st.fixed or st.product):
            sc.state(NORM_STATISTIC_AT_MEAN)
        if g.profile is not None:
            sc.state(NORM_PROFILE_FLOOR)
            out = with_profile(scaled(g, abs(st.gain)), self._profile_floor(op, g, kind, st.expected, n))
            reason = "the profiled normalisation reads only a variance floor"
            return (replace(out, shared_scale=()).with_lost(None, reason),)
        if g.lost is not None and g.lost.flat:
            raise UnsupportedFirstStepError(self.kind, op, "its gradient carries only a pooled normalisation probe")
        if g.lost is not None and not g.lost.empty and not st.reduces_growing:
            raise UnsupportedFirstStepError(self.kind, op, "a gradient whose lost directions across growing "
                                            "normalisation groups are not derived")
        if g.lost is not None and g.lost.stored and ctx.numel(op.output.dims) > 1:
            raise UnsupportedFirstStepError(self.kind, op, "a fixed gradient with lost directions whose joint law "
                                            "with the normalisation's row is not derived")
        done = already_removed(g, op.output.name, st.dims)
        rows, groups, gram = st.rows, st.groups, st.gram
        sigma = (np.ones((1, 1)) if rows == 1 else Along(0.0, g.along.cov).second(rows)
                 if lost.supported(rows) and g.along is not None else None)
        if sigma is not None:
            sigma = sigma * g.base_ms
        projection = (lost.Projection(g.lost, sigma, gram, groups)
                      if g.lost is not None and sigma is not None and gram is not None else None)
        # An isotropic gradient with nothing lost loses the same mean square along any unit probe, whatever the
        # rows' Gram or centring; the probes are no derived rows, so only that mean square is kept (`Lost.opaque`)
        dropped = (projection is None and groups is not None and g.lost is not None and g.lost.empty
                   and sigma is not None and np.array_equal(sigma, sigma[0, 0] * np.eye(rows)))
        if dropped:
            projection = lost.Projection(g.lost, sigma, np.eye(rows), groups)
        # The Gaussian radius average applies to each group's angular moments separately.
        transport = projection is not None and (
            not st.random_groups or self._separate_lost_groups(projection, groups))
        radial = (projection.shares() if projection is not None else
                  g.base_ms * self._lost_shares(op, g, sigma, gram, st.group_sizes))
        centre = 1.0 / n if kind == "layer" and "constant" not in done else 0.0
        ms_in = g.rms ** 2
        if st.row_scale is None:
            mean_radial = float(np.mean(radial))
            kept = st.expected(lambda r: 1 - centre - mean_radial * (1 - r * r) / (n * ms_in))
        else:
            if sigma is None:
                raise UnsupportedFirstStepError(self.kind, op, "a gradient whose row covariance for different "
                                                "normalisation gains is not derived")
            t = st.t(st.group_ms)
            actual = (groups.T @ np.diag(g.lost.covariance(sigma))) / st.group_sizes
            kept = float(np.mean((actual * (1 - centre) - radial * t * (2 - t) / n) / st.divisor(st.group_ms)))
            kept /= ms_in
        moments, out_along = None, g.along
        if transport:
            moments, out_along = self._transported(st, g, projection, sigma, centre)
        elif st.fixed_gaussian_groups and g.lost is not None and g.lost.empty and not structured(g.along):
            moments = self._fixed_group_moments(st, g, kept)
        directions = frozenset({"radial", "constant"} if kind == "layer" else {"radial"})
        reason = g.lost_reason
        if st.growing and kind == "layer" and not st.zero_mean:
            reason = "LayerNorm centres rows with nonzero or underived means"
        elif st.random_groups and not transport:
            reason = "the joint law of the random group gains is underived"
        elif moments is None:
            reason = reason or "the normalisation's row or probe covariance is underived"
        # A zero row contributes nothing to a nonzero group's radial direction.
        if moments is not None and not moments.empty and st.x.rms == 0:
            moments, reason = None, "a zero-valued normalisation row has no direction"
        base = replace(g, lost=lost.Lost(), lost_reason=None)
        out = replace(scaled(base, abs(st.gain) * math.sqrt(kept)), lost=moments,
                      lost_reason=reason if moments is None else None, along=out_along, shared_scale=())
        if dropped and moments is not None:
            out = replace(out, lost=lost.Lost(deficit=np.diag(np.diag(moments.deficit)), opaque=True),
                          lost_reason=reason or "the normalisation's row Gram is underived")
        return (replace(out, removed=(op.inputs[0].name, st.dims, directions) if st.settled else None),)

    @staticmethod
    def _transported(st, g, projection, sigma, centre):
        """The lost directions carried through the normalisation (`lost.Projection.normalised`) and the gradient's
        row law: each group's radially kept t, over a Gaussian radius its mean and variance over the statistic's law."""
        from .. import lost
        from ..along import of_second
        if st.row_scale is not None:
            moments = projection.normalised(st.t(st.group_ms), st.n / st.group_sizes[0], st.norm, variance=0.0,
                                            centre=centre)
            _, out_along = of_second(sigma * st.row_scale2, 0.0)
            return lost.rescaled(moments, abs(st.gain) * st.row_scale / math.sqrt(st.divisor(st.ms)),
                                 st.probe_scale), out_along
        t, variance = st.t(st.ms), 0.0
        inv = st.expected(lambda _: 1.0)
        if st.gaussian and st.floor:
            radial_mean = st.expected(lambda r: r) / inv
            t, variance = 1 - radial_mean, st.expected(lambda r: (r - radial_mean) ** 2) / inv
        moments = projection.normalised(t, st.n / st.group_sizes[0], st.norm, variance=variance, centre=centre)
        return lost.scaled(moments, abs(st.gain) * math.sqrt(inv)), g.along

    @staticmethod
    def _fixed_group_moments(st, g, kept):
        """Independent fixed Gaussian groups: the probe's radial gain averaged over them, weighted by input power."""
        from .. import lost
        from ..step_constants import chi2_mean
        k = abs(st.gain) * math.sqrt(kept)

        def difference(p):
            return chi2_mean(lambda m: m * (k - abs(st.gain) * _radial_lost(m, st.floor, st.clamp)
                                            / math.sqrt(st.divisor(m))) ** p, st.ms, st.dof, st.floor) / st.ms

        cross, square = (k * difference(1), difference(2)) if st.floor else (k ** 2, k ** 2)
        return lost.Lost(((*st.norm, 0),), np.ones((1, 1, 1)), np.array([[[g.rms ** 2 * cross]]]),
                         np.array([[g.rms ** 2 * square]]), own_only=True, flat=True)

    @staticmethod
    def _output_law(st):
        """The output's kurtosis, E |y| per unit gain and `Stat.direction`: normalised Gaussian rows (a uniform
        direction), a product of Gaussians' (by Laplace), else a rescale of the input's."""
        from ..step_constants import INHERITED
        x, t_out = st.x, st.t_out
        # normalised Gaussian rows: a uniform direction (coordinate kurtosis 3 dof / (dof + 2)) times an independent
        # length; centring an input with a mean (or one not derived) removes it from x.kurt, E|x|: read as Gaussian
        centred_mean = st.kind == "layer" and not st.zero_mean
        if st.gaussian or st.product:
            kurt = ((st.statistics[1] if st.product else 3 * st.dof / (st.dof + 2)) * st.row_kurt * t_out.square
                    / t_out.mean ** 2 if t_out.mean else x.kurt)
        else:
            kurt = 3.0 if centred_mean else x.kurt
        # y_i = gain (dof t / scale)^1/2 v_i over Gaussian rows, v a uniform direction over dof distinct entries
        # (`Stat.direction`; LayerNorm's in the centred subspace), E|v_i| = Gamma(dof/2) / (pi^1/2 Gamma((dof+1)/2));
        # else a rescale
        if st.gaussian:
            direction = st.dof if st.row_kurt == 1 else None      # rows of unequal scales: not one direction's
            coordinate = math.exp(math.lgamma(st.dof / 2) - math.lgamma((st.dof + 1) / 2)) / math.sqrt(math.pi)
            unit_abs = math.sqrt(st.dof / st.scale) * t_out.root * coordinate * st.row_abs
        elif st.product:    # a product's normalised entries: E |z| / m^1/2 by Laplace, not a direction's coordinates
            direction = None
            unit_abs = st.statistics[2] * t_out.root * st.row_abs / math.sqrt(st.scale)
        else:
            direction = INHERITED
            rescaled_alike = not centred_mean and st.row_scale is None
            unit_abs = (st.hat_rms * x.abs / x.rms if x.rms > 0 else 0.0) if rescaled_alike else None
        return kurt, unit_abs, direction

    def _gradient(self, op, st, sc, g, *, kurt, unit_abs, direction):
        from ..along import structured
        from ..step_constants import (INHERITED, GradientLaw, Stat, broadcast_gain_probe, dense_columns,
                                      gain_population)
        broadcast_gain_probe(op, g)
        ctx, x, along = sc.ctx, st.x, st.along
        rows = ctx.numel(op.param.shape)
        uses = sc.uses(op, x) * ctx.numel(op.output.dims) / rows
        xhat = Stat(st.hat_rms, x.rho, abs_mean=unit_abs, kurt=kurt, rho_across=x.rho_across, uses=x.uses,
                    positions=x.positions, along=along, direction=x.direction if direction is INHERITED else direction)
        multiplier = ctx.multiplier(op) * st.map_derivative
        energy = uses * st.mapped_gain * (st.fixed_gain * st.hat_rms) ** 2
        spherical = (st.n == rows == ctx.numel(op.output.dims) and (st.settled or st.fixed) and not structured(along)
                     and not along.mean and x.value is None and st.dof > 0)
        mean, spread, g = gain_population(sc, op, g, xhat, energy, multiplier, st.dof if spherical else None)
        return GradientLaw(rows, dense_columns(1, uses, xhat), multiplier * st.fixed_gain, g, uses, False, xhat,
                           corr=sc.pair_correlation(xhat), coherence=sc.coherence(op, xhat, g), mean=mean,
                           mean_sd=spread, output_signal=rows == ctx.numel(op.output.dims))

    def _concentrates(self, op, x, dims, floor, ms, n, kind, clamp, unread=None):
        """Refuse the at-mean reading of a statistic of underived law where it does not concentrate (`Stat.gated`, an
        atom below E m - floor, a fixed-size group) or where a clamp's kink at ``floor`` is within its reach;
        ``unread``: why its rows were not read as copies (`_not_copies`), if they were not."""
        name = op.output.name
        if x.gated:
            raise GatedStatistic(self.kind, op, f"{name}: its rows' mean square carries per-use factors (`Stat.gated`) "
                                 "and varies per use: read jointly with the factors' backward, conditioned on their "
                                 "latent (`latent`)")
        def atom_floor(atom):
            return 0.0 if kind == "layer" else atom.floor       # centring removes a constant row

        if x.atom is not None and _divisor(atom_floor(x.atom), floor, clamp) < ms:      # `inverse_bounded`
            raise UnsupportedFirstStepError(self.kind, op, f"{name}: its entries have an atom (`Stat.atom`) of floor "
                                            f"{atom_floor(x.atom):.3g} below E m - eps: the statistic nears it with "
                                            "positive probability at every group size, so rare uses set E 1/(m + eps), "
                                            "and the backward shares the atom's draw; that law is not derived")
        if clamp and FIXED_EPS * ms < floor < ms / FIXED_EPS:
            # the Jacobian jumps at m = floor (u: 0 -> 1); off FIXED_EPS of either side the clamp binds at no use or at
            # every one, as an added eps is negligible or dominant there
            raise UnsupportedFirstStepError(self.kind, op, f"{name}: its clamp at {floor:.3g} (per mean square) is "
                                            f"within a factor 1/FIXED_EPS of E m = {ms:.3g}: read at its mean, the "
                                            "Jacobian's jump there is not averaged over the statistic's law, which is "
                                            "not derived")
        jensen = (x.kurt - 1) / n * (ms / _divisor(ms, floor, clamp)) ** 2
        row = x.row_atom
        at_row = None if row is None else _divisor(atom_floor(row), floor, clamp)
        if row is not None and row.mass > 0 and (at_row == 0 or row.mass * ms / at_row > jensen):
            raise UnsupportedFirstStepError(self.kind, op, f"{name}: its rows sit at an atom (`Stat.row_atom`) with "
                                            f"probability {row.mass:.3g}, adding up to q E m / divisor(floor) to the "
                                            "at-mean reading's relative error, beyond its Jensen gap")
        if not any(d.size.powers for d in dims):
            raise UnsupportedFirstStepError(self.kind, op, f"{name}: its statistic over a fixed-size group of rows "
                                            "whose law is not derived" + (f" ({unread})" if unread else "")
                                            + ": a Theta(1) Jensen gap at every width")

    @staticmethod
    def _lost_groups(ctx, axes, reduced):
        """Fixed entries sharing one statistic, in dims order."""
        shape = tuple(ctx.size(d) for d in axes)
        group_shape = tuple(1 if d in reduced else s for d, s in zip(axes, shape))
        groups = np.arange(math.prod(group_shape))
        ids = np.broadcast_to(groups.reshape(group_shape), shape).ravel()
        return ids[:, None] == groups

    @staticmethod
    def _separate_lost_groups(projection, groups):
        """Independent Gaussian radii can be averaged one group at a time when all moments stay within groups."""
        ids = groups.argmax(axis=1)
        between = ids[:, None] != ids
        if np.any(projection.sigma[between]) or np.any(projection.gram[between]):
            return False
        moments = projection.lost
        if moments.empty:
            return True
        if (np.any(moments.psi[:, between]) or np.any(moments.chi[:, between])
                or moments.deficit is not None and np.any(moments.deficit[between])):
            return False
        support = (np.any(moments.psi, axis=2) | np.any(moments.chi, axis=2)) @ groups
        return not (np.any(support.sum(axis=1) > 1) or np.any(moments.s[~(support @ support.T)]))

    def _lost_shares(self, op, g, sigma, gram, group_sizes):
        """The output gradient's second moment along each normalised direction."""
        if g.lost is not None and g.lost.empty and ((sigma is not None and len(sigma) == 1)
                or g.along is not None and g.along.cov is None
                or group_sizes is not None and np.all(group_sizes == 1)
                or gram is not None and np.array_equal(gram, np.diag(np.diag(gram)))):
            return 1.0
        raise UnsupportedFirstStepError(self.kind, op, f"{op.output.name}: a gradient whose lost directions or row "
                                        "moments for the normalisation are not derived "
                                        f"({g.lost_reason or 'missing row moments'})")

    def _profile_floor(self, op, g, kind, expected, n):
        """Each coordinate's gradient mean square through the normalisation, per unit of g's: with dx_i = (g_i - [mean g]
        - y_i <y, g> / n) / rho, E y^2 = t, to O(1/n^2): (p_i (1 - a) + b) / rho^2, a = 2t / n (LayerNorm (2 + 2t) / n),
        b = t^2 / n (LayerNorm (1 + t^2) / n), whose mean over a unit-mean profile is the rule's 1 - removed; ``expected``
        averages over the statistic's law (of 1 - t). A profile's zero rows get the floor b (`NORM_PROFILE_FLOOR`)."""
        over = op.attrs["over"]
        if over.groups != 1 or set(over.extents) != set(op.output.dims):
            raise UnsupportedFirstStepError(self.kind, op, "a gradient profile (`Stat.profile`) through a normalisation "
                                                           "over other than all of its features")
        a, b = ((lambda t: (2 + 2 * t) / n, lambda t: (1 + t * t) / n) if kind == "layer"
                else (lambda t: 2 * t / n, lambda t: t * t / n))
        return g.profile * expected(lambda r: 1 - a(1 - r)) + expected(lambda r: b(1 - r))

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


def _divisor(m, floor, clamp):
    """A norm's squared divisor per mean square m over its scale (`Norm.first_step`): m + floor, a clamp's max(m,
    floor)."""
    return np.maximum(m, floor) if clamp else m + floor


def _radial_lost(m, floor, clamp):
    """1 - u: the norm's Jacobian is (I - u y^ y^T) / divisor^1/2 (y^ the unit output direction); a clamp's branch is
    linear."""
    return 1.0 * (np.asarray(m) <= floor) if clamp else floor / (m + floor)


def _over_law(h, ms, dof, floor, clamp):
    """E h(m): over chi^2_dof rows of mean ``ms`` (`step_constants.chi2_mean`), at m = ms where ``dof`` is None."""
    from ..step_constants import chi2_mean
    return chi2_mean(h, ms, dof, floor) if dof is not None and ms > 0 else h(ms)


class _Moments(NamedTuple):
    """Moments of a norm's output statistic t = m / divisor(m) over m's law (`_over_law`)."""
    mean: float         # E t
    square: float       # E t^2
    unsettled: float    # E (1 - t)^2, without its cancellation
    root: float         # E t^1/2


def _output_moments(ms, dof, floor, clamp) -> _Moments:
    """t's `_Moments`; t = 1 at every m > 0 without a floor."""
    if floor == 0:
        return _Moments(*((1.0, 1.0, 0.0, 1.0) if ms > 0 else (0.0, 1.0, 0.0, 0.0)))

    def moment(h):
        return float(_over_law(h, ms, dof, floor, clamp))

    def t(m):
        return m / _divisor(m, floor, clamp)
    return _Moments(moment(t) if ms > 0 else 0.0, moment(lambda m: t(m) ** 2),
                    moment(lambda m: ((max(floor - m, 0.0) if clamp else floor) / _divisor(m, floor, clamp)) ** 2),
                    moment(lambda m: math.sqrt(t(m))) if ms > 0 else 0.0)


@dataclass(frozen=True, eq=False)
class _Statistic:
    """A norm's statistic and normalisation groups as `Norm.first_step` reads them (`Norm._statistic`)."""
    kind: str
    n: int
    ms: float
    scale: int
    floor: float
    clamp: bool
    dof: float
    law: tuple                  # m's law (`_over_law`): chi^2_dof over Gaussian rows, else at its mean
    t_out: _Moments
    gain: float
    fixed_gain: float
    mapped_gain: float
    map_derivative: float
    x: object                   # the input's `Stat`
    along: object
    dims: frozenset
    whole: bool
    grouped: bool
    fixed: bool                 # one fixed statistic per group
    settled: bool               # t fixed per group (`FIXED_EPS`)
    growing: bool
    rows: int
    norm: tuple                 # (output name, layer)
    factors: int | None
    distinct: float | None
    row_kurt: float
    row_abs: float
    gaussian: bool
    product: bool
    statistics: tuple | None    # a product's (`_product_statistics`)
    zero_mean: bool
    reduces_growing: bool
    groups: np.ndarray | None
    group_sizes: np.ndarray | None
    gram: np.ndarray | None
    row_scale: np.ndarray | None
    row_scale2: np.ndarray | None
    group_ms: np.ndarray | None
    probe_scale: np.ndarray | None
    hat_rms: float              # the output's RMS per unit gain
    random_groups: bool
    fixed_gaussian_groups: bool

    def divisor(self, m):
        """The squared divisor of x per mean square m."""
        return self.scale * _divisor(m, self.floor, self.clamp)

    def t(self, m):
        """The radially kept u = 1 - `_radial_lost`."""
        return 1 - _radial_lost(m, self.floor, self.clamp)

    def expected(self, f):
        """f of the radial lost 1 - u over m's law, over divisor(m), exact where u rounds to 1."""
        if self.product:     # u = 1 at the negligible floor
            return f(0.0) * self.statistics[0] / (self.scale * self.ms)
        return _over_law(lambda m: f(_radial_lost(m, self.floor, self.clamp)) / self.divisor(m), *self.law)


def _distinct_entries(x, n: int, groups, rows: int) -> tuple[float, float, float]:
    """The distinct entries of each of ``x``'s statistics over ``n`` entries, its fixed rows scaled copies
    (`_not_copies` passed): read once, m then a mean over them. With the rows' scales' E s^4 / (E s^2)^2 and E|s| /
    (E s^2)^1/2, which multiply the normalised entries' kurtosis and mean absolute value."""
    if x.along.cov is None:
        return float(n), 1.0, 1.0
    second, copies = _copy_correlations(x, rows)
    members = np.flatnonzero(groups[:, 0])
    power, scale = np.diag(second), np.sqrt(np.diag(second))
    return (n * len(_copy_classes(copies, second, members)) / len(members),
            float(np.mean(power ** 2) / np.mean(power) ** 2), float(np.mean(scale) / math.sqrt(np.mean(power))))


def _copy_correlations(x, rows: int) -> tuple[np.ndarray, np.ndarray]:
    """``x``'s fixed rows' second moments and the absolute correlations between them."""
    second = x.along.second(rows)
    scale = np.sqrt(np.diag(second))
    return second, np.abs(second) / np.outer(scale, scale)


def _copy_classes(copies: np.ndarray, second: np.ndarray, members) -> dict:
    """The classes of copies among a group's ``members`` (rows correlated +-1), with their total mean square."""
    classes = {}
    for i in members:
        key = tuple(copies[i][members] > 0.5)
        classes[key] = classes.get(key, 0.0) + second[i, i]
    return classes


def _not_copies(x, groups, rows: int) -> str | None:
    """Why the entries of ``x`` (not `GAUSSIAN_ROWS`) along its fixed rows (`Stat.along`; ``groups``:
    `Norm._lost_groups`) are not independent rows or scaled copies of them, read once by its statistic: rows of
    underived correlation or a mean, ungrouped, a zero row, a correlation other than 0 or +-1, uncorrelated rows in one
    statistic that are not Gaussian (`GaussianProduct` of one factor; zero correlation is no independence: a b and a c
    share a), classes of copies of unequal total mean square, or unequal numbers of distinct entries per group."""
    from ..step_constants import gaussian_factors
    if x.along is None or x.along.mean != 0:
        return "rows of underived correlation or with a mean"
    if x.along.cov is None:
        return None
    if groups is None:
        return "the statistic's fixed rows are not grouped"
    if not np.all(np.diag(x.along.second(rows)) > 0):
        return "a fixed row is zero"
    second, copies = _copy_correlations(x, rows)
    if not np.all(np.isclose(copies, 0.0, rtol=0, atol=1e-12) | np.isclose(copies, 1.0, rtol=0, atol=1e-12)):
        return "a fixed-row correlation other than 0 or +-1"
    shares = set()
    for members in (np.flatnonzero(column) for column in groups.T):
        if gaussian_factors(x) != 1 and not np.all(copies[np.ix_(members, members)] > 0.5):
            return "uncorrelated rows of non-Gaussian entries in one statistic, which may share a factor"
        weights = np.array(list(_copy_classes(copies, second, members).values()))
        if not np.allclose(weights, weights[0], rtol=1e-12, atol=0):
            return "classes of copies of unequal total mean square"
        shares.add(len(weights) / len(members))
    if len(shares) > 1:
        return "unequal numbers of distinct entries per group"
    return None


PRODUCT_FACTORS = 2     # nested quadrature to tolerance: 0.1 s at 2 factors, about a minute at 3, ~100x per more


def _quad(f, lo: float, hi: float) -> float:
    """``f``'s integral over [lo, hi], refused past quad's tolerance (its own error estimate)."""
    from scipy import integrate
    value, error, _, *failure = integrate.quad(f, lo, hi, epsabs=0.0, epsrel=1e-10, limit=400, full_output=True)
    if failure or not (math.isfinite(value) and error <= 1e-8 * abs(value)):
        raise FirstStepRefused("a normalised product's quadrature did not meet its relative error tolerance")
    return value


def _over_scales(g, factors: int) -> float:
    """E g(r), r the square of a product of ``factors`` - 1 independent standard Gaussians (nested quadrature)."""
    if factors == 1:
        return g(1.0)
    # over b = e^u: g's features (r near 1/t) sit at every scale of b; |b| outside [e^-100, e^4] has mass below e^-99
    return 2 * _quad(lambda u: math.exp(u - math.exp(2 * u) / 2) / math.sqrt(2 * math.pi)
                     * _over_scales(lambda r: g(math.exp(2 * u) * r), factors - 1), -100.0, 4.0)


@functools.lru_cache(maxsize=None)
def _product_statistics(factors: int, dof: float) -> tuple[float, float, float]:
    """Over ``dof`` i.i.d. entries z = a s (a standard Gaussian times an independent scale s, the product of
    ``factors`` - 1 more) of mean square m: E 1/m (infinite at dof <= 2), E z^4/m^2 (the normalised entry's kurtosis)
    and E |z|/m^1/2. Each by Laplace, 1/m^p = dof^p / Gamma(p) Int t^(p-1) e^(-t sum w) dt (w = z^2), conditioned on
    s: E e^(-t w) = (1 + 2 t r)^-1/2, E w^2 e^(-t w) = 3 r^2 (1 + 2 t r)^-5/2, E |z| e^(-t w) = (2 r / pi)^1/2 /
    (1 + 2 t r), r = s^2."""
    def over(g):
        return lambda t: _over_scales(lambda r: g(t, r), factors)
    phi = over(lambda t, r: (1 + 2 * t * r) ** -0.5)
    square = over(lambda t, r: 3 * r * r * (1 + 2 * t * r) ** -2.5)
    absolute = over(lambda t, r: math.sqrt(2 * r / math.pi) / (1 + 2 * t * r))

    def laplace(f):         # Int_0^inf f(t) dt, over t = v^2 (a t^-1/2 at 0 stays integrable)
        return _quad(lambda v: 2 * v * f(v * v), 0.0, math.inf)
    inverse = dof * laplace(lambda t: phi(t) ** dof) if dof > 2 else math.inf
    kurt = dof * dof * laplace(lambda t: t * square(t) * phi(t) ** (dof - 1))
    abs_mean = math.sqrt(dof / math.pi) * laplace(lambda t: t ** -0.5 * absolute(t) * phi(t) ** (dof - 1))
    return inverse, kurt, abs_mean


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
    for term in x.value.terms.values():
        dependencies |= term.dependencies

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
