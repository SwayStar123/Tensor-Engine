"""norm: RMSNorm / LayerNorm / unit-L2 norm over ``over`` (``norm_kind``, a `Reduction`), optionally times a learned
gain."""
from __future__ import annotations

import math
from dataclasses import replace
from fractions import Fraction
from typing import Literal, get_args

import numpy as np

from .. import lineage, provenance, rulelang, rules
from ..assumptions import (BOUNDED_CENTRED_SHARE, BOUNDED_RADIAL_SHARE, DELTA_RULE_ROWS, FIXED_NORM_GROUP_ENTRIES,
                           LAYER_NORM_UNCORRELATED, NORM_EPS_DOMINANCE, NORMALISER_TAIL, ROW0_REGULAR_JOINT,
                           SHARED_BATCH_MEAN, UNCORRELATED_COPY_GRADIENTS, Coherence, Stated)
from ..capture import Law
from ..claims import CENTRED_MEAN_SQUARE
from ..errors import DerivationError, FirstStepRefused, KernelRefused, LimitRefusal
from ..exponents import ONE, Mono, mono_max
from ..graph import Count, Dim, Graph, Reduction, Tensor, count_value
from ..tp import MOVED_TOL
from ..lipschitz import UNIT_BOUND, OpBound, const, extent, feature_axes, no_rule, normaliser, trailing
from ..overlap import Carry, Role
from ..rulelang import (COPIES, DX, G, NOTHING, ONE_, UPDATE, Absent, Cat, Flag, If, Input, Let, Need, Ref, Saturate,
                        Str, Sub, Sum, Term, Var, broadcast_pick, claim, str_eq)
from ..rulelang import semantics
from .base import (ANY, FEATURES, MAPS, PARAM, POSITION_WISE, SCALE, Accumulation, Dependence, OwnGains, PositionMap,
                   GatedStatistic, Primitive, per_entry_support, Sums, UnsupportedFirstStepError, backward_sum,
                   constant_start, gradient_formed, mapped_parameter, passes, refuse_unknown_gain, rescaled,
                   unknown_value, weight_gradient, param_axes, same_axes, suffix_axes)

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


def _per_statistic(op, t, reduce):
    """``reduce(t, axes)`` (keepdim) over the entries of each statistic of ``t`` (shaped as the executed input, its
    group split (`Reduction.split`) unflattened), broadcast back to ``t``'s shape."""
    reduction = op.attrs["over"]
    from ..torch_ops import per_group
    return per_group(t, reduction.executed(t.dim()), reduction.split(t.dim()),
                     lambda grouped, axes: reduce(grouped, axes).expand(grouped.shape))


def couples_slots(op) -> bool:
    """Whether the statistic sums over batch or position entries (BatchNorm, GroupNorm), so slots read each other."""
    return any(isinstance(extent, Count) for extent in op.attrs["over"].extents)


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


HAS_GAIN, ZERO_GAIN = Flag("has_param"), Flag("zero_gain")
L2, CENTRED = str_eq(Str("norm_kind"), "l2"), str_eq(Str("norm_kind"), "layer")
GAIN = If(HAS_GAIN, Need(Var("sigma"), "the norm gain's sigma"), ONE_)
# a unit-L2 norm over D entries makes each entry D^-1/2 (unit-RMS: 1) (claims.L2_NORM_OUTPUT)
L2_SHIFT = If(L2, Term(claim("L2_NORM_OUTPUT", gain=ONE_, size=Var("over_size")), 0, 1), ONE_)
# the length of a unit-L2 norm's output vector: size / 2 (unit-RMS: 1)
L2_LENGTH = Sub(ONE_, L2_SHIFT)
# its gain's (claims.RMS_NORM_OUTPUT, for any input), then the unit-L2 conversion
OUTPUT = Sum(Term(claim("RMS_NORM_OUTPUT", gain=GAIN), 0, 1), L2_SHIFT)


def _eps(op, ctx=None) -> float:
    """The executed eps: the dtype's machine eps where it is the default (the traced dtype's without ``ctx``)."""
    if op.attrs.get("default_eps") and ctx is not None:
        import torch
        return torch.finfo(ctx.dtype).eps
    return op.attrs["eps"]


Kind = Literal["rms", "l2", "layer"]
KINDS = get_args(Kind)


class Norm(Primitive):
    kind = "norm"
    first_step_profile = MAPS  # `Stat.profile`: its projection adds a floor to every coordinate
    sums = Sums.DECLARED
    layout_preserving = True
    equivariant = True
    constant_param = True                   # starts at ones
    assumes = (NORM_EPS_DOMINANCE, BOUNDED_RADIAL_SHARE)

    def vanishing_order(self, op, orders, n):
        """Over its whole statistic the output's norm is near its root count except at the eps scale: infinite (eps
        stated); over fewer entries, scaled by a bounded factor: the input's order there."""
        return math.inf if n >= reduction_count(op, orders.ctx) else orders.of(op.inputs[0], n)

    def axis_links(self, op):
        links = same_axes(op, [0])
        if op.param is None:
            return links
        return links + suffix_axes(len(op.inputs[0].dims), param_axes(op, "out_dims"))

    rule_set = rulelang.RuleSet(
        "norm",
        forward=rulelang.Do(rulelang.Regime(0, "input", False, L2_LENGTH, divisor=True), OUTPUT),
        # A norm divides by its input's scale, so it passes on the *relative* change: that needs the input scale
        # exactly, not just an upper bound. Its output lies on a sphere, so the change saturates at a full rotation (the
        # output bounds any change of it): the relative change where it is below that on every axis, else the
        # saturated bound (the min of two power laws is one only when they are ordered on every axis; a componentwise
        # min would under-estimate on rays where both axes grow). The linear program, whose change is symbolic, reads
        # the relative change for an input at unit scale, else its exact minimum with the saturated bound.
        # a fixed zero gain makes the output the constant 0: it never changes
        delta=If(ZERO_GAIN, NOTHING, Let("gain", OUTPUT, Cat(
            If(Absent(DX), NOTHING, Saturate(Sub(Sum(Ref("gain"), DX), Input(0)), Ref("gain"))),
            UPDATE))),
        # the gradient times the gain over the input RMS (claims.RMS_NORM_BACKWARD / L2_NORM_BACKWARD; a centred norm's
        # LAYER_NORM_BACKWARD, over the centred RMS); exact in exponent while the gradient's share in the directions
        # the backward removes (radial, to its eps scale; centred: also the constant, exactly) stays below c < 1 (stated)
        backward=(If(L2, claim("L2_NORM_BACKWARD", g=G, gain=GAIN, size=Var("over_size"), x=Input(0)),
                     If(CENTRED, claim("LAYER_NORM_BACKWARD", g=G, gain=GAIN, x=Input(0)),
                        claim("RMS_NORM_BACKWARD", g=G, gain=GAIN, x=Input(0)))),),
        # claims.GAIN_PARAM_GRADIENT, x = the normalised entries
        param_activation=broadcast_pick(claim("GAIN_PARAM_GRADIENT", copies=COPIES, x=L2_SHIFT, mean=ONE_, noise=ONE_),
                                        (UNCORRELATED_COPY_GRADIENTS,)))
    claims = rule_set.claims() + ("CENTRED_MEAN_SQUARE",)     # LayerNorm's centring (predict, first_step)

    builders = ("norm",)

    def position_map(self, op):
        # BatchNorm / GroupNorm statistics sum over positions
        return PositionMap() if couples_slots(op) else POSITION_WISE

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
                # RMS normalization is degree zero, hence its Jacobian is degree -1 and dJ/J = dx/x.
                terms.append(grads[0] + dev - xs[0])
            gain_dev = sym.param_relative.get(axis)
            if gain_dev is not None:
                terms.append(grads[0] + gain_dev)
            centered[0][axis] = mono_max(terms) if terms else None
        return grads, centered

    def own_stated(self, op, assumptions=None):
        centred = op.attrs.get("norm_kind", "rms") == "layer"     # its backward also annihilates the constant exactly
        return (tuple(a for a in super().own_stated(op, assumptions) if not centred or a is not BOUNDED_RADIAL_SHARE)
                + ((LAYER_NORM_UNCORRELATED, BOUNDED_CENTRED_SHARE) if centred else ()))

    def upstream_stated(self, op, d, optimizer):
        return (FIXED_NORM_GROUP_ENTRIES,) if undeclared_fixed_extent(op, d.graph) else ()

    def unattained_inputs(self, op, claim, graph):
        if claim.name == f"{op.attrs.get('norm_kind', 'rms')}_norm_backward":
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
        if op.attrs.get("norm_kind", "rms") == "layer" and laws[0] is Law.MEAN:
            return Law.UNKNOWN
        return laws[0]

    def local_along(self, op, dim, index):
        if couples_slots(op):
            return None             # the statistics' gradient adds a small dense part at every position: not derived
        return dim not in op.attrs["over"].extents

    def invariance(self, op, out, copies):
        # x / rms(x): degree 0 in x (the gain scales the output, not the input's scale); a statistic over batch or
        # positions (BatchNorm, GroupNorm) sees a different factor per position
        # centring over features alone removes a shift the same at every feature
        position_wise = not couples_slots(op)
        centred = {FEATURES} if op.attrs.get("norm_kind", "rms") == "layer" and position_wise else set()
        scale = {SCALE} if position_wise else set()
        # centring one entry leaves 0 whatever it is
        single = _centred_single(op)
        return [passes(out) | centred | scale | ({ANY} if single else set())] + [passes(out)] * (op.param is not None)

    def parameter_multiplied_inputs(self, op):
        return (0,) if op.param is not None else ()      # the learned weight multiplies the normalised output

    def rescaling(self, op):
        # degree 0 in x (exactly without eps, else while the normalising moment dominates it); its gain scales it
        return rescaled(op, {0: 0, PARAM: 1}, stated={0: (NORM_EPS_DOMINANCE,)}
                        if self.floored(op) else None)

    def sum_rule(self, op, d):
        """The statistics over ``over`` (`Reduction.size`: feature dims and BatchNorm's batch / position counts): a mean
        square of nonnegative terms (aligned), a LayerNorm's mean of uncorrelated features (`LAYER_NORM_UNCORRELATED`)
        or of batch entries sharing a mean (`SHARED_BATCH_MEAN`: aligned, an upper bound); backward, the radial projection
        sum_i x_i (gain g)_i (and a LayerNorm's mean of gain g) at `backward_coherence` (its aligned reading bounds any
        sum; its init one is `weight_gradient`'s over batch entries); a gain's weight gradient."""
        size, layer = semantics.quantity(Var("over_size"), op), op.attrs.get("norm_kind", "rms") == "layer"
        aligned = rules.aligned_gain(size, Coherence.ALIGNED)
        mean = (Accumulation("mean", size, aligned, (SHARED_BATCH_MEAN,)) if couples_slots(op) else
                Accumulation("mean", size, rules.init_gain(size), (LAYER_NORM_UNCORRELATED,)))
        sums = (mean,) if layer else ()
        sums += (Accumulation("mean square", size, aligned),)
        if gradient_formed(op, d, 0):
            gradient = (("mean gradient",) if layer else ()) + ("radial gradient",)
            sums += tuple(backward_sum(what, size, d) for what in gradient)
        if op.param is not None and op.param.trainable:
            slots = sum((e.scale for e in op.attrs["over"].extents if isinstance(e, Count)), Mono())
            # the gain multiplies every slot
            gradient = weight_gradient(op, d, self.gradient_positions(op, d.graph), spans=slots)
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
            return lineage.coupled(ins[0], lineage.Coupling.CENTRED if op.attrs.get("norm_kind", "rms") == "layer"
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

    # ----- structural zeros: eps > 0, so a zero input gives a zero output and a finite Jacobian -------------------
    def forward_zero(self, op, z, pz):
        return _centred_single(op) or z[0] or bool(pz) or op.attrs.get("constant_gain", 1.0) == 0

    def backward_zero(self, op, z, pz):
        # dx: the gains times a Jacobian nonzero at 0; the gain's gradient: the normalised input times the fixed gain
        fixed_zero = _centred_single(op) or op.attrs.get("constant_gain", 1.0) == 0
        return [bool(pz) or fixed_zero], ((z[0] or fixed_zero) if op.param is not None else None)

    def changes(self, op, d, z0, z1, dp, pz0):
        if _centred_single(op) or op.attrs.get("constant_gain", 1.0) == 0:     # constant 0
            return False
        if op.param is None:                # a fixed map of its input
            return d[0]
        return (dp and not z1[0]) or (not pz0 and d[0])

    def eps_dominated(self, op, z):
        return z[0]

    def unit_l2_over(self, op):
        over = op.attrs["over"]
        unit = (op.attrs.get("norm_kind", "rms") == "l2" and op.param is None and over.groups == 1
                and over.axes is None and op.attrs.get("constant_gain", 1.0) == 1.0)
        return over.extents if unit else None

    def renormalises_output(self, op):
        constant = op.param is None or (not op.param.zero_init and unknown_value(op) is None)
        return (op.attrs.get("norm_kind", "rms") == "rms" and op.attrs.get("constant_gain", 1.0) != 0 and constant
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
        The builder refuses eps < 0, so not floored is exactly eps = 0, the exact scale invariance `rescaling` reads."""
        return bool(op.attrs.get("default_eps") or op.attrs.get("eps", 1e-12) > 0)

    def eps_moment(self, op, ins):
        # a clamp at eps binds where ||x||^2 ~ eps^2: the same exponent test as an added eps (both are constants)
        if not self.floored(op):
            return None
        eps = _eps(op) ** 2 if op.attrs.get("clamp") else _eps(op)
        moment, over = ins[0] * 2, op.attrs["over"]       # the second moment; an L2 norm sums it over its dims
        if op.attrs.get("norm_kind", "rms") != "l2":
            return moment, eps
        sizes = [e.base_size if isinstance(e, Dim) else None for e in over.extents]
        return moment + over.size, None if None in sizes else eps * over.groups / math.prod(sizes)

    def eps_statistic(self, op, xs, w, ctx):
        import torch

        from ..torch_ops import per_group
        reduction = op.attrs["over"]

        def per_statistic(t, reduce):       # one entry per statistic
            return per_group(t, reduction.executed(t.dim()), reduction.split(t.dim()), reduce)
        x, kind, eps, floor = xs[0].double(), op.attrs.get("norm_kind", "rms"), _eps(op), 0.0
        if kind == "layer":
            # centring n entries in the recorded dtype (unit roundoff u) errs by at most n u max|x| per entry: below
            # that squared, a statistic is indistinguishable from a constant row's zero
            size = per_statistic(x.abs(), lambda g, axes: g.amax(axes, keepdim=True))
            floor = (x.numel() // size.numel() * torch.finfo(xs[0].dtype).eps / 2 * size) ** 2
            x = x - _per_statistic(op, x, lambda g, axes: g.mean(axes, keepdim=True))
        moment = per_statistic(x.pow(2), lambda g, axes: (g.sum if kind == "l2" else g.mean)(axes, keepdim=True))
        return moment, eps * eps if op.attrs.get("clamp") else eps, floor    # a clamp compares the root with eps

    def tangential_fraction(self, op, use):
        if op.attrs.get("norm_kind", "rms") == "layer":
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
        zero = _per_statistic(op, step.constants[0] == 0, lambda t, axes: t.all(axes, keepdim=True)) \
            | _centred_single(op, step.shapes[0]) | (op.attrs.get("constant_gain", 1.0) == 0)
        return torch.where(zero, 0.0, float("nan")).expand(step.out_shape).to(torch.float64)

    def demand(self, op, step, out):
        from .dependence import reduce_to

        def every(t, axes):
            return t.any(axes, keepdim=True)
        # each entry moves its statistic, which the whole group reads (a centred single entry is the constant 0)
        read = _per_statistic(op, out, every) & (not _centred_single(op, step.shapes[0]))
        x = [read.clone()]
        if op.param is None:
            return x, None
        gain = out & read & ~_per_statistic(op, step.constants[0] == 0, lambda t, axes: t.all(axes, keepdim=True))
        if op.attrs.get("channel_axis") is not None:
            channel = op.attrs["channel_axis"] % out.dim()
            gain = gain.movedim(channel, -1).reshape(-1, out.shape[channel]).any(0).reshape(step.w_shape)
        else:
            gain = reduce_to(gain, step.w_shape)
        return x, gain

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
        kind = op.attrs.get("norm_kind", "rms")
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
        parameter_gain = ctx.init_scale(op) if op.param is not None else 1.0
        if parameter_gain is not None and op.param is not None:
            parameter_gain *= ctx.multiplier(op)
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
        kind = op.attrs.get("norm_kind", "rms")
        if kind == "l2":
            raise FirstStepRefused(f"first-step coefficients of {op.output.name}: an L2 norm")
        if why := _not_feature_statistics(op):
            raise FirstStepRefused(why)
        ctx, x = sc.ctx, xs[0]
        n, eps = reduction_count(op, ctx), _eps(op, ctx)
        # LayerNorm's expected centred mean square (claim `centred_mean_square`); RMSNorm uses the uncentred one
        ms = CENTRED_MEAN_SQUARE.evaluate(ms=x.rms ** 2, n=n) if kind == "layer" else x.rms ** 2
        r = ms / (ms + eps)
        fixed_gain = abs(op.attrs.get("constant_gain", 1.0))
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
        reduced = {d.name for d in op.attrs["over"].extents if isinstance(d, Dim)}
        whole = op.attrs["over"].groups == 1 and {d.name for d in fixed_dims(op.inputs[0].dims)} <= reduced
        kept = x.along is not None and (whole or x.along.cov is None)
        if not kept or (kind == "layer" and x.along.mean and x.along.cov is not None):
            along = None
        else:
            along = Along(0.0) if kind == "layer" and x.along.mean else x.along
        # y includes epsilon attenuation.  The input Jacobian needs the gains,
        # not that attenuation a second time.
        gain = fixed_gain * mapped_gain
        over = op.attrs["over"]
        dims = frozenset(e for e in over.extents if isinstance(e, Dim))
        grouped = over.groups == 1 and len(dims) == len(over.extents)
        # the statistic's degrees of freedom over Gaussian entries: n, centred n (1 - 1/n) (claim `centred_mean_square`)
        dof = n * CENTRED_MEAN_SQUARE.evaluate(ms=1.0, n=n) if kind == "layer" else n
        gaussian = x.row == GAUSSIAN_ROWS
        fixed = kind == "rms" and grouped and isinstance(x.row, frozenset) and x.row <= dims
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

        def expected(f):
            if gaussian:
                return chi2_mean(lambda m: f(m / (m + eps)) / (m + eps), ms, dof, eps)
            return f(r) / (ms + eps)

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
                kept = expected(lambda t: 1 - centre - radial_part * t * (2 - t) / n)
                directions = frozenset({"radial", "constant"} if kind == "layer" else {"radial"})
                out = replace(scaled(g, abs(gain) * math.sqrt(kept)),
                              removed=(op.inputs[0].name, dims, directions) if settled else None)
            # the input gradient is orthogonal to the input at every use, up to the eps share (1 - r) of the radial
            # part; one statistic per fixed-axis group makes it orthogonal per group, which one share does not
            # represent
            radial = None if g.radial is None or not whole else (1 - r) ** 2 * g.radial
            return (replace(out, radial=radial),)

        # a normalised row has a fixed statistic over each group; normalised Gaussian rows' entries have kurtosis
        # 3 dof / (dof + 2) (the coordinates of a uniform direction)
        kurt = 3 * dof / (dof + 2) if gaussian else x.kurt

        def gradient(g):
            rows = ctx.numel(op.param.shape)
            uses = sc.uses(op, x) * ctx.numel(op.output.dims) / rows
            xhat = Stat(math.sqrt(r), x.rho, kurt=kurt, rho_across=x.rho_across,
                        uses=x.uses, positions=x.positions, along=along)
            multiplier = ctx.multiplier(op) * fixed_gain * map_derivative
            return GradientLaw(rows, dense_columns(1, uses, xhat), multiplier, g, uses, False, xhat,
                               corr=sc.pair_correlation(xhat), coherence=sc.coherence(op, xhat, g))
        return StepRule(backward, gradient=None if op.param is None else gradient, kurt=kurt, inherit=True,
                        row=dims if settled else None, structured=True, along=along)

    def _concentrates(self, op, x, dims, eps, ms, n, kind):
        """Refuse the at-mean reading of a statistic of underived law where it does not concentrate (`Stat.gated`, an
        atom below E m - eps, a fixed-size group)."""
        name = op.output.name
        if x.gated:
            raise GatedStatistic(self.kind, op, f"{name}: its rows' mean square carries per-use factors (`Stat.gated`) "
                                 "and varies per use: read jointly with the factors' backward, conditioned on their "
                                 "latent (`latent`)")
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
        if g.radial == 1.0 or (whole and g.radial is not None):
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
        a, b = ((lambda t: (2 + 2 * t) / n, lambda t: (1 + t * t) / n) if kind == "layer"
                else (lambda t: 2 * t / n, lambda t: t * t / n))
        return g.profile * expected(lambda t: 1 - a(t)) + expected(b)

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
        held = held if lead is not None and op.attrs.get("norm_kind", "rms") != "l2" else None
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
        elif op.attrs.get("norm_kind", "rms") == "l2" and grows:     # eps against the particles' sum, not the true one
            out = model.smooth(lambda a: normalise(a) / math.sqrt(coef), op, xs[0], axes, name,
                               shift=Fraction(-power, 2), all_orders=True)
        else:
            out = model.smooth(normalise, op, xs[0], axes, name,
                               radial=(_share(op, eps), dims, reduction.split(len(axes))), all_orders=True)
        if sampled:     # eps negligible
            _tail_guard(op, model, name, out, layer)
        if op.param is not None:
            from .. import torch_ops
            def gain(a, w):
                channel = op.attrs.get("channel_axis")
                return torch_ops.gain(a, w if channel is None else torch_ops.channel_gain(w, channel, a.dim()))
            out = model.tape.bilinear(gain, out, model.param(op, layer), axes, name=name)
        return out

    def value_number(self, op, numbering, xs, layer):
        """The normaliser of the row (odd: N(-x) = -N(x); without eps also N(c x) = N(x), c > 0; a centred one drops the
        row's parts constant across its features), then its gain: a fixed per-row map."""
        from ..tp.atoms import each, rows_of
        centred = op.attrs.get("norm_kind", "rms") == "layer"

        def normalised(s):
            kept = tuple((a, c) for a, c in s if not (centred and a in numbering.flat))
            return numbering.nonlinear(("norm", op.output.name), kept, odd=True, scale_free=op.attrs.get("eps") == 0)
        out = each(normalised, rows_of(xs[0], op.output.name))
        if op.param is None:
            return out
        return each(lambda s: numbering.linear(s, numbering.weight(op, layer), False), out)

    def kernel(self, op, model, xs, layer, name):
        """The input over its growing axis times a deterministic per-row scale (`_kernel_scaled`), then its gain."""
        scaled = _kernel_scaled(op, model, xs[0], name, backward=False)
        if scaled is None:
            return model.zero(model.axes(op.output))
        centred, inverse, exp = scaled
        out = centred.times(inverse, exp).scale(op.attrs.get("constant_gain", 1.0))
        return out * model.vector(op, layer, out.axes) if op.param is not None else out

    def kernel_statistics(self, op, model, xs, layer, name):
        """Its statistic (`STATISTICS`) and the scale it divides by (sqrt(statistic + eps), eps's alone below its
        order: `_kernel_scaled`), refused where its kernel is or its input is exactly zero."""
        from ..tp.kernel import RowStatistic
        x = xs[0]
        if isinstance(x, KernelRefused):
            raise x
        scaled = _kernel_scaled(op, model, x, name, backward=False)
        if scaled is None:
            raise KernelRefused(f"norm {name}: its input is exactly zero at init (or its statistic cancels on every "
                                "row): its output is zero")
        _, inverse, exp = scaled
        _, statistic, order = _kernel_statistic(op, model, x)
        return RowStatistic(statistic.map(lambda a: a.reshape(x.sizes)), order,
                            inverse.power(-1.0).map(lambda a: a.reshape(x.sizes)), -exp)

    def kernel_backward(self, op, model, xs, g, layer):
        """(g - [LayerNorm] E[g] - y K E[g y]) / s, y the normalised input, s its scale, K 1 for a mean (n for a sum);
        the gain's gradient g y (the forward's y where the input's gradient is refused); a placeholder g
        (`tp.law.Recursion.underived`) one at g / s's order."""
        x, name = xs[0], f"{op.output.name}@{layer}"
        try:
            scaled, singular = _kernel_scaled(op, model, x, name, backward=True), None
        except KernelRefused as e:
            scaled, singular = _kernel_scaled(op, model, x, name, backward=False), e
        y = x.zero() if scaled is None else scaled[0].times(*scaled[1:])
        if op.param is not None:
            model.record(op, layer, [(g * y.scale(op.attrs.get("constant_gain", 1.0)), tuple(op.param.shape))])
            g = g * model.vector(op, layer, g.axes)
        if singular is not None:
            return [singular]
        centred, inverse, exp = scaled
        g = g.scale(op.attrs.get("constant_gain", 1.0))
        if g.exp is None:
            return [g]
        if g.underived is not None:     # a placeholder: the projection is of at most g's order
            return [model.underived(x.axes, g.exp + exp, g.underived)]
        l2 = op.attrs.get("norm_kind", "rms") == "l2"
        count = model.limit.layout.base[x.grow.name] if l2 else 1.0
        out = g if y.exp is None else g + y.times(-model.expect(g, y, diagonal=True) * count, g.exp + y.exp + int(l2))
        if op.attrs.get("norm_kind", "rms") == "layer":
            out = out + x.ones().times(-model.expect(g, x.ones(), diagonal=True), g.exp)
        return [out.times(inverse, exp)]


STATISTICS = {"layer": "centred mean square", "rms": "mean square", "l2": "sum of squares"}


def _kernel_scaled(op, model, x, name: str, backward: bool):
    """(the input centred for LayerNorm, the per-row 1 / sqrt(statistic + eps) and its exponent) at init (`tp.law`),
    None for an exactly zero input; eps kept at the statistic's order, dropped above it, alone below it. On rows whose
    statistic cancels with eps at or above its order (else refused) the centred input is zero at its order and the
    scale 1 / sqrt(eps): the output is zero there and its first derivative g / sqrt(eps). Refused over a fixed axis,
    where eps dominates a statistic of order above its own at the base shape (or a clamp binds), and, ``backward``,
    where the input is exactly zero or the statistic of order below eps's (R1 / R2: a step moving it is
    undetermined)."""
    from ..tp.law import Num
    over, kind, clamp = op.attrs["over"].extents, op.attrs.get("norm_kind", "rms"), op.attrs.get("clamp", False)
    if x.grow is None or tuple(over) != (x.grow,):
        raise KernelRefused(f"norm {name}: a normaliser over {[str(e) for e in over]}, not one growing axis: over a "
                            "fixed axis its output is a direction of a d-dimensional Gaussian whose consumers read "
                            "joint laws of 2d and more entries")
    if why := _not_feature_statistics(op):
        raise KernelRefused(why)
    what = "norm" if clamp else STATISTICS[kind]
    if x.exp is None:
        if backward:
            raise KernelRefused(f"norm {name}: its {what} is zero at init (its input is exactly zero): {SINGULAR}")
        return None
    centred, statistic, order = _kernel_statistic(op, model, x)
    cancelled = statistic.v <= CANCELLED * model.expect(x, x, diagonal=True).v
    eps = _eps(op, model.limit.ctx)
    held = model.limit.eps_moments.get(op.output.name) if kind != "l2" and not clamp else None
    level = Fraction(0) if held is None else Fraction(held)
    if cancelled.any():
        if order > level or clamp or not eps:
            raise KernelRefused(f"norm {name}: its {what} cancels at its order r^{order} on some rows, where eps does "
                                "not dominate its lower orders: they set the output there and are not derived")
        if cancelled.all() and not backward:
            return None
        centred = centred.times(Num.of((~cancelled).astype(float)), Fraction(0))
    lowest, against = statistic.v[~cancelled].min(initial=np.inf), _against(op, eps)
    if clamp and (order < 0 or order == 0 and lowest <= against):
        raise KernelRefused(f"norm {name}: its clamp binds at init (order r^{order}, smallest norm squared at the base "
                            f"shape {lowest:.3g} against eps^2 {against:g}): a kink in its input")
    if order > level and held is None and lowest <= against:     # `_degenerate`'s refusal, the estimand's
        raise KernelRefused(f"norm {name}: its {what} is eps-dominated at the base shape (order r^{order}, smallest "
                            f"value {lowest:.3g} against eps {eps:g}): the limit drops eps, but the base shape a is "
                            "read at has its output set by eps, so a there is not the limit's")
    if not clamp and order < level:
        if backward:
            raise KernelRefused(f"norm {name}: its {what} is eps-dominated at init (order r^{order}): {SINGULAR}")
        inverse, exp = Num.of(np.full(x.rows, eps ** -0.5)), -level / 2
    else:
        damped = statistic + eps if order == level and not clamp else statistic
        inverse, exp = damped.power(-0.5), -order / 2
    return centred, inverse, exp


def _kernel_statistic(op, model, x):
    """(the input centred for LayerNorm, its per-row statistic's coefficient, the statistic's exponent) at init."""
    kind = op.attrs.get("norm_kind", "rms")
    centred = x + x.ones().times(-model.expect(x, x.ones(), diagonal=True), x.exp) if kind == "layer" else x
    statistic, order = model.expect(centred, centred, diagonal=True), 2 * x.exp
    if kind == "l2":
        statistic, order = statistic * model.limit.layout.base[x.grow.name], order + 1
    return centred, statistic, order


def _centred(op, a):
    """What the statistic squares: ``a`` centred per statistic for LayerNorm, else ``a``."""
    if op.attrs.get("norm_kind", "rms") != "layer":
        return a
    return a - _per_statistic(op, a, lambda t, ds: t.mean(ds, keepdim=True))


def _statistic(op, a, coef, centred=None):
    """Per statistic (broadcast over its entries), what the normaliser divides by of coefficients ``a`` (an l2 norm's
    true sum: times ``coef``; a clamp's: the squared norm it compares with eps squared); ``centred``: `_centred`'s of
    ``a`` where given."""
    centred = _centred(op, a) if centred is None else centred
    l2 = op.attrs.get("norm_kind", "rms") == "l2"
    return coef * _per_statistic(op, centred.pow(2), lambda t, ds: t.sum(ds, keepdim=True)) if l2 else \
        _per_statistic(op, centred.pow(2), lambda t, ds: t.mean(ds, keepdim=True))


def _order(op, x, power):
    """The true statistic's order in r: r^(2 lead + l2's growing power) times the leading coefficients' (`_statistic`)."""
    return 2 * x.lead + (power if op.attrs.get("norm_kind", "rms") == "l2" else 0)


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
    its zero rows are clamped, not singular. An undetermined input is refused already (`Tape.record`). A normaliser's
    rows that are ``particles`` (axes) of a law (`_tail_guard`'s, its density near 0 stated: mass p = O(eps^(k/2))
    below eps at the input's order k) are tail draws where at most one of the N particles of their slice is below eps
    (two or more have probability at most (N p)^2 / 2 under the law, so they read a sub-population at eps, refused;
    over many slices a tail can trip this, which only over-refuses)."""
    import torch
    clamp = op.attrs.get("clamp")
    what = "norm" if clamp else STATISTICS[op.attrs.get("norm_kind", "rms")]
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
        at_eps = at_eps & (at_eps.sum(particles, keepdim=True) > 1)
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


def _tail_guard(op, model, name, out, layer: int) -> None:
    """A normaliser over a fixed statistic of d free entries (d - 1 centred), its rows particles of a law: its k-th
    derivative is of size ||x||^-k, and the limit reads the leading gradient J(x)^T g by its RMS, E ||x||^-2, whose
    particle estimate has variance E ||x||^-4: finite iff the input's vanishing order exceeds 4 (else eps-dominated,
    the tail cut at ||x|| ~ sqrt(eps), and not sampled). A step not scale-invariant in the gradient
    (`Transform.homogeneity`: "linear", else "bounded") on a step row equal to a held-out one
    (`LimitModel.coincident_rows`) moves that row by J(x)^T g itself, ~ ||x||^-1: its b reads E ||x||^-4 and that
    estimate's variance E ||x||^-8, so for such steps the threshold is 8. The order is derived along the producers
    (`Orders`), at most d; at most the threshold or underived, the gradient pulled back through ``out`` is refused
    (`Tape.refuse_gradient`; its forward value stands), such steps' updates alone at 8 (`LimitModel.refuse_steps`),
    unless the input's producer derives its degenerate rows (`Primitive.degenerate_rows`): then each of its input slots
    is decided by its `Row` (`_row_verdict`), refusing only the gradient or the steps through that slot. Else the
    density near 0 is stated (`NORMALISER_TAIL`). The orders are over feature entries (`Primitive.vanishing_order`): a
    statistic over batch or position entries has none derived."""
    from . import of
    x = op.inputs[0]
    centred = op.attrs.get("norm_kind", "rms") == "layer"
    orders = Orders(model.ctx)
    order = None if couples_slots(op) else orders.of(x, reduction_count(op, model.ctx) - centred)
    why = "no vanishing order is derived for it" if order is None else f"it vanishes with order {order}"
    producer = x.producer
    coincident = model.coincident_rows(x.name)
    tail = {4: "the gradient through it reads E ||x||^-2 and its particle estimate E ||x||^-4, eps-dominated at order 4 "
               "or below and not sampled by the particles",
            8: "on a step row equal to a held-out one (a shared token or position, positive probability) moves "
               "that row by ~ ||x||^-1: b reads E ||x||^-4 and its variance E ||x||^-8, eps-dominated at order 8 or "
               "below and not sampled by the particles"}
    kept, done = {}, set()      # per slot of the producer: (its rows' kinds, the groups no refusal here reaches)
    for threshold in (4, 8):
        if order is not None and order > threshold or threshold == 8 and not coincident:
            continue
        steps = {"linear"} if threshold == 8 else {"linear", "bounded"}      # the steps this threshold concerns
        rows = None if producer is None else of(producer).degenerate_rows(producer, orders, threshold, model.positions)
        if rows is None:
            if threshold == 4:
                model.tape.refuse_gradient(out, f"{name}: its input {x.name}: {why}: {tail[4]}")
            elif linear := _stepping(model, op.output, {"linear"}):
                model.refuse_steps(linear, f"{name}: its input {x.name}: {why}: a step not scale-invariant in the "
                                           f"gradient ({', '.join(linear)}) {tail[8]}")
            continue
        for i, (t, row) in enumerate(zip(producer.inputs, rows)):
            kinds, left = kept.setdefault(i, (set(), set(_stepping(model, t, {"linear", "bounded"}))))
            kinds.add(row.kind)
            for reason, which in _row_verdict(row, threshold, coincident):
                if (i, reason) in done:     # a verdict not reading the threshold, applied at 4 already
                    continue
                done.add((i, reason))
                message = f"{name}: its input {x.name} ({why}), through {t.name}: {reason}"
                if threshold == 4 and which == "all":
                    model.refuse_gradient_of(t, producer, layer, message)
                    left.clear()
                elif stepping := _stepping(model, t, steps if which == "all" else steps & {which}):
                    model.refuse_steps(stepping, message)
                    left.difference_update(stepping)
    for kinds, left in kept.values():
        if left:
            for kind, stated in (("radial", DELTA_RULE_ROWS), ("gate", ROW0_REGULAR_JOINT)):
                if kind in kinds:
                    model.rests_on(op.output.name, stated)
    if order is not None and order > 4:
        model.rests_on(op.output.name, NORMALISER_TAIL)


def _stepping(model, t, kinds: set[str]) -> list[str]:
    """The groups behind tensor ``t`` whose step is of one of ``kinds``: "linear" (not scale-invariant in the gradient,
    `Transform.homogeneity`) or "bounded"."""
    return [p for p in sorted(model.behind(t.name)) if (h := model.hyper[p].transform) is not None
            and ("linear" if h.homogeneity is None or h.homogeneity.gradient else "bounded") in kinds]


def _row_verdict(row, threshold: float, coincident: bool) -> list[tuple[str, str]]:
    """(why, which groups: "all", "linear" or "bounded" steps) the gradient through one input slot is undetermined, by
    its degenerate rows' `Row` (P85's per-group table, `pro_answers/verify/p85.md`; the moments of U = |v|^2 / d_v,
    `tp.row0.value_moment`). Radial: as the input's own order. A gate: exactly 0 off coincident rows (P85 (9.1)),
    Theta(sqrt(eps)) on them, its coefficient reading E U^-3/2 under a step linear in the gradient, E U^-1 under a
    bounded one (P85 (9.2), (11.5)-(11.6)). Transverse: a linear step on coincident rows diverges as eps^-1/2 (P85
    (8.10)-(8.15)); otherwise the limit is finite iff E U^-1/2 < inf (P85 (11.3)), its value the quadrature over s
    (`tp.row0`), which the particle program does not run."""
    from ..tp.row0 import value_moment
    if row.kind == "absent":
        return []
    if row.kind == "open":
        return [("no theory of these rows derives the gradient along it", "all")]
    if row.kind == "radial":
        if row.order > threshold:
            return []
        return [(f"it moves the degenerate rows by O(|row|) over a factor vanishing with order {row.order}, at most "
                 f"{threshold}: eps-dominated and not sampled by the particles", "all")]
    if row.kind == "gate":
        if not coincident:
            return []
        return [(f"the position-0 gate's coincident gain reads E U^{power} = inf at d_v = {row.value} (P85 (9.2))", which)
                for power, which in ((-1.5, "linear"), (-1.0, "bounded")) if math.isinf(value_moment(row.value, power))]
    found = [("a step linear in the gradient on coincident position-0 rows moves the held-out row by its own kernel: "
              "a ~ eps^-1/2, b ~ eps^-1 (P85 (8.10)-(8.15))", "linear")] if coincident else []
    if math.isinf(value_moment(row.value, -0.5)):
        return found + [(f"the position-0 kernel's gain reads E U^-1/2 = inf at d_v = {row.value}: log-divergent in "
                         "eps (P85 (11.3))", "all")]
    return found + [("the position-0 row's limit is finite (P85 §12.1, P104) but set at the eps scale of the score s, "
                     "which no particle samples: its value is the quadrature over s (`tp.row0`), not run by the "
                     "particle program", "all")]


class Orders:
    """`Primitive.vanishing_order`'s view: ``of(t, n)``, a lower bound on t's order at 0 over n of its feature entries
    along its producers; a graph input: ids never vanish (one-hot), a dense one is standard normal (n); None where no
    rule derives one. ``numel``: entry counts at ``ctx``'s shape."""

    def __init__(self, ctx):
        self.ctx = ctx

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
    from ..tp.tape import Node
    import torch
    from ..torch_ops import per_group

    def square_sum(a):
        return _per_statistic(op, a, lambda t, ds: t.sum(ds, keepdim=True))

    eps = _eps(op, model.ctx)
    decision = []       # the refusals every read of the branch decision carries

    def refuse(message):
        decision.append(message)
        model.refuse(message)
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
    kind = op.attrs.get("norm_kind", "rms")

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
                         kind=op.attrs.get("norm_kind", "rms"), clamp=op.attrs.get("clamp", False),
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
    needed = 3 if op.attrs.get("norm_kind", "rms") == "layer" else 2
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
