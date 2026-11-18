"""norm: RMSNorm / LayerNorm / unit-L2 norm over ``over`` (``norm_kind``, a `Reduction`), optionally times a learned
gain."""
from __future__ import annotations

import math
from fractions import Fraction
from typing import Literal, get_args

from .. import lineage, provenance, rulelang, rules
from ..assumptions import (BOUNDED_CENTRED_SHARE, BOUNDED_RADIAL_SHARE, FIXED_NORM_GROUP_ENTRIES,
                           LAYER_NORM_UNCORRELATED, NORM_EPS_DOMINANCE, SHARED_BATCH_MEAN,
                           UNCORRELATED_COPY_GRADIENTS, Coherence)
from ..capture import Law
from ..claims import CENTRED_MEAN_SQUARE, NORM_ODD_IN_SLICE
from ..exponents import ONE, Mono, mono_max
from ..graph import Count, Dim, Graph, Reduction, Tensor, count_value
from ..lipschitz import UNIT_BOUND, OpBound, const, extent, feature_axes, no_rule, normaliser, trailing
from ..overlap import Carry, Role
from ..rulelang import (COPIES, DX, G, NOTHING, ONE_, UPDATE, Absent, Cat, Flag, If, Input, Let, Need, Ref, Saturate,
                        Str, Sub, Sum, Term, Var, broadcast_pick, claim, str_eq)
from ..rulelang import semantics
from .base import (ANY, EXCHANGEABLE, FEATURES, IID, PARAM, POSITION_WISE, SCALE, Accumulation, Dependence, OwnGains, PositionMap,
                   Primitive, per_entry_support, Sums, backward_sum, constant_start, gradient_formed, mapped_parameter,
                   passes, refuse_unknown_gain, rescaled, unknown_value, weight_gradient, param_axes, same_axes,
                   suffix_axes)
from ..errors import DerivationError, LimitRefusal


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
    sums = Sums.DECLARED
    layout_preserving = True
    equivariant = True
    constant_param = True                   # starts at ones
    assumes = (NORM_EPS_DOMINANCE, BOUNDED_RADIAL_SHARE)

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
    # LayerNorm's centring (predict, first_step); the slice flip a normalisation passes (flip_local)
    claims = rule_set.claims() + ("CENTRED_MEAN_SQUARE", "NORM_ODD_IN_SLICE")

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

    def flip_local(self, op, dim, index):
        # out_i = g_i x_i / r(x) with r even in each entry: negating x_i negates out_i alone, whatever ``over``, for the
        # kinds with an odd-in-slice fact; centring moves every entry of its group, so only a dim outside ``over``
        # (whole groups negated) is local, not formalised
        if couples_slots(op):
            return None
        kind = op.attrs.get("norm_kind", "rms")
        if f"{kind}{'_clamp' if op.attrs.get('clamp') else ''}_odd_in_slice" in NORM_ODD_IN_SLICE.facts:
            return True
        return kind == "layer" and dim not in op.attrs["over"].extents

    def alike_map(self, op, level, axes):
        # a permutation-equivariant map of each group: i.i.d. groups stay i.i.d. where no grid axis is normalised, a
        # normalised one leaves its entries exchangeable within the group; an exchangeable input is not derived. A
        # varying gain is excluded by `measurable`'s one varying slot
        if couples_slots(op) or level != IID:
            return None
        return EXCHANGEABLE if any(op.inputs[0].dims[a] in op.attrs["over"].extents for a in axes) else IID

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
        from ..step_constants import GradientLaw, StepRule, Stat, dense_columns, scaled
        refuse_unknown_gain(op)
        kind = op.attrs.get("norm_kind", "rms")
        if kind == "l2":
            raise DerivationError(f"first-step coefficients of {op.output.name}: an L2 norm")
        if why := _not_feature_statistics(op):
            raise DerivationError(why)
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
        # y includes epsilon attenuation.  The input Jacobian needs the gains,
        # not that attenuation a second time.
        gain = fixed_gain * mapped_gain
        # RMSNorm removes r(2-r)/n of an uncorrelated gradient's energy (claim `rms_norm_backward_lower_init`, under
        # step_constants' gradient independence; a gradient built from W y can remove Theta(1), `radial_share_bound`),
        # LayerNorm also the constant direction: (1 + r(2-r))/n (claim `layer_norm_backward_lower_init`).
        # r = ms/(ms+eps) and 1/sqrt(ms+eps) take the expected (centred) ms: a concentration step, O(1/sqrt n) at
        # fixed width.

        def backward(g):
            removed = (1 + r * (2 - r)) / n if kind == "layer" else r * (2 - r) / n
            return (scaled(g, abs(gain) / math.sqrt(ms + eps) * math.sqrt(1 - removed)),)

        def gradient(g):
            rows = ctx.numel(op.param.shape)
            uses = sc.uses(op, x) * ctx.numel(op.output.dims) / rows
            xhat = Stat(math.sqrt(r), x.rho, kurt=x.kurt, rho_across=x.rho_across,
                        uses=x.uses, positions=x.positions)
            multiplier = ctx.multiplier(op) * fixed_gain * map_derivative
            return GradientLaw(rows, dense_columns(1, uses, xhat), multiplier, g, uses, False, xhat,
                               corr=sc.pair_correlation(xhat), coherence=sc.coherence(op, xhat, g))
        return StepRule(backward, gradient=None if op.param is None else gradient, kurt=x.kurt, inherit=True)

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

        def normalise(a):
            return _normalise(op, a, None, model.ctx)
        held = model.eps_moments.get(op.output.name)
        dims = reduction.executed(len(axes))
        if clamp:
            out = _clamped_l2(op, model, xs[0], axes, dims, name, coef, power)
        elif held is not None and lead is not None and op.attrs.get("norm_kind", "rms") != "l2":
            out = _held_eps(op, model, xs[0], axes, dims, name, held)
        elif op.attrs.get("norm_kind", "rms") == "l2" and grows:     # eps against the particles' sum, not the true one
            out = model.smooth(lambda a: normalise(a) / math.sqrt(coef), op, xs[0], axes, name,
                               shift=Fraction(-power, 2), all_orders=True)
        else:
            out = model.smooth(normalise, op, xs[0], axes, name,
                               radial=(_share(op, _eps(op, model.ctx)), dims, reduction.split(len(axes))),
                               all_orders=True)
        if op.param is not None:
            from .. import torch_ops
            def gain(a, w):
                channel = op.attrs.get("channel_axis")
                return torch_ops.gain(a, w if channel is None else torch_ops.channel_gain(w, channel, a.dim()))
            out = model.tape.bilinear(gain, out, model.param(op, layer), axes, name=name)
        return out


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
