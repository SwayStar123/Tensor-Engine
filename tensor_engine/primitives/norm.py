"""norm: RMSNorm / LayerNorm / unit-L2 norm over ``over`` (``norm_kind``, a `Reduction`), optionally times a learned
gain."""
from __future__ import annotations

import math
from fractions import Fraction
from typing import Literal, get_args

from .. import lineage, provenance, rulelang, rules
from ..assumptions import (BOUNDED_CENTRED_SHARE, BOUNDED_RADIAL_SHARE, FIXED_NORM_GROUP_ENTRIES,
                           LAYER_NORM_UNCORRELATED, NORM_EPS_DOMINANCE, NORM_EPS_DOMINANCE_BEYOND_SAMPLE,
                           SHARED_BATCH_MEAN, Coherence)
from ..capture import Law
from ..claims import CENTRED_MEAN_SQUARE
from ..errors import LimitRefusal
from ..exponents import ONE, Mono, mono_max
from ..graph import Count, Dim, Graph, Reduction, Tensor, count_value
from ..lipschitz import UNIT_BOUND, OpBound, const, extent, feature_axes, no_rule, normaliser, trailing
from ..overlap import Carry, Role
from ..rulelang import (COPIES, DX, G, NOTHING, ONE_, UPDATE, Absent, Cat, Flag, If, Input, Let, Need, Ref, Saturate,
                        Str, Sub, Sum, Term, Var, broadcast_pick, claim, str_eq)
from ..rulelang import semantics
from .base import (ANY, FEATURES, PARAM, POSITION_WISE, SCALE, Accumulation, Dependence, OwnGains, PositionMap,
                   Primitive, per_entry_support, Sums, backward_sum, constant_start, gradient_formed, mapped_parameter,
                   passes, refuse_unknown_gain, rescaled, unknown_value, weight_gradient, param_axes, same_axes,
                   suffix_axes)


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
        param_activation=broadcast_pick(claim("GAIN_PARAM_GRADIENT", copies=COPIES,
                                              x=L2_SHIFT, mean=ONE_, noise=ONE_)))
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

    def stated(self, op, assumptions=None):
        centred = op.attrs.get("norm_kind", "rms") == "layer"     # its backward also annihilates the constant exactly
        return (tuple(a for a in super().stated(op, assumptions) if not centred or a is not BOUNDED_RADIAL_SHARE)
                + (NORM_EPS_DOMINANCE_BEYOND_SAMPLE,)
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
        # centring removes a shift constant along the normalised features
        centred = {FEATURES} if op.attrs.get("norm_kind", "rms") == "layer" else set()
        scale = set() if couples_slots(op) else {SCALE}
        # centring one entry leaves 0 whatever it is
        single = _centred_single(op)
        return [passes(out) | centred | scale | ({ANY} if single else set())] + [passes(out)] * (op.param is not None)

    def parameter_multiplied_inputs(self, op):
        return (0,) if op.param is not None else ()      # the learned weight multiplies the normalised output

    def rescaling(self, op):
        # degree 0 in x (exactly without eps, else while the normalising moment dominates it); its gain scales it
        return rescaled(op, {0: 0, PARAM: 1}, stated={0: (NORM_EPS_DOMINANCE, NORM_EPS_DOMINANCE_BEYOND_SAMPLE)}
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

    def predict(self, op, xs, ctx):
        kind = op.attrs.get("norm_kind", "rms")
        if kind != "l2" and (why := _not_feature_statistics(op)):
            raise NotImplementedError(why)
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
            raise NotImplementedError(f"first-step coefficients of {op.output.name}: an L2 norm")
        if why := _not_feature_statistics(op):
            raise NotImplementedError(why)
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
        # RMSNorm removes r(2-r)/n of an uncorrelated gradient's energy (claim `rms_norm_backward_lower_init`),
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
        if why := _not_feature_statistics(op):
            raise LimitRefusal(why)
        over, clamp = op.attrs["over"].extents, op.attrs.get("clamp", False)
        grows = [d for d in over if model.layout.grows(d)]
        coef, power = model.layout.sum_factor(grows)
        # the norm grows like r^(lead + power/2) past the fixed eps: the clamp never binds (eps = 0). Dominant term
        # only: a row whose leading coefficient vanishes (structurally zero, masked) could still clamp.
        lead = xs[0].value.lead
        if clamp and (lead is None or lead + Fraction(power, 2) <= 0):
            raise LimitRefusal(f"{name}: the TP limit of a clamped l2 norm whose clamp may bind (the norm is "
                               "Theta(1) or smaller: not smooth at its threshold)")

        def normalise(a):
            return _normalise(op, a, None, model.ctx, 0.0 if clamp else None)
        held = model.eps_moments.get(op.output.name)
        dims = tuple(range(len(axes) - len(over), len(axes)))
        if held is not None and lead is not None and op.attrs.get("norm_kind", "rms") != "l2":
            out = _held_eps(op, model, xs[0], axes, dims, name, held)
        elif op.attrs.get("norm_kind", "rms") == "l2" and grows:     # eps against the particles' sum, not the true one
            out = model.smooth(lambda a: normalise(a) / math.sqrt(coef), op, xs[0], axes, name,
                               shift=Fraction(-power, 2))
        else:       # its exact input gradient (`Tape.smooth`'s radial; none for a clamp, which needs lead > 0)
            out = model.smooth(normalise, op, xs[0], axes, name,
                               radial=None if clamp else (_share(op, _eps(op, model.ctx)), dims))
        if op.param is not None:
            from .. import torch_ops
            out = model.tape.bilinear(torch_ops.gain, out, model.param(op, layer), axes, name=name)
        return out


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
                             radial=(_share(op, eps), dims))


def _share(op, eps: float):
    """`radial_share` as a map of x; None at eps = 0, where it is identically zero."""
    return None if eps == 0 else lambda a: radial_share(op, a, eps)


def radial_share(op, x, eps):
    """share = eps / (ms + eps), kept over the normalised dims: x . J^T g = share f(x) . g (J x = share f(x))."""
    dims = tuple(range(x.dim() - len(op.attrs["over"].extents), x.dim()))
    kind = op.attrs.get("norm_kind", "rms")
    if kind == "layer":
        x = x - x.mean(dims, keepdim=True)
    ms = x.pow(2).sum(dims, keepdim=True) if kind == "l2" else x.pow(2).mean(dims, keepdim=True)
    return eps / (ms + eps)


def _not_feature_statistics(op) -> str | None:
    """Why the statistic is not one over the trailing feature dims (which init prediction, first-step coefficients and
    the TP limit read), or None."""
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
