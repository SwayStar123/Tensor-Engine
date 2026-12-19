"""Positive-ray profiles, their transfers and row measurements."""
import math
from dataclasses import dataclass, replace
from fractions import Fraction
from types import SimpleNamespace
from typing import Annotated

from .. import affine_lineage, core, measurable, provenance
from ..checks import Record
from ..graph import Count, Dim, Graph, Reduction, exact_count

from ..assumptions import (BOUNDED_CENTRED_SHARE, BOUNDED_RADIAL_SHARE, LAYER_NORM_UNCORRELATED, NONZERO_NORM_ROWS,
                           POWER_FLOOR, SPHERE_DOMAIN, SPHERE_PROFILE_BOUNDS, Stated)
from ..exponents import ONE
from ..primitives.base import Primitive
from ..rulelang import (NOTHING, ONE_, UPDATE, Absent, Cat, Do, Flag, If, Input, Let, Need, Ref, Regime, Saturate,
                        Sub, Sum, Term, Var, claim)
from ..rulelang.vocabulary import FLAGS, VARS
from . import term
from .memo import fact, term_for
from .rules import Transfer, broadcast


@dataclass(frozen=True)
class Profile:
    """A row map before any gain. The reduction and both powers refer to the same group."""
    source: term.Term
    numerator: term.Term
    moment: term.Red
    power: Fraction
    floor: term.Const | None
    floored: bool
    clamp: float | None = None
    gain: term.Param | None = None
    constant: term.Const | None = None

    @property
    def centred(self):
        return self.source is not self.numerator

    @property
    def quadratic(self):
        return self.power == 2 and self.moment.how != "max"

    @property
    def comparison(self):
        """P499 §1: n exponents of a, b, B, and the common chord and tangent cap h/l²."""
        inv = Fraction(1, self.power) if self.moment.how != "max" else Fraction()
        s = inv - Fraction(1, 2)
        b, cap = min(s, 0), max(s, 0)
        return (-inv if self.moment.how == "sum" else 0), b, cap, 2 * cap - b

    @property
    def size(self):
        return sum((l.terms for l in self.moment.over), ONE)

    def accepts(self, op):
        """Bind the physical sizes used by the rule to the same groups as the term."""
        if not isinstance(self.source, term.Input) or (self.gain is None) != (op.param is None):
            return False
        from .scalar import machine_epsilon
        floor = self.floor.value if self.floor is not None else self.clamp or 0
        expected = machine_epsilon if op.attrs.get("default_eps") else op.attrs.get("eps")
        if (floor != expected or (self.clamp is not None) != bool(op.attrs.get("clamp"))
                or (None if self.constant is None else self.constant.value) != op.attrs.get("constant_gain")):
            return False
        reduction = op.attrs.get("over")
        if reduction is None or statistic(self.moment) != reduction or self.moment.groups != reduction.groups:
            return False
        # A packed position run can stand for several executed axes.
        first, rank = {}, 0
        for label in self.source.labels:
            first[label] = rank
            rank += label.width or 1
        axes = tuple(i for l in self.moment.over for i in range(first[l], first[l] + (l.width or 1)))
        return axes == reduction.executed(rank) and self.size == reduction.size


def _degree(out):
    """The wire reads only the arity for this one-port, movement-free region."""
    result = core.degrees(SimpleNamespace(inputs=(None,)), term.Defn(out))
    if result is not None:
        return result.inputs[0]


@fact
def _magnitude(t, u):
    """The only allowed entry maps generate absolute powers. Read the exponent from the core."""
    if isinstance(t, term.Co) and t.fn in ("abs", "sq") and len(t.args) == 1:
        return t.args[0] is u or _magnitude(t.args[0], u)
    return False


def _centre(u, moment):
    if isinstance(u, term.Co) and u.fn == "sub" and len(u.args) == 2:
        x, projection = u.args
        if (isinstance(projection, term.Red) and projection.how == "mean" and projection.arg is x
                and projection.over == moment.over and projection.groups == moment.groups):
            return x
    return u


@fact
def _statistic_base(t):
    if isinstance(t, term.Co) and t.fn in ("sqrt", "sqrt0", "rsqrt", "reciprocal") and len(t.args) == 1:
        return _statistic_base(t.args[0])
    return t


def _gauge(out, u, r):
    """A single joint reduction; unary scalar functions preserve its group labels."""
    from .correspondence import _local
    clamp = floor = None
    if isinstance(r, term.Co) and r.fn == "clamp" and len(r.args) == 1:
        clamp = r.attr
        root, = r.args
        if (clamp is None or out.fn != "div" or not isinstance(root, term.Co)
                or root.fn not in ("sqrt", "sqrt0") or len(root.args) != 1):
            return None
        r, = root.args
    else:
        r = _statistic_base(r)
        if isinstance(r, term.Co) and r.fn == "add" and len(r.args) == 2:
            r, floor = r.args
            if not isinstance(floor, term.Const) or floor.labels or floor.like is not None:
                return None
    if (not isinstance(r, term.Red) or not r.over or r.how not in ("sum", "mean", "max")
            or r.first is not None or r.arg is u or r.arg.labels != u.labels):
        return None
    # Grouped reductions repeat along the split axis, but only within one group.
    if r.labels != term.red(r.how, r.over, r.arg, groups=r.groups).labels:
        return None
    if not _magnitude(r.arg, u):
        return None
    source = _centre(u, r)
    ports = {source: term.Input(source.labels, 0)}
    p = _degree(_local(r, ports))
    if not isinstance(p, Fraction):
        return None
    if clamp is not None:
        # A hard maximum is not an additive floor. Check its two restrictions separately.
        if p != 2 or r.how != "sum":
            return None
        high = _local(term.co("div", u, root), ports)
        low = _local(term.co("div", u, term.Const((), clamp)), ports)
        if _degree(high) != 0 or _degree(low) != 1:
            return None
        return Profile(source, u, r, p, floor, False, clamp)
    degree = _degree(_local(out, ports))
    floored = isinstance(degree, core.FloorDegree)
    if floored:
        if floor is None or degree.signal.degree != 0 or degree.dominant.degree != 1:
            return None
    elif degree != 0:
        return None
    return Profile(source, u, r, p, floor, floored)


@fact
def profile(out):
    """Propose a scalar gauge; the local degree and labelled correspondence license the cut."""
    if not isinstance(out, term.Co) or out.fn not in ("mul", "div") or len(out.args) != 2:
        return None
    a, b = out.args
    if out.labels != a.labels:
        return None
    product = out.fn == "mul"
    if product and isinstance(b, (term.Param, term.Const)):
        inner = profile(a)
        if inner is None:
            return None
        if isinstance(b, term.Param) and inner.gain is None:
            return replace(inner, gain=b)
        if isinstance(b, term.Const) and not b.labels and inner.constant is None:
            return replace(inner, constant=b)
        return None
    return _gauge(out, a, b)


@fact
def parts(out):
    """Quadratic data for moment and measurement consumers, never a power-mean approximation."""
    p = profile(out)
    if not p or not p.quadratic:
        return None
    kind = "layer" if p.centred else "l2" if p.moment.how == "sum" else "rms"
    return p.source, kind, p.moment, p.gain, p.constant, p.floor or p.clamp or 0., p.floor is None


def _bound(op):
    from ..primitives import of
    from .program import require
    out = term_for(of(op), op).out
    p = profile(out)
    detail = "" if core.available() else f" ({core.UNAVAILABLE.name})"
    require(p is not None, out, f"a verified normaliser degree and sphere profile{detail}")
    return p


def _scale(env):
    p = _bound(env.op)
    return p.size * p.comparison[0]


def _speed(env):
    p = _bound(env.op)
    return p.size * p.comparison[3]


# Local readings of the same term that supplied the transfer (including during an axis sweep).
VARS["profile_scale"] = _scale
VARS["profile_speed"] = _speed
FLAGS["orthogonal_profile"] = lambda env: _bound(env.op).quadratic
FLAGS["sum_statistic"] = lambda env: _bound(env.op).moment.how == "sum"
FLAGS["projected_input"] = lambda env: _bound(env.op).centred
FLAGS["power_floor"] = lambda env: _bound(env.op).floored


HAS_GAIN, ZERO_GAIN, FLOOR_BOUND = Flag("has_param"), Flag("zero_gain"), Flag("floor_bound")
GAIN = If(HAS_GAIN, Need(Var("sigma"), "the norm gain's sigma"), ONE_)
ORTHOGONAL = Flag("orthogonal_profile")
SUMMED = Flag("sum_statistic")
PROJECTED = Flag("projected_input")
L2_SHIFT = If(SUMMED, Term(claim("L2_NORM_OUTPUT", gain=ONE_, size=Var("over_size")), 0, 1), ONE_)
SHIFT = If(ORTHOGONAL, L2_SHIFT, Var("profile_scale"))
LENGTH = Sub(ONE_, SHIFT)
ROOT = Sum(Input(0), LENGTH)
OUTPUT = If(ORTHOGONAL, Sum(Term(claim("RMS_NORM_OUTPUT", gain=GAIN), 0, 1), L2_SHIFT),
            claim("SPHERE_VALUE", a=Sum(GAIN, SHIFT)))
ROW_SCALES = Stated(
    "power statistic row scales",
    "Each tested group has projected RMS comparable to the input RMS. Its absolute power mean "
    "(or maximum) on unit directions is bounded above and away from zero. The high-branch "
    "statistic is at least a constant times its floor. Gradient and change estimates use the "
    "full-sphere upper gains, not a lower bound at those orders; no cotangent share is inferred.")


def through_floor(nominal):
    """The input-dependent part of the denominator is absent on the low branch."""
    return If(FLOOR_BOUND, Sum(nominal, ROOT), nominal)


def _stated(self, op, assumptions=None):
    stated = Primitive.own_stated(self, op, assumptions) + (NONZERO_NORM_ROWS,)
    p = _bound(op)
    if p.quadratic and not p.centred:
        return stated
    stated = tuple(a for a in stated if a is not BOUNDED_RADIAL_SHARE)
    if p.quadratic:
        return stated + (LAYER_NORM_UNCORRELATED, BOUNDED_CENTRED_SHARE)
    # A growing tangent cap has no matching lower from a surviving share alone.
    return stated + (SPHERE_DOMAIN, SPHERE_PROFILE_BOUNDS, ROW_SCALES) + ((POWER_FLOOR,) if p.floored else ())


def normalise(x):
    """The chord and tangent bounds are upper estimates, not gradient survival tests."""
    floor = claim("FLOORED_STATISTIC", reference=OUTPUT, rate=GAIN, x=x.value)
    exact = If(FLOOR_BOUND, Term(floor, 1, 2), Term(floor, 0, 2))
    # The quadratic corollaries retain the exact floor and share readings used by positivity.
    value = Do(Regime(x.value.index, "input", False, LENGTH, divisor=True),
               If(ORTHOGONAL, through_floor(OUTPUT), If(Flag("power_floor"), exact, OUTPUT)))
    chord = Sum(Var("profile_speed"), Sub(x.change, x.value))
    bounds = claim("SPHERE_CHANGE", a=Ref("gain"), chord=chord)
    moved = through_floor(If(ORTHOGONAL, Sub(Sum(Ref("gain"), x.change), x.value), Term(bounds, 1, 2)))
    cap = If(ORTHOGONAL, Ref("gain"), Term(bounds, 0, 2))
    relative = If(Absent(x.change), NOTHING, Saturate(moved, cap))
    change = If(ZERO_GAIN, NOTHING, Let("gain", OUTPUT, Cat(relative, through_floor(UPDATE))))

    def pull(g):
        a = Sum(GAIN, SHIFT)
        grad = If(PROJECTED, claim("CENTRED_SPHERE", a=a, g=g, centred=x.value),
                  claim("SPHERE_BACKWARD", a=a, g=g, x=x.value, inputs=ONE_, outputs=ONE_))
        args = dict(g=g, gain=GAIN, x=x.value)
        projection = If(SUMMED, claim("L2_NORM_BACKWARD", size=Var("over_size"), **args),
                        If(PROJECTED, claim("LAYER_NORM_BACKWARD", **args), claim("RMS_NORM_BACKWARD", **args)))
        return x.pull(through_floor(If(ORTHOGONAL, projection, Sum(grad, Var("profile_speed")))))
    return Transfer(value, change, pull, (BOUNDED_RADIAL_SHARE,), broadcast(through_floor(SHIFT)), _stated)


@fact
def sites(out):
    return tuple(t for t in term.walk(out, bodies=False)
                 if (p := profile(t)) and p.quadratic and p.gain is None and p.constant is None)


@fact
def projected(out):
    """Output projection, as distinct from a projection inside a logit."""
    from .laws import radial
    return radial(out.step if isinstance(out, term.Fold) else out, term.Term)


@fact
def row_statistic(out):
    """The one statistic to validate, even below a contraction."""
    from .laws import radial
    found = sites(out)
    return radial(found[0], term.Term) if len(found) == 1 else None


@fact
def interpolation(out):
    from .fold import residual_ports
    if isinstance(out, term.Fold) and (pair := residual_ports(out)) and pair[1] is not None:
        return projected(out)


def feature_suffix(r):
    return None not in r.dims and r.source.labels[-len(r.dims):] == r.square.over


def trailing(r):
    if r.square.groups == 1 and feature_suffix(r):
        return r.dims


def multiple(op, out, over):
    from .. import core as verified
    from .scalar import _list, _number, program
    if not verified.available():
        return False
    nodes, wire, labels = program(op, term.Defn(out))
    suffix = out.labels[-len(over):] if over else ()
    axes = [labels[a] for a in suffix] if tuple(a.dim for a in suffix) == over else []
    factors = _list(int(isinstance(n, term.Fac)) for n in nodes)
    base = _number(op.attrs.get("base_factor", 1))
    return verified.ask(f"scalar.direction {wire} {_list(axes)} {factors} {base}") == "1"


def measure(r, op, xs, w, ctx):
    """Evaluate the numerator in float64, keeping one entry per group rather than broadcasting the statistic."""
    import torch
    from types import SimpleNamespace
    from ..errors import UnsupportedMeasurementError
    from ..torch_ops import per_group
    from .run import node_value

    if w is None and any(isinstance(n, term.Param) for n in term.walk(r.source)):
        raise UnsupportedMeasurementError(f"{op.output.name}: its renormalised sum reads its step, which the "
                                          "executor does not read")
    if isinstance(r.source, term.Input):
        x = xs[r.source.index].double()
    else:
        double = SimpleNamespace(dtype=torch.float64, factor=lambda op: ctx.factor(op))
        weight = None if w is None else w.double()
        x = node_value(r.source, r.source, op, [a.double() for a in xs], weight, double)
    axes, split = grouping(r, x)
    floor = 0.0
    if r.centred:
        # Centring n entries in the recorded dtype errs by at most n u max|x| per entry.
        size = per_group(x.abs(), axes, split, lambda g, ds: g.amax(ds, keepdim=True))
        floor = (x.numel() // size.numel() * torch.finfo(xs[r.source.index].dtype).eps / 2 * size) ** 2

    def reduce(g, ds):
        if r.centred:
            g = g - g.mean(ds, keepdim=True)
        return (torch.sum if r.summed else torch.mean)(g.square(), ds, keepdim=True)

    return per_group(x, axes, split, reduce), r.against(op), floor


def grouping(r, x):
    from .run import _axes_over, _flat, _spread
    # Recorded module values may omit positions that GraphModel materialises. A feature suffix is rank-free.
    labels = r.source.labels
    if feature_suffix(r):
        axes = tuple(range(x.ndim - len(r.dims), x.ndim))
        return axes, None if r.square.groups == 1 else (axes[0], r.square.groups)
    value = _spread(x, labels)
    axes = _axes_over(value, r.square.over)
    if r.square.groups == 1:
        return axes, None
    feature = next(l for l in r.square.over if l.sort == term.FEATURE)
    return axes, (_flat(value).index(feature), r.square.groups)


def tangential(r, use):
    import torch
    from ..torch_ops import per_group
    if r is None or r.centred:
        return None
    x = use.inputs[r.source.index].double()
    axes, split = grouping(r, x)

    def total(t):
        return per_group(t, axes, split, lambda g, ds: g.sum(ds, keepdim=True).expand_as(g))

    with torch.no_grad():
        # At ones, execution returns the applied gain times a scalar per group, which cancels.
        u = use.run([torch.ones_like(use.inputs[r.source.index])]).double() * use.grad.double()
    norm_u, norm_x = total(u * u), total(x * x)
    fraction = (total((u - total(u * x) / norm_x * x) ** 2) / norm_u).sqrt()
    fraction = torch.where(norm_x > 0, fraction, 1.0)
    return torch.where(norm_u > 0, fraction, torch.nan), int(total(torch.ones_like(x)).flatten()[0])


def statistic(square):
    """A position label can bundle several executed counts, recorded on the reduction."""
    if square.statistic is not None:
        return square.statistic
    if all(l.dim is not None for l in square.over):
        return Reduction(tuple(l.dim for l in square.over), groups=square.groups)
    return None


def fixed_entries(over, graph=None, undeclared: int | None = None) -> int | None:
    """Entries per statistic when every reduced extent is structurally fixed and known; ``undeclared``: the size read
    for a fixed dimension without a declared extent (None: unknown, the result None)."""
    if any(e.scale != ONE for e in over.extents if isinstance(e, Count)):
        return None

    positions = graph.counts.position_extents if graph is not None else None
    entries = [exact_count(e if isinstance(e, Dim) else e.expr, positions=positions, undeclared=undeclared)
               for e in over.extents]
    return None if None in entries else math.prod(entries) // over.groups


def copy_statistic_axes(x, over):
    """Logical feature axes of a feature-only statistic, checked against its executed layout when known."""
    layout = x.physical_layout
    if layout is None or any(not isinstance(e, Dim) or x.dims.count(e) != 1 for e in over.extents):
        return frozenset()
    axes = over.executed(len(layout))
    if len(axes) != len(over.extents) or any(
            axis < 0 or axis >= len(layout) or layout[axis] != dim for axis, dim in zip(axes, over.extents)):
        return frozenset()
    return frozenset(x.dims.index(e) for e in over.extents)


def _copied_at_executed_depth(op, source, graph, recurrence, axes) -> bool:
    """Use only guaranteed block reads from the finite prefix and cycle."""
    from .. import roles
    from ..primitives import of
    x = source.name

    def copied(state):
        zeros, copies = state
        return not zeros[x] and axes <= copies[x]

    ancestors = Graph.upstream_ops([source])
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


def centred_share_failure(op, d, projection) -> Annotated[tuple[str, str | None] | None, Record]:
    """Centring removes a leading uniform term and contracts the remainder's upper RMS."""
    source, kind, square, *_ = projection
    if kind != "layer":
        return None
    x = op.inputs[source.index]
    rows = measurable.rows(d)
    with provenance.scoped(rows.init):
        terms = affine_lineage.terms(x, lambda t: rows.zeros[t.name])
    for constant in (t for t in terms if t.source is None):
        rest = terms.keys() - {constant}
        why = f"{x.name}: centring removes its nonzero constant at init"
        if not rest:
            return why, None
        if ray := affine_lineage.smaller_ray(rest, d.forward, constant.power):
            return why + " and leaves only a smaller RMS", ray
    axes = copy_statistic_axes(x, square.statistic) if square.statistic is not None else ()
    if axes and rows.exact(x):
        from ..onset import copies_at_init
        zero = frozenset(p for p, scales in d.scales.items() if scales.sigma is None)
        # Each depth entry describes the whole tensor, not a feature/position subregion.
        if _copied_at_executed_depth(op, x, d.graph, copies_at_init(d.graph, zero), axes):
            return f"{x.name}: every entry in each statistic is an exact copy at an executed read at init", None
    return None


def backward_entries(projection, graph) -> bool:
    """Room for a tangential gradient: three entries when centred, two otherwise (or a growing statistic). A fixed group
    of undeclared extent is read as having them, a stated premise (`assumptions.FIXED_NORM_GROUP_ENTRIES`)."""
    _, kind, square, *_ = projection
    over = statistic(square)
    if over is None:
        return False
    from . import evidence
    entries = fixed_entries(over, graph)
    assumed = entries is None and undeclared_fixed_extent(square, graph)
    return evidence.proves("room", evidence.powers(over.size), entries or 0, int(kind == "layer"), int(assumed))


def undeclared_fixed_extent(square, graph) -> bool:
    """Whether the statistic is over a fixed group whose only unknown is a dimension without a declared extent."""
    over = statistic(square)
    return (over is not None and fixed_entries(over, graph) is None
            and fixed_entries(over, graph, undeclared=1) is not None)
