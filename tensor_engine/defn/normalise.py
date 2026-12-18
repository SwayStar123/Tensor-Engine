"""A ratio to the root of the numerator's own quadratic statistic.

The numerator reappears in the derivative: the input VJP subtracts the radial component and, for
centring, the constant. Treating the two factors as independent would lose the projection.
"""
import math
from typing import Annotated

from .. import affine_lineage, measurable, provenance
from ..checks import Record
from ..graph import Count, Dim, Graph, Reduction, exact_count

from .memo import fact
from ..assumptions import BOUNDED_CENTRED_SHARE, BOUNDED_RADIAL_SHARE, LAYER_NORM_UNCORRELATED
from ..exponents import ONE
from ..primitives.base import Primitive
from ..rulelang import (NOTHING, ONE_, UPDATE, Absent, Cat, Do, Flag, If, Input, Let, Need, Ref, Regime, Saturate,
                        Str, Sub, Sum, Term, Var, claim, str_eq)
from . import contractions, term
from .rules import Transfer, broadcast
from .structure import core


@fact
def parts(t):
    """Cut the projection at its numerator, not at the leaves of the surrounding program."""
    constant = gain = None
    match t:
        case term.Co(fn="mul", args=(y, term.Const(labels=()) as constant)):
            t = y
    match t:
        case term.Co(fn="mul", args=(y, term.Param() as weight)) if set(weight.labels) <= set(y.labels):
            gain, t = weight, y
    found = core(t)
    if found is None:
        return None
    x, square, eps, clamp = found
    if square.how not in ("sum", "mean") or not clamp and eps.labels:
        return None
    kind = "l2" if square.how == "sum" else "rms"
    if kind == "rms" and (source := contractions.centred_source(square)) is not None:
        x, kind = source, "layer"
    return x, kind, square, gain, constant, eps, clamp


def matches(variant, parts_):
    return (isinstance(parts_[0], term.Input)
            and (variant is None or variant == parts_[1]))


def applies(op, parts_):
    from .scalar import machine_epsilon
    x, _, square, gain, constant, floor, clamp = parts_
    reduction = op.attrs["over"]
    first = {l: sum(m.width or 1 for m in x.labels[:k]) for k, l in enumerate(x.labels)}
    axes = tuple(a for l in square.over if l in first for a in range(first[l], first[l] + (l.width or 1)))
    return (matches(op.attrs["norm_kind"], parts_) and (gain is not None) == (op.param is not None)
            and (square.statistic is None or square.statistic == reduction) and square.groups == reduction.groups
            and axes == reduction.executed(sum(l.width or 1 for l in x.labels))
            and all(l in first for l in square.over) and sum((l.terms for l in square.over), ONE) == reduction.size
            and bool(op.attrs.get("clamp")) == clamp
            and (floor if clamp else floor.value) == (
                machine_epsilon if op.attrs.get("default_eps") else op.attrs["eps"])
            and (None if constant is None else constant.value) == op.attrs.get("constant_gain"))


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
    """On the floor branch the divisor is constant. Restore the root factor cancelled in the eps-free
    reading (RMS_NORM_OUTPUT); floor_attained states when the resulting upper bound is attained."""
    return If(FLOOR_BOUND, Sum(nominal, ROOT), nominal)


def _stated(self, op, assumptions=None):
    centred = op.attrs["norm_kind"] in CENTRED.values     # its backward also annihilates the constant exactly
    stated = Primitive.own_stated(self, op, assumptions)
    return (tuple(a for a in stated if not centred or a is not BOUNDED_RADIAL_SHARE)
            + ((LAYER_NORM_UNCORRELATED, BOUNDED_CENTRED_SHARE) if centred else ()))


def normalise(x):
    """The relative change, capped at a full rotation. A gain update uses the unit upper bound."""
    value = Do(Regime(x.value.index, "input", False, L2_LENGTH, divisor=True), through_floor(OUTPUT))
    moved = through_floor(Sub(Sum(Ref("gain"), x.change), x.value))
    relative = If(Absent(x.change), NOTHING, Saturate(moved, Ref("gain")))
    change = If(ZERO_GAIN, NOTHING, Let("gain", OUTPUT, Cat(relative, through_floor(UPDATE))))

    def pull(g):
        args = dict(g=g, gain=GAIN, x=x.value)
        grad = If(L2, claim("L2_NORM_BACKWARD", g=g, gain=GAIN, size=Var("over_size"), x=x.value),
                  If(CENTRED, claim("LAYER_NORM_BACKWARD", **args), claim("RMS_NORM_BACKWARD", **args)))
        return x.pull(through_floor(grad))
    return Transfer(value, change, pull, (BOUNDED_RADIAL_SHARE,), broadcast(through_floor(L2_SHIFT)), _stated)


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
    if over.size.powers:
        # The statistic grows on some axis and shrinks on none.
        return all(over.size.get(axis) >= 0 for axis in over.size.axes)
    entries = fixed_entries(over, graph)
    needed = 3 if kind == "layer" else 2
    return undeclared_fixed_extent(square, graph) if entries is None else entries >= needed


def undeclared_fixed_extent(square, graph) -> bool:
    """Whether the statistic is over a fixed group whose only unknown is a dimension without a declared extent."""
    over = statistic(square)
    return (over is not None and fixed_entries(over, graph) is None
            and fixed_entries(over, graph, undeclared=1) is not None)
