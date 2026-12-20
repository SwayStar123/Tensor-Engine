"""A ratio to the root of the numerator's own quadratic statistic.

The numerator reappears in the derivative: the input VJP subtracts the radial component and, for
centring, the constant. Treating the two factors as independent would lose the projection.
"""
import math
from dataclasses import replace
from typing import Annotated

from .. import affine_lineage, measurable, primitives, provenance
from ..checks import Record
from ..graph import Count, Dim, Graph, Reduction, exact_count

from .memo import fact, scope, table, term_for
from ..assumptions import (BATCH_COUPLED_STATISTICS, BOUNDED_CENTRED_SHARE, BOUNDED_RADIAL_SHARE,
                           LAYER_NORM_UNCORRELATED, NONZERO_NORM_ROWS)
from ..exponents import ONE, is_mono
from ..physical_layout import factors, holds_features
from ..primitives.base import Primitive
from ..rulelang import (NOTHING, ONE_, UPDATE, Absent, Cat, Do, Flag, If, Input, Let, Need, Ref, Regime, Saturate,
                        Str, Sub, Sum, Term, Var, claim, str_eq)
from . import contractions, term
from .canonical import rebuild
from .rules import Transfer, broadcast
from .program import require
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


def _roles(layout, labels, widths):
    """Match physical axes, not equal sizes; one position run can absorb the axes left over."""
    if layout is None:
        return False
    actual = ["batch" if a == "batch" else factors(a) if holds_features(a) else None for a in layout]
    expected = []
    run = None
    for lab in labels:
        if lab.sort == term.BATCH:
            expected.append("batch")
        elif lab.sort == term.FEATURE or lab.dim is not None:
            expected.append(tuple(l.dim for l in lab.packed or (lab,)))
        elif lab.sort == term.POSITION and lab.width is None:
            if run is not None:
                return False
            run = lab, len(expected)
        else:
            expected.extend([None] * (lab.width or 1))
    if run is not None:
        width = len(actual) - len(expected)
        label, start = run
        if width < 0 or widths.setdefault(label, width) != width:
            return False
        expected[start:start] = [None] * width
    return actual == expected


def _placed_output(x, layouts):
    from .layout import result_placement

    op = x.producer
    definition = term_for(primitives.of(op), op)
    if definition is None:
        return None
    widths = {}
    for a in term.walk(definition.out):
        if isinstance(a, term.Input) and not _roles(layouts[op.inputs[a.index]], a.labels, widths):
            return None
    # A graph clone can lack the provisional placement recorded at construction.
    output = x.placement or result_placement(op, definition)
    return output if _roles(output, definition.out.labels, widths) else None


def storage_layout(source):
    """Use a recorded layout, or a chain of labelled outputs with no missing input placement.

    Default labels describe how to run an unplaced operation, not evidence for the next reduction.
    """
    with scope():
        layouts = table(storage_layout)
        pending = [(source, False)]
        while pending:
            x, done = pending.pop()
            if x in layouts:
                continue
            if x.physical_layout is not None or x.producer is None:
                layouts[x] = x.physical_layout
            elif done:
                layouts[x] = _placed_output(x, layouts)
            else:
                pending.append((x, True))
                pending.extend((y, False) for y in x.producer.inputs)
        return layouts[source]


def bound_statistic(op):
    """Bind the physical count separately from its growth. A bare scale names no singleton."""
    source, = op.inputs
    layout = storage_layout(source)
    over = op.attrs["over"]
    if layout is None:
        return None
    if over.axes is None:
        return over
    if len(layout) != over.rank:
        layout = tuple(a for a in layout if isinstance(a, (Dim, str)) or a not in (1, ONE))
    if len(layout) != over.rank:
        return None
    extents = []
    for axis, extent in zip(over.axes, over.extents):
        actual = layout[axis]
        if isinstance(extent, Count) and source.physical_layout is None:
            # A role reconstructed from labels carries no size, even for the batch.
            return None
        if isinstance(extent, Count) and actual != "batch":
            if is_mono(actual):
                if actual != extent.scale:
                    return None
                extent = Count(actual)
            elif isinstance(actual, Count):
                if actual != extent:
                    return None
            else:
                from ..counts import largest_scale, positive_count_scale
                if isinstance(actual, tuple) and actual[0] == "position":
                    return None
                n = exact_count(actual, positions=op.counts.position_extents)
                if n is not None:
                    if extent.scale != ONE or n != exact_count(extent.expr, positions=op.counts.position_extents):
                        return None
                elif actual != extent.expr or largest_scale(positive_count_scale(op.counts, actual)) != extent.scale:
                    return None
        extents.append(extent)
    return replace(over, extents=tuple(extents))


def applies(op, parts_):
    from .scalar import machine_epsilon
    x, _, square, gain, constant, floor, clamp = parts_
    reduction = bound_statistic(op)
    require(reduction is not None, square, "independently placed storage axes and counts for the statistic")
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
    stated = Primitive.own_stated(self, op, assumptions) + (NONZERO_NORM_ROWS,)
    # Graph.along remaps growth, not which examples share their statistic.
    if BATCH_COUPLED_STATISTICS not in stated and any(
            isinstance(e, Count) and e.expr == "batch" for e in op.attrs["over"].extents):
        stated += (BATCH_COUPLED_STATISTICS,)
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


@fact
def sites(out):
    return tuple(t for t in term.walk(out, bodies=False) if core(t) is not None)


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


def _values(out):
    """The row-direction query only sees values. Both root pullbacks compute the same root."""
    changed = {}
    for node in term.walk(out, auxiliary=True):
        if isinstance(node, term.Co) and node.fn == "sqrt0":
            changed[node] = replace(rebuild(node, changed), fn="sqrt")
        elif any(a in changed for a in term.children(node, auxiliary=True)):
            changed[node] = rebuild(node, changed)
    return changed.get(out, out)


def multiple(op, out, over):
    from .. import core as verified
    from .scalar import _list, _number, program
    if not verified.available():
        return False
    nodes, wire, labels = program(op, term.Defn(_values(out)))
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
    over = square.statistic
    if over is None:
        return False
    from . import evidence
    entries = fixed_entries(over, graph)
    assumed = entries is None and undeclared_fixed_extent(square, graph)
    return evidence.proves("room", evidence.powers(over.size), entries or 0, int(kind == "layer"), int(assumed))


def undeclared_fixed_extent(square, graph) -> bool:
    """Whether the statistic is over a fixed group whose only unknown is a dimension without a declared extent."""
    over = square.statistic
    return (over is not None and fixed_entries(over, graph) is None
            and fixed_entries(over, graph, undeclared=1) is not None)
