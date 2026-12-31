"""A ratio to the root of the numerator's own quadratic statistic.

The numerator reappears in the derivative: the input VJP subtracts the radial component and, for
centring, the constant. Treating the two factors as independent would lose the projection.
"""
import math
from dataclasses import replace
from fractions import Fraction
from typing import Annotated

from .. import affine_lineage, measurable, provenance
from ..checks import Record
from ..graph import Count, Dim, Graph, Reduction, exact_count

from .memo import dependent, fact, term_for
from ..assumptions import (BATCH_COUPLED_STATISTICS, BOUNDED_CENTRED_SHARE, BOUNDED_RADIAL_SHARE,
                           LAYER_NORM_UNCORRELATED, NONZERO_NORM_ROWS, NORM_EPS_NEGLIGIBLE, PRODUCT_CHANGE_MOMENTS,
                           beside)
from ..exponents import ONE
from ..primitives.base import Primitive, floor_bound, spanned
from ..rulelang import (NOTHING, ONE_, UPDATE, Absent, Cat, Do, Flag, If, Input, Let, Need, Ref, Regime, Saturate,
                        Str, Sub, Sum, Term, Var, claim, str_eq)
from . import contractions, term
from .canonical import rebuild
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
    # a trainable gain's own update y dG is a product change (`positivity.NORM_OWN_UPDATE`)
    stated = (Primitive.own_stated(self, op, assumptions) + (NONZERO_NORM_ROWS,)
              + ((PRODUCT_CHANGE_MOMENTS,) if op.param is not None else ()))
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


@dependent
def divisor_term(rule, op):
    """Use one verified representation for the floor, its moment and its signal branch."""
    from ..errors import DerivationError
    from .correspondence import agrees
    from .rules import read

    definition = term_for(rule, op)
    if (definition is None or rule.rule_set is None or rule.rule_set.source is None
            or projected(definition.out) is not None
            or not any(isinstance(n, term.Red) for n in term.walk(definition.out))):
        return definition
    try:
        rule._rules(op)
    except DerivationError:
        return definition
    cell = read(definition.out, local=True, declared=rule.rule_set)
    if projected(cell.node) is not None and agrees(cell, cell.node, op):
        return term.Defn(cell.node)
    return definition


@dependent
def bound_projection(op, out):
    """Check the quadratic transfer's domain directly on an emitted or verified
    term. A literal need not fit the scalar chart budget to state a gauge premise."""
    from .correspondence import labelled
    found = parts(out)
    if found is not None and applies(op, found) and all(map(labelled, term.walk(out))):
        return projected(out)


def rescaling(rule, op):
    from .. import core as verified

    # Exact characters only. The approximate input gauge comes from the
    # quadratic law with its own premise, never from a floor factorization.
    definition = term_for(rule, op)
    bound = floor_bound(op)
    # The gauge sweep reads a gradient identity: a slot read through a detach stays pinned.
    detached = {len(op.inputs) if isinstance(n, term.Param) else n.index for s in term.walk(definition.out)
                if isinstance(s, term.Stop) for n in term.walk(s.arg) if isinstance(n, (term.Input, term.Param))}
    allowed = [s for s in [len(op.inputs)] * (op.param is not None) + ([] if bound else list(range(len(op.inputs))))
               if s not in detached]
    exact = spanned(op, verified.joint(op, definition, allowed))
    if bound:
        return exact
    # An approximate action needs the registered quadratic transfer,
    # not merely an origin, a floor flag or a pair of factorizations.
    pending = set(definition.origins).difference(exact.degrees)
    if not pending or definition.executes_as is None:
        return exact
    projection = bound_projection(op, divisor_term(rule, op).out)
    if projection is None or pending != {projection.source.index} or not rule.floored(op):
        return exact
    # Under that premise the signal branch is the one read. For an
    # untracked floor (e.g. clamp) the quadratic law supplies the degree.
    i = projection.source.index
    ds = verified.degrees(op, definition)
    slot = ds.inputs[i] if ds is not None else None
    return replace(exact, degrees={**exact.degrees, i: slot.signal.degree if isinstance(slot, verified.FloorDegree)
                                   else Fraction(0)},
                   ties=tuple(t for t in exact.ties if t != {i: 1}), stated={i: beside((NORM_EPS_NEGLIGIBLE,))})


@fact
def without_floor(definition, projection):
    """The admitted quadratic map under NORM_EPS_NEGLIGIBLE, not the executed value."""
    changed = {}
    for node in term.walk(definition.out):
        # Drop the floor edge, never the literal (which may also be a gain).
        if isinstance(node, term.Co) and node.fn == "add" and projection.square in node.args:
            changed[node] = projection.square
        elif projection.clamp and isinstance(node, term.Co) and node.fn == "clamp":
            changed[node] = replace(node, attr=0.)
        elif any(a in changed for a in term.children(node)):
            changed[node] = rebuild(node, changed)
    return term.Defn(changed.get(definition.out, definition.out))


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


def _group(square, graph):
    """A norm statistic's group, its declared entries (None: not fixed and declared) and whether its only unknown is an
    undeclared fixed extent; None without a statistic."""
    over = statistic(square)
    if over is None:
        return None
    entries = fixed_entries(over, graph)
    return over, entries, entries is None and undeclared_fixed_extent(square, graph)


def backward_entries(projection, graph) -> bool:
    """Room for a tangential gradient: three entries when centred, two otherwise (or a growing statistic). A fixed group
    of undeclared extent is read as having them, a stated premise (`assumptions.FIXED_NORM_GROUP_ENTRIES`)."""
    _, kind, square, *_ = projection
    group = _group(square, graph)
    if group is None:
        return False
    from . import evidence
    over, entries, assumed = group
    return evidence.proves("room", evidence.powers(over.size), entries or 0, int(kind == "layer"), int(assumed))


def room_fields(op, graph) -> dict[str, str]:
    """What the core's `room` reads of a norm projection's statistic (`Core/NormGroup.lean`): its entries per statistic
    (`grpn`, `_`: not fixed and declared) and whether its only unknown is an undeclared fixed extent (`grpu`)."""
    from ..primitives import of  # Import cycle: primitives -> defn.
    from .memo import term_for
    defn = term_for(of(op), op)
    projection = parts(defn.out) if defn is not None else None
    group = _group(projection[2], graph) if projection else None
    if group is None:
        return {}
    _, entries, undeclared = group
    return {"grpn": "_" if entries is None else str(entries), "grpu": "1" if undeclared else "0"}


def undeclared_fixed_extent(square, graph) -> bool:
    """Whether the statistic is over a fixed group whose only unknown is a dimension without a declared extent."""
    over = statistic(square)
    return (over is not None and fixed_entries(over, graph) is None
            and fixed_entries(over, graph, undeclared=1) is not None)
