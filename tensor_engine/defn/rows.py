"""Whole-row levels and quadratic statistics. A projection's row and its measured divisor
come from the same reduction, even when the numerator is a write or an appended stack."""
from .. import measurable, provenance
from ..errors import UnsupportedMeasurementError
from ..exponents import Mono, mono_min
from ..graph import Reduction, total_size
from ..primitives.base import UNIT, derived_factor, unknown_value
from . import contractions, fold, laws, movement, pointwise, queries, term as t


def multiple(y, op, over):
    """Preserve each row up to one nonzero scalar, not up to a diagonal gain."""
    if r := laws.radial(y):
        return (r.finite_floor(op) and not r.centred and not r.square.axes and r.square.groups == 1 and r.dims == over
                and r.known_gain(op) and all(g.value != 0 for g in r.gains if isinstance(g, t.Const)))
    match y:
        case t.Co(fn="mul", args=(t.Input(), t.Fac())):
            from ..primitives.scale import known_scale
            return known_scale(op)
    return False


def level(y, op, over, rows):
    if multiple(y, op, over):
        return rows.of(op.inputs[0], over)
    if matrix := laws.projected(op, y):
        facts = rows.facts
        if not measurable.independent_of_weight(facts, op) or any(
                op.param.name not in facts.sliced_along(op.output, k, spread=True)
                for k in range(len(op.output.dims) - len(over), len(op.output.dims))):
            return None
        if matrix.lookup:
            embedding = op.attrs.get("embedding")
            read = None if embedding is not None and embedding.get("padding_idx") is not None else measurable.EVERY
        else:
            read = rows.of(op.inputs[0], matrix.fan)
        concentrates = measurable.EVERY if provenance.count_grows(total_size(over)) else measurable.SOME
        return measurable.weakest(read, concentrates)
    d = rows.d
    if isinstance(y, t.Fold):
        y = pointwise.implicit(y)
    match y:
        case t.Co(fn="add") if args := pointwise.binary_inputs(y):
            xs = [op.inputs[a.index] for a in args]
            return rows.summed([(x, d.forward[x.name]) for x in xs], over)
        case t.Fold(stream=t.Input() as stream):
            x = op.inputs[stream.index]
            if y.step is stream and not provenance.count_grows(y.count):
                from ..primitives.stream import stream_updates
                updates = [o.output for o in stream_updates(op.output, d.graph)]
                return rows.kept(op.output, over, rows.of(x, over), updates)
            if (write := fold.write(y)) and isinstance(write[0], t.Input):
                b = op.inputs[write[0].index]
                if write[1] is None:
                    return rows.summed([(x, d.forward[x.name]), (b, d.forward[b.name] + derived_factor(op, d))], over)
                if over == op.output.dims and unknown_value(op) is None:
                    return measurable.weakest(measurable.jointly(rows.of(x, over), rows.of(b, over)),
                                              rows.fresh(b, [x], over))
    if movement.view(op, y) and not op.attrs and over == op.output.dims:
        return rows.of(op.inputs[0], op.inputs[0].dims)
    return None


def floor(y):
    r = laws.statistic(y.step) if isinstance(y, t.Fold) else laws.radial(y)
    return r.extents if r else None


def _divisor(y):
    """Follow a write or the logits of an average to the square that normalises it."""
    if isinstance(y, t.Fold):
        if (write := fold.write(pointwise.implicit(y))) and write[1] is not None and isinstance(write[0], t.Input):
            return laws.statistic(y.step)
        return None
    if isinstance(y, t.Ein) and contractions.mixture_axis(y):
        weights, values = y.args
        parts = contractions.normalized(weights)
        if parts and isinstance(parts[0], t.Ein):
            for key in parts[0].args:
                if (r := laws.statistic(key)) and r.source is values:
                    return r
        return None
    return laws.radial(y)


def epsilon(y, op, ins, bases, floored):
    r = _divisor(y)
    if r is None:
        return None
    if isinstance(y, t.Fold):
        # A sum must clear the floor even at the componentwise lower scale of its endpoints.
        axes = set().union(*(s.axes for s in ins))
        least = Mono.from_dict({a: min(s.get(a) for s in ins) for a in axes})
    elif isinstance(y, t.Ein):
        least = mono_min([ins[x.index] for x in t.walk(r.source) if isinstance(x, t.Input)])
    else:
        # An invalid literal has no rational floor witness, but the diagnostic must see it without a bound.
        if not r.finite_floor(op):
            return queries.eps_moment(r, op, ins, [None] * len(ins))
        return queries.eps_moment(r, op, ins, bases) if floored(op) else None
    return least * 2, r.against(op), UNIT


def measure(y, op, xs, w, ctx):
    r = _divisor(y)
    if r is None:
        return None
    from ..torch_ops import interpolated, per_group
    if isinstance(y, t.Fold):
        if w is None:
            raise UnsupportedMeasurementError(
                f"{op.output.name}: its renormalised sum reads its step, which the executor does not read")
        step = pointwise.implicit(y)
        branch, _ = fold.write(step)
        x = interpolated(xs[step.stream.index].double(), xs[branch.index].double(), w.double(), ctx.factor(op))
    elif isinstance(r.source, t.Input):
        x = xs[r.source.index].double()
    else:
        from .run import interpret
        x = interpret(t.Defn(r.source), op, [v.double() for v in xs], w, ctx)
    reduction = Reduction(r.extents, r.square.axes or None, r.square.groups)

    def per(v, reduce):
        return per_group(v, reduction.executed(v.dim()), reduction.split(v.dim()), reduce)

    rounding = 0.0
    if r.centred:
        import torch
        size = per(x.abs(), lambda g, axes: g.amax(axes, keepdim=True))
        unit = torch.finfo(xs[r.source.index].dtype).eps / 2
        rounding = (x.numel() // size.numel() * unit * size) ** 2
        x = x - per(x, lambda g, axes: g.mean(axes, keepdim=True).expand_as(g))
    moment = per(x.pow(2), lambda g, axes: (g.sum if r.summed else g.mean)(axes, keepdim=True))
    return moment, r.against(op), rounding
