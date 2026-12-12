"""Entry tails at init. Independence is a slice property, not a consequence of a marginal tail."""
from .. import provenance
from ..graph import total_size
from ..primitives.base import (BOUNDED, NORMALISED, SUBGAUSSIAN, Tail, bounded, derived_scale_tail,
                               heavier, independent_along, normalised_over, param_along, restricted,
                               scaled_tail, sign_symmetric_draw, subgaussian)
from . import contractions, movement, pointwise, structure, term as t
from .laws import projected, radial


def _sum(op, red, x):
    if x is None or x.law == NORMALISED:
        return None
    over = tuple(l.dim for l in red.over)
    size = total_size(over)
    kept = restricted(x, frozenset(op.output.dims) - frozenset(over))
    if not provenance.count_grows(size):
        return scaled_tail(op, kept)
    if bounded(kept) and op.factor is not None and op.factor.le(-size):
        return kept
    return Tail(SUBGAUSSIAN, kept.along) if independent_along(x, over) else None


def _slices(op, labels):
    """A broadcast along even one occurrence of a repeated dimension precludes slice independence."""
    dims = [l.dim for l in labels if l.sort == t.FEATURE]
    return param_along(op, (d for d in dims if dims.count(d) == op.output.dims.count(d)))


def _view(y, op, tail, rule):
    dims = op.inputs[0].dims
    if (movement.selects_positions(y) and dims == op.output.dims and not any(
            isinstance(n, t.Move) and isinstance(n.ix, t.Aff) for n in t.walk(y))):
        return tail
    if tail is None or not rule.keeps_entries(op):
        return None

    def local(d):
        return d in op.output.dims and rule.local_along(op, d, 0) is True

    if tail.law == NORMALISED:
        return tail if all(map(local, tail.over)) else None
    if frozenset(dims) <= tail.along and movement.keeps_positions(y):
        return Tail(tail.law, frozenset(op.output.dims))
    return restricted(tail, filter(local, tail.along))


def entry(y, op, tails, rule):
    if movement.view(op, y) and not movement.physical(op, y):
        return _view(y, op, tails[0], rule)
    if a := structure.activation(y):
        from ..primitives.act import NONPOSITIVE_RANGE, input_regime
        i = y.args[0].index
        x = tails[i]
        if (a.magnitude is not None and a.magnitude[2] is not None
                or a.on_range is not None and input_regime(y.fn, op.inputs[i]) == NONPOSITIVE_RANGE):
            return Tail(BOUNDED, frozenset() if x is None else x.along)
        return x if a.on_range is None or bounded(x) else None
    if r := radial(y):
        if r.known_gain(op) and all(l.sort == t.FEATURE for l in r.square.over):
            return Tail(NORMALISED, over=frozenset(r.dims))
        return None
    if projection := projected(op, y):
        p = op.param
        if (p.pretrained is not None or p.tied or not (p.zero_init or sign_symmetric_draw(op))
                or not normalised_over(tails[0], projection.fan)):
            return None
        return Tail(SUBGAUSSIAN, param_along(op, p.group_dims + projection.out))
    if shift := structure.shift(y):
        x, bias, _ = shift
        if op.param.pretrained is not None:
            return None
        value = tails[x.index]
        if not op.param.zero_init:
            value = heavier(op, value, Tail(SUBGAUSSIAN, _slices(op, bias.labels)))
        return scaled_tail(op, value)
    if reduction := contractions.scaled_sum(y):
        red = reduction[0]
        if red.how == "sum" and all(l.sort == t.FEATURE for l in red.over):
            return _sum(op, red, tails[red.arg.index])
    match y:
        case t.Co(fn="mul", args=(t.Input() as x, t.Param() as weight)):
            if op.param.pretrained is not None or op.param.init_law == "rescaled":
                return None
            if sign_symmetric_draw(op):
                return Tail(SUBGAUSSIAN, _slices(op, weight.labels)) if bounded(tails[x.index]) else None
            return derived_scale_tail(tails[x.index])
        case t.Co() if args := pointwise.binary_inputs(y):
            xs = [tails[a.index] for a in args]
            if y.fn == "mul" and all(map(subgaussian, xs)):
                return None
            return scaled_tail(op, heavier(op, *xs))
        case t.Red(how="sum" | "prod", over=(axis,), arg=t.Co(fn="where", args=(
                t.Pred(pred=("<=", source, _)), t.Input() as x, t.Const()))) if source == axis:
            tail = tails[x.index]
            if tail is None or tail.law == NORMALISED or y.how == "prod" and not bounded(tail):
                return None
            return restricted(tail, frozenset(op.output.dims) - {axis.dim})
        case t.Fold(step=t.Input() as step) if step is not y.stream:
            return tails[step.index]
    # Neither a loaded table nor a draw shared across slots is a fixed bounded coefficient.
    if "buffer" in op.attrs or any(isinstance(n, t.Draw) for n in t.walk(y)) or not rule.keeps_entries(op):
        return None
    return scaled_tail(op, heavier(op, *tails))
