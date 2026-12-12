"""Operands of coordinatewise maps in the input's executed layout."""
from ..graph import parameter_axes
from . import term


def inputs(op) -> tuple[term.Input, ...]:
    x = op.inputs[0]
    labels = term.laid_out(x, term.features(x.dims))
    if x.physical_layout is None and op.attrs.get("channel_axis") == 1:
        labels = (term.B, *term.features(x.dims), term.P)
    return tuple(term.Input(labels, i) for i in range(len(op.inputs)))


def weight(op) -> term.Param:
    """A learned multiplier or shift along the input axes it indexes, matching repeated dims from the right."""
    x = op.inputs[0]
    labels = term.features(x.dims)
    axes = parameter_axes(x.dims, op.param.out_dims, op.output.name)
    return term.Param(tuple(labels[k] for k in axes), tuple(("out_dims", j) for j in range(len(axes))))


def same_coordinates(out: term.Term, *, layout=False) -> bool:
    """Every input occurs in the output layout, combined only coordinatewise. A statistic can mix entries
    without changing the layout; a constant can borrow just the shape."""
    live = set()
    for t in term.walk(out):
        if isinstance(t, term.Input):
            if t.labels != out.labels:
                return False
        elif any(a in live for a in t.operands):
            if not isinstance(t, (term.Co, term.Stop, term.Fold)) and not (layout and isinstance(t, term.Red)):
                return False
        else:
            continue
        live.add(t)
    return out in live or layout and isinstance(out, term.Const) and out.like is not None


def keeps_entries(out: term.Term) -> bool:
    """One input in place up to fixed multipliers, divisors and offsets."""
    while isinstance(out, (term.Stop, term.Fold, term.Co)):
        if isinstance(out, term.Co):
            if out.fn not in ("add", "mul", "div", "sub") or len(out.args) != 2:
                return False
            if any(not isinstance(t, (term.Const, term.Fac, term.Buf, term.Co)) for t in term.walk(out.args[1])):
                return False
        if out.labels != out.operands[0].labels:
            return False
        out = out.operands[0]
    return isinstance(out, term.Input)
