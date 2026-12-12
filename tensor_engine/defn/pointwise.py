"""Coordinates and fixed affine maps of individual entries."""
from ..graph import parameter_axes
from . import term


def inputs(op) -> tuple[term.Input, ...]:
    x = op.inputs[0]
    features = term.features(x.dims)
    channel = op.attrs.get("channel_axis")
    labels = term.laid_out(x, features, split=channel is not None)
    if x.physical_layout is None and channel == 1:
        labels = (term.B, *features, term.P)
    return tuple(term.Input(labels, i) for i in range(len(op.inputs)))


def weight(op) -> term.Param:
    """A learned multiplier or shift along the input axes it indexes, matching repeated dims from the right."""
    x = op.inputs[0]
    features = term.features(x.dims)
    channel = op.attrs.get("channel_axis")
    # A logical singleton position need not have an executed axis (a batch of vectors).
    if channel is not None and x.physical_layout is not None and (x.physical_layout[channel],) == op.param.out_dims:
        labels = (term.laid_out(x, features, split=True)[channel],)
    else:
        axes = parameter_axes(x.dims, op.param.out_dims, op.output.name)
        labels = tuple(features[k] for k in axes)
    return term.Param(labels, tuple(("out_dims", j) for j in range(len(labels))))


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


def keeps_entries(out: term.Term) -> bool | None:
    """One input in place up to fixed multipliers, divisors and offsets."""
    fixed, kept = set(), set()
    for t in term.walk(out):
        if isinstance(t, (term.Const, term.Fac, term.Buf)):
            fixed.add(t)
        elif isinstance(t, term.Input):
            kept.add(t)
        elif isinstance(t, (term.Fold, term.Stop)) and t.operands[0] in kept:
            kept.add(t)
        elif isinstance(t, term.Co):
            if all(a in fixed for a in t.args):
                fixed.add(t)
            elif t.fn in ("add", "sub", "mul", "div") and len(t.args) == 2:
                a, b = t.args
                if ((b in fixed and a in kept and a.labels == t.labels) or
                        (t.fn != "div" and a in fixed and b in kept and b.labels == t.labels)):
                    kept.add(t)
    if isinstance(out, term.Move):
        return None
    return out in kept
