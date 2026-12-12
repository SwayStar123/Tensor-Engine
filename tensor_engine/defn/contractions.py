"""Structural facts about contractions and reductions."""
from __future__ import annotations

import math

from ..exponents import ONE
from ..graph import Dim
from . import term


def contracts(t: term.Term) -> bool:
    return isinstance(t, (term.Red, term.Rec)) or isinstance(t, term.Ein) and bool(summed(t))


def fold_sum(fold: term.Fold) -> bool:
    """A repeated write adds to the incoming state or its transport, possibly before normalising."""
    from .structure import projection
    step = fold.step
    if step is fold.stream:
        return False
    if square := projection(step):
        step = square.arg.args[0]
    return (isinstance(step, term.Co) and step.fn in ("add", "sub")
            and any(fold.stream in term.walk(a) for a in step.args))


def stream_horizon(fold: term.Fold) -> bool:
    """A stream input denotes the state at a typical layer, even at its start or after a separate map."""
    return isinstance(fold.stream, term.Input) and (
        fold.step is fold.stream or fold.stream not in term.walk(fold.step))


def tap_counts(defn: term.Defn):
    """A window contracted with a tap parameter supplies the taps claim's count."""
    from ..crossover import BaseCount
    for t in term.walk(defn.out):
        if not isinstance(t, term.Ein):
            continue
        for a in t.args:
            if isinstance(a, term.Move) and isinstance(a.ix, term.Aff):
                tap = a.ix.tap
                if (tap is not None and tap not in t.labels and isinstance(a.ix.kernel, Dim)
                        and any(isinstance(w, term.Param) and tap in w.labels for w in t.args)):
                    k = a.ix.kernel
                    yield BaseCount("taps", f"taps {k.name}", k.size, k.base_size)


def summed(t):
    """The axes bound by a reduction or contraction."""
    if isinstance(t, term.Red):
        return t.over
    return tuple(dict.fromkeys(lab for a in t.args for lab in a.labels if lab not in t.labels))


def centred_source(square):
    """The source of a squared deviation from the mean on the same groups."""
    match square.arg.args[0]:
        case term.Co(fn="sub", args=(x, term.Red(how="mean") as mean)) if (
                mean.arg is x and mean.over == square.over and mean.groups == square.groups):
            return x
    return None


def mixture_axis(out):
    """An axis contracted against weights normalised over it."""
    if isinstance(out, term.Red) and out.how in ("mean", "sum"):
        args = out.arg.args if isinstance(out.arg, term.Co) and out.arg.fn == "mul" else (out.arg,)
    elif isinstance(out, term.Ein):
        args = out.args
    else:
        return None
    over = summed(out)
    if len(over) == 1 and over[0].sort == term.ENTRIES:
        for a in args:
            if isinstance(a, term.Co) and a.fn == "div":
                numerator, total = a.args
                if (isinstance(total, term.Red) and total.how == "sum" and total.arg is numerator
                        and total.over == over):
                    return over[0]
    return None


def normalized(t):
    """Exponential weights over one label. The centring shift and the denominator include the same extra slot."""
    match t:
        case term.Co(fn="div", args=(term.Co(fn="exp", args=(
                term.Co(fn="sub", args=(x, shift)),)) as numerator, total)):
            extra = None
            match total, shift:
                case (term.Co(fn="add", args=(s, term.Co(fn="exp", args=(
                        term.Co(fn="sub", args=(slot, offset)),)))),
                      term.Co(fn="max", args=(maximum, sink))) if slot is sink and offset is shift:
                    total, shift, extra = s, maximum, slot
            match total, shift:
                case (term.Red(how="sum", over=(axis,), arg=e, groups=1),
                      term.Red(how="max", arg=y, groups=1)) if (
                        e is numerator and x is y and shift.over == (axis,)):
                    return x, axis, extra

    return None


def window(weights, values):
    """The same block of entries supplies values and exponential weights, optionally overlapping."""
    parts = normalized(weights)
    if parts is None or parts[1].sort != term.ENTRIES or parts[2] is not None:
        return None
    logits, axis, _ = parts
    if isinstance(values, term.Move) and isinstance(values.ix, term.Cat):
        if not isinstance(logits, term.Move) or logits.ix != values.ix:
            return None
        overlap = True
    else:
        overlap = False
    def blocks(root):
        seen, pending = set(), [root]
        while pending:
            node = pending.pop()
            if node in seen:
                continue
            seen.add(node)
            if isinstance(node, term.Move) and isinstance(node.ix, term.Aff) and node.ix.tap is not None:
                yield node
            else:
                pending.extend(node.operands)
    windows = [*blocks(values), *blocks(logits)]
    if len(windows) == 2 and windows[0].ix == windows[1].ix:
        frame = windows[0].ix
        if frame.stride == frame.kernel and (overlap or axis == frame.tap):
            return frame, overlap
    return None


def scaled_reduction(out):
    """A reduction with a fused multiplier and optional base-count conversion, restoring singleton axes."""
    match out:
        case term.Co(fn="mul", args=(term.Co(fn="mul", args=(x, term.Fac())),
                                    term.Const(labels=(), value=term.CountRatio() as ratio))):
            pass
        case term.Co(fn="mul", args=(term.Co(fn="mul", args=(
                x, term.Const(labels=(), value=term.CountRatio() as ratio))), term.Fac())):
            pass
        case term.Co(fn="mul", args=(x, term.Fac())):
            ratio = None
        case _:
            return None
    kept = isinstance(x, term.Move)
    while isinstance(x, term.Move) and isinstance(x.ix, term.Bc) and x.ix.extent == 1:
        x = x.args[0]
    if isinstance(x, term.Red):
        if ratio is not None:
            axes = tuple(l.dim for l in x.over) if x.how == "sum" else ()
            if (x.how not in ("sum", "mean") or ratio.axes != axes
                    or any(l.dim is None and l.count is None for l in x.over)
                    or sum((l.terms for l in x.over), ONE) != ratio.growth):
                return None
        return x, kept, ratio
    return None


def scaled_sum(out):
    """The direct input form used by the bound and series readers."""
    parts = scaled_reduction(out)
    if parts and isinstance(parts[0].arg, term.Input):
        return parts[0], parts[1], parts[2] is not None
    return None


def pairwise(dot):
    """The two sides have distinct positions, both retained, unlike weights shared across keys."""
    a, b = dot.args
    return (any(l.sort == term.KEY and l not in a.labels for l in dot.labels)
            and any(l.sort == term.POSITION and l not in b.labels for l in dot.labels))


def masked(value):
    return isinstance(value, float) and math.isinf(value) and value < 0


def grouped_row(out):
    """The diagonal of an exponential row restricted by equality in one common table."""
    match out:
        case term.Ein(args=(weights, term.Pred(pred=("=", pos, target)))):
            parts = normalized(weights)
            if parts is None:
                return None
            z, axis, sink = parts
            if (axis != pos or axis.sort != term.POSITION or not isinstance(target, term.Label)
                    or target.sort != term.POSITION or target.extent != pos or sink is not None):
                return None
            match z:
                case term.Co(fn="where", args=(term.Pred(pred=(
                        "=", ("table", ids, i), ("table", other, j))), x,
                        term.Const(labels=(), value=hidden))):
                    if (ids == other and i == pos and j == target and pos in x.labels and target not in x.labels
                            and x.labels == out.labels and masked(hidden)):
                        return axis, z, ids
            return None
    return None


def row(out):
    """Recognise softmax by the shared exponential, shift and denominator, including a sink or a diagonal read."""
    if group := grouped_row(out):
        axis, z, _ = group
        return (axis, z, None) if isinstance(z.args[1], term.Input) else None
    parts = normalized(out)
    if parts is None:
        return None
    z, axis, sink = parts
    if sink is not None and not isinstance(sink, term.Param):
        return None
    return axis, z, sink


def sweeps(out):
    """Peel complete row/column sweeps, each using its own numerator and the same scalar floor."""
    x, axes, epsilon = out, [], None
    while isinstance(x, term.Co) and x.fn == "div":
        match x.args:
            case (a, term.Co(fn="add", args=(term.Red(how="sum", arg=b, over=(axis,), groups=1),
                                              term.Const(labels=()) as eps))) if a is b:
                if axis.sort != term.FEATURE or epsilon is not None and eps is not epsilon:
                    return None
                epsilon = eps
                axes.append(axis)
                x = a
            case _:
                break
    if not axes or len(axes) % 2 != 1 or not isinstance(x, term.Co) or x.fn != "add" or x.args[1] is not epsilon:
        return None
    if parts := normalized(x.args[0]):
        scores, cols, sink = parts
        rows = axes[0]
        if (sink is None and rows != cols and scores.labels[-2:] == (rows, cols) and cols.sort == term.FEATURE
                and rows.dim is not None and cols.dim is not None and rows.dim.size == cols.dim.size
                and all(l == (rows, cols)[i % 2] for i, l in enumerate(axes))):
            return scores, rows, cols, epsilon.value, (len(axes) + 1) // 2
    return None


def balancing(out):
    """Log-domain Lipschitz cost: one softmax, then two divisions per sweep less the initial softmax."""
    parts = sweeps(out)
    return (parts[1].dim, 2 * parts[-1] - 1) if parts else None


def triangle(t):
    """A fresh row label ranges over the very axis whose prefix it selects."""
    match t:
        case term.Red(how="sum" | "prod" as how, over=(axis,), groups=1, arg=term.Co(fn="where", args=(
                term.Pred(pred=("<=", i, row)), x, term.Const(labels=(), value=neutral))) as chosen) if (
                axis == i and axis in x.labels and axis.sort in (term.FEATURE, term.POSITION)
                and isinstance(row, term.Label) and row.extent == axis and row not in x.labels
                and row.sort == axis.sort and row.dim == axis.dim and neutral == (0 if how == "sum" else 1)):
            k = x.labels.index(axis)
            if chosen.labels == (*x.labels[:k], row, *x.labels[k:]) and (not t.axes or t.axes == (k,)):
                return x, k
    return None
