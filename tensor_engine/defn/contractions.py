"""Structural facts about contractions and reductions."""
from __future__ import annotations

from ..graph import Dim
from . import term


def contracts(t: term.Term) -> bool:
    return isinstance(t, (term.Red, term.Rec)) or isinstance(t, term.Ein) and bool(summed(t))


def fold_sum(fold: term.Fold) -> bool:
    """A stream contributes its repeated writes; appending a stack entry only concatenates storage."""
    return not (isinstance(fold.step, term.Move) and isinstance(fold.step.ix, term.Cat)
                and fold.stream in fold.step.args)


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
