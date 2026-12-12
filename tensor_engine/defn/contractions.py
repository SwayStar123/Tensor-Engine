"""Structural facts about contractions and reductions."""
from __future__ import annotations

import math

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



def scaled_sum(out):
    """A sum with the fused multiplier and optional base-count conversion, restoring singleton axes."""
    match out:
        case term.Co(fn="mul", args=(term.Co(fn="mul", args=(x, term.Fac())), term.Const(labels=()))):
            mean = True
        case term.Co(fn="mul", args=(term.Co(fn="mul", args=(x, term.Const(labels=()))), term.Fac())):
            mean = True
        case term.Co(fn="mul", args=(x, term.Fac())):
            mean = False
        case _:
            return None
    kept = isinstance(x, term.Move)
    while isinstance(x, term.Move) and isinstance(x.ix, term.Bc) and x.ix.extent == 1:
        x = x.args[0]
    if isinstance(x, term.Red) and isinstance(x.arg, term.Input):
        return x, kept, mean
    return None


def pairwise(dot):
    """The two sides have distinct positions, both retained, unlike weights shared across keys."""
    a, b = dot.args
    return (any(l.sort == term.KEY and l not in a.labels for l in dot.labels)
            and any(l.sort == term.POSITION and l not in b.labels for l in dot.labels))


def row(out):
    """Recognise softmax by the shared exponential, shift and denominator, including a sink or a diagonal read."""
    t = out
    match t:
        case term.Ein(args=(weights, term.Pred(pred=("=", _, _)))):
            t = weights
    match t:
        case term.Co(fn="div", args=(term.Co(fn="exp", args=(term.Co(fn="sub", args=(z, shift)),)) as e, den)):
            pass
        case _:
            return None
    sink = None
    match den:
        case term.Co(fn="add", args=(total, term.Co(fn="exp", args=(term.Co(fn="sub", args=(s, a)),)))):
            if a is not shift or not isinstance(s, term.Param) or not (
                    isinstance(shift, term.Co) and shift.fn == "max" and shift.args[1] is s):
                return None
            den, shift, sink = total, shift.args[0], s
    if not (isinstance(den, term.Red) and den.how == "sum" and den.arg is e and len(den.over) == 1
            and isinstance(shift, term.Red) and shift.how == "max" and shift.arg is z and shift.over == den.over):
        return None
    axis, = den.over
    if t is not out:
        if axis.sort != term.POSITION or not isinstance(z, term.Co) or z.fn != "where":
            return None
        shown, x, hidden = z.args
        if not (isinstance(shown, term.Pred) and isinstance(hidden, term.Const) and math.isinf(hidden.value)
                and hidden.value < 0
                and isinstance(x, term.Input) and out.labels == x.labels and out.args[1].pred[1] == axis):
            return None
    return axis, z, sink


def balancing(out):
    """Log-domain Lipschitz cost: a softmax followed by divisions by positive row or column totals plus eps."""
    x, steps, last = out, 0, None
    while isinstance(x, term.Co) and x.fn == "div":
        match x.args:
            case (a, term.Co(fn="add", args=(term.Red(how="sum", arg=b, over=(axis,)), term.Const() as eps))) if a is b:
                if axis.sort != term.FEATURE:
                    return None
                last = last or axis.dim
                steps += 1
                x = a
            case _:
                break
    if steps and isinstance(x, term.Co) and x.fn == "add" and x.args[1] is eps and row(x.args[0]):
        return last, steps
    return None
