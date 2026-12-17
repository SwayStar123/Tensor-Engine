"""First-step coefficients of a deterministic linear op, read from its term: the output is a constant times one input
(or a fixed zero) and the adjoint (`diff.adjoint`) gives each input a constant times the cotangent, or none."""
from __future__ import annotations

import math
from dataclasses import replace

from . import diff
from .term import Co, Const, Fac, Fold, Input, Slot, Stop, Term

def _divide(a: float, b: float) -> float | None:
    return None if b == 0 else a / b


_ARITHMETIC = {"mul": lambda a, b: a * b, "div": _divide, "neg": lambda a: -a}


def _constant(t: Term, op, ctx) -> float | None:
    """The finite value of a term made only of numbers and the engine's multiplier, None for any other term."""
    if isinstance(t, Fac):
        value = float(ctx.factor(op))
    elif isinstance(t, Const):
        value = t.resolve(ctx)
        value = float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None
    elif isinstance(t, Co) and t.fn == "ones_like":
        value = 1.0
    elif isinstance(t, Co) and t.fn in _ARITHMETIC:
        args = [_constant(a, op, ctx) for a in t.args]
        value = None if None in args else _ARITHMETIC[t.fn](*args)
    else:
        value = None
    return value if value is not None and math.isfinite(value) else None


def _source(t: Term, op, ctx) -> tuple[int | None, float] | None:
    """(input index, c) where the output's value is c times that input of the same labels, (None, 0) for a fixed
    zero, None otherwise."""
    if isinstance(t, Input):
        return None if t.one_hot else (t.index, 1.0)
    if isinstance(t, Stop):
        return _source(t.arg, op, ctx)
    if isinstance(t, Fold):
        return _source(t.step, op, ctx)
    if isinstance(t, Co) and t.fn in ("mul", "div"):
        for factor, rest in ((t.args[1], t.args[0]), *(((t.args[0], t.args[1]),) if t.fn == "mul" else ())):
            if (c := _constant(factor, op, ctx)) is not None and (inner := _source(rest, op, ctx)) is not None:
                if t.labels != rest.labels or c == 0 and t.fn == "div":
                    return None
                return (None, 0.0) if c == 0 else (inner[0], inner[1] * c if t.fn == "mul" else inner[1] / c)
        return None
    return (None, 0.0) if _constant(t, op, ctx) == 0.0 else None


def _cotangent_factor(t: Term, op, ctx) -> float | None:
    """c where an adjoint term is the seed `Slot` times constants, as a product of them with at most one nested such
    term, else None."""
    if isinstance(t, Slot):
        return 1.0
    if not isinstance(t, diff.Differential):
        return None
    constants = [(a, _constant(a, op, ctx)) for a in t.args]
    open_ = [a for a, c in constants if c is None]
    if len(open_) != 1 or (inner := _cotangent_factor(open_[0], op, ctx)) is None:
        return None
    return inner * math.prod(c for _, c in constants if c is not None)


def step_rule(defn, op, xs, ctx):
    """The `StepRule` of an op whose term is deterministic linear, None for any other."""
    from ..step_constants import StepRule, scaled
    found = _source(defn.out, op, ctx)
    adjoint = diff.adjoint(defn)
    factors = [None if (t := adjoint.get(i)) is None else _cotangent_factor(t, op, ctx) for i in range(len(xs))]
    if found is None or any(adjoint.get(i) is not None and c is None for i, c in enumerate(factors)):
        return None

    def backward(g):
        return tuple(replace(g, rms=0.0, abs_mean=0.0, kurt=0.0) if c is None else scaled(g, abs(c)) for c in factors)

    source, c = found
    if source is None:
        return StepRule(backward, abs_mean=0.0, kurt=0.0)
    x = xs[source]
    along = x.along
    if c < 0 and along is not None and along.mean:
        along = replace(along, mean=-along.mean)
    return StepRule(backward, abs_mean=None if x.abs_mean is None else abs(c) * x.abs_mean, kurt=x.kurt,
                    inherit=source == 0, uses=None if source == 0 else x.uses,
                    classes=None if source == 0 else x.score_classes, structured=True, along=along)
