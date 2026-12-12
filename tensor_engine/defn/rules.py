"""Compile a term to the four rule-language programs, before any exponents are known.

A term builder can leave its operands formal (X, Y, W) where their labels do not affect the rule. The same
builder gets concrete labelled operands for execution. A claim summarising several instructions must match the
whole pattern, including repeated uses. No rule is selected by the name given to the resulting RuleSet.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .. import rulelang as r
from ..assumptions import MULTIPLIER_SCALE_BOUNDS, PRODUCT_CHANGE_MOMENTS, UNCORRELATED_COPY_GRADIENTS
from ..rulelang import G, ONE_, SIGMA, Acting, Cat, MaxOf, Var, claim, present
from . import term

X, Y, W = term.Input((), 0), term.Input((), 1), term.Param(())


@dataclass(frozen=True)
class Reading:
    """The forward and change terms, and a pullback yielding (input index, gradient) for each path."""
    value: r.Expr
    change: r.Expr
    pull: Callable
    assumes: tuple = ()
    parameter: r.Expr | None = None


def _backward(paths) -> tuple:
    """Join paths arriving at the same input, in input order. A single path needs no max."""
    parts = {}
    for i, g in paths:
        parts.setdefault(i, []).append(g)
    return tuple(gs[0] if len(gs) == 1 else MaxOf(Cat(*gs)) for gs in (parts[i] for i in range(len(parts))))


def _binary(fn, a, b):
    """The finite product rule includes da db; the adjoint uses the other factor at the original point."""
    assumes = a.assumes + b.assumes
    if fn == "mul":
        value = claim("MUL_FORWARD", a=a.value, b=b.value)
        change = present("MUL_DELTA", a=a.value, da=a.change, b=b.value, db=b.change)
        assumes += (PRODUCT_CHANGE_MOMENTS,)

        def pull(g):
            yield from a.pull(claim("MUL_BACKWARD", g=g, other=b.value))
            yield from b.pull(claim("MUL_BACKWARD", g=g, other=a.value))
    else:
        value = claim("ADD_FORWARD", a=a.value, b=b.value)
        change = present("ADD_BOUND", a=a.change, **({} if b.change is r.NOTHING else {"b": b.change}))

        def pull(g):
            for operand in (a, b):
                yield from operand.pull(claim("ADD_BACKWARD", g=g))
    return Reading(value, change, pull, tuple(dict.fromkeys(assumes)))


def broadcast(x=None):
    """The adjoint of broadcasting a parameter, with the upstream gradient factored out."""
    args = dict(copies=r.COPIES)
    if x is not None:
        args["x"] = x
    summed = claim("BROADCAST_BACKWARD_SUM" if x is None else "GAIN_PARAM_GRADIENT", **args, mean=ONE_, noise=ONE_)
    return r.broadcast_pick(summed, (UNCORRELATED_COPY_GRADIENTS,))


def _diagonal(a):
    change = present("GAIN_DELTA", sigma=Var("sigma"), dx=a.change, mu=Var("mu"), x=a.value, grown=Var("grown"))
    return Reading(claim("GAIN_FORWARD", sigma=SIGMA, x=a.value),
                   Acting(change, init=(0,), grown=(2,), decorrelates=False),
                   lambda g: a.pull(claim("GAIN_BACKWARD", g=g, sigma=SIGMA)),
                   (PRODUCT_CHANGE_MOMENTS, MULTIPLIER_SCALE_BOUNDS), broadcast(a.value))


TO_END = r.Term(claim("LERP_BACKWARD", g=G, sigma=SIGMA), 0, 1)


def _interpolate(a, b):
    """a + w (b - a): one mean-zero map acts on both changes. Its VJP reaches a twice."""
    change = present("LERP_DELTA", da=a.change, db=b.change, sigma=Var("sigma"), mu=Var("mu"),
                     a=a.value, b=b.value, grown=Var("grown"))

    def pull(g):
        yield from a.pull(g)
        yield from a.pull(TO_END)
        yield from b.pull(TO_END)
    return Reading(claim("LERP_FORWARD", a=a.value, b=b.value, sigma=SIGMA),
                   Acting(change, init=(1, 2), grown=(5, 6), decorrelates=True), pull,
                   (PRODUCT_CHANGE_MOMENTS,), broadcast(MaxOf(Cat(a.value, b.value))))


def _point(t):
    """Pure coordinatewise expressions compose without channel routing."""
    match t:
        case term.Input(index=i):
            return Reading(r.Input(i), r.Change(i), lambda g: ((i, g),))
        case term.Co(fn="add" | "mul" as fn, args=(a, b)) if a.labels == b.labels:
            return _binary(fn, _point(a), _point(b))
    raise NotImplementedError(f"No pointwise exponent rule for {t}")


def read(t: term.Term) -> Reading:
    match t:
        case term.Co(fn="add", args=(term.Input() as a, term.Co(fn="mul", args=(
                term.Param() as w, term.Co(fn="sub", args=(term.Input() as b, start)))))) if (
                start is a and a.labels == b.labels and set(w.labels) <= set(a.labels)):
            return _interpolate(_point(a), _point(b))
        case term.Co(fn="mul", args=(term.Input() as a, term.Param() as w)) if set(w.labels) <= set(a.labels):
            return _diagonal(_point(a))
    return _point(t)


def derive(name: str, t: term.Term):
    result = read(t)
    return r.RuleSet(name, result.value, result.change, _backward(result.pull(G)), result.parameter), result.assumes
