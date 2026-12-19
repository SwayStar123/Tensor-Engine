"""First-step coefficients of a deterministic linear op, read from its term: the output is a sum of constants times inputs
(or a fixed zero) and the adjoint (`diff.adjoint`) gives each input a constant times the cotangent, or none."""
from __future__ import annotations

import math
from dataclasses import replace
from fractions import Fraction

from ..exponents import Mono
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


def _growth(t: Term, op, ctx) -> Mono | None:
    """The growth exponent of a constant term: the engine's multiplier's, a literal's O(1) or a stated scale, combined
    by the arithmetic; None where one is not derived."""
    if isinstance(t, Fac):
        scale = getattr(ctx, "factor_scale", None)
        return None if scale is None else scale(op)
    if isinstance(t, Const):
        return t.scale if t.scale is not None else None if callable(t.value) else Mono()
    if isinstance(t, Co) and t.fn in _ARITHMETIC:
        g = [_growth(a, op, ctx) for a in t.args]
        return None if None in g else g[0] + g[1] if t.fn == "mul" else g[0] - g[1] if t.fn == "div" else g[0]
    return Mono()


def _combination(t: Term, op, ctx) -> dict[int, tuple[float, Mono | None]] | None:
    """{input index: (c, its growth, `_growth`)} where the output's value is Sum c x of inputs of the same labels
    (empty for a fixed zero), None for any other term."""
    if isinstance(t, Input):
        return None if t.one_hot else {t.index: (1.0, Mono())}
    if isinstance(t, Stop):
        return _combination(t.arg, op, ctx)
    if isinstance(t, Fold):
        return _combination(t.step, op, ctx)
    if isinstance(t, Co) and t.fn in ("add", "sub", "neg") and all(a.labels == t.labels for a in t.args):
        parts = [_combination(a, op, ctx) for a in t.args]
        if None in parts:
            return None
        out: dict[int, tuple[float, Mono | None]] = {}
        for k, part in enumerate(parts):
            sign = -1.0 if t.fn == "neg" or t.fn == "sub" and k else 1.0
            for i, (c, growth) in part.items():
                if out.setdefault(i, (0.0, growth))[1] != growth:
                    return None         # one input under two different growths: no single scale
                out[i] = (out[i][0] + sign * c, growth)
        return {i: v for i, v in out.items() if v[0] != 0}
    if isinstance(t, Co) and t.fn in ("mul", "div"):
        for factor, rest in ((t.args[1], t.args[0]), *(((t.args[0], t.args[1]),) if t.fn == "mul" else ())):
            if (c := _constant(factor, op, ctx)) is not None and (inner := _combination(rest, op, ctx)) is not None:
                if t.labels != rest.labels or c == 0 and t.fn == "div":
                    return None
                if c == 0:
                    return {} if _zero(factor, op, ctx) else None
                g = _growth(factor, op, ctx)
                g = None if g is None else g if t.fn == "mul" else -g
                return {i: (v * c if t.fn == "mul" else v / c, None if q is None or g is None else q + g)
                        for i, (v, q) in inner.items()}
        return None
    return {} if _constant(t, op, ctx) is not None and _zero(t, op, ctx) else None


def _zero(t: Term, op, ctx) -> bool:
    """Whether a finite constant term is exactly zero, decided on its literals (a rounded product can underflow to 0):
    a zero literal, or a product, quotient or negation whose numerator has one."""
    if isinstance(t, Const):
        value = t.resolve(ctx)
        return isinstance(value, (int, float)) and not isinstance(value, bool) and Fraction(value) == 0
    if isinstance(t, Co) and t.fn in ("mul", "neg"):
        return any(_zero(a, op, ctx) for a in t.args)
    return isinstance(t, Co) and t.fn == "div" and _zero(t.args[0], op, ctx)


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


def _product(defn, adjoint, op, xs, sc):
    """The `StepRule` of y = (ca a)(cb b) of two different inputs over the output's labels, each constant times an input,
    where the adjoint gives each input the seed times the other factor; None for any other term. A factor whose gradient
    flows must have constant 1 (a constant makes its adjoint a nested product, so (2a) b refuses)."""
    from ..step_constants import product_rule, signed
    t = defn.out
    if not (isinstance(t, Co) and t.fn == "mul" and len(t.args) == 2):
        return None
    parts = [_combination(a, op, sc.ctx) for a in t.args]
    if None in parts or any(len(p) != 1 or a.labels != t.labels for p, a in zip(parts, t.args)):
        return None
    (i, (ca, _)), (j, (cb, _)) = (next(iter(p.items())) for p in parts)
    if i == j or {i, j} != set(range(len(xs))):
        return None         # a repeated input is not independent of itself
    for k, other in ((i, t.args[1]), (j, t.args[0])):
        d = adjoint.get(k)
        if d is not None and not (isinstance(d, diff.Differential) and len(d.args) == 2 and isinstance(d.args[0], Slot)
                                  and d.args[1] is other):
            return None
    first, second = sorted(((i, ca), (j, cb)))
    cut = [adjoint.get(k) is None for k, _ in (first, second)]
    return product_rule(sc, op, signed(xs[first[0]], first[1]), signed(xs[second[0]], second[1]), cut)


def step_rule(defn, op, xs, sc):
    """The `StepRule` of an op whose term is deterministic linear, a sum of constants times inputs, or a product of two
    such, None for any other."""
    from ..step_constants import StepRule, combination, scaled, signed
    ctx = sc.ctx
    found = _combination(defn.out, op, ctx)
    adjoint = diff.adjoint(defn)
    if found is None:
        return _product(defn, adjoint, op, xs, sc)
    factors = [None if (t := adjoint.get(i)) is None else _cotangent_factor(t, op, ctx) for i in range(len(xs))]
    if any(adjoint.get(i) is not None and c is None for i, c in enumerate(factors)):
        return None
    if len(found) > 1:
        if len({op.inputs[i].name for i in found}) < len(found):
            return None         # one tensor under two inputs: fully correlated summands
        coefficients = [found[i][0] if i in found else 0.0 for i in range(len(xs))]
        return combination(sc, op, xs, coefficients, [found[i][1] if i in found else None for i in range(len(xs))],
                           factors)

    def backward(g):
        return tuple(replace(g, rms=0.0, abs_mean=0.0, kurt=0.0) if c is None else scaled(g, abs(c)) for c in factors)

    if not found:
        return StepRule(backward, abs_mean=0.0, kurt=0.0)
    (source, (c, _)), = found.items()
    x = signed(xs[source], c)
    return StepRule(backward, abs_mean=x.abs_mean, kurt=x.kurt, inherit=source == 0,
                    uses=None if source == 0 else x.uses, classes=None if source == 0 else x.score_classes,
                    structured=True, along=x.along)
