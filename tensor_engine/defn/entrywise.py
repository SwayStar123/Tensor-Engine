"""The scalar-map projection (Core/ScalarMap): same-place series, exact multiples and output factors."""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from numbers import Real

from .. import core
from ..exponents import ONE, Mono
from ..jets import Jet
from . import term
from .memo import dependent, fact, term_for
from . import structure


@dataclass(frozen=True)
class Program:
    output_factor: bool = False
    breakpoints: tuple | None = None
    multiplier: tuple[Fraction, Mono] | None = None
    coefficient: Fraction | None = None    # present when the series can read every factor exactly

    def jet(self, out, xs):
        if self.coefficient is None:
            return None
        if act := structure.activation(out):
            return xs[out.args[0].index].composed(act.taylor)
        values = {}
        for t in term.walk(out):
            if isinstance(t, term.Input):
                values[t] = xs[t.index]
            elif isinstance(t, term.Const):
                values[t] = Jet.constant(float(t.value))
            elif isinstance(t, term.Fac):
                values[t] = Jet.constant(self.coefficient)
            elif isinstance(t, term.Stop):
                values[t] = values[t.arg].detached()
            else:
                x, *rest = (values[a] for a in t.args)
                if t.fn in ("mul", "sq"):
                    values[t] = x * (rest[0] if rest else x)
                elif t.fn == "neg":
                    values[t] = x.scaled(-1)
                else:
                    values[t] = x + (rest[0] if t.fn == "add" else rest[0].scaled(-1))
        return values[out]


@fact
def _wire(out):
    """Opaque instructions keep their operands: a factor inside one is not an output factor."""
    nodes = term.walk(out)
    index = {x: j for j, x in enumerate(nodes)}

    def encode(t):
        if isinstance(t, term.Input) and t.labels == out.labels and not t.one_hot:
            return f"in {t.index}"
        if isinstance(t, term.Fac):
            return "fac"
        if (isinstance(t, term.Const) and not t.labels and t.like is None and t.table is None
                and isinstance(t.value, Real) and math.isfinite(t.value)):
            return "lit " + core._fraction(Fraction(float(t.value)))
        if isinstance(t, term.Stop):
            return f"stop {index[t.arg]}"
        if isinstance(t, term.Co):
            if t is out and structure.activation(t) and t.args[0].labels == out.labels and not t.args[0].one_hot:
                return f"act {t.args[0].index}"
            if t.fn in ("neg", "sq", "add", "sub", "mul"):
                return " ".join((t.fn, *(str(index[a]) for a in t.args)))
        args = t.operands
        if isinstance(t, term.Rec):
            args += (t.next, t.out)
        if isinstance(t, term.Fold):
            args += (t.stream,)
        return " ".join(map(str, ("other", len(args), *(index[a] for a in args))))

    return " ".join((str(len(nodes)), *map(encode, nodes)))


@lru_cache(maxsize=16384)
def _reply(request):
    return core.ask(request).split()


def read(primitive, op):
    if not core.available() or (defn := term_for(primitive, op)) is None:
        return Program()
    return _program(op, defn.out)


@dependent
def _program(op, out):
    base = op.attrs.get("base_factor", 1.0)
    if not math.isfinite(base):
        return Program()
    power = op.attrs.get("factor")
    q = Fraction(float(base))
    wire = _wire(out)
    if any(isinstance(t, term.Draw) and t.law.factor is not None for t in term.walk(out)):
        return Program()
    whole, scalar, exact, coef, *use = _reply(
        f"scalar.map {core._fraction(q)} {int(power is not None)} {int(power == ONE)} {wire}")
    act = structure.activation(out)
    points = (act.breakpoints if act else ()) if scalar == "1" else None
    multiplier = None if coef == "_" else (Fraction(coef), power if use == ["1"] else ONE)
    return Program(whole == "1", points, multiplier, q if exact == "1" else None)
