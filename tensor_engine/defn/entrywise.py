"""The scalar-map projection (Core/ScalarMap): same-place series, exact multiples and output factors."""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from numbers import Rational, Real

from .. import core
from ..exponents import ONE, Mono
from ..jets import DEGREE, Jet
from . import structure, term
from .memo import dependent, fact, term_for


@dataclass(frozen=True)
class Program:
    out: term.Term | None = None
    output_factor: bool = False
    breakpoints: tuple | None = None
    multiplier: tuple[int, Fraction, Mono] | None = None
    series: str | None = None

    def jet(self, xs):
        if self.series is None or not core.available():
            return None
        act = structure.activation(self.out)
        taylor = (act.taylor if act else None) or ()
        inputs = (q for x in xs for q in (*x.value, *x.pullback))
        wire = " ".join((self.series, str(DEGREE + 1), str(len(xs)), *map(core._fraction, inputs),
                         str(len(taylor)), *map(core._fraction, taylor)))
        order, *data = _reply("scalar.series " + wire)
        if not data:
            return None
        values = tuple(map(Fraction, data))
        return Jet(values[:DEGREE + 1], values[DEGREE + 1:], None if order == "_" else int(order))


def coefficient(value):
    """Preserve integers and fractions, including those not representable in binary64."""
    return Fraction(value if isinstance(value, Rational) else float(value))


@fact
def _wire(out):
    """Opaque instructions keep their operands: a factor inside one is not an output factor."""
    from .bounds import CountRatio, NominalCount
    nodes = term.walk(out, auxiliary=True)
    index = {x: j + 1 for j, x in enumerate(nodes)}

    def encode(t):
        if isinstance(t, term.Input) and t.labels == out.labels and not t.one_hot:
            return f"in {t.index}"
        if isinstance(t, term.Fac):
            return "fac"
        if (isinstance(t, term.Const) and not t.labels and t.like is None and t.table is None
                and isinstance(t.value, Real) and math.isfinite(t.value)):
            return "lit " + core._fraction(coefficient(t.value))
        if isinstance(t, term.Stop):
            return f"stop {index[t.arg]}"
        if isinstance(t, term.Co):
            if t is out and structure.activation(t) and t.args[0].labels == out.labels and not t.args[0].one_hot:
                return f"act {t.args[0].index}"
            if t.fn in ("neg", "sq", "add", "sub", "mul"):
                return " ".join((t.fn, *(str(index[a]) for a in t.args)))
        args = [index[a] for a in term.children(t, auxiliary=True)]
        # A callback with the execution context can read the factor, even behind an opaque operation.
        if (isinstance(t, term.Draw) or isinstance(t, (term.Const, term.Buf)) and callable(t.value)
                and type(t.value) not in (CountRatio, NominalCount, term.FixedRead)):
            args.append(0)
        return " ".join(map(str, ("other", len(args), *args)))

    return " ".join((str(len(nodes) + 1), "fac", *map(encode, nodes)))


@lru_cache(maxsize=16384)
def _reply(request):
    return core.ask(request).split()


def read(primitive, op):
    if not core.available() or (defn := term_for(primitive, op)) is None:
        return Program()
    return program(op, defn.out)


@dependent
def program(op, out):
    base = op.attrs.get("base_factor", 1.0)
    if not math.isfinite(base):
        return Program()
    power = op.attrs.get("factor")
    q = coefficient(base)
    wire = _wire(out)
    whole, scalar, exact, slot, *gain = _reply(
        f"scalar.map {core._fraction(q)} {int(power is not None)} {int(power == ONE)} {wire}")
    act = structure.activation(out)
    points = (act.breakpoints if act else ()) if scalar == "1" else None
    multiplier = None if slot == "_" else (int(slot), Fraction(gain[0]), power if gain[1] == "1" else ONE)
    series = f"{core._fraction(q)} {int(power == ONE)} {wire}" if exact == "1" else None
    return Program(out, whole == "1", points, multiplier, series)
