"""Symbolic scale exponents.

A scale such as ``width^(-1/2) * depth^(-1)`` is a `Mono`: a map from scaling axis
to an exact rational exponent. Unknown per-parameter exponents are `Var`s, and an
`Affine` is a constant `Mono` plus a rational combination of `Var`s. Every scaling
rule in the engine is written in terms of `+`, `-`, scalar `*` and `max`, so the
same rule code runs on `Affine` (to build the linear program) and on `Mono` (to
evaluate a solved parameterization).
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Mapping, Union

Number = Union[int, Fraction, str]

# Short names used when printing exponents.
AXIS_SYMBOLS = {"width": "n", "depth": "L", "batch": "B", "tokens": "D"}


def frac(x: Number) -> Fraction:
    return x if isinstance(x, Fraction) else Fraction(x)


@dataclass(frozen=True)
class Mono:
    """A monomial in the scaling axes, e.g. width^(1/2). Zero exponents are dropped."""

    powers: tuple[tuple[str, Fraction], ...] = ()

    @staticmethod
    def of(**powers: Number) -> "Mono":
        return Mono.from_dict(powers)

    @staticmethod
    def from_dict(powers: Mapping[str, Number]) -> "Mono":
        items = ((axis, frac(p)) for axis, p in powers.items())
        return Mono(tuple(sorted((a, p) for a, p in items if p != 0)))

    def get(self, axis: str) -> Fraction:
        return dict(self.powers).get(axis, Fraction(0))

    @property
    def axes(self) -> set[str]:
        return {a for a, _ in self.powers}

    def _combine(self, other: "Mono", op) -> "Mono":
        axes = self.axes | other.axes
        return Mono.from_dict({a: op(self.get(a), other.get(a)) for a in axes})

    def __add__(self, other):
        if not isinstance(other, Mono):
            return NotImplemented
        return self._combine(other, lambda x, y: x + y)

    def __sub__(self, other):
        if not isinstance(other, Mono):
            return NotImplemented
        return self._combine(other, lambda x, y: x - y)

    def __neg__(self) -> "Mono":
        return Mono.from_dict({a: -p for a, p in self.powers})

    def __mul__(self, k: Number) -> "Mono":
        k = frac(k)
        return Mono.from_dict({a: p * k for a, p in self.powers})

    __rmul__ = __mul__

    def __truediv__(self, k: Number) -> "Mono":
        return self * (1 / frac(k))

    def max(self, other: "Mono") -> "Mono":
        """Componentwise max: an upper bound on a sum of the two scales when every axis grows."""
        return self._combine(other, max)

    def min(self, other: "Mono") -> "Mono":
        return self._combine(other, min)

    def value(self, ratios: Mapping[str, float]) -> float:
        """Numerical factor for concrete axis ratios, e.g. ``{"width": 4096 / 256}``."""
        result = 1.0
        for axis, p in self.powers:
            result *= ratios[axis] ** float(p)
        return result

    def le(self, other: "Mono") -> bool:
        return all(self.get(a) <= other.get(a) for a in self.axes | other.axes)

    def __str__(self) -> str:
        if not self.powers:
            return "1"
        parts = []
        for axis, p in self.powers:
            sym = AXIS_SYMBOLS.get(axis, axis)
            parts.append(sym if p == 1 else f"{sym}^{p}" if p.denominator == 1 else f"{sym}^({p})")
        return " ".join(parts)

    __repr__ = __str__


ONE = Mono()


def mono_max(items: Iterable[Mono]) -> Mono | None:
    result = None
    for m in items:
        result = m if result is None else result.max(m)
    return result


@dataclass(frozen=True)
class Envelope:
    """The min (or max) of monomials: a rule that is not a single power law, e.g. a learning rate
    ~ min(L_outer^-1/2, L_mid^-1/2) for a quantity feeding two residual stacks of independent depth.
    Supports adding/subtracting monomials, negation (min <-> max) and scaling by a nonzero number."""

    kind: str                     # "min" or "max"
    terms: tuple[Mono, ...]

    def value(self, ratios: Mapping[str, float]) -> float:
        values = [t.value(ratios) for t in self.terms]
        return min(values) if self.kind == "min" else max(values)

    def __add__(self, other):
        if isinstance(other, Mono):
            return Envelope(self.kind, tuple(t + other for t in self.terms))
        if isinstance(other, Envelope):
            if self.kind != other.kind:
                # Imported lazily: solve imports this module while defining the error.
                from .solve import DerivationError
                raise DerivationError(f"cannot add {self.kind} and {other.kind} envelopes")
            return Envelope(self.kind, tuple(a + b for a in self.terms for b in other.terms))
        return NotImplemented

    __radd__ = __add__

    def __sub__(self, other):
        if isinstance(other, Mono):
            return self + (-other)
        return NotImplemented

    def __rsub__(self, other):
        return (-self) + other

    def __neg__(self) -> "Envelope":
        return Envelope("max" if self.kind == "min" else "min", tuple(-t for t in self.terms))

    def __mul__(self, k: Number) -> "Envelope":
        """k * min(t) = min(k t) for k > 0 (max for k < 0)."""
        k = frac(k)
        if k == 0:
            raise ValueError("an envelope times 0 is the monomial 1, not an envelope")
        kind = self.kind if k > 0 else ("max" if self.kind == "min" else "min")
        return Envelope(kind, tuple(t * k for t in self.terms))

    __rmul__ = __mul__

    def __str__(self) -> str:
        return f"{self.kind}({', '.join(str(t) for t in self.terms)})"

    __repr__ = __str__


@dataclass(frozen=True)
class Var:
    """An unknown exponent, e.g. ``Var("sigma", "W_in")``."""

    kind: str
    owner: str

    def __str__(self) -> str:
        return f"{self.kind}[{self.owner}]"

    __repr__ = __str__


@dataclass(frozen=True)
class Affine:
    """``const + sum(coeff * var)``, with exponent-valued (Mono) constant and variables."""

    const: Mono = ONE
    coeffs: tuple[tuple[Var, Fraction], ...] = ()

    @staticmethod
    def var(v: Var) -> "Affine":
        return Affine(ONE, ((v, Fraction(1)),))

    @staticmethod
    def _make(const: Mono, coeffs: Mapping[Var, Fraction]) -> "Affine":
        items = tuple(sorted(((v, c) for v, c in coeffs.items() if c != 0), key=lambda vc: (vc[0].kind, vc[0].owner)))
        return Affine(const, items)

    def __add__(self, other):
        if isinstance(other, Mono):
            return Affine(self.const + other, self.coeffs)
        if isinstance(other, Affine):
            coeffs = dict(self.coeffs)
            for v, c in other.coeffs:
                coeffs[v] = coeffs.get(v, Fraction(0)) + c
            return Affine._make(self.const + other.const, coeffs)
        return NotImplemented

    __radd__ = __add__

    def __neg__(self) -> "Affine":
        return Affine._make(-self.const, {v: -c for v, c in self.coeffs})

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return (-self) + other

    def __mul__(self, k: Number) -> "Affine":
        k = frac(k)
        return Affine._make(self.const * k, {v: c * k for v, c in self.coeffs})

    __rmul__ = __mul__

    def __truediv__(self, k: Number) -> "Affine":
        return self * (1 / frac(k))

    def __str__(self) -> str:
        terms = [str(self.const)] if self.const.powers or not self.coeffs else []
        terms += [(str(v) if c == 1 else f"{c}*{v}") for v, c in self.coeffs]
        return " + ".join(terms)

    __repr__ = __str__
