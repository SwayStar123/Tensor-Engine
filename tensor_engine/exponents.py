"""Symbolic scale exponents.

A scale such as ``width^(-1/2) * depth^(-1)`` is a `Mono`: a map from scaling axis
to an exact rational exponent. Unknown per-parameter exponents are `Var`s, and an
`Affine` is a constant scale plus a rational combination of `Var`s. Every scaling
rule in the engine is written in terms of `+`, `-`, scalar `*`, `max` and `min`, so the
same rule code runs on `Affine` (to build the linear program) and on scales (to
evaluate a solved parameterization).

Scales are read on the cone of scaling rays: the axes' log-sizes grow at rates w >= 0, and a
monomial m is N^(m . w) there. A sum of positive scales is their max and a saturation their min,
so a scale is in general an `Envelope`, a piecewise monomial: a max of mins of monomials, i.e. a
continuous piecewise-linear exponent on the cone. It is exact under products, ratios, powers,
sums of positive terms (within a factor 2 at every size, not only asymptotically) and saturations;
comparisons are exact on every ray (`Envelope.le`, decided by a small exact linear program).
Where one monomial dominates on every ray the result is that `Mono`. (A componentwise max is the
max on the coordinate rays only, and an upper bound inside the cone; a ratio turns it into a
lower bound. docs/findings.md 2026-10-12.)
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache, reduce
from math import gcd, lcm
from typing import Iterable, Mapping, Union

from .errors import ScaleTooComplex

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

    def at(self, rates: Mapping[str, Fraction]) -> Fraction:
        """The exponent along the ray on which each given axis's log-size grows at its rate (the others fixed)."""
        return sum((r * self.get(a) for a, r in rates.items()), Fraction(0))

    @property
    def axes(self) -> set[str]:
        return {a for a, _ in self.powers}

    def _combine(self, other: "Mono", op) -> "Mono":
        axes = self.axes | other.axes
        return Mono.from_dict({a: op(self.get(a), other.get(a)) for a in axes})

    def __add__(self, other):
        if isinstance(other, Envelope):
            return other + self
        if not isinstance(other, Mono):
            return NotImplemented
        return self._combine(other, lambda x, y: x + y)

    def __sub__(self, other):
        if isinstance(other, Envelope):
            return -other + self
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

    def max(self, other: "Scale") -> "Scale":
        """The scale of a sum of the two: their max on every ray."""
        return mono_max((self, other))

    def min(self, other: "Scale") -> "Scale":
        return mono_min((self, other))

    def le(self, other: "Scale") -> bool:
        """At most ``other`` on every ray."""
        if isinstance(other, Envelope):
            return _violation(_groups(self), other.groups) is None
        return all(self.get(a) <= other.get(a) for a in self.axes | other.axes)

    def value(self, ratios: Mapping[str, float]) -> float:
        """Numerical factor for concrete axis ratios, e.g. ``{"width": 4096 / 256}``."""
        result = 1.0
        for axis, p in self.powers:
            result *= ratios[axis] ** float(p)
        return result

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


@dataclass(frozen=True, eq=False)
class Envelope:
    """A piecewise monomial that is not one monomial: the max over ``groups`` of the min of each group's monomials
    (every continuous piecewise-linear exponent on the cone has this form). Built by `mono_max` / `mono_min` and the
    arithmetic, which return a `Mono` where one monomial holds on every ray, else an irredundant, sorted form (no
    group or monomial can be dropped; not proven unique). Equality and hash are those of the functions."""

    groups: tuple[tuple[Mono, ...], ...]

    def at(self, rates: Mapping[str, Fraction]) -> Fraction:
        return max(min(m.at(rates) for m in g) for g in self.groups)

    def get(self, axis: str) -> Fraction:
        """The exponent along ``axis`` alone."""
        return self.at({axis: Fraction(1)})

    @property
    def axes(self) -> set[str]:
        return {a for g in self.groups for m in g for a in m.axes}

    @property
    def kind(self) -> str:
        """"min" or "max" for a min or a max of monomials (`terms`); other envelopes have neither."""
        if len(self.groups) == 1:
            return "min"
        if all(len(g) == 1 for g in self.groups):
            return "max"
        raise ValueError(f"{self} is neither a min nor a max of power laws")

    @property
    def terms(self) -> tuple[Mono, ...]:
        return self.groups[0] if self.kind == "min" else tuple(g[0] for g in self.groups)

    def __add__(self, other):
        if isinstance(other, Mono):
            return Envelope(_sorted([[m + other for m in g] for g in self.groups]))
        if isinstance(other, Envelope):
            return _normal([[a + b for a in g for b in h] for g in self.groups for h in other.groups])
        return NotImplemented

    __radd__ = __add__

    def __neg__(self) -> "Scale":
        # -max_i min G_i = min_i max(-G_i)
        return mono_min(mono_max(-m for m in g) for g in self.groups)

    def __sub__(self, other):
        if isinstance(other, (Mono, Envelope)):
            return self + (-other)
        return NotImplemented

    def __mul__(self, k: Number) -> "Scale":
        k = frac(k)
        if k < 0:
            return (-self) * -k
        if k == 0:
            return ONE
        return Envelope(_sorted([[m * k for m in g] for g in self.groups]))

    __rmul__ = __mul__

    def __truediv__(self, k: Number) -> "Scale":
        return self * (1 / frac(k))

    def max(self, other: "Scale") -> "Scale":
        return mono_max((self, other))

    def min(self, other: "Scale") -> "Scale":
        return mono_min((self, other))

    def le(self, other: "Scale") -> bool:
        return _violation(self.groups, _groups(other)) is None

    def __eq__(self, other) -> bool:
        return isinstance(other, Envelope) and self.le(other) and other.le(self)

    def __hash__(self) -> int:
        # the nonzero values on the coordinate rays: a zero one's axis can be absent from an equal envelope
        return hash(tuple(sorted((a, v) for a in self.axes if (v := self.get(a)) != 0)))

    def value(self, ratios: Mapping[str, float]) -> float:
        return max(min(m.value(ratios) for m in g) for g in self.groups)

    def __str__(self) -> str:
        if len(self.groups) == 1:
            return f"min({', '.join(map(str, self.groups[0]))})"
        parts = [str(g[0]) if len(g) == 1 else f"min({', '.join(map(str, g))})" for g in self.groups]
        return f"max({', '.join(parts)})"

    __repr__ = __str__


Scale = Union[Mono, Envelope]


def mono_max(items: Iterable[Scale]) -> Scale | None:
    """The max of scales on every ray (None for no scales)."""
    groups = [g for x in items for g in _groups(x)]
    return _normal(groups) if groups else None


def mono_min(items: Iterable[Scale]) -> Scale | None:
    """The min of scales on every ray (None for no scales): distributed into the max-of-mins form one scale at a time,
    each partial result in normal form. The form can need exponentially many groups (a min of k two-term maxes: up
    to 2^k); the engine's scales have a few."""
    items = list(items)
    if not items:
        return None
    return reduce(lambda x, y: _normal([[*g, *h] for g in _groups(x) for h in _groups(y)]), items[1:],
                  _normal([list(g) for g in _groups(items[0])]))


def ray_label(rates: Mapping[str, Fraction]) -> str:
    """A ray by its integer rates, e.g. "width=1, depth=2"."""
    scale = lcm(*(r.denominator for r in rates.values()))
    ints = {a: int(r * scale) for a, r in rates.items() if r}
    common = gcd(*ints.values())
    return ", ".join(f"{a}={x // common}" for a, x in sorted(ints.items()))


def witness(x: Scale, y: Scale) -> dict[str, Fraction] | None:
    """A ray on which ``x`` exceeds ``y`` (None: x <= y on every ray)."""
    ray = _violation(_groups(x), _groups(y))
    return None if ray is None else dict(ray)


def _groups(x: Scale) -> tuple[tuple[Mono, ...], ...]:
    return x.groups if isinstance(x, Envelope) else ((x,),)


def _sorted(groups) -> tuple[tuple[Mono, ...], ...]:
    """Each group's distinct monomials sorted, and the distinct groups sorted: a form independent of input order."""
    return tuple(sorted({tuple(sorted(set(g), key=_key)) for g in groups}, key=lambda g: [_key(m) for m in g]))


def _key(m: Mono):
    return m.powers


# The most monomials a scale's max-of-mins form may hold before it is reported too complex (`ScaleTooComplex`): every
# derivation of the behaviour dump and the routed blocks needs at most 10. Fixed points over the cone can need
# unboundedly many pieces (a sweep count that varies with the ray), which this bounds instead of iterating them.
MAX_MONOMIALS = 32


def _normal(groups) -> Scale:
    """The max over ``groups`` of their mins, without redundant monomials or groups, as a `Mono` where it is one."""
    groups = _sorted(groups)
    size = sum(map(len, groups))
    if size > MAX_MONOMIALS:
        raise ScaleTooComplex(f"a scale of {size} monomials in {len(groups)} groups (more than {MAX_MONOMIALS}): its "
                              "pieces are not tractable as one piecewise power law; along a ray (`Graph.along`) "
                              "every scale is one power law")
    return _normal_form(groups)


@lru_cache(maxsize=1 << 16)
def _normal_form(groups: tuple[tuple[Mono, ...], ...]) -> Scale:
    reduced = []
    for g in groups:
        g = [m for m in g if not any(o.le(m) and o != m for o in g)]
        for m in list(g):                     # one at a time: two terms can each be redundant given the other
            rest = [o for o in g if o != m]
            if rest and _violation((tuple(rest),), ((m,),)) is None:
                g = rest
        reduced.append(g)
    kept = list(_sorted(reduced))
    singles = [g[0] for g in kept if len(g) == 1]          # cheap first: a group with a member below a monomial
    kept = [g for g in kept if not any(m.le(h) and g != (h,) for m in g for h in singles)]
    changed = True
    while changed:                            # drop groups, then monomials whose removal leaves the max unchanged
        changed = False
        for g in list(kept):
            rest = tuple(h for h in kept if h != g)
            if rest and _violation((g,), rest) is None:
                kept.remove(g)
        for i, g in enumerate(kept):
            for m in g if len(g) > 1 else ():
                fewer = tuple(o for o in g if o != m)
                if _violation((fewer,), tuple(kept)) is None:
                    kept[i] = g = fewer
                    changed = True
        kept = list(_sorted(kept))
    if len(kept) == 1 and len(kept[0]) == 1:
        return kept[0][0]
    envelope = Envelope(tuple(kept))
    linear = Mono.from_dict({a: envelope.get(a) for a in envelope.axes})
    if _same(envelope.groups, ((linear,),)):
        return linear
    if len(kept) > 1 and any(len(g) > 1 for g in kept):
        # its pieces are among its monomials: a concave one is the min of those above it, a convex one the max of
        # those below
        monos = list(dict.fromkeys(m for g in kept for m in g))
        above = tuple(m for m in monos if _violation(envelope.groups, ((m,),)) is None)
        if above and _same(envelope.groups, (above,)):
            return _normal([list(above)])
        below = [(m,) for m in monos if _violation(((m,),), envelope.groups) is None]
        if below and _same(envelope.groups, tuple(below)):
            return _normal([list(g) for g in below])
    return envelope


def _same(f, g) -> bool:
    return _violation(f, g) is None and _violation(g, f) is None


@lru_cache(maxsize=1 << 16)       # results are shared: callers copy a ray before handing it out
def _violation(f, g) -> dict[str, Fraction] | None:
    """A ray on which max-of-mins ``f`` exceeds max-of-mins ``g`` (both as groups), or None. min F > max_k min H_k
    holds at w iff for every k some h in H_k lies below every m of F at w: a linear feasibility problem per choice,
    searched depth first, a partial choice that is already infeasible ending its branch."""
    for group in f:
        # an h that some m of F lies below on every ray can never be chosen
        options = sorted(([h for h in hs if not any(m.le(h) for m in group)] for hs in g), key=len)
        if all(options):
            w = _choose(options, [], group)
            if w is not None:
                return w
    return None


def _choose(options: list[list[Mono]], rows: list[Mono], group) -> dict[str, Fraction] | None:
    for h in options[0]:
        more = rows + [m - h for m in group]
        w = _positive_ray(more)
        if w is not None and len(options) > 1:
            w = _choose(options[1:], more, group)
        if w is not None:
            return w
    return None


def _positive_ray(rows: list[Mono]) -> dict[str, Fraction] | None:
    """A ray w >= 0 with r . w > 0 for every row (exact rational simplex), or None."""
    axes = sorted({a for r in rows for a in r.axes})
    n, m = len(axes), len(rows)
    if any(not r.powers for r in rows):
        return None
    # maximise s over: s - r.w <= 0 (each row), sum w <= 1, s <= 1; w, s >= 0. Columns: w, s, then the slacks.
    table = [[-r.get(a) for a in axes] + [Fraction(1)] + [Fraction(int(i == j)) for j in range(m + 2)] + [Fraction(0)]
             for i, r in enumerate(rows)]
    table.append([Fraction(1)] * n + [Fraction(0)] + [Fraction(int(j == m)) for j in range(m + 2)] + [Fraction(1)])
    table.append([Fraction(0)] * n + [Fraction(1)] + [Fraction(int(j == m + 1)) for j in range(m + 2)] + [Fraction(1)])
    cost = [Fraction(0)] * n + [Fraction(-1)] + [Fraction(0)] * (m + 3)
    basis = list(range(n + 1, n + m + 3))
    while True:
        enter = next((j for j in range(n + m + 3) if cost[j] < 0), None)      # Bland's rule: no cycling
        if enter is None:
            break
        ratios = [(row[-1] / row[enter], basis[i], i) for i, row in enumerate(table) if row[enter] > 0]
        _, _, leave = min(ratios)
        pivot = table[leave][enter]
        table[leave] = [x / pivot for x in table[leave]]
        for i, row in enumerate(table):
            if i != leave and row[enter]:
                factor = row[enter]
                table[i] = [x - factor * y for x, y in zip(row, table[leave])]
        factor = cost[enter]
        cost = [x - factor * y for x, y in zip(cost, table[leave])]
        basis[leave] = enter
    values = {basis[i]: row[-1] for i, row in enumerate(table)}
    if values.get(n, Fraction(0)) <= 0:
        return None
    return {a: values[j] for j, a in enumerate(axes) if values.get(j)}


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
    """``const + sum(coeff * var)``, with a scale-valued (`Mono` or `Envelope`) constant and variables."""

    const: Scale = ONE
    coeffs: tuple[tuple[Var, Fraction], ...] = ()

    @staticmethod
    def var(v: Var) -> "Affine":
        return Affine(ONE, ((v, Fraction(1)),))

    @staticmethod
    def _make(const: Scale, coeffs: Mapping[Var, Fraction]) -> "Affine":
        items = tuple(sorted(((v, c) for v, c in coeffs.items() if c != 0), key=lambda vc: (vc[0].kind, vc[0].owner)))
        return Affine(const, items)

    def __add__(self, other):
        if isinstance(other, (Mono, Envelope)):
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
        terms = [str(self.const)] if self.const != ONE or not self.coeffs else []
        terms += [(str(v) if c == 1 else f"{c}*{v}") for v, c in self.coeffs]
        return " + ".join(terms)

    __repr__ = __str__
