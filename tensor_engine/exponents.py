"""Symbolic scaling exponents.

``Envelope`` represents max-of-min piecewise exponents on nonnegative scaling
rays; arithmetic and comparisons preserve that representation.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache, reduce
from math import gcd, lcm
from operator import attrgetter
from typing import Iterable, Mapping, Union

from .errors import ScaleTooComplex

Number = Union[int, Fraction, str]

# Short names used when printing exponents.
AXIS_SYMBOLS = {"width": "n", "depth": "L", "batch": "B", "tokens": "D"}


ZERO = Fraction(0)
_MAX_HOOK: ContextVar = ContextVar("mono_max_hook", default=None)


@contextmanager
def maxes_reported(hook):
    """Inside the block `Mono.max` returns ``hook(self, other, result)`` (`claims.attainment.Symbolic` records the
    rule's own maxes)."""
    token = _MAX_HOOK.set(hook)
    try:
        yield
    finally:
        _MAX_HOOK.reset(token)


def frac(x: Number) -> Fraction:
    return x if isinstance(x, Fraction) else Fraction(x)


def _cached_hash(cls):
    """Compute the hash once per instance (frozen values never change); the cache stays out of copies and pickles."""
    compute = cls.__hash__

    def __hash__(self):
        try:
            return self._hash
        except AttributeError:
            object.__setattr__(self, "_hash", h := compute(self))
            return h

    cls.__hash__ = __hash__
    cls.__getstate__ = lambda self: {k: v for k, v in self.__dict__.items() if k != "_hash"}
    return cls


@_cached_hash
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
        return next((p for a, p in self.powers if a == axis), ZERO)

    def at(self, rates: Mapping[str, Fraction]) -> Fraction:
        """The exponent along the ray on which each given axis's log-size grows at its rate (the others fixed)."""
        return sum((p * rates[a] for a, p in self.powers if a in rates), ZERO)

    @property
    def axes(self) -> set[str]:
        return {a for a, _ in self.powers}

    def __add__(self, other):
        if isinstance(other, Mono):
            return _combine(self, other, 1)
        if isinstance(other, Envelope):
            return other + self
        return NotImplemented

    def __sub__(self, other):
        if isinstance(other, Mono):
            return _combine(self, other, -1)
        if isinstance(other, Envelope):
            return -other + self
        return NotImplemented

    @lru_cache(maxsize=1 << 16)        # pure in the immutable monomial
    def __neg__(self) -> "Mono":
        return Mono(tuple((a, -p) for a, p in self.powers))

    def __mul__(self, k: Number) -> "Mono":
        k = frac(k)
        return _scaled(self, k) if k else ONE

    __rmul__ = __mul__

    def __truediv__(self, k: Number) -> "Mono":
        return self * (1 / frac(k))

    def max(self, other: "Scale") -> "Scale":
        """The scale of a sum of the two: their max on every ray."""
        out = mono_max((self, other))
        hook = _MAX_HOOK.get()
        return out if hook is None else hook(self, other, out)

    def min(self, other: "Scale") -> "Scale":
        return mono_min((self, other))

    def le(self, other: "Scale") -> bool:
        """At most ``other`` on every ray."""
        if isinstance(other, Envelope):
            return _violation(_groups(self), other.groups) is None
        mine, theirs = dict(self.powers), dict(other.powers)
        return all(mine.get(a, ZERO) <= theirs.get(a, ZERO) for a in mine.keys() | theirs.keys())

    def strictly_below(self, other: "Mono") -> bool:
        """Grows strictly slower than ``other`` along every axis either grows on (and one does): the literal comparison
        holds once those sizes have grown past the constants. Equal exponents leave it to sizes no exponent reads."""
        axes = self.axes | other.axes
        return bool(axes) and all(self.get(axis) < other.get(axis) for axis in axes)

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
_POWERS = attrgetter("powers")


@lru_cache(maxsize=1 << 16)            # pure in the immutable operands and the sign
def _combine(x: Mono, y: Mono, sign: int) -> Mono:
    """``x + sign * y`` per axis: a merge of the two sorted power lists."""
    a, b = x.powers, y.powers
    out = []
    i = j = 0
    while i < len(a) and j < len(b):
        (ax, p), (bx, q) = a[i], b[j]
        if ax < bx:
            out.append(a[i])
            i += 1
        elif bx < ax:
            out.append((bx, q if sign > 0 else -q))
            j += 1
        else:
            s = p + q if sign > 0 else p - q
            if s:
                out.append((ax, s))
            i += 1
            j += 1
    out.extend(a[i:])
    out.extend((bx, q if sign > 0 else -q) for bx, q in b[j:])
    return Mono(tuple(out))


@lru_cache(maxsize=1 << 16)            # pure in the immutable monomial and the (nonzero) factor
def _scaled(x: Mono, k: Fraction) -> Mono:
    return Mono(tuple((a, p * k) for a, p in x.powers))


@_cached_hash
@dataclass(frozen=True, eq=False)
class Envelope:
    """A piecewise exponent represented as a max of minima of monomials."""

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
            return normal([[a + b for a in g for b in h] for g, h in _summands(self.groups, other.groups)])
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
        return isinstance(other, Envelope) and (self.groups == other.groups or self.le(other) and other.le(self))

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


def exact_key(v):
    """``v`` (a `Scale`, or a list of them) as a key of its representation: `Envelope` equality is semantic, so equal
    envelopes can print differently."""
    if isinstance(v, list):
        return tuple(map(exact_key, v))
    return (Envelope, v.groups) if isinstance(v, Envelope) else v


def mono_max(items: Iterable[Scale]) -> Scale | None:
    """The max of scales on every ray (None for no scales)."""
    groups = [g for x in items for g in _groups(x)]
    if not groups:
        return None
    if all(len(g) == 1 for g in groups) and len(set(groups)) == 1:     # one distinct monomial: nothing to reduce
        return groups[0][0]
    return normal(groups)


def leading(sizes: list[Mono], what: str) -> Mono:
    """Leading order of sum_i N^size_i: the largest size on every ray, which must be one of them (sizes growing along
    different axes have no single leading one: their sum is an envelope, which one dim cannot carry)."""
    largest = mono_max(sizes)
    if largest not in sizes:
        raise ValueError(f"{what}: no part dominates the size ({', '.join(map(str, sizes))})")
    return largest


def mono_min(items: Iterable[Scale]) -> Scale | None:
    """The min of scales on every ray (None for no scales): distributed into the max-of-mins form one scale at a time,
    each partial result in normal form. The form can need exponentially many groups (a min of k two-term maxes: up
    to 2^k); the engine's scales have a few."""
    items = list(items)
    if not items:
        return None
    return reduce(lambda x, y: normal([[*g, *h] for g in _groups(x) for h in _groups(y)]), items[1:],
                  normal([list(g) for g in _groups(items[0])]))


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
    return tuple(sorted({tuple(sorted(set(g), key=_POWERS)) for g in groups}, key=lambda g: [m.powers for m in g]))


# Every derivation of the behaviour dump, routed blocks and frontier replicas needs at most 10 monomials.
MAX_MONOMIALS = 32


def normal(groups) -> Scale:
    """The max over ``groups`` of their mins, without redundant monomials or groups, as a `Mono` where it is one."""
    return _reduced(_sorted(groups))


@lru_cache(maxsize=1 << 16)
def _reduced(groups: tuple[tuple[Mono, ...], ...]) -> Scale:
    groups = tuple(tuple(m for m in g if not any(o.le(m) and o != m for o in g)) for g in groups)
    groups = _sorted(groups)
    singles = [g[0] for g in groups if len(g) == 1]
    groups = tuple(g for g in groups if not any(m.le(h) and g != (h,) for m in g for h in singles))
    result = _normal_form(groups)
    reduced_size = sum(map(len, _groups(result)))
    if reduced_size > MAX_MONOMIALS:
        raise ScaleTooComplex(f"a reduced scale of {reduced_size} monomials (more than {MAX_MONOMIALS})")
    return result


@lru_cache(maxsize=1 << 16)
def _normal_form(groups: tuple[tuple[Mono, ...], ...]) -> Scale:
    """Return an irredundant sorted form; the representation is not proven unique. Every group or monomial dropped is
    one whose removal `_violation` proves leaves the max unchanged on every ray, so the value is exact."""
    reduced = []
    for g in groups:
        g = [m for m in g if not any(o.le(m) and o != m for o in g)]
        for m in list(g):                     # one at a time: two terms can each be redundant given the other
            rest = [o for o in g if o != m]
            if rest and _violation((tuple(rest),), ((m,),)) is None:
                g = rest
        reduced.append(g)
    kept = []
    for g in sorted(_sorted(reduced), key=len):
        # insertion: kept stays irredundant with the max of the groups seen, so each check is against the kept groups
        # only, not all of them
        if kept and _violation((g,), tuple(kept)) is None:
            continue
        for h in list(kept):
            if _violation((h,), tuple(o for o in kept + [g] if o != h)) is None:
                kept.remove(h)
        kept.append(g)
    kept = list(_sorted(kept))
    changed = True
    while changed:                            # drop monomials whose removal leaves the max unchanged, then groups
        changed = False
        for i, g in enumerate(kept):
            for m in g:
                fewer = tuple(o for o in g if o != m)
                if fewer and _violation((fewer,), tuple(kept)) is None:
                    kept[i] = g = fewer
                    changed = True
        for g in list(kept) if changed else ():
            rest = tuple(h for h in kept if h != g)
            if rest and _violation((g,), rest) is None:
                kept.remove(g)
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
            return normal([list(above)])
        below = [(m,) for m in monos if _violation(((m,),), envelope.groups) is None]
        if below and _same(envelope.groups, tuple(below)):
            return normal([list(g) for g in below])
    return envelope


def _same(f, g) -> bool:
    return _violation(f, g) is None and _violation(g, f) is None


@lru_cache(maxsize=1 << 16)       # results are shared: callers must not mutate a ray
def _violation(f, g) -> dict[str, Fraction] | None:
    """Return a nonnegative ray where f > g, or None."""
    for group in f:
        # an h that some m of F lies below on every ray is never below min F
        options = [(group, [h for h in hs if not any(m.le(h) for m in group)]) for hs in g]
        w = _search(options)
        if w is not None:
            return w
    return None


@lru_cache(maxsize=1 << 16)
def _summands(f, g) -> list[tuple[tuple[Mono, ...], tuple[Mono, ...]]]:
    """Return group pairs that attain f + g on an open set of rays."""
    def options(groups):
        return {group: [(group, [h for h in hs if not any(m.le(h) and m != h for m in group)])
                        for hs in groups if hs != group] for group in groups}
    first, second = options(f), options(g)
    return [(a, b) for a in f for b in g if _search(first[a] + second[b]) is not None]


def _search(options: list[tuple[tuple[Mono, ...], list[Mono]]]) -> dict[str, Fraction] | None:
    """A ray where every (F, H) of ``options`` has a strict minimiser h of H with h < m (or h = m) for each m of F."""
    if not all(hs for _, hs in options):
        return None
    return _choose(sorted(options, key=lambda o: len(o[1])), (), None) if options else {}


def _choose(options, rows: tuple[Mono, ...], ray) -> dict[str, Fraction] | None:
    (group, first), rest = options[0], options[1:]
    for h in first:
        new = [m - h for m in group if m != h] + [o - h for o in first if o != h]
        # the parent's ray serves where it already lies in this cone
        w = ray if ray is not None and all(r.at(ray) > 0 for r in new) else _positive_ray(rows + tuple(new))
        if w is not None and rest:
            w = _choose(rest, rows + tuple(new), w)
        if w is not None:
            return w
    return None


# a DeepSeek derivation makes 16k distinct keys; results are shared: callers must not mutate a ray
@lru_cache(maxsize=1 << 14)
def _positive_ray(rows: tuple[Mono, ...]) -> dict[str, Fraction] | None:
    """Return a nonnegative ray positive on every row, or None."""
    if any(not r.powers for r in rows):
        return None
    if not rows:
        return {}
    axes = sorted({a for r in rows for a in r.axes})
    n, m = len(axes), len(rows)
    scale = lcm(*(p.denominator for r in rows for _, p in r.powers))
    ints = [[int(r.get(a) * scale) for a in axes] for r in rows]
    shift = max(1, 1 - min(map(min, ints)))
    table = [[ints[i][j] + shift for i in range(m)] + [int(k == j) for k in range(n)] + [1] for j in range(n)]
    table.append([-1] * m + [0] * (n + 1))                                    # the objective row
    basis = list(range(m, m + n))
    divisor = 1                                                               # the entries are over the last pivot
    while True:
        enter = next((j for j in range(m + n) if table[n][j] < 0), None)      # Bland's rule: no cycling
        if enter is None:
            break
        leave, num, den = None, 0, 1                                          # the least ratio, then the least basis
        for i in range(n):
            if table[i][enter] > 0:
                gap = table[i][-1] * den - num * table[i][enter]
                if leave is None or gap < 0 or (gap == 0 and basis[i] < basis[leave]):
                    leave, num, den = i, table[i][-1], table[i][enter]
        pivot_row, pivot = table[leave], table[leave][enter]
        for i, row in enumerate(table):
            if i != leave:
                factor = row[enter]
                table[i] = [(x * pivot - factor * y) // divisor for x, y in zip(row, pivot_row)]
        divisor = pivot
        basis[leave] = enter
    duals = table[n][m:m + n]
    w = {a: Fraction(x, sum(duals)) for a, x in zip(axes, duals) if x}
    if all(r.at(w) > 0 for r in rows):
        return w
    y = {basis[i]: table[i][-1] for i in range(n) if basis[i] < m}
    if not y or any(sum(ints[i][j] * v for i, v in y.items()) > 0 for j in range(n)):
        raise ArithmeticError(f"the ray search over {rows} found neither a ray nor a certificate")
    return None


@_cached_hash
@dataclass(frozen=True)
class Var:
    """An unknown exponent, e.g. ``Var("sigma", "W_in")``."""

    kind: str
    owner: str

    def __str__(self) -> str:
        return f"{self.kind}[{self.owner}]"

    __repr__ = __str__


_VAR_ORDER = attrgetter("kind", "owner")


@_cached_hash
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
        return Affine(const, tuple((v, coeffs[v]) for v in sorted(coeffs, key=_VAR_ORDER) if coeffs[v]))

    def __add__(self, other):
        if isinstance(other, (Mono, Envelope)):
            return Affine(self.const + other, self.coeffs)
        if isinstance(other, Affine):
            return _combined(self, other, 1)
        return NotImplemented

    __radd__ = __add__

    def __neg__(self) -> "Affine":
        return Affine._make(-self.const, {v: -c for v, c in self.coeffs})

    def __sub__(self, other):
        if isinstance(other, Affine):
            return _combined(self, other, -1)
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


def _ascending(keys: list) -> bool:
    return all(k < l for k, l in zip(keys, keys[1:]))


def _combined(x: Affine, y: Affine, sign: int) -> Affine:
    """``x + sign * y``: a merge of the coefficient lists (`Affine._make` keeps them sorted by variable)."""
    a, b = x.coeffs, y.coeffs
    keys_a = [_VAR_ORDER(v) for v, _ in a]
    keys_b = [_VAR_ORDER(v) for v, _ in b]
    const = x.const + y.const if sign > 0 else x.const - y.const
    if not (_ascending(keys_a) and _ascending(keys_b)):     # a hand-built `Affine` (repeats, disorder): `_make` sorts
        # x - y is x + (-y): `Affine.__neg__` keeps a repeated variable's last coefficient
        terms = b if sign > 0 else tuple({v: -c for v, c in b}.items())
        coeffs = dict(a)
        for v, c in terms:
            coeffs[v] = coeffs.get(v, 0) + c
        return Affine._make(const, coeffs)
    out = []
    i = j = 0
    while i < len(a) and j < len(b):
        if keys_a[i] == keys_b[j]:
            c = a[i][1] + b[j][1] if sign > 0 else a[i][1] - b[j][1]
            if c:
                out.append((a[i][0], c))
            i += 1
            j += 1
        elif keys_a[i] < keys_b[j]:
            out.append(a[i])
            i += 1
        else:
            out.append((b[j][0], b[j][1] if sign > 0 else -b[j][1]))
            j += 1
    out.extend(a[i:])
    out.extend((v, c if sign > 0 else -c) for v, c in b[j:])
    return Affine(const, tuple(item for item in out if item[1]))
