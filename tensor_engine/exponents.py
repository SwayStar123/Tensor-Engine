"""Symbolic scaling exponents.

``Envelope`` represents max-of-min piecewise exponents on nonnegative scaling
rays; arithmetic and comparisons preserve that representation.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache, reduce, wraps
from math import gcd, lcm
from itertools import product
from operator import attrgetter
from urllib.parse import quote
from typing import Annotated, Collection, Iterable, Mapping, Union

from . import certified
from .checks import Record
from .fork_locks import fork_held
from .errors import DerivationError, OpenBranchConstants, ScaleTooComplex, SearchExhausted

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


def maxes_hooked() -> bool:
    """Whether a `maxes_reported` block is open."""
    return _MAX_HOOK.get() is not None


def frac(x: Number) -> Fraction:
    return x if isinstance(x, Fraction) else Fraction(x)


_SWEPT: ContextVar[frozenset[str]] = ContextVar("swept_axes", default=frozenset())
_MESSAGE: ContextVar[bool] = ContextVar("message", default=False)
_EXACT: ContextVar[bool] = ContextVar("exact", default=False)
_FREE: ContextVar[frozenset[str]] = ContextVar("free_axes", default=frozenset())


class NotUniform(Exception):
    """A read of a scale carrying a swept axis (`swept`) whose answer can differ between the axis's slices."""


@contextmanager
def swept(axes: Iterable[str]):
    """Reads of scales carrying one of ``axes`` (or an enclosing call's) checked to answer alike on every slice of
    them (`_read`; comparisons, axes, powers, float values, hashes, text outside a `message`), and envelopes formed
    from such scales refused (`_unswept`): a slice is the ray (r, t g(r)) of the extended axes for a ray r of the
    others, t >= 0 and a monomial g >= 0 on every ray."""
    token = _SWEPT.set(_SWEPT.get() | frozenset(axes))
    try:
        yield
    finally:
        _SWEPT.reset(token)


@contextmanager
def unswept(axes: Iterable[str]):
    """Reads inside unchecked along ``axes`` (a caller's branch whose every answer is exact on every slice)."""
    token = _SWEPT.set(_SWEPT.get() - frozenset(axes))
    try:
        yield
    finally:
        _SWEPT.reset(token)


@contextmanager
def free(axes: Iterable[str]):
    """`swept` along ``axes`` whose slices are (r, s(r)) for any scale s >= 0, envelopes formed from them allowed: a
    slice of such an envelope can be a monomial or another envelope, so telling `Mono` from `Envelope` on a scale
    carrying one of ``axes`` raises `NotUniform` (`is_mono`; the other reads are guarded as in `swept`)."""
    axes = frozenset(axes)
    token = _FREE.set(_FREE.get() | axes)
    try:
        with swept(axes):
            yield
    finally:
        _FREE.reset(token)


_FREE_BUDGET: ContextVar[bool] = ContextVar("free_budget", default=False)


@contextmanager
def free_budget():
    """Scales formed inside take a `free` block's budget (`MAX_MONOMIALS`): the solve of the map such a block computed
    (`solve._least_fixed_point`), whose scales are as large."""
    token = _FREE_BUDGET.set(True)
    try:
        yield
    finally:
        _FREE_BUDGET.reset(token)


@dataclass
class _Steps:
    """The steps (`_choose` branches) the normal-form searches have taken in this context, counted alike whether a
    result is computed or replayed from a cache (`metered`, `rule_memo.Logs`), and the count past which a
    `search_budget` refuses them (with its message)."""
    taken: int = 0
    limit: int | None = None
    why: str = ""


_STEPS: ContextVar[_Steps | None] = ContextVar("steps", default=None)


def _counter() -> _Steps:
    counter = _STEPS.get()
    if counter is None:
        counter = _Steps()
        _STEPS.set(counter)
    return counter


def _steps() -> int:
    counter = _STEPS.get()
    return 0 if counter is None else counter.taken


def search_steps_remaining() -> int | None:
    """The active search budget's remaining allowance, or None without a limit."""
    counter = _STEPS.get()
    return None if counter is None or counter.limit is None else counter.limit - counter.taken


def _spend(steps: int) -> None:
    counter = _counter()
    counter.taken += steps
    if counter.limit is not None and counter.taken > counter.limit:
        raise SearchExhausted(counter.why)


@contextmanager
def search_budget(steps: int):
    """The normal-form searches inside take at most ``steps`` steps between them (and an enclosing budget's rest), else
    `SearchExhausted` naming the budget that binds: a function of the computation alone (`_Steps`)."""
    counter = _counter()
    outer = counter.limit, counter.why
    if outer[0] is None or counter.taken + steps < outer[0]:
        counter.limit, counter.why = counter.taken + steps, f"the normal-form searches took more than {steps} steps"
    try:
        yield
    finally:
        counter.limit, counter.why = outer


@contextmanager
def unmetered():
    """The searches inside are charged to no `search_budget` and refused by none (a check that is no part of the
    computation, `rule_memo._Entry.holds`)."""
    counter = _counter()
    taken, limit = counter.taken, counter.limit
    counter.limit = None
    try:
        yield
    finally:
        counter.taken, counter.limit = taken, limit


def metered(maxsize: int):
    """`lru_cache` whose hits charge the steps (`_spend`) their computation took, so a `search_budget` reads a cached
    search as its computation."""
    def decorate(f):
        @lru_cache(maxsize=maxsize)
        def cached(*args):
            start = _steps()
            result = f(*args)
            return result, _steps() - start

        @wraps(f)
        def run(*args):
            start = _steps()
            result, steps = cached(*args)
            if _steps() == start:       # read from the cache (or computed with no step): charge its steps
                _spend(steps)
            return result
        run.cache_info, run.cache_clear = cached.cache_info, cached.cache_clear
        return run
    return decorate


_BUDGET: ContextVar[int | None] = ContextVar("budget", default=None)


def scale_context_key() -> tuple:
    """Key `_BUDGET`, `_FREE_BUDGET`, `_SWEPT`, `_FREE`, `_EXACT`, `_MESSAGE`, and `_STEPS`' active budget message.
    Replay checks `search_steps_remaining()` and bypasses `_MAX_HOOK` via `maxes_hooked()`."""
    counter = _STEPS.get()
    search = None if counter is None or counter.limit is None else counter.why
    return (MAX_MONOMIALS, _BUDGET.get(), _FREE_BUDGET.get(), _SWEPT.get(), _FREE.get(), _EXACT.get(), _MESSAGE.get(),
            search, tuple(AXIS_SYMBOLS.items()))


@contextmanager
def budget(monomials: int):
    """Scales formed inside hold at most ``monomials`` monomials (and at most the cap): a reader that can lower its
    reading to fit (`provenance._relative`) is refused earlier."""
    token = _BUDGET.set(monomials)
    try:
        yield
    finally:
        _BUDGET.reset(token)


def freed() -> frozenset[str]:
    """The axes `free` here."""
    return _FREE.get()


def is_mono(x) -> bool:
    """Whether ``x`` is a `Mono`: outside this module the engine's one way to tell it from an `Envelope` (a test
    checks), refused (`NotUniform`) on a scale carrying a `free` axis, whose slices can be either."""
    if isinstance(x, (Mono, Envelope)) and _FREE.get() & _carried(x):
        with message():
            raise NotUniform(f"a type test of {x} along the free axes {sorted(_FREE.get())}")
    return isinstance(x, Mono)


def same_type(a, b) -> bool:
    """Whether ``a`` and ``b`` have one type: a structural comparison's type test, refused as `is_mono` is on a scale."""
    return is_mono(a) == is_mono(b) and type(a) is type(b)


def is_envelope(x) -> bool:
    """Whether ``x`` is an `Envelope`, refused as `is_mono` is."""
    return isinstance(x, (Mono, Envelope)) and not is_mono(x)


def sweeping() -> frozenset[str]:
    """The axes swept here (`swept`)."""
    return _SWEPT.get()


@contextmanager
def message():
    """Scales printed inside fill a message that no branch reads (an issue's text): not a read (`swept`)."""
    token = _MESSAGE.set(True)
    try:
        yield
    finally:
        _MESSAGE.reset(token)


def _exact(f):
    """``f`` as this module's exact arithmetic, whose reads hold on every ray of the swept axes too: unguarded (`_read`).
    Only internals take it; one returning a read to its caller leaves the caller to guard it."""
    @wraps(f)
    def run(*args):
        if not _SWEPT.get() or _EXACT.get():
            return f(*args)
        token = _EXACT.set(True)
        try:
            return f(*args)
        finally:
            _EXACT.reset(token)
    return run


def _read(answer, *operands, by_difference: bool = True):
    """``answer`` of a read of ``operands`` while axes are swept. Outside `_exact` internals, a read of a scale carrying
    a swept axis raises `NotUniform` unless the answer is the same on every slice: True (it holds on every ray, so on
    every slice), or, ``by_difference`` (a comparison of values on rays), two operands differing by a scale free of the
    swept axes (their slices differ by it alone)."""
    if _EXACT.get():
        return answer
    axes = _SWEPT.get()
    if not any(axes & _carried(x) for x in operands):
        return answer
    if answer is True:
        return answer
    if by_difference and len(operands) == 2 and all(isinstance(x, (Mono, Envelope)) for x in operands) and not (
            axes & _carried(operands[0] - operands[1])):
        return answer
    with message():
        raise NotUniform(f"a read of {', '.join(map(str, operands))} along the swept axes {sorted(axes)}")


def _carried(x) -> set[str]:
    """The axes a scale (or an `Affine`'s constant) carries, none for other values (raw: `_read`'s own test)."""
    x = x.const if isinstance(x, Affine) else x
    return {a for g in _groups(x) for m in g for a, _ in m._powers} if isinstance(x, (Mono, Envelope)) else set()


def cached_hash(cls):
    """Compute the hash once per instance (frozen values never change); the cache stays out of copies and pickles."""
    compute = cls.__hash__

    def __hash__(self):
        if _SWEPT.get():
            _read(None, self)       # a container's keys can coincide on a slice of the swept axes and not elsewhere
        try:
            return self._hash
        except AttributeError:
            object.__setattr__(self, "_hash", h := compute(self))
            return h

    cls.__hash__ = __hash__
    cls.__getstate__ = lambda self: {k: v for k, v in self.__dict__.items() if k != "_hash"}
    return cls


@cached_hash
@dataclass(frozen=True)
class Mono:
    """A monomial in the scaling axes, e.g. width^(1/2). Zero exponents are dropped."""

    _powers: tuple[tuple[str, Fraction], ...] = ()

    @staticmethod
    def of(**powers: Number) -> "Mono":
        return Mono.from_dict(powers)

    @staticmethod
    def from_dict(powers: Mapping[str, Number]) -> "Mono":
        items = ((axis, frac(p)) for axis, p in powers.items())
        return Mono(tuple(sorted((a, p) for a, p in items if p != 0)))

    def __eq__(self, other):
        if other.__class__ is not Mono:
            return NotImplemented
        equal = self._powers == other._powers
        return _read(equal, self, other) if _SWEPT.get() else equal

    @property
    def powers(self) -> tuple[tuple[str, Fraction], ...]:
        return _read(self._powers, self) if _SWEPT.get() else self._powers

    def get(self, axis: str) -> Fraction:
        power = next((p for a, p in self._powers if a == axis), ZERO)
        return _read(power, self) if _SWEPT.get() else power

    def at(self, rates: Mapping[str, Fraction]) -> Fraction:
        """The exponent along the ray on which each given axis's log-size grows at its rate (the others fixed)."""
        exponent = sum((p * rates[a] for a, p in self._powers if a in rates), ZERO)
        return _read(exponent, self) if _SWEPT.get() else exponent

    @property
    def axes(self) -> set[str]:
        axes = {a for a, _ in self._powers}
        return _read(axes, self) if _SWEPT.get() else axes

    def __add__(self, other):
        if isinstance(other, Mono):
            return _combine(self._powers, other._powers, 1)
        if isinstance(other, Envelope):
            return other + self
        return NotImplemented

    def __sub__(self, other):
        if isinstance(other, Mono):
            return _combine(self._powers, other._powers, -1)
        if isinstance(other, Envelope):
            return -other + self
        return NotImplemented

    def __neg__(self) -> "Mono":
        return _negated(self._powers)

    def __mul__(self, k: Number) -> "Mono":
        k = frac(k)
        return _scaled(self._powers, k) if k else ONE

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
            below = _violation(_groups(self), other.groups) is None
        else:
            below = _powers_le(self._powers, other._powers)
        return _read(below, self, other) if _SWEPT.get() else below

    def strictly_below(self, other: "Mono") -> bool:
        """Grows strictly slower than ``other`` along every axis either grows on (and one does): the literal comparison
        holds once those sizes have grown past the constants. Equal exponents leave it to sizes no exponent reads."""
        if _SWEPT.get():
            _read(None, self, other, by_difference=False)  # strict on every ray, not at t = 0: refused on any slice
        mine, theirs = dict(self._powers), dict(other._powers)
        axes = mine.keys() | theirs.keys()
        return bool(axes) and all(mine.get(a, ZERO) < theirs.get(a, ZERO) for a in axes)

    def value(self, ratios: Mapping[str, float | Fraction], scale: float | Fraction = 1) -> float:
        """``scale`` times the factor at concrete axis ratios (``{"width": Fraction(4096, 256)}``; a float is read as
        the rational it is), rounded once (`certified.product`)."""
        if _SWEPT.get():
            _read(None, self)
        return certified.times(scale, self.power_terms(ratios))

    def factor(self, ratios: Mapping[str, float | Fraction]) -> float:
        """`value` at a build's ``ratios``, an axis they leave out at its base (1)."""
        return self.value({axis: ratios.get(axis, 1) for axis in self.axes})

    def count(self, ratios: Mapping[str, float | Fraction], base: int) -> int:
        """``base`` times the factor at ``ratios`` rounded to an integer, exactly (`certified.nearest_integer`)."""
        if _SWEPT.get():
            _read(None, self)
        return certified.nearest_integer(self.power_terms(ratios, base)) if base else 0

    def power_terms(self, ratios: Mapping[str, float | Fraction], scale: float | Fraction = 1) -> list[certified.Term]:
        """``scale`` (> 0) times the factor at ``ratios`` as `certified` factors x^g."""
        if _SWEPT.get():
            _read(None, self)
        return [(Fraction(scale), Fraction(1))] + [(Fraction(ratios[a]), p) for a, p in self._powers]

    def __str__(self) -> str:
        if _SWEPT.get() and not _MESSAGE.get():
            _read(None, self)       # text differs between slices: only a `message` may print a swept scale
        if not self._powers:
            return "1"
        parts = []
        for axis, p in self._powers:
            sym = AXIS_SYMBOLS.get(axis, axis)
            parts.append(sym if p == 1 else f"{sym}^{p}" if p.denominator == 1 else f"{sym}^({p})")
        return " ".join(parts)

    __repr__ = __str__


ONE = Mono()
_POWERS = attrgetter("_powers")


def _powers_le(mine: tuple[tuple[str, Fraction], ...], theirs: tuple[tuple[str, Fraction], ...]) -> bool:
    """Every axis's power in ``mine`` at most its power in ``theirs`` (absent: 0), compared as integer cross products."""
    rest = dict(theirs)
    for a, p in mine:
        q = rest.pop(a, ZERO)
        if p.numerator * q.denominator > q.numerator * p.denominator:
            return False
    return all(q.numerator >= 0 for q in rest.values())


@lru_cache(maxsize=1 << 16)            # pure in the power lists (raw: unguarded keys) and the sign
def _combine(a, b, sign: int) -> Mono:
    """``a + sign * b`` per axis: a merge of the two sorted power lists."""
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


@lru_cache(maxsize=1 << 16)            # pure in the power list
def _negated(powers) -> Mono:
    return Mono(tuple((a, -p) for a, p in powers))


@lru_cache(maxsize=1 << 16)            # pure in the power list and the (nonzero) factor
def _scaled(powers, k: Fraction) -> Mono:
    return Mono(tuple((a, p * k) for a, p in powers))


@cached_hash
@dataclass(frozen=True, eq=False)
class Envelope:
    """A piecewise exponent represented as a max of minima of monomials."""

    groups: tuple[tuple[Mono, ...], ...]

    def at(self, rates: Mapping[str, Fraction]) -> Fraction:
        exponent = max(min(m.at(rates) for m in g) for g in self.groups)
        return _read(exponent, self) if _SWEPT.get() else exponent

    def get(self, axis: str) -> Fraction:
        """The exponent along ``axis`` alone."""
        exponent = self.at({axis: Fraction(1)})
        return _read(exponent, self) if _SWEPT.get() else exponent

    @property
    def axes(self) -> set[str]:
        axes = {a for g in self.groups for m in g for a in m.axes}
        return _read(axes, self) if _SWEPT.get() else axes

    @property
    def kind(self) -> str:
        """"min" or "max" for a min or a max of monomials (`terms`); other envelopes have neither."""
        if _SWEPT.get():
            _read(None, self)
        if len(self.groups) == 1:
            return "min"
        if all(len(g) == 1 for g in self.groups):
            return "max"
        raise ValueError(f"{self} is neither a min nor a max of power laws")

    @property
    def terms(self) -> tuple[Mono, ...]:
        terms = self.groups[0] if self.kind == "min" else tuple(g[0] for g in self.groups)
        return _read(terms, self) if _SWEPT.get() else terms

    def __add__(self, other):
        if isinstance(other, Mono):
            if _SWEPT.get():
                _unswept(((other,),))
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
        below = _violation(self.groups, _groups(other)) is None
        return _read(below, self, other) if _SWEPT.get() else below

    def __eq__(self, other) -> bool:
        equal = isinstance(other, Envelope) and (self.groups == other.groups or self.le(other) and other.le(self))
        return _read(equal, self, other) if _SWEPT.get() else equal

    def __hash__(self) -> int:
        # the nonzero values on the coordinate rays: a zero one's axis can be absent from an equal envelope
        return hash(tuple(sorted((a, v) for a in self.axes if (v := self.get(a)) != 0)))

    def value(self, ratios: Mapping[str, float | Fraction], scale: float | Fraction = 1) -> float:
        """`Mono.value`'s of the max of mins: rounding is monotone, so the extremes of the rounded pieces are exact."""
        if scale < 0:
            return -self.value(ratios, -scale)
        result = max(min(m.value(ratios, scale) for m in g) for g in self.groups)
        return _read(result, self) if _SWEPT.get() else result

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


@_exact
def mono_max(items: Iterable[Scale]) -> Scale | None:
    """The max of scales on every ray (None for no scales)."""
    groups = [g for x in items for g in _groups(x)]
    if not groups:
        return None
    if all(len(g) == 1 for g in groups) and len(set(groups)) == 1:     # one distinct monomial: nothing to reduce
        return groups[0][0]
    return normal(groups)


@_exact
def leading(sizes: list[Mono], what: str) -> Mono:
    """Leading order of sum_i N^size_i: the largest size on every ray, which must be one of them (sizes growing along
    different axes have no single leading one: their sum is an envelope, which one dim cannot carry)."""
    largest = mono_max(sizes)
    if largest not in sizes:        # an envelope: refused already where the sizes carry a swept axis (`normal`)
        raise DerivationError(f"{what}: no part dominates the size ({', '.join(map(str, sizes))})")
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
    # Delimiters in an axis label cannot alias a different ray's support.
    return ", ".join(f"{quote(a, safe='')}={x // common}" for a, x in sorted(ints.items()))


def witness(x: Scale, y: Scale) -> dict[str, Fraction] | None:
    """A ray on which ``x`` exceeds ``y`` (None: x <= y on every ray)."""
    ray = _violation(_groups(x), _groups(y))
    if _SWEPT.get():
        _read(ray is None, x, y)        # monomials differing by d: the ray, found on the axes of d, is alike too
    return None if ray is None else dict(ray)


def nonnegative_ray(x: Scale, axes: Collection[str], growing: Mono | None = None
                    ) -> Annotated[dict[str, Fraction] | None, Record]:
    """A nonzero nonnegative ray with x >= 0, on which the size ``growing`` grows if given. LP proposals are checked
    at exact rational rates."""
    from .lp import Inexact, Polyhedron, rational_point
    axes = tuple(sorted(set(axes) | x.axes | (set() if growing is None else growing.axes)))
    if not axes:
        return None
    zero, one = Fraction(0), Fraction(1)
    total = dict.fromkeys(range(len(axes)), one)     # the ray's normalisation: total . rates = 1
    if growing is not None:
        total = {i: growing.get(axis) for i, axis in enumerate(axes) if growing.get(axis)}
        if not total:
            return None
    nonnegative = [({i: -one}, zero) for i in range(len(axes))]
    for group in _groups(x):
        rows = nonnegative + [({i: -m.get(axis) for i, axis in enumerate(axes) if m.get(axis)}, zero)
                              for m in group]
        proposed = Polyhedron(rows, len(axes)).maximize({}, equalities=[(total, one)])
        if not proposed.optimal:
            continue
        try:
            point = rational_point(rows + [(total, one), ({i: -v for i, v in total.items()}, -one)], {}, proposed.x)
        except Inexact:
            continue
        ray = {axis: rate for axis, rate in zip(axes, point) if rate}
        if ray and all(rate >= 0 for rate in ray.values()) and x.at(ray) >= 0:
            return ray
    return None


def vanishes_where_grows(x: Scale, count: Mono) -> dict[str, Fraction] | None:
    """A ray on which ``x`` vanishes while ``count`` grows (None: none): the max of mins vanishes where a monomial of
    every group does."""
    rays = (_positive_ray((count, *(-m for m in picks))) for picks in product(*_groups(x)))
    ray = next((ray for ray in rays if ray is not None), None)
    if _SWEPT.get():
        _read(ray is None, x, count, by_difference=False)
    return None if ray is None else dict(ray)


def without_axes(x: Scale, prefix: str) -> Scale:
    """``x`` where every axis named with ``prefix`` is 0 (it drops from each monomial): alike on every slice of the
    swept axes not so named."""
    return normal(tuple(tuple(Mono(tuple((a, p) for a, p in m._powers if not a.startswith(prefix))) for m in g)
                        for g in _groups(x)))


def joint(x: Scale, ratios: Mapping[str, float | Fraction], what: str) -> Mono:
    """A monomial of ``x`` that moves by ``x``'s factor between two builds (``ratios``: each axis's end / start size,
    read exactly) whatever its branches' O(1) constants: every monomial of its normal form moves by the same factor,
    compared in exact arithmetic (a common factor pulls through every min and max). Refused (`OpenBranchConstants`)
    where two differ."""
    exact = {}
    for axis in sorted(x.axes):      # read, not listed: a mapping may give unlisted axes (`torch_model.AxisRatios`)
        try:
            exact[axis] = Fraction(ratios[axis])
        except KeyError:
            raise ValueError(f"missing scaling axis {axis!r}: {what} = {x} reads it") from None
    first, *others = (m for g in _groups(x) for m in g)
    if any(not _same_factor(first, m, exact) for m in others):
        factors = [m.value(ratios) for g in _groups(x) for m in g]
        shown = {axis: str(ratio) for axis, ratio in ratios.items()}
        raise OpenBranchConstants(f"{what} = {x}: its branches move by different factors ({min(factors):.6g} to "
                                  f"{max(factors):.6g}) at size ratios {shown}, so its factor rests on their relative "
                                  "constants, which the theory leaves open; move along builds where every branch "
                                  "scales alike")
    return first


def moved(x: Scale, ratios: Mapping[str, float | Fraction], what: str, scale: float | Fraction = 1) -> float:
    """``scale`` times the factor ``x`` moves by (`joint`), rounded once (`Mono.value`)."""
    return joint(x, ratios, what).value(ratios, scale)


def _same_factor(a: Mono, b: Mono, ratios: Mapping[str, Fraction]) -> bool:
    """a(r) == b(r) exactly: prod_i r_i^(a_i - b_i) = 1 iff its power with integer exponents (times the exponents'
    common denominator) is 1."""
    differences = {axis: a.get(axis) - b.get(axis) for axis in ratios}
    common = lcm(*(d.denominator for d in differences.values()))
    return reduce(lambda product, axis: product * ratios[axis] ** int(differences[axis] * common), ratios,
                  Fraction(1)) == 1


def axes_carried(x: Scale, prefix: str) -> frozenset[str]:
    """The axes named with ``prefix`` that a monomial of ``x`` carries: while axes are swept, refused (`NotUniform`)
    where its monomials carry different such axes (a slice can drop some)."""
    found = {frozenset(a for a, _ in m._powers if a.startswith(prefix)) for g in _groups(x) for m in g}
    if len(found) > 1 and _SWEPT.get() & _carried(x) and not _EXACT.get():
        with message():
            raise NotUniform(f"which axes {prefix}... {x} carries along the swept axes {sorted(_SWEPT.get())}")
    return frozenset().union(*found)


def carries_axis(x: Scale, prefix: str) -> bool:
    """Whether a monomial of ``x`` carries an axis named with ``prefix``: while axes are swept, refused (`NotUniform`)
    where ``x`` carries one and only some of its monomials carry such an axis (a slice can drop them)."""
    found = {any(a.startswith(prefix) for a, _ in m._powers) for g in _groups(x) for m in g}
    if len(found) > 1 and _SWEPT.get() & _carried(x) and not _EXACT.get():
        with message():
            raise NotUniform(f"whether {x} carries an axis {prefix}... along the swept axes {sorted(_SWEPT.get())}")
    return True in found


def _groups(x: Scale) -> tuple[tuple[Mono, ...], ...]:
    return x.groups if isinstance(x, Envelope) else ((x,),)


def representation(x: Scale) -> tuple[tuple[Mono, ...], ...]:
    """``x`` as written, a max of minimums of monomials (a `Mono`: one of one): bookkeeping on its form
    (`bound_types`' tags), not a read of its value, so alike on every slice of the swept and free axes."""
    return _groups(x)


@_exact
def _sorted(groups) -> tuple[tuple[Mono, ...], ...]:
    """Each group's distinct monomials sorted, and the distinct groups sorted: a form independent of input order."""
    return tuple(sorted({tuple(sorted(set(g), key=_POWERS)) for g in groups}, key=lambda g: [m._powers for m in g]))


# Every derivation of the behaviour dump, routed blocks and frontier replicas needs at most 10 monomials. A `free`
# block's scale is a map over every state above a floor at once, with more pieces than any one state: it and its solve
# (`free_budget`) take a tractability budget of four times the cap (DeepSeek's mHC stream sweeps: 36 and 72 in the free
# pass, 4 and 7 in each state; not derived).
# Until O14 lands the cap is also the only stop for a built-share iteration that does not terminate.
MAX_MONOMIALS = 32
# prefixes of the axes the engine mints itself (`free` slices ":free ...", unattained marks "?..."): no user axis
RESERVED_AXIS_PREFIXES = (":", "?")


def normal(groups) -> Scale:
    """The max over ``groups`` of their mins, without redundant monomials or groups, as a `Mono` where it is one.
    Raises `ScaleTooComplex` past the cap (`MAX_MONOMIALS`), read at each call: the cached form carries no cap."""
    groups = _sorted(groups)
    result, size = _reduced(groups)
    limit = MAX_MONOMIALS * (4 if _FREE.get() or _FREE_BUDGET.get() else 1)
    if _BUDGET.get() is not None:
        limit = min(limit, _BUDGET.get())
    if size > limit:
        raise ScaleTooComplex(f"a reduced scale of {size} monomials (more than {limit})")
    if _SWEPT.get() and isinstance(result, Envelope):
        _unswept(groups)
    return result


def _unswept(groups) -> None:
    """Refuse (`NotUniform`) an envelope formed from monomials carrying a swept axis that is not `free`: on a slice it
    can be a monomial, or an envelope of another representation, so a read of its form (a type test,
    `Envelope.groups`) could differ."""
    axes = _SWEPT.get() - _FREE.get()
    if any(axes.intersection(a for a, _ in m._powers) for g in groups for m in g):
        raise NotUniform(f"an envelope formed along the swept axes {sorted(axes)}")


@_exact
@metered(1 << 16)
def _reduced(groups: tuple[tuple[Mono, ...], ...]) -> tuple[Scale, int]:
    """(the irredundant form, its monomials)."""
    groups = tuple(tuple(m for m in g if not any(o.le(m) and o != m for o in g)) for g in groups)
    groups = _sorted(groups)
    singles = [g[0] for g in groups if len(g) == 1]
    groups = tuple(g for g in groups if not any(m.le(h) and g != (h,) for m in g for h in singles))
    result = _normal_form(groups)
    return result, sum(map(len, _groups(result)))


@metered(1 << 16)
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


@_exact
@metered(1 << 16)       # results are shared: callers must not mutate a ray
def _violation(f, g) -> dict[str, Fraction] | None:
    """Return a nonnegative ray where f > g, or None."""
    for group in f:
        # an h that some m of F lies below on every ray is never below min F
        options = [(group, [h for h in hs if not any(m.le(h) for m in group)]) for hs in g]
        w = _search(options)
        if w is not None:
            return w
    return None


@_exact
@metered(1 << 16)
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
        _spend(1)
        new = [m - h for m in group if m != h] + [o - h for o in first if o != h]
        # the parent's ray serves where it already lies in this cone
        w = ray if ray is not None and all(r.at(ray) > 0 for r in new) else _positive_ray(rows + tuple(new))
        if w is not None and rest:
            w = _choose(rest, rows + tuple(new), w)
        if w is not None:
            return w
    return None


# Row sets with no positive ray, each the support of a Gordan certificate (`_positive_ray`) as its rows' ids
# (`_ROW_IDS`, by their powers as integers: set tests on ints, not on monomials), keyed by one of its rows: a set of
# rows holding one has no ray either (exact; cleared past the cap, a memo only)
_EMPTY_CONES: dict[int, list[frozenset[int]]] = {}
_ROW_IDS: dict[tuple, int] = {}       # cleared with the sets, past four times their cap
_EMPTY_CONES_HELD = 0           # the sets held
_EMPTY_CONES_CAP = 1 << 16
# the clears so far: a certificate is published only in the generation its ids were looked up in (a clear reuses ids)
_EMPTY_CONES_GENERATION = 0
_EMPTY_CONES_LOCK = fork_held()     # a clear, a lookup and a publication are each atomic


# a DeepSeek derivation makes 16k distinct keys; results are shared: callers must not mutate a ray
@lru_cache(maxsize=1 << 14)
def _positive_ray(rows: tuple[Mono, ...]) -> dict[str, Fraction] | None:
    """Return a nonnegative ray positive on every row, or None."""
    if any(not r._powers for r in rows):
        return None
    if not rows:
        return {}
    axes = sorted({a for r in rows for a in r.axes})
    global _EMPTY_CONES_HELD, _EMPTY_CONES_GENERATION
    with _EMPTY_CONES_LOCK:
        if _EMPTY_CONES_HELD > _EMPTY_CONES_CAP or len(_ROW_IDS) > 4 * _EMPTY_CONES_CAP:
            _EMPTY_CONES.clear()
            _ROW_IDS.clear()
            _EMPTY_CONES_HELD = 0
            _EMPTY_CONES_GENERATION += 1
        generation = _EMPTY_CONES_GENERATION
        ids = [_ROW_IDS.setdefault(tuple((a, x.numerator, x.denominator) for a, x in r._powers), len(_ROW_IDS))
               for r in rows]
        held = set(ids)
        if any(cone <= held for r in held for cone in _EMPTY_CONES.get(r, ())):
            return None
    n, m = len(axes), len(rows)
    scale = lcm(*(p.denominator for r in rows for _, p in r._powers))
    column = {a: j for j, a in enumerate(axes)}
    ints = [[0] * n for _ in rows]
    for row, r in zip(ints, rows):
        for a, p in r._powers:
            row[column[a]] = p.numerator * (scale // p.denominator)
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
                table[i] = ([(x * pivot - factor * y) // divisor for x, y in zip(row, pivot_row)] if factor else
                            [x * pivot // divisor for x in row])
        divisor = pivot
        basis[leave] = enter
    duals = table[n][m:m + n]
    if _positive_on(ints, duals):
        return {a: Fraction(x, sum(duals)) for a, x in zip(axes, duals) if x}
    y = {basis[i]: table[i][-1] for i in range(n) if basis[i] < m and table[i][-1]}
    if not y or any(sum(ints[i][j] * v for i, v in y.items()) > 0 for j in range(n)):
        raise ArithmeticError(f"the ray search over {rows} found neither a ray nor a certificate")
    with _EMPTY_CONES_LOCK:
        if generation == _EMPTY_CONES_GENERATION:
            _EMPTY_CONES.setdefault(ids[max(y)], []).append(frozenset(ids[i] for i in y))
            _EMPTY_CONES_HELD += 1
    return None


def _positive_on(rows: list[list[int]], ray: list[int]) -> bool:
    """Whether every row (integers over the axes) is positive on the ray (nonnegative integers over them)."""
    return all(sum(a * x for a, x in zip(row, ray)) > 0 for row in rows)


@cached_hash
@dataclass(frozen=True)
class Var:
    """An unknown exponent, e.g. ``Var("sigma", "W_in")``."""

    kind: str
    owner: str

    def __str__(self) -> str:
        return f"{self.kind}[{self.owner}]"

    __repr__ = __str__


_VAR_ORDER = attrgetter("kind", "owner")


@cached_hash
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
        unit = isinstance(self.const, Mono) and not self.const._powers      # raw: the text's form, not a read
        terms = [] if unit and self.coeffs else [str(self.const)]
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
