"""Finite-width crossovers: where a claim's dropped term, dominated along an axis only because a count fixed along it
(a base size: a use count, a fixed fan) exceeds 1, still outweighs the leading term at the base build; and how their
slope errors reach a derivation's rows (`Crossovers`)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

from .assumptions import Stated
from .exponents import Mono

UNIT_CROSSOVER_CONSTANT = Stated(
    "unit crossover constant",
    "Where a claim does not fix its terms' constants (no `Claim.term_constants`), or its leading and dropped terms "
    "differ in an argument that is not a count (a scale, a built share), that part of a crossover is read at 1: the "
    "terms are taken equal where their exponent readings are, with every count at its base value and every other "
    "argument at 1. It locates where a derived exponent is measurable, not the exponent.")

Key = tuple[str, str]      # (quantity, tensor): a derivation row


@dataclass(frozen=True)
class BaseCount:
    """A count a primitive's rules pass to a claim as its argument ``input`` (`Primitive.base_counts`): ``what`` it is
    in graph terms, its scale ``size`` and its value at the trace's base build (None: unknown). ``bound``: the claim
    reads a quantity at most this count (a P_eff bounded by the hard use count)."""
    input: str
    what: str
    size: Mono
    base: int | None
    bound: bool = False

    def reads(self, name: str, value) -> bool:
        """Whether the claim argument ``name`` of exponent ``value`` is this count (or, for a bound, at most it)."""
        return name == self.input and (value.le(self.size) if self.bound else value == self.size)


@dataclass(frozen=True)
class Crossover:
    """At op ``tensor``'s ``quantity`` rule, the claim term of exponent ``dropped`` along ``axis`` falls below the one
    of exponent ``leading``, both read with the counts in ``base`` fixed along the axis. ``crossover``: the ratio along
    the axis to the base build where the two are equal (None: a count's base value is unknown). The terms add as their
    ``power``-th powers (`Claim.power`); ``constant``: the leading-to-dropped ratio of their constants there (None: not
    derived, read as 1); ``unit``: the arguments other than counts the two terms differ in, read at 1. Either reading
    at 1 is `UNIT_CROSSOVER_CONSTANT`. ``conservative``: ``crossover`` is an upper bound (derived constants, no argument
    read at 1, a bounded count only raising it)."""
    tensor: str
    quantity: str
    axis: str
    claim: str
    leading: Fraction
    dropped: Fraction
    base: tuple[BaseCount, ...]
    crossover: float | None
    power: int
    constant: float | None
    unit: tuple[str, ...]
    conservative: bool

    def error(self, ratio: float) -> float:
        """How much the dropped term lowers the local log-log slope below the leading exponent e0 at ``ratio`` along the
        axis: (e0 - e1) w, w = 1 / (1 + (ratio / crossover)^(power (e0 - e1))) its share of the terms' powers' sum
        (inf: an unknown crossover)."""
        gap = float(self.leading - self.dropped)
        return math.inf if self.crossover is None else gap / (1 + (ratio / self.crossover) ** (self.power * gap))

    def min_ratio(self, tolerance: float) -> float | None:
        """The ratio along the axis above which this crossover alone lowers the local slope by at most ``tolerance``
        (None: the crossover is unknown)."""
        gap = float(self.leading - self.dropped)
        if gap <= tolerance:
            return 0.0
        if self.crossover is None:
            return None
        return self.crossover * (gap / tolerance - 1) ** (1 / (self.power * gap))

    @property
    def stated(self) -> tuple[Stated, ...]:
        return (UNIT_CROSSOVER_CONSTANT,) if self.constant is None or self.unit else ()

    def __str__(self) -> str:
        counts = ", ".join(f"{c.what} = {'unknown' if c.base is None else c.base}"
                           + (" (an upper bound)" if c.bound else "") for c in self.base)
        at = "unknown" if self.crossover is None else f"{self.crossover:.4g}x the base {self.axis}"
        constant = "unit, not derived" if self.constant is None else f"{self.constant:.4g}"
        unit = f"; {', '.join(self.unit)} read at 1" if self.unit else ""
        return (f"{self.tensor} {self.quantity}: {self.claim}'s term {self.dropped} along {self.axis} crosses its "
                f"leading {self.leading} at {at} (set by {counts}; constant {constant}{unit}"
                f"{'' if self.conservative else '; not an upper bound'})")


def crossovers(tensor: str, quantity: str, reads, counts: tuple[BaseCount, ...]) -> list[Crossover]:
    """The crossovers of the claim readings ``reads`` (`claims.core.claim_reads`) a rule made, ``counts`` its
    primitive's base counts. A dropped term k and a leading one j along an axis cross at a base size when a count fixed
    along the axis, of base value other than 1 (or unknown), has different coefficients in the two; of several leading
    terms, the earliest crossover is kept (each alone bounds the dropped term's share). A claim's count its primitive
    gives no base for has an unknown one."""
    out = []
    for claim, inputs in reads:
        if len(claim.terms) < 2:
            continue
        inputs = dict(inputs)
        for axis in sorted({a for value in inputs.values() for a in value.axes}):
            ray = {axis: Fraction(1)}
            rates = [sum((c * inputs[name].at(ray) for name, c in term), Fraction(0)) for term in claim.terms]
            top = max(rates)
            for k, rate in enumerate(rates):
                if rate == top:
                    continue
                found = [p for j, r in enumerate(rates) if r == top
                         if (p := _pair(claim, inputs, ray, j, k, top - rate, counts)) is not None]
                if found:
                    out.append(Crossover(tensor, quantity, axis, claim.name, top, rate,
                                         *min(found, key=lambda p: math.inf if p[1] is None else p[1])))
    return list(dict.fromkeys(out))


def _pair(claim, inputs, ray, j: int, k: int, gap: Fraction, counts: tuple[BaseCount, ...]):
    """(base, crossover, power, constant, unit, conservative) of leading term j over dropped term k, or None where no
    count fixed along ``ray`` sets it."""
    lead, drop = dict(claim.terms[j]), dict(claim.terms[k])
    diff = {name: lead.get(name, 0) - drop.get(name, 0) for name in sorted(lead.keys() | drop.keys())}
    diff = {name: c for name, c in diff.items() if c}
    read = {name: next((c for c in counts if c.reads(name, inputs[name])),
                       BaseCount(name, f"{claim.name}'s {name} (no base count from its primitive)", inputs[name], None))
            for name in diff if name in claim.counts}
    fixed = tuple(c for name, c in read.items() if inputs[name].at(ray) == 0 and c.base != 1)
    if not fixed:
        return None
    constant = None if claim.term_constants is None else claim.term_constants[j] / claim.term_constants[k]
    unit = tuple(name for name in diff if name not in claim.counts)
    crossover = None
    if all(c.base is not None for c in read.values()):
        log_gap = sum(float(diff[name]) * math.log(c.base) for name, c in read.items())
        crossover = math.exp(-(log_gap + math.log(constant or 1.0) / claim.power) / float(gap))
    conservative = constant is not None and not unit and all(diff[name] < 0 for name, c in read.items() if c.bound)
    return fixed, crossover, claim.power, constant, unit, conservative


@dataclass(frozen=True)
class Contribution:
    """One part of a row's exponent along an axis that adds to its others: the ``crossovers`` of the rule readings that
    build it and the rows it ``rests_on``, all in series (their slope errors add)."""
    crossovers: tuple[Crossover, ...]
    rests_on: tuple[Key, ...]


class Crossovers:
    """By axis, each row's co-leading contributions (`Contribution`; an absent row rests on none). A row's slope error
    at a ratio along the axis is the largest over its contributions of the sum of their crossovers' and rows' errors:
    errors add along a chain of rules, and parallel contributions average (the sum's slope is their weighted mean).
    ``streams``: each residual stream's base depth (its blocks at the trace's base build; None: unknown) and member
    rows, which share its contributions: a chain through the stream's blocks back to it is followed once per block."""

    def __init__(self, rows: dict[str, dict[Key, tuple[Contribution, ...]]],
                 streams: dict[str, tuple[int | None, tuple[Key, ...]]] | None = None):
        self.rows = rows
        self.streams = streams or {}
        self._reach: dict[tuple[str, Key], tuple[set, tuple[Crossover, ...]]] = {}

    def _closure(self, key: Key, axis: str) -> tuple[set, tuple[Crossover, ...]]:
        """The rows ``key`` rests on along ``axis`` (itself included), transitively, and their crossovers."""
        if (axis, key) not in self._reach:
            rows = self.rows.get(axis, {})
            seen, pending, found = {key}, [key], []
            while pending:
                for part in rows.get(pending.pop(), ()):
                    found.extend(part.crossovers)
                    pending.extend(k for k in part.rests_on if k not in seen)
                    seen.update(part.rests_on)
            self._reach[axis, key] = seen, tuple(dict.fromkeys(found))
        return self._reach[axis, key]

    def rests_on(self, key: Key, axis: str) -> tuple[Crossover, ...]:
        """The crossovers along ``axis`` of the row's contributions, transitively."""
        return self._closure(key, axis)[1]

    def along(self, axis: str) -> dict[Key, tuple[Crossover, ...]]:
        """`rests_on` of every row resting on a crossover along ``axis``."""
        return {key: found for key in self.rows.get(axis, {}) if (found := self.rests_on(key, axis))}

    def every(self) -> tuple[Crossover, ...]:
        return tuple(dict.fromkeys(c for rows in self.rows.values() for parts in rows.values() for part in parts
                                   for c in part.crossovers))

    @property
    def stated(self) -> tuple[Stated, ...]:
        return tuple(dict.fromkeys(s for c in self.every() for s in c.stated))

    def conservative(self, key: Key, axis: str) -> bool:
        """Whether `min_ratio` is an upper bound: every crossover the row rests on is one."""
        return all(c.conservative for c in self.rests_on(key, axis))

    def unknown(self, key: Key, axis: str) -> tuple[str, ...]:
        """Why the row's slope error is not derived: its crossovers of unknown base, the streams of unknown depth it
        rests on."""
        seen, found = self._closure(key, axis)
        return (tuple(str(c) for c in found if c.crossover is None)
                + tuple(f"residual stream {name}'s base depth is unknown" for name, (depth, members)
                        in self.streams.items() if depth is None and seen & set(members)))

    def error(self, ratio: float, axis: str) -> dict[Key, float]:
        """Every row's slope error along ``axis`` at ``ratio``: each stream's chains through its blocks back to it
        followed (its base depth + 1) times, the first starting from no error (so one more than the blocks: an upper
        bound). Every crossover and stream depth the rows rest on must be known."""
        rows = self.rows.get(axis, {})
        member = {k: name for name, (_, keys) in self.streams.items() for k in keys if k in rows}
        shared = dict.fromkeys(set(member.values()), 0.0)
        error: dict[Key, float] = {}

        def get(k: Key) -> float:
            return shared[member[k]] if k in member else error.get(k, 0.0)

        def value(parts) -> float:
            return max((sum(c.error(ratio) for c in part.crossovers) + sum(get(k) for k in part.rests_on)
                        for part in parts), default=0.0)

        passes = max(((self.streams[name][0] or 0) + 1 for name in shared), default=0)
        for done in range(passes + 1):
            for _ in range(len(rows) + 1):          # the rows off the streams, a graph without cycles at fixed streams
                changed = False
                for key, parts in rows.items():
                    if key not in member and value(parts) != error.get(key, 0.0):
                        error[key] = value(parts)
                        changed = True
                if not changed:
                    break
            if done < passes:
                shared = {name: max(value(rows[k]) for k in member if member[k] == name) for name in shared}
        error.update({k: shared[name] for k, name in member.items()})
        return error

    def min_ratio(self, key: Key, axis: str, tolerance: float) -> float | None:
        """The smallest ratio along ``axis`` (to 1e-6 relative, rounded up) at which the row's slope error is at most
        ``tolerance``: from there on every local slope, so every secant slope between two widths, lies within it of the
        derived exponent (None: not derived, `unknown`)."""
        if self.unknown(key, axis):
            return None
        if self.error(0.0, axis).get(key, 0.0) <= tolerance:
            return 0.0
        high = max(c.crossover for c in self.rests_on(key, axis))
        while self.error(high, axis)[key] > tolerance:
            high *= 2
        low = 0.0
        while high - low > 1e-6 * high:
            middle = (low + high) / 2
            low, high = (low, middle) if self.error(middle, axis)[key] <= tolerance else (middle, high)
        return high
