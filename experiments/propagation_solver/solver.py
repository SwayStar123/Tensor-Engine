"""A propagation solver for the engine's lexicographic scaling LPs (research prototype, not shipped).

The LP of `solve._lexicographic_solve`: rows ``form . x <= bound``, some coordinates pinned, the ``order``'s
coordinates maximised one after another with the earlier ones fixed. Here no LP is solved. Each row implies a bound on
any one of its coordinates from bounds on the others (bound propagation); every bound carries the rows it came from, so
each maximum is found together with its dual: nonnegative multipliers whose combination is the target's coordinate off
the fixed ones (`lp.verify`'s stage condition). The point takes each remaining coordinate at its propagated lower
bound.

A cycle of rows (a residual stream's change feeds its own blocks) tightens a bound through itself without end:
``x <= c + k x``. Where a coordinate's bound keeps tightening, its chain is read back to the bound it replaces
(`Propagator.closed`) and the cycle is solved exactly: ``x <= c / (1 - k)`` for k < 1, a bound of the other side for
k > 1, infeasible rows for k = 1.

Propagation is sound for any rows (a propagated bound is a valid bound) but complete only where every maximum is
reached by a chain of single-row implications and closed cycles: `solve` raises `Incomplete` otherwise, and the caller
checks the result with `lp.verify` either way (the solver is untrusted, as HiGHS is).
"""
from __future__ import annotations

from collections import deque
from fractions import Fraction

from tensor_engine.lp import Certificate, Row

ZERO = Fraction(0)


class Incomplete(Exception):
    """Propagation alone does not decide this LP: ``kind`` is `unbounded` (no chain bounds a target), `diverged` (a
    cycle of rows tightens without end) or `infeasible` (the bounds cross: the rows are infeasible, or an earlier
    maximum was not attained)."""

    def __init__(self, kind: str, where: str):
        super().__init__(f"{kind}: {where}")
        self.kind = kind


class Bound:
    """One propagated bound: its value, the row that implied it and the bounds of the row's other coordinates it read
    (``parents``: weight, bound). Its multipliers are ``scale * (row + sum weight * parent's)`` (`multipliers`), or
    ``direct`` for a closed cycle's."""
    __slots__ = ("value", "row", "scale", "parents", "direct")

    def __init__(self, value: Fraction, row: int, scale: Fraction, parents: tuple, direct: dict | None = None):
        self.value, self.row, self.scale, self.parents, self.direct = value, row, scale, parents, direct


def through(bound: Bound, leaf: Bound) -> tuple[dict[int, Fraction], Fraction]:
    """``bound``'s multipliers with ``leaf`` left unexpanded, and the weight it reads ``leaf`` with."""
    memo: dict[int, tuple[dict[int, Fraction], Fraction]] = {id(leaf): ({}, Fraction(1))}
    stack = [bound]
    while stack:
        b = stack[-1]
        if id(b) in memo:
            stack.pop()
            continue
        if b.direct is not None:
            memo[id(b)] = (b.direct, ZERO)
            continue
        missing = [p for _, p in b.parents if id(p) not in memo]
        if missing:
            stack.extend(missing)
            continue
        y, weight = {b.row: Fraction(1)}, ZERO
        for w, parent in b.parents:
            rows, inner = memo[id(parent)]
            weight += w * inner
            for r, q in rows.items():
                y[r] = y.get(r, ZERO) + w * q
        memo[id(b)] = ({r: q * b.scale for r, q in y.items()}, weight * b.scale)
    return memo[id(bound)]


def multipliers(bound: Bound, memo: dict[int, dict[int, Fraction]]) -> dict[int, Fraction]:
    """The row multipliers of ``bound``, by row index (shared sub-chains expanded once)."""
    stack = [bound]
    while stack:
        b = stack[-1]
        if id(b) in memo:
            stack.pop()
            continue
        if b.direct is not None:
            memo[id(b)] = b.direct
            continue
        missing = [p for _, p in b.parents if id(p) not in memo]
        if missing:
            stack.extend(missing)
            continue
        y = {b.row: Fraction(1)}
        for weight, parent in b.parents:
            for r, q in memo[id(parent)].items():
                y[r] = y.get(r, ZERO) + weight * q
        memo[id(b)] = {r: q * b.scale for r, q in y.items()}
        stack.pop()
    return memo[id(bound)]


class Propagator:
    def __init__(self, rows: list[Row], n: int, fixed: dict[int, Fraction], names: list[str]):
        self.rows, self.names = rows, names
        self.fixed = dict(fixed)
        self.lo: list[Bound | None] = [None] * n
        self.hi: list[Bound | None] = [None] * n
        self.uses: list[list[int]] = [[] for _ in range(n)]
        for r, (form, _) in enumerate(rows):
            for i in form:
                self.uses[i].append(r)
        self.queue = deque(range(len(rows)))
        self.queued = [True] * len(rows)
        self.budget = 64 * (len(rows) + n)      # tightenings allowed before a cycle is called divergent
        self.tightenings = 0
        self.repeats: dict[tuple[int, bool], int] = {}     # tightenings per coordinate and side

    def touch(self, i: int) -> None:
        for r in self.uses[i]:
            if not self.queued[r]:
                self.queued[r] = True
                self.queue.append(r)

    def fix(self, i: int, value: Fraction) -> None:
        self.fixed[i] = value
        self.touch(i)

    def run(self) -> None:
        while self.queue:
            r = self.queue.popleft()
            self.queued[r] = False
            self.row(r)

    def row(self, r: int) -> None:
        form, bound = self.rows[r]
        total = ZERO                 # the least value of the row's form over the known bounds
        free, open_ = [], []        # (coordinate, coefficient, the bound its least contribution reads)
        for i, c in form.items():
            if i in self.fixed:
                total += c * self.fixed[i]
                continue
            read = self.lo[i] if c > 0 else self.hi[i]
            if read is None:
                open_.append(i)
                if len(open_) > 1:
                    return
            else:
                total += c * read.value
            free.append((i, c, read))
        if not free:
            if total > bound:
                raise Incomplete("infeasible", f"row {r} is violated by the fixed coordinates")
            return
        for i, c, read in free:
            if open_ and open_[0] != i:
                continue
            rest = total - (c * read.value if read is not None else ZERO)
            value = (bound - rest) / c
            parents = tuple((abs(d), other) for j, d, other in free if j != i)
            if c > 0:
                if self.hi[i] is None or value < self.hi[i].value:
                    self.tighten(i, self.hi, Bound(value, r, 1 / c, parents))
            elif self.lo[i] is None or value > self.lo[i].value:
                self.tighten(i, self.lo, Bound(value, r, -1 / c, parents))

    def closed(self, i: int, side: list, bound: Bound) -> tuple[list, Bound]:
        """``bound`` (and its side) with the cycle through the bound it replaces solved exactly, where it reads it."""
        old = side[i]
        y, k = through(bound, old)
        if not k:
            return side, bound
        rest = bound.value - k * old.value      # x <= rest + k x (an upper bound; a lower one mirrored)
        if k == 1:
            raise Incomplete("infeasible", f"{self.names[i]}: a cycle of rows tightens its own bound")
        value = rest / (1 - k)
        direct = {r: q / abs(1 - k) for r, q in y.items() if q}
        if k > 1:
            side = self.lo if side is self.hi else self.hi
        return side, Bound(value, -1, Fraction(1), (), direct)

    def tighten(self, i: int, side: list, bound: Bound) -> None:
        key = (i, side is self.hi)
        self.repeats[key] = self.repeats.get(key, 0) + 1
        if self.repeats[key] > 3:
            side, bound = self.closed(i, side, bound)
            current = side[i]
            if current is not None and (bound.value >= current.value if side is self.hi
                                        else bound.value <= current.value):
                return
        side[i] = bound
        self.tightenings += 1
        if self.tightenings > self.budget:
            raise Incomplete("diverged", self.names[i])
        if self.lo[i] is not None and self.hi[i] is not None and self.lo[i].value > self.hi[i].value:
            raise Incomplete("infeasible", f"{self.names[i]}: lower bound above upper bound")
        self.touch(i)


def solve(rows: list[Row], names: list[str], order: list[int], pins: dict[int, Fraction],
          label: str = "", whys: list[str] | None = None) -> Certificate:
    """The lexicographic maximum of ``order`` over ``rows`` with ``pins`` fixed, as an `lp.Certificate` (exact point,
    one dual per stage); `Incomplete` where propagation does not decide it."""
    p = Propagator(rows, len(names), pins, names)
    steps, memo = [], {}
    for target in order:
        p.run()
        top = p.hi[target]
        if top is None:
            raise Incomplete("unbounded", names[target])
        steps.append((target, multipliers(top, memo)))
        p.fix(target, top.value)
    for i in range(len(names)):         # the auxiliary coordinates: as small as the rows allow, else as large, else 0
        p.run()
        if i not in p.fixed:
            at = p.lo[i] or p.hi[i]
            p.fix(i, at.value if at is not None else ZERO)
    p.run()
    return Certificate(label=label, names=list(names), whys=list(whys or [""] * len(rows)), rows=rows,
                       pins=sorted(pins), point=[p.fixed[i] for i in range(len(names))], steps=steps,
                       objectives=list(order), pin_values=dict(pins))
