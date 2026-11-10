"""The previous-solve fixed point (`solve.Frozen` rows: saturation divisors and trained scales read at the previous
solve's scales), checked exactly at the returned point.

`mismatched` re-reads each of them at the returned point. `greatest` certifies that holding them cuts no point of the
system with every read at 1, relative to the final solve's other pins (the attained stream lowering, the
exchange-midpoint and symmetric-point rows, the coupled rules). Every read is a forward scale or a trained stream read,
at most 1 at any point its own "O(1)" rows allow. The build with each read on a formal axis of its own (scale r^-1: a
row's exponent along it is how the row moves as that read falls below 1) is swept along those axes (`solve.formal`):
each branch answers alike at every read <= 1, so it is the concrete build at each such read (the exempt choices aside).
Its rows and stability alternatives must get no looser as a read falls, but the group of an exact minimum
(`_LPContext.minimum`) whose pieces only grow as reads fall, read no such minimum, and whose variable every other
constraint bounds from above. Then a point meeting the rows at its own reads meets them at reads 1, each such minimum
lowered to its value there. If the returned point's reads are all 1 and the final solve's system is contained in the
formal build at reads 1, that solve maximised over a set holding every self-consistent point: under the same pins the
returned point is the lexicographically greatest fixed point, so a fixed point any other start reaches is no greater
(lower ones may exist); a start that changes the pins themselves is not covered. Exempt from the sweep, by argument
only: `_LPContext.saturate` takes x over min(x, cap), and `_proved` leaves a read unheld, only where that is proved at
every read, so either answer is exact there (`solve.formal`). The argument and the corpus's data are checked in Lean
(`claims.solver_certificates`, formal/TensorEngine/Proofs/Solver/FixedPoint.lean).
"""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass

from . import rule_memo, solve
from .claims.core import captured_regimes, claim_reads, claims_used
from .desiderata import Desideratum
from .exponents import ONE, Affine, Mono, NotUniform
from .rulelang.semantics import unrecorded


def mismatched(names, known: dict, returned: dict) -> dict:
    """name -> (the final solve's read, the returned point's scale) where they differ somewhere on the cone."""
    return {name: (known.get(name), returned.get(name)) for name in sorted(names)
            if not _same(known.get(name), returned.get(name))}


def greatest(graph, assumptions, known: dict, zero, grown, built: solve.Build) -> bool:
    """Whether ``built``, the final solve's build at ``known``, is certified to hold every self-consistent point."""
    system = formal_system(graph, assumptions, known, zero, grown, built)
    return system is not None and holds(system, built)


@dataclass(frozen=True)
class Formal:
    """The formal build (each read on its own formal axis) and the exact minimums whose pieces read those axes."""
    build: solve.Build
    axes: frozenset
    touched: dict


def formal_system(graph, assumptions, known: dict, zero, grown, built: solve.Build) -> Formal | None:
    """The formal build of ``built``'s reads, or None where the reads are not all at 1 or it cannot be made."""
    names = built.known_read
    if {v.owner for v in built.frozen_reads} != names or not all(_same(known.get(name), ONE) for name in names):
        return None
    axes = {name: f"read {name}" for name in names}
    formal_axes = frozenset(axes.values())
    reads = {**known, **{name: Mono.of(**{axis: -1}) for name, axis in axes.items()}}
    with ExitStack() as stack:      # a formal build: its claim reads, regimes and branches are not the derivation's
        for context in (claims_used(), claim_reads(), captured_regimes(), unrecorded(), rule_memo.suspended()):
            stack.enter_context(context)
        try:
            with solve.formal(formal_axes):     # every branch alike at every read <= 1: it is each concrete build
                formal = solve._build(graph, assumptions, reads, zero, grown)
        except NotUniform:
            return None
    if not formal.known_read <= names or {v.owner for v in formal.frozen_reads} != names:
        return None
    touched = {m: pieces for m, pieces in formal.pieces.items() if any(_moves(p, formal_axes) for p in pieces)}
    return Formal(formal, formal_axes, touched)


def holds(system: Formal, built: solve.Build) -> bool:
    """Whether the formal system tightens as reads fall and, at reads 1, holds each constraint of ``built``."""
    formal, formal_axes, touched = system.build, system.axes, system.touched
    if not _monotone(formal.rows, _splits(formal), formal_axes, touched):
        return False
    rows, splits = _at_one(formal, formal_axes, touched, built)
    solved_rows, solved_splits = _system(built.rows, _splits(built))
    return not solved_rows - rows and not solved_splits - splits     # each solved constraint is a formal one


def _splits(build: solve.Build) -> tuple[Desideratum, ...]:
    """The case splits every solve of ``build`` asks: stability and the imposed scales."""
    return build.stability + tuple(d for _, d in build.imposed)


def _same(a, b) -> bool:
    return a is b or (a is not None and b is not None and a.le(b) and b.le(a))


def _moves(expr: Affine, axes) -> list:
    """``expr``'s exponents along the formal ``axes`` it reads (None for a constant that is no monomial)."""
    read = [axis for axis in axes if axis in expr.const.axes]
    return [expr.const.get(axis) if isinstance(expr.const, Mono) else None for axis in read]


def _monotone(rows, splits, axes, touched: dict) -> bool:
    """Whether the rows and ``splits`` get no looser as a read falls, but the groups of the ``touched`` minimums."""
    owner = {piece: m for m, pieces in touched.items() for piece in pieces}
    own = {frozenset(-piece for piece in pieces) for pieces in touched.values()}

    def tightens(expr: Affine) -> bool:
        return (all(e is not None and e >= 0 for e in _moves(expr, axes))
                and all(c > 0 for v, c in expr.coeffs if v in touched))

    def grows(piece: Affine) -> bool:       # the row M - piece: the piece grows as reads fall, reading no minimum
        return (all(e is not None and e <= 0 for e in _moves(piece, axes))
                and not any(v in touched for v, _ in piece.coeffs if v != owner[piece]))

    return (all(grows(expr) if expr in owner else tightens(expr) for expr, _ in rows)
            and all(frozenset(d.alternatives) in own or all(map(tightens, d.alternatives)) for d in splits))


def _at_one(formal: solve.Build, axes, touched: dict, built: solve.Build) -> tuple[Counter, Counter]:
    """``formal``'s system with every read at 1, each touched minimum the final solve has no variable for replaced by
    its first piece (`_LPContext.saturate` proved it below the second there)."""
    def at_one(expr: Affine) -> Affine:
        moves = {axis: expr.const.get(axis) for axis in axes if axis in expr.const.axes}
        return expr - Mono.of(**moves) if moves else expr

    kept = {v for expr, _ in built.rows for v, _ in expr.coeffs}
    values = {m: Affine.var(m) - at_one(pieces[0]) for m, pieces in touched.items() if m not in kept}
    rows = [(solve._substitute(at_one(expr), values), why) for expr, why in formal.rows]
    splits = [Desideratum(d.family, tuple(solve._substitute(at_one(a), values) for a in d.alternatives), d.why,
                          d.frozen) for d in _splits(formal)]
    return _system(rows, splits)


def _system(rows, splits) -> tuple[Counter, Counter]:
    """The rows and the splits but those every point of the rows meets (`solve._nonpositive`)."""
    return (Counter(expr for expr, _ in rows if not solve._nonpositive(expr)),
            Counter(frozenset(d.alternatives) for d in splits if not any(map(solve._nonpositive, d.alternatives))))
