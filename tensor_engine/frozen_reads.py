"""The previous-solve fixed point (`solve.Frozen` rows: reads at the previous solve's scales), checked exactly.

`mismatched` re-reads them at the returned point. `greatest` builds with each read on a formal axis of its own (scale
r^-1, swept by `solve.formal`), checks every row and split gets no looser as a read falls (exact minimums aside, whose
pieces only grow), and that the final solve's system is contained in that build at reads 1: then no self-consistent
point under the same pins is lexicographically greater than the returned one (argument: `docs/findings_log.md`;
checked in Lean with the corpus's data: `claims.solver_certificates`, `Proofs/Solver/FixedPoint.lean`).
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
            if not solve._same(known.get(name), returned.get(name))}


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
    if {v.owner for v in built.frozen_reads} != names or not all(solve._same(known.get(name), ONE) for name in names):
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
    """Whether the formal system tightens as reads fall and, at reads 1, holds each constraint of ``built``, which has
    no variable for any touched minimum."""
    formal, formal_axes, touched = system.build, system.axes, system.touched
    if touched.keys() & {v for expr, _ in built.rows for v, _ in expr.coeffs}:
        return False        # a lowered minimum would be a variable of the final solve
    if not _monotone(formal.rows, _splits(formal), formal_axes, touched):
        return False
    rows, splits = _at_one(formal, formal_axes, touched, built)
    solved_rows, solved_splits = _system(built.rows, _splits(built))
    return not solved_rows - rows and not solved_splits - splits     # each solved constraint is a formal one


def _splits(build: solve.Build) -> tuple[Desideratum, ...]:
    """The case splits every solve of ``build`` asks: stability and the imposed scales."""
    return build.stability + tuple(d for _, d in build.imposed)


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
    """``formal``'s system with every read at 1, each touched minimum replaced by its first piece
    (`_LPContext.saturate` proved it below the second there)."""
    def at_one(expr: Affine) -> Affine:
        moves = {axis: expr.const.get(axis) for axis in axes if axis in expr.const.axes}
        return expr - Mono.of(**moves) if moves else expr

    values = {m: Affine.var(m) - at_one(pieces[0]) for m, pieces in touched.items()}
    rows = [(solve._substitute(at_one(expr), values), why) for expr, why in formal.rows]
    splits = [Desideratum(d.family, tuple(solve._substitute(at_one(a), values) for a in d.alternatives), d.why,
                          d.frozen) for d in _splits(formal)]
    return _system(rows, splits)


def _system(rows, splits) -> tuple[Counter, Counter]:
    """The rows and the splits but those every point of the rows meets (`solve._nonpositive`)."""
    return (Counter(expr for expr, _ in rows if not solve._nonpositive(expr)),
            Counter(frozenset(d.alternatives) for d in splits if not any(map(solve._nonpositive, d.alternatives))))
