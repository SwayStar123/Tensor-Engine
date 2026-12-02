"""Per-coefficient sufficient tag sets: tags released jointly while an exact certificate shows the coefficient (and
the derivation's existence) survives every admitted failure of the released ones."""
from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field, replace
from fractions import Fraction
from itertools import chain

from .errors import DerivationError
from .lp import Polyhedron, Row, dot, exact_dual, infeasibility_witness, rational_point
from .parametric import (NarrowingCertificate, ParametricBranch, ParametricFamily, ParametricPin, ParametricRow,
                         Witness, WorldBounds)
from .parametric_verify import (box_vertices, combined_bound, exact_row, failure_sets, joint_system, rational,
                                verify_narrowing, worlds)

Box = tuple[tuple[Fraction, Fraction], ...]


@dataclass(frozen=True)
class Interval:
    """A tag failing while every tag of ``given`` holds moves each row it shifts by the row's coefficient times one
    shared θ in [lo, hi], finite (an unbounded side needs recession directions, not expressible yet)."""

    lo: Fraction
    hi: Fraction
    given: tuple[str, ...] = ()


@dataclass(frozen=True)
class Deletion:
    """A tag failing while every tag of ``given`` holds removes every row it removes, all together."""

    given: tuple[str, ...] = ()


Contract = Interval | Deletion     # a tag without one, or released with a tag of its ``given``, fails arbitrarily


@dataclass(frozen=True)
class TaggedRow:
    """``form . x <= bound``; a failing tag of ``shifts`` adds its coefficient times θ to the bound, one of
    ``removes`` deletes the row."""

    form: dict[int, Fraction]
    bound: Fraction
    shifts: dict[str, Fraction] = field(default_factory=dict)
    removes: tuple[str, ...] = ()


@dataclass(frozen=True)
class TaggedLP:
    """Maximise ``order``'s variables in turn over tagged rows, ``pins`` and ``disjunctions`` (unions the optimizer
    picks a branch of, their rows shifted as rows are, never removed)."""

    names: tuple[str, ...]
    rows: tuple[TaggedRow, ...]
    order: tuple[int, ...]
    contracts: dict[str, Contract] = field(default_factory=dict)
    pins: dict[int, Fraction] = field(default_factory=dict)
    disjunctions: tuple[tuple[tuple[TaggedRow, ...], ...], ...] = ()

    def __post_init__(self):
        rows = (*self.rows, *self.branch_rows)
        indices = chain(self.order, self.pins, chain.from_iterable(row.form for row in rows))
        numbers = chain(chain.from_iterable(chain(row.form.values(), (row.bound,), row.shifts.values()) for row in rows),
                        self.pins.values(),
                        chain.from_iterable((contract.lo, contract.hi) for contract in self.contracts.values()
                                            if isinstance(contract, Interval)))
        if not (all(type(i) is int for i in indices) and all(map(rational, numbers))):
            raise ValueError("a number is not an int or a Fraction, or an index not an int")
        if any(row.removes for row in self.branch_rows):
            raise ValueError("a disjunction's row is removed: a deletion acts on rows only")
        if unknown := sorted(tag for tag, contract in self.contracts.items()
                             if not isinstance(contract, Interval | Deletion)):
            raise ValueError(f"tags {unknown} have no contract the release reads (an `Interval` or a `Deletion`)")
        against = sorted({tag for row in (*self.rows, *self.branch_rows) for tag in row.shifts
                          if isinstance(self.contracts.get(tag), Deletion)}
                         | {tag for row in self.rows for tag in row.removes
                            if isinstance(self.contracts.get(tag), Interval)}
                         | {tag for tag, contract in self.contracts.items()
                            if isinstance(contract, Interval) and not contract.lo <= 0 <= contract.hi})
        if against:
            raise ValueError(f"tags {against} act against their contracts")

    @property
    def branch_rows(self) -> tuple[TaggedRow, ...]:
        return tuple(row for group in self.disjunctions for branch in group for row in branch)

    @property
    def tags(self) -> frozenset[str]:
        return frozenset(tag for row in (*self.rows, *self.branch_rows) for tag in (*row.shifts, *row.removes))


@dataclass(frozen=True)
class Narrowed:
    """A checked sufficient tag set, not a minimal one: ``certificate`` holds on every world of ``family`` over ``box``
    (``kept`` holding, the released tags failing by their contracts)."""

    kept: frozenset[str]
    family: ParametricFamily
    box: Box
    renderer: Row
    certificate: NarrowingCertificate


def components(lp: TaggedLP) -> list[frozenset[int]]:
    """The variables joined by each row, disjunction and tag (a tag fails once for all its rows); a released tag's
    ``given`` tags need no join, being kept (`_release`)."""
    def touched(tag):
        return {i for row in (*lp.rows, *lp.branch_rows) if tag in row.shifts or tag in row.removes for i in row.form}

    joins = [set(row.form) for row in lp.rows]
    joins += [{i for branch in group for row in branch for i in row.form} for group in lp.disjunctions]
    joins += [touched(tag) for tag in lp.tags]
    parts = [frozenset({i}) for i in range(len(lp.names))]
    for join in joins:
        touching = [part for part in parts if part & join]
        if touching:
            parts = [part for part in parts if not part & join] + [frozenset().union(*touching)]
    return sorted(parts, key=min)


def released_family(lp: TaggedLP, released: Collection[str]) -> tuple[ParametricFamily, Box]:
    """The worlds where the ``released`` tags fail by their contracts: one parameter per interval tag, one failure per
    deletion tag."""
    interval = sorted(tag for tag in released if isinstance(lp.contracts[tag], Interval))
    deletion = sorted(tag for tag in released if isinstance(lp.contracts[tag], Deletion))
    zeros = (Fraction(0),) * len(interval)

    def shifted(row: TaggedRow) -> ParametricRow:
        return ParametricRow(row.form, (row.bound, tuple(row.shifts.get(tag, Fraction(0)) for tag in interval)))
    rows = tuple(map(shifted, lp.rows))
    branches = tuple(tuple(ParametricBranch(tuple(map(shifted, branch))) for branch in group)
                     for group in lp.disjunctions)
    failures = tuple(tuple(index for index, row in enumerate(lp.rows) if tag in row.removes) for tag in deletion)
    family = ParametricFamily(lp.names, tuple(interval), rows,
                              tuple(ParametricPin(i, (value, zeros)) for i, value in sorted(lp.pins.items())),
                              lp.order, branches, failures)
    return family, tuple((lp.contracts[tag].lo, lp.contracts[tag].hi) for tag in interval)


def _bound(rows: list[Row], columns: int, objective: dict[int, Fraction],
           limit: Fraction | None) -> dict[int, Fraction] | str:
    """Exact multipliers bounding ``objective`` by ``limit`` (any finite bound when None) or proving ``rows`` empty,
    else why there are none."""
    result = Polyhedron(rows, columns).maximize(objective)
    if result.status == "unbounded":
        return "unbounded"
    try:
        if result.status == "infeasible":
            return infeasibility_witness(rows, columns, {})
        proof = exact_dual(rows, (), objective, result.dual)
    except ValueError as error:
        return f"inexact ({error})"
    if limit is not None and combined_bound(rows, proof) > limit:
        return f"may exceed {limit}"
    return proof


def _point(rows: list[Row], columns: int, fixed: dict[int, Fraction]) -> list[Fraction] | str:
    """An exact point of ``rows`` with the ``fixed`` coordinates, else the solver's status or why it is inexact."""
    result = Polyhedron(rows, columns).maximize({}, fixed)
    if not result.optimal:
        return result.status
    try:
        return rational_point(rows, fixed, result.x)
    except ValueError as error:
        return f"inexact ({error})"


def _maximum(rows: list[Row], columns: int, target: int) -> Fraction | str:
    """The exact maximum of one variable over ``rows`` (a point attains the dual bound), else the solver's status or
    why it is inexact."""
    result = Polyhedron(rows, columns).maximize({target: Fraction(1)})
    if not result.optimal:
        return result.status
    try:
        proof = exact_dual(rows, (), {target: Fraction(1)}, result.dual)
        point = rational_point(rows, {}, result.x)
    except ValueError as error:
        return f"inexact ({error})"
    return point[target] if combined_bound(rows, proof) == point[target] else "inexact"


def _nominal(family: ParametricFamily) -> tuple[Fraction, ...] | str:
    """The nominal union's lexicographic optimum's exact stage values, stage by stage over the branches still tied
    with the best prefix (a dominated branch's later stages do not matter), else why none is certified."""
    n, values, alive = len(family.names), [], worlds(family)
    for stage, target in enumerate(family.order):
        maxima = {world: _maximum(joint_system(family, (), world, values), n, target) for world in alive}
        if not stage:
            maxima = {world: found for world, found in maxima.items() if found != "infeasible"}
        if wrong := [f"branch {world[1]}: stage {stage} is {found}" for world, found in maxima.items()
                     if isinstance(found, str)]:
            return wrong[0]
        if not maxima:
            return "the nominal LP is infeasible"
        values.append(max(maxima.values()))
        alive = [world for world, found in maxima.items() if found == values[-1]]
    return tuple(values)


def _test(family: ParametricFamily, box: Box, renderer: Row,
          values: tuple[Fraction, ...]) -> NarrowingCertificate | str:
    """Test B at the prefix ``values``: a verified certificate, else why the worlds may leave it."""
    n = len(family.names)
    columns, vertices, witnesses = n + len(family.parameters), box_vertices(box), []
    for failed in failure_sets(family):
        for world in (world for world in worlds(family) if world[0] == failed):
            rows = joint_system(family, box, world, values)
            points = [_point(rows, columns, {n + p: c for p, c in enumerate(vertex)}) for vertex in vertices]
            if not any(isinstance(point, str) for point in points):
                witnesses += [Witness(world, vertex, tuple(point[:n])) for vertex, point in zip(vertices, points)]
                break
        else:
            return f"failures {failed}: no union branch attains the prefix at every box vertex"
    form, constant = renderer
    value = dot(form, witnesses[0].point) + constant
    bounds, q = {}, len(values)
    for world in worlds(family):
        rows = joint_system(family, box, world, values)
        asked = [(f"stage {stage}", joint_system(family, box, world, values[:stage]),
                  {family.order[stage]: Fraction(1)}, target) for stage, target in enumerate(values)]
        asked += [(f"the rendered value times {sign}", rows, {i: sign * c for i, c in form.items()},
                   sign * (value - constant)) for sign in (1, -1)]
        asked += [(f"later stage {stage}", rows, {family.order[stage]: Fraction(1)}, None)
                  for stage in range(q, len(family.order))]
        proofs = []
        for label, system, objective, limit in asked:
            proof = _bound(system, columns, objective, limit)
            if isinstance(proof, str):
                return f"world {world}: {label} {proof}"
            proofs.append(proof)
        bounds[world] = WorldBounds(tuple(proofs[:q]), tuple(proofs[q:q + 2]), tuple(proofs[q + 2:]))
    certificate = NarrowingCertificate(values, value, tuple(witnesses), bounds)
    problems = verify_narrowing(family, box, renderer, certificate)
    return "; ".join(problems) if problems else certificate


def nominal(lp: TaggedLP) -> tuple[Fraction, ...] | str:
    """The nominal lexicographic optimum's stage values, else why none is certified."""
    return _nominal(released_family(lp, ())[0])


def nominal_start(lp: TaggedLP, renderer: Row) -> tuple[tuple[Fraction, ...], int, NarrowingCertificate] | str:
    """The nominal stage values, the shortest prefix pinning the renderer nominally and its certificate, else why
    there is none."""
    if not exact_row(renderer):
        return "the renderer is not an exact (form, constant) pair"
    nominal, _ = released_family(lp, ())
    values = _nominal(nominal)
    if isinstance(values, str):
        return values
    for q in range(_pinned_prefix(lp, renderer, values), len(values) + 1):
        found = _test(nominal, (), renderer, values[:q])
        if isinstance(found, NarrowingCertificate):
            return values, q, found
    return "no prefix pins the rendered value nominally"


def _pinned_prefix(lp: TaggedLP, renderer: Row, values: tuple[Fraction, ...]) -> int:
    """A lower bound on `nominal_start`'s shortest prefix: the first whose every world bounds the rendered form by its
    nominal value both ways (two of the bounds `_test` asks, so each shorter prefix fails `_test`); 0 where the
    renderer reads a variable no stage fixes. ``values``: the nominal stage values."""
    stage = {target: k for k, target in enumerate(lp.order)}
    if not set(renderer[0]) <= stage.keys():
        return 0
    family, _ = released_family(lp, ())
    form, n = renderer[0], len(lp.names)
    value = sum(c * values[stage[i]] for i, c in form.items())
    return next(q for q in range(len(values) + 1) if q == len(values) or all(
        not isinstance(_bound(joint_system(family, (), world, values[:q]), n, {i: sign * c for i, c in form.items()},
                              sign * value), str) for world in worlds(family) for sign in (1, -1)))


def _certify(lp: TaggedLP, renderer: Row, released: frozenset[str], values: tuple[Fraction, ...],
             shortest: int) -> NarrowingCertificate | str:
    if arbitrary := sorted(tag for tag in released
                           if tag not in lp.contracts or released & set(lp.contracts[tag].given)):
        return f"{arbitrary} may fail arbitrarily (no contract, or one given a released tag)"
    family, box = released_family(lp, released)
    reasons = []
    for q in range(shortest, len(values) + 1):   # a shorter prefix leaves the nominal world's renderer unpinned
        found = _test(family, box, renderer, values[:q])
        if isinstance(found, NarrowingCertificate):
            return found
        reasons.append(f"prefix {q}: {found}")
    return " | ".join(reasons)


def certify(lp: TaggedLP, renderer: Row, released: Collection[str]) -> NarrowingCertificate | str:
    """Test B for releasing ``released`` jointly, at the shortest prefix pinning the renderer nominally or a longer
    one: a verified certificate, else why it is refused or inconclusive."""
    start = nominal_start(lp, renderer)
    if isinstance(start, str):
        return start
    values, shortest, nominal = start
    return _certify(lp, renderer, frozenset(released), values, shortest) if released else nominal


def _release(lp: TaggedLP, renderer: Row, held: frozenset[str] = frozenset(), start=None, ends=None) -> Narrowed:
    """Release the tags but ``held`` one at a time in name order (the result depends on it), each only if the joint
    release so far still passes test B; the released tags' ``given`` tags stay kept, being premises of their
    contracts. ``start`` and ``ends``: ``lp``'s `nominal_start` and (some of) its `end_stages`, where known."""
    start = nominal_start(lp, renderer) if start is None else start
    if isinstance(start, str):
        raise DerivationError(f"the nominal LP has no certificate: {start}")
    values, shortest, certificate = start
    released: frozenset[str] = frozenset()
    known = ends or {}
    ends = {**known, **end_stages(lp, lp.tags - held - {tag for tag, _ in known})}
    for tag in sorted(lp.tags - held):
        if refuting(lp, renderer, values, shortest, {key: found for key, found in ends.items() if key[0] == tag}):
            continue
        found = _certify(lp, renderer, released | {tag}, values, shortest)
        if isinstance(found, NarrowingCertificate):
            released, certificate = released | {tag}, found
    family, box = released_family(lp, released)
    premises = {given for tag in released for given in lp.contracts[tag].given}
    return Narrowed(lp.tags - released | premises | held, family, box, renderer, certificate)


def world_at(lp: TaggedLP, tag: str, end: Fraction) -> TaggedLP:
    """``lp`` with ``tag`` failing at ``end`` of its contract, every other tag nominal."""
    def moved(row: TaggedRow) -> TaggedRow:
        return replace(row, bound=row.bound + row.shifts.get(tag, Fraction(0)) * end)
    return replace(lp, rows=tuple(map(moved, lp.rows)), disjunctions=tuple(
        tuple(tuple(map(moved, branch)) for branch in group) for group in lp.disjunctions))


def end_stages(lp: TaggedLP, tags) -> dict[tuple[str, Fraction], tuple[Fraction, ...] | str]:
    """By (tag, nonzero end of its interval contract) the stage values of that world (`world_at`)."""
    return {(tag, end): nominal(world_at(lp, tag, end)) for tag in sorted(tags)
            if isinstance(contract := lp.contracts.get(tag), Interval) for end in (contract.lo, contract.hi) if end}


def refuting(lp: TaggedLP, renderer: Row, values: tuple[Fraction, ...], shortest: int, ends: dict) -> str:
    """A tag of ``ends`` (`end_stages`) whose world moves a stage before ``shortest`` or, where the renderer reads
    stages only, the rendered value: a world of every family releasing it, so `_certify` refuses it at every prefix
    (a falsifier before its LPs, never a change of the result); else ""."""
    stage = {target: k for k, target in enumerate(lp.order)}
    staged = set(renderer[0]) <= stage.keys()
    for (tag, _), found in ends.items():
        if not isinstance(found, str) and (found[:shortest] != values[:shortest] or staged and sum(
                c * (found[stage[i]] - values[stage[i]]) for i, c in renderer[0].items())):
            return tag
    return ""


def component(lp: TaggedLP, renderer: Row) -> TaggedLP:
    """The LP of the renderer's component (`components`): its rows, stages, pins and disjunctions."""
    read = set(renderer[0]) if exact_row(renderer) else set()      # `nominal_start` refuses an inexact renderer
    joined = frozenset().union(*(part for part in components(lp) if part & read))
    return TaggedLP(
        lp.names, tuple(row for row in lp.rows if set(row.form) & joined),
        tuple(target for target in lp.order if target in joined), lp.contracts,
        {i: value for i, value in lp.pins.items() if i in joined},
        tuple(group for group in lp.disjunctions if any(set(row.form) & joined for branch in group for row in branch)))


def release(lp: TaggedLP, renderer: Row, start=None, ends=None) -> Narrowed:
    """A sufficient tag set for the rendered coefficient's value given that the derivation exists: its component's
    tags that test B cannot release jointly, and every other tag whose failure may be arbitrary or whose contract's
    ``given`` tags it rests on (other components factor out of the lexicographic optimum only under failures that keep
    their rows' support). With `exists`'s, a sufficient set for the coefficient. ``start`` and ``ends``: the
    component's (`component`) `nominal_start` and `end_stages`, where the caller has them."""
    local = component(lp, renderer)
    outside = lp.tags - local.tags      # factored out: sound only for failures keeping their rows' support
    arbitrary = frozenset(tag for tag in outside if tag not in lp.contracts)
    premises = frozenset(given for tag in outside - arbitrary for given in lp.contracts[tag].given)
    narrowed = _release(local, renderer, premises, start, ends)
    return replace(narrowed, kept=narrowed.kept | arbitrary)


def exists(lp: TaggedLP) -> Narrowed:
    """A sufficient tag set for the derivation's existence (every world has a lexicographic optimum): test B for the
    zero renderer over the whole LP. It may over-keep a tag that only moves values, where no stage is bounded
    jointly before the prefix that tag moves."""
    return _release(lp, ({}, Fraction(0)))


def sufficient(lp: TaggedLP, renderer: Row) -> frozenset[str]:
    """A checked sufficient tag set for the rendered coefficient: its value's (`release`) and existence's (`exists`)."""
    return release(lp, renderer).kept | exists(lp).kept
