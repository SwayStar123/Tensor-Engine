"""Per-coefficient sufficient tag sets: tags released jointly while an exact certificate shows the coefficient (and
the derivation's existence) survives every admitted failure of the released ones."""
from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from fractions import Fraction

from .errors import DerivationError
from .lp import Polyhedron, Row, dot, exact_dual, infeasibility_witness, rational_point
from .parametric import (NarrowingCertificate, ParametricBranch, ParametricFamily, ParametricPin, ParametricRow,
                         Witness, WorldBounds)
from .parametric_verify import box_vertices, failure_sets, joint_system, verify_narrowing, worlds

Box = tuple[tuple[Fraction, Fraction], ...]
ONE = Fraction(1)


@dataclass(frozen=True)
class Contract:
    """How a tag may fail while every tag of ``given`` holds: each row it shifts moves by its coefficient times one
    shared θ in [lo, hi] (``deletion``: each row it removes vanishes, all together). A tag without one, or whose
    ``given`` tag is released with it, may fail arbitrarily."""

    lo: Fraction = Fraction(0)
    hi: Fraction = Fraction(0)
    deletion: bool = False
    given: tuple[str, ...] = ()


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
    """Maximise ``order``'s variables in turn over tagged rows, ``pins`` and untagged ``disjunctions`` (unions the
    optimizer picks a branch of)."""

    names: tuple[str, ...]
    rows: tuple[TaggedRow, ...]
    order: tuple[int, ...]
    contracts: dict[str, Contract] = field(default_factory=dict)
    pins: dict[int, Fraction] = field(default_factory=dict)
    disjunctions: tuple[tuple[tuple[Row, ...], ...], ...] = ()

    def __post_init__(self):
        against = sorted({tag for row in self.rows for tag in row.shifts if tag in self.contracts
                          and self.contracts[tag].deletion}
                         | {tag for row in self.rows for tag in row.removes if tag in self.contracts
                            and not self.contracts[tag].deletion}
                         | {tag for tag, contract in self.contracts.items() if not contract.lo <= 0 <= contract.hi
                            or contract.deletion and (contract.lo or contract.hi)})
        if against:
            raise ValueError(f"tags {against} act against their contracts")

    @property
    def tags(self) -> frozenset[str]:
        return frozenset(tag for row in self.rows for tag in (*row.shifts, *row.removes))


@dataclass(frozen=True)
class Narrowed:
    """A checked sufficient tag set: ``certificate`` holds on every world of ``family`` over ``box`` (``kept``
    holding, the released tags failing by their contracts)."""

    kept: frozenset[str]
    family: ParametricFamily
    box: Box
    renderer: Row
    certificate: NarrowingCertificate


def components(lp: TaggedLP) -> list[frozenset[int]]:
    """The variables joined by each row, disjunction and tag (a tag fails once for all its rows, and with the tags its
    contract is given)."""
    def touched(tag):
        return {i for row in lp.rows if tag in row.shifts or tag in row.removes for i in row.form}

    joins = [set(row.form) for row in lp.rows]
    joins += [{i for branch in group for form, _ in branch for i in form} for group in lp.disjunctions]
    joins += [touched(tag).union(*map(touched, lp.contracts[tag].given if tag in lp.contracts else ()))
              for tag in lp.tags]
    parts = [frozenset({i}) for i in range(len(lp.names))]
    for join in joins:
        touching = [part for part in parts if part & join]
        if touching:
            parts = [part for part in parts if not part & join] + [frozenset().union(*touching)]
    return sorted(parts, key=min)


def released_family(lp: TaggedLP, released: Collection[str]) -> tuple[ParametricFamily, Box]:
    """The worlds where the ``released`` tags fail by their contracts: one parameter per interval tag, one failure per
    deletion tag."""
    interval = sorted(tag for tag in released if not lp.contracts[tag].deletion)
    deletion = sorted(tag for tag in released if lp.contracts[tag].deletion)
    zeros = (Fraction(0),) * len(interval)
    rows = tuple(ParametricRow(row.form, (row.bound, tuple(row.shifts.get(tag, Fraction(0)) for tag in interval)))
                 for row in lp.rows)
    branches = tuple(tuple(ParametricBranch(tuple(ParametricRow(form, (bound, zeros)) for form, bound in branch))
                           for branch in group) for group in lp.disjunctions)
    failures = tuple(tuple(index for index, row in enumerate(lp.rows) if tag in row.removes) for tag in deletion)
    family = ParametricFamily(lp.names, tuple(interval), rows,
                              tuple(ParametricPin(i, (value, zeros)) for i, value in sorted(lp.pins.items())),
                              lp.order, branches, failures)
    return family, tuple((lp.contracts[tag].lo, lp.contracts[tag].hi) for tag in interval)


def _value(rows: Sequence[Row], multipliers: dict[int, Fraction]) -> Fraction:
    return sum((value * rows[row][1] for row, value in multipliers.items()), Fraction(0))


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
    if limit is not None and _value(rows, proof) > limit:
        return f"may exceed {limit}"
    return proof


def _point(rows: list[Row], columns: int, fixed: dict[int, Fraction]) -> list[Fraction] | None:
    """An exact point of ``rows`` with the ``fixed`` coordinates, or None where none is found."""
    result = Polyhedron(rows, columns).maximize({}, fixed)
    if not result.optimal:
        return None
    try:
        return rational_point(rows, fixed, result.x)
    except ValueError:
        return None


def _nominal(family: ParametricFamily) -> tuple[Fraction, ...] | str:
    """The nominal lexicographic optimum's exact stage values (the best union branch's), else why there is none."""
    n, best = len(family.names), None
    for world in worlds(family):
        values: list[Fraction] = []
        for target in family.order:
            rows = joint_system(family, (), world, values)
            result = Polyhedron(rows, n).maximize({target: ONE})
            if result.status == "infeasible" and not values:
                break
            if not result.optimal:
                return f"branch {world[1]}: stage {len(values)} is {result.status}"
            proof = _bound(rows, n, {target: ONE}, None)
            try:
                point = rational_point(rows, {}, result.x)
            except ValueError as error:
                return f"branch {world[1]}: stage {len(values)} is inexact ({error})"
            if isinstance(proof, str) or _value(rows, proof) != point[target]:
                return f"branch {world[1]}: stage {len(values)} has no exact optimum"
            values.append(point[target])
        else:
            best = tuple(values) if best is None else max(best, tuple(values))
    return "the nominal LP is infeasible" if best is None else best


def _test(family: ParametricFamily, box: Box, renderer: Row,
          values: tuple[Fraction, ...]) -> NarrowingCertificate | str:
    """Test B at the prefix ``values``: a verified certificate, else why the worlds may leave it."""
    n = len(family.names)
    columns, vertices, witnesses = n + len(family.parameters), box_vertices(box), []
    for failed in failure_sets(family):
        for world in (world for world in worlds(family) if world[0] == failed):
            rows = joint_system(family, box, world, values)
            points = [_point(rows, columns, {n + p: c for p, c in enumerate(vertex)}) for vertex in vertices]
            if all(point is not None for point in points):
                witnesses += [Witness(world, vertex, tuple(point[:n])) for vertex, point in zip(vertices, points)]
                break
        else:
            return f"failures {failed}: no union branch attains the prefix at every box vertex"
    form, constant = renderer
    value = dot(form, witnesses[0].point) + constant
    bounds, q = {}, len(values)
    for world in worlds(family):
        rows = joint_system(family, box, world, values)
        asked = [(f"stage {stage}", joint_system(family, box, world, values[:stage]), {family.order[stage]: ONE},
                  target) for stage, target in enumerate(values)]
        asked += [(f"the rendered value times {sign}", rows, {i: sign * c for i, c in form.items()},
                   sign * (value - constant)) for sign in (1, -1)]
        asked += [(f"later stage {stage}", rows, {family.order[stage]: ONE}, None)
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


def certify(lp: TaggedLP, renderer: Row, released: Collection[str]) -> NarrowingCertificate | str:
    """Test B for releasing ``released`` jointly, at the shortest prefix pinning the renderer nominally or a longer
    one: a verified certificate, else why it is refused or inconclusive."""
    released = frozenset(released)
    if arbitrary := sorted(tag for tag in released
                           if tag not in lp.contracts or released & set(lp.contracts[tag].given)):
        return f"{arbitrary} may fail arbitrarily (no contract, or one given a released tag)"
    nominal, _ = released_family(lp, ())
    values = _nominal(nominal)
    if isinstance(values, str):
        return values
    family, box = released_family(lp, released)
    reasons = []
    for q in range(len(values) + 1):
        if not reasons and isinstance(_test(nominal, (), renderer, values[:q]), str):
            continue
        found = _test(family, box, renderer, values[:q])
        if isinstance(found, NarrowingCertificate):
            return found
        reasons.append(f"prefix {q}: {found}")
    return " | ".join(reasons) or "no prefix pins the rendered value nominally"


def _release(lp: TaggedLP, renderer: Row) -> Narrowed:
    """Release the tags one at a time in name order, each only if the joint release so far still passes test B."""
    released: frozenset[str] = frozenset()
    certificate = certify(lp, renderer, released)
    if isinstance(certificate, str):
        raise DerivationError(f"the nominal LP has no certificate: {certificate}")
    for tag in sorted(lp.tags):
        found = certify(lp, renderer, released | {tag})
        if isinstance(found, NarrowingCertificate):
            released, certificate = released | {tag}, found
    family, box = released_family(lp, released)
    return Narrowed(lp.tags - released, family, box, renderer, certificate)


def release(lp: TaggedLP, renderer: Row) -> Narrowed:
    """The tags the rendered coefficient's value rests on given that the derivation exists (`exists`): those of its
    component that test B cannot release jointly (every other component factors out of the lexicographic optimum)."""
    component = frozenset().union(*(part for part in components(lp) if part & set(renderer[0])))
    local = TaggedLP(
        lp.names, tuple(row for row in lp.rows if set(row.form) & component),
        tuple(target for target in lp.order if target in component), lp.contracts,
        {i: value for i, value in lp.pins.items() if i in component},
        tuple(group for group in lp.disjunctions
              if any(set(form) & component for branch in group for form, _ in branch)))
    return _release(local, renderer)


def exists(lp: TaggedLP) -> Narrowed:
    """The tags the derivation's existence rests on (every world has a lexicographic optimum): test B for the zero
    renderer over the whole LP."""
    return _release(lp, ({}, Fraction(0)))
