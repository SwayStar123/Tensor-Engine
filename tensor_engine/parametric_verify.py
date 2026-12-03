"""Exact verification of parametric LP certificates and atlas coverage."""
from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from dataclasses import replace
from itertools import chain, combinations, product

from .errors import DerivationError
from .exponents import Envelope, Mono, normal
from .lp import Row, combination, satisfies
from .parametric import (Affine, AtlasEmpty, AtlasLeaf, AtlasSplit, AtlasTree,
                         DisjunctiveCertificate, FamilyCertificate, InfeasibleCertificate,
                         NarrowingCertificate, ParameterRegion, ParametricAtlas, ParametricFamily,
                         RegionalCertificate, UnboundedCertificate, Witness, World, WorldBounds)
from ._parametric_affine import (_affine_combination, _affine_difference, _affine_scale, _affine_slack,
                                 _has_symbolic_bounds, _linear_cell, _memoised_feasibility, _parameter_point,
                                 _region_failures, _region_inequalities, _strict_feasible)

def region_implies_nonnegative(region: ParameterRegion, form: Affine) -> bool:
    """Return whether a region exactly implies that an affine form is nonnegative."""
    return not _strict_feasible(
        _region_inequalities(region) + [(form[1], -form[0], True)]
    )


def certificate_primal(certificate: FamilyCertificate) -> tuple[Affine, ...] | None:
    """Return the certified optimal map, when the region has a finite optimum."""
    if isinstance(certificate, RegionalCertificate):
        return certificate.primal
    if isinstance(certificate, DisjunctiveCertificate):
        return certificate_primal(certificate.certificate)
    return None


def atlas_envelope(family: ParametricFamily, atlas: ParametricAtlas, variable: int) -> Envelope | Mono:
    """Render one continuous homogeneous regional optimum as an exactly checked envelope."""
    selected = []
    for certificate in atlas.regions:
        primal = certificate_primal(certificate)
        if primal is None:
            raise DerivationError(f"{family.names[variable]} has no finite regional map")
        form = primal[variable]
        if form[0]:
            raise DerivationError(f"{family.names[variable]} has a non-homogeneous regional map")
        selected.append((certificate.region, form))
    forms = tuple(dict.fromkeys(form for _, form in selected))
    groups = []
    for region, chosen in selected:
        group = tuple(form for form in forms if region_implies_nonnegative(
            region, _affine_difference(form, chosen)))
        groups.append(tuple(Mono.from_dict(dict(zip(family.parameters, form[1]))) for form in group))
    envelope = Envelope(tuple(groups))
    for region, chosen in selected:
        for group in envelope.groups:
            if not any(region_implies_nonnegative(region, (
                    -chosen[0],
                    tuple(a - term.get(name) for a, name in zip(chosen[1], family.parameters)),
            )) for term in group):
                raise DerivationError(f"{family.names[variable]} jumps across a regional hyperplane")
    # a region's group can be dominated by another region's on every ray: drop it (exact, `exponents.normal`)
    return normal(envelope.groups)


def _certificate_stage_values(certificate: FamilyCertificate) -> tuple[Affine, ...] | None:
    if isinstance(certificate, RegionalCertificate):
        return certificate.stage_values
    if isinstance(certificate, DisjunctiveCertificate):
        return _certificate_stage_values(certificate.certificate)
    return None


def _certificate_outcome(certificate: FamilyCertificate):
    """Return infeasible, finite, or unbounded with its exact finite prefix."""
    if isinstance(certificate, DisjunctiveCertificate):
        return _certificate_outcome(certificate.certificate)
    if isinstance(certificate, InfeasibleCertificate):
        return "infeasible", ()
    if isinstance(certificate, UnboundedCertificate):
        return "unbounded", certificate.stage_values
    return "finite", certificate.stage_values


def _check_family_part(family: ParametricFamily, rows, pins, where: str, inherited_pins: set[int]) -> list[str]:
    """The problems of one part's ``rows`` and ``pins`` (``inherited_pins``: the variables pinned outside it)."""
    problems = []
    if any(variable < 0 or variable >= len(family.names)
           for row in rows for variable in row.form):
        problems.append(f"{where}row refers to an absent variable")
    if any(pin.variable < 0 or pin.variable >= len(family.names) for pin in pins):
        problems.append(f"{where}pin refers to an absent variable")
    forms = [row.bound for row in rows] + [pin.value for pin in pins]
    if any(isinstance(form, tuple) and len(form[1]) != len(family.parameters) for form in forms):
        problems.append(f"{where}affine form has the wrong parameter dimension")
    variables = [pin.variable for pin in pins]
    if len(set(variables)) != len(variables) or any(v in inherited_pins for v in variables):
        problems.append(f"{where}family pins a variable more than once")
    return problems


def _family_structure_problems(family: ParametricFamily) -> list[str]:
    """Validate every row and pin before a certificate can index its primal."""
    base_pins = {pin.variable for pin in family.pins}
    problems = _check_family_part(family, family.rows, family.pins, "", set())
    prior_groups: set[int] = set()
    for group_index, group in enumerate(family.disjunctions):
        group_pins: set[int] = set()
        for branch_index, branch in enumerate(group):
            problems += _check_family_part(family, branch.rows, branch.pins,
                                           f"disjunction {group_index} branch {branch_index}: ",
                                           base_pins | prior_groups)
            group_pins.update(pin.variable for pin in branch.pins)
        prior_groups.update(group_pins)
    if any(row < 0 or row >= len(family.rows) for rows in family.failures for row in rows):
        problems.append("failure refers to an absent row")
    return problems


def _check_certificate(certificate: FamilyCertificate, dimensions: int, where: str) -> list[str]:
    """The problems of ``certificate``'s region forms, and of its inner and losing ones."""
    forms = (certificate.region.nonnegative + certificate.region.positive
             + certificate.region.equal)
    problems = [f"{where}affine form has the wrong parameter dimension"] if any(
        len(form[1]) != dimensions for form in forms) else []
    if isinstance(certificate, DisjunctiveCertificate):
        problems += _check_certificate(certificate.certificate, dimensions, where + "inner certificate: ")
        for index, losing in enumerate(certificate.losing):
            problems += _check_certificate(losing, dimensions, where + f"losing certificate {index}: ")
    return problems


def _check_tree(node: AtlasTree, dimensions: int, where: str) -> list[str]:
    """The problems of the split tree under ``node``."""
    if isinstance(node, AtlasEmpty):
        return []
    if isinstance(node, AtlasLeaf):
        return [] if type(node.certificate) is int else [f"{where}: split-tree leaf certificate is not an integer"]
    if not isinstance(node, AtlasSplit):
        return [f"{where}: split-tree node has invalid type"]
    problems = [f"{where}: split-tree form has the wrong parameter dimension"] if len(
        node.form[1]) != dimensions else []
    for side in ("negative", "equal", "positive"):
        problems += _check_tree(getattr(node, side), dimensions, f"{where}/{side}")
    return problems


def _atlas_structure_problems(
        atlas: ParametricAtlas | Sequence[RegionalCertificate], dimensions: int) -> list[str]:
    """Validate parameter-space forms before any feasibility query."""
    certificates = atlas.regions if isinstance(atlas, ParametricAtlas) else tuple(atlas)
    problems = [problem for index, certificate in enumerate(certificates)
                for problem in _check_certificate(certificate, dimensions, f"region {index}: ")]
    if isinstance(atlas, ParametricAtlas):
        problems += _check_tree(atlas.tree, dimensions, "root")
    return problems


def _branch_family(family: ParametricFamily, branch: int) -> ParametricFamily:
    selected = family.disjunctions[0][branch]
    return ParametricFamily(family.names, family.parameters, family.rows + selected.rows,
                            family.pins + selected.pins, family.order, family.disjunctions[1:])


def _verify_status(family: ParametricFamily, certificate: FamilyCertificate) -> list[str]:
    if any(variable < 0 or variable >= len(family.names)
           for row in family.rows for variable in row.form):
        return ["row refers to an absent variable"]
    if any(pin.variable < 0 or pin.variable >= len(family.names) for pin in family.pins):
        return ["pin refers to an absent variable"]
    if any(target < 0 or target >= len(family.names) for target in family.order):
        return ["objective order refers to an absent variable"]
    if len({pin.variable for pin in family.pins}) != len(family.pins):
        return ["family pins a variable more than once"]
    if len(set(family.order)) != len(family.order):
        return ["objective order repeats a variable"]
    if isinstance(certificate, DisjunctiveCertificate):
        if not family.disjunctions:
            return ["disjunctive certificate has no family disjunction to resolve"]
        if certificate.choices is None:
            return _verify_enumerated_disjunction(family, certificate)
        problems = []
        if len(certificate.choices) != len(family.disjunctions):
            return ["disjunctive choice count differs from the family"]
        relaxation = replace(family, disjunctions=())
        inner = replace(certificate.certificate, region=certificate.region)
        problems.extend("relaxation: " + item for item in _verify_status(relaxation, inner))
        primal = certificate_primal(certificate.certificate)
        if primal is None:
            return problems + ["disjunctive relaxation has no finite primal map"]
        assumptions = _region_inequalities(certificate.region)
        for group, choice in enumerate(certificate.choices):
            if choice < 0 or choice >= len(family.disjunctions[group]):
                problems.append(f"disjunction {group} choice refers to an absent branch")
                continue
            branch = family.disjunctions[group][choice]
            for row, item in enumerate(branch.rows):
                slack = _affine_slack(item, primal, len(family.parameters))
                if _strict_feasible(assumptions + [(slack[1], -slack[0], True)]):
                    problems.append(f"disjunction {group} branch row {row} is not a region guard")
            for pin, item in enumerate(branch.pins):
                difference = _affine_difference(primal[item.variable], item.value)
                for sign in (Fraction(1), Fraction(-1)):
                    failure = _affine_scale(sign, difference)
                    if _strict_feasible(assumptions + [(failure[1], -failure[0], True)]):
                        problems.append(f"disjunction {group} branch pin {pin} is not fixed on the region")
                        break
        return problems
    if isinstance(certificate, RegionalCertificate):
        if family.disjunctions:
            return ["regional certificate does not resolve the family's disjunctions"]
        return verify_region(family, certificate)
    if isinstance(certificate, InfeasibleCertificate):
        problems = []
        if family.disjunctions:
            return ["infeasible certificate does not resolve the family's disjunctions"]
        if any(row < 0 or row >= len(family.rows) for row in certificate.multipliers):
            return ["Farkas certificate refers to an absent row"]
        if any(len(form[1]) != len(family.parameters)
               for form in (list(certificate.region.nonnegative) + list(certificate.region.positive)
                            + list(certificate.region.equal) + [row.bound for row in family.rows]
                            + [pin.value for pin in family.pins])):
            return ["affine form has the wrong parameter dimension"]
        if any(value < 0 for value in certificate.multipliers.values()):
            problems.append("Farkas certificate has a negative multiplier")
        combined = combination([(row.form, Fraction(0)) for row in family.rows], certificate.multipliers)
        pinned = {pin.variable: pin for pin in family.pins}
        free = {variable: value for variable, value in combined.items()
                if variable not in pinned and value}
        if free:
            problems.append("Farkas certificate leaves free coefficients")
        contradiction = _affine_combination(
            [(value, family.rows[row].bound) for row, value in certificate.multipliers.items()]
            + [(-value, pinned[variable].value) for variable, value in combined.items() if variable in pinned],
            len(family.parameters))
        if _strict_feasible(_region_inequalities(certificate.region)
                            + [(tuple(-x for x in contradiction[1]), contradiction[0], False)]):
            problems.append("Farkas certificate is not contradictory throughout its region")
        return problems
    problems = []
    if family.disjunctions:
        return ["unbounded certificate does not resolve the family's disjunctions"]
    if certificate.stage < 0 or certificate.stage >= len(family.order):
        return ["unbounded certificate refers to an absent stage"]
    if len(certificate.direction) != len(family.names):
        return ["unbounded direction has the wrong dimension"]
    k = len(family.parameters)
    forms = (list(certificate.region.nonnegative) + list(certificate.region.positive)
             + list(certificate.region.equal) + [row.bound for row in family.rows]
             + [pin.value for pin in family.pins] + list(certificate.witness)
             + list(certificate.stage_values))
    if any(len(form[1]) != k for form in forms):
        return ["affine form has the wrong parameter dimension"]
    if len(certificate.witness) != len(family.names):
        problems.append("unbounded certificate has no feasible regional witness")
    else:
        prefix = RegionalCertificate(certificate.region, certificate.witness, certificate.duals,
                                     certificate.stage_values)
        prefix_family = replace(family, order=family.order[:certificate.stage])
        problems.extend("finite prefix: " + item for item in verify_region(prefix_family, prefix))
    for row, item in enumerate(family.rows):
        if sum(value * certificate.direction[i] for i, value in item.form.items()) > 0:
            problems.append(f"unbounded direction violates row {row}")
    fixed = {pin.variable for pin in family.pins} | set(family.order[:certificate.stage])
    if any(certificate.direction[i] for i in fixed):
        problems.append("unbounded direction moves a fixed coordinate")
    target = family.order[certificate.stage]
    if certificate.direction[target] <= 0:
        problems.append(f"stage {family.names[target]} does not increase along unbounded direction")
    return problems


def _verify_enumerated_disjunction(
        family: ParametricFamily, certificate: DisjunctiveCertificate) -> list[str]:
    problems = []
    if not family.disjunctions or not family.disjunctions[0]:
        return ["winner refers to an absent branch"]
    if certificate.winner is None or not 0 <= certificate.winner < len(family.disjunctions[0]):
        return ["winner refers to an absent branch"]
    if len(certificate.losing) != len(family.disjunctions[0]) - 1:
        return ["a losing branch certificate is missing"]
    winner_family = _branch_family(family, certificate.winner)
    winner = replace(certificate.certificate, region=certificate.region)
    problems.extend("winner: " + item for item in _verify_status(winner_family, winner))

    def can_beat(ours, theirs):
        ours_status, ours_values = ours
        theirs_status, theirs_values = theirs
        if theirs_status == "infeasible":
            return False
        if ours_status == "infeasible":
            return True
        equalities = []
        assumptions = _region_inequalities(certificate.region)
        for ours_value, theirs_value in zip(ours_values, theirs_values):
            difference = _affine_difference(ours_value, theirs_value)
            if _strict_feasible(assumptions + equalities
                                + [(difference[1], -difference[0], True)]):
                return True
            equalities.extend(((difference[1], -difference[0], False),
                               (tuple(-x for x in difference[1]), difference[0], False)))
        theirs_ends_first = len(theirs_values) < len(ours_values)
        same_stage_against_finite = (len(theirs_values) == len(ours_values)
                                     and ours_status == "finite")
        return (theirs_status == "unbounded"
                and (theirs_ends_first or same_stage_against_finite)
                and _strict_feasible(assumptions + equalities))

    losing_index = 0
    for branch in range(len(family.disjunctions[0])):
        if branch == certificate.winner:
            continue
        other = certificate.losing[losing_index]
        losing_index += 1
        branch_family = _branch_family(family, branch)
        narrowed = replace(other, region=certificate.region)
        problems.extend(f"branch {branch}: {item}" for item in _verify_status(branch_family, narrowed))
        ours_values = _certificate_outcome(certificate.certificate)
        their_values = _certificate_outcome(other)
        if can_beat(ours_values, their_values):
            detail = ("unbounded branch can beat the winner"
                      if their_values[0] == "unbounded"
                      else "feasible branch beats the infeasible winner"
                      if ours_values[0] == "infeasible"
                      else "bound can beat the winner")
            problems.append(f"branch {branch}: {detail}")
    return problems


def verify_region(family: ParametricFamily, certificate: RegionalCertificate) -> list[str]:
    """Rebuild all affine primal, pin, and lexicographic dual identities."""
    problems: list[str] = []
    k = len(family.parameters)
    family_forms = ([row.bound for row in family.rows] + [pin.value for pin in family.pins])
    region_forms = (list(certificate.region.nonnegative) + list(certificate.region.positive)
                    + list(certificate.region.equal))
    if any(len(form[1]) != k for form in family_forms + list(certificate.primal)
           + list(certificate.stage_values) + region_forms):
        return ["affine form has the wrong parameter dimension"]
    if any(variable < 0 or variable >= len(family.names)
           for row in family.rows for variable in row.form):
        return ["row refers to an absent variable"]
    if any(pin.variable < 0 or pin.variable >= len(family.names) for pin in family.pins):
        return ["pin refers to an absent variable"]
    if any(target < 0 or target >= len(family.names) for target in family.order):
        return ["objective order refers to an absent variable"]
    if len({pin.variable for pin in family.pins}) != len(family.pins):
        return ["family pins a variable more than once"]
    if len(set(family.order)) != len(family.order):
        return ["objective order repeats a variable"]
    if len(certificate.primal) != len(family.names):
        return ["primal map has the wrong dimension"]
    if len(certificate.duals) != len(family.order):
        problems.append("stage dual count differs from the objective order")
    if len(certificate.stage_values) != len(family.order):
        problems.append("stage value count differs from the objective order")
    forms = certificate.primal
    for pin in family.pins:
        if pin.variable >= len(forms) or forms[pin.variable] != pin.value:
            problems.append(f"pin {family.names[pin.variable]} is not reproduced by the primal map")
    slacks = [_affine_slack(row, forms, k) for row in family.rows]
    assumptions = _region_inequalities(certificate.region)
    for row, slack in enumerate(slacks):
        if _strict_feasible(assumptions + [(slack[1], -slack[0], True)]):
            problems.append(f"row {row} feasibility is not a region guard")
    fixed = {pin.variable for pin in family.pins}
    row_forms = [(row.form, Fraction(0)) for row in family.rows]
    for stage, (target, dual) in enumerate(zip(family.order, certificate.duals)):
        name = family.names[target]
        if any(row < 0 or row >= len(family.rows) for row in dual):
            problems.append(f"stage {name}: dual refers to an absent row")
            continue
        if any(value < 0 for value in dual.values()):
            problems.append(f"stage {name}: negative dual multiplier")
        combined = combination(row_forms, dual)
        combined[target] = combined.get(target, Fraction(0)) - 1
        residual = {i: value for i, value in combined.items() if i not in fixed and value}
        if residual:
            problems.append(f"stage {name}: dual leaves free coefficients {residual}")
        bound = _affine_combination(
            [(multiplier, family.rows[row].bound) for row, multiplier in dual.items()]
            + [(-coefficient, forms[variable]) for variable, coefficient in combined.items()], k)
        if stage >= len(certificate.stage_values) or certificate.stage_values[stage] != forms[target]:
            problems.append(f"stage {name}: value is not the primal objective map")
        if stage < len(certificate.stage_values) and bound != certificate.stage_values[stage]:
            problems.append(f"stage {name}: primal and dual affine values differ")
        fixed.add(target)
    return problems


@_memoised_feasibility()
def verify_atlas(family: ParametricFamily,
                 atlas: ParametricAtlas | Sequence[RegionalCertificate]) -> list[str]:
    """Verify regional identities and exact coverage of the nonnegative orthant."""
    certificates = atlas.regions if isinstance(atlas, ParametricAtlas) else tuple(atlas)
    problems: list[str] = _family_structure_problems(family)
    problems.extend(_atlas_structure_problems(atlas, len(family.parameters)))
    if family.failures:
        problems.append("an atlas does not cover the family's failure worlds")
    if problems:
        return problems
    for index, certificate in enumerate(certificates):
        checked_family = family
        if _has_symbolic_bounds(family):
            point = _relative_interior(certificate.region, len(family.parameters))
            if point is None:
                problems.append(f"region {index}: piecewise bound region has no representative point")
                continue
            checked_family, active = _linear_cell(family, point)
            for guard in active:
                if not region_implies_nonnegative(certificate.region, guard):
                    problems.append(f"region {index}: active piece is not guarded throughout the region")
        problems.extend(f"region {index}: {problem}" for problem in _verify_status(checked_family, certificate))
    if not certificates:
        return problems + ["atlas does not cover the nonnegative parameter cone"]
    if isinstance(atlas, ParametricAtlas):
        orthant = [
            (tuple(Fraction(-1) if i == j else Fraction(0)
                   for i in range(len(family.parameters))), Fraction(0), False)
            for j in range(len(family.parameters))
        ]

        def visit(node: AtlasTree, path, where: str):
            if isinstance(node, AtlasEmpty):
                if _strict_feasible(orthant + path):
                    problems.append(f"{where}: split-tree empty leaf is feasible")
                return
            if isinstance(node, AtlasLeaf):
                if node.certificate < 0 or node.certificate >= len(certificates):
                    problems.append(f"{where}: split-tree leaf refers to an absent region")
                    return
                region = certificates[node.certificate].region
                failures = [[(form[1], -form[0], True)] for form in region.nonnegative]
                failures += [[(form[1], -form[0], False)] for form in region.positive]
                failures += [[(form[1], -form[0], True),
                              (tuple(-x for x in form[1]), form[0], True)]
                             for form in region.equal]
                for alternatives in failures:
                    if any(_strict_feasible(orthant + path + [choice])
                           for choice in alternatives):
                        problems.append(
                            f"{where}: split-tree leaf is not inside region {node.certificate}")
                        return
                return
            constant, coefficients = node.form
            negative = (coefficients, -constant, True)
            positive = (tuple(-x for x in coefficients), constant, True)
            at_most = (tuple(-x for x in coefficients), constant, False)
            at_least = (coefficients, -constant, False)
            visit(node.negative, path + [negative], where + "/negative")
            visit(node.equal, path + [at_most, at_least], where + "/equal")
            visit(node.positive, path + [positive], where + "/positive")

        visit(atlas.tree, [], "root")
        return problems
    choices = [_region_failures(certificate.region) for certificate in certificates]
    if any(not failures for failures in choices):
        return problems
    nonnegative = [
        (tuple(Fraction(-1) if i == j else Fraction(0) for i in range(len(family.parameters))),
         Fraction(0), False)
        for j in range(len(family.parameters))
    ]
    for selected in product(*choices):
        for alternatives in product(*selected):
            if _strict_feasible(nonnegative + list(alternatives)):
                problems.append("atlas does not cover the nonnegative parameter cone")
                return problems
    return problems

def _relative_interior(region: ParameterRegion, dimensions: int) -> tuple[Fraction, ...] | None:
    """Find a point of the nonnegative orthant away from every inequality that is not fixed there: one the region's
    forms imply together with the orthant's (a boundary ray of the cone) is read as an equality."""
    equalities = ParameterRegion(equal=region.equal)
    inequalities = _region_inequalities(equalities)
    orthant = tuple((Fraction(0), tuple(Fraction(i == j) for i in range(dimensions))) for j in range(dimensions))
    within = ParameterRegion(region.nonnegative + orthant, region.positive, region.equal)
    for form in region.nonnegative:
        fixed = region_implies_nonnegative(within, _affine_scale(-1, form))
        inequalities.append((tuple(-value for value in form[1]), form[0], not fixed))
    inequalities.extend((tuple(-value for value in form[1]), form[0], True)
                        for form in region.positive)
    return _parameter_point(inequalities, dimensions)


def failure_sets(family: ParametricFamily) -> list[tuple[int, ...]]:
    """Every combination of the family's failures."""
    count = len(family.failures)
    return list(chain.from_iterable(combinations(range(count), size) for size in range(count + 1)))


def worlds(family: ParametricFamily) -> list[World]:
    """Every combination of failures with one branch per disjunction."""
    return list(product(failure_sets(family), product(*(range(len(group)) for group in family.disjunctions))))


def box_vertices(box: Sequence[tuple[Fraction, Fraction]]) -> list[tuple[Fraction, ...]]:
    """The distinct vertices of a parameter box of (lo, hi) intervals."""
    return list(dict.fromkeys(product(*box)))


def _joint(form: dict[int, Fraction], bound: Affine, n: int) -> Row:
    """``form . x <= c + a . θ`` as a row over (x, θ)."""
    return {**form, **{n + p: -a for p, a in enumerate(bound[1]) if a}}, bound[0]


def joint_system(family: ParametricFamily, box: Sequence[tuple[Fraction, Fraction]], world: World,
                 values: Sequence[Fraction]) -> list[Row]:
    """A world's rows over the variables then the parameters: its surviving rows, its branches' rows, its pins as row
    pairs, the box, then the first ``len(values)`` stages fixed to ``values`` as row pairs."""
    failed, branch = world
    n = len(family.names)
    removed = {row for failure in failed for row in family.failures[failure]}
    rows = [row for index, row in enumerate(family.rows) if index not in removed]
    pins = list(family.pins)
    for group, choice in zip(family.disjunctions, branch):
        rows += group[choice].rows
        pins += group[choice].pins
    system = [_joint(row.form, row.bound, n) for row in rows]
    equalities = [({pin.variable: Fraction(1)}, pin.value) for pin in pins]
    for form, value in equalities:
        system += [_joint(form, value, n), _joint({i: -c for i, c in form.items()}, _affine_scale(-1, value), n)]
    for p, (lo, hi) in enumerate(box):
        system += [({n + p: Fraction(1)}, hi), ({n + p: Fraction(-1)}, -lo)]
    for target, value in zip(family.order, values):
        system += [({target: Fraction(1)}, value), ({target: Fraction(-1)}, -value)]
    return system


def combined_bound(rows: Sequence[Row], multipliers: dict[int, Fraction]) -> Fraction:
    """The multiplier-weighted sum of the rows' bounds."""
    return sum((value * rows[row][1] for row, value in multipliers.items()), Fraction(0))


def _proves(rows: Sequence[Row], objective: dict[int, Fraction], limit: Fraction | None,
            multipliers: dict[int, Fraction]) -> bool:
    """Whether nonnegative ``multipliers`` combine ``rows`` into ``objective`` <= ``limit`` (any bound when None), or
    into 0 <= a negative number (the rows are empty)."""
    if any(row < 0 or row >= len(rows) or value < 0 for row, value in multipliers.items()):
        return False
    combined = {i: c for i, c in combination(rows, multipliers).items() if c}
    bound = combined_bound(rows, multipliers)
    target = {i: c for i, c in objective.items() if c}
    return combined == target and (limit is None or bound <= limit) or not combined and bound < 0


def rational(value) -> bool:
    """Whether ``value`` is an exact rational: an int (not a bool) or a Fraction."""
    return type(value) in (int, Fraction)


def _indices(values) -> bool:
    """Whether ``values`` is a tuple of int indices."""
    return type(values) is tuple and all(type(value) is int for value in values)


def _form(form) -> bool:
    """Whether ``form`` is a dict from int indices to exact rationals."""
    return type(form) is dict and all(type(i) is int and rational(c) for i, c in form.items())


def exact_row(row) -> bool:
    """Whether ``row`` is an exact (form, bound) pair."""
    return type(row) is tuple and len(row) == 2 and _form(row[0]) and rational(row[1])


def _affine(bound, k: int) -> bool:
    return (type(bound) is tuple and len(bound) == 2 and rational(bound[0]) and type(bound[1]) is tuple
            and len(bound[1]) == k and all(map(rational, bound[1])))


def _world(world) -> bool:
    return type(world) is tuple and len(world) == 2 and all(map(_indices, world))


def _box(box) -> bool:
    return type(box) is tuple and all(type(interval) is tuple and len(interval) == 2 and all(map(rational, interval))
                                      for interval in box)


def _witness(witness) -> bool:
    return (type(witness) is Witness and _world(witness.world) and type(witness.vertex) is tuple
            and type(witness.point) is tuple and all(map(rational, witness.vertex + witness.point)))


def _proofs(world, proofs) -> bool:
    return _world(world) and type(proofs) is WorldBounds and all(
        type(part) is tuple and all(map(_form, part)) for part in (proofs.prefix, proofs.render, proofs.later))


def _shape_problems(family: ParametricFamily, region_box, renderer, certificate: NarrowingCertificate) -> list[str]:
    """What a narrowing check cannot read exactly: indices that are not ints, numbers that are not exact rationals,
    bounds that are not affine, a malformed renderer, box or certificate."""
    branches = [branch for group in family.disjunctions for branch in group]
    rows = [*family.rows, *(row for branch in branches for row in branch.rows)]
    pins = [*family.pins, *(pin for branch in branches for pin in branch.pins)]
    problems = []
    if not (all(_form(row.form) for row in rows) and all(type(pin.variable) is int for pin in pins)
            and _indices(family.order) and type(family.failures) is tuple and all(map(_indices, family.failures))):
        problems.append("an index is not an int, or a coefficient not an int or a Fraction")
    if not all(_affine(bound, len(family.parameters)) for bound in [row.bound for row in rows]
               + [pin.value for pin in pins]):
        problems.append("a bound is not an exact affine form")
    if not (exact_row(renderer) and _box(region_box)):
        problems.append("the renderer or the box is not exact")
    if type(certificate) is not NarrowingCertificate:
        return [*problems, "the certificate is not a NarrowingCertificate"]
    if not (type(certificate.values) is tuple and all(map(rational, certificate.values))
            and rational(certificate.value) and type(certificate.witnesses) is tuple
            and all(map(_witness, certificate.witnesses)) and type(certificate.bounds) is dict
            and all(_proofs(world, proofs) for world, proofs in certificate.bounds.items())):
        problems.append("the certificate is not exact")
    return problems


def verify_narrowing(family: ParametricFamily, region_box: Sequence[tuple[Fraction, Fraction]], renderer: Row,
                     certificate: NarrowingCertificate) -> list[str]:
    """Re-check exactly that every world (failure choice, parameter in the box) attains the certified prefix, none
    exceeds it, the renderer is pinned there and every later stage is bounded, so each world's optimum renders it."""
    if problems := _shape_problems(family, region_box, renderer, certificate):
        return problems
    problems = _family_structure_problems(family)
    n, values, order = len(family.names), certificate.values, family.order
    if any(i < 0 or i >= n for i in chain(order, renderer[0])):
        problems.append("objective order or renderer refers to an absent variable")
    if len(region_box) != len(family.parameters) or any(not lo <= 0 <= hi for lo, hi in region_box):
        problems.append("the box is not an interval around zero per parameter")
    if len(values) > len(order):
        problems.append("more prefix values than stages")
    if problems:
        return problems
    vertices, every = box_vertices(region_box), worlds(family)
    covered: dict[World, set] = {}
    for index, witness in enumerate(certificate.witnesses):
        if witness.world in every and witness.vertex in vertices and len(witness.point) == n and satisfies(
                joint_system(family, region_box, witness.world, values), witness.point + witness.vertex):
            covered.setdefault(witness.world, set()).add(witness.vertex)
        else:
            problems.append(f"witness {index} ({witness.world} at ({', '.join(map(str, witness.vertex))})) is not "
                            "a prefix point of a world at a box vertex")
    for failed in failure_sets(family):
        if not any(covered.get(world, set()) >= set(vertices) for world in every if world[0] == failed):
            problems.append(f"failures {failed}: no union branch attains the prefix at every box vertex")
    form, constant = renderer
    for world in every:
        proofs = certificate.bounds.get(world)
        if proofs is None or (len(proofs.prefix), len(proofs.render), len(proofs.later)) != (
                len(values), 2, len(order) - len(values)):
            problems.append(f"world {world}: its bounds are missing")
            continue
        for stage, (target, proof) in enumerate(zip(values, proofs.prefix)):
            if not _proves(joint_system(family, region_box, world, values[:stage]), {order[stage]: Fraction(1)},
                           target, proof):
                problems.append(f"world {world}: stage {stage} may exceed {target}")
        rows = joint_system(family, region_box, world, values)
        for sign, proof in zip((1, -1), proofs.render):
            if not _proves(rows, {i: sign * c for i, c in form.items()}, sign * (certificate.value - constant), proof):
                problems.append(f"world {world}: the rendered value may {'exceed' if sign > 0 else 'fall below'} "
                                f"{certificate.value}")
        for stage, proof in enumerate(proofs.later, len(values)):
            if not _proves(rows, {order[stage]: Fraction(1)}, None, proof):
                problems.append(f"world {world}: later stage {stage} is not bounded")
    return problems
