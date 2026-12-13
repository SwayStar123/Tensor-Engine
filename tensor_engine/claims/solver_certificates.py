"""Render corpus LP, search, envelope, and uniqueness certificates."""
from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from .. import frozen_reads, solve
from ..assumptions import DESIDERATA
from ..exponents import Affine, Envelope, Mono, Var, is_envelope, is_mono
from ..errors import CertificateValidationError
from ..lp import TOL, Inexact, combination, infeasibility_witness, rational, rational_point, solve_exact
from ..lp import exact_dual as lp_exact_dual
from ..lp import Certificate, Polyhedron, Row, SearchCertificate, SearchNode, verify as verify_certificate
from .core import lean_q

CERT_DIR = Path(__file__).resolve().parents[2] / "formal" / "TensorEngine" / "Proofs" / "Solver"


@dataclass
class LexSolve:
    """One `_solve_axis` call, as the engine made it."""
    rows: list            # [(Affine, why)], each meaning expr <= 0
    variables: list[Var]
    order: list[Var]
    axis: str | dict
    pinned: dict[Var, Fraction]
    solution: dict[Var, Fraction]
    desiderata: tuple = ()  # the `solve.Desideratum`s of the derivation's final solve (`capture` fills them in)
    requested: tuple = ()   # requirements actually passed to this final solver call
    loss: tuple = ()        # names of the tensors the loss reads (`capture` fills them in)
    reads: tuple = ()       # names of the tensors ops read against an O(1) scale of their own (`rules._regime`)
    parameter_reads: tuple = ()     # names of the parameters ops read so
    enforced: bool = False  # solved over the union the desiderata make (`solve._enforce`), not over the rows alone
    pruning: solve.Pruning | None = None
    # the final solve's formal build and build where `frozen_reads.greatest` certified its frozen reads
    fixed_point: tuple[frozen_reads.Formal, solve.Build] | None = None


# ----- capture -------------------------------------------------------------------------------------

def capture(run, *, returned_only: bool = False) -> list[LexSolve]:
    """Every certified `_solve_axis` call of the `_solve` whose derivation ``run()`` (a call of `derive` /
    `derive_for`) returns: not the uncertified probes of its order (`solve._order_choices`), the re-derives that
    certify an exchange (`exchange.certify`), nor a solve made after it returned (`solve.SolveLog`).
    With ``returned_only``, keep the last solve per axis or ray matching the returned rules (`solve._reproduces`)."""
    with solve.solve_log() as logged:
        returned = run()
    log = logged.of(returned)
    if log is None:
        raise ValueError("the derivation returned is of no logged solve")
    calls = [LexSolve(c.rows, c.variables, c.order, c.axis, c.pinned, c.solution, c.desiderata,
                      requested=c.desiderata, enforced=bool(c.desiderata)) for c in log.calls]
    # Filter before deduplicating: a rejected attempt on a ray can follow the one the rules reproduce.
    seen: dict = {}
    axes = set()
    for call in calls:
        if returned_only and not isinstance(call.axis, str):
            call.axis = {a: q for a, q in call.axis.items() if q}
            if len(call.axis) < 2:
                continue
        axis = call.axis if isinstance(call.axis, str) else tuple(sorted(call.axis.items()))
        key = (axis, tuple(call.pinned.items()), tuple(call.order))
        if returned_only:
            if isinstance(axis, str):
                axes.add(axis)
            weights = {axis: Fraction(1)} if isinstance(axis, str) else call.axis
            if any(solve._at(solve._rule(returned, v), weights) != call.solution.get(v)
                   for v in call.variables if v.kind in solve.RULE_KINDS):
                continue
            key = axis
            seen.pop(key, None)
        seen[key] = call
    if missing_axes := axes - seen.keys():
        raise ValueError(f"no solve matches the returned rules on {sorted(missing_axes)}")
    final = log.derivation.desiderata
    pruning = log.derivation.pruning
    if pruning is None or pruning.after != final:
        raise ValueError("final solve did not retain its own desiderata pruning trace")
    loss = tuple(t.name for t in log.derivation.graph.loss_inputs)
    reads = tuple(dict.fromkeys(read.tensor for read in log.derivation.reads if not read.parameter))
    parameter_reads = tuple(dict.fromkeys(read.tensor for read in log.derivation.reads if read.parameter))
    for call in seen.values():
        # Mandatory constraints (such as imposed scales) are already on the call; certification also records the
        # derivation's final nondegeneracy requirements, while `requested` retains the actual solver feasible set.
        available = set(call.variables)
        missing = {variable for item in pruning.before for alternative in item.alternatives
                   for variable, _ in alternative.coeffs if variable not in available}
        if missing:
            names = ", ".join(sorted(map(str, missing)))
            raise ValueError(f"cannot capture final desiderata: variables absent from solver call: {names}")
        call.desiderata = tuple(dict.fromkeys((*call.desiderata, *pruning.before)))
        call.pruning = pruning
        call.loss, call.reads, call.parameter_reads = loss, reads, parameter_reads
        call.fixed_point = log.fixed_point
    return list(seen.values())


# ----- building a certificate --------------------------------------------------------------------------

def _weights(call: LexSolve) -> dict:
    return {call.axis: Fraction(1)} if isinstance(call.axis, str) else call.axis


def _row_of(expr: Affine, index: dict[Var, int], weights: dict, shift: Fraction = Fraction(0)) -> Row:
    """``expr <= 0`` along ``weights`` as form . x <= bound (``shift``: the relaxation, expr + shift <= 0)."""
    form = {index[v]: Fraction(c) for v, c in expr.coeffs}
    return form, -expr.const.at(weights) - shift


@dataclass(frozen=True)
class PruningWitness:
    kind: str
    source: Row | None
    target: Row
    dual: dict[int, Fraction]


def pruning_witnesses(call: LexSolve) -> list[PruningWitness]:
    """Exact Farkas decompositions for every implication in this solve's directly-owned pruning trace."""
    if call.pruning is None:
        raise ValueError("solver call has no pruning provenance")
    index = {v: i for i, v in enumerate(call.variables)}
    rows = _exact_rows(call, index)
    poly = Polyhedron(rows, len(index))
    out = []
    for step in call.pruning.steps:
        if step.kind == "duplicate":
            continue
        for source_expr, target_expr in step.implications:
            source = None if source_expr is None else _row_of(source_expr, index, _weights(call))
            target = _row_of(target_expr, index, _weights(call))
            dual = exact_dual(poly, {}, target[0], [] if source is None else [source])
            assumptions = rows + ([] if source is None else [source])
            if dual is None or dual_value(assumptions, dual, target[0], [Fraction(0)] * len(index)) > target[1]:
                raise ValueError(f"{step.kind} pruning witness is not implied on {call.axis}: {target_expr}")
            out.append(PruningWitness(step.kind, source, target, dual))
    return out


def _exact_rows(call: LexSolve, index: dict[Var, int]) -> list[Row]:
    weights = _weights(call)
    return [_row_of(expr, index, weights) for expr, _ in call.rows]


def _shift(call: LexSolve, level: Fraction) -> Mono:
    """The constant that adds ``level`` to a row's weighted exponent along the solve's axis (or ray)."""
    axis, weight = next((a, w) for a, w in _weights(call).items() if w > 0)
    return Mono.from_dict({axis: level / weight})


def _levels(call: LexSolve) -> list[Fraction]:
    """The violation (<= 0 as a level: the exponent by which it may be missed) each desideratum is held to: the least
    violation compatible with x*'s objectives, over the LP's bound variables. The certificate machinery, not the solver,
    orders these diagnostic levels by family (`assumptions.DESIDERATA`), then graph order, each with the earlier ones
    held to their levels. The solver enforces all requested desiderata together or retains the order solution.
    All 0 where x* satisfies them; a forced violation (nothing stable avoids it) is a level below 0, for that
    desideratum alone."""
    families = ("stability", "imposed_scale", *DESIDERATA)
    order = sorted(range(len(call.desiderata)), key=lambda k: families.index(call.desiderata[k].family))
    levels = [Fraction(0)] * len(call.desiderata)
    fixed = {**{v: call.solution[v] for v in call.order if v in call.solution}, **call.pinned}
    for step, k in enumerate(order):
        slack = Var("slack", str(k))
        held = [d.mapped(lambda alt, shift=_shift(call, levels[j]): alt + shift, frozen=False)
                for j in order[:step] for d in [call.desiderata[j]]]
        this = call.desiderata[k]
        pending = held + [this.mapped(lambda alt: alt + Affine.var(slack), frozen=False)]
        caps = [(Affine.var(slack), "the violation is nonnegative")]
        solution = solve._solve_axis(call.rows + caps, call.variables + [slack], [slack], call.axis, fixed,
                                     tuple(pending))
        levels[k] = solution[slack]
    return levels


def _desiderata_rows(call: LexSolve, index: dict[Var, int], levels: list[Fraction]):
    """The solve's desiderata relaxed by their family's level: the single-alternative ones as rows (with their
    reasons), the others as lists of alternative rows."""
    weights = _weights(call)
    plain, whys, disjunctions, reasons = [], [], [], []
    for d, level in zip(call.desiderata, levels):
        alts = [_row_of(alt, index, weights, level) for alt in d.alternatives]
        if len(alts) == 1:
            plain.append(alts[0])
            whys.append(d.why)
        else:
            disjunctions.append(alts)
            reasons.append(d.why)
    return plain, whys, disjunctions, reasons


class NoAlternatives(ValueError):
    """No choice of the desiderata's alternatives is feasible at the point (`_carriers`)."""


def _carriers(rows: list[Row], n: int, fixed: dict[int, Fraction], disjunctions: list[list[Row]]) -> list[Row]:
    """One alternative of each disjunction such that the rows with the fixed variables fixed and these alternatives
    are feasible (depth-first): where x*'s bound variables can sit. Each feasibility is decided exactly (an exact point
    or an exact Farkas witness); CertificateValidationError where neither is found."""
    poly = Polyhedron(rows, n)
    chosen: list[Row] = []
    stuck = False       # a dead end seen: from then on, look ahead

    def feasible(alts: list[Row]) -> bool:
        piece = rows + chosen + alts
        result = poly.maximize({}, fixed, chosen + alts)
        if result.optimal:
            try:
                rational_point(piece, fixed, result.x)
                return True
            except Inexact:
                pass        # HiGHS's rows are the exact ones rounded: the exact ones may be infeasible
        try:
            infeasibility_witness(piece, n, fixed)
        except ValueError as error:
            raise CertificateValidationError(f"a desideratum's alternatives: HiGHS's {result.status} is not made exact "
                                             f"({error})") from error
        return False

    def fits_ahead(k: int) -> bool:
        """Forward checking: every later disjunction has an alternative that fits the choice so far (it prunes only
        branches without a solution, so the first solution found is the plain search's)."""
        return all(any(feasible([alt]) for alt in d) for d in disjunctions[k + 1:])

    def go(k: int) -> bool:
        nonlocal stuck
        if k == len(disjunctions):
            return True
        for alt in disjunctions[k]:
            chosen.append(alt)
            if feasible([]) and (not stuck or fits_ahead(k)) and go(k + 1):
                return True
            chosen.pop()
        stuck = True
        return False

    if not go(0):
        raise NoAlternatives("no choice of alternatives of the desiderata is feasible at the engine's point")
    return chosen


def _feasible(rows, x) -> bool:
    return all(sum(c * x[i] for i, c in form.items()) <= bound for form, bound in rows)


def _complete_point(rows, n, fixed: dict[int, Fraction]) -> list[Fraction]:
    """x* with the fixed values, the other (auxiliary) variables from a feasibility solve; exact."""
    # the auxiliary variables are upper bounds: take them as small as allowed (a vertex, simple rationals); where some
    # has no row bounding it below there is no smallest point, and any feasible one serves
    poly = Polyhedron(rows, n)
    result = poly.maximize({i: -1.0 for i in range(n) if i not in fixed}, fixed)  # boundary: float — HiGHS objective handoff
    if result.status == "unbounded":
        result = poly.maximize({}, fixed)
    if not result.optimal:
        raise ValueError(f"the engine's solution is infeasible for its own LP ({result.status})")
    x = [fixed[i] if i in fixed else rational(result.x[i]) for i in range(n)]
    if _feasible(rows, x):
        return x
    # rounding broke a row: recompute the free coordinates exactly from the rows tight at the float vertex
    slack = [float(bound) - sum(float(c) * result.x[i] for i, c in form.items()) for form, bound in rows]  # boundary: float — HiGHS point read back
    tight = [row for row, s in zip(rows, slack) if abs(s) < TOL]
    free = [i for i in range(n) if i not in fixed]
    eqs = [({i: c for i, c in form.items() if i not in fixed},
            bound - sum(c * fixed[i] for i, c in form.items() if i in fixed)) for form, bound in tight]
    sol = solve_exact(eqs, free)
    if sol is None:
        raise ValueError("could not reconstruct an exact feasible point")
    x = [fixed[i] if i in fixed else sol[i] for i in range(n)]
    if not _feasible(rows, x):
        raise ValueError("reconstructed point is infeasible")
    return x


def exact_dual(poly: Polyhedron, fixed: dict[int, Fraction],
               form: dict[int, Fraction], extra: list[Row] = ()) -> dict[int, Fraction] | None:
    """Multipliers y >= 0 (by row, ``extra`` rows after the polyhedron's) bounding ``form`` over the rows with the fixed
    variables fixed: HiGHS's, made exact by `lp.exact_dual`. None: the form is unbounded above (or the rows
    infeasible)."""
    result = poly.maximize({i: float(c) for i, c in form.items()}, fixed, extra)  # boundary: float — HiGHS objective handoff
    if not result.optimal:
        return None
    return lp_exact_dual(poly.rows + list(extra), fixed, form, result.dual)


def _residual_of(rows, dual, fixed, form) -> dict[int, Fraction]:
    """Coefficients of sum_r y_r form_r - ``form`` off the fixed variables that are not zero."""
    out = combination(rows, dual)
    for i, c in form.items():
        out[i] = out.get(i, Fraction(0)) - c
    return {i: c for i, c in out.items() if c != 0 and i not in fixed}


def _name(v: Var) -> str:
    return f"{v.kind}[{v.owner}]"


def certify(call: LexSolve, label: str) -> Certificate:
    """Certify the selected piece; union optimality requires its uniqueness certificate."""
    index = {v: i for i, v in enumerate(call.variables)}
    n = len(call.variables)
    pins = [index[v] for v in call.pinned if v in index]
    order = [index[v] for v in call.order if v not in call.pinned]
    fixed = {i: call.solution[call.variables[i]] for i in pins + order}
    levels = [Fraction(0)] * len(call.desiderata)
    try:        # the usual case: x* satisfies every desideratum
        plain, plain_whys, disjunctions, reasons = _desiderata_rows(call, index, levels)
        held = Polyhedron(_exact_rows(call, index) + plain, n).maximize({}, fixed).optimal
        if held:
            _carriers(_exact_rows(call, index) + plain, n, fixed, disjunctions)
    except NoAlternatives:      # no alternative of some desideratum holds at x*
        held = False
    if not held:
        levels = _levels(call)
        plain, plain_whys, disjunctions, reasons = _desiderata_rows(call, index, levels)
    rows = _exact_rows(call, index) + plain
    base_row_count = len(rows)
    carriers = _carriers(rows, n, fixed, disjunctions)
    rows += carriers
    point = _complete_point(rows, n, fixed)
    steps, prefix = [], {i: fixed[i] for i in pins}
    poly = Polyhedron(rows, n)
    for t in order:
        y = exact_dual(poly, prefix, {t: Fraction(1)})
        if y is not None and dual_value(rows, y, {t: Fraction(1)}, point) > point[t]:
            y = None
        if y is None:
            raise ValueError(f"step {call.variables[t]}: not bounded above on its selected search piece")
        steps.append((t, y))
        prefix[t] = fixed[t]
    frozen = [r for r, (_, why) in enumerate(call.rows) if isinstance(why, solve.Frozen)]
    loss = [i for i, v in enumerate(call.variables) if v.owner in call.loss and v.kind not in ("sigma", "mu", "alpha")]
    carrier_whys = [f"selected alternative: {why}" for why in reasons]
    return Certificate(label, [_name(v) for v in call.variables],
                       [str(why) for _, why in call.rows] + plain_whys + carrier_whys, rows,
                       pins, point, steps, disjunctions, levels, reasons, frozen, loss, objectives=order,
                       pin_values={i: fixed[i] for i in pins}, base_row_count=base_row_count)


def verify(cert: Certificate | SearchCertificate, union: UniquenessCertificate | None = None) -> list[str]:
    """Check optimality; a selected piece requires matching, valid union maximality data."""
    if union is None:
        return verify_certificate(cert)
    if union.lp != cert:
        return ["union proof is not about the given certificate"]
    return verify_uniqueness(union)


def perturbed(cert: Certificate, delta: Fraction) -> Certificate:
    """Negative control: ``cert`` with its last maximised variable moved by ``delta`` in x*. Raised, x* violates
    a row (else the original was not maximal); lowered, the step's dual bound exceeds it."""
    t = cert.order[-1]
    point = list(cert.point)
    point[t] += delta
    return dataclasses.replace(cert, point=point)


NEGATIVE_DELTA = Fraction(1, 4)


def certified_values(call: LexSolve, cert: Certificate) -> dict[Var, Fraction]:
    """The certified optimum of every maximised or pinned variable (to compare with the engine's)."""
    return {call.variables[i]: cert.point[i] for i in cert.pins + cert.order}


# ----- uniqueness certificates ------------------------------------------------------------------------

# A bound proof (as Lean's `Solver.Proof`): ("leaf", multipliers over the rows reached so far), ("empty", multipliers
# showing the rows reached so far inconsistent with the fixing) or ("split", disjunction index, one proof per alternative
# of that disjunction, each with the alternative's row added).
Proof = tuple


@dataclass
class Bnd:
    """Over the points of S (the rows and one alternative of each disjunction) that agree with x* on the pins and
    ``extra``, ``form`` is at most its value at x* (Lean's `Solver.Bnd`)."""
    form: dict[int, Fraction]
    extra: list[int]
    proof: Proof


@dataclass
class Gauge:
    """A symmetry that lowers ``pivot`` (Lean's `Solver.Gauge`): a direction over the variables."""
    pivot: int
    dir: list[Fraction]


@dataclass
class TradeoffData:
    """Lowering ``pivot`` lets ``partner`` rise: a point of S (Lean's `Solver.Tradeoff`)."""
    pivot: int
    partner: int
    point: list[Fraction]


@dataclass
class UniquenessCertificate:
    """Exact data of one solve's uniqueness analysis (field meanings as in Lean's `Solver.Uniqueness`)."""
    label: str
    lp: Certificate                                   # its ``disjunctions`` are the solve's desiderata
    lex: list[Bnd]                                    # per objective k: bounded by x* given the pins and objectives 0..k-1
    pivots: list[int]
    bounds: list[Bnd]
    gauge: list[Gauge]
    tradeoffs: list[TradeoffData]
    face: list[tuple[dict[int, Fraction], dict[int, Fraction]]]    # (form, duals): an upper bound over the face


def _bound_problems(rows: list[Row], x: list[Fraction], fixed: set[int], form: dict[int, Fraction],
                    dual: dict[int, Fraction], what: str) -> list[str]:
    """Problems with multipliers ``dual`` over ``rows`` bounding ``form`` by its value at ``x`` with ``fixed`` fixed
    (Lean's `boundOk`, and `stepOk` for the form e_target)."""
    problems = []
    if any(y < 0 for y in dual.values()):
        problems.append(f"{what}: negative multiplier")
    combined = combination(rows, dual)
    for i, c in form.items():
        combined[i] = combined.get(i, Fraction(0)) - c
    residual = {i: c for i, c in combined.items() if c != 0 and i not in fixed}
    if residual:
        problems.append(f"{what}: multipliers leave free coefficients {residual}")
    bound = sum(y * rows[r][1] for r, y in dual.items()) - sum(c * x[i] for i, c in combined.items())
    if bound > sum(c * x[i] for i, c in form.items()):
        problems.append(f"{what}: bound {bound} exceeds the value at x*")
    return problems


def dual_value(rows: list[Row], dual: dict[int, Fraction], form: dict[int, Fraction], x: list[Fraction]) -> Fraction:
    """The bound on ``form`` the multipliers give: sum y_r b_r - (sum y_r form_r - form) . x (as Lean's `boundOk`)."""
    f = combination(rows, dual)
    for i, c in form.items():
        f[i] = f.get(i, Fraction(0)) - c
    return sum((y * rows[r][1] for r, y in dual.items()), Fraction(0)) - sum(c * x[i] for i, c in f.items())


def _holds(row: Row, x: list[Fraction]) -> bool:
    return sum(c * x[i] for i, c in row[0].items()) <= row[1]


def _proof_problems(ds: list[list[Row]], x: list[Fraction], fixed: set[int], form: dict[int, Fraction], rows: list[Row],
                    proof: Proof, fuel: int, what: str) -> list[str]:
    """Problems with a bound proof (Lean's `proofOk`)."""
    if fuel == 0:
        return [f"{what}: the proof is deeper than the disjunctions allow"]
    kind = proof[0]
    if kind == "leaf":
        return _bound_problems(rows, x, fixed, form, proof[1], what)
    if kind == "empty":
        dual = proof[1]
        combined = {i: c for i, c in combination(rows, dual).items() if c != 0}
        problems = [f"{what}: negative multiplier"] if any(y < 0 for y in dual.values()) else []
        if any(i not in fixed for i in combined):
            problems.append(f"{what}: multipliers leave free coefficients")
        if not sum(y * rows[r][1] for r, y in dual.items()) - sum(c * x[i] for i, c in combined.items()) < 0:
            problems.append(f"{what}: the multipliers do not show the case empty")
        return problems
    _, d, children = proof
    if d >= len(ds):
        return [f"{what}: split on a disjunction that does not exist"]
    if len(children) != len(ds[d]):
        return [f"{what}: split on disjunction {d} has {len(children)} cases for {len(ds[d])} alternatives"]
    return [p for alternative, child in zip(ds[d], children)
            for p in _proof_problems(ds, x, fixed, form, rows + [alternative], child, fuel - 1, what)]


def _in_space(cert: Certificate, point: list[Fraction]) -> bool:
    rows = cert.rows[:cert.base_row_count] if cert.base_row_count is not None else cert.rows
    return _feasible(rows, point) and all(any(_holds(r, point) for r in d) for d in cert.disjunctions)


def verify_uniqueness(u: UniquenessCertificate) -> list[str]:
    """Check union maximality and uniqueness in exact arithmetic as Lean's `Solver.uniqueOk`."""
    cert = u.lp
    problems = verify_certificate(cert, piece=True)
    x, names, pins = cert.point, cert.names, set(cert.pins)
    n, ds = len(names), cert.disjunctions
    rows = cert.rows[:cert.base_row_count] if cert.base_row_count is not None else cert.rows
    if not all(any(_holds(r, x) for r in d) for d in ds):
        problems.append("x* violates a desideratum")
    # x* is the lexicographic maximum over S in the engine's order: objective k is bounded by x* given the earlier ones
    if len(u.lex) != len(cert.order):
        problems.append(f"{len(u.lex)} maximality bounds for {len(cert.order)} objectives")
    for k, (t, b) in enumerate(zip(cert.order, u.lex)):
        what = f"maximality of {names[t]}"
        if b.form != {t: Fraction(1)} or b.extra != cert.order[:k]:
            problems.append(f"{what}: not the bound of the objective given the earlier ones")
        problems += _proof_problems(ds, x, pins | set(b.extra), b.form, rows, b.proof, len(ds) + 2, what)
    for b in u.bounds:
        what = f"bound on {b.form} given {[names[j] for j in b.extra]}"
        problems += _proof_problems(ds, x, pins | set(b.extra), b.form, rows, b.proof, len(ds) + 2, what)
    position = {p: k for k, p in enumerate(u.pivots)}
    for t in cert.order:
        earlier = u.pivots[:position.get(t, len(u.pivots))]
        if not any(b.form == {t: Fraction(1)} and (b.extra == [] or b.extra == earlier) for b in u.bounds):
            problems.append(f"objective {names[t]} has no bound")
    for p in u.pivots:
        earlier = u.pivots[:position[p]]
        if p not in cert.order:
            problems.append(f"pivot {names[p]} is not an objective")
        elif not (any(g.pivot == p for g in u.gauge) or any(w.pivot == p for w in u.tradeoffs)
                  or any(b.form == {p: Fraction(-1)} and b.extra == earlier for b in u.bounds)):
            problems.append(f"pivot {names[p]} is neither moved by a symmetry, determined both ways, nor a trade-off")
    for g in u.gauge:
        what = f"gauge direction of {names[g.pivot]}"
        if len(g.dir) != n:
            problems.append(f"{what}: {len(g.dir)} entries for {n} variables")
            continue
        for r, (form, _) in enumerate(rows):
            value = sum(c * g.dir[i] for i, c in form.items())
            if value > 0 or (len(form) >= 2 and r not in cert.frozen and value != 0):
                problems.append(f"{what}: row {r} ({cert.whys[r]}) not kept")
        if any(g.dir[j] != 0 for j in pins | set(cert.loss) | {q for q in u.pivots if q != g.pivot}):
            problems.append(f"{what}: moves a pin, another pivot or the tensors the loss reads")
        if not g.dir[g.pivot] < 0:
            problems.append(f"{what}: does not lower the pivot")
        if not any(g.dir[i] > 0 for i in cert.order):
            problems.append(f"{what}: raises no objective (no compensation)")
        for k, d in enumerate(ds):          # every alternative that holds at x* is kept (so every orbit point is in S)
            if not any(_holds(r, x) for r in d) or any(
                    _holds(r, x) and sum(c * g.dir[i] for i, c in r[0].items()) > 0 for r in d):
                problems.append(f"{what}: an alternative of disjunction {k} that holds at x* is not kept")
    for w in u.tradeoffs:
        what = f"trade-off at {names[w.pivot]}"
        if len(w.point) != n or not _in_space(cert, w.point):
            problems.append(f"{what}: the point is not in the feasible set")
            continue
        held = pins | {q for q in u.pivots if q != w.pivot}
        if any(w.point[j] != x[j] for j in held):
            problems.append(f"{what}: differs from x* on the pins or another pivot")
        if not x[w.partner] < w.point[w.partner]:
            problems.append(f"{what}: {names[w.partner]} does not rise")
        if not w.point[w.pivot] < x[w.pivot]:
            problems.append(f"{what}: the pivot is not lowered")
    fixed = pins | set(cert.order)
    for form, dual in u.face:
        problems += _bound_problems(cert.rows, x, fixed, form, dual, f"face bound on {form}")
    return problems


# ----- Lean rendering ---------------------------------------------------------------------------------

def _qs(x: Fraction) -> str:
    """A rational as a list or tuple element (no parentheses needed there)."""
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def _form(form: dict[int, Fraction]) -> str:
    return "[" + ", ".join(f"({i}, {lean_q(c)})" for i, c in sorted(form.items())) + "]"


def _comment(text: str) -> str:
    return re.sub(r"-/|/-", "_", text)


def _lean_cert(cert: Certificate, call: LexSolve | None = None) -> str:
    axis = cert.label if call is None else (call.axis if isinstance(call.axis, str)
                                            else ", ".join(f"{a}: {w}" for a, w in call.axis.items()))
    scope = "Selected piece; union maximality uses unique_checks. " if cert.base_row_count is not None and cert.base_row_count < len(cert.rows) else "LP over these rows. "
    base_row_count = (cert.base_row_count if cert.base_row_count is not None else len(cert.rows)) if call is None else \
        len(_exact_rows(call, {v: i for i, v in enumerate(call.variables)}))
    lines = [f"/-- {scope}Axis {axis}: {len(cert.rows)} rows, "
             f"{len(cert.names)} variables, {len(cert.steps)} steps. -/",
             f"def {cert.label} : Certificate where",
             "  names := [" + ", ".join(f'"{n}"' for n in cert.names) + "]",
             f"  baseRowCount := {base_row_count}",
             "  rows := ["]
    for r, ((form, bound), why) in enumerate(zip(cert.rows, cert.whys)):
        sep = "," if r < len(cert.rows) - 1 else ""
        lines.append(f"    ⟨{_form(form)}, {lean_q(bound)}⟩{sep}  -- {r}: {_comment(why)}")
    lines.append("  ]")
    lines.append(f"  pins := [{', '.join(str(i) for i in cert.pins)}]")
    if cert.frozen:
        lines.append(f"  frozen := {cert.frozen}")
    if cert.loss:
        lines.append(f"  loss := {cert.loss}")
    lines.append("  point := [" + ", ".join(lean_q(v) for v in cert.point) + "]")
    lines.append("  steps := [")
    for k, (t, dual) in enumerate(cert.steps):
        sep = "," if k < len(cert.steps) - 1 else ""
        lines.append(f"    ⟨{t}, {_form(dual)}⟩{sep}  -- max {cert.names[t]} = {cert.point[t]}")
    lines.append("  ]")
    if cert.infeasible:
        lines.append(f"  infeasible := {_form(cert.infeasible)}")
    return "\n".join(lines) + "\n\n" + _lean_columns(cert.label, cert.names)


def _lean_columns(label: str, names: list[str]) -> str:
    """Named column constants, so proofs never hard-code an LP index."""
    if len(set(names)) < len(names) or any("»" in n for n in names):
        raise ValueError(f"{label}: column names must be distinct and fit «»")
    return "\n".join([f"namespace {label}.col", "",
                      *(f"abbrev «{n}» : ℕ := {k}" for k, n in enumerate(names)), "",
                      f"end {label}.col", "",
                      "set_option maxRecDepth 100000 in",
                      f"/-- Each `{label}.col` constant is its name's index in `{label}.names`. -/",
                      f"theorem {label}.col_idxOf : [" + ", ".join(f"{label}.col.«{n}»" for n in names) + "] = ["
                      + ", ".join(f'"{n}"' for n in names) + f"].map {label}.names.idxOf := by decide +kernel"]) + "\n"


def _lean_pruning(k: int, call: LexSolve) -> str:
    def row(value: Row) -> str:
        return f"⟨{_form(value[0])}, {lean_q(value[1])}⟩"

    if call.pruning is None:
        raise ValueError("solver call has no pruning provenance")

    index = {v: i for i, v in enumerate(call.variables)}
    weights = _weights(call)
    base = _exact_rows(call, index)
    witnesses = iter(pruning_witnesses(call))

    def desideratum(value) -> str:
        return "[" + ", ".join(row(_row_of(a, index, weights)) for a in value.alternatives) + "]"

    def removed_index(before, after) -> int:
        for i in range(len(before)):
            if before[:i] + before[i + 1:] == after:
                return i
        raise ValueError("pruning step is not a single indexed removal")

    current = list(call.pruning.before)
    entries = []
    for step in call.pruning.steps:
        if step.position >= len(current) or current[step.position] != step.source:
            raise ValueError(f"{step.kind} pruning step does not match its current state")
        if step.kind in ("duplicate", "alternative"):
            assert step.target is not None
            before = list(step.source.alternatives)
            after = list(step.target.alternatives)
            source = removed_index(before, after)
            if step.kind == "duplicate":
                target = next(i for i, value in enumerate(before) if i != source and value == before[source])
                entries.append(f"PruningStep.duplicate {step.position} {source} {target}")
            else:
                witness = next(witnesses)
                target = before.index(step.implications[0][1])
                if source == target:
                    raise ValueError("alternative pruning cannot target the removed row")
                if witness.source != _row_of(before[source], index, weights) or \
                        witness.target != _row_of(before[target], index, weights):
                    raise ValueError("alternative witness does not match its indexed rows")
                entries.append(f"PruningStep.alternative {step.position} {source} {target} {_form(witness.dual)}")
            current[step.position] = step.target
        elif step.kind == "always":
            witness = next(witnesses)
            target = step.source.alternatives.index(step.implications[0][1])
            if witness.source is not None or witness.target != _row_of(step.source.alternatives[target], index, weights):
                raise ValueError("always witness does not match its indexed row")
            entries.append(f"PruningStep.always {step.position} {target} {_form(witness.dual)}")
            current.pop(step.position)
        elif step.kind == "desideratum":
            assert step.target is not None
            source_position = next((i for i, value in enumerate(current)
                                    if i != step.position and value == step.target), None)
            if source_position is None:
                raise ValueError("desideratum pruning witness does not match its current state")
            targets = [step.source.alternatives.index(target) for _, target in step.implications]
            owned = [next(witnesses) for _ in step.implications]
            for alternative, target, witness in zip(step.target.alternatives, targets, owned):
                if witness.source != _row_of(alternative, index, weights) or \
                        witness.target != _row_of(step.source.alternatives[target], index, weights):
                    raise ValueError("desideratum witness does not match its indexed rows")
            duals = [witness.dual for witness in owned]
            entries.append(f"PruningStep.desideratum {step.position} {source_position} {targets} "
                           f"[{', '.join(_form(dual) for dual in duals)}]")
            current.pop(step.position)
        else:
            raise ValueError(f"unknown pruning step kind {step.kind!r}")
    if tuple(current) != call.pruning.after:
        raise ValueError("pruning steps do not reconstruct their declared final state")
    try:
        next(witnesses)
    except StopIteration:
        pass
    else:
        raise ValueError("unused pruning witness")
    before = "[" + ", ".join(desideratum(d) for d in call.pruning.before) + "]"
    after = "[" + ", ".join(desideratum(d) for d in call.pruning.after) + "]"
    base_rows = "[" + ", ".join(row(value) for value in base) + "]"
    return (f"def pruningBase{k} : List Row := {base_rows}\n\n"
            f"def pruning{k} : PruningTrace where\n"
            f"  before := {before}\n  after := {after}\n"
            f"  steps := [{', '.join(entries)}]\n\n"
            "set_option maxRecDepth 1000000 in\n"
            f"theorem pruning{k}_check : pruningCheck pruningBase{k} lp{k} pruning{k} = true := by decide +kernel\n")


def _lean_search_node(node: SearchNode, prefix: str, base_row_count: int, leaves: list[str],
                      definitions: list[str]) -> str:
    if node.leaf is not None:
        label = f"{prefix}Leaf{len(leaves)}"
        leaf = dataclasses.replace(node.leaf, label=label, base_row_count=base_row_count)
        leaves.append(label)
        definitions.append(_lean_cert(leaf))
        return f"SearchTree.leaf {label}"
    return f"SearchTree.split {list(node.split)} [" + ", ".join(
        _lean_search_node(child, prefix, base_row_count, leaves, definitions) for child in node.children) + "]"


def _lean_search(k: int, certificate: SearchCertificate) -> str:
    problems = verify_certificate(certificate)
    if problems:
        raise ValueError(f"invalid retained search certificate {certificate.label}: {problems}")
    leaves: list[str] = []
    definitions: list[str] = []
    tree = _lean_search_node(certificate.tree, f"search{k}", len(certificate.rows), leaves, definitions)
    rows = "[" + ", ".join(f"⟨{_form(form)}, {lean_q(bound)}⟩" for form, bound in certificate.rows) + "]"
    disjunctions = "[" + ", ".join(
        "[" + ", ".join(f"⟨{_form(form)}, {lean_q(bound)}⟩" for form, bound in alternatives) + "]"
        for alternatives in certificate.disjunctions) + "]"
    result = "none" if certificate.result is None else "some [" + ", ".join(lean_q(x) for x in certificate.result) + "]"
    return ("\n".join(definitions) + f"\ndef search{k} : SearchCertificate where\n"
            f"  rows := {rows}\n  pins := {sorted(certificate.pin_values)}\n"
            f"  pinValues := {_form(certificate.pin_values)}\n  objectives := {certificate.objectives}\n"
            f"  disjunctions := {disjunctions}\n  tree := {tree}\n  result := {result}\n\n"
            "set_option maxRecDepth 100000 in\n"
            f"theorem search{k}_check : searchCheck search{k} = true := by decide +kernel\n")


@dataclass
class EnvelopeRule:
    """A mu / alpha rule `derive` reported as an `Envelope`, with the solves it must reproduce."""
    var: Var
    rule: Envelope
    axes: list[str]
    samples: list[tuple[int, int, list[Fraction]]]   # (certificate index, variable index, rate per axis)

    def value(self, weights: list[Fraction]) -> Fraction:
        return self.rule.at(dict(zip(self.axes, weights)))


def envelope_rules(derivation, calls: list[LexSolve]) -> list[EnvelopeRule]:
    """Every mu / alpha envelope of ``derivation``, sampled at each solve that maximises its variable."""
    rules = [(Var("mu", name), r.mu) for name, r in derivation.params.items()]
    rules += [(Var("alpha", name), m) for name, m in derivation.factors.items()]
    axes = sorted({a for call in calls for a in ([call.axis] if isinstance(call.axis, str) else call.axis)})
    out = []
    for var, rule in rules:
        if not is_envelope(rule):
            continue
        samples = []
        for k, call in enumerate(calls):
            if var in call.variables and var not in call.pinned:
                weights = {call.axis: Fraction(1)} if isinstance(call.axis, str) else call.axis
                samples.append((k, call.variables.index(var), [Fraction(weights.get(a, 0)) for a in axes]))
        out.append(EnvelopeRule(var, rule, axes, samples))
    return out


def verify_envelope(env: EnvelopeRule, certs: list[Certificate]) -> list[str]:
    """Samples where the rule differs from the certified optimum (as Lean's `Solver.envelopeOk`)."""
    problems = []
    for k, i, w in env.samples:
        if i not in certs[k].order or env.value(w) != certs[k].point[i]:
            problems.append(f"{env.var} at {dict(zip(env.axes, w))}: rule {env.value(w)}, solve {certs[k].point[i]}")
    return problems


def _lean_envelope(k: int, env: EnvelopeRule) -> str:
    pieces = ", ".join("[" + ", ".join(lean_q(t.get(a)) for a in env.axes) + "]" for t in env.rule.terms)
    samples = ", ".join(f"({c}, {i}, [{', '.join(lean_q(x) for x in w)}])" for c, i, w in env.samples)
    return (f"/-- {env.var} = {env.rule}; axes [{', '.join(env.axes)}]. -/\n"
            f"def env{k} : EnvelopeRule where\n"
            f"  isMin := {'true' if env.rule.kind == 'min' else 'false'}\n"
            f"  pieces := [{pieces}]\n"
            f"  samples := [{samples}]\n")


# ----- the previous-solve fixed point ------------------------------------------------------------------

@dataclass(frozen=True)
class FRow:
    """``expr <= 0`` as exact data (Lean's `Solver.FRow`): variable, scaling-axis, formal-read-axis and uninterpreted
    (envelope) coefficients, each index -> coefficient."""
    form: dict
    base: dict
    reads: dict
    kappa: dict

    def sub(self, k: Fraction, other: "FRow") -> "FRow":
        """``self - k * other``."""
        def minus(a: dict, b: dict) -> dict:
            out = dict(a)
            for i, c in b.items():
                out[i] = out.get(i, Fraction(0)) - k * c
            return {i: c for i, c in out.items() if c != 0}
        return FRow(*(minus(getattr(self, f), getattr(other, f)) for f in ("form", "base", "reads", "kappa")))

    def neg(self) -> "FRow":
        return FRow({}, {}, {}, {}).sub(Fraction(1), self)


@dataclass
class FixedPointCertificate:
    """`frozen_reads.greatest`'s system as exact data (field meanings as in Lean's `Solver.FixedPoint`)."""
    names: list[str]
    axes: list[str]
    reads: list[str]
    kappa: list[str]
    rows: list[FRow]
    splits: list[list[FRow]]
    minima: list[tuple[int, list[FRow], bool]]      # (variable, its piece rows, the final solve reads its first piece)
    bounds: list[int]
    solved_rows: list[tuple[FRow, int | None]]      # with the index of its formal row (None: nonpositive)
    solved_splits: list[list[FRow]]

    @property
    def vars(self) -> list[int]:
        return [m for m, _, _ in self.minima]

    @property
    def formal_rows(self) -> list[FRow]:
        return self.rows + [q for _, pieces, _ in self.minima for q in pieces]

    @property
    def formal_splits(self) -> list[list[FRow]]:
        return self.splits + [[q.neg() for q in pieces] for _, pieces, _ in self.minima]

    def substitute(self, r: FRow) -> FRow:
        for m, pieces, substituted in self.minima:
            if substituted and pieces:
                r = r.sub(r.form.get(m, Fraction(0)), pieces[0])
        return r


def _same_at0(a: FRow, b: FRow) -> bool:
    d = a.sub(Fraction(1), b)
    return not d.form and not d.base and not d.kappa


def _nonpositive_at0(bounds, r: FRow) -> bool:
    return (all(c > 0 and i in bounds for i, c in r.form.items()) and all(c <= 0 for c in r.base.values())
            and not r.kappa)


def fixed_point(system: frozen_reads.Formal, built: solve.Build) -> FixedPointCertificate:
    """The certificate of ``system``, the formal build `greatest` certified ``built`` against."""
    formal, touched = system.build, system.touched
    owner, own = frozen_reads.owners(touched), frozen_reads.minimum_splits(touched)
    formal_splits, solved_splits = frozen_reads.splits(formal), frozen_reads.splits(built)
    exprs = ([e for e, _ in formal.rows] + [a for d in formal_splits for a in d.alternatives]
             + [e for e, _ in built.rows] + [a for d in solved_splits for a in d.alternatives])
    index = {v: i for i, v in enumerate(dict.fromkeys(v for e in exprs for v, _ in e.coeffs))}
    reads = sorted(system.axes)
    axes = sorted({a for e in exprs if is_mono(e.const) for a in e.const.axes} - system.axes)
    kappa = list(dict.fromkeys(e.const for e in exprs if not is_mono(e.const)))

    def row(expr: Affine) -> FRow:
        const = expr.const
        if not is_mono(const):
            if const.axes & system.axes:
                raise ValueError(f"an envelope constant reads a formal read: {expr}")
            return FRow({index[v]: c for v, c in expr.coeffs}, {}, {}, {kappa.index(const): Fraction(1)})
        return FRow({index[v]: c for v, c in expr.coeffs},
                    {axes.index(a): const.get(a) for a in const.axes if a not in system.axes},
                    {reads.index(a): const.get(a) for a in const.axes if a in system.axes}, {})

    kept = {v for e, _ in built.rows for v, _ in e.coeffs}
    bounds = sorted({index[e.coeffs[0][0]] for e, _ in formal.rows
                     if e not in owner and len(e.coeffs) == 1 and e.coeffs[0][1] == 1 and e.const == Mono()})
    cert = FixedPointCertificate(
        [_name(v) for v in index], axes, reads, [str(o) for o in kappa],
        [row(e) for e, _ in formal.rows if e not in owner],
        [[row(a) for a in d.alternatives] for d in formal_splits if frozenset(d.alternatives) not in own],
        [(index[m], [row(p) for p in pieces], m not in kept) for m, pieces in touched.items()], bounds, [],
        [[row(a) for a in d.alternatives] for d in solved_splits])
    candidates = [cert.substitute(r) for r in cert.formal_rows]
    for expr, why in built.rows:
        r = row(expr)
        k = None if _nonpositive_at0(bounds, r) else next(
            (k for k, f in enumerate(candidates) if _same_at0(r, f)), None)
        if k is None and not _nonpositive_at0(bounds, r):
            raise ValueError(f"the final solve's row {expr} ({why}) is no formal row at reads 1")
        cert.solved_rows.append((r, k))
    return cert


def fixed_point_problems(c: FixedPointCertificate) -> list[str]:
    """What Lean's `Solver.fixedPointCheck` rejects in ``c``, in exact arithmetic (empty: it accepts)."""
    vars_ = c.vars

    def tightens(r: FRow) -> bool:
        return all(e >= 0 for e in r.reads.values()) and all(x >= 0 for i, x in r.form.items() if i in vars_)

    def grows(m: int, q: FRow) -> bool:
        return (all(e <= 0 for e in q.reads.values()) and all(i == m or i not in vars_ for i in q.form)
                and q.form.get(m, 0) == 1)

    problems = []
    if len(set(vars_)) != len(vars_):
        problems.append("a minimum's variable repeats")
    problems += [f"row {k} loosens as a read falls" for k, r in enumerate(c.rows) if not tightens(r)]
    problems += [f"split {k} loosens as a read falls" for k, d in enumerate(c.splits) if not all(map(tightens, d))]
    problems += [f"minimum {c.names[m]}: a piece shrinks as a read falls or reads another minimum"
                 for m, pieces, _ in c.minima if not all(grows(m, q) for q in pieces)]
    problems += [f"bound {c.names[i]} has no row" for i in c.bounds
                 if not any(_same_at0(r, FRow({i: Fraction(1)}, {}, {}, {})) for r in c.rows)]
    problems += [f"minimum {c.names[m]}: its first piece is not its least"
                 for m, pieces, substituted in c.minima if substituted and not (
                     pieces and all(_nonpositive_at0(c.bounds, p.sub(Fraction(1), pieces[0])) for p in pieces[1:]))]
    formal = c.formal_rows
    for r, k in c.solved_rows:
        if not (_nonpositive_at0(c.bounds, r) if k is None else
                k < len(formal) and _same_at0(r, c.substitute(formal[k]))):
            problems.append(f"solved row {r} is not its formal row {k}")
    for d in c.solved_splits:
        if not (any(_nonpositive_at0(c.bounds, a) for a in d) or any(
                all(any(_same_at0(b, c.substitute(a)) for b in d) for a in split) for split in c.formal_splits)):
            problems.append("a solved split is no formal one")
    return problems


def _lean_frow(r: FRow) -> str:
    return f"⟨{_form(r.form)}, {_form(r.base)}, {_form(r.reads)}, {_form(r.kappa)}⟩"


def _lean_frows(rows: list[FRow]) -> str:
    return "[" + ", ".join(map(_lean_frow, rows)) + "]"


def _lean_fixed_point(c: FixedPointCertificate) -> str:
    problems = fixed_point_problems(c)
    if problems:
        raise ValueError(f"invalid fixed-point certificate: {problems}")
    lines = [f"/-- The previous-solve fixed point (`frozen_reads.greatest`). Axes w: [{', '.join(c.axes)}]; reads t: "
             f"[{', '.join(c.reads)}]; uninterpreted constants κ: [{_comment(', '.join(c.kappa))}]. -/",
             "def fixedPoint : FixedPoint where",
             "  names := [" + ", ".join(f'"{n}"' for n in c.names) + "]",
             "  rows := [" + ",\n    ".join(map(_lean_frow, c.rows)) + "]",
             "  splits := [" + ", ".join(map(_lean_frows, c.splits)) + "]",
             "  minima := [" + "".join(
                 f"\n    ⟨{m}, {_lean_frows(pieces)}, {'true' if s else 'false'}⟩"
                 f"{',' if k < len(c.minima) - 1 else ''}  -- {c.names[m]}"
                 for k, (m, pieces, s) in enumerate(c.minima)) + "\n  ]",
             f"  bounds := {c.bounds}",
             "  solvedRows := [" + ",\n    ".join(
                 f"({_lean_frow(r)}, {'none' if k is None else f'some {k}'})" for r, k in c.solved_rows) + "]",
             "  solvedSplits := [" + ", ".join(map(_lean_frows, c.solved_splits)) + "]"]
    return ("\n".join(lines) + "\n\nset_option maxRecDepth 100000 in\n"
            "/-- Kernel evaluation of the fixed-point checker. -/\n"
            "theorem fixed_point_check : fixedPointCheck fixedPoint = true := by decide +kernel\n\n"
            "set_option maxRecDepth 100000 in\n"
            "/-- Negative control: every piece's read exponents negated (pieces that shrink as reads fall). -/\n"
            "theorem fixed_point_rejects_flipped : fixedPointCheck { fixedPoint with minima := fixedPoint.minima.map "
            "fun m => { m with pieces := m.pieces.map fun q => { q with reads := smul (-1) q.reads } } } = false := "
            "by decide +kernel\n")


def _sparse(point: list[Fraction]) -> str:
    """A point as Lean's `dense n [(i, v), ...]` (its non-zero entries; the rest read as 0)."""
    entries = ", ".join(f"({i}, {_qs(v)})" for i, v in enumerate(point) if v != 0)
    return f"dense {len(point)} [{entries}]"


def _lean_proof(proof: Proof) -> str:
    if proof[0] in ("leaf", "empty"):
        return f"Proof.{proof[0]} {_form(proof[1])}"
    return f"Proof.split {proof[1]} [" + ", ".join(_lean_proof(child) for child in proof[2]) + "]"


def _lean_uniqueness(u: UniquenessCertificate) -> str:
    """The `Uniqueness` of one solve. Each disjunction list, bound, direction and point is its own `def`: Lean elaborates
    one term holding many long literal lists super-linearly (minutes for a few dozen), but one `def` per list in
    seconds."""
    cert = u.lp
    names, x = cert.names, cert.point
    lp_label = cert.label
    lines = []
    if cert.base_row_count is not None and cert.base_row_count < len(cert.rows):
        lp_label = f"{u.label}_lp"
        base = ", ".join(f"⟨{_form(form)}, {lean_q(bound)}⟩" for form, bound in cert.rows[:cert.base_row_count])
        lines += [f"def {lp_label} : Certificate := {{{cert.label} with rows := [{base}]}}", ""]
    lines += [f"/-- The desiderata with several alternatives (one row each): `x*` satisfies one of each. -/",
             f"def {u.label}_disj : List (List Row) := ["]
    for k, (alternatives, why) in enumerate(zip(cert.disjunctions, cert.disjunction_whys)):
        sep = "," if k < len(cert.disjunctions) - 1 else ""
        rows = ", ".join(f"⟨{_form(form)}, {lean_q(bound)}⟩" for form, bound in alternatives)
        lines.append(f"  [{rows}]{sep}  -- {k}: {_comment(why)}")
    lines += ["]", ""]
    lex = []
    for k, b in enumerate(u.lex):
        lex.append(f"{u.label}_l{k}")
        lines += [f"/-- Union max {names[next(iter(b.form))]} given the earlier objectives: at most "
                  f"{sum(c * x[i] for i, c in b.form.items())} ({b.proof[0]}). -/",
                  f"def {lex[-1]} : Bnd := ⟨{_form(b.form)}, {b.extra}, {_lean_proof(b.proof)}⟩", ""]
    bounds, gauge, tradeoffs = [], [], []
    for k, b in enumerate(u.bounds):
        bounds.append(f"{u.label}_b{k}")
        sign = "-" if any(c < 0 for c in b.form.values()) else ""
        target = next(iter(b.form))
        lines += [f"/-- {sign}{names[target]} given {[names[j] for j in b.extra]}: at most {sum(c * x[i] for i, c in b.form.items())}"
                  f" ({'split' if b.proof[0] == 'split' else b.proof[0]}). -/",
                  f"def {bounds[-1]} : Bnd := ⟨{_form(b.form)}, {b.extra}, {_lean_proof(b.proof)}⟩", ""]
    for k, g in enumerate(u.gauge):
        gauge.append(f"{u.label}_g{k}")
        lines += [f"/-- A symmetry that lowers {names[g.pivot]}. -/",
                  f"def {gauge[-1]} : Gauge := ⟨{g.pivot}, {_sparse(g.dir)}⟩", ""]
    for k, w in enumerate(u.tradeoffs):
        tradeoffs.append(f"{u.label}_t{k}")
        lines += [f"/-- Lowering {names[w.pivot]} lets {names[w.partner]} rise. -/",
                  f"def {tradeoffs[-1]} : Tradeoff := ⟨{w.pivot}, {w.partner}, {_sparse(w.point)}⟩", ""]
    lines += [f"/-- Uniqueness data of `{cert.label}`: {len(u.pivots)} pivots ({len(u.gauge)} moved by a symmetry, "
              f"{len(u.tradeoffs)} trade-offs), {len(u.bounds)} bounds, {len(u.face)} face bounds. -/",
              f"def {u.label} : Uniqueness where",
              f"  lp := {lp_label}",
              f"  disjunctions := {u.label}_disj",
              f"  pivots := {u.pivots}"]

    def block(field_name: str, entries: list[tuple[str, str]]) -> None:
        """A list field, one entry per line with its comment (the comma goes before the comment)."""
        if not entries:
            lines.append(f"  {field_name} := []")
            return
        lines.append(f"  {field_name} := [")
        for k, (entry, comment) in enumerate(entries):
            lines.append(f"    {entry}{',' if k < len(entries) - 1 else ''}  -- {comment}")
        lines.append("  ]")

    block("lex", [(name, names[next(iter(b.form))]) for name, b in zip(lex, u.lex)])
    block("bounds", [(name, f"{'-' if any(c < 0 for c in b.form.values()) else ''}{names[next(iter(b.form))]}")
                     for name, b in zip(bounds, u.bounds)])
    block("gauge", [(name, names[g.pivot]) for name, g in zip(gauge, u.gauge)])
    block("tradeoffs", [(name, f"{names[w.pivot]} / {names[w.partner]}") for name, w in zip(tradeoffs, u.tradeoffs)])
    block("face", [(f"⟨{_form(form)}, {_form(dual)}⟩",
                    " + ".join(f"{lean_q(c)} {names[i]}" for i, c in form.items())
                    + f" <= {sum(c * x[i] for i, c in form.items())}") for form, dual in u.face])
    return "\n".join(lines) + "\n"


def _uniqueness_controls(us: list[UniquenessCertificate]) -> None:
    """Negative controls of the uniqueness checker, rejected in Python (raises if one is accepted): the data of each
    kind made wrong. (Check.lean has the checker's own controls.) A bound with its proof replaced by multipliers that
    prove nothing; a symmetry that does not lower its pivot; a trade-off whose point is x*; a pivot declared that
    nothing explains; an objective's bound removed."""
    def rejected(u: UniquenessCertificate, what: str) -> None:
        if not verify_uniqueness(u):
            raise ValueError(f"{u.label}: the control '{what}' was not rejected")

    for u in us:
        if u.lex:
            b = u.lex[0]
            rejected(dataclasses.replace(u, lex=[dataclasses.replace(b, proof=("leaf", {}))] + u.lex[1:]),
                     "empty maximality multipliers")
            rejected(dataclasses.replace(u, lex=u.lex[1:]), "missing maximality bound")
        if u.bounds:
            b = u.bounds[0]
            rejected(dataclasses.replace(u, bounds=[dataclasses.replace(b, proof=("leaf", {}))] + u.bounds[1:]),
                     "empty multipliers")
            rejected(dataclasses.replace(u, bounds=u.bounds[1:]), "missing bound")
        if u.gauge:
            g = u.gauge[0]
            rejected(dataclasses.replace(u, gauge=[Gauge(g.pivot, [Fraction(0)] * len(g.dir))] + u.gauge[1:]),
                     "a symmetry that moves nothing")
        if u.tradeoffs:
            w = u.tradeoffs[0]
            rejected(dataclasses.replace(u, tradeoffs=[TradeoffData(w.pivot, w.partner, list(u.lp.point))]
                                         + u.tradeoffs[1:]), "x* as a trade-off point")
        free = [t for t in u.lp.order if t not in u.pivots]
        if free:
            rejected(dataclasses.replace(u, pivots=u.pivots + [free[0]]), "an unexplained pivot")


def _lean_module(name: str, what: str, imports: list[str], body: str) -> str:
    return ("/- GENERATED by `python -m tensor_engine.claims.solver_certificates --write` (do not edit): "
            f"{what}. -/\n" + "".join(f"import {m}\n" for m in imports)
            + f"\nnamespace TensorEngine.Solver.{name}\n\nopen TensorEngine.Solver\n\n{body}\n"
            f"end TensorEngine.Solver.{name}\n")


def _list(items: list[str]) -> str:
    return "[" + ", ".join(items) + "]"


def _all_checks(statement: str, lemmas: list[str]) -> str:
    """``statement`` (a `List.all` equation over a list literal) from the per-module theorems ``lemmas``."""
    return f"{statement} := by\n  simp [{', '.join(lemmas)}]\n"


def _unique_check(k: int, u: UniquenessCertificate) -> str:
    """`unique<k>_check`: kernel evaluation of `uniqueOk` with the gauge conjunct from the per-gauge modules."""
    head = f"theorem unique{k}_check : uniqueOk {u.label} = true := by"
    if not u.gauge:
        return f"{head} decide +kernel\n"
    gauges = [f"{u.label}_g{j}" for j in range(len(u.gauge))]
    return (f"{head}\n  have h : {u.label}.gauge.all (gaugeOk {u.label}) = true := by\n"
            f"    show {_list(gauges)}.all (gaugeOk {u.label}) = true\n"
            f"    simp only [List.all_cons, List.all_nil, {', '.join(g + '_check' for g in gauges)}, Bool.and_true]\n"
            "  rw [uniqueOk, h]\n  decide +kernel\n")


def render_lean_modules(name: str, description: str, derivation, calls: list[LexSolve],
                        certs: list[Certificate], uniqueness: list[UniquenessCertificate]) -> dict[str, str]:
    """The Lean modules of a certified derivation (``description``: how it is called), after verifying its certificates,
    sampled envelope rules and uniqueness data (``uniqueness``: one per call, `uniqueness.analyse(...).certificate`),
    as {path under Proofs/Solver: text}. One module per solve (<name>/Solve<k>.lean: its certificate, pruning and
    uniqueness data, and the pruning theorem), per symmetry of its uniqueness data (<name>/Solve<k>Gauge<j>.lean: its
    kernel check), one gluing them into `unique<k>_check` (<name>/Unique<k>.lean), per retained search
    (<name>/Search<k>.lean), and for the final solve's certified previous-solve fixed point (<name>/FixedPoint.lean,
    read by Proofs/Solver.lean only); <name>.lean holds the lists and the headline theorems, proved from those, and the
    envelope checks, which read every certificate."""
    envelopes = envelope_rules(derivation, calls)
    for env in envelopes:
        problems = verify_envelope(env, certs)
        if problems:
            raise ValueError(f"{name} {env.var}: envelope does not reproduce the solves: {problems}")
    if len(uniqueness) != len(certs) or any(u.lp != cert for u, cert in zip(uniqueness, certs)):
        raise ValueError(f"{name}: the uniqueness data is not about the given certificates")
    for u in uniqueness:
        problems = verify(u.lp, u)
        if problems:
            raise ValueError(f"{name} {u.label}: invalid uniqueness certificate: {problems}")
    _uniqueness_controls(uniqueness)      # raises if the checker's negative controls are not rejected
    check, pruning = "TensorEngine.Proofs.Solver.Check", "TensorEngine.Proofs.Solver.Pruning"
    base = f"TensorEngine.Proofs.Solver.{name}"
    modules, searches = {}, []
    for k, (cert, call, u) in enumerate(zip(certs, calls, uniqueness, strict=True)):
        body = "\n".join([_lean_cert(cert, call), _lean_pruning(k, call), _lean_uniqueness(u)])
        modules[f"{name}/Solve{k}.lean"] = _lean_module(
            name, f"the LP certificate, pruning and uniqueness data of solve {k} of {description}", [check], body)
        solve = f"{base}.Solve{k}"
        for j in range(len(u.gauge)):
            modules[f"{name}/Solve{k}Gauge{j}.lean"] = _lean_module(
                name, f"the kernel check of symmetry {j} of solve {k} of {description}", [solve],
                f"theorem {u.label}_g{j}_check : gaugeOk {u.label} {u.label}_g{j} = true := by decide +kernel\n")
        modules[f"{name}/Unique{k}.lean"] = _lean_module(
            name, f"the kernel check of the uniqueness data of solve {k} of {description}",
            [f"{solve}Gauge{j}" for j in range(len(u.gauge))] or [solve], _unique_check(k, u))
    for k, search in enumerate(derivation.certificates):
        if isinstance(search, SearchCertificate):
            modules[f"{name}/Search{k}.lean"] = _lean_module(
                name, f"the retained exhaustive union search {k} of {description}", [check],
                _lean_search(k, search))
            searches.append(k)
    fixed = calls[0].fixed_point if calls else None
    if fixed:
        modules[f"{name}/FixedPoint.lean"] = _lean_module(
            name, f"the previous-solve fixed point (`frozen_reads.greatest`) of the final solve of {description}",
            ["TensorEngine.Proofs.Solver.FixedPoint"], _lean_fixed_point(fixed_point(*fixed)))
    uniqueness_labels = [f"{u.label}_lp" if u.lp.base_row_count is not None and u.lp.base_row_count < len(u.lp.rows)
                         else u.lp.label for u in uniqueness]
    triples = [f"(pruningBase{k}, lp{k}, pruning{k})" for k in range(len(calls))]
    body = ""
    if searches:
        body += (f"def searches : List SearchCertificate := {_list([f'search{k}' for k in searches])}\n\n"
                 "/-- Kernel evaluation of every retained exhaustive union search. -/\n"
                 + _all_checks("theorem search_checks : searches.all searchCheck = true",
                               ["searches"] + [f"search{k}_check" for k in searches]) + "\n")
    body += (f"def certificates : List Certificate := {_list([c.label for c in certs])}\n\n"
             f"def prunings : List (List Row × Certificate × PruningTrace) := {_list(triples)}\n\n"
             "set_option maxRecDepth 1000000 in\n"
             "/-- Every dropped alternative/desideratum preserves the feasible union under the authoritative base rows. -/\n"
             "theorem pruning_checks : ∀ p ∈ prunings, PruningEquivalent p.1 p.2.2.before p.2.2.after := by\n"
             "  intro p hp\n"
             "  apply pruningCheck_sound p.1 p.2.1 p.2.2\n"
             "  have h : prunings.all (fun q => pruningCheck q.1 q.2.1 q.2.2) = true := by\n"
             f"    simp [prunings, {', '.join(f'pruning{k}_check' for k in range(len(calls)))}]\n"
             "  exact List.all_eq_true.mp h p hp\n\n")
    if envelopes:
        body += ("".join(_lean_envelope(k, env) + "\n" for k, env in enumerate(envelopes))
                 + f"def envelopes : List EnvelopeRule := {_list([f'env{k}' for k in range(len(envelopes))])}\n\n"
                 "/-- Every envelope rule reproduces its certified solves. -/\n"
                 "theorem envelopes_check : envelopes.all (envelopeOk certificates) = true := by decide +kernel\n\n")
    body += (f"def uniqueness : List Uniqueness := {_list([u.label for u in uniqueness])}\n\n"
             "/-- Kernel evaluation of the exact uniqueness checker on every solve. -/\n"
             + _all_checks("theorem unique_checks : uniqueness.all uniqueOk = true",
                           ["uniqueness"] + [f"unique{k}_check" for k in range(len(uniqueness))]) + "\n"
             f"def uniquenessCertificates : List Certificate := {_list(uniqueness_labels)}\n\n")
    if envelopes:
        body += ("theorem uniqueness_envelopes_check : envelopes.all (envelopeOk uniquenessCertificates) = true := "
                 "by decide +kernel\n\n")
    body += ("/-- `uniqueness` holds exactly the union-feasible certificates. -/\n"
             "theorem certificates_eq : uniqueness.map (·.lp) = uniquenessCertificates := rfl\n")
    modules[f"{name}.lean"] = _lean_module(
        name, f"the lists and headline checks of the LP certificates and uniqueness data of {description}",
        [pruning, *(f"{base}.Unique{k}" for k in range(len(calls))), *(f"{base}.Search{k}" for k in searches)], body)
    return modules


# The certified derivations need the reference models of tests/, so they live in tools/solver_certificates.py.
if __name__ == "__main__":   # CLI convenience (the command named in the generated files): runs the tool
    from tools.solver_certificates import main
    main()
