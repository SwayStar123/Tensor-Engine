"""A derivation's solver data: its lexicographic solves, certified exactly, and the verified core's check of all of it."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from .. import core, frozen_reads, solve
from ..assumptions import DESIDERATA
from ..exponents import Affine, Envelope, Mono, Var, is_envelope, is_mono
from ..errors import CertificateValidationError
from ..lp import TOL, Inexact, combination, infeasibility_witness, rational, rational_point, solve_exact
from ..lp import exact_dual as lp_exact_dual
from ..lp import Certificate, Polyhedron, Row, SearchCertificate, SearchNode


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


# ----- the core's `solver` request (`Core/SolverData.lean` gives its lines) ----------------------------

def _form(entries: dict[int, Fraction]) -> str:
    return ",".join(f"{i}:{q}" for i, q in sorted(entries.items()) if q != 0) or "-"


def _nats(indices) -> str:
    return ",".join(map(str, indices)) or "-"


def _rows(rows: list[Row]) -> str:
    return " ".join(f"{bound} {_form(form)}" for form, bound in rows)


def _proof(proof: Proof) -> str:
    if proof[0] == "split":
        return f"S {proof[1]} {len(proof[2])} " + " ".join(_proof(child) for child in proof[2])
    return f"{'L' if proof[0] == 'leaf' else 'E'} {_form(proof[1])}"


def _certificate_lines(cert: Certificate, base: int) -> list[str]:
    """The certificate's lines; ``base``: how many of its rows the pruning and uniqueness data are about."""
    lines = [f"row {bound} {_form(form)}" for form, bound in cert.rows]
    lines += [f"base {base}", *(f"pin {i}" for i in cert.pins)]
    lines += [f"{key} {_nats(value)}" for key, value in (("frozen", cert.frozen), ("loss", cert.loss)) if value]
    lines += ["point " + " ".join(map(str, cert.point)), *(f"step {t} {_form(dual)}" for t, dual in cert.steps)]
    if cert.infeasible:
        lines.append(f"infeasible {_form(cert.infeasible)}")
    return lines


def _pruning_lines(call: LexSolve) -> list[str]:
    """The pruning trace: each step's rows by position and its exact Farkas witness (`pruning_witnesses`)."""
    index = {v: i for i, v in enumerate(call.variables)}
    weights = _weights(call)
    witnesses = iter(pruning_witnesses(call))

    def desideratum(value) -> str:
        return _rows([_row_of(a, index, weights) for a in value.alternatives])

    def removed_index(before, after) -> int:
        for i in range(len(before)):
            if before[:i] + before[i + 1:] == after:
                return i
        raise ValueError("pruning step is not a single indexed removal")

    current = list(call.pruning.before)
    steps = []
    for step in call.pruning.steps:
        if step.position >= len(current) or current[step.position] != step.source:
            raise ValueError(f"{step.kind} pruning step does not match its current state")
        if step.kind in ("duplicate", "alternative"):
            before, after = list(step.source.alternatives), list(step.target.alternatives)
            source = removed_index(before, after)
            if step.kind == "duplicate":
                target = next(i for i, value in enumerate(before) if i != source and value == before[source])
                steps.append(f"prune duplicate {step.position} {source} {target}")
            else:
                witness = next(witnesses)
                target = before.index(step.implications[0][1])
                steps.append(f"prune alternative {step.position} {source} {target} {_form(witness.dual)}")
            current[step.position] = step.target
        elif step.kind == "always":
            witness = next(witnesses)
            target = step.source.alternatives.index(step.implications[0][1])
            steps.append(f"prune always {step.position} {target} {_form(witness.dual)}")
            current.pop(step.position)
        elif step.kind == "desideratum":
            source_position = next((i for i, value in enumerate(current)
                                    if i != step.position and value == step.target), None)
            if source_position is None:
                raise ValueError("desideratum pruning witness does not match its current state")
            targets = [step.source.alternatives.index(target) for _, target in step.implications]
            duals = [_form(next(witnesses).dual) for _ in step.implications]
            steps.append(f"prune desideratum {step.position} {source_position} {_nats(targets)} {';'.join(duals) or '-'}")
            current.pop(step.position)
        else:
            raise ValueError(f"unknown pruning step kind {step.kind!r}")
    return [*(f"before {desideratum(d)}" for d in call.pruning.before),
            *(f"after {desideratum(d)}" for d in call.pruning.after), *steps]


def _solve_lines(call: LexSolve, u: UniquenessCertificate) -> list[str]:
    """One lexicographic solve: its certificate (the pruning's base: the exact rows), uniqueness data and pruning."""
    cert = u.lp
    exact = len(_exact_rows(call, {v: i for i, v in enumerate(call.variables)}))
    lines = ["solve", *_certificate_lines(cert, exact), f"union {cert.base_row_count}"]
    lines += [f"disj {_rows(alternatives)}" for alternatives in cert.disjunctions]
    lines += [f"{kind} {_form(b.form)} {_nats(b.extra)} {_proof(b.proof)}"
              for kind, group in (("lex", u.lex), ("bound", u.bounds)) for b in group]
    lines.append(f"pivots {_nats(u.pivots)}")
    lines += [f"gauge {g.pivot} {_form(dict(enumerate(g.dir)))}" for g in u.gauge]
    lines += [f"tradeoff {w.pivot} {w.partner} {_form(dict(enumerate(w.point)))}" for w in u.tradeoffs]
    lines += [f"face {_form(form)} {_form(dual)}" for form, dual in u.face]
    return lines + _pruning_lines(call)


def _search_lines(search: SearchCertificate) -> list[str]:
    """A retained search: its tree in prefix order, then the certificate of each leaf."""
    leaves: list[Certificate] = []

    def tree(node: SearchNode) -> list[str]:
        if node.leaf is not None:
            leaves.append(node.leaf)
            return ["L"]
        return ["S", _nats(node.split), str(len(node.children)), *(t for child in node.children for t in tree(child))]

    lines = ["search", *(f"row {bound} {_form(form)}" for form, bound in search.rows)]
    lines += [f"pin {i} {q}" for i, q in sorted(search.pin_values.items())]
    lines += [f"obj {_nats(search.objectives)}", *(f"disj {_rows(alternatives)}" for alternatives in search.disjunctions)]
    lines.append("result " + ("none" if search.result is None else " ".join(map(str, search.result))))
    lines.append("tree " + " ".join(tree(search.tree)))
    for leaf in leaves:
        lines += ["leaf", *_certificate_lines(leaf, len(search.rows))]
    return lines


def _envelope_lines(env: EnvelopeRule) -> list[str]:
    return [f"envelope {env.rule.kind}",
            *("piece " + " ".join(str(term.get(a)) for a in env.axes) for term in env.rule.terms),
            *(f"sample {k} {i} " + " ".join(map(str, w)) for k, i, w in env.samples)]


def _frow(r: FRow) -> str:
    return " ".join(_form(part) for part in (r.form, r.base, r.reads, r.kappa))


def _fixed_point_lines(c: FixedPointCertificate) -> list[str]:
    lines = ["fixed", *(f"row {_frow(r)}" for r in c.rows), *(f"split {' '.join(map(_frow, d))}" for d in c.splits)]
    lines.append(f"bounds {_nats(c.bounds)}")
    lines += [f"min {m} {int(substituted)} {' '.join(map(_frow, pieces))}" for m, pieces, substituted in c.minima]
    lines += [f"solved {'-' if k is None else k} {_frow(r)}" for r, k in c.solved_rows]
    return lines + [f"ssplit {' '.join(map(_frow, d))}" for d in c.solved_splits]


def solver_request(derivation, calls: list[LexSolve], uniqueness: list[UniquenessCertificate]) -> str:
    """The `solver` request for a derivation: ``calls``' solves (``uniqueness``: one per call, `uniqueness.analyse(...)
    .certificate`), its retained searches, sampled envelope rules and previous-solve fixed point."""
    if len(uniqueness) != len(calls):
        raise ValueError("the uniqueness data is not one per solve")
    lines = [line for call, u in zip(calls, uniqueness) for line in _solve_lines(call, u)]
    lines += [line for search in derivation.certificates if isinstance(search, SearchCertificate)
              for line in _search_lines(search)]
    lines += [line for env in envelope_rules(derivation, calls) for line in _envelope_lines(env)]
    if calls and calls[0].fixed_point:
        lines += _fixed_point_lines(fixed_point(*calls[0].fixed_point))
    return "solver\n" + "\n".join(lines)


def check(derivation, calls: list[LexSolve], uniqueness: list[UniquenessCertificate]) -> str:
    """The verified core's verdict on a derivation's solver data: `ok` and the counts of what it checked, or `error` and
    the first item it rejects (`Core/SolverData.lean`)."""
    return core.request(solver_request(derivation, calls, uniqueness))
