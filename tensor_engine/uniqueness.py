"""Does the derivation's answer follow from the constraints, or did the priority order pick it?

`solve._solve_axis` maximises the objective variables (sigma, mu, alpha and stream changes, in canonical op order,
"upstream first") one after another subject to the stability rows. Each such lexicographic solve is analysed over its
feasible set S: the rows, and the desiderata (`desiderata.Desideratum`: each a disjunction, relaxed by the level x* is
held to, `solver_certificates.Certificate`). The solve analysed is the one `derive` returned: where it kept the
desiderata's solve (`desiderata.enforce`) x* is the maximum over the union they make, which `lex` proves (a case
split) and the rows alone do not.

(0) Maximality. x* is the lexicographic maximum over S in the engine's order: one bound per objective, a proof tree
    (multipliers at the leaves, Farkas certificates at empty cases, a case split over a disjunction's alternatives).

(a) Priority choices. An objective is *determined* if it is at its maximum over S with only the pins fixed and every
    other objective free: no priority order can give it a larger value. Where an objective is not, the freedom is
    one of two things.

    A **gauge**: a rescaling that raises a layer's sigma (and mu) while lowering those of the layer that feeds it, with
    no bound (a norm gain against the projections it feeds, a projection against its consumer, a free multiplier
    against the weight before it). Training is exactly invariant under it (for a homogeneous op, with matching lr and
    eps: `symmetry_problems` checks it on the derivation's tensors) and the order fixes it at its largest allowed value,
    Theta(1). It is reported as a set of *pivots* (one objective per gauge direction, the earliest in the order) and the
    certified directions that move them: with the pivots fixed at x*, every other objective is determined
    (`Space.prove`); and any order that maximises the pivots first, in the engine's relative order, and then the rest in
    any order, returns x*. x* plus nonnegative multiples of all the directions stays in S (the certified one-sided
    gauge cone, with the exact rows' slack kept). No all-orders claim follows; see the counterexample in
    `tests/test_uniqueness.py`.

    A **choice**: a pivot that no symmetry moves and that is not itself determined by the others. Lowering it raises a
    later objective: a trade-off the constraints do not decide, which the order does (alpha = 1 against alpha = 1/2
    without the non-laziness desideratum). A `Tradeoff` reports the choice with the objective it competes with and a
    witness point, checked exact (`exact_at`: stable and meeting the desiderata, not only a point of S); a choice whose
    witness is not shown exact is reported as provisional.

    If the analysis finds no tradeoff, its pivots are the gauge: every pivot is
    either moved by a certified symmetry direction (`GaugeDirection`) or determined both ways by the earlier pivots
    (rigid).

(c) Verdicts (`verdicts`), decided by the verified core per objective (`Core/Verdicts.lean`) from the certificates
    found here, all over the relaxation S with the solve's pins fixed: *greatest* / *free*, where a set R holding the
    objective, replaced by x*'s values, dominates every point of S (every strictly monotone criterion and every
    priority order then gives x*'s value, and x* is S's greatest point on R; greatest where R is closed);
    *max*, at its maximum with only the pins fixed (a clean dual proves no more: another order can still lower it);
    *dependent*, where another order's lexicographic maximum over S cut by the term splits gives another value at a
    point `exact_at` passes (so over the exact set too); *exchange* / *symmetric*, where the exchange rows hold it at
    its midpoint or an automorphism's rows tie it to its image (order choices the engine made: the other verdicts are
    about the S holding those rows, the shipped point); else *open*.

(b) Face uniqueness. With the pins and every objective fixed at x*, the *lexicographic optimal face* is what is left
    free (auxiliary bound variables). Each reported quantity (every sigma, mu and alpha) is bounded above and below
    over that face by dual certificates (`face`: min, max); min = max means the face does not move the rules `derive`
    reports.

What is certified and what is only computed. `analyse` produces exact data (Fractions) that `claims.solver_certificates`
sends to the verified core's `solver` request (`Solver.uniqueOk`): the maximality and the other proof trees, the
gauge directions, the witnesses of the choices, and face bounds. Lean's soundness theorem turns those into statements
over the reals. Computed but not certified in Lean: the choices' `competitors` / `comoving` summaries (differences of two
points), the `effects` and `exact` (a re-evaluation by `solve.evaluate`, which is not an LP), and `symmetry_problems`.
The desiderata's alternatives read the LP's bound variables where no exact scale expression exists. S contains every
exactly stable point meeting the desiderata exactly (the bound variables take the exact scales), so a bound proved over S
holds over the exact set, and the engine's point, which is exact, is the exact set's lexicographic maximum too; a witness
is a point of S, and `exact_at` says whether it is also exact.

Nothing here is specific to a model, a layer role or an optimizer: it reads the LPs the engine solved
(`solver_certificates.capture`).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import combinations, islice, product

from . import core, provenance, rule_memo, solve
from .claims import solver_certificates as sc
from .errors import CaseSplitLimitError, CertificateValidationError, CoreUnavailableWarning, DerivationError
from .exponents import Mono, Var
from .lp import (Inexact, NoAlternatives, Polyhedron, Row, bound_problems, bounding_dual, carriers, complete_point,
                 dot, dual_value, exact_dual, infeasibility_witness, rational, rational_point, recession, residual_of,
                 satisfies, solve_exact, vertex)

REPORTED = ("sigma", "mu", "alpha")     # the quantities `derive` reports per parameter / multiplier
TOL = 1e-9
HELD = 1e-7                             # the violation up to which a float point holds a row
MAX_LPS = 50000                         # LPs a proof search may spend before giving up
MAX_PIECES = 256                        # exact completions (one LP each) a witness may try over its float point's pieces


# ----- results ---------------------------------------------------------------------------------------

def _signed(x: Fraction) -> str:
    return f"{'+' if x > 0 else '-'}{abs(x)}"


def axis_name(axis: str | dict) -> str:
    if isinstance(axis, str):
        return axis
    return "+".join(a if w == 1 else f"{w}{a}" for a, w in axis.items())


@dataclass
class Tradeoff:
    """A choice the priority order makes: lowering the pivot ``objective`` raises ``partner`` above x*, and no
    symmetry or bound fixes either (it is not a gauge)."""
    axis: str | dict
    objective: Var                         # the pivot that is lowered
    partner: Var                           # an objective that rises when it is
    engine: Fraction                       # the pivot's value in the engine's solution x*
    gain: Fraction | None                  # the partner's maximum, other pivots fixed (None: unbounded or unchecked)
    alternative: dict[Var, Fraction]       # every objective's value at the witness
    competitors: dict[Var, Fraction]       # objectives that drop at the witness, with their change
    comoving: dict[Var, Fraction]          # objectives that rise, with their change
    effects: dict[str, Fraction] | None = None        # change on this axis of forward / delta / grad exponents
    exact: bool | None = None              # the witness is exact (`exact_at`), not only in S; else the choice is provisional
    symmetry_obstructions: list[str] | None = None    # tensors / non-homogeneous ops preventing this move being a gauge
    gain_unchecked: str = ""               # why ``gain`` (then None) was not computed: it is at least the witness's

    def __str__(self) -> str:
        how = "unbounded" if self.gain is None else f"up to {self.gain}"
        if self.gain_unchecked:
            how = f"to {self.alternative[self.partner]} at least; maximum not computed: {self.gain_unchecked}"
        text = f"{axis_name(self.axis)}: {self.objective} is a choice: {self.partner} rises ({how}) as it is lowered"
        if self.competitors:
            text += "; competes with " + ", ".join(f"{v} {_signed(c)}" for v, c in self.competitors.items())
        if self.comoving:
            text += "; moves with " + ", ".join(f"{v} {_signed(c)}" for v, c in self.comoving.items())
        if self.exact is not True:
            text += "; provisional: its witness is not shown exact (only a point of S)"
        return text


@dataclass
class GaugeDirection:
    """A certified symmetry that moves one pivot: ``direction`` (over the objectives; the bound variables follow) is
    zero on the pins, the other pivots and the tensors the loss or an O(1)-scale read sees, lowers its pivot, keeps every row (every row of two or more variables
    exactly: only the bounds on a single tensor's scale change), and keeps the desiderata."""
    pivot: Var
    direction: dict[Var, Fraction]


@dataclass
class SolveUniqueness:
    """The uniqueness analysis of one lexicographic solve."""
    call: sc.LexSolve
    lp: sc.Certificate
    determined: list[Var]                                  # objectives at their maximum with only the pins fixed
    pivots: list[Var]                                      # the gauge fixing, in the engine's order
    gauge: list[GaugeDirection]                            # the pivots a certified symmetry moves
    rigid: list[Var]                                       # pivots the earlier pivots determine both ways
    tradeoffs: list[Tradeoff]                              # the choices: pivots that are neither
    face: dict[Var, tuple[Fraction, Fraction]]             # min, max of each reported quantity over the optimal face
    certificate: sc.UniquenessCertificate | None = None    # the exact data Lean checks

    @property
    def has_no_tradeoffs(self) -> bool:
        """Whether this analysis found no priority choice."""
        return not self.tradeoffs

    @property
    def face_unique(self) -> bool:
        return all(lo == hi for lo, hi in self.face.values())


@dataclass
class UniquenessReport:
    solves: list[SolveUniqueness]

    def undetermined(self) -> list[Tradeoff]:
        """The priority choices found on every axis."""
        return [t for s in self.solves for t in s.tradeoffs]

    @property
    def has_no_choices(self) -> bool:
        return all(s.has_no_tradeoffs for s in self.solves)

    def gauge(self) -> list[tuple[str | dict, GaugeDirection]]:
        return [(s.call.axis, g) for s in self.solves for g in s.gauge]

    def summary(self) -> list[str]:
        lines = []
        for s in self.solves:
            lines.append(f"{axis_name(s.call.axis)}: {len(s.determined)} of {len(s.lp.order)} objectives determined, "
                         f"{len(s.gauge)} gauge directions, {len(s.rigid)} rigid pivots, {len(s.tradeoffs)} choices")
            lines.extend(str(t) for t in s.tradeoffs)
        return lines


# ----- the feasible set and its proofs --------------------------------------------------------------------

@dataclass
class Unproved:
    """A bound that does not hold: an exact point of S beating it, and HiGHS's (``near``, a witness's proposal)."""
    point: list[Fraction]
    near: list[float]


def _exact_dual(rows: list[Row], fixed, form, multipliers) -> dict[int, Fraction] | None:
    """`lp.exact_dual` of HiGHS's multipliers, None where they do not repair."""
    try:
        return exact_dual(rows, fixed, form, multipliers)
    except Inexact:
        return None


def _beyond(rows: list[Row], n: int, fixed, form, limit) -> list[Fraction] | None:
    """An exact point beating ``limit`` on ``form`` by one along an exact ray of `lp.recession`; None if HiGHS's
    unboundedness is not made exact."""
    try:
        start, ray = recession(rows, n, fixed, form)
    except Inexact:
        return None
    step = max(Fraction(0), limit + 1 - dot(form, start))
    return [p + step * d for p, d in zip(start, ray)]


class Space:
    """The feasible set of one solve: the certificate's rows and its disjunctions (a union of polyhedra)."""

    def __init__(self, cert: sc.Certificate):
        self.cert = cert
        self.n = len(cert.names)
        self.rows = cert.rows[:cert.base_row_count] if cert.base_row_count is not None else cert.rows
        self.poly = Polyhedron(self.rows, self.n)
        self.x = cert.point
        self.pins = {i: self.x[i] for i in cert.pins}
        self.lps = 0
        self._memo: dict = {}

    def fixed(self, extra) -> dict[int, Fraction]:
        return {**self.pins, **{k: self.x[k] for k in extra}}

    def value(self, form: dict[int, Fraction]) -> Fraction:
        return sum((c * self.x[i] for i, c in form.items()), Fraction(0))

    def outcome(self, form: dict[int, Fraction], extra: tuple[int, ...]):
        """The exact proof (sc.Proof) that ``form`` at any point of S agreeing with x* on the pins and ``extra`` is at
        most its value at x*, else an `Unproved` point beating it."""
        key = (tuple(sorted(form.items())), tuple(extra))
        if key not in self._memo:
            self._memo[key] = self._prove(form, self.fixed(extra), self.value(form), [], frozenset())
        return self._memo[key]

    def search(self, form: dict[int, Fraction], extra: tuple[int, ...]) -> Unproved | None:
        outcome = self.outcome(form, extra)
        return outcome if isinstance(outcome, Unproved) else None

    def provable(self, form: dict[int, Fraction], extra: tuple[int, ...]) -> bool:
        return self.search(form, extra) is None

    def prove(self, form: dict[int, Fraction], extra: tuple[int, ...]) -> sc.Proof:
        outcome = self.outcome(form, extra)
        if isinstance(outcome, Unproved):
            raise ValueError(f"{form} is not bounded by x* given {extra}")
        return outcome

    def _prove(self, form, fixed, limit, added: list[Row], done: frozenset):
        self.lps += 1
        if self.lps > MAX_LPS:
            raise DerivationError("the proof search over the desiderata's alternatives is too large")
        rows = self.rows + added
        result = self.poly.maximize({i: float(c) for i, c in form.items()}, fixed, added)
        if result.status == "infeasible":
            return ("empty", self._farkas(fixed, added))
        proof, point = self._optimum(rows, fixed, form, limit, result) if result.optimal else (
            None, _beyond(rows, self.n, fixed, form, limit))
        if proof is not None:
            return proof
        if point is None:
            raise CertificateValidationError(f"{form} <= {limit}: HiGHS's {result.status} answer ({result.value}) is "
                                             "made exact neither by a dual bound nor by a point beating it")
        # split on the violated disjunction whose best alternative is violated most (the cut that moves the point most)
        violated = [(min(dot(f, point) - bound for f, bound in alternatives), -len(alternatives), k)
                    for k, alternatives in enumerate(self.cert.disjunctions) if k not in done]
        violated = [v for v in violated if v[0] > 0]
        if not violated:
            return Unproved(point, list(map(float, point)) if result.x is None else list(result.x))
        k = max(violated)[2]
        children = []
        for alternative in self.cert.disjunctions[k]:
            child = self._prove(form, fixed, limit, added + [alternative], done | {k})
            if isinstance(child, Unproved):
                return child
            children.append(child)
        return ("split", k, children)

    def _optimum(self, rows, fixed, form, limit, result):
        """HiGHS's optimum made exact, as (leaf, None) or (None, point): a leaf proving ``form`` <= ``limit`` by HiGHS's
        multipliers, else an exact point (HiGHS's rounded, else its exact vertex) beating the limit, else a leaf by
        multipliers on the rows tight at one attaining it (complementary slackness); (None, None) if none is exact."""
        def leaf(multipliers):
            dual = _exact_dual(rows, fixed, form, multipliers)
            if dual is not None and not bound_problems(rows, self.x, set(fixed), form, dual, "leaf"):
                return ("leaf", dual)
            return None

        proof = leaf(result.dual)
        if proof is not None:
            return proof, None
        for exact in (rational_point, vertex):
            try:
                point = exact(rows, fixed, result.x)
            except Inexact:
                continue
            value = dot(form, point)
            if value > limit:
                return None, point
            if value == limit and (proof := leaf([float(dot(f, point) == bound) for f, bound in rows])) is not None:
                return proof, None
        return None, None

    def _farkas(self, fixed, added: list[Row]) -> dict[int, Fraction]:
        """Multipliers y >= 0 with sum y_r form_r vanishing off the fixed variables and sum y_r b_r below the fixed
        variables' part: the rows and the fixing are inconsistent."""
        rows = self.rows + added
        m = len(rows)
        free = [i for i in range(self.n) if i not in fixed]
        # variables y_r >= 0, sum_r y_r form_r[i] = 0 off the fixed variables (two inequalities), sum y <= 1;
        # maximise -(sum_r y_r gap_r), gap_r the bound of row r at the fixed variables' values
        constraints: list[Row] = [({r: Fraction(-1)}, Fraction(0)) for r in range(m)]
        for i in free:
            column = {r: row[0][i] for r, row in enumerate(rows) if i in row[0]}
            if column:
                constraints.append((column, Fraction(0)))
                constraints.append(({r: -c for r, c in column.items()}, Fraction(0)))
        constraints.append(({r: Fraction(1) for r in range(m)}, Fraction(1)))
        gap = {r: bound - sum(c * fixed[i] for i, c in form.items() if i in fixed)
               for r, (form, bound) in enumerate(rows)}
        result = Polyhedron(constraints, m).maximize({r: -float(g) for r, g in gap.items()})
        if not result.optimal or result.value < TOL:
            raise CertificateValidationError("an infeasible case has no Farkas certificate")
        y = {r: rational(v) for r, v in enumerate(result.x) if v > TOL}
        if residual_of(rows, y, fixed, {}) or not sum(v * gap[r] for r, v in y.items()) < 0:
            support = sorted(y)
            equations = [({r: rows[r][0][i] for r in support if i in rows[r][0]}, Fraction(0)) for i in free]
            equations.append(({r: gap[r] for r in support}, Fraction(-1)))
            solved = solve_exact(equations, support)
            if solved is None or any(v < 0 for v in solved.values()):
                raise CertificateValidationError("could not repair the Farkas multipliers")
            y = {r: v for r, v in solved.items() if v != 0}
        return y


# ----- gauge directions ---------------------------------------------------------------------------------

def _direction(space: Space, pivots: list[int], p: int, reads: list[int]) -> list[Fraction] | None:
    """A symmetry that moves pivot ``p``: zero on the pins, the other pivots and the bound variables of the tensors the
    loss reads (the loss would see them) and the tensors read against an O(1) scale (``reads``: a norm's eps, a
    saturating op's knee: a rescaling moves what they see), negative on ``p``, positive on some
    other objective (it is compensated: a direction that only lowers ``p`` is no symmetry), every row with two or more
    variables kept exactly (a row of one variable, a bound on one tensor's scale, may gain slack; so may the rows
    built from the previous solve's scales, `Certificate.frozen`), one alternative of every disjunction that holds
    at x* kept: HiGHS's least-l1 proposal made exact (no minimality is claimed). None if exact Farkas witnesses show
    there is none."""
    n, cert, x = space.n, space.cert, space.x
    held = [[row for row in d if satisfies([row], x)] for d in cert.disjunctions]
    rows: list[Row] = []

    def split(form: dict[int, Fraction]) -> dict[int, Fraction]:    # d = u - v with u = columns 0..n-1, v = n..2n-1
        return {**form, **{n + i: -c for i, c in form.items()}}

    for r, (form, _) in enumerate(cert.rows):
        rows.append((split(form), Fraction(0)))
        if len(form) >= 2 and r not in cert.frozen:
            rows.append(({k: -c for k, c in split(form).items()}, Fraction(0)))
    for alternatives in held:       # every alternative that holds at x* is kept: sufficient, and mostly necessary
        for form, _ in alternatives:
            rows.append((split(form), Fraction(0)))
    fixed_zero = list(cert.pins) + list(cert.loss) + reads + [k for k in pivots if k != p]
    for i in fixed_zero:
        rows += [(split({i: Fraction(1)}), Fraction(0)), (split({i: Fraction(-1)}), Fraction(0))]
    rows += [(split({p: Fraction(1)}), Fraction(-1)), (split({p: Fraction(-1)}), Fraction(1))]
    rows += [({k: Fraction(-1)}, Fraction(0)) for k in range(2 * n)]
    for partner in cert.order:
        if partner == p or partner in fixed_zero or partner in cert.loss:
            continue
        compensated = rows + [(split({partner: Fraction(-1)}), Fraction(-1, 64))]
        result = Polyhedron(compensated, 2 * n).maximize({k: -1.0 for k in range(2 * n)})
        try:        # the exact basic solution (it meets every requirement above), or an exact proof there is none
            if result.optimal:
                uv = rational_point(compensated, {}, result.x)
                return [uv[i] - uv[n + i] for i in range(n)]
            infeasibility_witness(compensated, 2 * n, {})
        except ValueError as error:
            raise CertificateValidationError(
                f"gauge direction of {cert.names[p]} raising {cert.names[partner]}: HiGHS's {result.status} is not "
                f"made exact ({error})") from error
    return None


# ----- the analysis ------------------------------------------------------------------------------------

def _ties(space: Space, point: list[float]) -> list[list[Row]]:
    """Per disjunction, the alternatives HiGHS's point of S holds within `HELD` (the least violated if rounding left
    none)."""
    ties = []
    for alternatives in space.cert.disjunctions:
        violation = [sum(float(c) * point[i] for i, c in form.items()) - float(bound) for form, bound in alternatives]
        holding = [row for row, gap in zip(alternatives, violation) if gap <= HELD]
        ties.append(holding or [alternatives[violation.index(min(violation))]])
    return ties


def _pieces(ties: list[list[Row]]):
    """The pieces of S the ties make, in a fixed order: each disjunction's first tie, then another tie swapped in at
    one disjunction, at two, ... (a tie that rounding breaks is usually one row)."""
    several = [k for k, tied in enumerate(ties) if len(tied) > 1]
    for count in range(len(several) + 1):
        for swapped in combinations(several, count):
            for picks in product(*(ties[k][1:] for k in swapped)):
                chosen = dict(zip(swapped, picks))
                yield [chosen.get(k, tied[0]) for k, tied in enumerate(ties)]


def _witness(space: Space, unproved: Unproved, fixed_extra, piece: list[Row]) -> list[Fraction]:
    """An exact point of ``piece`` (one of the float point's `_pieces`) agreeing with x* on the pins and
    ``fixed_extra``, close to the float point; ValueError if rationalising it breaks a row."""
    free = set(space.cert.order) - set(fixed_extra)
    fixed = {**space.fixed(fixed_extra), **{i: rational(unproved.near[i]) for i in free}}
    return complete_point(space.rows + piece, space.n, fixed)


def analyse(call: sc.LexSolve, cert: sc.Certificate | None = None) -> SolveUniqueness:
    """Order independence up to gauge, choices and face bounds of one lexicographic solve (``cert``: its LP
    certificate)."""
    cert = cert or sc.certify(call, "lp")
    space = Space(cert)
    order = cert.order
    names = list(call.variables)

    def unit(t: int, sign: int = 1) -> dict[int, Fraction]:
        return {t: Fraction(sign)}

    determined = [t for t in order if space.provable(unit(t), ())]
    reads = [i for i, v in enumerate(names) if (v.owner in call.reads and v.kind not in REPORTED)
             or (v.owner in call.parameter_reads and v.kind in ("sigma", "mu"))]

    def resolved(pivots: list[int]) -> bool:
        """Every objective is determined with only the pins fixed, determined given the pivots, or (a pivot) at its
        maximum given the pivots before it."""
        for t in order:
            if t in pivots:
                if not space.provable(unit(t), tuple(pivots[:pivots.index(t)])):
                    return False
            elif t not in determined and not space.provable(unit(t), tuple(pivots)):
                return False
        return True

    pivots = list(order)
    for t in reversed(order):                 # drop what the others make unnecessary, the last objectives first
        trial = [k for k in pivots if k != t]
        if resolved(trial):
            pivots = trial
    gauge: dict[int, list[Fraction]] = {}
    rigid: list[int] = []
    choices: list[int] = []
    for k, p in enumerate(pivots):
        direction = _direction(space, pivots, p, reads)
        if direction is not None:
            gauge[p] = direction
        elif space.provable(unit(p, -1), tuple(pivots[:k])):
            rigid.append(p)
        else:
            choices.append(p)
    bounds = []
    for t in order:
        k = pivots.index(t) if t in pivots else len(pivots)
        extra = [] if t in determined else pivots[:k]
        bounds.append(sc.Bnd(unit(t), extra, space.prove(unit(t), tuple(extra))))
    for p in rigid:
        extra = pivots[:pivots.index(p)]
        bounds.append(sc.Bnd(unit(p, -1), extra, space.prove(unit(p, -1), tuple(extra))))
    choice_data = [_tradeoff(space, call, pivots, p, names) for p in choices]
    face, face_bounds = _face(space, call)
    lex = [sc.Bnd(unit(t), order[:k], space.prove(unit(t), tuple(order[:k]))) for k, t in enumerate(order)]
    certificate = sc.UniquenessCertificate("u", cert, lex, pivots, bounds, [sc.Gauge(p, d) for p, d in gauge.items()],
                                           [data for _, data in choice_data], face_bounds,
                                           _verdicts(space, call, set(determined)))
    objectives = set(order)
    return SolveUniqueness(
        call, cert, [names[t] for t in determined], [names[t] for t in pivots],
        [GaugeDirection(names[p], {names[i]: d[i] for i in objectives if d[i] != 0}) for p, d in gauge.items()],
        [names[p] for p in rigid], [report for report, _ in choice_data], face, certificate)


# ----- verdict certificates (the core decides the verdicts: `Core/Verdicts.lean`) ------------------------------

def _verdicts(space: Space, call: sc.LexSolve, at_max: set[int]) -> sc.VerdictData:
    """The verdict data found without re-solving (second orders: `_with_seconds`)."""
    pinned, ties = _held(space, call)
    return sc.VerdictData(_replaced(space, at_max), pinned=pinned, ties=ties)


def _with_seconds(s: SolveUniqueness, derivation) -> sc.VerdictData:
    """``s``'s verdict data with the second orders' maxima whose points `exact_at` passes on ``derivation``."""
    v, call, space = s.certificate.verdicts, s.call, Space(s.lp)
    exact = _exact_rows(call)
    if exact is None:
        return v
    names = list(call.variables)
    settled = {t for R in v.replaced for t in R} | {p[0] for p in v.pinned} | {p[0] for p in v.ties}

    def exact_point(point: list[Fraction]) -> bool:
        return bool(exact_at(derivation, call, dict(zip(names, point))))

    seconds = _seconds(space, call, exact, [w.partner for w in s.certificate.tradeoffs], settled, exact_point)
    completed = _completed(space, exact) if seconds else None
    return v if completed is None else replace(v, exact=exact, completed=completed, seconds=seconds)


def _replaced(space: Space, at_max: set[int]) -> list[list[int]]:
    """Per objective at its maximum, the least set R holding it that every row and desideratum either reads only within
    (with the pins) or reads only negatively on variables at their maximum, kept where R's objectives are all at their
    maximum (`Solver.dominatedOk`)."""
    cert, x, pins = space.cert, space.x, set(space.cert.pins)
    order = set(cert.order)

    def internal(form, R):
        return all(c == 0 or i in R or i in pins for i, c in form.items())

    def safe(form, R):
        return all(i not in R or c == 0 or (c < 0 and i in at_max) for i, c in form.items())

    def reads(forms):
        return {i for form in forms for i, c in form.items() if c != 0 and i not in pins}

    found: list[list[int]] = []
    for t in cert.order:
        if t not in at_max or any(t in R for R in found):
            continue
        R = {t}
        while True:
            grow = reads(form for form, _ in space.rows if not internal(form, R) and not safe(form, R))
            for alternatives in cert.disjunctions:
                if not (any(internal(f, R) and dot(f, x) <= b for f, b in alternatives)
                        or all(safe(f, R) for f, _ in alternatives)):
                    grow |= reads(f for f, _ in alternatives)
            if grow <= R:
                break
            R |= grow
        if all(i in at_max for i in R & order):
            found.append(sorted(R))
    return found


def _held(space: Space, call: sc.LexSolve) -> tuple[list[tuple[int, int, int]], list[tuple[int, int, int, int]]]:
    """The objectives an exchange's rows (`solve.Midpoint`) hold at their value (objective, upper row, lower row), and
    those an automorphism's rows (`solve.Symmetric`) tie to another variable (objective, other, upper row, lower row)."""
    x, order = space.x, space.cert.order
    marked = [(k, {i: c for i, c in form.items() if c != 0}, bound, call.rows[k][1])
              for k, (form, bound) in enumerate(space.rows) if k < len(call.rows)]
    midpoint = {(tuple(form.items()), bound): k for k, form, bound, why in marked if isinstance(why, solve.Midpoint)}
    pinned = []
    for t in order:
        upper, lower = midpoint.get((((t, Fraction(1)),), x[t])), midpoint.get((((t, Fraction(-1)),), -x[t]))
        if upper is not None and lower is not None:
            pinned.append((t, upper, lower))
    tie = {}                    # (u, w) -> the row u - w <= 0
    for k, form, bound, why in marked:
        if isinstance(why, solve.Symmetric) and bound == 0 and sorted(form.values()) == [-1, 1]:
            tie[next(i for i, c in form.items() if c == 1), next(i for i, c in form.items() if c == -1)] = k
    ties = [(u, w, k, tie[w, u]) for (u, w), k in tie.items() if u in order and (w, u) in tie]
    return pinned, ties


def _exact_rows(call: sc.LexSolve) -> list[list[Row]] | None:
    """The term splits as disjunctions over the solve's variables; None where one reads a variable the solve lacks."""
    index = {v: i for i, v in enumerate(call.variables)}
    weights = sc._weights(call)
    if any(v not in index for d in call.exact for alternative in d.alternatives for v, _ in alternative.coeffs):
        return None
    return [[sc._row_of(alternative, index, weights) for alternative in d.alternatives] for d in call.exact]


def _in_exact(space: Space, exact: list[list[Row]], point: list[Fraction]) -> bool:
    return (satisfies(space.rows, point) and all(any(dot(f, point) <= b for f, b in alternatives)
                                                 for alternatives in space.cert.disjunctions + exact))


def _point_over(space: Space, exact: list[list[Row]], fixed: dict[int, Fraction]) -> list[Fraction] | None:
    """A point of the exact set with ``fixed``, its other variables as small as allowed; None where none is found."""
    try:
        chosen = carriers(space.rows, space.n, fixed, space.cert.disjunctions + exact)
        point = complete_point(space.rows + chosen, space.n, fixed)
    except (NoAlternatives, CertificateValidationError, ValueError):
        return None
    return point if _in_exact(space, exact, point) else None


def _completed(space: Space, exact: list[list[Row]]) -> list[Fraction] | None:
    """x* itself if it is in the exact set, else x* completed into it (pins and objectives kept)."""
    if _in_exact(space, exact, space.x):
        return list(space.x)
    return _point_over(space, exact, space.fixed(space.cert.order))


def _seconds(space: Space, call: sc.LexSolve, exact: list[list[Row]], partners: list[int], settled: set[int],
             exact_point) -> list[sc.SecondData]:
    """The lexicographic maxima over S cut by the term splits of other orders (reversed; each choice's partner first;
    each objective not ``settled`` last, while no maximum found moves it), where they move an objective, ``exact_point``
    passes the point and their bounds prove."""
    cert, names = space.cert, list(call.variables)
    order = cert.order
    pending = tuple(d.mapped(lambda alt, shift=call.shift(level): alt + shift, frozen=False)
                    for d, level in zip(call.desiderata, cert.levels)) + tuple(call.exact)
    orders = [order[::-1], *([p] + [t for t in order if t != p] for p in dict.fromkeys(partners)),
              *([u for u in order if u != t] + [t] for t in order if t not in settled)]
    found = []
    for other in orders:
        if other[-1] not in settled and any(s.point[other[-1]] != space.x[other[-1]] for s in found):
            continue
        try:
            values = solve._enforce(call.rows, names, [names[t] for t in other], call.axis, call.pinned, pending)
        except DerivationError:         # unbounded, infeasible or too large a split: no second point
            continue
        fixed = {**space.pins, **{t: values[names[t]] for t in other}}
        if all(fixed[t] == space.x[t] for t in order) or (point := _point_over(space, exact, fixed)) is None \
                or not exact_point(point):
            continue
        at = Space(replace(cert, point=point, disjunctions=cert.disjunctions + exact))
        try:
            lex = [sc.Bnd({t: Fraction(1)}, other[:k], at.prove({t: Fraction(1)}, tuple(other[:k])))
                   for k, t in enumerate(other)]
        except (ValueError, DerivationError):       # its bounds do not prove: no verdict from it
            continue
        found.append(sc.SecondData(other, point, lex))
    return found


def _tradeoff(space: Space, call: sc.LexSolve, pivots: list[int], p: int,
              names: list[Var]) -> tuple[Tradeoff, sc.TradeoffData]:
    """The choice at pivot ``p``: the earliest objective that is not determined with every other pivot fixed (it is
    determined once ``p`` is fixed too: that is why ``p`` is a pivot), with a witness point that lowers ``p`` and
    raises it."""
    cert, x = space.cert, space.x
    others = tuple(k for k in pivots if k != p)
    for v in cert.order:
        if v == p or v in others:
            continue
        outcome = space.search({v: Fraction(1)}, others)
        if outcome is not None:
            break
    else:
        raise ValueError(f"{names[p]} is a choice but nothing rises when it is lowered")
    point, failures = None, []
    for piece in islice(_pieces(_ties(space, outcome.near)), MAX_PIECES):     # small denominators first
        try:
            near = _witness(space, outcome, others, piece)
        except ValueError as error:         # the piece breaks a row once rationalised: reported below
            failures.append(str(error))
        else:
            if near[p] < x[p] and near[v] > x[v]:
                point = near
                break
            failures.append("rounded, it does not lower the pivot and raise the partner")
    if point is None:
        point = outcome.point
        if not (point[p] < x[p] and point[v] > x[v]):
            raise ValueError(f"no exact witness for the choice at {names[p]} ({names[v]} rising): neither the exact "
                             f"point nor its float point's pieces ({len(failures)} broken by rounding: "
                             f"{sorted(set(failures))})")
        piece = [next(row for row in alternatives if dot(row[0], point) <= row[1])
                 for alternatives in cert.disjunctions]
    change = {names[t]: point[t] - x[t] for t in cert.order}
    pending = tuple(d.mapped(lambda alt, shift=call.shift(level): alt + shift, frozen=False)
                    for d, level in zip(call.desiderata, cert.levels))
    fixed = {names[i]: value for i, value in space.fixed(others).items()}
    gain, unchecked = None, ""
    # unbounded on the witness's piece (an exact ray from the witness) is unbounded over S: else search the union
    if _ray(space.rows + piece, space.n, space.fixed(others), v) is None:
        try:
            gain = solve._enforce(call.rows, names, [names[v]], call.axis, fixed, pending)[names[v]]
        except solve.Unbounded:
            pass
        except CaseSplitLimitError as error:
            unchecked = str(error)
    report = Tradeoff(call.axis, names[p], names[v], x[p], gain, {names[t]: point[t] for t in cert.order},
                      {u: c for u, c in change.items() if c < 0},
                      {u: c for u, c in change.items() if c > 0 and u != names[p]}, gain_unchecked=unchecked)
    return report, sc.TradeoffData(p, v, point)


def _ray(rows: list[Row], n: int, fixed: dict[int, Fraction], v: int) -> list[Fraction] | None:
    """An exact direction of the rows' recession cone, ``fixed`` held, along which ``v`` rises by one (None: the LP
    finds none, or it does not survive rationalising)."""
    cone = [(form, Fraction(0)) for form, _ in rows]
    held = dict.fromkeys(fixed, Fraction(0)) | {v: Fraction(1)}
    found = Polyhedron(cone, n).maximize({}, held)
    if not found.optimal:
        return None
    try:
        return rational_point(cone, held, found.x)
    except Inexact:
        return None


def _face(space: Space, call: sc.LexSolve):
    """Min and max of every reported quantity over the lexicographic optimal face (pins and every objective fixed),
    and the certified bounds (the directions in which x* attains the bound: both for a unique quantity)."""
    cert = space.cert
    fixed = {**space.pins, **{t: space.x[t] for t in cert.order}}
    out, bounds = {}, []
    for i, v in enumerate(call.variables):
        if v.kind not in REPORTED:
            continue
        ends = []
        for sign in (1, -1):
            form = {i: Fraction(sign)}
            if set(form) <= set(fixed):
                dual = {}
            else:
                dual = bounding_dual(space.poly, fixed, form)
            value = dual_value(cert.rows, dual, form, space.x)
            ends.append(value)
            if value <= sign * space.x[i]:
                bounds.append((form, dual))
        out[v] = (-ends[1], ends[0])
    return out, bounds


# ----- the derivation's report -------------------------------------------------------------------------

def _along(derivation, call: sc.LexSolve):
    """The derivation's graph and assumptions along the solve's axis (or ray), and a function from a solution (values of
    the solve's variables) to the `solve.evaluate` of those scales as exponents of one variable ``t``."""
    axis = call.axis
    weights = {axis: Fraction(1)} if isinstance(axis, str) else axis
    d = derivation
    graph = d.graph.along(weights)
    assumptions = solve._along_assumptions(d.assumptions, weights, d.graph, graph)

    def evaluate(solution: dict[Var, Fraction]):
        def mono(var):
            return Mono.from_dict({"t": solution[var]})
        solved = {}
        for name, p in graph.params.items():
            sigma = None if d.params[name].sigma is None else mono(Var("sigma", name))
            solved[name] = solve._scales(p, sigma, mono(Var("mu", name)) if p.trainable else None, None)
        factors = {op.output.name: mono(Var("alpha", op.output.name)) for op in graph.free_scales}
        return solve._evaluated(graph, solved, assumptions, factors), solved, factors

    return graph, assumptions, evaluate


def effects_at(derivation, call: sc.LexSolve, point: dict[Var, Fraction]) -> dict[str, Fraction] | None:
    """Change of every forward / delta / noise / gradient exponent along the solve's axis (or ray) when the engine's solution
    is replaced by ``point`` (values of some of its variables; the rest keep the engine's); only the nonzero changes
    (`solve.evaluate` on both, exact scales, not the LP). None if ``point`` does not evaluate."""
    _, _, evaluate = _along(derivation, call)
    try:
        base, _, _ = evaluate(call.solution)
        alt, _, _ = evaluate({**call.solution, **point})
    except (solve.DerivationError, KeyError):
        return None
    effects = {}
    for kind, before, after in (("forward", base.forward, alt.forward), ("delta", base.delta, alt.delta),
                                ("noise", base.noise, alt.noise)):
        for name in before:
            if before[name] is not None and after[name] is not None:
                effects[f"{kind}[{name}]"] = after[name].get("t") - before[name].get("t")
    for name in base.params:        # a gradient is None where none reaches the parameter (a softmax's key bias)
        before, after = base.params[name].grad, alt.params[name].grad if name in alt.params else None
        if before is not None and after is not None:
            effects[f"grad[{name}]"] = after.get("t") - before.get("t")
    for name in base.grad:
        if base.grad[name] is not None and alt.grad.get(name) is not None:
            effects[f"back[{name}]"] = alt.grad[name].get("t") - base.grad[name].get("t")
    return {k: c for k, c in effects.items() if c != 0}


def exact_at(derivation, call: sc.LexSolve, point: dict[Var, Fraction]) -> bool | None:
    """Whether ``point`` (values of some of the solve's variables, the rest the engine's) is an exact solution, not only a
    point of S: `solve.evaluate` there reports no stability issue, and it violates no desideratum the engine's own point
    does not (S is a relaxation of the exact requirements: a witness is exact only if the exact check passes). None if
    it does not evaluate."""
    _, _, evaluate = _along(derivation, call)
    try:
        base, _, _ = evaluate(call.solution)
        moved, _, _ = evaluate({**call.solution, **point})
    except (solve.DerivationError, KeyError):
        return None
    worse = {family: set(bad) - set(base.unmet().get(family, {})) for family, bad in moved.unmet().items()}
    return not moved.issues and not any(worse.values())


def _forward_term_problem(op, before, after, before_output, after_output) -> str | None:
    """Return the common-rescaling violation for one op's reconstructed terms."""
    if len(before) != len(after):
        return f"{op.kind} {op.output.name}: reconstructed term count changed from {len(before)} to {len(after)}"
    moves = {a.get("t") - b.get("t") for b, a in zip(before, after)}
    moves.add(after_output.get("t") - before_output.get("t"))
    if len(moves) > 1:
        return f"{op.kind} {op.output.name}: terms move by {sorted(moves)}"
    return None


def symmetry_problems(derivation, call: sc.LexSolve, direction: dict[Var, Fraction]) -> list[str]:
    """Why ``direction`` (the solve's variables' change, e.g. a certified gauge direction) is not a symmetry of the
    derivation's tensors, by `solve.evaluate` at x* and at x* + direction (`rescaling_problems`); empty if it is."""
    graph, assumptions, evaluate = _along(derivation, call)
    try:
        base = evaluate(call.solution)
        alt = evaluate({**call.solution, **{v: call.solution[v] + c for v, c in direction.items()}})
    except (solve.DerivationError, KeyError) as error:
        return [f"does not evaluate: {error}"]
    derivation.degenerate()                     # fills `reads` for a derivation built by `evaluate`
    return rescaling_problems(graph, assumptions, [r.tensor for r in derivation.reads], base, alt)


def rescaling_problems(graph, assumptions, reads: list[str], base: tuple, alt: tuple) -> list[str]:
    """Why two evaluations of ``graph`` (each its `solve._evaluated` derivation, scales and factors, exact scales, not
    the LP) are not one rescaling of each other; empty if they are.

    A symmetry rescales what only covariant ops read. So: (a) every tensor with a regime-sensitive read (``reads``) and
    every tensor the loss reads keep their forward scale, their change and their gradient; (b) at every op whose
    forward rule has several terms (a sum, a max: not a power law of its inputs), all terms move by the same amount,
    the output by that amount: the op sees one common rescaling; (c) every other tensor moves as a rescaling by c does:
    its forward scale and its change by c, its gradient by 1/c (it is read by power-law ops only: linear, gain, norm);
    (d) every parameter's init and update scales move together."""
    (before_run, solved_b, factors_b), (after_run, solved_a, factors_a) = base, alt
    problems = []
    pinned = dict.fromkeys([*reads, *(t.name for t in graph.loss_inputs)])
    for name in (name for name in graph.tensors if name not in pinned):
        moves = {kind: sign * (a.get("t") - b.get("t")) for kind, sign in (("forward", 1), ("delta", 1), ("grad", -1))
                 if (b := getattr(before_run, kind).get(name)) is not None
                 and (a := getattr(after_run, kind).get(name)) is not None}
        if len(set(moves.values())) > 1:
            problems.append(f"{name} is not rescaled: forward, change and inverse gradient move by {moves}")
    for name, b in solved_b.items():
        a = solved_a[name]
        if None not in (b.sigma, b.mu, a.sigma, a.mu) and \
                a.sigma.get("t") - b.sigma.get("t") != a.mu.get("t") - b.mu.get("t"):
            problems.append(f"{name}'s init and update move apart: {b.sigma}, {b.mu} to {a.sigma}, {a.mu}")
    for name in pinned:
        for kind in ("forward", "delta", "grad"):
            b, a = getattr(before_run, kind).get(name), getattr(after_run, kind).get(name)
            if b is not None and a is not None and a.get("t") != b.get("t"):
                problems.append(f"{kind}[{name}] moves by {a.get('t') - b.get('t')}")
    runs = [({t: run.forward[t.name] for t in graph.tensors.values()}, solved,
             solve._EvalContext(graph, assumptions, factors))
            for run, solved, factors in ((before_run, solved_b, factors_b), (after_run, solved_a, factors_a))]
    for op in graph.ops:
        before, after = (solve._evaluated_forward(graph, op, fwd, solved, ctx) for fwd, solved, ctx in runs)
        problem = _forward_term_problem(
            op, before, after, before_run.forward[op.output.name], after_run.forward[op.output.name])
        if problem is not None:
            problems.append(problem)
    return problems


def report(derivation) -> UniquenessReport:
    """The uniqueness analysis of every lexicographic solve of ``derivation``'s final `_solve`: `derive` is re-run with
    the arguments it was called with (`Derivation.derived_with`) and its `_solve_axis` calls captured."""
    calls = sc.capture(lambda: solve.derive(derivation.graph, derivation.assumptions, *derivation.derived_with))
    solves = [analyse(call) for call in calls]
    # the evaluations read the derive's own zero set, and its init provenance once per graph, not once per op
    with rule_memo.scope(), provenance.scoped(provenance.zero_set(derivation)):
        for s in solves:
            for t in s.tradeoffs:
                t.effects = effects_at(derivation, s.call, t.alternative)
                t.exact = exact_at(derivation, s.call, t.alternative)
                direction = {v: value - s.call.solution[v] for v, value in t.alternative.items()}
                t.symmetry_obstructions = symmetry_problems(derivation, s.call, direction)
    return UniquenessReport(solves)


def verdict(s: SolveUniqueness) -> dict[Var, str]:
    """Each objective's verdict (`Core/Verdicts.lean`: exchange, greatest, free, dependent, max, open), decided by the
    verified core on the solve's certificates; every objective open, with a warning, where the core is not built."""
    if not core.available():
        warnings.warn("the verified core is not built: no verdict is decided, every objective is open",
                      CoreUnavailableWarning, stacklevel=2)
        return {s.call.variables[t]: "open" for t in s.lp.order}
    reply = core.request("solver\n" + "\n".join(sc._solve_lines(s.call, s.certificate)))
    return sc.kinds(reply, [s.call])[0]


def verdicts(derivation) -> list[tuple[str | dict, dict[Var, str]]]:
    """Each solve's axis (or ray) and its objectives' verdicts (`verdict`), with the second orders' maxima found."""
    out = []
    for s in report(derivation).solves:
        with rule_memo.scope(), provenance.scoped(provenance.zero_set(derivation)):
            s.certificate = replace(s.certificate, verdicts=_with_seconds(s, derivation))
        out.append((s.call.axis, verdict(s)))
    return out


def undetermined(derivation) -> list[Tradeoff]:
    """The priority choices found in ``derivation``."""
    return report(derivation).undetermined()
