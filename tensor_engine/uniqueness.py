"""Does the derivation's answer follow from the constraints, or did the priority order pick it?

`solve._solve_axis` maximises the objective variables (sigma, mu, alpha and stream changes, in graph order, "upstream
first") one after another subject to the stability rows. Two questions about each such lexicographic solve:

(a) Order independence. An objective is *determined* if it is at its maximum with only the pinned variables fixed and
    every other objective free: then no priority order can give it a different value. If every objective is
    determined, the answer is the same for every order (and the unique optimum). Otherwise the objective is a
    *trade-off*: raising it (maximising it first) lowers other objectives, so the order is a choice the constraints
    do not make. The most common cause is a rescaling gauge (a norm gain feeding a projection can shrink while the
    projection grows; `_objective_order` fixes it by "upstream first"); the other is a genuine alternative
    parameterization (alpha = 1 against alpha = 1/2 for a residual branch: CompleteP against Depth-muP). Some
    objectives are unbounded alone (no constraint caps them while the others move freely): a recession direction.
    A `Tradeoff` reports, for one such objective, the maximum alone, the objectives that drop and rise when it is
    maximised first (the lexicographic optimum of that order), the recession direction if unbounded, and the effect
    of the alternative on every tensor's forward / delta scale and every gradient scale (`effects`: which
    quantities do not depend on the choice).

(b) Face uniqueness. With the pins and every objective fixed at x*, the *lexicographic optimal face* is what is left
    free (auxiliary bound variables). Each reported quantity (every sigma, mu and alpha) is bounded above and below
    over that face by dual certificates (`face`: min, max); min = max means the face does not move the rules `derive`
    reports. The certified bounds (`face_bounds`) are the directions in which x* attains the bound (the form is at
    most its value at x*): two per unique quantity, fewer for one that varies on the face.

What is certified and what is only computed. `analyse` produces exact data (Fractions) that `claims.solver_certificates`
renders for Lean's `Solver.uniqueOk` and verifies in Python the same way: duals of the independent objectives (with
only the pins fixed), witness points (an alternative feasible point beating x* on a trade-off objective), rays
(exact recession directions), and face bounds. Lean's soundness theorem turns those into statements over the reals: the
independent objectives' maxima, that any order maximising a witnessed objective first ends above x*, that unbounded
objectives are unbounded, and the face bounds. Computed but not certified: the alternatives' own optimality for
their orders (checked in Python with `solver_certificates.verify`, they are witnesses in Lean), the `ranges`' lower
ends, the `competitors` / `comoving` summaries (differences of two points), and the `effects` (a re-evaluation by
`solve.evaluate`, which is not an LP).

Nothing here is specific to a model, a layer role or an optimizer: it reads the LPs the engine solved
(`solver_certificates.capture`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np
from scipy.optimize import linprog

from . import solve
from .claims import solver_certificates as sc
from .exponents import Envelope, Mono, Var

REPORTED = ("sigma", "mu", "alpha")     # the quantities `derive` reports per parameter / multiplier
RAY_BOXES = (8, 64, 512)                # box sizes of the fallback search for a recession direction


# ----- results ---------------------------------------------------------------------------------------

def _signed(x: Fraction) -> str:
    return f"{'+' if x > 0 else '-'}{abs(x)}"


def axis_name(axis: str | dict) -> str:
    if isinstance(axis, str):
        return axis
    return "+".join(a if w == 1 else f"{w}{a}" for a, w in axis.items())


@dataclass
class Tradeoff:
    """An objective the priority order decides: it is not at its maximum alone."""
    axis: str | dict
    objective: Var
    engine: Fraction                       # its value in the engine's solution x*
    maximum: Fraction | None               # its maximum with only the pins fixed; None: unbounded
    alternative: dict[Var, Fraction]       # every objective's value in the order with `objective` first (unbounded:
                                           # `objective` pinned at engine + 1, the others in the engine's order)
    competitors: dict[Var, Fraction]       # objectives that drop in the alternative, with their change
    comoving: dict[Var, Fraction]          # objectives that rise with it, with their change
    ray: dict[Var, Fraction] | None = None            # objectives' coordinates of a recession direction (unbounded)
    effects: dict[str, Fraction] | None = None        # change on this axis of forward / delta / grad exponents
    lexicographic: bool = True             # `alternative` is the verified lexicographic optimum of its order

    def __str__(self) -> str:
        how = "unbounded alone" if self.maximum is None else f"{self.engine}, alone {self.maximum}"
        text = f"{axis_name(self.axis)}: {self.objective} undetermined ({how})"
        if self.competitors:
            text += ": competes with " + ", ".join(f"{v} {_signed(c)}" for v, c in self.competitors.items())
        if self.comoving:
            text += "; moves with " + ", ".join(f"{v} {_signed(c)}" for v, c in self.comoving.items())
        return text


@dataclass
class SolveUniqueness:
    """The uniqueness analysis of one lexicographic solve."""
    call: sc.LexSolve
    lp: sc.Certificate
    determined: list[Var]                                  # objectives at their maximum alone
    tradeoffs: list[Tradeoff]
    face: dict[Var, tuple[Fraction, Fraction]]             # min, max of each reported quantity over the optimal face
    ranges: dict[Var, tuple[Fraction, Fraction | None]]    # lowest over x* and the alternatives; maximum alone
    # the exact data Lean's `Solver.Uniqueness` checks (indices are the certificate's variable indices)
    independent: list[tuple[int, dict[int, Fraction]]] = field(default_factory=list)
    witnesses: list[tuple[int, list[Fraction]]] = field(default_factory=list)
    rays: list[tuple[int, list[Fraction]]] = field(default_factory=list)
    face_bounds: list[tuple[dict[int, Fraction], dict[int, Fraction]]] = field(default_factory=list)

    @property
    def order_independent(self) -> bool:
        return not self.tradeoffs

    @property
    def unbounded(self) -> list[Tradeoff]:
        return [t for t in self.tradeoffs if t.maximum is None]

    @property
    def face_unique(self) -> bool:
        return all(lo == hi for lo, hi in self.face.values())


@dataclass
class UniquenessReport:
    solves: list[SolveUniqueness]

    def undetermined(self) -> list[Tradeoff]:
        return [t for s in self.solves for t in s.tradeoffs]

    @property
    def determined(self) -> bool:
        return all(s.order_independent for s in self.solves)

    def summary(self) -> list[str]:
        lines = []
        for s in self.solves:
            if s.order_independent:
                lines.append(f"{axis_name(s.call.axis)}: all {len(s.lp.order)} objectives determined")
            lines.extend(str(t) for t in s.tradeoffs)
        return lines


# ----- exact LP helpers ------------------------------------------------------------------------------

def _bounds(n: int, fixed: dict[int, Fraction]):
    return [(float(fixed[i]),) * 2 if i in fixed else (None, None) for i in range(n)]


def _unbounded(rows, n: int, fixed: dict[int, Fraction], target: int) -> bool:
    """Whether ``target`` is unbounded above over the rows with only ``fixed`` fixed (the LP is feasible: x*)."""
    a, b = sc._dense(rows, n)
    c = np.zeros(n)
    c[target] = -1.0
    res = linprog(c, A_ub=a, b_ub=b, bounds=_bounds(n, fixed), method="highs")
    if res.status not in (0, 3):
        raise ValueError(f"{target}: {res.message}")
    return res.status == 3


def _residual_of(rows, dual, fixed, form) -> dict[int, Fraction]:
    """Coefficients of sum_r y_r form_r - form off the fixed variables that are not zero."""
    out = sc._combination(rows, dual)
    for i, c in form.items():
        out[i] = out.get(i, Fraction(0)) - c
    return {i: c for i, c in out.items() if c != 0 and i not in fixed}


def _form_dual(rows, n: int, fixed: dict[int, Fraction], form: dict[int, Fraction]) -> dict[int, Fraction]:
    """Multipliers y >= 0 certifying an upper bound on the linear form over the rows with ``fixed`` fixed (as
    `sc._dual` for a single variable: HiGHS's, rationalised, repaired by an exact solve on their support)."""
    if set(form) <= set(fixed):
        return {}                       # a form on fixed variables: its value is known, no multipliers needed
    a, b = sc._dense(rows, n)
    c = np.zeros(n)
    for i, coef in form.items():
        c[i] = -float(coef)
    res = linprog(c, A_ub=a, b_ub=b, bounds=_bounds(n, fixed), method="highs")
    if res.status != 0:
        raise ValueError(f"form {form}: {res.message}")
    y = {r: sc._rational(-m) for r, m in enumerate(res.ineqlin.marginals) if abs(m) > sc.TOL}
    if not _residual_of(rows, y, fixed, form) and all(v >= 0 for v in y.values()):
        return y
    support = sorted(y)
    equations = [({r: rows[r][0][i] for r in support if i in rows[r][0]}, form.get(i, Fraction(0)))
                 for i in range(n) if i not in fixed]
    sol = sc._solve_exact(equations, support)
    if sol is None or any(v < 0 for v in sol.values()):
        raise ValueError(f"form {form}: could not repair the dual multipliers")
    return {r: v for r, v in sol.items() if v != 0}


def _dual_value(rows, dual, form, x) -> Fraction:
    """The bound on ``form`` the multipliers give: sum y_r b_r - (sum y_r form_r - form) . x (as Lean's `boundOk`)."""
    f = sc._combination(rows, dual)
    for i, c in form.items():
        f[i] = f.get(i, Fraction(0)) - c
    return sum(y * rows[r][1] for r, y in dual.items()) - sum(c * x[i] for i, c in f.items())


def _ray(rows, n: int, pins: dict[int, Fraction], target: int) -> list[Fraction]:
    """A recession direction d: every row form . d <= 0, d = 0 on the pins, d_target = 1. The smallest in l1 norm
    that HiGHS finds, rationalised; else (rounding broke a row) a vertex of a box search with an exact repair."""
    homogeneous = [(form, Fraction(0)) for form, _ in rows]
    a, _ = sc._dense(rows, n)
    identity = np.eye(n)
    zero = np.zeros((len(rows), n))
    a_ub = np.block([[a, zero], [identity, -identity], [-identity, -identity]])
    bounds = [(0.0, 0.0) if i in pins else (1.0, 1.0) if i == target else (None, None)
              for i in range(n)] + [(0, None)] * n
    res = linprog(np.r_[np.zeros(n), np.ones(n)], A_ub=a_ub, b_ub=np.zeros(len(a_ub)), bounds=bounds, method="highs")
    if res.status == 0:
        d = [sc._rational(v) for v in res.x[:n]]
        if sc._feasible(homogeneous, d):
            return d
    fixed = {**{i: Fraction(0) for i in pins}, target: Fraction(1)}
    for box in RAY_BOXES:
        bounded = homogeneous + [({i: Fraction(s)}, Fraction(box)) for i in range(n) for s in (1, -1)]
        try:
            d = sc._complete_point(bounded, n, fixed)
        except ValueError:
            continue
        if sc._feasible(homogeneous, d):
            return d
    raise ValueError(f"no recession direction found for variable {target}")


# ----- the analysis ------------------------------------------------------------------------------------

def _alternative(call: sc.LexSolve, v: Var, value: Fraction | None) -> sc.Certificate | None:
    """The certificate of the lexicographic optimum of the order with ``v`` first (``value`` None), or of the
    engine's order with ``v`` pinned at ``value``; verified exactly. None if the solve fails or rounds badly."""
    others = [o for o in call.order if o != v]
    pinned = dict(call.pinned)
    if value is not None:
        pinned[v] = value
    order = others if value is not None else [v] + others
    alt = sc.LexSolve(call.rows, call.variables, order, call.axis, pinned, {})
    try:
        alt.solution = solve._solve_axis(alt.rows, alt.variables, alt.order, alt.axis, alt.pinned)
        cert = sc.certify(alt, "alt")
    except (solve.DerivationError, ValueError):
        return None
    return cert if not sc.verify(cert) else None


def _fallback_point(rows, n: int, x: list[Fraction], pins: dict[int, Fraction], t: int, value: Fraction):
    """Some feasible point with the pins and ``t`` at ``value`` (the other variables inside a box around x*, so the
    search is bounded); not the optimum of any order."""
    fixed = {**pins, t: value}
    size = 4 + 2 * max(abs(c) for c in list(x) + [value])
    box = [({i: Fraction(s)}, size) for i in range(n) if i not in fixed for s in (1, -1)]
    return sc._complete_point(rows + box, n, fixed)


def analyse(call: sc.LexSolve, cert: sc.Certificate | None = None) -> SolveUniqueness:
    """Order independence, trade-offs and face bounds of one lexicographic solve (``cert``: its LP certificate)."""
    cert = cert or sc.certify(call, "lp")
    n, rows, x = len(call.variables), cert.rows, cert.point
    pins = {i: x[i] for i in cert.pins}
    order = cert.order
    objectives = [call.variables[t] for t in order]
    result = SolveUniqueness(call, cert, [], [], {}, {})

    for t in order:
        v = call.variables[t]
        if _unbounded(rows, n, pins, t):
            maximum, value = None, x[t] + 1
            result.rays.append((t, _ray(rows, n, pins, t)))
        else:
            dual = sc._dual(rows, n, pins, t)
            maximum, value = _dual_value(rows, dual, {t: Fraction(1)}, x), None
            if maximum <= x[t]:
                result.independent.append((t, dual))
                result.determined.append(v)
                continue
        alt = _alternative(call, v, value)
        if alt is not None:
            point = alt.point
        else:               # (defensive: the engine's own solver failed on the reordered problem)
            point = _fallback_point(rows, n, x, pins, t, x[t] + 1 if maximum is None else maximum)
        if not (point[t] > x[t] and sc._feasible(rows, point) and all(point[i] == x[i] for i in pins)):
            raise ValueError(f"{v}: the alternative point is not a witness")
        change = {u: point[order[k]] - x[order[k]] for k, u in enumerate(objectives)}
        result.witnesses.append((t, point))
        result.tradeoffs.append(Tradeoff(
            call.axis, v, x[t], maximum,
            {u: point[i] for u, i in zip(objectives, order)},
            {u: c for u, c in change.items() if c < 0}, {u: c for u, c in change.items() if c > 0 and u != v},
            ray={u: result.rays[-1][1][i] for u, i in zip(objectives, order) if result.rays[-1][1][i] != 0}
            if maximum is None else None,
            lexicographic=alt is not None))

    result.ranges = {v: (min([x[t]] + [tr.alternative[v] for tr in result.tradeoffs]),
                         next((tr.maximum for tr in result.tradeoffs if tr.objective == v), x[t]))
                     for v, t in zip(objectives, order)}
    fixed = {**pins, **{t: x[t] for t in order}}
    for i, v in enumerate(call.variables):
        if v.kind not in REPORTED:
            continue
        up, down = {i: Fraction(1)}, {i: Fraction(-1)}
        dual_up, dual_down = _form_dual(rows, n, fixed, up), _form_dual(rows, n, fixed, down)
        result.face[v] = (-_dual_value(rows, dual_down, down, x), _dual_value(rows, dual_up, up, x))
        # Lean's bound says the form is at most its value at x*: only the directions in which x* is extreme hold
        # (both: the quantity is unique on the face)
        result.face_bounds += [(form, dual) for form, dual in ((up, dual_up), (down, dual_down))
                               if _dual_value(rows, dual, form, x) <= x[i] * form[i]]
    return result


# ----- the derivation's report -------------------------------------------------------------------------

def _effects(derivation, call: sc.LexSolve, tradeoff: Tradeoff) -> dict[str, Fraction] | None:
    """Change of every forward / delta / gradient exponent on the solve's axis when the engine's solution is
    replaced by the tradeoff's alternative (other axes as derived); only the nonzero changes. None: not a single
    axis, a rule that is an `Envelope`, or the alternative does not evaluate."""
    axis = call.axis
    d = derivation
    rules_ = [m for r in d.params.values() for m in (r.sigma, r.mu)] + list(d.factors.values())
    if not isinstance(axis, str) or any(isinstance(m, Envelope) for m in rules_):
        return None
    values = {**call.solution, **tradeoff.alternative}

    def scales(replace: bool):
        def put(m, var):
            if m is None or not replace or var not in values:
                return m
            return Mono.from_dict({**dict(m.powers), axis: values[var]})
        grown = lambda name: d.pretraining.get(name, (None, None))[1]
        return ({name: solve._scales(r.param, put(r.sigma, Var("sigma", name)), put(r.mu, Var("mu", name)), grown(name))
                 for name, r in d.params.items()},
                {name: put(m, Var("alpha", name)) for name, m in d.factors.items()})

    try:
        base, alt = (solve.evaluate(d.graph, s, d.assumptions, f) for s, f in (scales(False), scales(True)))
    except solve.DerivationError:
        return None
    effects = {}
    for kind, before, after in (("forward", base.forward, alt.forward), ("delta", base.delta, alt.delta)):
        for name in before:
            if before[name] is not None and after[name] is not None:
                effects[f"{kind}[{name}]"] = after[name].get(axis) - before[name].get(axis)
    for name in base.params:
        if name in alt.params:
            effects[f"grad[{name}]"] = alt.params[name].grad.get(axis) - base.params[name].grad.get(axis)
    return {k: c for k, c in effects.items() if c != 0}


def report(derivation) -> UniquenessReport:
    """The uniqueness analysis of every lexicographic solve of ``derivation``'s final `_solve`: `derive` is re-run with
    the arguments it was called with (`Derivation.derived_with`) and its `_solve_axis` calls captured."""
    calls = sc.capture(lambda: solve.derive(derivation.graph, derivation.assumptions, *derivation.derived_with))
    solves = [analyse(call) for call in calls]
    for s in solves:
        for t in s.tradeoffs:
            t.effects = _effects(derivation, s.call, t)
    return UniquenessReport(solves)


def undetermined(derivation) -> list[Tradeoff]:
    """The objectives of ``derivation`` the constraints do not determine (the priority order picks their value)."""
    return report(derivation).undetermined()
