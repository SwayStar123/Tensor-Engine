"""LP certificates for the solver's lexicographic solves (claim `lp_certificate`, area Solver).

For a derivation, `capture` runs `solve.derive` and records every `_solve_axis` call of its final `_solve`
(the one whose result `derive` returns): the rows, variables, objective order, axis (or ray of axes), pins and
the solution. It does not rebuild the LPs itself, so the certificate is about exactly what the engine solved.
`certify` then turns each call into a `Certificate`:

* the rows in exact rational arithmetic (`expr <= 0` -> form . x <= bound, as `_solve_axis` builds them);
* the point x*: the engine's values for the pinned and maximised variables, completed with the auxiliary
  bound variables (F, D*, S) from a feasibility solve with those fixed;
* per lexicographic step, dual multipliers y >= 0 from HiGHS (re-solving the step as the engine did, with the
  engine's values fixed), rationalised and, if rounding broke them, repaired by an exact solve on their support.

`verify` checks a certificate in exact `Fraction` arithmetic, the same check as Lean's `Solver.check`
(formal/TensorEngine/Proofs/Solver/Check.lean). `envelope_rules` / `verify_envelope` (claim
`envelope_certificate`): every mu / alpha rule `derive` reports as an `Envelope` reproduces the certified optimum
of its variable at every solve (as Lean's `Solver.envelopeOk`). `certify_uniqueness` / `verify_uniqueness` (claim
`uniqueness_certificate`, analysis in `tensor_engine/uniqueness.py`): which objectives the constraints determine
(duals with only the pins fixed), which the priority order decides (an alternative point beating x*, a recession
direction if unbounded alone) and bounds on every reported quantity over the lexicographic optimal face, checked as
Lean's `Solver.uniqueOk`. `render_lean_file` renders the certificates, envelope rules and uniqueness data of one
derivation; the kernel evaluates the checkers on them (`decide +kernel`, no extra axiom). The checker's own negative
controls are in Check.lean (rejected in Python for each derivation by `_uniqueness_controls`).

This module is general: it certifies whatever derivation it is given. Which derivations are certified (the
reference models of tests/) and the CLI that writes formal/TensorEngine/Proofs/Solver/<Name>.lean live in
tools/solver_certificates.py:

    python -m tensor_engine.claims.solver_certificates [--write]

prints (or writes) the file of every certified derivation (the `__main__` entry below just calls the tool).
"""
from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from unittest import mock

import numpy as np
from scipy.optimize import linprog

from .. import solve
from ..exponents import Envelope, Var

CERT_DIR = Path(__file__).resolve().parents[2] / "formal" / "TensorEngine" / "Proofs" / "Solver"
DENOMINATOR = 1000      # rationalisation of HiGHS's floats, as `_solve_axis` does
TOL = 1e-7


@dataclass
class LexSolve:
    """One `_solve_axis` call, as the engine made it."""
    rows: list            # [(Affine, why)], each meaning expr <= 0
    variables: list[Var]
    order: list[Var]
    axis: str | dict
    pinned: dict[Var, Fraction]
    solution: dict[Var, Fraction]


@dataclass
class Certificate:
    """Exact data of one lexicographic solve (field meanings as in Lean's `Solver.Certificate`)."""
    label: str
    names: list[str]
    whys: list[str]
    rows: list[tuple[dict[int, Fraction], Fraction]]    # form . x <= bound
    pins: list[int]
    point: list[Fraction]
    steps: list[tuple[int, dict[int, Fraction]]]       # (target, dual multipliers by row)

    @property
    def order(self) -> list[int]:
        return [t for t, _ in self.steps]


# ----- capture -------------------------------------------------------------------------------------

def capture(run) -> list[LexSolve]:
    """Every `_solve_axis` call of the final `_solve` of ``run()`` (a call of `derive` / `derive_for`)."""
    calls, state = [], {"final": False}
    solve_axis, solve_ = solve._solve_axis, solve._solve

    def recording_axis(rows, variables, order, axis, pinned):
        solution = solve_axis(rows, variables, order, axis, pinned)
        if state["final"]:
            calls.append(LexSolve(rows, list(variables), list(order), axis, dict(pinned), dict(solution)))
        return solution

    def recording_solve(*args, couplings=False, **kwargs):
        state["final"] = couplings
        calls.clear()
        return solve_(*args, couplings=couplings, **kwargs)

    with mock.patch.object(solve, "_solve_axis", recording_axis), mock.patch.object(solve, "_solve", recording_solve):
        run()
    return calls


# ----- exact linear algebra --------------------------------------------------------------------------

def _solve_exact(equations: list[tuple[dict[int, Fraction], Fraction]], unknowns: list[int]) -> dict | None:
    """A solution of the linear equations (sparse rows over ``unknowns``), free unknowns set to 0; None if
    inconsistent. Gauss-Jordan elimination in Fractions."""
    col = {u: i for i, u in enumerate(unknowns)}
    m = [[Fraction(0)] * (len(unknowns) + 1) for _ in equations]
    for r, (form, rhs) in enumerate(equations):
        for u, a in form.items():
            m[r][col[u]] += a
        m[r][-1] = rhs
    pivots, r = [], 0
    for c in range(len(unknowns)):
        p = next((i for i in range(r, len(m)) if m[i][c] != 0), None)
        if p is None:
            continue
        m[r], m[p] = m[p], m[r]
        inv = 1 / m[r][c]
        m[r] = [v * inv for v in m[r]]
        for i in range(len(m)):
            if i != r and m[i][c] != 0:
                f = m[i][c]
                m[i] = [a - f * b for a, b in zip(m[i], m[r])]
        pivots.append(c)
        r += 1
    if any(row[-1] != 0 and not any(row[:-1]) for row in m):
        return None
    out = {u: Fraction(0) for u in unknowns}
    for i, c in enumerate(pivots):
        out[unknowns[c]] = m[i][-1]
    return out


def _rational(x: float) -> Fraction:
    return Fraction(float(x)).limit_denominator(DENOMINATOR)


# ----- building a certificate --------------------------------------------------------------------------

def _exact_rows(call: LexSolve, index: dict[Var, int]) -> list[tuple[dict[int, Fraction], Fraction]]:
    weights = {call.axis: Fraction(1)} if isinstance(call.axis, str) else call.axis
    rows = []
    for expr, _ in call.rows:
        form = {index[v]: Fraction(c) for v, c in expr.coeffs}
        rows.append((form, -sum(w * expr.const.get(a) for a, w in weights.items())))
    return rows


def _dense(rows, n):
    a = np.zeros((len(rows), n))
    b = np.zeros(len(rows))
    for r, (form, bound) in enumerate(rows):
        for i, c in form.items():
            a[r, i] = float(c)
        b[r] = float(bound)
    return a, b


def _feasible(rows, x) -> bool:
    return all(sum(c * x[i] for i, c in form.items()) <= bound for form, bound in rows)


def _complete_point(rows, n, fixed: dict[int, Fraction]) -> list[Fraction]:
    """x* with the fixed values, the other (auxiliary) variables from a feasibility solve; exact."""
    a, b = _dense(rows, n)
    bounds = [(float(fixed[i]),) * 2 if i in fixed else (None, None) for i in range(n)]
    # the auxiliary variables are upper bounds: take them as small as allowed (a vertex, simple rationals)
    c = np.array([0.0 if i in fixed else 1.0 for i in range(n)])
    res = linprog(c, A_ub=a, b_ub=b, bounds=bounds, method="highs")
    if res.status != 0:
        raise ValueError(f"the engine's solution is infeasible for its own LP: {res.message}")
    x = [fixed[i] if i in fixed else _rational(res.x[i]) for i in range(n)]
    if _feasible(rows, x):
        return x
    # rounding broke a row: recompute the free coordinates exactly from the rows tight at the float vertex
    tight = [(form, bound) for (form, bound), slack in zip(rows, b - a @ res.x) if abs(slack) < TOL]
    free = [i for i in range(n) if i not in fixed]
    eqs = [({i: c for i, c in form.items() if i not in fixed},
            bound - sum(c * fixed[i] for i, c in form.items() if i in fixed)) for form, bound in tight]
    sol = _solve_exact(eqs, free)
    if sol is None:
        raise ValueError("could not reconstruct an exact feasible point")
    x = [fixed[i] if i in fixed else sol[i] for i in range(n)]
    if not _feasible(rows, x):
        raise ValueError("reconstructed point is infeasible")
    return x


def _dual(rows, n, fixed: dict[int, Fraction], target: int) -> dict[int, Fraction]:
    """Multipliers y >= 0 certifying max x_target, as HiGHS returns them (rationalised, repaired if needed)."""
    a, b = _dense(rows, n)
    bounds = [(float(fixed[i]),) * 2 if i in fixed else (None, None) for i in range(n)]
    c = np.zeros(n)
    c[target] = -1.0
    res = linprog(c, A_ub=a, b_ub=b, bounds=bounds, method="highs")
    if res.status != 0:
        raise ValueError(f"step {target}: {res.message}")
    y = {r: _rational(-m) for r, m in enumerate(res.ineqlin.marginals) if abs(m) > TOL}
    if _residual(rows, y, fixed, target) == {} and all(v >= 0 for v in y.values()):
        return y
    # repair: solve sum_r y_r form_r = e_target exactly on the free coordinates, y supported where HiGHS's is
    support = sorted(y)
    eqs = []
    for i in range(n):
        if i in fixed:
            continue
        eqs.append(({r: rows[r][0][i] for r in support if i in rows[r][0]}, Fraction(int(i == target))))
    sol = _solve_exact(eqs, support)
    if sol is None or any(v < 0 for v in sol.values()):
        raise ValueError(f"step {target}: could not repair the dual multipliers")
    return {r: v for r, v in sol.items() if v != 0}


def _combination(rows, dual) -> dict[int, Fraction]:
    out: dict[int, Fraction] = {}
    for r, y in dual.items():
        for i, c in rows[r][0].items():
            out[i] = out.get(i, Fraction(0)) + y * c
    return out


def _residual(rows, dual, fixed, target) -> dict[int, Fraction]:
    """Coefficients of sum_r y_r form_r - e_target off the fixed variables that are not zero."""
    form = _combination(rows, dual)
    form[target] = form.get(target, Fraction(0)) - 1
    return {i: c for i, c in form.items() if c != 0 and i not in fixed}


def _name(v: Var) -> str:
    return f"{v.kind}[{v.owner}]"


def certify(call: LexSolve, label: str) -> Certificate:
    index = {v: i for i, v in enumerate(call.variables)}
    n = len(call.variables)
    rows = _exact_rows(call, index)
    pins = [index[v] for v in call.pinned if v in index]
    order = [index[v] for v in call.order if v not in call.pinned]
    fixed = {i: call.solution[call.variables[i]] for i in pins + order}
    point = _complete_point(rows, n, fixed)
    steps, prefix = [], {i: fixed[i] for i in pins}
    for t in order:
        steps.append((t, _dual(rows, n, prefix, t)))
        prefix[t] = fixed[t]
    return Certificate(label, [_name(v) for v in call.variables], [why for _, why in call.rows], rows, pins, point,
                       steps)


def verify(cert: Certificate) -> list[str]:
    """Problems with the certificate (empty: valid), checked in exact arithmetic as Lean's `Solver.check`."""
    problems = []
    x = cert.point
    for r, (form, bound) in enumerate(cert.rows):
        if sum(c * x[i] for i, c in form.items()) > bound:
            problems.append(f"row {r} ({cert.whys[r]}) violated at x*")
    fixed = set(cert.pins)
    for t, dual in cert.steps:
        if any(y < 0 for y in dual.values()):
            problems.append(f"step {cert.names[t]}: negative multiplier")
        residual = _residual(cert.rows, dual, fixed, t)
        if residual:
            problems.append(f"step {cert.names[t]}: multipliers leave free coefficients {residual}")
        form = _combination(cert.rows, dual)
        form[t] = form.get(t, Fraction(0)) - 1
        bound = sum(y * cert.rows[r][1] for r, y in dual.items()) - sum(c * x[i] for i, c in form.items())
        if bound > x[t]:
            problems.append(f"step {cert.names[t]}: dual bound {bound} exceeds x* = {x[t]} (not the maximum)")
        fixed.add(t)
    return problems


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

@dataclass
class UniquenessCertificate:
    """Exact data of one solve's uniqueness analysis (field meanings as in Lean's `Solver.Uniqueness`)."""
    label: str
    lp: Certificate
    independent: list[tuple[int, dict[int, Fraction]]]       # (target, duals with only the pins fixed)
    witnesses: list[tuple[int, list[Fraction]]]              # (target, a feasible point beating x* on it)
    rays: list[tuple[int, list[Fraction]]]                   # (target, a recession direction raising it)
    face: list[tuple[dict[int, Fraction], dict[int, Fraction]]]    # (form, duals): an upper bound over the face
    alone: dict[int, Fraction | None] = field(default_factory=dict)   # witnessed target -> maximum alone (documentation)


def certify_uniqueness(call: LexSolve, cert: Certificate, label: str, analysis=None) -> UniquenessCertificate:
    """The uniqueness data of ``call`` (whose LP certificate is ``cert``), from `uniqueness.analyse` (``analysis``:
    its result, if already made)."""
    from .. import uniqueness     # (it imports this module)
    u = analysis or uniqueness.analyse(call, cert)
    return UniquenessCertificate(label, cert, u.independent, u.witnesses, u.rays, u.face_bounds,
                                 {t: tr.maximum for (t, _), tr in zip(u.witnesses, u.tradeoffs)})


def _bound_problems(cert: Certificate, fixed: set[int], form: dict[int, Fraction], dual: dict[int, Fraction],
                    what: str) -> list[str]:
    """Problems with multipliers ``dual`` bounding ``form`` by its value at x* with ``fixed`` fixed (Lean's `boundOk`,
    and `stepOk` for the form e_target)."""
    problems = []
    if any(y < 0 for y in dual.values()):
        problems.append(f"{what}: negative multiplier")
    combination = _combination(cert.rows, dual)
    for i, c in form.items():
        combination[i] = combination.get(i, Fraction(0)) - c
    residual = {i: c for i, c in combination.items() if c != 0 and i not in fixed}
    if residual:
        problems.append(f"{what}: multipliers leave free coefficients {residual}")
    x = cert.point
    bound = sum(y * cert.rows[r][1] for r, y in dual.items()) - sum(c * x[i] for i, c in combination.items())
    if bound > sum(c * x[i] for i, c in form.items()):
        problems.append(f"{what}: bound {bound} exceeds the value at x*")
    return problems


def verify_uniqueness(u: UniquenessCertificate) -> list[str]:
    """Problems with the uniqueness data (empty: valid), checked in exact arithmetic as Lean's `Solver.uniqueOk`."""
    cert = u.lp
    problems = verify(cert)
    x, names, pins = cert.point, cert.names, set(cert.pins)
    n = len(names)
    for t, dual in u.independent:
        problems += _bound_problems(cert, pins, {t: Fraction(1)}, dual, f"independent {names[t]}")
    for t, point in u.witnesses:
        what = f"witness for {names[t]}"
        if len(point) != n:
            problems.append(f"{what}: {len(point)} entries for {n} variables")
            continue
        for r, (form, bound) in enumerate(cert.rows):
            if sum(c * point[i] for i, c in form.items()) > bound:
                problems.append(f"{what}: row {r} ({cert.whys[r]}) violated")
        if any(point[j] != x[j] for j in pins):
            problems.append(f"{what}: differs from x* on a pin")
        if not x[t] < point[t]:
            problems.append(f"{what}: {point[t]} does not beat x* = {x[t]}")
    for t, d in u.rays:
        what = f"ray for {names[t]}"
        if len(d) != n:
            problems.append(f"{what}: {len(d)} entries for {n} variables")
            continue
        for r, (form, _) in enumerate(cert.rows):
            if sum(c * d[i] for i, c in form.items()) > 0:
                problems.append(f"{what}: row {r} ({cert.whys[r]}) not kept")
        if any(d[j] != 0 for j in pins):
            problems.append(f"{what}: moves a pin")
        if not d[t] > 0:
            problems.append(f"{what}: does not raise {names[t]}")
    fixed = pins | set(cert.order)
    for form, dual in u.face:
        problems += _bound_problems(cert, fixed, form, dual, f"face bound on {form}")
    classified = {t for t, _ in u.independent} | {t for t, _ in u.witnesses}
    problems += [f"objective {names[t]} is not classified" for t in cert.order if t not in classified]
    return problems


# ----- Lean rendering ---------------------------------------------------------------------------------

def _q(x: Fraction) -> str:
    x = Fraction(x)
    s = str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"
    return f"({s})" if x < 0 or x.denominator != 1 else s


def _qs(x: Fraction) -> str:
    """A rational as a list or tuple element (no parentheses needed there)."""
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def _form(form: dict[int, Fraction]) -> str:
    return "[" + ", ".join(f"({i}, {_q(c)})" for i, c in sorted(form.items())) + "]"


def _comment(text: str) -> str:
    return re.sub(r"-/|/-", "_", text)


def _lean_cert(cert: Certificate, call: LexSolve) -> str:
    axis = call.axis if isinstance(call.axis, str) else ", ".join(f"{a}: {w}" for a, w in call.axis.items())
    lines = [f"/-- Axis {axis}: {len(cert.rows)} rows, {len(cert.names)} variables, {len(cert.steps)} steps. -/",
             f"def {cert.label} : Certificate where",
             "  names := [" + ", ".join(f'"{n}"' for n in cert.names) + "]",
             "  rows := ["]
    for r, ((form, bound), why) in enumerate(zip(cert.rows, cert.whys)):
        sep = "," if r < len(cert.rows) - 1 else ""
        lines.append(f"    ⟨{_form(form)}, {_q(bound)}⟩{sep}  -- {r}: {_comment(why)}")
    lines.append("  ]")
    lines.append(f"  pins := [{', '.join(str(i) for i in cert.pins)}]")
    lines.append("  point := [" + ", ".join(_q(v) for v in cert.point) + "]")
    lines.append("  steps := [")
    for k, (t, dual) in enumerate(cert.steps):
        sep = "," if k < len(cert.steps) - 1 else ""
        lines.append(f"    ⟨{t}, {_form(dual)}⟩{sep}  -- max {cert.names[t]} = {cert.point[t]}")
    lines.append("  ]")
    return "\n".join(lines) + "\n"


@dataclass
class EnvelopeRule:
    """A mu / alpha rule `derive` reported as an `Envelope`, with the solves it must reproduce."""
    var: Var
    rule: Envelope
    axes: list[str]
    samples: list[tuple[int, int, list[Fraction]]]   # (certificate index, variable index, rate per axis)

    def value(self, weights: list[Fraction]) -> Fraction:
        values = [sum(w * t.get(a) for a, w in zip(self.axes, weights)) for t in self.rule.terms]
        return min(values) if self.rule.kind == "min" else max(values)


def envelope_rules(derivation, calls: list[LexSolve]) -> list[EnvelopeRule]:
    """Every mu / alpha envelope of ``derivation``, sampled at each solve that maximises its variable."""
    rules = [(Var("mu", name), r.mu) for name, r in derivation.params.items()]
    rules += [(Var("alpha", name), m) for name, m in derivation.factors.items()]
    axes = sorted({a for call in calls for a in ([call.axis] if isinstance(call.axis, str) else call.axis)})
    out = []
    for var, rule in rules:
        if not isinstance(rule, Envelope):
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
    pieces = ", ".join("[" + ", ".join(_q(t.get(a)) for a in env.axes) + "]" for t in env.rule.terms)
    samples = ", ".join(f"({c}, {i}, [{', '.join(_q(x) for x in w)}])" for c, i, w in env.samples)
    return (f"/-- {env.var} = {env.rule}; axes [{', '.join(env.axes)}]. -/\n"
            f"def env{k} : EnvelopeRule where\n"
            f"  isMin := {'true' if env.rule.kind == 'min' else 'false'}\n"
            f"  pieces := [{pieces}]\n"
            f"  samples := [{samples}]\n")


def _sparse(point: list[Fraction]) -> str:
    """A point as Lean's `dense n [(i, v), ...]` (its non-zero entries; the rest read as 0)."""
    entries = ", ".join(f"({i}, {_qs(v)})" for i, v in enumerate(point) if v != 0)
    return f"dense {len(point)} [{entries}]"


def _lean_uniqueness(u: UniquenessCertificate) -> str:
    """The `Uniqueness` of one solve. Each witness and ray is its own `def`: Lean elaborates one term holding many
    long literal lists super-linearly (minutes for a few dozen), but one `def` per list in seconds."""
    cert = u.lp
    names, x = cert.names, cert.point
    lines = []
    witnesses, rays = [], []
    for k, (t, point) in enumerate(u.witnesses):
        witnesses.append(f"{u.label}_w{k}")
        lines += [f"/-- {names[t]}: x* {x[t]}, alone {'unbounded' if u.alone.get(t) is None else u.alone[t]}. -/",
                  f"def {witnesses[-1]} : Witness := ⟨{t}, {_sparse(point)}⟩", ""]
    for k, (t, d) in enumerate(u.rays):
        rays.append(f"{u.label}_r{k}")
        lines += [f"/-- {names[t]} unbounded alone. -/", f"def {rays[-1]} : Ray := ⟨{t}, {_sparse(d)}⟩", ""]
    lines += [f"/-- Uniqueness data of `{cert.label}`: {len(u.independent)} determined objectives, "
              f"{len(u.witnesses)} that the priority order decides ({len(u.rays)} unbounded alone), "
              f"{len(u.face)} face bounds. -/",
              f"def {u.label} : Uniqueness where",
              f"  lp := {cert.label}"]

    def block(field_name: str, entries: list[tuple[str, str]]) -> None:
        """A list field, one entry per line with its comment (the comma goes before the comment)."""
        if not entries:
            lines.append(f"  {field_name} := []")
            return
        lines.append(f"  {field_name} := [")
        for k, (entry, comment) in enumerate(entries):
            lines.append(f"    {entry}{',' if k < len(entries) - 1 else ''}  -- {comment}")
        lines.append("  ]")

    block("independent", [(f"⟨{t}, {_form(dual)}⟩", f"{names[t]} = {x[t]}, its maximum alone")
                          for t, dual in u.independent])
    block("witnesses", [(name, names[t]) for name, (t, _) in zip(witnesses, u.witnesses)])
    block("rays", [(name, names[t]) for name, (t, _) in zip(rays, u.rays)])
    block("face", [(f"⟨{_form(form)}, {_form(dual)}⟩",
                    " + ".join(f"{_q(c)} {names[i]}" for i, c in form.items())
                    + f" <= {sum(c * x[i] for i, c in form.items())}") for form, dual in u.face])
    return "\n".join(lines) + "\n"


def _uniqueness_controls(us: list[UniquenessCertificate]) -> str:
    """Negative controls of the uniqueness checker, as Lean theorems; each is rejected in Python first (raises
    otherwise). The Lean files do not carry them (Check.lean has the checker's own controls); `render_lean_file`
    calls this to reject a broken certificate. (1) x* as a witness for its own first objective cannot beat itself.
    (2) The lexicographic dual of an objective the order decides (it relies on earlier objectives being fixed) does
    not certify independence."""
    out = []
    first = next((u for u in us if u.lp.order), None)
    if first is not None:
        t = first.lp.order[0]
        bad = dataclasses.replace(first, witnesses=[(t, list(first.lp.point))] + first.witnesses)
        if not verify_uniqueness(bad):
            raise ValueError(f"{first.label}: x* as its own witness was not rejected")
        out.append(f"set_option maxHeartbeats 0 in\n"
                   f"/-- x* as a witness for its own first objective `{first.lp.names[t]}` does not beat itself. -/\n"
                   f"theorem rejects_self_witness :\n"
                   f"    uniqueOk {{ {first.label} with witnesses := ⟨{t}, {first.lp.label}.point⟩ :: "
                   f"{first.label}.witnesses }} = false := by\n  decide +kernel\n")
    decided = next(((u, t) for u in us for t, _ in u.witnesses), None)
    if decided is not None:
        u, t = decided
        dual = dict(u.lp.steps)[t]
        bad = dataclasses.replace(u, independent=[(t, dual)] + u.independent)
        if not verify_uniqueness(bad):
            raise ValueError(f"{u.label}: the lexicographic dual of {u.lp.names[t]} was not rejected")
        out.append(f"set_option maxHeartbeats 0 in\n"
                   f"/-- The lexicographic dual of `{u.lp.names[t]}` (earlier objectives fixed) does not certify that "
                   f"the order is irrelevant for it. -/\n"
                   f"theorem rejects_lex_dual :\n"
                   f"    uniqueOk {{ {u.label} with independent := ⟨{t}, {_form(dual)}⟩ :: {u.label}.independent }} "
                   f"= false := by\n  decide +kernel\n")
    return "\n".join(out)


def render_lean_file(name: str, description: str, derivation, calls: list[LexSolve],
                     certs: list[Certificate], uniqueness: list[UniquenessCertificate] | None = None) -> str:
    """formal/TensorEngine/Proofs/Solver/<name>.lean for a certified derivation (``description``: how it is
    called), after verifying its certificates, envelope rules and uniqueness data (``uniqueness``: one per call, by
    default `certify_uniqueness`)."""
    envelopes = envelope_rules(derivation, calls)
    for env in envelopes:
        problems = verify_envelope(env, certs)
        if problems:
            raise ValueError(f"{name} {env.var}: envelope does not reproduce the solves: {problems}")
    for cert in certs:
        problems = verify(cert)
        if problems:
            raise ValueError(f"{name} {cert.label}: invalid certificate: {problems}")
    if uniqueness is None:
        uniqueness = [certify_uniqueness(call, cert, f"u{k}") for k, (call, cert) in enumerate(zip(calls, certs))]
    if len(uniqueness) != len(certs) or any(u.lp != cert for u, cert in zip(uniqueness, certs)):
        raise ValueError(f"{name}: the uniqueness data is not about the given certificates")
    for u in uniqueness:
        problems = verify_uniqueness(u)
        if problems:
            raise ValueError(f"{name} {u.label}: invalid uniqueness certificate: {problems}")
    _uniqueness_controls(uniqueness)      # raises if the checker's negative controls are not rejected
    body = "\n".join(_lean_cert(cert, call) for cert, call in zip(certs, calls))
    labels = ", ".join(c.label for c in certs)
    return (f"/- GENERATED by `python -m tensor_engine.claims.solver_certificates --write`: LP certificates and\n"
            f"   uniqueness data (order independence, trade-offs, face bounds) of {description}, one per `_solve_axis`\n"
            "   call of its final `_solve`. Do not edit. -/\n"
            "import TensorEngine.Proofs.Solver.Check\n\n"
            f"namespace TensorEngine.Solver.{name}\n\nopen TensorEngine.Solver\n\n"
            f"{body}\n"
            f"def certificates : List Certificate := [{labels}]\n\n"
            + "".join(_lean_envelope(k, env) + "\n" for k, env in enumerate(envelopes))
            + f"def envelopes : List EnvelopeRule := [{', '.join(f'env{k}' for k in range(len(envelopes)))}]\n\n"
            "/-- Every envelope rule reproduces its certified solves. -/\n"
            "theorem envelopes_check : envelopes.all (envelopeOk certificates) = true := by decide +kernel\n\n"
            + "\n".join(_lean_uniqueness(u) for u in uniqueness) + "\n"
            f"def uniqueness : List Uniqueness := [{', '.join(u.label for u in uniqueness)}]\n\n"
            "/-- Kernel evaluation of the exact uniqueness checker on every solve. -/\n"
            "theorem unique_checks : uniqueness.all uniqueOk = true := by decide +kernel\n\n"
            "/-- Every certificate checks: `uniqueOk` includes the check of its `lp`, and `uniqueness` holds exactly\n"
            "the certificates. -/\n"
            "theorem checks : certificates.all check = true := all_check_of_unique rfl unique_checks\n\n"
            f"end TensorEngine.Solver.{name}\n")


# The certified derivations need the reference models of tests/, so they live in tools/solver_certificates.py.
if __name__ == "__main__":   # CLI convenience (the command named in the generated files): runs the tool
    from tools.solver_certificates import main
    main()
