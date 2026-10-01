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
of its variable at every solve (as Lean's `Solver.envelopeOk`). `lean_file` renders the certificates and envelope
rules of one derivation, plus two negative controls; the kernel evaluates the checkers on them
(`decide +kernel`, no extra axiom).

    python -m tensor_engine.claims.solver_certificates [--write]

prints (or writes) formal/TensorEngine/Proofs/Solver/<Name>.lean for every derivation in `CERTIFIED`.
"""
from __future__ import annotations

import argparse
import dataclasses
import re
from dataclasses import dataclass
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


# ----- the certified derivations -----------------------------------------------------------------------

def _derivations():
    """Name -> (description, call of derive). Uses the reference models of tests/models.py (run from the repo
    root, as the CLI and the tests are)."""
    from .. import ADAM, MUON, SGD, derive_for
    from tests.models import deep_transformer, mlp
    from tests.test_coherence import mlp_with_positions   # Adam's coherence envelope min(n^-1/2, sqrt(P)/n)

    return {
        "MlpSgd": ("derive_for(mlp(), SGD)", lambda: derive_for(mlp(), SGD)),
        "MlpAdam": ("derive_for(mlp(), ADAM)", lambda: derive_for(mlp(), ADAM)),
        "MlpMuon": ("derive_for(mlp(), MUON)", lambda: derive_for(mlp(), MUON)),
        "MlpPositionsAdam": ("derive_for(mlp_with_positions(), ADAM) (width x positions coupled)",
                             lambda: derive_for(mlp_with_positions(), ADAM)),
        "DeepTransformerAdam": ("derive_for(deep_transformer(), ADAM, init_independent_of=('depth',))",
                                lambda: derive_for(deep_transformer(), ADAM, init_independent_of=("depth",))),
    }


CERTIFIED = ("MlpSgd", "MlpAdam", "MlpMuon", "MlpPositionsAdam", "DeepTransformerAdam")


def certificates(name: str):
    """(description, derivation, calls, certificates) for one certified derivation."""
    description, run = _derivations()[name]
    result = {}
    calls = capture(lambda: result.setdefault("d", run()))
    certs = [certify(call, f"lp{k}") for k, call in enumerate(calls)]
    return description, result["d"], calls, certs


# ----- Lean rendering ---------------------------------------------------------------------------------

def _q(x: Fraction) -> str:
    x = Fraction(x)
    s = str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"
    return f"({s})" if x < 0 or x.denominator != 1 else s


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


def _negative_controls(cert: Certificate) -> str:
    t = cert.order[-1]
    out = [f"/-! Negative controls: `{cert.label}` with `{cert.names[t]}` (certified {cert.point[t]}) moved by "
           f"±{NEGATIVE_DELTA} in x* is rejected. -/"]
    for word, delta in (("raised", NEGATIVE_DELTA), ("lowered", -NEGATIVE_DELTA)):
        value = _q(cert.point[t] + delta)
        out.append(f"theorem rejects_{word} :\n"
                   f"    check {{ {cert.label} with point := {cert.label}.point.set {t} {value} }} = false := by\n"
                   "  decide +kernel\n")
    return "\n".join(out)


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


def lean_file(name: str) -> str:
    description, derivation, calls, certs = certificates(name)
    envelopes = envelope_rules(derivation, calls)
    for env in envelopes:
        problems = verify_envelope(env, certs)
        if problems:
            raise ValueError(f"{name} {env.var}: envelope does not reproduce the solves: {problems}")
    for cert in certs:
        problems = verify(cert)
        if problems:
            raise ValueError(f"{name} {cert.label}: invalid certificate: {problems}")
    body = "\n".join(_lean_cert(cert, call) for cert, call in zip(certs, calls))
    labels = ", ".join(c.label for c in certs)
    return (f"/- GENERATED by `python -m tensor_engine.claims.solver_certificates --write`: LP certificates of\n"
            f"   {description}, one per `_solve_axis` call of its final `_solve`. Do not edit. -/\n"
            "import TensorEngine.Proofs.Solver.Check\n\n"
            f"namespace TensorEngine.Solver.{name}\n\nopen TensorEngine.Solver\n\n"
            f"{body}\n"
            f"def certificates : List Certificate := [{labels}]\n\n"
            "/-- Kernel evaluation of the exact checker on every certificate. -/\n"
            "theorem checks : certificates.all check = true := by decide +kernel\n\n"
            + "".join(_lean_envelope(k, env) + "\n" for k, env in enumerate(envelopes))
            + f"def envelopes : List EnvelopeRule := [{', '.join(f'env{k}' for k in range(len(envelopes)))}]\n\n"
            "/-- Every envelope rule reproduces its certified solves. -/\n"
            "theorem envelopes_check : envelopes.all (envelopeOk certificates) = true := by decide +kernel\n\n"
            f"{_negative_controls(certs[0])}\n"
            f"end TensorEngine.Solver.{name}\n")


def files() -> dict[Path, str]:
    return {CERT_DIR / f"{name}.lean": lean_file(name) for name in CERTIFIED}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="write the certificate files that changed")
    args = ap.parse_args()
    for path, text in files().items():
        if not args.write:
            print(f"-- {path}\n{text}")
        elif not path.exists() or path.read_text(encoding="utf-8") != text:
            path.write_text(text, encoding="utf-8", newline="\n")
            print(f"wrote {path}")


if __name__ == "__main__":
    main()
