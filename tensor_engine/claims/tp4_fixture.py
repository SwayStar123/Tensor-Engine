"""The Lean fixture of the TP4 claims (`tp4_class.py`, `tp4_class_cert.py`): the width solve of
`derive_for(mlp(), SGD)`, its certificate `lp0` and uniqueness data `u0`, as Lean data the kernel checks
(`Proofs/TP4Class/MlpSgdSolve.lean`).

    python -m tensor_engine.claims.tp4_fixture [--write]
"""
from __future__ import annotations

import argparse
import re
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

from ..lp import Certificate
from ..model_zoo.models import mlp
from ..calculus import SGD
from ..solve import derive_for
from ..uniqueness import analyse
from .core import lean_q
from .solver_certificates import LexSolve, UniquenessCertificate, capture, certify

CERT_DIR = Path(__file__).resolve().parents[2] / "formal" / "TensorEngine" / "Proofs" / "TP4Class"
CERTIFIED = ("MlpSgdSolve",)
PATH = CERT_DIR / f"{CERTIFIED[0]}.lean"
DESCRIPTION = "derive_for(mlp(), SGD)"


def _form(form: dict[int, Fraction]) -> str:
    return "[" + ", ".join(f"({i}, {lean_q(c)})" for i, c in sorted(form.items())) + "]"


def _comment(text: str) -> str:
    return re.sub(r"-/|/-", "_", text)


def _sparse(point: list[Fraction]) -> str:
    """A point as Lean's `dense n [(i, v), ...]` (its non-zero entries; the rest read as 0)."""
    entries = ", ".join(f"({i}, {lean_q(v).strip('()')})" for i, v in enumerate(point) if v != 0)
    return f"dense {len(point)} [{entries}]"


def _lean_proof(proof: tuple) -> str:
    if proof[0] in ("leaf", "empty"):
        return f"Proof.{proof[0]} {_form(proof[1])}"
    return f"Proof.split {proof[1]} [" + ", ".join(_lean_proof(child) for child in proof[2]) + "]"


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


def _lean_cert(cert: Certificate, call: LexSolve) -> str:
    axis = call.axis if isinstance(call.axis, str) else ", ".join(f"{a}: {w}" for a, w in call.axis.items())
    lines = [f"/-- Selected piece; union maximality uses unique0_check. Axis {axis}: {len(cert.rows)} rows, "
             f"{len(cert.names)} variables, {len(cert.steps)} steps. -/",
             f"def {cert.label} : Certificate where",
             "  names := [" + ", ".join(f'"{n}"' for n in cert.names) + "]",
             f"  baseRowCount := {len(call.rows)}",   # the pruning's base: the solve's exact rows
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
    return "\n".join(lines) + "\n\n" + _lean_columns(cert.label, cert.names)


def _lean_uniqueness(u: UniquenessCertificate) -> str:
    """The `Uniqueness` of one solve, each bound, direction and point its own `def` (Lean elaborates one term
    holding many long literal lists super-linearly)."""
    cert = u.lp
    names, x = cert.names, cert.point
    base = ", ".join(f"⟨{_form(form)}, {lean_q(bound)}⟩" for form, bound in cert.rows[:cert.base_row_count])
    lines = [f"def {u.label}_lp : Certificate := {{{cert.label} with rows := [{base}]}}", "",
             "/-- The desiderata with several alternatives (one row each): `x*` satisfies one of each. -/",
             f"def {u.label}_disj : List (List Row) := ["]
    for k, (alternatives, why) in enumerate(zip(cert.disjunctions, cert.disjunction_whys)):
        sep = "," if k < len(cert.disjunctions) - 1 else ""
        rows = ", ".join(f"⟨{_form(form)}, {lean_q(bound)}⟩" for form, bound in alternatives)
        lines.append(f"  [{rows}]{sep}  -- {k}: {_comment(why)}")
    lines += ["]", ""]

    def bound_def(name: str, b, what: str) -> str:
        return (f"/-- {what}: at most {sum(c * x[i] for i, c in b.form.items())} ({b.proof[0]}). -/\n"
                f"def {name} : Bnd := ⟨{_form(b.form)}, {b.extra}, {_lean_proof(b.proof)}⟩\n")

    lex = [f"{u.label}_l{k}" for k in range(len(u.lex))]
    bounds = [f"{u.label}_b{k}" for k in range(len(u.bounds))]
    gauge = [f"{u.label}_g{k}" for k in range(len(u.gauge))]
    for name, b in zip(lex, u.lex):
        lines += [bound_def(name, b, f"Union max {names[next(iter(b.form))]} given the earlier objectives")]
    for name, b in zip(bounds, u.bounds):
        sign = "-" if any(c < 0 for c in b.form.values()) else ""
        lines += [bound_def(name, b, f"{sign}{names[next(iter(b.form))]} given {[names[j] for j in b.extra]}")]
    for name, g in zip(gauge, u.gauge):
        lines += [f"/-- A symmetry that lowers {names[g.pivot]}. -/",
                  f"def {name} : Gauge := ⟨{g.pivot}, {_sparse(g.dir)}⟩", ""]
    tradeoffs = [f"{u.label}_t{k}" for k in range(len(u.tradeoffs))]
    for name, w in zip(tradeoffs, u.tradeoffs):
        lines += [f"/-- Lowering {names[w.pivot]} lets {names[w.partner]} rise. -/",
                  f"def {name} : Tradeoff := ⟨{w.pivot}, {w.partner}, {_sparse(w.point)}⟩", ""]
    lines += [f"/-- Uniqueness data of `{cert.label}`: {len(u.pivots)} pivots ({len(u.gauge)} moved by a symmetry, "
              f"{len(u.tradeoffs)} trade-offs), {len(u.bounds)} bounds, {len(u.face)} face bounds. -/",
              f"def {u.label} : Uniqueness where",
              f"  lp := {u.label}_lp",
              f"  disjunctions := {u.label}_disj",
              f"  pivots := {u.pivots}"]

    def block(field_name: str, entries: list[tuple[str, str]]) -> None:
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
    checks = "".join(f"theorem {g}_check : gaugeOk {u.label} {g} = true := by decide +kernel\n\n" for g in gauge)
    unique = f"theorem unique0_check : uniqueOk {u.label} = true := by"
    if gauge:
        unique += (f"\n  have h : {u.label}.gauge.all (gaugeOk {u.label}) = true := by\n"
                   f"    show [{', '.join(gauge)}].all (gaugeOk {u.label}) = true\n"
                   f"    simp only [List.all_cons, List.all_nil, {', '.join(g + '_check' for g in gauge)}, "
                   "Bool.and_true]\n"
                   f"  rw [uniqueOk, h]\n  decide +kernel\n")
    else:
        unique += " decide +kernel\n"
    return "\n".join(lines) + "\n\n" + checks + unique


def lean_module() -> str:
    """`Proofs/TP4Class/MlpSgdSolve.lean`: the certificate and uniqueness data of the width solve, kernel-checked."""
    result = {}
    calls = capture(lambda: result.setdefault("d", derive_for(mlp(), SGD)))
    if len(calls) != 1:
        raise ValueError(f"{DESCRIPTION}: {len(calls)} solves, the fixture is one")
    cert = certify(calls[0], "lp0")
    unique = replace(analyse(calls[0], cert).certificate, label="u0")
    return ("/- GENERATED by `python -m tensor_engine.claims.tp4_fixture --write` (do not edit): the LP certificate "
            f"and uniqueness data of the width solve of {DESCRIPTION}, the TP4 claims' fixture. -/\n"
            "import TensorEngine.Proofs.Solver.Check\n\n"
            "namespace TensorEngine.Solver.MlpSgd\n\nopen TensorEngine.Solver\n\n"
            + _lean_cert(cert, calls[0]) + "\n" + _lean_uniqueness(unique)
            + "\nend TensorEngine.Solver.MlpSgd\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="write the module if it changed")
    args = ap.parse_args()
    text = lean_module()
    if not args.write:
        print(text)
    elif not PATH.exists() or PATH.read_text(encoding="utf-8") != text:
        PATH.write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {PATH}")


if __name__ == "__main__":
    main()
