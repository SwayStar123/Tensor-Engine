"""Report default derivation-grid operator readings, joint premises and outside-transform obligations.

    python -m tools.grown_operator_accounting > accounting.json
    python -m tools.grown_operator_accounting --format markdown > accounting.md
    python -m tools.grown_operator_accounting --format pr-body > pr-body.md

These are derivation classifications. Measured validation failures must be reported separately from test logs.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from tensor_engine import derive_for
from tensor_engine.assumptions import DECAYED_UPDATE_OPERATOR, RETRACTED_UPDATE_OPERATOR
from tests.derivation_grid import derivation_cases


def account(cases) -> dict:
    """Count (label, derivation, optimizer) cases without dropping any nonempty reading's joint premises."""
    counts = Counter(cases=0, uses=0, derived=0, conditional=0, failed=0, bounded_retractions=0)
    joint, premises, outside = Counter(), Counter(), Counter()
    records = {}
    for label, d, optimizer in cases:
        if label in records:
            raise ValueError(f"duplicate accounting case {label!r}")
        counts["cases"] += 1
        uses = records[label] = {}
        ops = {op.output.name: op for op in d.graph.ops}
        for use, reading in d.grown_operators.items():
            status = "failed" if reading is None else "conditional" if reading else "derived"
            counts["uses"] += 1
            counts[status] += 1
            names = None if reading is None else sorted(s.name for s in reading)
            if reading:
                joint[tuple(names)] += 1
                premises.update(names)
            param = ops[use].param
            stated = d.param_stated.get(param.name, ())
            parts = sorted(s.name for s in (DECAYED_UPDATE_OPERATOR, RETRACTED_UPDATE_OPERATOR) if s in stated)
            outside.update(parts)
            manifold = optimizer.manifold_for(param, d.params[param.name].geometry)
            bounded = reading is not None and manifold is not None and RETRACTED_UPDATE_OPERATOR not in stated
            if bounded:
                if manifold.step.value != "raw" or manifold.constraint != "spectral_ball":
                    raise ValueError(f"{label} / {use}: retraction bound missing its projection certificate")
                counts["bounded_retractions"] += 1
            uses[use] = dict(status=status, premises=names, outside_transform=parts, bounded_retraction=bounded)
        failures = sum(r is None for r in d.grown_operators.values())
        if sum("outgrows its tested gain" in issue for issue in d.issues) != failures:
            raise ValueError(f"{label}: failed operator readings disagree with reported issues")
    assert counts["uses"] == counts["derived"] + counts["conditional"] + counts["failed"]
    return dict(counts=dict(counts),
                joint_readings=[dict(premises=list(names), uses=n) for names, n in sorted(joint.items())],
                premise_uses=dict(sorted(premises.items())), outside_transform=dict(sorted(outside.items())),
                cases=records)


def markdown(report: dict) -> str:
    """Render the same accounting for publication, keeping joint conditions and overlapping obligations separate."""
    counts = report["counts"]
    lines = [f"Default derivation grid: {counts['cases']} cases, {counts['uses']} grown-map uses.", "",
             "| Transform reading | Uses |", "|---|---:|",
             *[f"| {status} | {counts[status]} |" for status in ("derived", "conditional", "failed")], "",
             "Derived means no transform premise; conditional means every premise in its row is required. "
             "Failed readings report an issue. None of these establishes grown-map near identity.", "",
             "| Joint premises for conditional readings | Uses |", "|---|---:|"]
    lines += [f"| {' + '.join('`' + name + '`' for name in row['premises'])} | {row['uses']} |"
              for row in report["joint_readings"]]
    if not report["joint_readings"]:
        lines.append("| none | 0 |")
    lines += ["", "Outside-transform obligations overlap the classifications above:", "",
              "| Obligation | Uses |", "|---|---:|",
              *[f"| `{name}` | {uses} |" for name, uses in report["outside_transform"].items()], "",
              f"Bounded retractions: {counts['bounded_retractions']} uses (also overlapping). "
              "Only supported raw spectral-ball projections under the Frobenius ceiling discharge retraction; "
              "raw spheres lack a certified invariant radius, and raw Stiefel iterates can lose equal singular "
              "values under post-step coordinate scaling.", "",
              "Measured validation failures are separate: this derivation report does not measure them. "
              "Attach their validation logs and revision separately."]
    return "\n".join(lines)


def pr_body(report: dict, validation: str | None = None) -> str:
    """A replacement PR description using the complete derivation accounting, without stored totals."""
    if validation is None:
        validation = """Final-head validation is pending until fresh cloud logs identify the source plus regenerated outputs' SHA.
Earlier fd259eb runs do not validate this implementation. Attach the final replica headers, raw pytest and Lean
summaries, exit codes, accounting JSON and reviewed generated diffs from the commands in `NOTES_CX.md`.
The execution golden requires a separate Windows reference verification at the same source revision."""
    return """Task 114a, P44. Sources: `pro_answers_compare/P44.md` and `pro_answers_open/P44.md` on `pro-answers`.

## Corrected certificate
A 1/L update-gain budget does not control the full Jacobian. The executed tanh counterexample has
kappa = L^-1/2, N = L and ||Delta A|| >= kappa c0/4 despite a tested change <= 3/L.
The full-Jacobian certificate requires one K over all depths on one common event, the initialization factors,
each update's operator and the first-order gate term. The 1/(L sqrt(h)) budget is sufficient, not necessary.
The engine's L^-1 check is necessary, not sufficient.

Operator readings retain their quantifiers: sign, on event (A), has probability
>= 1 - 6 exp(-min(m, n)/(128 pi^2)) and F/(64 pi^1.5) <= ||S||_op <= 512 F;
independent has sqrt(n)(1 + sqrt(n/m))(1 + o_P(1)) as sqrt(m) + sqrt(n) -> infinity.
These per-matrix events do not establish the common event over depths.

## Per-use transform readings
`grown_operators` covers the transform's own step, at each use's fans (including transposed/shared uses).
An empty tuple is derived at its tested gain; a nonempty tuple requires every listed premise; None is a failed
reading with an issue. Grown-map near identity stays stated.

Entry-based counted-rank discharge is removed: fresh entry exponents do not certify the executed history,
including cached Gram roots. Flat readings retain `full_rank_gradient` / `capped_rank_gradient` alongside the
transform's spectrum premises. Ordinary Muon retains its rank premise and both
`orthogonal_flat_spectrum` and `orthogonal saturated Newton-Schulz branch`. Graph-declared counts can read that rank;
a supplied ExactRank read flag is evidence only if this graph re-reads it. Bare FLAT declarations keep their premise.

Retraction and decoupled decay are additional, overlapping obligations. Only supported raw spectral-ball
projections under the Frobenius ceiling discharge retraction. Raw spheres lack a certified invariant radius;
raw Stiefel iterates can lose equal singular values under post-step coordinate scaling. Normalized and tangent
steps retain retraction. Decay stays stated where derived: lr * wd = Theta(1) sizes it by initialization.

## Assumption accounting
""" + markdown(report) + """

Historical AdaMuon and SOAP validation failures remain open in `docs/todo.md`; these are observations at their
recorded revisions, separate from the derivation classifications above.

## Validation
""" + validation.strip() + """

## Open
AdaMuon, SOAP and GraphModel's init_laws remain follow-ups. Bai-Yin, sign-operator asymptotics, the common event
over depths and the retraction's 2x bound are not formalised. The engine does not check the sufficient
1/(L sqrt(h)) budget; hyper_residual and depth_push lack an L^-1 check.
"""


def check_pr_body(report: dict, published: str, validation: str | None = None) -> None:
    """Check the fetched publication against the complete current report and its recorded validation."""
    if published.strip() != pr_body(report, validation).strip():
        raise ValueError("published PR body differs from current assumption accounting or validation")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--format", choices=("json", "markdown", "pr-body"), default="json")
    parser.add_argument("--validation", type=Path, help="final-revision validation Markdown for the PR body")
    parser.add_argument("--check-pr-body", type=Path, help="check the fetched, published PR body")
    args = parser.parse_args()
    if args.validation and args.format != "pr-body" and not args.check_pr_body:
        parser.error("--validation requires --format pr-body or --check-pr-body")
    cases = ((label, derive_for(make(), optimizer, assumptions), optimizer)
             for label, make, optimizer, assumptions in derivation_cases() if label.endswith(" / default"))
    report = account(cases)
    validation = None if args.validation is None else args.validation.read_text(encoding="utf-8")
    if args.check_pr_body:
        check_pr_body(report, args.check_pr_body.read_text(encoding="utf-8"), validation)
        print("Published PR body matches current assumption accounting and validation.")
    elif args.format == "json":
        print(json.dumps(report, indent=2, sort_keys=True))
    elif args.format == "pr-body":
        print(pr_body(report, validation))
    else:
        print(markdown(report))


if __name__ == "__main__":
    main()
