"""Report default derivation-grid operator readings, joint premises and outside-transform obligations.

    python -m tools.grown_operator_accounting > accounting.json
    python -m tools.grown_operator_accounting --format markdown > accounting.md
    python -m tools.grown_operator_accounting --format pr-body > pr-body.md
    python -m tools.grown_operator_accounting --check-live-pr OWNER/REPO#NUMBER --validation validation.md

These are derivation classifications. Measured validation failures must be reported separately from test logs.
"""
from __future__ import annotations

import argparse
import json
import subprocess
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
        validation = """Final-head validation is pending. Earlier fd259eb runs do not validate this implementation.
Record the final source and regenerated-artifact revision, replica headers, raw pytest/Lean summaries, exit codes,
accounting JSON and reviewed generated diffs. The execution golden requires a separate Windows reference verification
at the same source revision."""
    return """Task 114a, P44. Sources: `pro_answers_compare/P44.md` and `pro_answers_open/P44.md` on `pro-answers`.

## Corrected certificate
A 1/L update-gain budget does not control the full Jacobian. The executed tanh counterexample has
kappa = L^-1/2, N = L and ||Delta A|| >= kappa c0/4 despite a tested change <= 3/L.
The full-Jacobian certificate requires one K over all depths on one common event, the initialization factors,
each update's operator and the first-order gate term. The 1/(L sqrt(h)) budget is sufficient, not necessary.
The engine's L^-1 check is necessary, not sufficient.

Sign's event (A) has probability >= 1 - 6 exp(-min(m, n)/(128 pi^2)) and
F/(64 pi^1.5) <= ||S||_op <= 512 F. Independent has
sqrt(n)(1 + sqrt(n/m))(1 + o_P(1)) as sqrt(m) + sqrt(n) -> infinity.
Neither establishes the common event over depths.

## Per-use transform readings
`grown_operators` covers the transform's own step, at each use's fans (including transposed/shared uses).
An empty tuple bounds the operator at its tested gain; a nonempty tuple requires every listed premise;
None is a failed reading with an issue. Grown-map near identity stays stated.

Entry-based counted-rank discharge is removed: fresh entry exponents do not certify the executed history,
including cached Gram roots. Flat readings retain `full_rank_gradient` / `capped_rank_gradient` alongside the
transform's spectrum premises unless an explicit per-primitive operator certificate proves the bound.
Only square nominal-full-rank exact polar, equal-transform grafts of it and clipping carry that certificate,
at matching stored/use fans with no manifold or a raw step:
||P(M)||_op <= 1 at every rank and history. It changes the operator reading only; coefficient and attainment
assumptions remain stated. Ordinary Muon retains rank and both `orthogonal_flat_spectrum` and
`orthogonal saturated Newton-Schulz branch`. Bare FLAT declarations keep rank; supplied ExactRank read flags
require this graph's own reading.

Retraction and decoupled decay are additional, overlapping obligations. Normalized and tangent steps retain
retraction; decay stays stated where derived (lr * wd = Theta(1), sized by initialization).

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


def check_live_pr_body(report: dict, target: str, validation: str | None = None) -> None:
    """Fetch the live GitHub description; fail on fetch errors or stale publication."""
    repository, sep, number = target.rpartition("#")
    if not sep or len(repository.split("/")) != 2 or not all(repository.split("/")) or not number.isdecimal():
        raise ValueError("live PR target must be OWNER/REPO#NUMBER")
    fetched = subprocess.run(["gh", "pr", "view", number, "--repo", repository, "--json", "body", "--jq", ".body"],
                             check=True, capture_output=True, text=True, encoding="utf-8")
    check_pr_body(report, fetched.stdout, validation)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--format", choices=("json", "markdown", "pr-body"), default="json")
    parser.add_argument("--validation", type=Path, help="final-revision validation Markdown for the PR body")
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--check-pr-body", type=Path, help="check a saved published PR body")
    checks.add_argument("--check-live-pr", help="fetch and check the live OWNER/REPO#NUMBER description")
    args = parser.parse_args()
    if args.validation and args.format != "pr-body" and not (args.check_pr_body or args.check_live_pr):
        parser.error("--validation requires --format pr-body or a publication check")
    cases = ((label, derive_for(make(), optimizer, assumptions), optimizer)
             for label, make, optimizer, assumptions in derivation_cases() if label.endswith(" / default"))
    report = account(cases)
    validation = None if args.validation is None else args.validation.read_text(encoding="utf-8")
    if args.check_live_pr:
        check_live_pr_body(report, args.check_live_pr, validation)
        print("Live PR body matches current assumption accounting and validation.")
    elif args.check_pr_body:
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
