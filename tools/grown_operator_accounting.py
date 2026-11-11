"""Report default derivation-grid operator readings, joint premises and outside-transform obligations.

    python -m tools.grown_operator_accounting > accounting.json
    python -m tools.grown_operator_accounting --format markdown > accounting.md

These are derivation classifications. Measured validation failures must be reported separately from test logs.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--format", choices=("json", "markdown"), default="json")
    args = parser.parse_args()
    cases = ((label, derive_for(make(), optimizer, assumptions), optimizer)
             for label, make, optimizer, assumptions in derivation_cases() if label.endswith(" / default"))
    report = account(cases)
    print(markdown(report) if args.format == "markdown" else json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
