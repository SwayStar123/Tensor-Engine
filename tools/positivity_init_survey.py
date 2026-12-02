"""List upper-only and conditional entries in init witness paths."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import derive_for, nondegeneracy as nd
from tensor_engine.solve import DerivationError
from tests.derivation_grid import GRAPHS, OPTIMIZERS


def cases(include_frontier: bool, selected: set[str] | None = None):
    for name, build in GRAPHS.items():
        if selected is None or name in selected:
            for optimizer, descriptor in OPTIMIZERS.items():
                yield name, optimizer, build, descriptor, ("depth",)
    if include_frontier:
        from experiments.frontier_rules import OPTIMIZERS as frontier_optimizers, cases as frontier_cases
        from tests.propagation_cases import frontier_graph

        for name, optimizer in frontier_cases():
            label = f"frontier:{name}"
            if selected is None or label in selected:
                yield label, optimizer, lambda name=name: frontier_graph(name), frontier_optimizers[optimizer], ()


def case_names(include_frontier: bool = True) -> set[str]:
    names = set(GRAPHS)
    if include_frontier:
        from experiments.frontier_rules import cases as frontier_cases
        names.update(f"frontier:{model}" for model, _ in frontier_cases())
    return names


def blocker(row, table):
    status, basis = nd.row_status(row, table)
    if status == "attained":
        return None
    if status not in ("upper_only", "conditional"):
        raise ValueError(f"init witness row has status {status}: {row}")
    claims = tuple((key.source, key.index) for key in row.cited)
    return row.op_kind, claims, tuple(basis)


def survey(include_frontier: bool = True, selected: set[str] | None = None):
    unknown = (selected or set()) - case_names(include_frontier)
    if unknown:
        raise ValueError(f"unknown models: {', '.join(sorted(unknown))}")
    table = nd.attains_table()
    blocked = defaultdict(set)
    failures = []
    for model, optimizer, build, descriptor, independent_of in cases(include_frontier, selected):
        graph = build()
        label = f"{model}/{optimizer}"
        try:
            derivation, _, _, reports = nd.nondegeneracy(
                lambda graph=graph, descriptor=descriptor, independent_of=independent_of:
                    derive_for(graph, descriptor, init_independent_of=independent_of)
            )
        except DerivationError as error:
            failures.append((label, str(error).splitlines()[0]))
            continue
        if derivation.unresolved:
            failures.append((label, "; ".join(derivation.unresolved)))
            continue
        for report in reports:
            for target, rows in report.witness.items():
                for witness in rows:
                    if witness.row.cls != "init":
                        continue
                    try:
                        key = blocker(witness.row, table)
                    except ValueError as error:
                        failures.append((label, f"{report.name} {target} row {witness.row.index}: {error}"))
                        continue
                    if key is not None:
                        blocked[key].add((label, report.name, target, witness.row.index))
    if failures:
        details = "\n".join(f"{label}: {reason}" for label, reason in failures)
        raise DerivationError(f"survey cases failed:\n{details}")
    return blocked


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-frontier", action="store_true", help="omit traced frontier replicas")
    parser.add_argument("--models", help="comma-separated case names (for a targeted rerun)")
    args = parser.parse_args()
    try:
        blocked = survey(not args.no_frontier, set(args.models.split(",")) if args.models else None)
    except (DerivationError, ValueError) as error:
        parser.error(str(error))
    print("blocked_rows\tkey\treason")
    for (op, claims, basis), witnesses in sorted(blocked.items(), key=lambda item: (-len(item[1]), item[0][0])):
        print(f"{len(witnesses)}\t{(op, claims)!r}\t{'; '.join(basis)}")


if __name__ == "__main__":
    main()
