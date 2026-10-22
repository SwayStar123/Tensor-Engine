"""Survey upper-only positivity entries that block init witness paths.

The corpus is the graph/optimizer grid used by the derivation tests, plus the
frontier replicas.  Cases which do not derive cleanly are reported and excluded.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tensor_engine import ADAM, MUON, SGD, derive_for, nondegeneracy as nd
from tensor_engine.solve import DerivationError
from tests.derivation_grid import GRAPHS


OPTIMIZERS = {"sgd": SGD, "adam": ADAM, "muon": MUON}


def cases(include_frontier: bool, selected: set[str] | None = None):
    for name, build in GRAPHS.items():
        if selected is None or name in selected:
            yield name, build, ("depth",)
    if include_frontier:
        from tests.propagation_cases import FRONTIER, frontier_graph

        for name in FRONTIER:
            label = f"frontier:{name}"
            if selected is None or label in selected:
                yield label, lambda name=name: frontier_graph(name), ()


def matching_keys(row, table):
    for ref in row.cited:
        for key, value in table.items():
            if key[0] != row.op_kind or key[2:4] != (ref.claim, ref.term):
                continue
            if key[1] not in ("forward", "backward", "param_activation"):
                continue
            if len(key) == 4 or nd.role_matches(row, key[4]):
                yield key, value


def survey(include_frontier: bool = True, selected: set[str] | None = None):
    table = nd.attains_table()
    blocked = defaultdict(set)
    skipped = []
    for model, build, independent_of in cases(include_frontier, selected):
        graph = build()
        for optimizer, descriptor in OPTIMIZERS.items():
            label = f"{model}/{optimizer}"
            try:
                derivation, _, sets, reports = nd.nondegeneracy(
                    lambda graph=graph, descriptor=descriptor, independent_of=independent_of:
                        derive_for(graph, descriptor, init_independent_of=independent_of)
                )
            except (DerivationError, RuntimeError, ValueError) as error:
                skipped.append((label, str(error).splitlines()[0]))
                continue
            if derivation.issues:
                skipped.append((label, "; ".join(derivation.issues)))
                continue
            for report in reports:
                for rows in report.witness.values():
                    for witness in rows:
                        if not witness.row.init:
                            continue
                        for key, (status, reason) in matching_keys(witness.row, table):
                            if status == "upper_only":
                                blocked[(key, reason)].add((label, report.name))
    return blocked, skipped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-frontier", action="store_true", help="omit traced frontier replicas")
    parser.add_argument("--models", help="comma-separated case names (for a targeted rerun)")
    args = parser.parse_args()
    blocked, skipped = survey(not args.no_frontier, set(args.models.split(",")) if args.models else None)
    print("blocked\tkey\treason")
    for (key, reason), witnesses in sorted(blocked.items(), key=lambda item: (-len(item[1]), item[0][0])):
        print(f"{len(witnesses)}\t{key!r}\t{reason}")
    if skipped:
        print("\nexcluded cases")
        for label, reason in skipped:
            print(f"{label}\t{reason}")


if __name__ == "__main__":
    main()
