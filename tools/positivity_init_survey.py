"""Survey upper-only positivity entries that block init witness paths.

The corpus is the graph/optimizer grid used by the derivation tests, plus the
frontier-replica derivations.  Every selected case must derive without issues.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tensor_engine import derive_for, nondegeneracy as nd
from tensor_engine.solve import DerivationError
from tests.derivation_grid import GRAPHS, OPTIMIZERS


FRONTIER_CASES = (
    *((model, optimizer)
      for model in ("deepseek_v4", "deepseek_v41", "kimi_k3", "kimi_k3_residual", "kimi_kda")
      for optimizer in ("adam", "muon")),
    ("deepseek_v4", "hyperp"),
    ("deepseek_v41", "deepseek_v41"),
    ("kimi_k3", "hyperp"),
    ("kimi_k3", "moonlight"),
)


def cases(include_frontier: bool, selected: set[str] | None = None):
    for name, build in GRAPHS.items():
        if selected is None or name in selected:
            for optimizer, descriptor in OPTIMIZERS.items():
                yield name, optimizer, build, descriptor, ("depth",)
    if include_frontier:
        from experiments.frontier_rules import OPTIMIZERS as frontier_optimizers
        from tests.propagation_cases import frontier_graph

        for name, optimizer in FRONTIER_CASES:
            label = f"frontier:{name}"
            if selected is None or label in selected:
                yield label, optimizer, lambda name=name: frontier_graph(name), frontier_optimizers[optimizer], ()


def case_names(include_frontier: bool = True) -> set[str]:
    names = set(GRAPHS)
    if include_frontier:
        names.update(f"frontier:{model}" for model, _ in FRONTIER_CASES)
    return names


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
        if derivation.issues:
            failures.append((label, "; ".join(derivation.issues)))
            continue
        for report in reports:
            for rows in report.witness.values():
                for witness in rows:
                    if not witness.row.init:
                        continue
                    for key, (status, reason) in matching_keys(witness.row, table):
                        if status == "upper_only":
                            blocked[(key, reason)].add((label, report.name))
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
    print("blocked\tkey\treason")
    for (key, reason), witnesses in sorted(blocked.items(), key=lambda item: (-len(item[1]), item[0][0])):
        print(f"{len(witnesses)}\t{key!r}\t{reason}")


if __name__ == "__main__":
    main()
