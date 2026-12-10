"""Which blocker families stand between the derivation certificates and coverage (what-ifs, never verdicts). Per
coefficient of each model's certificates under Adam, its stack: the families it needs, found by accepting its blocker's
family (`Cert.familyOf`) and re-checking until it is certified or its blocker is one no what-if accepts. Then the
smallest family sets whose stacks certify at least each target count, each re-checked jointly (the core's
`cert-whatif`, duals re-solved over the rows it accepts: `certificate.redual`).

    python -m tools.cert_whatif [--models m ...] [--targets 1 10 50]"""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations

from tensor_engine import ADAM, certificate, derive_for
from tools.derivation_certificate import ZOO, checked, plain

MODELS = ("llama-dense", *ZOO)
SEARCH = 200_000        # family sets tried per size before the search falls back to greedy


def stacks(emitted: dict) -> dict:
    """Per coefficient ``(model, solve, variable)``: its stack and the family that ends it (``None``: certified)."""
    need = {(m, k, e.variables[i]): frozenset() for m, es in emitted.items() for k, e in enumerate(es)
            for i in e.solution}
    done = {}
    while need:
        groups = {}
        for (m, k, v), accept in need.items():
            groups.setdefault((m, k, accept), []).append(v)
        need = {}
        for (m, k, accept), names in groups.items():
            report = checked(emitted[m][k], accept)
            for v in names:
                family = None if report.verdicts[v] == "certified" else report.blockers[v]
                if family is None or family in accept:
                    done[m, k, v] = (accept, family)
                else:
                    need[m, k, v] = accept | {family}
    return done


def smallest(sets: list[frozenset], target: int) -> frozenset | None:
    """A smallest family set containing at least ``target`` of ``sets`` (greedy past `SEARCH` candidates)."""
    universe = sorted(frozenset().union(*sets))
    for size in range(len(universe) + 1):
        tried = 0
        for combo in combinations(universe, size):
            chosen = frozenset(combo)
            if sum(s <= chosen for s in sets) >= target:
                return chosen
            tried += 1
            if tried > SEARCH:
                return greedy(sets, target)
    return None


def greedy(sets: list[frozenset], target: int) -> frozenset | None:
    """Add the stack that costs the fewest new families per newly covered stack until ``target`` are covered."""
    chosen = frozenset()
    while sum(s <= chosen for s in sets) < target:
        left = [s for s in sets if not s <= chosen]
        if not left:
            return None
        chosen |= min(left, key=lambda s: len(s - chosen) / sum(t <= chosen | s for t in left))
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--targets", nargs="+", type=int, default=[1, 10, 50])
    args = parser.parse_args()
    emitted = {}
    for m in args.models:
        g = plain(m).graph
        emitted[m] = certificate.emit(lambda: derive_for(g, ADAM))[1]
    done = stacks(emitted)
    print(f"coefficients {len(done)}, certified strictly {sum(not s and f is None for s, f in done.values())}")
    print("stacks (families accepted, then the family that ends it; - certified):")
    for (m, k, v), (accept, family) in sorted(done.items(), key=lambda kv: (kv[0][0], kv[0][1], str(kv[0][2]))):
        print(f"  {m}.{k} {v}: {'|'.join(sorted(accept)) or '-'} -> {family or '-'}")
    print("ending families:")
    for family, n in Counter(f for _, f in done.values() if f).most_common():
        print(f"  {n:4d}  {family}")
    reachable = [accept for accept, family in done.values() if family is None]
    print(f"reachable by accepting families: {len(reachable)}")
    for family, n in Counter(f for s in reachable for f in s).most_common():
        print(f"  {n:4d}  {family}")
    for target in [*args.targets, len(reachable)]:
        chosen = smallest(reachable, target)
        if chosen is None:
            print(f">= {target}: none")
            continue
        joint = sum(r == "certified" for m, es in emitted.items() for e in es
                    for r in checked(e, chosen).verdicts.values())
        print(f">= {target}: {len(chosen)} families {'|'.join(sorted(chosen)) or '-'}: stacks predict "
              f"{sum(s <= chosen for s in reachable)}, re-checked jointly {joint}")


if __name__ == "__main__":
    main()
