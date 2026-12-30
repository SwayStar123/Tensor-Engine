"""Which blocker families stand between the derivation certificates and coverage (what-ifs, never verdicts). Per
coefficient of each model's certificates under Adam (exponents and step coefficients), its stack: the families it needs
in the order it meets them, found by accepting its blocker's family (`Cert.Rejection`) and re-checking until it is
certified or its blocker is one no what-if accepts; stacks are grouped by kind, chain and end. Then the
smallest family sets (over those stacks; greedy, and marked so, past `SEARCH` candidates) whose stacks certify at least
each target count, each pruned by joint re-checks (the core's `cert-whatif`, duals re-solved over the rows it accepts:
`certificate.redual`): a stack is one coefficient's path, and a joint set's re-solved duals can need fewer families.
Last, the credit targets: the claims whose Lean credit the stacks need, ranked by the coefficients they unblock.

    python -m tools.cert_whatif [--models m ...] [--targets 1 10 50] [--strict]"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import combinations

from tensor_engine import ADAM, certificate, derive_for
from tools.derivation_certificate import ZOO, checked, inputs

MODELS = ("llama-dense", *ZOO)
SEARCH = 200_000        # family sets tried per size before the search falls back to greedy
EXPONENT = "exponent"
GIVEN = {"given": "given input"}  # a given exponent's stack ends at once: an input, never certified
CREDIT = "credit "       # a claim's credit blocker family (`Core/Credit.lean`)


def blocker(report: certificate.Report, kind: str, v) -> tuple[str | None, bool]:
    """Coefficient ``v`` of ``kind`` (an exponent or a step kind): the family that blocks it (``None``: certified) and
    whether a what-if may accept it."""
    if kind == EXPONENT:
        verdict = report.verdicts[v]
        return report.blockers[v] if verdict.startswith("uncertified") else (GIVEN.get(verdict), False)
    return (None, False) if report.steps[kind, v] == "certified" else report.step_blockers[kind, v]


def stacks(emitted: dict) -> dict:
    """Per coefficient ``(model, solve, kind, variable)``: the families it needs in the order it meets them, and the
    family that ends it (``None``: certified)."""
    need = {(m, k, EXPONENT, e.variables[i]): () for m, es in emitted.items() for k, e in enumerate(es)
            for i in e.solution}
    need |= {(m, k, kind, name): () for m, es in emitted.items() for k, e in enumerate(es) for kind, name in e.steps}
    done = {}
    while need:
        groups = {}
        for key, chain in need.items():
            groups.setdefault((key[0], frozenset(chain)), []).append((key, chain))
        need = {}
        for (m, accept), members in groups.items():
            reports = checked(emitted[m], accept)
            for (_, k, kind, v), chain in members:
                family, open_ = blocker(reports[k], kind, v)
                if open_ and family not in accept:
                    need[m, k, kind, v] = (*chain, family)
                else:
                    done[m, k, kind, v] = (chain, family)
    return done


def smallest(sets: list[frozenset], target: int) -> tuple[frozenset | None, bool]:
    """A smallest family set containing at least ``target`` of ``sets``, and whether it is exact (else greedy, past
    `SEARCH` candidates)."""
    universe = sorted(frozenset().union(*sets))
    tried = 0
    for size in range(len(universe) + 1):
        for combo in combinations(universe, size):
            chosen = frozenset(combo)
            if sum(s <= chosen for s in sets) >= target:
                return chosen, True
            tried += 1
            if tried > SEARCH:
                return greedy(sets, target), False
    return None, True


def greedy(sets: list[frozenset], target: int) -> frozenset | None:
    """Add the stack that costs the fewest new families per newly covered stack until ``target`` are covered."""
    chosen = frozenset()
    while sum(s <= chosen for s in sets) < target:
        left = [s for s in sets if not s <= chosen]
        if not left:
            return None
        chosen |= min(left, key=lambda s: len(s - chosen) / sum(t <= chosen | s for t in left))
    return chosen


def prune(chosen: frozenset, target: int, joint) -> frozenset:
    """``chosen`` less each family whose removal keeps ``joint`` (the coefficients a set certifies) at ``target``."""
    for family in sorted(chosen):
        if joint(chosen - {family}) >= target:
            return prune(chosen - {family}, target, joint)
    return chosen


def credit_targets(done: dict) -> list[tuple[str, tuple[int, int, int]]]:
    """Per claim whose credit (`Core/Credit.lean`: family ``credit <claim>``) some stack needs: (stacks that certify,
    of which it is the only family, stacks ending in a refused family), most unblocked first."""
    counts = {}
    for accept, family in done.values():
        for f in accept:
            if f.startswith(CREDIT):
                row = counts.setdefault(f.removeprefix(CREDIT), [0, 0, 0])
                row[0 if family is None else 2] += 1
                row[1] += family is None and set(accept) == {f}
    return sorted(((c, tuple(r)) for c, r in counts.items()), key=lambda cr: (-cr[1][0], -cr[1][2], cr[0]))


def emit(model: str) -> list[certificate.Emitted]:
    base, trainer = inputs(model)
    g = base.graph if trainer is None else trainer.traced.graph
    return certificate.emit(lambda: derive_for(g, ADAM), ADAM, trainer=trainer)[1]


def strict(model: str) -> tuple[Counter, Counter]:
    """First blockers for one derivation, or certified: of its exponents, and of its step coefficients by kind."""
    reports = certificate.check(emit(model))
    exponents = Counter("given" if report.justified.get(v) == "given" else report.blockers.get(v, (verdict,))[0]
                        for report in reports for v, verdict in report.verdicts.items())
    steps = Counter((kind, report.step_blockers.get((kind, name), (verdict,))[0])
                    for report in reports for (kind, name), verdict in report.steps.items())
    return exponents, steps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--targets", nargs="+", type=int, default=[1, 10, 50])
    parser.add_argument("--strict", action="store_true", help="only count strict verdicts and first blockers")
    args = parser.parse_args()
    if args.strict:
        with ProcessPoolExecutor(max_workers=4) as pool:
            exponents, steps = map(sum, zip(*pool.map(strict, args.models)), (Counter(), Counter()))
        print(f"coefficients {sum(exponents.values())}, certified strictly {exponents['certified']}, "
              f"given {exponents['given']}")
        for family, n in exponents.most_common():
            print(f"  {n:4d}  {family}")
        for kind in certificate.STEP_KINDS:
            of_kind = Counter({family: n for (k, family), n in steps.items() if k == kind})
            print(f"step {kind} {sum(of_kind.values())}, certified strictly {of_kind['certified']}")
            for family, n in of_kind.most_common():
                print(f"  {n:4d}  {family}")
        return
    emitted = {}
    for m in args.models:
        emitted[m] = emit(m)
        print(f"emitted {m}", flush=True)
    done = stacks(emitted)
    kinds = (EXPONENT, *certificate.STEP_KINDS)
    for kind in kinds:
        of_kind = [(chain, family) for key, (chain, family) in done.items() if key[2] == kind]
        print(f"{kind}: {len(of_kind)}, certified strictly {sum(not c and f is None for c, f in of_kind)}, "
              f"with every accepted family {sum(f is None for _, f in of_kind)}")
    print("chains (kind: count  families in the order met -> the family that ends it; - certified):")
    chains = Counter((key[2], chain, family) for key, (chain, family) in done.items())
    for (kind, chain, family), n in sorted(chains.items(),
                                           key=lambda kv: (kinds.index(kv[0][0]), -kv[1], kv[0][1], kv[0][2] or "")):
        print(f"  {kind}: {n:4d}  {' > '.join(chain) or '-'} -> {family or '-'}")
    print("stacks:")
    order = lambda kv: (kv[0][0], kv[0][1], kinds.index(kv[0][2]), str(kv[0][3]))  # noqa: E731
    for (m, k, kind, v), (chain, family) in sorted(done.items(), key=order):
        print(f"  {m}.{k} {kind} {v}: {' > '.join(chain) or '-'} -> {family or '-'}")
    print("ending families:")
    for family, n in Counter(f for _, f in done.values() if f).most_common():
        print(f"  {n:4d}  {family}")
    reachable = [frozenset(chain) for chain, family in done.values() if family is None]
    print(f"reachable by accepting families: {len(reachable)}")
    for family, n in Counter(f for s in reachable for f in s).most_common():
        print(f"  {n:4d}  {family}")
    print("credit targets: coefficients whose stack needs the claim's credit, certified with every family accepted, "
          "of which it is the only family; on stacks ending in a refused family")
    for claim, row in credit_targets(done):
        print(f"  {row[0]:4d} {row[1]:4d} {row[2]:4d}  {claim}")

    @cache
    def joint(accept: frozenset) -> int:
        return sum(r == "certified" for es in emitted.values() for report in checked(es, accept)
                   for r in (*report.verdicts.values(), *report.steps.values()))

    for target in dict.fromkeys([*args.targets, len(reachable)]):
        chosen, exact = smallest(reachable, target)
        if chosen is None:
            print(f">= {target}: none")
            continue
        predicted = sum(s <= chosen for s in reachable)
        pruned = prune(chosen, target, joint)
        print(f">= {target}: stacks {len(chosen)} families{'' if exact else ' (greedy)'} "
              f"{'|'.join(sorted(chosen)) or '-'} (predict {predicted}, jointly {joint(chosen)}); pruned jointly "
              f"{len(pruned)} families {'|'.join(sorted(pruned)) or '-'}: {joint(pruned)}")


if __name__ == "__main__":
    main()
