"""Print the table of `measure`'s results (``results/propagation_solver/*.json``).

    python -m experiments.propagation_solver.report [dir]"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path


def main() -> None:
    results = [json.loads(p.read_text(encoding="utf-8"))
               for p in sorted(Path(sys.argv[1] if len(sys.argv) > 1 else "results/propagation_solver").glob("*.json"))]
    total, strict = Counter(), {}
    for r in results:
        print(r["model"])
        lps = r.get("lps", {})
        if "error" in lps:
            print(f"  every LP: {lps['error']}")
        elif lps:
            c, s = lps["counts"], lps["seconds"]
            outcomes = {k: v for k, v in c.items() if " / " in k}
            print(f"  every LP: {c.get('agree', 0)}/{c['lps']} agree, targets {c.get('targets matched', 0)}/"
                  f"{c['targets']}, rows {c['rows']}; derive {lps['derive seconds']} s, HiGHS {s['lp']} s, "
                  f"propagation {s['propagation']} s; {outcomes}")
            for k in ("lps", "agree", "targets", "targets matched", "rows"):
                total[k] += c.get(k, 0)
            for k, v in outcomes.items():
                total[k] += v
            total["derive s"] += lps["derive seconds"]
            total["HiGHS s"] += s["lp"]
            total["propagation s"] += s["propagation"]
        chain = r.get("chain", {})
        if "error" in chain:
            print(f"  final solves: {chain['error']}")
            continue
        for solve in chain.get("solves", []):
            if "incomplete" in solve:
                print(f"  {solve['axis']}: incomplete ({solve['incomplete']})")
                total["final incomplete"] += 1
                continue
            print(f"  {solve['axis']}: rows {solve['rows']}, targets {solve['targets matched']}/{solve['targets']}, "
                  f"point {solve['point matched']}/{solve['variables']}, lp.verify problems "
                  f"{len(solve['verify problems'])}, dual support {solve['support']} (LP {solve['lp support']}), "
                  f"{solve['propagation seconds']} s (LP {solve['lp seconds']} s)")
            if "forward equal" in solve:
                print(f"    point = evaluator: forward {solve['forward equal'][0]}/{solve['forward equal'][1]}, "
                      f"change {solve['change equal'][0]}/{solve['change equal'][1]}")
                for k in ("forward equal", "change equal"):
                    total[k] += solve[k][0]
                    total[k + " of"] += solve[k][1]
            total["final targets"] += solve["targets"]
            total["final targets matched"] += solve["targets matched"]
            total["final solves"] += 1
            total["final verified"] += not solve["verify problems"]
        for variant, counts in chain.get("strict", {}).items():
            strict.setdefault(variant, Counter()).update(counts)
            kinds = {k: v for k, v in counts.items() if k.startswith("certified ")}
            print(f"  strict, {variant}: {counts.get('certified', 0)} certified {kinds}")
    coefficients = Counter()
    for r in results:
        coefficients.update(r.get("coefficients", {}).get("counts", {}))
        if "error" in r.get("coefficients", {}):
            print(f"{r['model']} coefficients: {r['coefficients']['error']}")
    print("total", dict(total))
    print("lr / eps / wd", dict(sorted(coefficients.items())))
    for variant, counts in strict.items():
        kinds = sum(v for k, v in counts.items() if k.startswith("certified "))
        coefficients = sum(v for k, v in counts.items() if not k.startswith("certified ")) - counts.get("given", 0)
        blockers = {k: v for k, v in counts.most_common() if not k.startswith("certified") and k != "given"}
        print(f"strict, {variant}: {kinds} of {coefficients} (given {counts.get('given', 0)}); first blockers {blockers}")


if __name__ == "__main__":
    main()
