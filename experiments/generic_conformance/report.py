"""The comparison's table from results/generic_conformance/*.json (`compare`)."""
from __future__ import annotations

import json
from collections import Counter

from experiments.generic_conformance.compare import OUT


def power(rows) -> str:
    sides = [hit for row in rows for hit in row["plant"]]
    return f"{sum(sides)}/{len(sides)}"


def log_variances() -> None:
    """The gated rows' largest per-ratio log-variance per run, against one Gaussian degree of freedom's pi^2 / 2."""
    worst = []
    for path in sorted(OUT.glob("*-*-*.json")):
        r = json.loads(path.read_text())
        if "planned" not in r:
            continue
        gated = {f"{x['quantity']} {x['name']}" for x in r["planned"]["rows"] if x["status"] != "undetermined"}
        worst.append(max(max(v) for k, v in r["planned"]["log_var"].items() if k in gated))
    print(f"largest per-ratio log-variance of a gated row, per run: median {sorted(worst)[len(worst) // 2]:.3f}, "
          f"max {max(worst):.3f}; one Gaussian degree of freedom: {3.14159265 ** 2 / 2:.3f}")


def main() -> None:
    totals = Counter()
    print("run | own design | s | chosen design | s (merged) | verdicts differ | tilt power own / chosen | "
          "rule plant own / chosen | worst-case seeds own / chosen")
    for path in sorted(OUT.glob("*-*-*.json")):
        r = json.loads(path.read_text())
        if "planned" not in r:
            continue
        base, plan = r["baseline"], r["planned"]
        b = {(x["quantity"], x["name"]): x["status"] for x in base["rows"]}
        p = {(x["quantity"], x["name"]): x["status"] for x in plan["rows"]}
        differ = sorted(f"{' '.join(k)}: {b.get(k)}->{p.get(k)}" for k in b.keys() | p.keys() if b.get(k) != p.get(k))
        base_s, mutants = sum(base["seconds"].values()), r["mutants"]
        totals.update(own=base_s, planned=r["planned_seconds"], merged=r["merged_seconds"],
                      final=sum(plan["seconds"].values()), own_measure=base["seconds"]["measure"],
                      final_measure=plan["seconds"]["measure"], rows=len(b.keys() | p.keys()), differing=len(differ),
                      own_seeds=base["design"]["seeds"], final_seeds=plan["design"]["seeds"],
                      first_round_seeds=r["rounds"][0]["seeds"], runs=1, topped_up=len(r["rounds"]) > 1,
                      own_tilts_missed=sum(not hit for x in base["rows"] for hit in x["plant"]),
                      final_tilts_missed=sum(not hit for x in plan["rows"] for hit in x["plant"]),
                      tilts=sum(len(x["plant"]) for x in plan["rows"]),
                      own_plant_refused=str(mutants["baseline"]["how"]).startswith("raised"),
                      plants_detected=mutants["baseline"]["detected"] + mutants["planned"]["detected"])
        design = lambda d: f"{tuple(d['design']['ratios'])} x {d['design']['seeds']}"
        print(f"{r['kind']}/{r['axis']}/{r['opt']} | {design(base)} | {base_s:.1f} | {design(plan)} | "
              f"{r['planned_seconds']:.1f} ({r['merged_seconds']:.1f}) | {'; '.join(differ) or '-'} | "
              f"{power(base['rows'])} / {power(plan['rows'])} | "
              f"{mutants['baseline']['detected']} / {mutants['planned']['detected']} | "
              f"{' / '.join(map(str, r['worst_case_seeds'].values()))}")
    print({k: round(v, 1) for k, v in totals.items()})
    log_variances()


if __name__ == "__main__":
    main()
