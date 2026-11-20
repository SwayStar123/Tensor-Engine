"""The pre-registered decisions (`PREREG.md`) from raw/*.jsonl: contrasts in SE units, exact sign-flip p, verdicts.
Writes results.json and prints the tables of REPORT.md.

    python analyze.py
"""
import itertools
import json
import math
from statistics import mean, stdev

import jobs

P = json.load(open("predictions.json"))
EQ_GRID = (0.25, 0.5, 1, 2, 4, 8, 16, 32)


def nearest_grid(m):
    return min(EQ_GRID, key=lambda g: abs(math.log2(g / m)))


def arm_fields(name):
    return next(f for c, n, f in jobs.arms() if n == name)


def held_out(res, cell, name, batch_offset=None):
    fields = arm_fields(name)
    best, _ = jobs.tuned_k(res, cell, fields)
    extra = {}
    ls = []
    for s in jobs.EVAL_SEEDS:
        if batch_offset is not None:
            extra = {"batch_seed": batch_offset + s}
        ls.append(jobs.loss_of(res, jobs.job(cell, fields, best, s, **extra)))
    return ls, best


def contrast(a, b):
    d = [x - y for x, y in zip(a, b)]
    m, se = mean(d), stdev(d) / math.sqrt(len(d))
    flips = [mean(s * x for s, x in zip(signs, d)) for signs in itertools.product((1, -1), repeat=len(d))]
    p = sum(abs(f) >= abs(m) - 1e-15 for f in flips) / len(flips)
    return {"diff": m, "se": se, "z": m / se if se > 0 else math.copysign(math.inf, m), "p_flip": p, "sd": stdev(d)}


def verdict(z):
    return "PASS" if z < -2 else "FAIL" if z > 2 else "unresolved"


def main():
    res = jobs.results()
    out = {}
    for cell in jobs.HYBRID + jobs.DENSE:
        row = {"arms": {}}
        L = {}
        for c, name, _ in jobs.arms():
            if c != cell:
                continue
            ls, k = held_out(res, cell, name)
            L[name] = ls
            row["arms"][name] = {"mean": mean(ls), "k": k, "D": jobs.job(cell, arm_fields(name), k, 0)["D"],
                                 "losses": ls}
        g_eq = nearest_grid(P[cell]["float32"]["m_eq"])
        row["lambda"] = contrast(L["m=8"], L["m=2"])
        row["eqmove"] = {"grid": g_eq, **contrast(L[f"m={g_eq}"], L["m=1"])}
        deltas = {n: contrast(L[n], L["m=1"]) for n in L if n.startswith("m=") and n != "m=1"}
        row["engine"] = {"deltas": deltas, "regret": mean(L["m=1"]) - min(mean(v) for n, v in L.items()
                                                                          if n.startswith("m=")),
                         "fail": any(d["diff"] + 3 * d["se"] < -0.02 for d in deltas.values())}
        row["lambda_ray"] = contrast(L["lambda_ray"], L["m=1"])
        aa, _ = held_out(res, cell, "m=1", jobs.AA_BATCH_OFFSET)
        row["aa"] = contrast(aa, L["m=1"])
        if cell in jobs.PLANTED:
            row["planted"] = contrast(L["planted m=8"], L["planted m=2"])
            row["planted_vs_unplanted"] = contrast(L["planted m=32"], L["m=2"])
        row["argmin"] = min((n for n in L if n.startswith("m=")), key=lambda n: mean(L[n]))
        out[cell] = row
    json.dump(out, open("results.json", "w"), indent=1)
    report(out)


def report(out):
    f = lambda c: f"{c['diff']:+.4f} ± {c['se']:.4f} (z {c['z']:+.1f}, p {c['p_flip']:.3f})"
    print("| cell | argmin m | λ: L(8)−L(2) | eq-move: L(g)−L(1) | engine regret, fail | λ ray − m=1 | A/A |")
    print("|---|---|---|---|---|---|---|")
    for cell, r in out.items():
        e = r["engine"]
        print(f"| {cell} | {r['argmin']} | {f(r['lambda'])} {verdict(r['lambda']['z'])} | g={r['eqmove']['grid']}: "
              f"{f(r['eqmove'])} {verdict(r['eqmove']['z'])} | {e['regret']:.4f}, {'FAIL' if e['fail'] else 'PASS'} | "
              f"{f(r['lambda_ray'])} {verdict(r['lambda_ray']['z'])} | z {r['aa']['z']:+.1f} |")
    print()
    for cell, r in out.items():
        print(cell, " ".join(f"{n}:{a['mean']:.4f}(k{a['k']})" for n, a in r["arms"].items()))
        print("   Δ vs m=1:", " ".join(f"{n}:{d['diff']:+.4f}±{d['se']:.4f}" for n, d in r["engine"]["deltas"].items()),
              "| A/A sd", round(r["aa"]["sd"], 4))
        if "planted" in r:
            print("   planted L(8)-L(2):", f(r["planted"]), "| planted m=32 vs m=2:", f(r["planted_vs_unplanted"]))
    for acc in ("lambda", "eqmove", "lambda_ray"):
        vs = [verdict(out[c][acc]["z"]) for c in jobs.HYBRID]
        n_pass, n_fail = vs.count("PASS"), vs.count("FAIL")
        tag = "supported" if n_pass >= 3 and n_fail == 0 else "refuted" if n_fail >= 3 else "mixed"
        print(acc, vs, tag)
    vs = ["FAIL" if out[c]["engine"]["fail"] else "PASS" for c in jobs.HYBRID]
    print("engine", vs, "supported" if vs.count("PASS") >= 3 and "FAIL" not in vs else
          "refuted" if vs.count("FAIL") >= 3 else "mixed")
    print("A/A |z|<2 in", sum(abs(out[c]["aa"]["z"]) < 2 for c in out), "of", len(out))


if __name__ == "__main__":
    main()
