"""One JSON row per (variant, law, kind, B): P_eff and Gram-only mean ± se over seeds, h, law.secant 256->2048, token stats."""
import glob
import json
import math
import numpy as np
from analyze_peff import kind, ms
from law import secant
out = []
for path in sorted(glob.glob("rows/dense_*.json") + glob.glob("rows/hyb_*.json")):
    R = json.load(open(path))
    for (v, law, B, k) in sorted({(r["variant"], r["law"], r["batch"], kind(r["name"])) for r in R}):
        cell = [r for r in R if r["batch"] == B and kind(r["name"]) == k]
        seeds = sorted({r["seed"] for r in cell})
        P = [1 / np.mean([r["inv_p"] for r in cell if r["seed"] == s]) for s in seeds]
        G = [1 / np.mean([r["inv_p_gram"] for r in cell if r["seed"] == s]) for s in seeds]
        st = [r["stats"] for r in R if r["batch"] == B and r["name"] == "out"]
        p, se = ms(P)
        g, gse = ms(G)
        out.append(dict(variant=v, law=law, B=B, kind=k, matrices=len({r["name"] for r in cell}), seeds=len(seeds),
                        P_eff=p, P_eff_se=se, gram=g, gram_se=gse, h=math.pi * p / 2 - 1, secant_256_2048=secant(256, 2048, 1 / p),
                        ids_c2=float(np.mean([s["ids"]["c2"] for s in st])), ids_c3=float(np.mean([s["ids"]["c3"] for s in st])),
                        ids_distinct=float(np.mean([s["ids"]["distinct"] for s in st])), targets_c2=float(np.mean([s["targets"]["c2"] for s in st]))))
json.dump(out, open("summary_rows.json", "w"), indent=1)
print(len(out))
