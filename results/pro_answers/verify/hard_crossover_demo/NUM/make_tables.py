"""Markdown tables of `peff.py` rows for REPORT.md: per law, per kind, P_eff (mean ± se over seeds) by B, its Gram-only
count, h and the law's secant 256->2048 at B=1 and the largest B; token stats; head readings.

    python make_tables.py PREFIX ROWS.json [...]
"""
import json
import math
import sys

import numpy as np

from analyze_peff import KINDS, kind, ms
from law import secant

rows = [r for p in sys.argv[2:] for r in json.load(open(p))]
variant = sys.argv[1]
for law in dict.fromkeys(r["law"] for r in rows):
    R = [r for r in rows if r["law"] == law]
    Bs = sorted({r["batch"] for r in R})
    seeds = sorted({r["seed"] for r in R})
    st = {B: [r["stats"] for r in R if r["batch"] == B and r["name"] == "out"] for B in Bs}
    print(f"\n#### {variant}, {law} ({len(seeds)} seeds)\n")
    print("| B | P | ids Σc²/P² (1/·) | ids Σc³/(PΣc²) | ids distinct | targets Σc²/P² (1/·) | targets distinct |")
    print("|---|---|---|---|---|---|---|")
    for B in Bs:
        f = lambda side, key: np.mean([s[side][key] for s in st[B]])
        print(f"| {B} | {st[B][0]['ids']['P']} | {f('ids', 'c2'):.2e} ({1 / f('ids', 'c2'):.0f}) | {f('ids', 'c3'):.2e} | "
              f"{f('ids', 'distinct'):.0f} | {f('targets', 'c2'):.2e} ({1 / f('targets', 'c2'):.0f}) | {f('targets', 'distinct'):.0f} |")
    print()
    kinds = [k for k in KINDS if any(kind(r["name"]) == k for r in R)] + sorted(
        {kind(r["name"]) for r in R} - set(KINDS))
    print("| kind | " + " | ".join(f"P_eff B={B}" for B in Bs) + f" | Gram-only B={Bs[0]} / {Bs[-1]} | h B={Bs[0]} / {Bs[-1]} | secant B={Bs[0]} / {Bs[-1]} |")
    print("|---|" + "---|" * (len(Bs) + 3))
    for k in kinds:
        cells, P, G = [], {}, {}
        for B in Bs:
            per = lambda f: [1 / np.mean([r[f] for r in R if r["batch"] == B and r["seed"] == s and kind(r["name"]) == k])
                             for s in seeds]
            P[B], G[B] = per("inv_p"), per("inv_p_gram")
            cells.append("{:.4g} ± {:.2g}".format(*ms(P[B])))
        lo, hi = np.mean(P[Bs[0]]), np.mean(P[Bs[-1]])
        print(f"| {k} | " + " | ".join(cells) + f" | {np.mean(G[Bs[0]]):.4g} / {np.mean(G[Bs[-1]]):.4g} | "
              f"{math.pi * lo / 2 - 1:.0f} / {math.pi * hi / 2 - 1:.0f} | {secant(256, 2048, 1 / lo):+.3f} / {secant(256, 2048, 1 / hi):+.3f} |")
    H = [r for r in R if r["name"] == "out"]
    if "inv_p_target" in H[0]:
        print("\nHead readings (P_eff mean ± se): | B | uniform-row | target-weighted | targeted rows only | untargeted rows only | ratio of sums | Gram-only |")
        print("|---|---|---|---|---|---|---|")
        for B in Bs:
            c = [r for r in H if r["batch"] == B]
            print(f"| {B} | " + " | ".join("{:.4g} ± {:.2g}".format(*ms([1 / r[f] for r in c])) for f in
                                          ("inv_p", "inv_p_target", "inv_p_targeted", "inv_p_untargeted", "inv_p_sum", "inv_p_gram")) + " |")
