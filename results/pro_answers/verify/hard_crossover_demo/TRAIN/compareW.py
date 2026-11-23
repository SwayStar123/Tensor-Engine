"""Premise W: rho^2, P_x, P_Gbar, P_eff_in at width 256 vs 512 at the same step and base lr (same data seeds)."""
import json, math
from analyzeA import full, gm, KINDS
a, b = json.load(open("A_w256.json")), json.load(open("A_w512.json"))
keys = [f"b0.{k}" for k in KINDS] + [f"b1-3.{k}" for k in KINDS] + ["head"]
for t in sorted(set(a["probes"]) & set(b["probes"]), key=int):
    print(f"\n### t = {t}  (each cell: width 256 / width 512)")
    print("| kind | rho^2 (B=8) | rho^2 (B=32) | P_x | P_Gbar (B=8) | P_Gbar (B=32) | P_eff_in | top-1 eig share |")
    print("|---|---|---|---|---|---|---|---|")
    for k in keys:
        ns = ["out"] if k == "head" else full(k)
        cells = []
        for src, which, field in [("track", None, None), ("big", "big", "rho2_pool"), ("p", "batch", "P_x_dweighted_pool"),
                                  ("p", "batch", "P_G"), ("p", "big", "P_G"), ("p", "batch", "P_eff_in_row"),
                                  ("p", "batch", "eig_share_top1")]:
            vals = []
            for r in (a, b):
                if src == "track":
                    v = [r["rho2_track"][t][n] for n in ns]
                else:
                    v = [r["probes"][t][which][n][field] for n in ns]
                vals.append(gm(v))
            cells.append(f"{vals[0]:.3g} / {vals[1]:.3g}")
        print(f"| {k} | " + " | ".join(cells) + " |")
    sa, sb = a["probes"][t]["softmax_big"], b["probes"][t]["softmax_big"]
    print(f"probe loss (B=32): {sa['loss']:.3f} / {sb['loss']:.3f}; sum pibar^2 {sa['sum_pibar2']:.3g} / {sb['sum_pibar2']:.3g}; "
          f"mean sum pi^2 {sa['mean_sum_pi2']:.3g} / {sb['mean_sum_pi2']:.3g}")
