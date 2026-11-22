"""Structure function of ln J around each seed's steepest step: S(w) = max over the zoom of |ln J(rho + w) - ln J(rho)|.
A jump gives S(w) -> const as w -> 0, a smooth steep stretch S ~ w."""
import json
from collections import defaultdict
import numpy as np
G = defaultdict(list)
for l in open("out/Zoom.jsonl"):
    r = json.loads(l)
    G[(r["case"], r["n"], r["seed"])].append(r)
agg = defaultdict(lambda: defaultdict(list))
for k, rs in sorted(G.items()):
    rs.sort(key=lambda r: r["rho_in"])
    lj = np.log([r["J"] for r in rs])
    h = rs[1]["rho_in"] - rs[0]["rho_in"]
    par = [int(r["loss"][-1] > r["loss"][-2]) for r in rs]
    out = []
    for m in (1, 2, 5, 10, 20, 40):
        if m < len(lj):
            S = float(np.max(np.abs(lj[m:] - lj[:-m])))
            agg[k[:2]][round(m * h, 6)].append(S)
            out.append(f"S({m*h:.4f})={S:.3f}")
    print(k, f"centre {rs[0]['mid']:.4f} step {h:.4f}", " ".join(out), "| last-step loss-up flag changes:", int(np.sum(np.abs(np.diff(par)))))
print("\n| case | n | seeds | " + " | ".join(f"S({w})" for w in sorted({w for v in agg.values() for w in v})) + " |")
ws = sorted({w for v in agg.values() for w in v})
for k, v in sorted(agg.items()):
    print(f"| {k[0]} | {k[1]} | {len(next(iter(v.values())))} | " + " | ".join(f"{np.mean(v[w]):.3f} ± {np.std(v[w], ddof=1):.3f}" if w in v else "-" for w in ws) + " |")
