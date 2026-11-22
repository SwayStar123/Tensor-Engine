"""Do the steep steps sit at changes of the batch-loss up/down pattern (training-oscillation phase)?"""
import json, glob, sys
from collections import defaultdict
import numpy as np
rows = [json.loads(l) for f in sorted(glob.glob("out/p[0-9].jsonl")) for l in open(f)]
G = defaultdict(list)
for r in rows:
    if r["opt"] == "sign":
        G[(r["case"], r["n"], r["seed"])].append(r)
agg = defaultdict(list)
for k, rs in sorted(G.items()):
    rs.sort(key=lambda r: r["c"])
    L = 32 if k[0] == "E" else 16
    lj = np.log([r["J"] for r in rs])
    x = np.log([r["c"] for r in rs])
    pat = ["".join("u" if b > a else "d" for a, b in zip(r["loss"][:-1], r["loss"][1:])) for r in rs]
    rev = [sum(v < 0 for v in r["agree"]) for r in rs]
    ch = np.array([a != b for a, b in zip(pat[:-1], pat[1:])])
    d = np.abs(np.diff(lj))
    jj = np.diff(lj) / np.diff(x)
    top = np.argsort(-d)[:3]
    agg[k[:2]].append(dict(nch=int(ch.sum()), top_at=float(np.mean(ch[top])), d_ch=float(d[ch].mean()) if ch.any() else float("nan"), d_no=float(d[~ch].mean()),
                           osc=float(np.mean([v >= 1 for v in rev])), j2=int(np.sum(np.abs(jj) > 2)), j2_ch=int(np.sum((np.abs(jj) > 2) & ch)),
                           amax=max(max(r["alpha"]) for r in rs)))
    if "-v" in sys.argv:
        print(k, "pattern changes", int(ch.sum()), "of", len(ch), "steps; 3 steepest at a change:", [bool(ch[i]) for i in top], f"mean |dlnJ| at change {d[ch].mean() if ch.any() else 0:.4f} elsewhere {d[~ch].mean():.4f}; share of grid with a reversed step {np.mean([v >= 1 for v in rev]):.2f}")
print("| case | n | seeds | loss-pattern changes per seed | share of the 3 steepest steps that sit at a change | mean abs step of ln J at a change | elsewhere | steps with abs j > 2: at a change / all | share of grid with >= 1 reversed step | max alpha_t over grid and steps |")
print("|" + "---|" * 10)
for k, v in sorted(agg.items()):
    f = lambda key: np.array([a[key] for a in v], float)
    print(f"| {k[0]} | {k[1]} | {len(v)} | {f('nch').mean():.1f} ± {f('nch').std(ddof=1) if len(v) > 1 else 0:.1f} | {f('top_at').mean():.2f} | {np.nanmean(f('d_ch')):.4f} | {f('d_no').mean():.4f} | {int(f('j2_ch').sum())} / {int(f('j2').sum())} | {f('osc').mean():.2f} | {f('amax').max():.2f} |")
