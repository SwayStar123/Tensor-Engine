"""Tables for Q1 from out/q1_*.jsonl."""
import json, glob, sys
from collections import defaultdict
import numpy as np
rows = [json.loads(l) for f in sorted(glob.glob("out/q1_*.jsonl")) for l in open(f)]
G = defaultdict(list)
for r in rows:
    if r["tag"] != "solve":
        G[(r["case"], r["tag"], r["n"], r["seed"], r["B"], r["dseed"])].append(r)
FAIL = {"A": 2, "E": 1, "B": 1, "C": 1, "D": 0}
verbose = len(sys.argv) > 1


def summ(rs, key="rho"):
    x = np.array([r["rho_in"] for r in rs])
    y = np.array([r[key] for r in rs])
    g = y - x
    cr = []
    for i in range(len(x) - 1):
        if g[i] == 0 or g[i] * g[i + 1] < 0:
            root = x[i] + (x[i + 1] - x[i]) * g[i] / (g[i] - g[i + 1])
            cr.append((root, (y[i + 1] - y[i]) / (x[i + 1] - x[i])))
    dy = np.diff(y)
    # global slope around the crossing region: least squares over the whole grid
    return cr, float(np.max(np.abs(dy))), float(np.polyfit(x, y, 1)[0]), float(np.std(dy - np.mean(dy)))


for k in sorted(G, key=str):
    rs = sorted(G[k], key=lambda r: r["rho_in"])
    if len(rs) < 3:
        continue
    case, tag, n, seed, B, ds = k
    out = []
    for key in ("rho", "rho_big", "rho_train"):
        cr, mj, sl, rough = summ(rs, key)
        out.append(f"{key}: roots " + ",".join(f"{a:.4f}(F'={b:+.2f})" for a, b in cr) + f" maxjump {mj:.4f} lsq-slope {sl:+.2f} rough {rough:.4f}")
    print(f"{case} {tag} n={n} seed={seed}{'*' if FAIL[case]==seed else ''} B={B} ds={ds} h={rs[1]['rho_in']-rs[0]['rho_in']:.4f} | " + " | ".join(out))
    if verbose and (FAIL[case] == seed or tag != "grid"):
        print("   rho_in  F(P=64) F(P=512) F(train) | last-step agree | final train-slope | eff1 eff2 | losses")
        for r in rs:
            print(f"   {r['rho_in']:.4f}  {r['rho']:.4f}  {r['rho_big']:.4f}  {r['rho_train']:.4f} | " + " ".join(f"{a:+.2f}" for a in r["agree"][-4:])
                  + f" | {r['tslope'][-1]:.2f} | {r['eff1']:.2f} {r['eff2']:.2f} | " + " ".join(f"{a:.2f}" for a in r["loss"][-5:]))
for r in rows:
    if r["tag"] == "solve":
        b = r["bis"]
        print(f"solve {r['case']} n={r['n']} seed={r['seed']}: g(0)={r['g0']:+.4f} g(1)={r['g1']:+.4f} bisection root {b[-1][0]:.5f} (residual {b[-1][1]:+.5f}); damped: " + " ".join(f"{v:.4f}" for v in r["damped"][-5:]))
print("\nseed-averaged map (grid runs), per case and n: rho_in, mean F over seeds (P=512 probe), sd")
for case in "AEBCD":
    for n in sorted({k[2] for k in G if k[0] == case and k[1] == "grid"}):
        ks = [k for k in G if k[0] == case and k[1] == "grid" and k[2] == n]
        xs = sorted({round(r["rho_in"], 5) for k in ks for r in G[k]})
        tab = {x: [r["rho_big"] for k in ks for r in G[k] if round(r["rho_in"], 5) == x] for x in xs}
        xs = [x for x in xs if len(tab[x]) == len(ks)]
        if len(xs) < 3:
            continue
        m = np.array([np.mean(tab[x]) for x in xs])
        sd = np.array([np.std(tab[x], ddof=1) if len(ks) > 1 else 0 for x in xs])
        g = m - np.array(xs)
        cr = [(xs[i] + (xs[i + 1] - xs[i]) * g[i] / (g[i] - g[i + 1]), (m[i + 1] - m[i]) / (xs[i + 1] - xs[i])) for i in range(len(xs) - 1) if g[i] * g[i + 1] < 0]
        print(f"{case} n={n} seeds={len(ks)}: roots " + ",".join(f"{a:.4f}(F'={b:+.2f})" for a, b in cr) + f"; max |slope| on grid {np.max(np.abs(np.diff(m) / np.diff(xs))):.2f}; mean seed sd {sd.mean():.4f}")
        if verbose:
            print("   " + " ".join(f"{x:.3f}:{v:.4f}" for x, v in zip(xs, m)))
