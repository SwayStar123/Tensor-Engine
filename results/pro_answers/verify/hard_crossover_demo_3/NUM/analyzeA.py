"""Task A tables from A.jsonl (+ round-2 C.jsonl shared-lr points, bit-identical harness). Paired per seed."""
import json, sys
import numpy as np

SP = "<scratch>"
CLASSES = ("Q0", "M0", "E", "R", "H", "G")
L = {}
for r in map(json.loads, open("A.jsonl")):
    for k in ("ema", "raw"):
        L[(k, r["width"], r["seed"], r["e"], r["cls"], r["a"])] = r[f"{k}_val_loss"]
for r in map(json.loads, open(f"{SP}/work2/NUM2/C/C.jsonl")):
    for k in ("ema", "raw"):
        L.setdefault((k, r["width"], r["seed"], r["log2_lr"] + 8, "-", 0.0), r[f"{k}_val_loss"])
for r in map(json.loads, open("A.jsonl")):     # a=0 perturbation of any class = shared-lr point
    if r["a"] == 0:
        for k in ("ema", "raw"):
            L.setdefault((k, r["width"], r["seed"], r["e"], "-", 0.0), r[f"{k}_val_loss"])


def ms(v):
    v = np.array([x for x in v if x is not None and np.isfinite(x)])
    if len(v) == 0:
        return "—"
    se = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float("nan")
    return f"{v.mean():+.4f} ± {se:.4f} (n={len(v)})"


def get(*k):
    return L.get(k)


for k in ("ema", "raw"):
    for w in sorted({key[1] for key in L}):
        seeds = sorted({key[2] for key in L if key[1] == w and key[4] != "-"})
        if not seeds:
            continue
        print(f"\n== {k} width {w} seeds {seeds}")
        kaps = {}
        for h in (0.5, 1.0):
            kaps[h] = {}
            for s in seeds:
                c, p, m = get(k, w, s, 0.0, "-", 0.0), get(k, w, s, h, "-", 0.0), get(k, w, s, -h, "-", 0.0)
                if None not in (c, p, m):
                    kaps[h][s] = (p + m - 2 * c) / h ** 2
            if kaps[h]:
                print(f"h={h} kappa d2L/d(log2 eta)^2:", ms(kaps[h].values()), {s: round(v, 4) for s, v in kaps[h].items()})
                print(f"h={h} dL/dlog2 eta (shared):", ms([(get(k, w, s, h, "-", 0.0) - get(k, w, s, -h, "-", 0.0)) / (2 * h)
                                                    for s in kaps[h]]))
        kfit = {}
        for s in seeds:
            pts = sorted((key[3], v) for key, v in L.items() if key[0] == k and key[1] == w and key[2] == s
                         and key[4] == "-" and abs(key[3]) <= 1 and v is not None)
            if len(pts) >= 4:
                x, y = map(np.array, zip(*pts))
                c2, c1, c0 = np.polyfit(x, y, 2)
                kfit[s] = 2 * c2
                print(f"  seed {s}: quadratic fit over e in {[float(v) for v in x]}: kappa {2 * c2:+.4f} slope {c1:+.4f} "
                      f"resid sd {np.std(y - np.polyval([c2, c1, c0], x), ddof=3):.4f}")
        if kfit:
            print("kappa from quadratic fit:", ms(kfit.values()))
        kaps["fit"] = kfit
        kap = kaps[0.5]
        rsum = {s: 0.0 for s in seeds}
        complete = {s: True for s in seeds}
        for c in CLASSES:
            for h in (0.5, 1.0):
                rc, gc, dc, wc = [], [], [], []
                for s in seeds:
                    q = [get(k, w, s, h, c, h), get(k, w, s, h, c, -h), get(k, w, s, -h, c, h), get(k, w, s, -h, c, -h)]
                    if None not in q:
                        rc.append((q[0] - q[1] - q[2] + q[3]) / (4 * h * h))
                        if h == 0.5:
                            rsum[s] += rc[-1]
                        if s in kaps[h]:
                            wc.append(rc[-1] / kaps[h][s])
                    elif h == 0.5:
                        complete[s] = False
                    d = [get(k, w, s, 0.0, c, h), get(k, w, s, 0.0, c, -h), get(k, w, s, 0.0, "-", 0.0)]
                    if None not in d:
                        gc.append((d[0] - d[1]) / (2 * h))
                        dc.append((d[0] + d[1] - 2 * d[2]) / h ** 2)
                if rc or gc:
                    rbar = np.mean(rc) if rc else np.nan
                    kbar = np.mean(list(kaps[h].values())) if kaps[h] else np.nan
                    kf = np.mean(list(kfit.values())) if kfit else np.nan
                    rs = [s for s in seeds if None not in [get(k, w, s, sg * h, c, sa * h) for sg in (1, -1) for sa in (1, -1)]
                          and s in kfit]
                    jk = ""
                    if len(rs) >= 3:
                        rv = {s: v for s, v in zip(rs, rc)} if len(rs) == len(rc) else None
                        if rv:
                            loo = np.array([np.mean([rv[t] for t in rs if t != u]) / np.mean([kfit[t] for t in rs if t != u])
                                            for u in rs])
                            jse = np.sqrt((len(rs) - 1) / len(rs) * ((loo - loo.mean()) ** 2).sum())
                            jk = f" | w_c (fit) jackknife s.e. {jse:.3f}"
                    if dc and kfit:
                        jk += f" | PSD bound sqrt(d2_c/kappa_fit) {np.sqrt(max(np.mean(dc), 0) / kf):.3f}"
                    print(f"{c:3s} h={h}: r_c {ms(rc)} | mean r/mean kappa_fit {rbar / kf:+.3f}{jk} | w_c=mean r/mean kappa {rbar / kbar:+.3f} | per-seed r/kappa {ms(wc)}"
                          f" | g_c {ms(gc)} | d2_c {ms(dc)} | raw r per seed {[round(x, 4) for x in rc]}")
        full = [s for s in seeds if complete[s] and s in kap]
        if full:
            print("sum_c r_c - kappa (paired):", ms([rsum[s] - kap[s] for s in full]),
                  "sum_c w_c:", ms([rsum[s] / kap[s] for s in full]))

print("\n== aligned gain shares (centre runs)")
for r in map(json.loads, open("A.jsonl")):
    if "gain" in r:
        tot = sum(r["gain"].values())
        print(r["width"], r["seed"], f"total {tot:.3f}", {c: round(v / tot, 4) for c, v in r["gain"].items()})
