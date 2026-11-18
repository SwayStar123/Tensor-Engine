"""Summarise sweeps: per arch the seed-mean curve on the 5-point half-octave block, parabola vertex (log2 lr)."""
import json, math, sys, collections
import numpy as np

def load(kind):
    rows = [json.loads(l) for l in open(f"results/{kind}.jsonl") if l.strip()]
    met = (lambda r: r.get("val_quad")) if kind in ("F3", "F4") else (lambda r: r["val"])
    d = collections.defaultdict(dict)
    for r in rows:
        v = met(r)
        d[r["arch"]].setdefault(round(2 * math.log2(r["lr"])), {})[r["seed"]] = v if v is not None and math.isfinite(v) and not r.get("diverged") else float("inf")
    return d

def summary(kind):
    out = {}
    for arch, curve in load(kind).items():
        hs = sorted(curve)
        s1 = {h: curve[h].get(1, float("inf")) for h in hs}
        b1 = min(s1, key=s1.get)
        block = [h for h in hs if abs(h - b1) <= 2 and len(curve[h]) == max(len(curve[x]) for x in hs)]
        means = {h: np.mean(list(curve[h].values())) for h in hs}
        bm = min((h for h in hs if len(curve[h]) == len(curve[b1])), key=means.get)
        nb = [h for h in (bm - 1, bm, bm + 1) if h in means and math.isfinite(means[h])]
        if len(nb) == 3:
            y = [means[h] for h in nb]
            den = y[0] - 2 * y[1] + y[2]
            vert = (bm + 0.5 * (y[0] - y[2]) / den) / 2 if den > 0 else bm / 2
        else:
            vert = bm / 2
        out[arch] = dict(best_mean=bm / 2, vertex=vert, nseeds=len(curve[bm]),
                         curve={h / 2: (round(float(means[h]), 4), len(curve[h])) for h in hs})
    return out

if __name__ == "__main__":
    for k in sys.argv[1:]:
        for a, s in sorted(summary(k).items()):
            print(k, a, "best", s["best_mean"], "vertex %.2f" % s["vertex"], "seeds", s["nseeds"])
            print("   ", " ".join(f"{h:+.1f}:{v[0]}({v[1]})" for h, v in s["curve"].items()))
