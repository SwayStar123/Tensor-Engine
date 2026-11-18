"""Sweep summaries: per (kind, variant) the seed-mean curve, the referee's optimum (parabola vertex through the best
seed-mean half-octave point and its two neighbours, log2 lr), each seed's own vertex on the same block, and their
standard error. Usage: python analyze.py KIND [KIND ...]  (prints; `summary` is imported by report scripts)."""
import collections
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load(kind, dirs=(os.path.join(HERE, "results"),)):
    d = collections.defaultdict(lambda: collections.defaultdict(dict))
    lines = [line for r in dirs if os.path.exists(os.path.join(r, f"{kind}.jsonl"))
             for line in open(os.path.join(r, f"{kind}.jsonl"))]
    for line in lines:
        if not line.strip():
            continue
        r = json.loads(line)
        v = r.get("val_quad", r["val"]) if kind == "F3B" else r["val"]
        ok = v is not None and math.isfinite(v) and not r.get("diverged")
        d[r["arch"]][round(2 * math.log2(r["lr"]))][r["seed"]] = v if ok else float("inf")
    return d


def vertex(curve, centre):
    """Parabola vertex (log2 lr) through centre-1, centre, centre+1 (half-octave units) of {h: value}."""
    nb = [curve.get(h, float("inf")) for h in (centre - 1, centre, centre + 1)]
    if not all(math.isfinite(y) for y in nb):
        return centre / 2
    den = nb[0] - 2 * nb[1] + nb[2]
    return (centre + 0.5 * (nb[0] - nb[2]) / den) / 2 if den > 0 else centre / 2


def summary(kind, dirs=(os.path.join(HERE, "results"),)):
    out = {}
    for arch, curve in load(kind, dirs).items():
        hs = sorted(curve)
        nmax = max(len(curve[h]) for h in hs)
        means = {h: float(np.mean(list(curve[h].values()))) for h in hs}
        full = [h for h in hs if len(curve[h]) == nmax]
        bm = min(full, key=means.get)
        seeds = sorted({s for h in full for s in curve[h]})
        per_seed = []
        if nmax > 1:
            for s in seeds:
                c = {h: curve[h][s] for h in full if s in curve[h]}
                per_seed.append(vertex(c, min(c, key=c.get)))
        out[arch] = dict(vertex=vertex({h: means[h] for h in full}, bm), best=bm / 2, nseeds=nmax,
                         per_seed=per_seed,
                         se=float(np.std(per_seed, ddof=1) / math.sqrt(len(per_seed))) if len(per_seed) > 1 else None,
                         val_at_best=means[bm],
                         curve={h / 2: (round(means[h], 4), len(curve[h])) for h in hs})
    return out


if __name__ == "__main__":
    for k in sys.argv[1:]:
        for a, s in sorted(summary(k).items()):
            se = f"±{s['se']:.2f}" if s["se"] is not None else ""
            ps = " ".join(f"{v:.2f}" for v in s["per_seed"])
            print(f"{k:5s} {a:11s} vertex {s['vertex']:6.2f} {se:6s} best {s['best']:5.1f} seeds {s['nseeds']} "
                  f"[{ps}]  val {s['val_at_best']:.4f}")
            print("     ", " ".join(f"{h:+.1f}:{v[0]}({v[1]})" for h, v in s["curve"].items()))
