"""Frozen (F/F.jsonl) vs trained (NUM2 C/C.jsonl) optima with analyzeC's fits; seed-paired drifts and frozen - trained."""
import itertools, json, math, sys
import numpy as np
sys.path.insert(0, "/home/user/Tensor-Engine")
from experiments.release.analyze import parabola_fit

SRC = {"frozen": "F/F.jsonl", "trained": "../NUM2/C/C.jsonl"}


def optima(path, key):
    rows = [json.loads(l) for l in open(path)]
    out = {}
    for w, s in {(r["width"], r["seed"]) for r in rows}:
        pts = sorted((r["log2_lr"], r[key]) for r in rows if r["width"] == w and r["seed"] == s)
        xs, ys = map(list, zip(*pts))
        if len(xs) < 7:
            continue
        try:
            v_par, _ = parabola_fit(xs, ys)
        except ValueError:
            v_par = math.nan
        i = int(np.argmin(ys))
        lo = min(max(0, i - 3), len(xs) - 7)
        a, b, c = np.polyfit(xs[lo:lo + 7], ys[lo:lo + 7], 2)
        out[("par", w, s)] = v_par
        out[("all", w, s)] = -b / (2 * a) if a > 0 else math.nan
        out[("min", w, s)] = min(ys)
    return out


def ms(d):
    d = [x for x in d if math.isfinite(x)]
    return (np.mean(d), np.std(d, ddof=1) / math.sqrt(len(d)) if len(d) > 1 else math.nan, len(d))


for key in ("ema_val_loss", "raw_val_loss"):
    o = {k: optima(p, key) for k, p in SRC.items()}
    for fit in ("par", "all"):
        print(f"\n### {key}, fit {fit}")
        for arm in SRC:
            per = {}
            for (f, w, s), v in o[arm].items():
                if f == fit:
                    per.setdefault(w, {})[s] = v
            print(f"{arm}: " + "; ".join(f"w{w}: " + ", ".join(f"s{s} {per[w][s]:.3f}" for s in sorted(per[w])) for w in sorted(per)))
        widths = sorted({w for arm in SRC for (f, w, s) in o[arm]})
        for w1, w2 in [p for p in itertools.combinations(widths, 2)]:
            dd = {}
            for arm in SRC:
                dd[arm] = {s: (o[arm][(fit, w2, s)] - o[arm][(fit, w1, s)]) / math.log2(w2 / w1)
                           for (f, w, s) in o[arm] if f == fit and w == w1 and (fit, w2, s) in o[arm]}
            line = f"{w1}->{w2}: " + "  ".join(f"{arm} {m:+.3f}±{e:.3f} (n={n})" for arm in SRC
                                                   for m, e, n in [ms(dd[arm].values())] if n)
            common = [s for s in dd["frozen"] if s in dd["trained"]]
            if common:
                m, e, n = ms([dd["frozen"][s] - dd["trained"][s] for s in common])
                line += f"  frozen-trained {m:+.3f}±{e:.3f} (n={n}, seed-paired)"
            print(line)
    print(f"\n### {key}: minimum grid loss per (width, seed)")
    for arm in SRC:
        print(arm, {f"w{w}s{s}": round(v, 4) for (f, w, s), v in sorted(o[arm].items()) if f == "min"})
