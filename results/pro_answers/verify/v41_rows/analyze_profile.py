"""Tables from `block_profile.py` pickles: per-block law, pooled row, walk identity, parts.

    python analyze_profile.py PKL ...
"""
import pickle
import sys
from collections import defaultdict

import numpy as np

rows = [row for path in sys.argv[1:] for row in pickle.load(open(path, "rb"))]
depths = sorted({r["depth"] for r in rows})
has = defaultdict(set)
for r in rows:
    has[r["depth"]].add(r["seed"])
names = sorted({r["name"] for r in rows})
by = defaultdict(dict)
for r in rows:
    by[r["name"], r["depth"], r["seed"]][r["block"]] = r


def slopes(values, xs):
    """Per-seed least-squares slopes of log(values) (depths x seeds) over log(xs): `validate.seed_slopes`."""
    x = np.log(np.array(xs, dtype=float))
    w = (x - x.mean()) / ((x - x.mean()) ** 2).sum()
    return (w[:, None] * np.log(np.asarray(values))).sum(0)


def report(label, values, xs):
    s = slopes(values, xs)
    print(f"  {label:34s} slope {s.mean():+.3f} se {s.std(ddof=1) / np.sqrt(len(s)):.3f}  (depths {xs[0]}..{xs[-1]}, "
          f"{len(s)} seeds)")


def stat(name, pick, key="G", power=0.5, xs=depths):
    """(depths x seeds) of the picked blocks' mean of ``key`` (a mean square), to ``power``, over the seeds run at
    every depth of ``xs``."""
    seeds = sorted(set.intersection(*(has[L] for L in xs)))
    return [[np.mean([by[name, L, s][b][key] for b in pick(L)]) ** power for s in seeds] for L in xs]


print("identities (max over rows): G = <X_j, g_k>", max(r["identity"] / r["G"] for r in rows),
      "| n Gbar = -sum of later write alignments", max(r["walk_identity"] / r["BG"] for r in rows),
      "| mean-mean share of G min", min(r["mm"] / r["G"] for r in rows))
print("deviation / stream rms, max", max((r["dev"] / r["X"]) ** .5 for r in rows))
windows = [w for w in (depths, [L for L in depths if 4 <= L <= 32], [L for L in depths if 8 <= L <= 32],
                       [L for L in depths if L >= 8], [L for L in depths if L <= 8]) if len(w) >= 3]
windows = [list(w) for w in dict.fromkeys(map(tuple, windows))]
for name in names:
    print(name)
    for xs in windows:
        report("pooled over blocks (the check's)", stat(name, lambda L: range(L), xs=xs), xs)
    for xs in windows[:2]:
        report("middle block L/2", stat(name, lambda L: [L // 2], xs=xs), xs)
        report("last block", stat(name, lambda L: [L - 1], xs=xs), xs)
        report("first block", stat(name, lambda L: [0], xs=xs), xs)
        report("write alignment w, all blocks", stat(name, lambda L: range(L), "w", xs=xs), xs)
        report("write alignment w, last block", stat(name, lambda L: [L - 1], "w", xs=xs), xs)
        report("stream cotangent g, all blocks", stat(name, lambda L: range(L), "g", xs=xs), xs)
        report("walk / independent sum", stat(name, lambda L: range(L), "later", xs=xs), xs)
        report("independent sum of later w^2", stat(name, lambda L: range(L), "later_independent", xs=xs), xs)
print("per-depth seed-mean values: pooled rms G | L^2 mean ms(w) | later / independent")
for name in names:
    for L in depths:
        g = np.mean(stat(name, lambda L: range(L), xs=[L])[0])
        w = np.mean(stat(name, lambda L: range(L), "w", 1, xs=[L])[0]) * L * L
        ratio = np.mean([by[name, L, s][b]["later"] / by[name, L, s][b]["later_independent"]
                         for s in sorted(has[L]) for b in range(L)])
        print(f"  {name:11s} L={L:3d}  G {g:.4f}  L^2 w^2 {w:8.3f}  later/indep {ratio:.3f}")
