"""Slopes per doubling of a hyper-connection parameter's gradient along depth from sweep.py's rows.

check : the release check's statistic (per seed: mean over blocks of the per-block mean square; mean over seeds of the
        per-seed log-slope / 2, se over seeds)  [validate.fit]
ens   : slope of log sqrt(seed-mean of the same quantity) (no Jensen shift), se by bootstrap over seeds
live  : ens over the blocks whose gradient is not the copy null (block 0 of enc.attn dropped)
"""
import json, sys
from collections import defaultdict
import numpy as np

rows = [json.loads(l) for f in sys.argv[1].split(",") for l in open(f)]
names = sys.argv[2].split(",")
windows = [tuple(int(x) for x in w.split("-")) for w in sys.argv[3].split(",")]
nseeds = int(sys.argv[4]) if len(sys.argv) > 4 else None
data = defaultdict(dict)        # name -> depth -> seeds x blocks
for r in rows:
    for name, g in r["g"].items():
        data[name].setdefault(r["depth"], {})[r["seed"]] = [g[k] for k in sorted(g, key=int)]
rng = np.random.default_rng(0)


def slope(x, y):
    return float(np.polyfit(x, y, 1)[0])


def stats(name, depths, drop_null):
    seeds = sorted(set.intersection(*(set(data[name][L]) for L in depths)))[:nseeds]
    per = np.array([[np.mean(data[name][L][s][1 if drop_null else 0:]) for s in seeds] for L in depths])  # depth x seed
    x = np.log2(depths)
    w = (x - x.mean()) / ((x - x.mean()) ** 2).sum()
    each = (w[:, None] * np.log2(per)).sum(0) / 2
    ens = slope(x, np.log2(per.mean(1)) / 2)
    boot = [slope(x, np.log2(per[:, i].mean(1)) / 2) for i in rng.integers(0, len(seeds), (400, len(seeds)))]
    return len(seeds), each.mean(), each.std(ddof=1) / len(seeds) ** .5, ens, float(np.std(boot))


for name in names:
    print(name)
    for lo, hi in windows:
        depths = [L for L in sorted(data[name]) if lo <= L <= hi]
        n, c, cse, e, ese = stats(name, depths, False)
        line = f"  depths {depths} seeds {n}: check {c:+.2f} se {cse:.3f} | ens {e:+.2f} se {ese:.3f}"
        if name == "enc.attn.alpha_pre" or "--live" in sys.argv:
            n, c, cse, e, ese = stats(name, depths, True)
            line += f" | block 0 dropped: check {c:+.2f} se {cse:.3f}, ens {e:+.2f} se {ese:.3f}"
        print(line)
