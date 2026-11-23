"""train.py's rows: per step, the ensemble slope per doubling (analyze.py's `ens`, bootstrap se over seeds) of each
read-gate gradient along depth, block 0 of enc.attn (the copy null) dropped and reported apart."""
import json, sys
from collections import defaultdict
import numpy as np

rows = [json.loads(l) for l in open(sys.argv[1])]
windows = [tuple(int(x) for x in w.split("-")) for w in sys.argv[2].split(",")]
rng = np.random.default_rng(0)
data = defaultdict(dict)        # (step, name) -> depth -> seed -> blocks
moved = defaultdict(list)
for r in rows:
    for name, g in r["g"].items():
        data[r["step"], name].setdefault(r["depth"], {})[r["seed"]] = [g[k] for k in sorted(g, key=int)]
    for kind, a in r["alpha"].items():
        moved[r["step"]] += [abs(v - 0.01) / 0.01 for v in a.values()]
for (step, name), by in sorted(data.items()):
    null = name.startswith("enc.attn")
    line = f"step {step:2d} {name:18s}"
    for lo, hi in windows:
        depths = [L for L in sorted(by) if lo <= L <= hi]
        seeds = sorted(set.intersection(*(set(by[L]) for L in depths)))
        per = np.array([[np.mean(by[L][s][1 if null else 0:]) for s in seeds] for L in depths])
        x = np.log2(depths)
        slope = lambda p: float(np.polyfit(x, np.log2(p.mean(1)) / 2, 1)[0])
        boot = [slope(per[:, i]) for i in rng.integers(0, len(seeds), (400, len(seeds)))]
        line += f" | {depths[0]}-{depths[-1]} ({len(seeds)} seeds): {slope(per):+.2f} se {np.std(boot):.3f}"
    if null:
        ratio = np.mean([by[L][s][0] / np.mean(by[L][s][1:]) for L in by for s in by[L]])
        line += f" | block 0 / live mean square {ratio:.1e}"
    print(line)
for step, v in sorted(moved.items()):
    print(f"step {step:2d}: |alpha_pre - 0.01| / 0.01 mean {np.mean(v):.3f}")
print("L^4 x seed-mean of the live blocks' g^2 (flat in L at L^-2; x4 per doubling at L^-1):")
for (step, name), by in sorted(data.items()):
    first = 1 if name.startswith("enc.attn") else 0
    print(f"step {step:2d} {name:18s}", " ".join(
        f"L={L}: {np.mean([np.mean(v[first:]) for v in by[L].values()]) * L ** 4:.2e} ({len(by[L])})" for L in sorted(by)))
