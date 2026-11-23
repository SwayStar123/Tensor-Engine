"""Per-block seed-mean of g^2 times L^4 (flat in L and block where the L^-2 order holds)."""
import json, sys
from collections import defaultdict
import numpy as np
rows = [json.loads(l) for f in sys.argv[1].split(",") for l in open(f)]
names = sys.argv[2].split(",")
for name in names:
    by = defaultdict(list)
    for r in rows:
        g = r["g"][name]
        by[r["depth"]].append([g[k] for k in sorted(g, key=int)])
    print(name)
    for L in sorted(by):
        a = np.array(by[L]).mean(0) * L ** 4
        if len(a) > 8:      # 8 equal block ranges
            a = np.array([c.mean() for c in np.array_split(a, 8)])
        print(f"  L={L:4d} seeds {len(by[L]):3d} bulk mean {np.array(by[L])[:, 1:].mean() * L ** 4:9.3e} |", " ".join(f"{v:8.2e}" for v in a))
