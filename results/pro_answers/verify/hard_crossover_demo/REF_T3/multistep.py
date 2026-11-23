"""Base-lr optimum after T in {1, 10, 100} sign steps on fresh batches, per width (toy.py). Common random numbers:
same init and batch stream for every lr of a seed. Optimum: parabola through the 3 grid points around the
seed-mean minimum (in log2 eta0)."""
import math, sys, json, time
import numpy as np
from toy import Toy
V = int(sys.argv[1]); n = int(sys.argv[2]); zipf = sys.argv[3] == "zipf"
lo, hi, step = float(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])
seeds = int(sys.argv[7]) if len(sys.argv) > 7 else 3
HS = (1, 10, 100)
grid = np.arange(lo, hi + 1e-9, step)
L = np.zeros((seeds, len(grid), len(HS)))
t0 = time.time()
for s in range(seeds):
    for k, lg in enumerate(grid):
        t = Toy(n, V, zipf=zipf, seed=s)
        for st in range(1, HS[-1] + 1):
            t.step(*t.batch(), 2.0**lg)
            if st in HS:
                L[s, k, HS.index(st)] = t.pop_loss()
L0 = Toy(n, V, zipf=zipf, seed=0).pop_loss()
out = {"V": V, "n": n, "zipf": zipf, "grid": grid.tolist(), "L": L.tolist(), "L0": L0}
m = L.mean(0)
for h, T in enumerate(HS):
    i = int(np.argmin(m[:, h]))
    if 0 < i < len(grid) - 1:
        y0, y1, y2 = m[i-1, h], m[i, h], m[i+1, h]
        opt = grid[i] + step*0.5*(y0 - y2)/(y0 - 2*y1 + y2)
    else:
        opt = float("nan")
    per_seed = []
    for s in range(seeds):
        j = int(np.argmin(L[s, :, h]))
        if 0 < j < len(grid) - 1:
            y0, y1, y2 = L[s, j-1, h], L[s, j, h], L[s, j+1, h]
            per_seed.append(grid[j] + step*0.5*(y0 - y2)/(y0 - 2*y1 + y2))
    out[f"opt{T}"] = opt
    out[f"opt{T}_seeds"] = per_seed
    print(f"V {V} n {n} T {T}: log2 eta0* {opt:+.3f} (edge={i in (0, len(grid)-1)}) seeds {[round(v,2) for v in per_seed]} min loss {m[i,h]:.5f} L0 {L0:.5f}")
print(f"time {time.time()-t0:.0f}s")
json.dump(out, open(f"ms_V{V}_n{n}_{'zipf' if zipf else 'uni'}.json", "w"))
