import numpy as np
from e1 import run
for (name, cf) in (("c=2/L", lambda L: 2.0 / L), ("c=L^-1/2", lambda L: L ** -0.5)):
    for (e1, e2) in ((0.0, 0.7), (0.5, 0.7)):
        for L in (8, 16):
            rs = [run(1500, L, cf(L), e1, e2, 1.0, sd) for sd in range(3)]
            f = lambda k: " ".join(f"{r[k]:+.4f}" for r in rs)
            print(f"{name} eta=({e1},{e2}) L={L}: F1 {rs[0]['F1']:+.3f} | Cmeas {f('Cmeas')} | Cpred {f('Cpred')} | top term only {f('top_only')}", flush=True)
