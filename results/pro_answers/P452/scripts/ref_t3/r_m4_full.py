"""Rerun the author's full n x n Lion simulation (scripts/t3/m4fb.py lion_run) at n=2500, t=0.5 with fresh pairs."""
import sys
import numpy as np
sys.path.insert(0, "../t3")
from m4fb import lion_run
e1, e2 = np.eye(2)
for n, P in [(2500, 40), (1250, 40)]:
    vals = []
    for s in range(P):
        mp = lion_run(n, [e1, e2], e2, 0.5, 0.9, 0.99, 7000 + s)[0]
        mm = lion_run(n, [e1, e2], e2, 0.5, 0.9, 0.99, 7000 + s, flip=True)[0]
        vals.append(0.5 * (mp + mm))
    vals = np.array(vals)
    print(f"author's full n x n, n={n}, t=0.5, {P} fresh antithetic pairs (seeds 7000+): {vals.mean():.6f} +- "
          f"{vals.std(ddof=1) / np.sqrt(P):.6f} (per-pair sd {vals.std(ddof=1):.5f}); closed-form limit 0.002797")
