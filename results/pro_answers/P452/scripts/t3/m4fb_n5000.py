"""Finite-n trend for m4fb.py at t = 0.5: n = 1250, 2500, 5000 (antithetic pairs)."""
import numpy as np
from m4fb import lion_run
e1, e2 = np.eye(2)
for n, pairs in [(1250, 16), (2500, 8), (5000, 4)]:
    vals = [0.5 * (lion_run(n, [e1, e2], e2, 0.5, 0.9, 0.99, 200 + s)[0]
                   + lion_run(n, [e1, e2], e2, 0.5, 0.9, 0.99, 200 + s, flip=True)[0]) for s in range(pairs)]
    print(f"n={n}: mean m_2 = {np.mean(vals):+.5f} +- {np.std(vals, ddof=1) / np.sqrt(pairs):.5f} (limit +0.00281)")
