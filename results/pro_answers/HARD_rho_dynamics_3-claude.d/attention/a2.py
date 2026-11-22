"""A: the Q/K-free uniform-attention network against the recursion A.1 as n grows (exact sign, one sequence).
The recursion depends on chi only through 'mean chi != 0': three chi's are run."""
import time, numpy as np, torch
from sim3 import run, embed
from rec import rec
t0 = time.time()
S, rc, q0, L, c0 = 4, .3, 1.0, 16, 1.5
par = dict(sV=1.1, sO=.9, etaV=.4, etaO=.5)
rb = (S + S * (S - 1) * rc) / S ** 2
target = rec(L, c0 / L, rb, 1.1, .9, .4 / 1.1, .5 / .9, q0)
print(f"recursion A.1: rho_1 = {target:.5f}  (L={L}, c0={c0}, rhobar_0={rb})")
for chi in ((1., 1., 1., 1.), (1., -.5, 2., 1.), (3., -1., -1., -.5)):
    for n in ((500, 1000, 2000, 4000) if chi[1] == 1. else (500, 2000)):
        r = np.array([run(n, ['a'] * L, c0 / L, embed(n, S, rc, q0, sd), chi, par, sd)[0]['rho'] for sd in range(1, 7)])
        print(f"chi={chi} (mean {np.mean(chi):+.3f}) n={n}: mean {r.mean():.4f} sd {r.std(ddof=1):.4f}  (mean - recursion)/se = {(r.mean()-target)/(r.std(ddof=1)/6**.5):+.1f}  t={time.time()-t0:.0f}s", flush=True)
