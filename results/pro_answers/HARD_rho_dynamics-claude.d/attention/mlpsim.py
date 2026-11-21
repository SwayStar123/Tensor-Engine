"""Finite-n check of the deterministic fixed-L recursion and the ODE (MLP stack, T=1, B=1, probe=train, c=c0/L)."""
import sys
sys.path.insert(0, "../th1")
import numpy as np
from limit_t1 import finite, rho
from mlp import recursion, ode
s1, s2, q0 = 1.2, 1.3, 1.0
n = int(sys.argv[1])
for (L, c0, e1, e2) in ((16, 2.0, .5, .7), (16, 1.0, .2, .2), (16, 1.0, 1.5, 1.5), (32, 2.0, .5, .7)):
    rec = recursion(L, c0 / L, s1, s2, e1, e2, q0)
    fin = [rho(finite(n, L, c0 / L, s1, s2, e1, e2, q0, sd)["G"]) for sd in (1, 2, 3)]
    print(f"L={L} c0={c0} eta=({e1},{e2}): ODE {ode(c0, s1, s2, e1, e2, q0, m=400)[0]:.5f}  recursion(L) {rec['rho']:.5f}  finite n={n}: "
          f"{[round(x, 5) for x in fin]} mean {np.mean(fin):.5f}", flush=True)
