"""B2 / C: fixed D = 2, P = 4, V = 4, F = 2, kappa = 1/2, unit-scale B1 variances; rho_0(k) with E trained (raw) and
frozen. The answer: frozen -> 0 (bound O(k^-1/4)); trained raw -> rho_inf >= 0, possibly > 0."""
import sys
from sim import b1_cfg, run

for k in map(int, sys.argv[2:]):
    m, s = run(b1_cfg(2, 4, 4, k, 0.5, 2, frozen_E=(sys.argv[1] == "frozen")), 3000, start=20000)[0.0]
    print(sys.argv[1], f"k={k} rho_0={m:+.4f} +- {s:.4f} rho(k-1)={m * (k - 1):+.2f} +- {s * (k - 1):.2f}", flush=True)
