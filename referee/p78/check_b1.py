"""B1: D * rho_0(D) of the executed raw-stream model against c of eq. (30); plus the exact-zero null (19)."""
import sys
from sim import b1_cfg, run

V, P, k, kappa, F = 4, 4, 2, 0.5, 4
mode = sys.argv[1]
if mode == "null":           # P = 1, V = 2, E frozen: rho_0 = 0 exactly (answer eq. 19); 20 replications of 500 seeds
    for rep in range(20):
        r = run(b1_cfg(64, 2, 1, 2, 0.5, 4, frozen_E=True), 500, rb=True, start=10 ** 6 + 500 * rep)
        print("null", rep, *(f"{key}: {m:+.5f} +- {s:.5f} z={m / s:+.2f}" for key, (m, s) in r.items()), flush=True)
else:
    for D in map(int, sys.argv[2:]):
        r = run(b1_cfg(D, V, P, k, kappa, F, frozen_E=(mode == "frozen"), stream="norm" if mode == "norm" else "raw"),
                4000, rb=True)
        print(mode, D, *(f"{key}: D*rho={D * m:+.4f} +- {D * s:.4f}" for key, (m, s) in r.items()), flush=True)
