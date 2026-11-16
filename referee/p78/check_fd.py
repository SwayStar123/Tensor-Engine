"""rho_0 when the expert width grows with the stream (F = D), against c(F)/D of eq. (30) at fixed F."""
import sys
from sim import b1_cfg, run

V, P, k, kappa = 4, 4, 2, 0.5
for D in map(int, sys.argv[2:]):
    F = D // int(sys.argv[1])
    r = run(b1_cfg(D, V, P, k, kappa, F), 3000, rb=True, start=5000)
    print(f"D={D} F={F}", *(f"{key}: rho={m:+.4f} +- {s:.4f}" for key, (m, s) in r.items()), flush=True)
