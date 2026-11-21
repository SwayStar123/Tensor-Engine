"""S2: T = 2, B = 1, exact sign: the realised map c -> J_L(c) jumps where the loss derivative at step 2 changes sign
(f_1(c) crosses the target y). M(c) = c^2 L J(c) is the law-E fixed-point function (fixed points: M = c_hat^2)."""
import sys, numpy as np
from sim import simulate, off, tr
n, L, y = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
for sd in range(3):
    print(f"seed {sd}  (n={n}, L={L}, y={y}, eta=(.5,.7))")
    for c0 in (0.25, 0.35, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.15, 1.3, 1.5, 2.0, 3.0):
        c = c0 / L
        o = simulate(n, L, c, .5, .7, 2, np.full((2, 1), y), seed=sd, rec=False)
        U = o["U"]; J = (tr(U) + off(U)) / tr(U)
        h = o["hist"]
        print(f"  cL={c0:5.2f}  F1={h[1]['F']:+.3f}  s1={'+' if h[1]['chi'][0] > 0 else '-'}  F2={o['fin']['F']:+.3f}  rho={(J-1)/(L-1):.4f}  J={J:.3f}  M=c^2 L J={c*c*L*J:.5f}", flush=True)
