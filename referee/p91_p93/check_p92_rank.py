"""P92 §5 / prompt target 2: is there a rank threshold k0 < k1 for generic F? F has iid N(0,1) entries (columns are
iid Gaussian matrices). For each (shape, k), several draws of F; J_0 = e_k1 E_w D Phi_0(F w) by W sphere samples; the
least eigenvalue of sym J_0 (full) and of its compression to range(F)^perp, in units of 1/sigma_rms, with the split-half
spread as the error. A draw counts as negative only when both halves are negative."""
import sys
import numpy as np
from jac import ray_average, lmin

rng = np.random.default_rng(922)
shapes = {"4x4": (4, 4), "8x8": (8, 8), "6x10": (6, 10), "16x16": (16, 16), "4x32": (4, 32)}
sel = sys.argv[1].split(",") if len(sys.argv) > 1 else list(shapes)
for name in sel:
    shape = shapes[name]
    d = shape[0] * shape[1]
    W = 4000 if d <= 64 else 1500
    draws = 8 if d <= 64 else 5
    for k in (2, 3, 4, 6, 8, 16, 31):
        if k >= d:
            continue
        neg_full = neg_perp = 0
        rows = []
        for _ in range(draws):
            F = rng.standard_normal((d, k))
            rms = np.sqrt((F ** 2).sum())
            J, J1, J2 = (x * rms for x in ray_average(F, shape, W, rng, halves=True))
            Qb = np.linalg.qr(F)[0]
            P = np.eye(d) - Qb @ Qb.T
            Pb = np.linalg.svd(P)[0][:, : d - k]
            lf = [lmin(x) for x in (J, J1, J2)]
            lp = [lmin(Pb.T @ x @ Pb) for x in (J, J1, J2)]
            neg_full += max(lf[1], lf[2]) < 0
            neg_perp += max(lp[1], lp[2]) < 0
            rows.append(f"{lf[0]:+.2f}[{lf[1]:+.2f},{lf[2]:+.2f}]")
        print(f"{name} k={k:>2}: full indefinite {neg_full}/{draws}, perp indefinite {neg_perp}/{draws}; "
              f"lmin*rms: {' '.join(rows)}", flush=True)
