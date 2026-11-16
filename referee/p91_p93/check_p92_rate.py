"""P92 (3.3)-(3.5) in practice: how small the floor must be before J_delta reaches the ray-average limit, and the rank-one
log slope (4.2) at floors far below t* = 0.0041 (the first zero of q')."""
import numpy as np
from jac import dphi, ray_average, lmin

rng = np.random.default_rng(921)


def j_delta(F, shape, delta, N):
    d = F.shape[0]
    g = rng.standard_normal((N, F.shape[1])) @ F.T + np.sqrt(delta) * rng.standard_normal((N, d))
    D = dphi(g.reshape(N, *shape), rel=1e-7)
    return D.mean(0), D.std(0).max() / np.sqrt(N)


for shape, k in (((4, 4), 2), ((4, 4), 3)):
    d = shape[0] * shape[1]
    F = rng.standard_normal((d, k)) / np.sqrt(d)
    tr = np.trace(F.T @ F)
    J0 = ray_average(F, shape, 40000, rng)
    print(f"{shape} k={k}: J_0 lmin {lmin(J0):+.3f}")
    for rel in (1e-4, 1e-6, 1e-8, 1e-10, 1e-12):
        Jd, se = j_delta(F, shape, rel * tr / d, 200000)
        print(f"  floor/(tr/d)={rel:g} (floor rms / signal rms {np.sqrt(rel):.0e}): |J_d - J_0| = "
              f"{np.linalg.norm(Jd - J0, 2):.3f} (se {se:.3f}), lmin {lmin(Jd):+.3f}", flush=True)

shape = (3, 3)
A_ = rng.standard_normal(shape)
A_ /= np.linalg.norm(A_)
Dhat = dphi(A_[None], rel=1e-7)[0]
P = np.eye(9) - np.outer(A_.ravel(), A_.ravel())
pred = P @ Dhat @ P / np.sqrt(2 * np.pi)
J = {dl: j_delta(A_.ravel()[:, None], shape, dl, 400000)[0] for dl in (1e-8, 1e-12, 1e-16)}
for d1, d2 in ((1e-8, 1e-12), (1e-12, 1e-16)):
    slope = P @ (J[d2] - J[d1]) @ P / np.log(d1 / d2)
    print(f"rank one 3x3: log-slope over delta {d1:g}->{d2:g}: rel. error vs (4.2) "
          f"{np.linalg.norm(slope - pred, 2) / np.linalg.norm(pred, 2):.3f}")
