"""P92 (4.2): rank-one log slope with the longitudinal coordinate integrated by quadrature (no 1/|z| Monte Carlo noise).
G = z A + sqrt(delta) Y; for each Y draw, integrate D Phi_0 over z on a log grid; slope between delta values."""
import numpy as np
from jac import dphi

rng = np.random.default_rng(923)
shape = (3, 3)
A_ = rng.standard_normal(shape)
A_ /= np.linalg.norm(A_)
a = A_.ravel()
P = np.eye(9) - np.outer(a, a)
pred = P @ dphi(A_[None], rel=1e-7)[0] @ P / np.sqrt(2 * np.pi)
zp = np.logspace(-14, 1.2, 700)
z = np.concatenate([-zp[::-1], zp])
wz = np.gradient(z) * np.exp(-z * z / 2) / np.sqrt(2 * np.pi)
Ys = rng.standard_normal((150, 9))
Ys -= np.outer(Ys @ a, a)            # transverse noise (the longitudinal part only shifts z)


def J(delta):
    tot = np.zeros((9, 9))
    for y in Ys:
        g = z[:, None] * a + np.sqrt(delta) * y
        tot += np.einsum("n,nij->ij", wz, dphi(g.reshape(-1, 3, 3), rel=1e-7))
    return P @ tot @ P / len(Ys)


Jd = {d: J(d) for d in (1e-8, 1e-12, 1e-16)}
for d1, d2 in ((1e-8, 1e-12), (1e-12, 1e-16)):
    s = (Jd[d2] - Jd[d1]) / np.log(d1 / d2)
    print(f"rank one 3x3, delta {d1:g}->{d2:g}: |slope - (4.2)| / |(4.2)| = "
          f"{np.linalg.norm(s - pred, 2) / np.linalg.norm(pred, 2):.4f}")
