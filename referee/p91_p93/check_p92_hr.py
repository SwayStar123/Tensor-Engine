"""P92 §6, §11: Hurwitz-Radon subspaces. Octonion/quaternion/complex systems, identity (6.6), the transverse spectrum
(6.2)/(6.7) against a numerical ray average of the executed map, the damped formula (6.12), and the finite-kappa
quaternion family kappa P_S + P_T (Stein Monte Carlo) with its sign change."""
import numpy as np
from math import sqrt, pi
from jac import dphi, ray_average, e_k1
from ns import phi, q, dq

rng = np.random.default_rng(924)


def qmul(x, y):
    a1, b1, c1, d1 = x
    a2, b2, c2, d2 = y
    return np.array([a1 * a2 - b1 * b2 - c1 * c2 - d1 * d2, a1 * b2 + b1 * a2 + c1 * d2 - d1 * c2,
                     a1 * c2 - b1 * d2 + c1 * a2 + d1 * b2, a1 * d2 + b1 * c2 - c1 * b2 + d1 * a2])


conj = lambda x: x * np.array([1, -1, -1, -1])


def omul(x, y):        # P92's Cayley-Dickson: (a,b)(c,d) = (ac - conj(d) b, d a + b conj(c))
    a, b, c, d = x[:4], x[4:], y[:4], y[4:]
    return np.concatenate([qmul(a, c) - qmul(conj(d), b), qmul(d, a) + qmul(b, conj(c))])


def left_mats(mul, h):
    E = np.eye(h)
    return [np.stack([mul(E[i], E[j]) for j in range(h)], axis=1) for i in range(h)]


systems = {"complex k=2,h=4": [np.eye(4), np.kron(np.eye(2), np.array([[0., -1], [1, 0]]))],
           "quaternion k=h=4": left_mats(qmul, 4), "octonion k=h=8": left_mats(omul, 8)}
for name, O in systems.items():
    h, k = O[0].shape[0], len(O)
    for i in range(k):
        for j in range(k):
            assert np.allclose(O[i].T @ O[j] + O[j].T @ O[i], 2 * (i == j) * np.eye(h)), (name, i, j)
    F = np.stack([o.ravel() / sqrt(h) for o in O], axis=1)
    if k == h:
        H = rng.standard_normal((h, h))
        PS = F @ F.T
        assert np.allclose(sum(o @ H.T @ o for o in O), (2 * H.ravel() - h * PS @ H.ravel()).reshape(h, h))  # (6.6)
    J = ray_average(F, (h, h), 20000 if h == 4 else 40000, rng)
    Qb = np.linalg.svd(np.eye(h * h) - F @ F.T)[0][:, : h * h - k]
    ev = np.linalg.eigvalsh(Qb.T @ ((J + J.T) / 2) @ Qb)
    al, be = dq(np.array(1 / sqrt(h))), sqrt(h) * q(np.array(1 / sqrt(h)))
    pred = sorted({round(e_k1(k) * (r / k * al + (1 - r / k) * be), 6) for r in range(k + 1)})
    print(f"{name}: transverse eigenvalues {np.unique(np.round(ev, 2))}; (6.2) set over r: {pred}")
    if k == h:
        ch = ((h + 2) * al + (h - 2) * be) / (2 * h)
        print(f"   (6.7) e_k1 c_h = {e_k1(k) * ch:+.4f}; numeric range [{ev[0]:+.4f}, {ev[-1]:+.4f}]")
        assert abs(ev.mean() - e_k1(k) * ch) < 0.01, ev.mean()        # all transverse eigenvalues equal: compare the mean
    lon = np.linalg.eigvalsh(F.T @ ((J + J.T) / 2) @ F)
    print(f"   longitudinal {np.round(lon, 3)} vs (6.3) {e_k1(k) * (k - 1) / k * be:.3f}")

# (6.12) damped quaternion: exact transverse value vs pathwise MC (eps > 0 makes J = E D Phi_eps valid at rank 4)
O = systems["quaternion k=h=4"]
F = np.stack([o.ravel() / 2 for o in O], axis=1)
Qb = np.linalg.svd(np.eye(16) - F @ F.T)[0][:, :12]
for e0 in (0.05, 0.3):
    eps = e0 * 2                                  # eps0 * sqrt(tr Sigma), tr = k = 4
    R = np.sqrt(rng.chisquare(4, 2_000_000))
    t = R / (2 * (R + eps))
    U, V = np.mean(dq(t) / (R + eps)), np.mean(2 * q(t) / R)
    lam = 3 / 4 * U + 1 / 4 * V                  # complete system: share (h+2)/(2h) = 3/4
    g = (rng.standard_normal((60000, 4)) @ F.T).reshape(-1, 4, 4)
    J = dphi(g, eps).mean(0)
    ev = np.linalg.eigvalsh(Qb.T @ ((J + J.T) / 2) @ Qb)
    print(f"(6.12) quaternion eps0={e0}: formula {lam:+.4f}, MC transverse eigs [{ev[0]:+.4f}, {ev[-1]:+.4f}]")
    assert ev[0] - 0.1 < lam < ev[-1] + 0.1

# finite kappa: Sigma = kappa P_S + P_T, Stein: lambda_T = (1/12) E <P_T G, Phi_0(G)>, lambda_S = (1/(4 kappa)) E <P_S G, Phi>
Tb = Qb


def lam_T(kappa, N=4_000_000, eps0=0.0):
    tot = tot2 = 0.0
    for _ in range(N // 500_000):
        zs, zt = rng.standard_normal((500_000, 4)), rng.standard_normal((500_000, 12))
        g = (np.sqrt(kappa) * zs @ F.T + zt @ Tb.T).reshape(-1, 4, 4)
        f = phi(g, eps0 * np.sqrt(4 * kappa + 12)).reshape(-1, 16)
        x = ((zt @ Tb.T) * f).sum(1) / 12
        tot, tot2 = tot + x.sum(), tot2 + (x * x).sum()
    m = tot / N
    return m, np.sqrt(tot2 / N - m * m) / np.sqrt(N)


for kappa in (60, 80, 100, 120, 150, 1000):
    m, se = lam_T(kappa)
    print(f"quaternion kappa P_S + P_T, kappa={kappa}: lambda_T = {m:+.5f} +- {se:.5f}", flush=True)
