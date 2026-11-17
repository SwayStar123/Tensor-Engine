"""Th 1-3 (2.1)-(2.10): exact Adam gain/curvature vs Monte Carlo over the readout R, frozen residuals."""
import numpy as np
from itertools import product
from common import check, summary, psi, L

rng = np.random.default_rng(1)
n, K, P, NT, NH = 7, 5, 3, 4, 2
eta = rng.uniform(0.5, 1.5, P)
w = rng.uniform(0.5, 1.5, NT)
om = rng.uniform(0.5, 1.5, NH)
c = np.array([0, 0, 1, 3])          # training labels (pattern {0,1}{2}{3})
y = np.array([0, 2])                # held labels
E = np.eye(K)
r = 1 / K - E[c]                    # NT x K
rh = 1 / K - E[y]
H0 = np.eye(K) / K - np.ones((K, K)) / K ** 2
Dt = rng.normal(size=(NT, P, n)) * np.sqrt(n)    # training tape D_ip
Dh = rng.normal(size=(NH, P, n)) * np.sqrt(n)
Dh[0, 1] = 0.6 * Dt[0, 1] + 0.4 * Dh[0, 1]      # correlate held/train
Dt[3, 2] = Dt[1, 2]                              # singular-ish structure
S = lambda X, Y, p, q: X[p] @ Y[q] / n ** 2
Dlab = E[c] @ E[c].T - 1 / K
Gam = np.array([[sum(w[i] * w[j] * Dlab[i, j] * S(Dt[i], Dt[j], p, q) for i in range(NT) for j in range(NT))
                 for q in range(P)] for p in range(P)])


def exact(eps, drop_trace=False):
    A = 0.0
    for a in range(NH):
        for i in range(NT):
            tau = sum(eta[p] * S(Dh[a], Dt[i], p, p) * L(Gam[p, p], eps) for p in range(P))
            A += om[a] * w[i] * (rh[a] @ r[i]) * tau
    B = 0.0
    for a in range(NH):
        for p, q in product(range(P), repeat=2):
            idx = [p, q]
            C = Gam[np.ix_(idx, idx)]
            Ea = np.array([[sum(w[i] * w[j] * Dlab[i, j] * S(Dh[a], Dt[i], p, idx[u]) * S(Dh[a], Dt[j], q, idx[v])
                                 for i in range(NT) for j in range(NT)) / K for v in range(2)] for u in range(2)])
            M0, M2 = moments(C, eps)
            Cp = np.linalg.pinv(C)
            val = ((1 - 1 / K) * S(Dh[a], Dh[a], p, q) - (0 if drop_trace else np.trace(Cp @ Ea))) * M0 + np.trace(Cp @ Ea @ Cp @ M2)
            B += om[a] * eta[p] * eta[q] * val
    return A, B


def tau_(a, i, eps):
    return sum(eta[p] * S(Dh[a], Dt[i], p, p) * L(Gam[p, p], eps) for p in range(P))


def moments(C, eps, m=3001):
    """M0, M2 by a fine 2-D grid on U = C^{1/2} Z over [-9, 9]^2 (sign: the grid sees the discontinuity at O(h))."""
    x = np.linspace(-9, 9, m)
    wq = np.exp(-x * x / 2)
    wq = wq / wq.sum()
    lam, Q = np.linalg.eigh(C)
    R = Q * np.sqrt(np.clip(lam, 0, None))
    Z1, Z2 = np.meshgrid(x, x, indexing="ij")
    W = np.outer(wq, wq)
    U1 = R[0, 0] * Z1 + R[0, 1] * Z2
    U2 = R[1, 0] * Z1 + R[1, 1] * Z2
    f = psi(U1, eps) * psi(U2, eps) * W
    return f.sum(), np.array([[(f * U1 * U1).sum(), (f * U1 * U2).sum()], [(f * U2 * U1).sum(), (f * U2 * U2).sum()]])


def mc(eps, draws=400000, chunk=20000):
    As, Bs = [], []
    for _ in range(draws // chunk):
        R = rng.normal(size=(chunk, K, n)) / n
        Jt = np.einsum("dkn,ipn->dipk", R, Dt)
        Jh = np.einsum("dkn,apn->dapk", R, Dh)
        G = np.einsum("i,ik,dipk->dp", w, r, Jt)
        T = -np.einsum("p,dapk,dp->dak", eta, Jh, psi(G, eps))
        As.append(-np.einsum("a,ak,dak->d", om, rh, T))
        Bs.append(np.einsum("a,dak,kl,dal->d", om, T, H0, T))
    A, B = np.concatenate(As), np.concatenate(Bs)
    return A.mean(), A.std() / np.sqrt(A.size), B.mean(), B.std() / np.sqrt(B.size)


# Th 1: covariance of G
R = rng.normal(size=(200000, K, n)) / n
G = np.einsum("i,ik,dkn,ipn->dp", w, r, R, Dt)
emp = np.cov(G.T)
check("Th1 (2.1) Cov_R(G)", np.abs(emp - Gam).max() < 0.02 * np.abs(Gam).max(),
      f"max|emp-formula|={np.abs(emp - Gam).max():.2e}, scale {np.abs(Gam).max():.2e}")
for eps in [0.0, 0.3 * np.sqrt(Gam[0, 0]), 3 * np.sqrt(Gam[0, 0])]:
    Ae, Be = exact(eps)
    Am, sA, Bm, sB = mc(eps)
    zA, zB = (Am - Ae) / sA, (Bm - Be) / sB
    check(f"Th2 (2.4) gain eps={eps:.3g}", abs(zA) < 4, f"exact {Ae:.6e} MC {Am:.6e}±{sA:.1e} z={zA:.2f}")
    check(f"Th3 (2.7-2.8) curvature eps={eps:.3g}", abs(zB) < 4, f"exact {Be:.6e} MC {Bm:.6e}±{sB:.1e} z={zB:.2f}")
    Bw = exact(eps, drop_trace=True)[1]
    check(f"control: Th3 without -tr(C+E)M0 eps={eps:.3g} fires", abs((Bm - Bw) / sB) > 10, f"z={(Bm - Bw) / sB:.1f}")
    Bsq = sum(om[a] * sum(w[i] * w[j] * Dlab[i, j] / K * tau_(a, i, eps) * tau_(a, j, eps) for i in range(NT) for j in range(NT)) for a in range(NH))
    print(f"info Th4: squared-mean (3.2) at this finite n gives {Bsq:.6e} vs E_R b {Be:.6e}; difference = tr(H0 Cov_R T) >= 0: {Be - Bsq >= 0}")
summary()
