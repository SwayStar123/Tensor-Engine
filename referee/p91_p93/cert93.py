"""P93's certificate, implemented as stated: the exact one-SVD operator (Thm 1-2), the zero-damping ray estimator (16),
matrix Bernstein (33)/(36) with v_det (24) or the scalar pilot (37), the Schur test (40)-(41), randomized Lanczos (44)-(45)."""
import numpy as np
from math import gamma, log, ceil, sqrt

a_, b_, c_ = 3.4445, -4.7750, 2.0315
L93 = 1024.0                   # P93's bound on |q'| and ||D Psi||


def p(t):
    return a_ * t + b_ * t ** 3 + c_ * t ** 5


def q(t):
    for _ in range(5):
        t = p(t)
    return t


def qdd(x, y):
    """q[x, y] by the product of first divided differences of p (P93 (3)); exact at x = y."""
    out = np.ones(np.broadcast(x, y).shape)
    for _ in range(5):
        out = out * (a_ + b_ * (x * x + x * y + y * y) + c_ * (x ** 4 + x ** 3 * y + x * x * y * y + x * y ** 3 + y ** 4))
        x, y = p(x), p(y)
    return out


class Sample:
    """H_eps(G) = sym D Phi_eps(G) of P93 (1), applied matrix-free from one SVD (m >= n)."""

    def __init__(self, G, eps=0.0):
        self.tr = G.shape[0] < G.shape[1]
        G = G.T if self.tr else G
        r = np.linalg.norm(G)
        self.s = r + eps
        U, t, Vt = np.linalg.svd(G / self.s, full_matrices=False)
        self.U, self.t, self.V = U, t, Vt.T
        self.Ds = qdd(t[:, None], t[None, :])
        self.Da = qdd(t[:, None], -t[None, :])
        self.qt = np.where(t > 0, q(t) / np.where(t > 0, t, 1), qdd(np.zeros(1), np.zeros(1)))
        self.u = G / r
        self.v = self.T(G / self.s)

    def T(self, H):
        H0 = self.U.T @ H @ self.V
        Hs, Ha = (H0 + H0.T) / 2, (H0 - H0.T) / 2
        out = self.U @ (self.Ds * Hs + self.Da * Ha) @ self.V.T
        rest = H @ self.V - self.U @ (self.U.T @ (H @ self.V))
        return out + (rest * self.qt) @ self.V.T

    def __call__(self, H):
        H = H.T if self.tr else H
        out = (self.T(H) - 0.5 * (self.v * (self.u * H).sum() + self.u * (self.v * H).sum())) / self.s
        return out.T if self.tr else out


def ck1(k):
    return 2 ** -0.5 * gamma((k - 1) / 2) / gamma(k / 2)


def bernstein_rho(v, B, N, d, eta):
    x = log(2 * d / eta)
    return sqrt(2 * v * x / N) + 2 * B * x / (3 * N)


def bernstein_N(v, B, zeta, d, eta):
    x = log(2 * d / eta)
    return max(8 * v * x / zeta ** 2, 4 * B * x / (3 * zeta))


def lanczos_steps(M0, e, d0, etaL):
    xL = log(2 / etaL)
    aL = etaL / (2 * sqrt(d0 + 2 * sqrt(d0 * xL) + 2 * xL))
    return min(d0, 1 + ceil(0.5 * sqrt(2 * M0 / e) * log(16 * M0 / (aL * aL * e))))


def lanczos_min(apply, n0, steps, rng):
    """Smallest Ritz value with full reorthogonalisation, random Gaussian start (Theorem 13's setting)."""
    Qv = np.zeros((steps + 1, n0))
    g = rng.standard_normal(n0)
    Qv[0] = g / np.linalg.norm(g)
    al, be = [], []
    for j in range(steps):
        w = apply(Qv[j])
        al.append(Qv[j] @ w)
        w -= Qv[: j + 1].T @ (Qv[: j + 1] @ w)
        w -= Qv[: j + 1].T @ (Qv[: j + 1] @ w)
        nb = np.linalg.norm(w)
        if nb < 1e-12:
            break
        be.append(nb)
        Qv[j + 1] = w / nb
    Tm = np.diag(al) + np.diag(be[: len(al) - 1], 1) + np.diag(be[: len(al) - 1], -1)
    ev, Z = np.linalg.eigh(Tm)
    return ev[0], Qv[: len(al)].T @ Z[:, 0]


def spectrum(smp):
    """All eigenvalues of H_eps(G) from P93's single-sample table (square or rectangular, m >= n after transpose)."""
    t, s = smp.t, smp.s
    n = len(t)
    iu = np.triu_indices(n, 1)
    sym = smp.Ds[iu] / s
    skw = smp.Da[iu] / s
    ud = t * s / np.linalg.norm(t * s)        # s_i(G)/r
    dq_ = np.diag(smp.Ds)
    vd = t * dq_
    blk = (np.diag(dq_) - 0.5 * (np.outer(vd, ud) + np.outer(ud, vd))) / s
    rect = np.repeat(smp.qt / s, smp.U.shape[0] - n)
    return np.concatenate([sym, skw, np.linalg.eigvalsh(blk), rect])
