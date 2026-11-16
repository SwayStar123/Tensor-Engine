"""P86's tanh -> RMSNorm particle program: the explicit program (answer eq. (1)), population moments by 2-D Gauss-Hermite
quadrature, and the answer's coefficient formulas (14)-(19), (27)-(30), (77)-(79) evaluated with sympy derivatives."""
import math
from functools import lru_cache

import numpy as np
import sympy as sp
from scipy.special import roots_hermitenorm

NAMES = ("zH", "zT", "m", "m2", "a", "b", "s", "d", "a2", "b2", "e")


class Setup:
    def __init__(self, xH, xT, eps, eta=1.0, nq=200):
        self.xH, self.xT = np.asarray(xH, float), np.asarray(xT, float)
        self.d0 = len(self.xH)
        self.eps, self.eta = eps, eta
        self.lam = eta * float(self.xH @ self.xT)
        cov = np.array([[self.xH @ self.xH, self.xH @ self.xT], [self.xT @ self.xH, self.xT @ self.xT]]) / self.d0
        self.L = np.linalg.cholesky(cov + 1e-300 * np.eye(2)) if np.linalg.det(cov) > 0 else None
        self.cov = cov
        g, w = roots_hermitenorm(nq)
        w = w / w.sum()
        G1, G2 = np.meshgrid(g, g, indexing="ij")
        W = np.outer(w, w).ravel()
        if self.L is not None:
            zH = self.L[0, 0] * G1.ravel()
            zT = self.L[1, 0] * G1.ravel() + self.L[1, 1] * G2.ravel()
        else:    # x_T parallel to x_H
            sH = math.sqrt(cov[0, 0])
            zH = sH * G1.ravel()
            zT = cov[0, 1] / sH * G1.ravel()
        Z = features(np.tanh(zH), np.tanh(zT))
        self.theta = W @ Z
        X = Z - self.theta
        self.Sigma = np.einsum("n,ni,nj->ij", W, X, X)
        self.M3 = np.einsum("n,ni,nj,nk->ijk", W, X, X, X)
        self.qinf = eps + self.theta[0]
        self.tinf = eps + self.theta[1]
        self.mu = self.theta[2]
        self.nu = self.Sigma[2, 2]
        self.u2 = self.theta[3]

    def particles(self, rng, shape):
        """tanh features u (held), v (train) of i.i.d. particles w ~ N(0, I/d0)."""
        g = rng.standard_normal(shape + (2,))
        if self.L is not None:
            zH = self.L[0, 0] * g[..., 0]
            zT = self.L[1, 0] * g[..., 0] + self.L[1, 1] * g[..., 1]
        else:
            sH = math.sqrt(self.cov[0, 0])
            zH = sH * g[..., 0]
            zT = self.cov[0, 1] / sH * g[..., 0]
        return np.tanh(zH), np.tanh(zT)


def features(u, v):
    c = (1 - u * u) * (1 - v * v)
    return np.stack([u * u, v * v, c, c * c, c * u * u, c * v * v, u * v, c * u * v, c * c * u * u, c * c * v * v,
                     c * c * u * v], -1)


@lru_cache(None)
def symbolic():
    zH, zT, m, m2, a, b, s, d, a2, b2, e = sp.symbols(NAMES)
    K, eps = sp.symbols("K eps")
    q, t = eps + zH, eps + zT
    ell = -a / q - b / t + s * d / (q * t)
    j = -a2 / q - b2 / t + d ** 2 / (q * t)
    chi = 2 * j + ell ** 2 - 2 * (a * b - s * e) / (q * t)
    gH, gT = 2 / q - zH / q ** 2, 2 / t - zT / t ** 2
    om = -gH * a2 - gT * b2 + gH * gT * d ** 2
    F = {
        "F0": m / sp.sqrt(q * t),
        "F1": ell / sp.sqrt(q * t),
        "G0": m ** 2 / (q * t),
        "G1": (2 * m * ell + K * m2) / (q * t),
        "G2": (ell ** 2 + chi + (K - 1) * om) / (q * t),
    }
    syms = sp.symbols(NAMES)
    out = {}
    for name, f in F.items():
        d1 = sp.derive_by_array(f, syms)
        d2 = sp.derive_by_array(d1, syms)
        d3 = sp.derive_by_array(d2, syms) if name in ("F0", "G0") else None
        d4 = sp.derive_by_array(d3, syms) if name in ("F0", "G0") else None
        args = list(syms) + [K, eps]
        out[name] = tuple(sp.lambdify(args, x, "numpy") if x is not None else None for x in (f, d1, d2, d3, d4))
    return out


def evaluate(name, order, z, K, eps):
    fn = symbolic()[name][order]
    return np.asarray(fn(*z, K, eps), dtype=float)


def coefficients(S: Setup, K):
    th, Sig, M3, eps = S.theta, S.Sigma, S.M3, S.eps

    def L1(name):
        return 0.5 * np.einsum("ij,ij", Sig, evaluate(name, 2, th, K, eps))

    def L2(name):
        return (np.einsum("ijk,ijk", M3, evaluate(name, 3, th, K, eps)) / 6
                + np.einsum("ij,kl,ijkl", Sig, Sig, evaluate(name, 4, th, K, eps)) / 8)

    f = lambda n: float(evaluate(n, 0, th, K, eps))
    al = [f("F0"), L1("F0") + f("F1"), L2("F0") + L1("F1")]
    be = [f("G0"), L1("G0") + f("G1"), L2("G0") + L1("G1") + f("G2")]
    R = (K - 1) / K
    A = [S.lam * R * x for x in al]
    B = [S.lam ** 2 * R / K * x for x in be]
    kap = B[0] / A[0]
    k1 = (B[1] - kap * A[1]) / A[0]
    k2 = (B[2] - kap * A[2] - k1 * A[1]) / A[0]
    # (78)-(79) as a cross-check of (77)
    k1b = S.lam / K * (be[1] / al[0] - al[1])
    k2b = S.lam / K * (be[2] / al[0] - be[1] * al[1] / al[0] ** 2 + al[1] ** 2 / al[0] - al[2])
    assert abs(k1 - k1b) <= 1e-9 * (abs(k1) + 1e-30) and abs(k2 - k2b) <= 1e-9 * (abs(k2) + abs(k1) + 1e-30)
    return dict(alpha=al, beta=be, A=A, B=B, kappa=kap, k1=k1, k2=k2)


def program(S: Setup, u, v, rho, K):
    """a-hat, b-hat of the tangent (6) for particle features u, v (n, V) and readouts rho (n, V, K)."""
    n, V = u.shape
    r0 = np.full(K, 1.0 / K)
    r0[0] -= 1
    q = S.eps + (u * u).mean(1)
    t = S.eps + (v * v).mean(1)
    c = (1 - u * u) * (1 - v * v)
    rr = rho @ r0                                   # (n, V): rho_i . r0
    # P_T rho^T r0 = rr - v (v . rr)/(V t)
    pt = rr - v * ((v * rr).sum(1) / (V * t))[:, None]
    y = c * pt                                      # D P_T R^T r0
    py = y - u * ((u * y).sum(1) / (V * q))[:, None]   # P_H ...
    fdot = -(S.lam / (V * np.sqrt(q * t)))[:, None] * np.einsum("nvk,nv->nk", rho, py)
    a = -(fdot @ r0)
    Hf = fdot / K - fdot.sum(1, keepdims=True) / K ** 2
    b = (fdot * Hf).sum(1)
    return a, b
