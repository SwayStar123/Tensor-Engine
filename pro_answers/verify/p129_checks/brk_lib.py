"""Shared helpers for brackets.py / query_tail.py (P127 sections 5-6). Toy row of P126: d = 8, theta = 1."""
import itertools
import math
import numpy as np
import mpmath as mp
from common import R_of

D_H = 8
EPS = 1e-6


def cov_C(T):
    i = np.arange(T)
    return 0.5 * np.eye(T) + 0.5 * np.exp(-np.abs(i[:, None] - i[None, :]) / 3)


def toy_R(T):
    return R_of(cov_C(T), EPS)


def center(T):
    return np.eye(T) - np.full((T, T), 1.0 / T)          # H = I - 1 a^T, a uniform


class MomentTable:
    """Exact M_j(rho) = E[X Z^j | ||q|| = rho], X = (a.y)^T R (a.y), h ~ N(0, rho^2/d^2 H R H^T), a uniform on T.
    Occupancy formula (7.1): M_j = j! sum_{|r|=j+2} a^r/r! exp(r^T Sigma r / 2) (r^T R r - sum_i R_ii r_i)."""

    def __init__(self, R, jmax, Rnum=None):
        T = R.shape[0]
        H = center(T)
        Rm = mp.matrix(R.tolist())
        Hm = mp.matrix(H.tolist())
        for i in range(T):
            for j in range(T):
                Hm[i, j] = (1 if i == j else 0) - mp.mpf(1) / T   # exact centering
        S = Hm * Rm * Hm.T                                         # key cov of centered row (per unit rho^2/d^2)
        Rn = Rm if Rnum is None else mp.matrix(Rnum.tolist())
        self.T, self.jmax = T, jmax
        self.states = []                                          # per j: list of (coef, quadform)
        for j in range(jmax + 1):
            Dg = j + 2
            lst = []
            for comb in itertools.combinations_with_replacement(range(T), Dg):
                r = {}
                for c in comb:
                    r[c] = r.get(c, 0) + 1
                sup = list(r)
                cr = mp.fsum(r[u] * r[v] * Rn[u, v] for u in sup for v in sup) - mp.fsum(Rn[u, u] * r[u] for u in sup)
                if cr == 0:
                    continue
                qr = mp.fsum(r[u] * r[v] * S[u, v] for u in sup for v in sup)
                rfact = 1
                for u in sup:
                    rfact *= math.factorial(r[u])
                coef = mp.mpf(math.factorial(j)) / (rfact * mp.mpf(T) ** Dg) * cr
                lst.append((coef, qr))
            self.states.append(lst)

    def moments(self, rho2, d=D_H):
        s = mp.mpf(rho2) / (2 * d * d)
        return [mp.fsum(c * mp.exp(s * q) for c, q in lst) for lst in self.states]


def gauss_from_moments(M, k):
    """k-node Gauss rule of the (positive) measure with moments M[0..2k-1]."""
    if k == 0:
        return [], []
    A = mp.matrix(k, k)
    b = mp.matrix(k, 1)
    for i in range(k):
        for j in range(k):
            A[i, j] = M[i + j]
        b[i] = -M[i + k]
    c = mp.lu_solve(A, b)
    coeffs = [mp.mpf(1)] + [c[k - 1 - i] for i in range(k)]   # highest degree first
    roots = mp.polyroots(coeffs, maxsteps=400, extraprec=4 * mp.mp.prec)
    xs = sorted([mp.re(r) for r in roots])
    imag = max(abs(mp.im(r)) for r in roots)
    V = mp.matrix(k, k)
    m = mp.matrix(k, 1)
    for i in range(k):
        for j in range(k):
            V[i, j] = xs[j] ** i
        m[i] = M[i]
    w = mp.lu_solve(V, m)
    return xs, [w[i] for i in range(k)], imag


def radau_from_moments(M, k, a=1):
    """(k+1)-node Radau rule with fixed node a, via nu = (z-a) mu (answer 5.1). Uses M[0..2k]."""
    a = mp.mpf(a)
    nu = [M[j + 1] - a * M[j] for j in range(2 * k)]
    xs, wh, imag = gauss_from_moments(nu, k) if k else ([], [], 0)
    w = [wh[i] / (xs[i] - a) for i in range(k)]
    w0 = M[0] - mp.fsum(w)
    return [a] + xs, [w0] + w, imag


def rule(xs, ws, f):
    return mp.fsum(w * f(x) for x, w in zip(xs, ws))


def exactness(xs, ws, M, deg):
    return max(abs(rule(xs, ws, lambda z, j=j: z ** j) - M[j]) / abs(M[j]) for j in range(deg + 1))


def truth_gh(R, rho2, n, d=D_H, chunk=2_000_000):
    """E[X/Z^2 | rho] by tensor Gauss-Hermite over the rank-(T-1) centered Gaussian (float64)."""
    T = R.shape[0]
    H = center(T)
    Sig = rho2 / d ** 2 * H @ R @ H.T
    lam, V = np.linalg.eigh(Sig)
    keep = lam > 1e-12 * lam.max()
    L = V[:, keep] * np.sqrt(lam[keep])
    x, w = np.polynomial.hermite_e.hermegauss(n)
    w = w / w.sum()
    dim = L.shape[1]
    a = 1.0 / T
    tot = 0.0
    N = n ** dim
    for s0 in range(0, N, chunk):
        idx = np.arange(s0, min(N, s0 + chunk))
        Zs = np.empty((len(idx), dim))
        W = np.ones(len(idx))
        rem = idx.copy()
        for k in range(dim):
            Zs[:, k] = x[rem % n]
            W *= w[rem % n]
            rem //= n
        h = Zs @ L.T
        y = a * np.exp(h)
        Z = y.sum(1)
        X = np.einsum("bi,ij,bj->b", y, R, y)
        tot += (W * X / Z ** 2).sum()
    return tot


def truth_mc(R, rho2, N, seed, d=D_H, batch=1_000_000):
    T = R.shape[0]
    H = center(T)
    Sig = rho2 / d ** 2 * H @ R @ H.T
    lam, V = np.linalg.eigh(Sig)
    L = V * np.sqrt(np.clip(lam, 0, None))
    rng = np.random.default_rng(seed)
    s = s2 = 0.0
    for b0 in range(0, N, batch):
        B = min(batch, N - b0)
        z = rng.standard_normal((B, T))
        vals = []
        for sg in (1, -1):                                         # antithetic
            y = np.exp(sg * z @ L.T) / T
            Z = y.sum(1)
            vals.append(np.einsum("bi,ij,bj->b", y, R, y) / Z ** 2)
        v = (vals[0] + vals[1]) / 2
        s += v.sum()
        s2 += (v * v).sum()
    m = s / N
    return m, math.sqrt(max(s2 / N - m * m, 0) / N)
