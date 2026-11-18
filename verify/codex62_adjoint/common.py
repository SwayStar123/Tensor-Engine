"""Shared instance builder, exact moments and truth computations for the adjoint-bracket referee."""
from fractions import Fraction as Fr
from itertools import product
import numpy as np
import mpmath
from mpmath import iv

iv.prec = 160
D = 8  # head dim, theta = 1


def token_gram(tokens):
    T = len(tokens)
    return [[Fr(int(tokens[u] == tokens[v])) for v in range(T)] for u in range(T)]


def random_gram(T, seed):
    rng = np.random.default_rng(seed)
    A = rng.integers(-3, 4, size=(T, T))
    K = A @ A.T
    tr = int(np.trace(K))
    return [[Fr(int(K[u, v]) * T, tr) for v in range(T)] for u in range(T)]  # mean diagonal 1


def gamma(K, t, s, qq_t, qq_s, qq_ts):
    """Exact rational joint covariance of (X_t1..X_tt, X_s1..X_ss); rows t, s are 1-indexed prefix lengths."""
    T = len(K)
    def cen(r):
        return [[(Fr(int(u == i)) - (Fr(1, r) if i < r else 0)) for i in range(T)] for u in range(r)]
    Et, Es = cen(t), cen(s)
    def kk(E1, E2):
        return [[sum(E1[u][i] * K[i][j] * E2[v][j] for i in range(T) for j in range(T) if E1[u][i] and E2[v][j])
                 for v in range(len(E2))] for u in range(len(E1))]
    tt, ss, ts = kk(Et, Et), kk(Es, Es), kk(Et, Es)
    n = t + s
    G = [[Fr(0)] * n for _ in range(n)]
    for u in range(t):
        for v in range(t):
            G[u][v] = qq_t / D**2 * tt[u][v]
        for v in range(s):
            G[u][t + v] = G[t + v][u] = qq_ts / D**2 * ts[u][v]
    for u in range(s):
        for v in range(s):
            G[t + u][t + v] = qq_s / D**2 * ss[u][v]
    return G


def ivfr(x):
    return iv.mpf(x.numerator) / iv.mpf(x.denominator)


class Moments:
    """Outward-rounded m_ab = E[N Z_t^a Z_s^b] for a single monomial N = x_tu x_tv x_sw x_sx (0-indexed u..x)."""

    def __init__(self, G, t, s, idx):
        self.G, self.t, self.s, self.idx = G, t, s, idx
        self.Giv = [[ivfr(g) for g in row] for row in G]
        self.cache = {}

    def expo(self, counts):
        key = tuple(sorted(counts.items()))
        if key not in self.cache:
            q = sum((Fr(ci * cj) * self.G[i][j] for i, ci in counts.items() for j, cj in counts.items()), Fr(0)) / 2
            self.cache[key] = iv.exp(ivfr(q))
        return self.cache[key]

    def m(self, a, b):
        t, s = self.t, self.s
        u, v, w, x = self.idx
        base = {}
        for k in (u, v):
            base[k] = base.get(k, 0) + 1
        for k in (w, x):
            base[t + k] = base.get(t + k, 0) + 1
        acc = iv.mpf(0)
        for I in product(range(t), repeat=a):
            for J in product(range(s), repeat=b):
                c = dict(base)
                for k in I:
                    c[k] = c.get(k, 0) + 1
                for k in J:
                    c[t + k] = c.get(t + k, 0) + 1
                acc += self.expo(c)
        return acc / (iv.mpf(t) ** (2 + a) * iv.mpf(s) ** (2 + b))

    def all(self, deg=4):
        return {(a, b): self.m(a, b) for a in range(deg + 1) for b in range(deg + 1 - a)}


def factor(G, tol=1e-12):
    """Float factor A (n x r) with A A^T = Gamma, r = numerical rank."""
    Gf = np.array([[float(g) for g in row] for row in G])
    w, V = np.linalg.eigh(Gf)
    keep = w > tol * max(w.max(), 1e-300)
    return V[:, keep] * np.sqrt(w[keep]), Gf


def integrand(A, t, s, idx, Y):
    """F(y) = p_tu p_tv p_sw p_sx at standard-normal points Y (m x r)."""
    X = Y @ A.T
    Xt, Xs = X[:, :t], X[:, t:]
    Xt = Xt - Xt.max(1, keepdims=True)
    Xs = Xs - Xs.max(1, keepdims=True)
    Et, Es = np.exp(Xt), np.exp(Xs)
    Pt = Et / Et.sum(1, keepdims=True)
    Ps = Es / Es.sum(1, keepdims=True)
    u, v, w, x = idx
    return Pt[:, u] * Pt[:, v] * Ps[:, w] * Ps[:, x]


def truth_mc(A, t, s, idx, n, seed=0, chunk=2_000_000):
    rng = np.random.default_rng(seed)
    S = S2 = 0.0
    done = 0
    while done < n:
        m = min(chunk, n - done)
        f = integrand(A, t, s, idx, rng.standard_normal((m, A.shape[1])))
        S += f.sum()
        S2 += (f * f).sum()
        done += m
    mean = S / n
    return mean, np.sqrt((S2 / n - mean**2) / n)


def truth_rqmc(A, t, s, idx, m_log2=20, reps=16, seed=0):
    from scipy.stats import qmc, norm
    vals = []
    for r in range(reps):
        P = qmc.Sobol(A.shape[1], scramble=True, seed=seed + r).random_base2(m_log2)
        Y = norm.ppf(P)
        vals.append(integrand(A, t, s, idx, Y).mean())
    vals = np.array(vals)
    return vals.mean(), vals.std(ddof=1) / np.sqrt(reps)


def truth_gh(A, t, s, idx, n):
    """Tensor Gauss-Hermite (probabilists') with n nodes per dimension."""
    x, w = np.polynomial.hermite_e.hermegauss(n)
    w = w / np.sqrt(2 * np.pi)
    r = A.shape[1]
    grids = np.meshgrid(*([x] * r), indexing="ij")
    W = np.ones([n] * r)
    for k in range(r):
        W = W * w.reshape([n if j == k else 1 for j in range(r)])
    Y = np.stack([g.ravel() for g in grids], 1)
    tot = 0.0
    Wf = W.ravel()
    for c in range(0, len(Y), 2_000_000):
        tot += (integrand(A, t, s, idx, Y[c:c + 2_000_000]) * Wf[c:c + 2_000_000]).sum()
    return tot
