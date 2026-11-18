"""Shared pieces for the head-law floor experiments (P126 score-closure setup).
d = 8, C = 0.5 I + 0.5 exp(-|i-j|/3), R = R_of(C, 1e-6); q, k ~ N(0, R) per channel, independent;
scores theta q.k/d, causal softmax, a_t uniform on the prefix, Omega_ts = E[p_t^T R p_s]."""
import math
import itertools
import numpy as np
from scipy import special

D = 8
EPS = 1e-6
FAILS = []


def check(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name + ": " + detail, flush=True)
    if not ok:
        FAILS.append(name)


def summary():
    print(f"{len(FAILS)} FAIL" + (": " + ", ".join(FAILS) if FAILS else ""), flush=True)


def cov_C(T):
    i = np.arange(T)
    return 0.5 * np.eye(T) + 0.5 * np.exp(-np.abs(i[:, None] - i[None, :]) / 3)


def R_of(C, eps=EPS):
    s = np.sqrt(np.diag(C) + eps)
    return C / np.outer(s, s)


def centering(R, rows):
    """Joint covariance (per unit score scale) of the centred score rows. rows: list of (prefix length p).
    Block (i, j) = (I - 1 a_i^T) R[:p_i, :p_j] (I - a_j 1^T)."""
    blocks = []
    for pi in rows:
        line = []
        for pj in rows:
            ai, aj = np.full(pi, 1 / pi), np.full(pj, 1 / pj)
            B = R[:pi, :pj]
            line.append(B - np.outer(np.ones(pi), ai @ B) - np.outer(B @ aj, np.ones(pj)) + (ai @ B @ aj))
        blocks.append(line)
    return blocks


# ------------------------------------------------------------------ exact lognormal moments
def multisets(p, k):
    """All multisets of size k from range(p): index array (n, k) and multinomial coefficients."""
    if k == 0:
        return np.zeros((1, 0), int), np.ones(1)
    idx = np.array(list(itertools.combinations_with_replacement(range(p), k)), int)
    coef = np.full(len(idx), float(math.factorial(k)))
    for v in range(p):
        c = (idx == v).sum(1)
        coef /= special.factorial(c)
    return idx, coef


class Joint:
    """Centred scores X of one or two rows, Cov X = Sig (N x N). Row r occupies slice sl[r] with weights a_r.
    y = exp(X), Z_r = sum_{u in r} a_u y_u (>= 1 by Jensen). E prod y = exp(1/2 Var(sum X))."""

    def __init__(self, Sig, sizes):
        self.Sig = Sig
        self.N = Sig.shape[0]
        self.E = np.exp(Sig)
        off = np.cumsum([0] + list(sizes))
        self.sl = [slice(off[r], off[r + 1]) for r in range(len(sizes))]
        self.a = np.concatenate([np.full(p, 1 / p) for p in sizes])
        self.bh = self.a * np.exp(np.diag(Sig) / 2)          # a_u E y_u
        self.m = [self.bh[s].sum() for s in self.sl]          # E Z_r

    def _tuples(self, degs):
        """Combined index tuples for Z_0^degs[0] Z_1^degs[1]: (idx (n, k) global indices, weight (n,))."""
        idx, w = np.zeros((1, 0), int), np.ones(1)
        for r, k in enumerate(degs):
            s = self.sl[r]
            ii, cc = multisets(s.stop - s.start, k)
            ii = ii + s.start
            idx = np.concatenate([np.repeat(idx, len(ii), 0), np.tile(ii, (len(idx), 1))], 1)
            w = np.repeat(w, len(ii)) * np.tile(cc, len(w))
        return idx, w

    def _H(self, degs, chunk=20000):
        idx, w = self._tuples(degs)
        k = idx.shape[1]
        for c0 in range(0, len(idx), chunk):
            ii, ww = idx[c0:c0 + chunk], w[c0:c0 + chunk]
            lw = np.log(ww) + np.log(self.bh[ii]).sum(1)
            for i in range(k):
                for j in range(i + 1, k):
                    lw += self.Sig[ii[:, i], ii[:, j]]
            H = np.tile(self.bh, (len(ii), 1))
            for i in range(k):
                H *= self.E[ii[:, i]]
            yield np.exp(lw), H

    def mom2(self, W, degs):
        """E[ sum_uv W_uv a_u a_v y_u y_v * prod_r Z_r^degs[r] ]  (W: N x N, zero outside the wanted blocks)."""
        M = W * self.E
        tot = 0.0
        for wt, H in self._H(degs):
            tot += wt @ np.einsum("nu,nu->n", H @ M, H)
        return tot

    def mom4(self, W1, W2, degs):
        """E[ (sum W1_uv a a y y)(sum W2_u'v' a a y y) prod_r Z_r^degs[r] ]."""
        N = self.N
        E = self.E
        G = (E[:, None, :, None] * E[:, None, None, :] * E[None, :, :, None] * E[None, :, None, :]).reshape(N * N, N * N)
        M1, M2 = (W1 * E).reshape(-1), (W2 * E).reshape(-1)
        tot = 0.0
        for wt, H in self._H(degs):
            HH = (H[:, :, None] * H[:, None, :]).reshape(len(H), -1)
            tot += wt @ np.einsum("nk,nk->n", (HH * M1) @ G, HH * M2)
        return tot


# ------------------------------------------------------------------ Taylor bracket constants
def tail_coef(pw, n, x, terms=400):
    """c*(x) = [(1-x)^-pw - sum_{k<n} C(k+pw-1,k) x^k] / x^n = sum_{j>=n} C(j+pw-1,j) x^(j-n)  (0 <= x < 1)."""
    j = np.arange(n, n + terms)
    c = special.binom(j + pw - 1, j)
    return float((c * x ** (j - n)).sum())


def taylor_coefs(pw, n):
    return [special.binom(k + pw - 1, k) for k in range(n)]


# ------------------------------------------------------------------ outer quadrature over the query law
def chi_nodes(nq, U, d=D):
    """u = |q| / sqrt(R_tt) ~ chi_d truncated to [0, U]: Gauss-Legendre nodes u, weights (sum ~ P(u <= U)), tail mass."""
    t, w = np.polynomial.legendre.leggauss(nq)
    u = (t + 1) * U / 2
    lf = (d - 1) * np.log(u) - u * u / 2 - (d / 2 - 1) * math.log(2) - special.gammaln(d / 2)
    return u, w * U / 2 * np.exp(lf), float(special.gammaincc(d / 2, U * U / 2))


def wishart_nodes(S2, nq, nr, U, d=D):
    """Gram G of (q_t, q_s), G ~ Wishart_2(d, S2), parametrised by u_t = sqrt(G_00), u_s = sqrt(G_11) (each truncated
    to U * sqrt(S2_ii)) and rho = G_01 / (u_t u_s) (Gauss-Jacobi, weight (1-rho^2)^((d-3)/2)).
    Returns G_00, G_11, G_01, weights, excluded-mass upper bound (union bound)."""
    P = np.linalg.inv(S2)
    t, w = np.polynomial.legendre.leggauss(nq)
    U0, U1 = U * math.sqrt(S2[0, 0]), U * math.sqrt(S2[1, 1])
    u0, w0 = (t + 1) * U0 / 2, w * U0 / 2
    u1, w1 = (t + 1) * U1 / 2, w * U1 / 2
    al = (d - 3) / 2
    rr, wr = special.roots_jacobi(nr, al, al)
    a, b, ro = np.meshgrid(u0, u1, rr, indexing="ij")
    ww = w0[:, None, None] * w1[None, :, None] * wr[None, None, :]
    x, y = a * a, b * b
    lc = -(d * math.log(2) + d / 2 * math.log(np.linalg.det(S2)) + 0.5 * math.log(math.pi)
           + special.gammaln(d / 2) + special.gammaln(d / 2 - 0.5))
    lf = lc + math.log(4) + (d - 1) * np.log(a * b) - 0.5 * (P[0, 0] * x + P[1, 1] * y + 2 * P[0, 1] * ro * a * b)
    excl = 2 * special.gammaincc(d / 2, U * U / 2)
    return x.ravel(), y.ravel(), (ro * a * b).ravel(), (ww * np.exp(lf)).ravel(), float(excl)


# ------------------------------------------------------------------ Monte Carlo heads
def causal_a(T):
    return np.tril(np.ones((T, T))) / np.arange(1, T + 1)[:, None]


def sample_scores(R, theta, n, rng, d=D):
    """Raw score matrices X (n, T, T) = theta q k^T / d with q, k ~ N(0, R) per channel."""
    L = np.linalg.cholesky(R + 1e-14 * np.eye(len(R)))
    Q = L @ rng.standard_normal((n, len(R), d))
    K = L @ rng.standard_normal((n, len(R), d))
    return theta * Q @ K.swapaxes(-1, -2) / d, Q


# ------------------------------------------------------------------ node-batched moments (outer quadrature)
def batch_moments(Sig, sizes, r0, r1, Wb, degs_list, chunk=64):
    """Sig: (nn, N, N) centred joint covariances at the outer nodes; rows of sizes `sizes`.
    Returns {degs: (nn,) E[ sum_{u in r0, v in r1} Wb_uv a_u a_v y_u y_v prod_r Z_r^degs[r] ]}."""
    nn, N = Sig.shape[0], Sig.shape[1]
    off = np.cumsum([0] + list(sizes))
    s0, s1 = slice(off[r0], off[r0 + 1]), slice(off[r1], off[r1 + 1])
    a = np.concatenate([np.full(p, 1 / p) for p in sizes])
    out = {}
    for degs in degs_list:
        idx, w = np.zeros((1, 0), int), np.ones(1)
        for r, k in enumerate(degs):
            ii, cc = multisets(sizes[r], k)
            ii = ii + off[r]
            idx = np.concatenate([np.repeat(idx, len(ii), 0), np.tile(ii, (len(idx), 1))], 1)
            w = np.repeat(w, len(ii)) * np.tile(cc, len(w))
        k = idx.shape[1]
        res = np.empty(nn)
        for c0 in range(0, nn, chunk):
            S = Sig[c0:c0 + chunk]
            E = np.exp(S)
            lbh = np.log(a) + np.diagonal(S, axis1=1, axis2=2) / 2          # (b, N)
            M = Wb[None] * E[:, s0, s1]
            lw = np.log(w)[None] + lbh[:, idx].sum(2) if k else np.zeros((len(S), 1))
            for i in range(k):
                for j in range(i + 1, k):
                    lw = lw + S[:, idx[:, i], idx[:, j]]
            H = np.exp(lbh)[:, None, :].repeat(len(idx), 1)                  # (b, n, N)
            for i in range(k):
                H = H * E[:, idx[:, i], :]
            inner = np.einsum("bnu,bnu->bn", H[:, :, s0] @ M, H[:, :, s1])
            res[c0:c0 + chunk] = (np.exp(lw) * inner).sum(1)
        out[tuple(degs)] = res
    return out


def central(mom, m0, m1, i, j):
    """E[num x_0^i x_1^j], x_r = 1 - Z_r/m_r, from raw moments mom[(a, b)] (two rows) or mom[(a,)] (one row, j = 0)."""
    tot = 0.0
    for p in range(i + 1):
        for q in range(j + 1):
            key = (p, q) if m1 is not None else (p,)
            tot = tot + special.binom(i, p) * special.binom(j, q) * (-1 / m0) ** p * ((-1 / m1) ** q if q else 1) * mom[key]
    return tot


def bracket_same(mom, m, pw, n):
    """Even n: m^pw E[num/Z^pw] in [sum_{k<n} c_k E num x^k, + c*(1-1/m) E num x^n] (Jensen floor Z >= 1)."""
    main = sum(taylor_coefs(pw, n)[k] * central(mom, m, None, k, 0) for k in range(n))
    cst = np.array([tail_coef(pw, n, 1 - 1 / mm) for mm in np.atleast_1d(m)]).reshape(np.shape(m))
    return main / m ** pw, (main + cst * central(mom, m, None, n, 0)) / m ** pw


def bracket_cross(mom, m0, m1, n, lower="tangent", pw=1):
    """Even n, numerator >= 0: (m0 m1)^pw E[num/(Z_0 Z_1)^pw] = E[num w_0^-pw w_1^-pw], w^-pw = S + rho, 0 <= rho <= c* x^n:
    upper S_0 S_1 + c*_0 m1^pw x_0^n + c*_1 m0^pw x_1^n; lower tangent plane 1 + pw x_0 + pw x_1 (convexity) or
    product S_0 S_1 - c*_0 c*_1 x_0^n x_1^n."""
    ck = taylor_coefs(pw, n)
    c0 = np.array([tail_coef(pw, n, 1 - 1 / mm) for mm in np.atleast_1d(m0)]).reshape(np.shape(m0))
    c1 = np.array([tail_coef(pw, n, 1 - 1 / mm) for mm in np.atleast_1d(m1)]).reshape(np.shape(m1))
    main = sum(ck[i] * ck[j] * central(mom, m0, m1, i, j) for i in range(n) for j in range(n))
    up = main + c0 * m1 ** pw * central(mom, m0, m1, n, 0) + c1 * m0 ** pw * central(mom, m0, m1, 0, n)
    if lower == "tangent":
        lo = central(mom, m0, m1, 0, 0) + pw * (central(mom, m0, m1, 1, 0) + central(mom, m0, m1, 0, 1))
    else:
        lo = main - c0 * c1 * central(mom, m0, m1, n, n)
    sc = (m0 * m1) ** pw
    return lo / sc, up / sc, main / sc
