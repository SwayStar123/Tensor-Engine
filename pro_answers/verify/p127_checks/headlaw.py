"""Shared toy head law (P122/P126): d = 8, scores theta q.k/d, causal, uniform a, value Gram R = R_of(C).
Closure Omega_0 + theta^2 Omega_2 ((67), copied from P126's score_closure.py), the antithetic-residual Monte Carlo truth,
and the conditional Jensen-floor enclosure of P127 sections 2, 4, 6.3 (exact lognormal moments by occupancy enumeration)."""
import itertools
import math
import numpy as np
from scipy import special
from common import A_of, R_of

D = 8
EPS = 1e-6


def cov_C(T):
    i = np.arange(T)
    return 0.5 * np.eye(T) + 0.5 * np.exp(-np.abs(i[:, None] - i[None, :]) / 3)


def causal_a(T):
    return np.tril(np.ones((T, T))) / np.arange(1, T + 1)[:, None]


def omega0(a, R):
    return a @ R @ a.T


def omega2(a, R, d=D):
    """P126 (67) with Q = K = R."""
    Q = K = R
    KA, RA = a @ K, a @ R
    aKa = np.einsum("tu,tu->t", a, KA)
    Qd = np.diag(Q)
    bKb = np.diag(K)[None, :] - 2 * KA + aKa[:, None]
    trDK = a @ np.diag(K) - aKa
    g = (Qd / d)[:, None] * a * (bKb - trDK[:, None])
    tr = ((a @ (R * K) @ a.T) - np.einsum("tv,sv,tv->ts", RA, a, KA) - np.einsum("su,tu,su->ts", KA, a, RA)
          + (a @ R @ a.T) * (a @ K @ a.T))
    G = g @ R @ a.T
    return Q / d * tr + 0.5 * (G + G.T)


def closure(C, th=1.0):
    R = R_of(C, EPS)
    a = causal_a(C.shape[0])
    return omega0(a, R) + th ** 2 * omega2(a, R)


def softmax_masked(E, mask):
    E = np.where(mask, E, -np.inf)
    E = E - E.max(-1, keepdims=True)
    P = np.exp(E)
    return P / P.sum(-1, keepdims=True)


def mc_truth(C, th, N, seed, batch=4000):
    """Omega_theta = closure + E r_theta, r_theta = (F(th)+F(-th))/2 - F(0) - th^2 F''(0)/2 (P126 (72)-(76)): low-variance truth."""
    T = C.shape[0]
    R, A = R_of(C, EPS), A_of(C, EPS)
    a = causal_a(T)
    mask = np.tril(np.ones((T, T), bool))
    RAt = R @ a.T
    F0 = omega0(a, R)
    rng = np.random.default_rng(seed)
    s = np.zeros((T, T))
    s2 = np.zeros((T, T))
    done = 0
    while done < N:
        B = min(batch, N - done)
        X = (A @ rng.standard_normal((B, T, D))) @ (A @ rng.standard_normal((B, T, D))).swapaxes(-1, -2) / D
        dev = np.where(mask, X, 0.0) - (a * np.where(mask, X, 0.0)).sum(-1, keepdims=True)
        p1 = a * dev
        p2 = a * (dev ** 2 - (a * dev ** 2).sum(-1, keepdims=True))
        Gm = p2 @ RAt
        Fpp = Gm + Gm.swapaxes(-1, -2) + 2 * (p1 @ R) @ p1.swapaxes(-1, -2)
        Pp, Pm = softmax_masked(th * X, mask), softmax_masked(-th * X, mask)
        r = ((Pp @ R) @ Pp.swapaxes(-1, -2) + (Pm @ R) @ Pm.swapaxes(-1, -2)) / 2 - F0 - th ** 2 / 2 * Fpp
        s += r.sum(0)
        s2 += (r * r).sum(0)
        done += B
    m = s / N
    se = np.sqrt(np.maximum(s2 / N - m * m, 0) / N)
    return closure(C, th) + m, se


# ---------------------------------------------------------------- occupancy enumeration
_OCC = {}


def occ(n, k):
    """All r in N^n with |r| = k, as (S, n) int array."""
    key = (n, k)
    if key not in _OCC:
        if k == 0:
            _OCC[key] = np.zeros((1, n), int)
        else:
            c = np.array(list(itertools.combinations_with_replacement(range(n), k)))
            r = np.zeros((len(c), n), int)
            for j in range(k):
                np.add.at(r, (np.arange(len(c)), c[:, j]), 1)
            _OCC[key] = r
    return _OCC[key]


def log_coef(r, a):
    """log(a^r / r!) per row of r."""
    with np.errstate(divide="ignore"):
        la = np.log(a)
    return (r * np.where(r > 0, la, 0)).sum(1) - special.gammaln(r + 1).sum(1)


def floor_poly_terms(n, r=2):
    """S_{r,n}(z;m) = m^-r sum_{j<n} binom(r+j-1,j)(1-z/m)^j; returns the j-coefficients."""
    return [math.comb(r + j - 1, j) for j in range(n)]


def A_rn(r, n, m):
    return sum(math.comb(n + j - 1, j) * m ** (-j) for j in range(r))


def central_from_raw(M, m, j):
    """E[X (1 - Z/m)^j] from raw M[l] = E[X Z^l] (longdouble)."""
    return sum(math.comb(j, l) * (-1.0 / m) ** l * M[l] for l in range(j + 1))


class SameRow:
    """Row t of the toy: conditional on rho^2 = |q_t|^2, h ~ N(0, th^2 rho^2 A / d^2), A = H R_pre H^T.
    Exact E[X Z^k], X = (a.y)^T R_pre (a.y), via (7.1)."""

    def __init__(self, R, t, kmax, th=1.0):
        n = t + 1
        self.a = np.full(n, 1.0 / n)
        Rp = R[:n, :n]
        H = np.eye(n) - np.outer(np.ones(n), self.a)
        self.A = H @ Rp @ H.T
        self.th = th
        self.Rp = Rp
        self.st = []
        for k in range(kmax + 1):
            r = occ(n, k + 2)
            lc = log_coef(r, self.a) + special.gammaln(k + 1)
            qf = np.einsum("si,ij,sj->s", r, self.A, r)
            cnt = np.einsum("si,ij,sj->s", r, Rp, r) - r @ np.diag(Rp)
            self.st.append((lc.astype(np.longdouble), qf.astype(np.longdouble), cnt.astype(np.longdouble)))
        self.dA = np.diag(self.A)

    def moments(self, rho2):
        c = self.th ** 2 * rho2 / (2 * D ** 2)
        M = [np.sum(np.exp(lc + c * qf) * cnt) for lc, qf, cnt in self.st]
        m = float(np.sum(self.a * np.exp(c * self.dA)))
        return M, m

    def bracket(self, rho2, n):
        M, m = self.moments(rho2)
        main = sum(cf * central_from_raw(M, m, j) for j, cf in enumerate(floor_poly_terms(n))) / m ** 2
        rem = A_rn(2, n, m) * central_from_raw(M, m, n)
        return float(main), float(rem)


def chi8_nodes(nq, scale):
    """|q|^2 = scale * chi^2_8 = 2 scale x, x ~ Gamma(4): generalised Gauss-Laguerre (alpha = 3)."""
    x, w = special.roots_genlaguerre(nq, 3)
    return 2 * scale * x, w / math.gamma(4)


class CrossRow:
    """Rows t > s. Conditional on the 2x2 query Gram (g_tt, g_ts, g_ss): joint centred Gaussian (h_t, h_s),
    Cov = th^2/d^2 [[g_tt A_tt, g_ts A_ts], [g_ts A_st, g_ss A_ss]]. 1/(Z_t Z_s) = int_0^1 dU / Z_U^2 (4.1).
    Exact mixed moments E[N Z_t^i Z_s^j] (N = u^T R_ts v), E[Q_tt Z_t^i Z_s^j], E[Q_ss Z_t^i Z_s^j]."""

    def __init__(self, R, t, s, kmax, th=1.0):
        nt, ns = t + 1, s + 1
        at, as_ = np.full(nt, 1.0 / nt), np.full(ns, 1.0 / ns)
        Ht = np.eye(nt) - np.outer(np.ones(nt), at)
        Hs = np.eye(ns) - np.outer(np.ones(ns), as_)
        self.Att = Ht @ R[:nt, :nt] @ Ht.T
        self.Ats = Ht @ R[:nt, :ns] @ Hs.T
        self.Ass = Hs @ R[:ns, :ns] @ Hs.T
        self.at, self.as_ = at, as_
        self.th = th
        Rts, Rtt, Rss = R[:nt, :ns], R[:nt, :nt], R[:ns, :ns]
        self.kmax = kmax
        # moment tables keyed by (kind, i, j)
        self.tab = {}

        def states(bt, bs):
            rt, rs = occ(nt, bt), occ(ns, bs)
            It, Is = np.repeat(np.arange(len(rt)), len(rs)), np.tile(np.arange(len(rs)), len(rt))
            return rt[It], rs[Is]

        for i in range(kmax + 1):
            for j in range(kmax + 1 - i):
                for kind, (bt, bs) in (("N", (i + 1, j + 1)), ("Qt", (i + 2, j)), ("Qs", (i, j + 2))):
                    rt, rs = states(bt, bs)
                    lc = log_coef(rt, at) + log_coef(rs, as_) + special.gammaln(i + 1) + special.gammaln(j + 1)
                    q1 = np.einsum("si,ij,sj->s", rt, self.Att, rt)
                    q2 = 2 * np.einsum("si,ij,sj->s", rt, self.Ats, rs)
                    q3 = np.einsum("si,ij,sj->s", rs, self.Ass, rs)
                    if kind == "N":
                        cnt = np.einsum("si,ij,sj->s", rt, Rts, rs)
                    elif kind == "Qt":
                        cnt = np.einsum("si,ij,sj->s", rt, Rtt, rt) - rt @ np.diag(Rtt)
                    else:
                        cnt = np.einsum("si,ij,sj->s", rs, Rss, rs) - rs @ np.diag(Rss)
                    self.tab[(kind, i, j)] = tuple(x.astype(np.longdouble) for x in (lc, q1, q2, q3, cnt))

    def moments(self, g):
        """g = (g_tt, g_ts, g_ss) -> dict of mixed moments, and m_t, m_s."""
        c = self.th ** 2 / (2 * D ** 2)
        out = {}
        for key, (lc, q1, q2, q3, cnt) in self.tab.items():
            out[key] = np.sum(np.exp(lc + c * (g[0] * q1 + g[1] * q2 + g[2] * q3)) * cnt)
        mt = float(np.sum(self.at * np.exp(c * g[0] * np.diag(self.Att))))
        ms = float(np.sum(self.as_ * np.exp(c * g[2] * np.diag(self.Ass))))
        return out, mt, ms

    def bracket(self, g, n, nU=12, lam=1.0):
        """int_0^1 [E N S_{2,n}(Z_U; m_U) +- A_{2,n}(m_U) E W d_U^n] dU, W = (lam Q_tt + Q_ss/lam)/2 (4.3)."""
        mom, mt, ms = self.moments(g)
        u, w = special.roots_legendre(nU)
        u, w = (u + 1) / 2, w / 2
        main = rem = 0.0
        for U, wu in zip(u, w):
            m = U * mt + (1 - U) * ms

            def EZ(kind, l):          # E[kind * Z_U^l]
                return sum(math.comb(l, i) * U ** i * (1 - U) ** (l - i) * mom[(kind, i, l - i)] for i in range(l + 1))

            def Ed(kind, j):          # E[kind * (1 - Z_U/m)^j]
                return sum(math.comb(j, l) * (-1.0 / m) ** l * EZ(kind, l) for l in range(j + 1))

            mn = sum(cf * Ed("N", j) for j, cf in enumerate(floor_poly_terms(n))) / m ** 2
            ew = (lam * Ed("Qt", n) + Ed("Qs", n) / lam) / 2
            main += wu * float(mn)
            rem += wu * A_rn(2, n, m) * float(ew)
        return main, rem


def wishart_nodes(Rq, n1, nz, n2):
    """Gram of (q_t, q_s) per channel ~ N(0, Rq), 8 channels: G = L W L^T, W = [[R1^2, R1 Z], [R1 Z, Z^2 + R2^2]],
    R1 ~ chi_8, Z ~ N(0,1), R2 ~ chi_7 (answer (8.3)). Returns (g_tt, g_ts, g_ss) arrays and weights."""
    x1, w1 = special.roots_genlaguerre(n1, 3)
    w1 = w1 / math.gamma(4)
    z, wz = np.polynomial.hermite_e.hermegauss(nz)
    wz = wz / wz.sum()
    x2, w2 = special.roots_genlaguerre(n2, 2.5)
    w2 = w2 / math.gamma(3.5)
    R1, Z, R2 = np.meshgrid(np.sqrt(2 * x1), z, np.sqrt(2 * x2), indexing="ij")
    W = np.einsum("i,j,k->ijk", w1, wz, w2).ravel()
    R1, Z, R2 = R1.ravel(), Z.ravel(), R2.ravel()
    L = np.linalg.cholesky(Rq)
    W11, W12, W22 = R1 ** 2, R1 * Z, Z ** 2 + R2 ** 2
    gtt = L[0, 0] ** 2 * W11
    gts = L[0, 0] * (L[1, 0] * W11 + L[1, 1] * W12)
    gss = L[1, 0] ** 2 * W11 + 2 * L[1, 0] * L[1, 1] * W12 + L[1, 1] ** 2 * W22
    return np.stack([gtt, gts, gss], 1), W
