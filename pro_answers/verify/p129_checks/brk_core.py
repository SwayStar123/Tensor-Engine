"""Core for the P129 section 1-2 referee checks: exact conditional two-row moments E[N Z_t^i Z_s^j], truth, mp polynomials.
Toy: d = 8, theta = 1, R = R_of(C, 1e-6), row t has t+1 keys (uniform a), N = x_t^T R x_s (x = a e^X), Z = sum x."""
import math
import os
import numpy as np
import mpmath as mp
from scipy import special
from headlaw import occ, log_coef
from hl_common import cov_C, R_of

D = 8
LD = np.longdouble
mp.mp.dps = 50
PAIRS = [(1, 0), (2, 1), (5, 2), (7, 6)]
NODES = {"q8r.3": (8.0, 2.4, 8.0), "q26r.3": (26.0, 7.8, 26.0)}
KMAX = 12
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "brk_cache")


def toy_R(T=8):
    return R_of(cov_C(T))


def blocks(R, t, s):
    nt, ns = t + 1, s + 1
    at, as_ = np.full(nt, 1.0 / nt), np.full(ns, 1.0 / ns)
    Ht, Hs = np.eye(nt) - np.outer(np.ones(nt), at), np.eye(ns) - np.outer(np.ones(ns), as_)
    return at, as_, Ht @ R[:nt, :nt] @ Ht.T, Ht @ R[:nt, :ns] @ Hs.T, Hs @ R[:ns, :ns] @ Hs.T


def gamma(R, t, s, g):
    """Joint covariance of centred scores (X_t, X_s) given the query Gram g = (g_tt, g_ts, g_ss)."""
    _, _, Att, Ats, Ass = blocks(R, t, s)
    return D ** -2 * np.block([[g[0] * Att, g[1] * Ats], [g[1] * Ats.T, g[2] * Ass]])


def moments(R, t, s, g, K=KMAX):
    """M[i, j] = E[N Z_t^i Z_s^j | g] for i + j <= K (longdouble), via occupancy (as CrossRow 'N', separable quad form)."""
    nt, ns = t + 1, s + 1
    at, as_, Att, Ats, Ass = blocks(R, t, s)
    Rts = R[:nt, :ns]
    c = LD(1) / (2 * D ** 2)
    M = np.zeros((K + 1, K + 1), LD)
    for i in range(K + 1):
        for j in range(K + 1 - i):
            rt, rs = occ(nt, i + 1), occ(ns, j + 1)
            e1 = np.exp(LD(1) * (log_coef(rt, at) + math.lgamma(i + 1)) + c * g[0] * np.einsum("si,ij,sj->s", rt, Att, rt))
            e3 = np.exp(LD(1) * (log_coef(rs, as_) + math.lgamma(j + 1)) + c * g[2] * np.einsum("si,ij,sj->s", rs, Ass, rs))
            A2 = (2 * c * g[1] * (rt @ Ats)).astype(LD)
            Bm = (rt @ Rts).astype(LD)
            step = max(1, 2_000_000 // len(rs))
            tot = LD(0)
            for a0 in range(0, len(rt), step):
                sl = slice(a0, a0 + step)
                tot += np.sum(e1[sl, None] * e3[None, :] * np.exp(A2[sl] @ rs.T.astype(LD)) * (Bm[sl] @ rs.T.astype(LD)))
            M[i, j] = tot
    return M


def get_moments(pair, node):
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, f"M_{pair[0]}_{pair[1]}_{node}.npy")
    if not os.path.exists(f):
        np.save(f, moments(toy_R(), *pair, NODES[node]))
    return np.load(f)


def sampler(R, t, s, g):
    G = gamma(R, t, s, g)
    lam, V = np.linalg.eigh(G)
    return V * np.sqrt(np.clip(lam, 0, None)), lam


def truth(R, t, s, g, N=1_000_000, seed=0, batch=500_000):
    """(value, se) of E[N/(Z_t Z_s)] and E[N/(Z_t^2 Z_s^2)]: GH if rank <= 3, else antithetic MC."""
    nt, ns = t + 1, s + 1
    at, as_ = np.full(nt, 1.0 / nt), np.full(ns, 1.0 / ns)
    Rts = R[:nt, :ns]
    L, lam = sampler(R, t, s, g)
    keep = lam > 1e-12 * lam.max()
    L = L[:, keep]
    w_at = np.concatenate([at, np.zeros(ns)])
    w_as = np.concatenate([np.zeros(nt), as_])

    def vals(h):
        y = np.exp(h)
        Zt, Zs = (y[:, :nt] * at).sum(1), (y[:, nt:] * as_).sum(1)
        Nn = np.einsum("bu,uv,bv->b", y[:, :nt] * at, Rts, y[:, nt:] * as_)
        return np.stack([Nn / (Zt * Zs), Nn / (Zt * Zs) ** 2])

    dim = L.shape[1]
    if dim <= 3:
        n = 60
        x, w = np.polynomial.hermite_e.hermegauss(n)
        w = w / w.sum()
        grids = np.meshgrid(*([x] * dim), indexing="ij")
        WW = np.einsum(",".join("abc"[k] for k in range(dim)) + "->" + "abc"[:dim], *[w] * dim)
        Z = np.stack([gr.ravel() for gr in grids], 1)
        v = vals(Z @ L.T)
        return [(float((v[r] * WW.ravel()).sum()), 0.0) for r in range(2)]
    rng = np.random.default_rng(seed)
    S = np.zeros(2)
    S2 = np.zeros(2)
    for b0 in range(0, N, batch):
        z = rng.standard_normal((batch, dim))
        v = (vals(z @ L.T) + vals(-z @ L.T)) / 2
        S += v.sum(1)
        S2 += (v * v).sum(1)
    m = S / N
    return [(float(m[r]), float(math.sqrt(max(S2[r] / N - m[r] ** 2, 0) / N))) for r in range(2)]


# ---------------------------------------------------------------- mp polynomials in (z, w): dict {(a, b): coef}
def to_mp(x):
    return mp.mpf(np.format_float_positional(x, precision=22, unique=False)) if isinstance(x, np.longdouble) else mp.mpf(x)


def padd(*ps):
    out = {}
    for p in ps:
        for k, v in p.items():
            out[k] = out.get(k, 0) + v
    return out


def pmul(p, q):
    out = {}
    for (a, b), v in p.items():
        for (c, d), u in q.items():
            out[(a + c, b + d)] = out.get((a + c, b + d), 0) + v * u
    return out


def pscale(p, c):
    return {k: v * c for k, v in p.items()}


def ppow(p, n):
    out = {(0, 0): mp.mpf(1)}
    for _ in range(n):
        out = pmul(out, p)
    return out


def functional(p, M):
    """sum coef * M[a, b]  (M: longdouble raw moment table) in mp."""
    return mp.fsum(v * to_mp(M[a, b]) for (a, b), v in p.items())


def maxdeg(p):
    return max(a + b for (a, b), v in p.items() if v != 0)


def residual(R, t, s, g, Lfun, r, N=8_000_000, seed=1, batch=500_000):
    """(mean, se) of N (1/(Z_t Z_s)^r - L(Z_t, Z_s)) over antithetic conditional samples (control-variate truth)."""
    nt, ns = t + 1, s + 1
    at, as_ = np.full(nt, 1.0 / nt), np.full(ns, 1.0 / ns)
    Rts = R[:nt, :ns]
    L, lam = sampler(R, t, s, g)
    L = L[:, lam > 1e-12 * lam.max()]
    rng = np.random.default_rng(seed)

    def val(h):
        y = np.exp(h)
        Zt, Zs = (y[:, :nt] * at).sum(1), (y[:, nt:] * as_).sum(1)
        Nn = np.einsum("bu,uv,bv->b", y[:, :nt] * at, Rts, y[:, nt:] * as_)
        return Nn * ((Zt * Zs) ** -r - Lfun(Zt, Zs))

    S = S2 = 0.0
    for b0 in range(0, N, batch):
        z = rng.standard_normal((batch, L.shape[1]))
        v = (val(z @ L.T) + val(-z @ L.T)) / 2
        S += v.sum()
        S2 += (v * v).sum()
    m = S / N
    return m, math.sqrt(max(S2 / N - m * m, 0) / N)
