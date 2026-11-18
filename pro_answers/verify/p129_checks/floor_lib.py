"""Shared helpers for the P127 Jensen-floor checks (toy model of the P126 referee report)."""
import itertools
import math
import numpy as np
import mpmath as mp
from common import R_of

D = 8


def toy_R(T):
    i = np.arange(T)
    C = 0.5 * np.eye(T) + 0.5 * np.exp(-np.abs(i[:, None] - i[None, :]) / 3)
    return R_of(C, 1e-6)


def signed_R(T):
    """PSD correlation with negative entries: Schur product of PSD kernels."""
    i = np.arange(T)
    dd = np.abs(i[:, None] - i[None, :])
    C = 0.5 * np.eye(T) + 0.5 * np.exp(-dd / 3) * np.cos(np.pi * dd / 2)
    return R_of(C, 1e-6)


def centering(a):
    return np.eye(len(a)) - np.outer(np.ones(len(a)), a)


def row_sigma(R, t, rho2):
    """Cov(h | q) for causal row of prefix length t, ||q||^2 = rho2, d=8, theta=1."""
    a = np.full(t, 1.0 / t)
    H = centering(a)
    return rho2 / D ** 2 * H @ R[:t, :t] @ H.T, a


def multisets(T, j):
    """Occupancy vectors (N x T int) of all multisets of size j, and multinomial coefficients."""
    if j == 0:
        return np.zeros((1, T), int), np.ones(1)
    occ = []
    for comb in itertools.combinations_with_replacement(range(T), j):
        c = np.bincount(comb, minlength=T)
        occ.append(c)
    occ = np.array(occ)
    lw = math.lgamma(j + 1) - np.sum([[math.lgamma(x + 1) for x in r] for r in occ], axis=1)
    return occ, np.exp(lw)


def block_multisets(sizes, degs):
    """Combined occupancy for several blocks, block b getting a multiset of size degs[b]."""
    parts = [multisets(n, j) for n, j in zip(sizes, degs)]
    occ, w = parts[0]
    for o2, w2 in parts[1:]:
        occ = np.concatenate([np.repeat(occ, len(o2), 0), np.tile(o2, (len(occ), 1))], 1)
        w = np.outer(w, w2).ravel()
    return occ, w


def moments_f64(Sig, wts, blocks, betas, coefs, degs_list, poly=None):
    """E[X * prod_b Z_b^{deg_b}] for X = sum_k coefs_k e^{beta_k.h} (times optional (h_w)^2 factor).

    blocks: list of index arrays (into h); wts: list of weight arrays per block.
    poly: index w, multiplies each monomial by h_w^2 (Gaussian derivative formula)."""
    out = {}
    B = np.asarray(betas, float)
    qb = np.einsum('ki,ij,kj->k', B, Sig, B)
    SB = B @ Sig
    for degs in degs_list:
        occ, w = block_multisets([len(b) for b in blocks], degs)
        n_full = Sig.shape[0]
        C = np.zeros((len(occ), n_full))
        col = 0
        for b, wb in zip(blocks, wts):
            C[:, b] = occ[:, col:col + len(b)]
            w = w * np.prod(np.asarray(wb)[None, :] ** occ[:, col:col + len(b)], axis=1)
            col += len(b)
        SC = C @ Sig
        qc = np.einsum('ci,ci->c', C, SC)
        E = 0.5 * qc[:, None] + C @ SB.T + 0.5 * qb[None, :]
        val = np.exp(E)
        if poly is not None:
            mean_w = SC[:, poly][:, None] + SB[None, :, poly]
            val = val * (mean_w ** 2 + Sig[poly, poly])
        out[tuple(degs)] = float(w @ val @ np.asarray(coefs, float))
    return out


def moments_mp(Sig, a, monos, jmax, dps=50):
    """Single block, X = sum_k coef_k e^{beta_k.h} with monos = [(coef, {idx: mult})]; exact E[X Z^j], j=0..jmax."""
    mp.mp.dps = dps
    T = len(a)
    S = [[mp.mpf(float(Sig[i, k])) for k in range(T)] for i in range(T)]
    am = [mp.mpf(float(x)) for x in a]
    base = []
    for coef, beta in monos:
        qb = mp.fsum(mi * mk * S[i][k] for i, mi in beta.items() for k, mk in beta.items())
        base.append((mp.mpf(float(coef)) * mp.exp(qb / 2), list(beta.items())))
    res = []
    for j in range(jmax + 1):
        occ, w = multisets(T, j)
        tot = mp.mpf(0)
        for c, wc in zip(occ, w):
            nz = [i for i in range(T) if c[i]]
            wt = mp.mpf(int(round(wc)))
            for i in nz:
                wt *= am[i] ** int(c[i])
            phi = [mp.fsum(int(c[i]) * S[k][i] for i in nz) for k in range(T)]
            qc = mp.fsum(int(c[k]) * phi[k] for k in nz)
            ephi = [mp.exp(x) for x in phi]
            inner = mp.fsum(b0 * mp.fprod(ephi[i] ** mi for i, mi in bl) for b0, bl in base)
            tot += wt * mp.exp(qc / 2) * inner
        res.append(tot)
    return res


def pair_monos(pairs):
    """{(u,v): coef} -> monos for y_u y_v."""
    out = []
    for (u, v), c in pairs.items():
        out.append((c, {u: 2} if u == v else {u: 1, v: 1}))
    return out


def central_from_raw(M, m, n):
    """E[X (1-Z/m)^n] from raw moments M[j] = E[X Z^j]; returns value and cancellation factor."""
    terms = [(-1) ** j * math.comb(n, j) * M[j] / m ** j for j in range(n + 1)]
    if isinstance(M[0], mp.mpf):
        val = mp.fsum(terms)
        absum = mp.fsum(abs(x) for x in terms)
    else:
        val = sum(terms)
        absum = sum(abs(x) for x in terms)
    return val, absum / abs(val) if val != 0 else float('inf')


def S_poly_moment(M, m, r, n):
    """E[X S_{r,n}(Z;m)] from raw moments."""
    tot = 0
    for j in range(n):
        cj, _ = central_from_raw(M, m, j)
        tot += math.comb(r + j - 1, j) * cj
    return tot / m ** r


def A_rn(r, n, m):
    return sum(math.comb(n + j - 1, j) / m ** j for j in range(r))


def S_rn(z, m, r, n):
    x = 1 - z / m
    return sum(math.comb(r + j - 1, j) * x ** j for j in range(n)) / m ** r


def R_exact(z, m, r, n):
    """Exact remainder z^-r - S_{r,n}(z;m) by (2.1)."""
    x = 1 - z / m
    return x ** n * sum(math.comb(n + j - 1, j) * m ** (-j) * z ** (j - r) for j in range(r))


def D_p(Sig, a, p):
    m = float(a @ np.exp(np.diag(Sig) / 2))
    b = a * np.exp(np.diag(Sig) / 2) / m
    return float(b @ np.expm1(p * Sig) @ b), m


def gauss_sampler(Sig):
    w, Q = np.linalg.eigh(Sig)
    keep = w > 1e-14 * max(w.max(), 1e-300)
    return Q[:, keep] * np.sqrt(w[keep])


def gh_rule(L, npts):
    """Tensor Gauss-Hermite (probabilists') points h = L xi and weights for N(0, L L^T)."""
    x, wx = np.polynomial.hermite_e.hermegauss(npts)
    wx = wx / math.sqrt(2 * math.pi)
    k = L.shape[1]
    grids = np.meshgrid(*([x] * k), indexing='ij')
    wgr = np.meshgrid(*([wx] * k), indexing='ij')
    xi = np.stack([g.ravel() for g in grids], 1)
    wt = np.prod(np.stack([g.ravel() for g in wgr], 1), 1)
    return xi @ L.T, wt


def mc_stats(x):
    return float(np.mean(x)), float(np.std(x) / math.sqrt(len(x)))
