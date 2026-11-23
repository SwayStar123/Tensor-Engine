"""Exact expectation of a ratio of Gaussian quadratic forms (part A's theorem), and its token-block reduction.

Theorem. d ~ N(0, Gamma) in R^K, S >= 0, d'Sd > 0 a.s.  Then
    E[d'S^2 d / d'S d] = int_0^inf det(I + 2t S Gamma)^(-1/2) tr(S^2 Gamma (I + 2t S Gamma)^-1) dt.
With M = Gamma^(1/2) S Gamma^(1/2) = W diag(lam) W' and a_k = (W' Gamma^(1/2) S^2 Gamma^(1/2) W)_kk this is
    int_0^inf prod_k (1 + 2 t lam_k)^(-1/2) sum_k a_k / (1 + 2 t lam_k) dt.
Token form (S = Z Z', Z the K x V' one-hot membership): D = Z'd ~ N(0, Sig), Sig = Z' Gamma Z, C = diag(counts):
    E[D'CD / D'D],  lam = eig(Sig),  a_k = lam_k u_k' C u_k.
Independent extra coordinates (variance sig_j, weight c_j; e.g. Poissonised tail tokens) multiply/add their factors."""
import math
import numpy as np


def integrate(lam, a, extra_logF=None, extra_T=None, points=900, grid=None):
    """int prod(1+2t lam)^(-1/2) [sum a/(1+2t lam) + extra_T(t)] exp(extra_logF(t)) dt on a log grid."""
    lam = np.asarray(lam, float)
    a = np.asarray(a, float)
    keep = lam > 1e-13 * lam.max()
    lam, a = lam[keep], a[keep]
    t = grid if grid is not None else default_grid(lam.sum(), lam.min(), points)
    f = np.empty_like(t)
    for i in range(0, len(t), 64):
        q = 1 + 2 * t[i:i + 64, None] * lam[None, :]
        logF = -0.5 * np.log(q).sum(1)
        T = (a / q).sum(1)
        if extra_logF is not None:
            logF = logF + extra_logF[i:i + 64]
            T = T + extra_T[i:i + 64]
        f[i:i + 64] = T * np.exp(logF) * t[i:i + 64]
    u = np.log(t)
    return float(((f[1:] + f[:-1]) / 2 * np.diff(u)).sum())


def default_grid(trace, lam_min, points=900):
    return np.exp(np.linspace(math.log(1e-8 / trace), math.log(1e10 / lam_min), points))


def ratio_general(S, Gamma, points=900):
    """E[d'S^2 d / d'S d], d ~ N(0, Gamma): dense, any PSD pair."""
    ev, evec = np.linalg.eigh(Gamma)
    keep = ev > 1e-12 * ev.max()
    R = evec[:, keep] * np.sqrt(ev[keep])
    M = R.T @ S @ R
    lam, Wm = np.linalg.eigh((M + M.T) / 2)
    B = S @ R @ Wm
    return integrate(np.maximum(lam, 0), (B * B).sum(0), points=points)


def ratio_tokens(Sig, c, points=900, **kw):
    """E[D'CD / D'D], D ~ N(0, Sig), C = diag(c)."""
    lam, U = np.linalg.eigh(Sig)
    lam = np.maximum(lam, 0)
    a = lam * ((U * U).T @ c)
    return integrate(lam, a, points=points, **kw)


def poisson_tail(t, mean, sig_of_c, chunk=2000):
    """Independent tokens with Poisson(mean_u) counts c, variance sig_u(c) (callable on (counts[:,None], index array)):
    returns (sum_u log E[(1+2t sig)^(-1/2)], sum_u E[c sig (1+2t sig)^(-3/2)] / E[(1+2t sig)^(-1/2)]) on the grid t."""
    from scipy.stats import poisson
    logF, T = np.zeros_like(t), np.zeros_like(t)
    order = np.argsort(mean)
    for i in range(0, len(order), chunk):
        idx = order[i:i + chunk]
        m = mean[idx]
        top = int(m.max() + 12 * math.sqrt(m.max()) + 20)
        cs = np.arange(0, top + 1, dtype=float)
        w = poisson.pmf(cs[None, :], m[:, None])                  # tokens x counts
        sig = sig_of_c(cs[None, :], idx)                          # tokens x counts
        for j in range(0, len(t), 100):
            q = 1 + 2 * t[j:j + 100, None, None] * sig[None]
            phi = (w[None] / np.sqrt(q)).sum(2)
            psi = (w[None] * cs[None, None, :] * sig[None] / q ** 1.5).sum(2)
            logF[j:j + 100] += np.log(phi).sum(1)
            T[j:j + 100] += (psi / phi).sum(1)
    return logF, T
