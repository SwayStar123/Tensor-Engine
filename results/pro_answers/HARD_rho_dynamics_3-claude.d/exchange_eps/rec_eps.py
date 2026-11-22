"""T = 1, B = 1 limit recursion with a damped sign step q(x) = x/(|x|+1) (EXCHANGE_EPS.md 3). Deterministic quadrature."""
import numpy as np
from math import sqrt, pi, erf

SQ2PI = sqrt(2 * pi)
def phi(x): return np.exp(-x * x / 2) / SQ2PI
from scipy.special import ndtr as Phi
def q(x): return x / (np.abs(x) + 1)

def trap(xs):
    w = np.zeros_like(xs); d = np.diff(xs); w[:-1] += d / 2; w[1:] += d / 2; return w

ZG = np.linspace(-8, 8, 641); ZW = trap(ZG) * phi(ZG)          # z grid (zeta / sigma1), node at 0
TG = np.linspace(0, 8, 321); TW = trap(TG) * phi(TG)           # |uhat| / sd, half line (weight phi, not 2 phi)
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(60); GH_W = GH_W / GH_W.sum()

def Tfun(t):
    """T(t) = E[q(t Z) Z], Z ~ N(0,1); odd, increasing, -> sgn(t) sqrt(2/pi). eps = 0: t = +-inf."""
    t = np.asarray(t, float)
    z = np.linspace(0, 9, 3601); w = trap(z) * phi(z) * 2
    with np.errstate(invalid="ignore"):
        val = (w * z * z * np.abs(t)[..., None] / (1 + np.abs(t)[..., None] * z)).sum(-1)
    val = np.where(np.isinf(t), sqrt(2 / pi), val)
    return np.sign(t) * val

def m1(a, tau):   # E relu(a + tau N)
    return a * Phi(a / tau) + tau * phi(a / tau)
def m2(a, tau):   # E relu(a + tau N)^2
    return (a * a + tau * tau) * Phi(a / tau) + a * tau * phi(a / tau)

def recursion(L, c, eta1, eta2, eps1, eps2, sigma1=1.0, sigma2=1.0, q0=1.0, R=1.0, s=1.0):
    """eps_i = 0 gives the exact-sign recursion (LIMIT.md 2.1). Returns dict with Gram, rho1, makeup2, <r, sum U>."""
    gam2 = sigma1 ** 2 * sigma2 ** 2 / 2
    ql = q0 + np.arange(L + 1) * c * c * gam2          # ql[l-1] = q_l, l = 1..L+1
    pl = R / ql
    S2 = q0; omega = 1.0; sumcov = 0.0; drift_sum = 0.0
    nus, taus, psis, noise, ED2 = [], [], [], [], []
    DG = np.zeros((L, L)); mus = []; omegas = []; kappas = []
    xs = np.linspace(-8, 8, 1601); xw = trap(xs) * phi(xs)      # standardized delta grid
    for l in range(1, L + 1):
        s_l = sqrt(ql[l - 1]); S_l = sqrt(S2); p = pl[l]          # p_{l+1}
        omega = min((q0 + c * c * sumcov) / (S_l * s_l), 1.0); omegas.append(omega)
        mu = c * c * sigma1 ** 2 / (S_l * s_l) * drift_sum; mus.append(mu)
        su = sigma2 * sqrt(p); u = su * TG
        tt = u / eps1 if eps1 > 0 else np.full_like(u, np.inf)
        f = mu * u - eta1 * s * omega * Tfun(tt)
        if eps1 == 0: f[0] = 0.0
        tau = max(sigma1 * sqrt(max(1 - omega ** 2, 0.0)), 1e-9)
        a = sigma1 * omega * ZG[:, None]
        pos = ZG > 0
        mp, mm = m1(a + f[None, :], tau), m1(a - f[None, :], tau)
        mbar = ((mp + mm) * TW[None, :]).sum(1)                   # E[relu(z1) | zeta], valid for zeta > 0
        Erelu2 = (ZW[pos] * ((m2(a + f[None, :], tau) + m2(a - f[None, :], tau)) * TW[None, :]).sum(1)[pos]).sum() \
            + (ZW[~pos] * m2(a[:, 0], tau)[~pos]).sum()
        nu = (ZW[pos] * ((mp - mm) * (u * TW)[None, :]).sum(1)[pos]).sum() / p
        cov01 = (ZW[pos] * sigma1 * ZG[pos] * mbar[pos]).sum()
        kappa = (ZW[pos] * mbar[pos]).sum(); kappas.append(kappa)
        d = sqrt(p) * xs                                           # delta_{l+1} values
        if eps2 > 0:
            Psi2 = (ZW[pos][None, :] * q(d[:, None] * sigma1 * ZG[pos][None, :] / eps2) * mbar[pos][None, :]).sum(1)
        else:
            Psi2 = np.sign(d) * kappa
        psi = nu * d - eta2 * s * Psi2                             # D_l as a function of standardized x
        tau_l = (xw * d * Psi2).sum() / p
        nus.append(nu); taus.append(tau_l); psis.append(psi); noise.append(sigma2 ** 2 * Erelu2)
        ED2.append((xw * psi * psi).sum())
        DG[l - 1, l - 1] = ED2[-1]
        for k in range(1, l):                                      # E[D_k D_l], corr r = sqrt(q_{k+1}/q_{l+1})
            r = sqrt(ql[k] / ql[l])
            # X = delta_{l+1} (std), Y = delta_{k+1} (std) = r X + sqrt(1-r^2) N
            yy = r * xs[:, None] + sqrt(max(1 - r * r, 0)) * GH_X[None, :]
            Gk = (np.interp(yy, xs, psis[k - 1]) * GH_W[None, :]).sum(1)
            DG[k - 1, l - 1] = DG[l - 1, k - 1] = (xw * psi * Gk).sum()
        sumcov += sigma2 ** 2 * cov01
        drift_sum += nu - eta2 * s * tau_l
        S2 = q0 + c * c * (sum(noise) + DG[:l, :l].sum())
    G = c * c * DG.copy(); G[np.diag_indices(L)] += c * c * np.array(noise)
    D = np.trace(G); Q = G.sum()
    # <r, U_l>/c = nu_l R/s_{L+1} - eta2 s tau_l R / s_{L+1}  (Stein)
    rU = c * (np.array(nus) - eta2 * s * np.array(taus)) * R / sqrt(ql[L])
    return dict(G=G, rho1=(Q / D - 1) / (L - 1) if L > 1 else float("nan"), J=Q / D, makeup2=Q / q0, S2=S2,
                rU=rU.sum(), nus=np.array(nus), taus=np.array(taus), mus=np.array(mus), omegas=np.array(omegas),
                kappas=np.array(kappas), drift2=c * c * DG.sum() / q0, ED2=np.array(ED2), noise=np.array(noise),
                q=ql, p=pl)

if __name__ == "__main__":
    for e in (0.0, 1e-3, 0.1, 1.0, 10.0):
        o = recursion(4, 0.5, 0.5, 0.7, e, e, 1.2, 1.3)
        print(e, round(o["rho1"], 5), round(o["makeup2"], 4), round(o["rU"], 4))
