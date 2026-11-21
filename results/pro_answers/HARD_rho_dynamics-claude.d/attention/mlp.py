"""T=1, B=1, probe=train, pre-norm ReLU-MLP residual stack, sign step: deterministic fixed-L limit recursion
(2-D Gauss-Legendre quadrature, no particles) and the alpha=1 ODE limit. s=+1, R=1. numpy only."""
import numpy as np
from math import erf, sqrt, pi

try:
    from scipy.special import ndtr as Phi
except Exception:
    _erf = np.vectorize(erf)
    Phi = lambda x: 0.5 * (1 + _erf(np.asarray(x) / sqrt(2)))
phi = lambda x: np.exp(-0.5 * x * x) / sqrt(2 * pi)
G1 = lambda u: phi(u) + u * Phi(u)                    # E (Z+u)_+
G2 = lambda u: (1 + u * u) * Phi(u) + u * phi(u)      # E (Z+u)_+^2

XG, WG = np.polynomial.legendre.leggauss(64)
XMAX = 9.0

def halfplane(t, om):
    """F(t)=E[1{x>0}(y+t)_+], F2=E[1{x>0}(y+t)_+^2], F11=E[x_+(y+t)_+], (x,y) std normal corr om; t array."""
    t = np.atleast_1d(np.asarray(t, float))
    om = min(max(om, 0.0), 1.0)
    sd = sqrt(max(1 - om * om, 0.0))
    kink = np.clip(-t / max(om, 1e-300), 0.0, XMAX)   # split the x integral at the ReLU kink
    out = np.zeros((3, t.size))
    for lo, hi in ((np.zeros_like(kink), kink), (kink, np.full_like(kink, XMAX))):
        half = (hi - lo) / 2
        x = lo[:, None] + half[:, None] * (XG[None, :] + 1)
        w = half[:, None] * WG[None, :] * phi(x)
        m = om * x + t[:, None]
        if sd < 1e-7:
            a, b = np.maximum(m, 0), np.maximum(m, 0) ** 2
        else:
            a, b = sd * G1(m / sd), sd * sd * G2(m / sd)
        out[0] += (w * a).sum(1)
        out[1] += (w * b).sum(1)
        out[2] += (w * x * a).sum(1)
    return out

# u ~ |N(0,1)| nodes (half line), weights sum to 1/2
_u, _wu = np.polynomial.legendre.leggauss(48)
UN = 4.5 * (_u + 1)
UW = 4.5 * _wu * phi(UN)

def block(om, mu_s, e1th, s1, s2):
    """Block scalars. mu_s = mu*sigma2*sqrt(p) (<=0), e1th = eta1*theta. Returns nbar=|nu|sqrt(p), kappa, hat, cov."""
    out = {}
    tp = (mu_s * UN - e1th) / s1          # shift when sign(u)=+1
    Fp, Fm, F0 = halfplane(tp, om), halfplane(-tp, om), halfplane(np.zeros(1), om)
    kap = s1 * (UW * (Fp[0] + Fm[0])).sum()
    nbar = -s1 * s2 * (UW * UN * (Fp[0] - Fm[0])).sum()
    m2 = (UW * (Fp[1] + Fm[1])).sum() + 0.5 - F0[1, 0]
    c11 = (UW * (Fp[2] + Fm[2])).sum()
    return nbar, kap, s2 * s2 * s1 * s1 * m2, s2 * s2 * s1 * s1 * c11

def recursion(L, c, s1, s2, e1, e2, q0):
    gam2 = s1 * s1 * s2 * s2 / 2
    q = q0 + np.arange(L + 1) * c * c * gam2          # q[l] = q_{l+1} (0-based: q[0]=q_1)
    nb, kp, hat = np.zeros(L), np.zeros(L), np.zeros(L)
    ED = np.zeros((L, L))
    sum_hat = sum_cov = sum_DD = 0.0
    msum = 0.0                                         # sum_k (nb_k + e2 sqrt(2/pi) kp_k) sqrt(q_{k+1})
    oms = np.zeros(L)
    for l in range(L):
        S2 = q0 + c * c * (sum_hat + sum_DD)
        S, sl = sqrt(S2), sqrt(q[l])
        om = (q0 + c * c * sum_cov) / (S * sl)
        oms[l] = om
        mu_s = -(c * c * s1 * s1 * s2 / (S * sl)) * msum / sqrt(q[l + 1])
        nb[l], kp[l], hat[l], cov = block(om, mu_s, e1 * sqrt(2 / pi) * om, s1, s2)
        r = np.sqrt(q[1:l + 2] / q[l + 1])            # r between delta_{k+1} (k<=l) and delta_{l+1}
        row = r * nb[:l + 1] * nb[l] + e2 * sqrt(2 / pi) * r * (nb[:l + 1] * kp[l] + nb[l] * kp[:l + 1]) \
            + e2 * e2 * kp[:l + 1] * kp[l] * (2 / pi) * np.arcsin(np.minimum(r, 1.0))
        ED[l, :l + 1] = row
        ED[:l + 1, l] = row
        sum_hat += hat[l]
        sum_cov += cov
        sum_DD += 2 * row[:l].sum() + row[l]
        msum += (nb[l] + e2 * sqrt(2 / pi) * kp[l]) * sqrt(q[l + 1])
    diag = hat + np.diag(ED)
    off = ED.sum() - np.trace(ED)
    return dict(rho=off / ((L - 1) * diag.sum()), d2=diag.mean(), nb=nb, kp=kp, hat=hat, om=oms, ED=ED,
                r_drift=off / ((L - 1) * np.trace(ED)), f=np.trace(ED) / diag.sum())

def ode(c0, s1, s2, e1, e2, q0, m=2000, rho0=1.0, eE=0.0):
    """alpha=1 limit (c=c0/L). rho0: probe-train input cosine (1 = probe is the training input).
    eE: per-coordinate sign step of the embedding (eta_E)."""
    N = K = 0.0
    den = 0.0
    h = 1.0 / m
    def rates(N, K):
        X = N * N + 2 * e2 * N * K * sqrt(2 / pi) + e2 * e2 * K * K          # block drift alone
        Xs = N * N + 2 * (eE / c0 + e2 * K) * N * sqrt(2 / pi) + (eE / c0 + e2 * K) ** 2 if c0 > 0 else 0.0
        om = rho0 / sqrt(1 + c0 * c0 * Xs / q0) if c0 > 0 else rho0 / sqrt(1 + eE * eE / q0)
        nb, kp, hat, _ = block(om, 0.0, e1 * sqrt(2 / pi) * om, s1, s2)
        return nb, kp, hat + nb * nb + 2 * e2 * nb * kp * sqrt(2 / pi) + e2 * e2 * kp * kp, om
    for i in range(m):                                                         # midpoint (RK2)
        a = rates(N, K)
        b = rates(N + 0.5 * h * a[0], K + 0.5 * h * a[1])
        N, K, den = N + h * b[0], K + h * b[1], den + h * b[2]
    X = N * N + 2 * e2 * N * K * sqrt(2 / pi) + e2 * e2 * K * K
    return X / den, dict(N=N, K=K, X=X, den=den, om_end=rates(N, K)[3])

if __name__ == "__main__":
    s1, s2, q0 = 1.2, 1.3, 1.0
    print("check vs LIMIT.md 9D: ODE c0=2 eta=(.5,.7):", ode(2.0, s1, s2, .5, .7, q0)[0])
    for L in (6,):
        R = recursion(L, 1 / sqrt(L), s1, s2, .5, .7, q0)
        print("check vs LIMIT.md 9A (0.1411):", R["rho"], "kappa", R["kp"], "nu", -R["nb"] * np.sqrt(q0 + np.arange(1, L + 1) / L * s1 * s1 * s2 * s2 / 2))
    for L in (16, 64, 256, 1024):
        print(L, recursion(L, 2.0 / L, s1, s2, .5, .7, q0)["rho"])
