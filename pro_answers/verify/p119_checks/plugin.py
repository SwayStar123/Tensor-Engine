"""P119 §7: conditional gain (7.1), derivative bound (7.2), the 1/V plug-in expansion (7.3)-(7.5) with remainder (7.4),
the heavy-tail counterexample (7.6), fixed-dimension curvature (7.7)-(7.8), squared-mean bias (7.9), and (7.10)."""
import math
import numpy as np
from scipy import integrate
from common import check, summary

rng = np.random.default_rng(1197)
C0 = math.sqrt(2 / math.pi)
PHI = lambda x: np.exp(-x * x / 2) / math.sqrt(2 * math.pi)
poch = lambda j: math.gamma(j + 0.5) / math.gamma(0.5)


def mu(z):
    if z == 0:
        return 1.0
    return integrate.quad(lambda w: np.exp(-w) * w * w / (w * w + z * z), 0, np.inf, epsabs=1e-14)[0]


def Lder(v, e, j=0):
    """j-th derivative of L_e at v from the Laplace form (3.1)."""
    return 2 * math.sqrt(2) / math.pi * integrate.quad(lambda s: mu(math.sqrt(2) * e * s) * (-s * s) ** j
                                                        * math.exp(-v * s * s), 0, np.inf, limit=400)[0]


TG = np.logspace(-8, 6, 1400)
KG = np.array([integrate.quad(lambda x: 2 * t / (x + t) ** 2 * PHI(x), 0, np.inf, epsabs=1e-14, limit=200)[0] for t in TG])


def L(v, e):
    v = np.asarray(v, float)
    if e == 0:
        return C0 / np.sqrt(v)
    return np.interp(np.log(np.clip(e / np.sqrt(v), TG[0], TG[-1])), np.log(TG), KG) / np.sqrt(v)


psi = lambda g, e: np.sign(g) if e == 0 else g / (np.abs(g) + e)

# (7.1) E[J psi_e(G)] = Cov(J,G) L_e(Var G)
zmax = 0
for e in (0.0, 0.3, 2.0):
    Gm = rng.standard_normal((4_000_000, 2)) @ np.array([[1.3, 0.0], [0.7, 0.9]]).T
    Jv, Gv = Gm[:, 0], Gm[:, 1]
    lhs = Jv * psi(Gv, e)
    rhs = np.cov(Jv, Gv)[0, 1] * 0 + (1.3 * 0.7) * L(0.7 ** 2 + 0.9 ** 2, e)
    zmax = max(zmax, abs((lhs.mean() - rhs) / (lhs.std() / math.sqrt(len(lhs)))))
check("(7.1) E[J psi(G)] = c L_e(Gamma)", zmax < 4, f"max |z| {zmax:.2f} (e = 0, 0.3, 2)")

# (7.2) |L_e^(j)(v)| <= sqrt(2/pi) (1/2)_j v^{-j-1/2}
worst = 0
for e in (0.0, 0.01, 0.3, 3.0):
    for v in (0.05, 1.0, 20.0):
        for j in range(4):
            worst = max(worst, abs(Lder(v, e, j)) / (C0 * poch(j) * v ** (-j - 0.5)))
check("(7.2) derivative bound (j=0..3)", worst <= 1 + 1e-9, f"max ratio {worst:.6f} (equality at e=0)")
Ldir = lambda v, e: integrate.quad(lambda z: 2 * PHI(z) * e / (e + math.sqrt(v) * z) ** 2, 0, 40, epsabs=1e-15,
                                   epsrel=1e-13, limit=400)[0]
fd = (Ldir(1.0 + 1e-4, 0.3) - Ldir(1.0 - 1e-4, 0.3)) / 2e-4
check("(7.2) Laplace-form derivative = FD of L", abs(fd - Lder(1.0, 0.3, 1)) < 1e-5, f"{fd:.7f} vs {Lder(1.0, 0.3, 1):.7f}")


# (7.3)-(7.5): heads g, h ~ N(0, Sigma) in R^d; X = |g|^2/d, Y = g.h/d, W = |h|^2/d (Y^2 <= XW)
d, sg, sh, rho = 2, 1.0, 1.2, 0.6
nu, muX = rho * sg * sh, sg ** 2
VarX = 2 * sg ** 4 / d
CovXY = (rho * sh / sg) * VarX                   # h = (rho sh/sg) g + independent part
Pop = rng.standard_normal((4_000_000, 2, d))
gP = sg * Pop[:, 0]
hP = sh * (rho * Pop[:, 0] + math.sqrt(1 - rho ** 2) * Pop[:, 1])
XP, YP, WP = (gP ** 2).sum(1) / d, (gP * hP).sum(1) / d, (hP ** 2).sum(1) / d
check("head moments (Var X, Cov(X,Y)) exact vs sample", abs(XP.var() / VarX - 1) < 0.01 and abs(np.cov(XP, YP)[0, 1] / CovXY - 1) < 0.01,
      f"Var X {XP.var():.4f}/{VarX:.4f}, Cov {np.cov(XP, YP)[0, 1]:.4f}/{CovXY:.4f}")
m4X, m4Y, sY2, EW = np.mean((XP - muX) ** 4), np.mean((YP - nu) ** 4), YP.var(), WP.mean()


def remainder_bound(V):
    qX = (m4X + 3 * (V - 1) * VarX ** 2) / V ** 3
    qY = (m4Y + 3 * (V - 1) * sY2 ** 2) / V ** 3
    pV = math.exp(-V * muX ** 2 / (8 * np.mean(XP ** 2)))
    dj = lambda j, v: C0 * poch(j) * v ** (-j - 0.5)
    return (dj(2, muX) / 2 * math.sqrt(sY2 / V) * math.sqrt(qX) + dj(3, muX / 2) / 6 * (abs(nu) + qY ** 0.25) * qX ** 0.75
            + C0 * math.sqrt(EW) * math.sqrt(pV) + 15 * C0 / 8 * abs(nu) * muX ** -0.5 * pV
            + 1.5 * C0 * muX ** -0.5 * math.sqrt(sY2 / V) * math.sqrt(pV))


for e in (0.0, 0.5):
    L0, L1, L2 = Lder(muX, e, 0), Lder(muX, e, 1), Lder(muX, e, 2)
    coef = L1 * CovXY + nu / 2 * L2 * VarX
    if e == 0:
        sgn = C0 * (3 * nu * VarX / (8 * muX ** 2.5) - CovXY / (2 * muX ** 1.5))
        check("(7.5) sign coefficient = (7.3) at e=0", abs(sgn - coef) < 1e-9, f"{sgn:.6f} vs {coef:.6f}")
    Vs, bias, se = (4, 8, 16, 32, 64), [], []
    for V in Vs:
        acc = []
        for _ in range(max(1, V // 4)):
            Z = rng.standard_normal((4_000_000 // V * 4 // max(1, V // 4), V, 2, d))
            g = sg * Z[:, :, 0]
            h = sh * (rho * Z[:, :, 0] + math.sqrt(1 - rho ** 2) * Z[:, :, 1])
            Xb, Yb = ((g ** 2).sum(-1) / d).mean(1), ((g * h).sum(-1) / d).mean(1)
            # control variate: subtract the exactly-mean-nu part Ybar*L(mu) (removes the leading noise)
            acc.append(Yb * (L(Xb, e) - L0))
        acc = np.concatenate(acc)
        bias.append(acc.mean())
        se.append(acc.std() / math.sqrt(len(acc)))
    bias, se = np.array(bias), np.array(se)
    Vv = np.array(Vs, float)
    print(f"  e={e}: predicted 1/V coefficient {coef:.5f}; V*bias = {np.round(Vv * bias, 4)} ± {np.round(Vv * se, 4)}")
    resid = np.abs(bias - coef / Vv)
    check(f"(7.3) bias -> coef/V (e={e})", abs(Vv[-1] * bias[-1] - coef) < 4 * Vv[-1] * se[-1] + 0.05 * abs(coef),
          f"V=64: V*bias {Vv[-1] * bias[-1]:.4f} ± {Vv[-1] * se[-1]:.4f} vs {coef:.4f}")
    check(f"(7.4) |R_V| <= bound (e={e})", all(resid <= np.array([remainder_bound(V) for V in Vs]) + 4 * se),
          f"|R_V| {np.round(resid, 5)} vs bound {np.round([remainder_bound(V) for V in Vs], 3)}")
    # control: a V^{-1/2} term is absent -- fit bias = a/sqrt V + c/V
    A = np.stack([Vv ** -0.5, 1 / Vv], 1)
    sol = np.linalg.lstsq(A / se[:, None], bias / se, rcond=None)[0]
    cov = np.linalg.inv((A / se[:, None]).T @ (A / se[:, None]))
    check(f"no V^-1/2 term (e={e})", abs(sol[0]) < 4 * math.sqrt(cov[0, 0]), f"fitted a = {sol[0]:+.4f} ± {math.sqrt(cov[0, 0]):.4f}")

# (7.6) Pareto(3/2): E sqrt(Xbar_V) = sqrt3 - 1/(3 sqrt V) + o(V^-1/2)
from scipy.special import erfc
s_ = 1e-5                                   # E e^{-sX} = 1.5 s^{3/2} Gamma(-3/2, s), by the incomplete-gamma recurrence
G_m12 = 2 * (s_ ** -0.5 * math.exp(-s_) - math.sqrt(math.pi) * erfc(math.sqrt(s_)))
lap = 1.5 * s_ ** 1.5 * (G_m12 - s_ ** -1.5 * math.exp(-s_)) / -1.5
check("incomplete-gamma form = quadrature at s=0.1", abs(1.5 * 0.1 ** 1.5 * (2 * (0.1 ** -0.5 * math.exp(-0.1) - math.sqrt(math.pi) * erfc(math.sqrt(0.1))) - 0.1 ** -1.5 * math.exp(-0.1)) / -1.5
      - integrate.quad(lambda x: math.exp(-0.1 * x) * 1.5 * x ** -2.5, 1, np.inf)[0]) < 1e-10, "")
check("(7.6) Laplace: E e^{-sX} = 1 - 3s + 2 sqrt(pi) s^{3/2} + o", abs((lap - 1 + 3 * s_) / s_ ** 1.5 - 2 * math.sqrt(math.pi)) < 0.05,
      f"coef {(lap - 1 + 3 * s_) / s_ ** 1.5:.4f} vs {2 * math.sqrt(math.pi):.4f}")
for V in (16, 256, 4096):
    vals = []
    for _ in range(max(1, V // 16)):
        X = rng.uniform(size=(16_000_000 // V * 16 // max(1, V // 16) // 4, V)) ** (-2 / 3)
        vals.append(np.sqrt(X.mean(1)))
    vals = np.concatenate(vals)
    c = math.sqrt(V) * (vals.mean() - math.sqrt(3))
    cse = math.sqrt(V) * vals.std() / math.sqrt(len(vals))
    print(f"  (7.6) V={V}: sqrt(V)(E sqrt Xbar - sqrt 3) = {c:.4f} ± {math.sqrt(V) * vals.std() / math.sqrt(len(vals)):.4f} "
          f"(claim -> -1/3)")
check("(7.6) V^-1/2 coefficient -> -1/3", abs(c + 1 / 3) < 4 * cse, f"{c:.4f} ± {cse:.4f} at V=4096")

# (7.7)-(7.8) one shared parameter: J in R^K, G jointly Gaussian
K = 3
H0 = np.eye(K) / K - 1 / K ** 2
Mx = rng.standard_normal((K + 1, K + 1))
Sfull = Mx @ Mx.T / (K + 1) + 0.2 * np.eye(K + 1)
Sig, cv, Gam = Sfull[:K, :K], Sfull[:K, K], Sfull[K, K]
Zs = rng.standard_normal((4_000_000, K + 1)) @ np.linalg.cholesky(Sfull).T
Jv, Gv = Zs[:, :K], Zs[:, K]
zmax = 0
for e in (0.0, 0.5, None):
    ps = Gv if e is None else psi(Gv, e)
    samp = ps ** 2 * np.einsum("nk,kl,nl->n", Jv, H0, Jv)
    if e is None:
        form = Gam * np.trace(H0 @ Sig) + 2 * cv @ H0 @ cv
    else:
        gq = np.linspace(-12, 12, 200000) * math.sqrt(Gam)
        wq = np.exp(-gq ** 2 / (2 * Gam)) / math.sqrt(2 * math.pi * Gam) * (gq[1] - gq[0])
        form = cv @ H0 @ cv / Gam ** 2 * np.sum(wq * gq ** 2 * psi(gq, e) ** 2) + \
            np.trace(H0 @ (Sig - np.outer(cv, cv) / Gam)) * np.sum(wq * psi(gq, e) ** 2)
        if e == 0:
            check("(7.8) sign: b = tr(H0 Sigma)", abs(form - np.trace(H0 @ Sig)) < 1e-6, f"{form:.6f}")
    zmax = max(zmax, abs((samp.mean() - form) / (samp.std() / math.sqrt(len(samp)))))
check("(7.7) fixed-dimension curvature (sign, damped, SGD)", zmax < 4, f"max |z| {zmax:.2f}")

# (7.9) E Q_V = (2/pi)[nu^2/mu + Var(Y - nu/mu X)/(mu V)] + O(V^-3/2)
cf = 2 / math.pi * np.var(YP - nu / muX * XP) / muX
Vs = (16, 64)
for V in Vs:
    Z = rng.standard_normal((2_000_000 // V * 8, V, 2, d))
    g = sg * Z[:, :, 0]
    h = sh * (rho * Z[:, :, 0] + math.sqrt(1 - rho ** 2) * Z[:, :, 1])
    Xb, Yb = ((g ** 2).sum(-1) / d).mean(1), ((g * h).sum(-1) / d).mean(1)
    q = 2 / math.pi * Yb ** 2 / Xb - 2 / math.pi * nu ** 2 / muX
    print(f"  (7.9) V={V}: V*bias = {V * q.mean():.4f} ± {V * q.std() / math.sqrt(len(q)):.4f}, predicted {cf:.4f}")
check("(7.9) squared-mean sign bias coefficient", abs(V * q.mean() - cf) < 4 * V * q.std() / math.sqrt(len(q)),
      f"V=64: {V * q.mean():.4f} vs {cf:.4f}")

# (7.10) Gamma = ||sum_i w_i r_i u_i'||_F^2 / n^2
n, N = 50, 6
u = rng.standard_normal((N, n))
w = rng.uniform(0.5, 1.5, N)
cl = rng.integers(0, K, N)
r = 1 / K - np.eye(K)[cl]
Gam1 = np.einsum("i,j,ij,ij->", w, w, (cl[:, None] == cl[None]) - 1 / K, u @ u.T) / n ** 2
Gam2 = np.linalg.norm(np.einsum("i,ik,in->kn", w, r, u)) ** 2 / n ** 2
check("(7.10) Gamma = ||sum w r u'||^2/n^2", abs(Gam1 - Gam2) < 1e-12, f"{Gam1:.6f} vs {Gam2:.6f}")
summary()
