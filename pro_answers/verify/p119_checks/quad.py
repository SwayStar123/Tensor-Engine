"""P119 §3: L_e Laplace form (3.1), determinant integral (3.2), tail (3.3) and midpoint (3.4) bounds, the mu-integral
certificates, and the range-projected sign integral (3.5) with the null-block removal of §4.1."""
import numpy as np
from scipy import integrate
from common import check, summary

rng = np.random.default_rng(119)
CSTAR = 2 * np.sqrt(2) / np.pi
PHI = lambda x: np.exp(-x * x / 2) / np.sqrt(2 * np.pi)


def Kfun(t):
    return integrate.quad(lambda x: 2 * t / (x + t) ** 2 * PHI(x), 0, np.inf, epsabs=1e-14, epsrel=1e-13)[0]


TG = np.logspace(-9, 5, 3001)
KG = np.array([Kfun(t) for t in TG])


def Lvec(v, e):
    """L_e(v) = K(e/sqrt v)/sqrt v; e = 0 closed form."""
    v = np.asarray(v, float)
    if e == 0:
        return np.sqrt(2 / np.pi / v)
    t = np.clip(e / np.sqrt(v), TG[0], TG[-1])
    return np.interp(np.log(t), np.log(TG), KG) / np.sqrt(v)


def mu(z):
    if z == 0:
        return 1.0
    return integrate.quad(lambda w: np.exp(-w) * w * w / (w * w + z * z), 0, np.inf, epsabs=1e-14, epsrel=1e-13)[0]


# (3.1) Laplace form of L_e
err = 0
for e in (0.0, 0.05, 0.4, 3.0):
    for v in (0.01, 0.3, 1.0, 7.0):
        direct = integrate.quad(lambda z: 2 * PHI(z) * e / (e + np.sqrt(v) * z) ** 2, 0, 40, epsabs=1e-15,
                                epsrel=1e-13, limit=400, points=[e / np.sqrt(v)])[0] if e > 0 else np.sqrt(2 / np.pi / v)
        rhs = CSTAR * integrate.quad(lambda s: mu(np.sqrt(2) * e * s) * np.exp(-v * s * s), 0, np.inf, limit=400)[0]
        err = max(err, abs(rhs / direct - 1))
check("(3.1) L_e(v) = c* int mu(sqrt2 e s) exp(-v s^2) ds", err < 1e-6, f"max rel err {err:.1e} over 16 (e,v)")

# mu properties: |mu'| <= pi/2, |mu-1| <= pi z/2, truncation e^-W, midpoint bound
zs = np.concatenate([np.logspace(-4, 2, 60)])
mus = np.array([mu(z) for z in zs])
dmu = np.array([(mu(z * 1.0001) - mu(z * 0.9999)) / (0.0002 * z) for z in zs])
ms = np.array([2 * integrate.quad(lambda u: u * u * np.exp(-z * u) / (1 + u * u) ** 2, 0, np.inf)[0] for z in zs])
check("mu' = -2 int u^2 e^{-zu}/(1+u^2)^2", np.max(np.abs(-dmu - ms)) < 1e-5, f"max diff {np.max(np.abs(-dmu - ms)):.1e}")
check("|mu'| <= pi/2", np.max(-dmu) <= np.pi / 2, f"max |mu'| {np.max(-dmu):.4f} (bound {np.pi / 2:.4f}; sup at z->0)")
check("|mu-1| <= pi z/2", np.all(np.abs(mus - 1) <= np.pi * zs / 2 + 1e-12), f"max ratio {np.max(np.abs(mus - 1) / (np.pi * zs / 2)):.3f}")
worst_t, worst_d = 0, 0
for z in (0.05, 0.5, 2.0):
    for W in (5.0, 15.0):
        g = lambda w: np.exp(-w) * w * w / (w * w + z * z)
        tail = integrate.quad(g, W, np.inf)[0]
        worst_t = max(worst_t, tail / np.exp(-W))
        for Nw in (50, 400):
            h = W / Nw
            mid = h * np.sum(g((np.arange(Nw) + 0.5) * h))
            de = abs(mid - integrate.quad(g, 0, W, epsabs=1e-14, limit=200)[0])
            worst_d = max(worst_d, de / (W * W / (4 * Nw) * (1 + 3 * np.sqrt(3) / (8 * z))))
check("mu truncation <= e^-W", worst_t <= 1, f"max tail/e^-W {worst_t:.3f}")
check("mu midpoint <= W^2/(4N)(1+3sqrt3/(8z))", worst_d <= 1, f"max err/bound {worst_d:.2e}")


def rand_case(m, r):
    G = rng.standard_normal((m, m))
    C = G @ G.T / m + 0.3 * np.eye(m)
    F = rng.standard_normal((m, r))
    A = F @ F.T / r
    Bm = rng.standard_normal((m, m))
    return C, A, (Bm + Bm.T) / 2


def sqrtm(C):
    w, V = np.linalg.eigh(C)
    return V @ np.diag(np.sqrt(w)) @ V.T


def det_integrand(s, lam, nd, e):
    """c* mu(sqrt2 e s) det^{-1/2} tr[N (I+2s^2 M)^{-1}] in the eigenbasis of M (nd = diag of N there)."""
    f = 1 + 2 * s * s * lam
    return CSTAR * mu(np.sqrt(2) * e * s) * np.prod(f) ** -0.5 * np.sum(nd / f)


def det_integral(C, A, B, e, U=np.inf):
    Ch = sqrtm(C)
    lam, V = np.linalg.eigh(Ch @ A @ Ch)
    lam = np.clip(lam, 0, None)
    nd = np.diag(V.T @ Ch @ B @ Ch @ V)
    return integrate.quad(lambda s: det_integrand(s, lam, nd, e), 0, U, limit=500, epsabs=1e-13, epsrel=1e-11)[0], lam, nd


# (3.2) determinant integral vs Monte Carlo over x ~ N(0, C)
NS = 2_000_000
zmax = 0
for (m, r, e) in ((4, 4, 0.0), (5, 2, 0.0), (5, 2, 0.5), (6, 3, 2.0), (4, 1, 0.3)):
    C, A, B = rand_case(m, r)
    I, lam, nd = det_integral(C, A, B, e)
    x = rng.standard_normal((NS, m)) @ np.linalg.cholesky(C).T
    vals = np.einsum("ni,ij,nj->n", x, B, x) * Lvec(np.einsum("ni,ij,nj->n", x, A, x), e)
    z = (vals.mean() - I) / (vals.std() / np.sqrt(NS))
    zmax = max(zmax, abs(z))
    print(f"  (3.2) m={m} rank={r} e={e}: det-integral {I:.6f}, MC {vals.mean():.6f} z={z:+.2f}")
check("(3.2) determinant integral = E x'Bx L_e(x'Ax)", zmax < 4, f"max |z| {zmax:.2f} over 5 cases (2e6 draws each)")
# control: drop the det factor
C, A, B = rand_case(5, 2)
lam, V = np.linalg.eigh(sqrtm(C) @ A @ sqrtm(C))
I, lam, nd = det_integral(C, A, B, 0.5)
wrong = integrate.quad(lambda s: CSTAR * mu(np.sqrt(2) * 0.5 * s) * np.sum(nd / (1 + 2 * s * s * lam)), 0, 1e3, limit=500)[0]
check("control: (3.2) without det^{-1/2} differs", abs(wrong - I) > 0.05 * abs(I), f"{wrong:.4f} vs {I:.4f}")

# (3.3) tail and (3.4) midpoint discretisation, with P0 N P0 = 0 imposed
ratios_t, ratios_d, obs = [], [], []
for (m, r, e) in ((4, 4, 0.0), (6, 2, 0.0), (6, 1, 0.0), (5, 3, 0.7), (5, 5, 3.0)):
    C, A, B = rand_case(m, r)
    Ch = sqrtm(C)
    lam, V = np.linalg.eigh(Ch @ A @ Ch)
    act = lam > 1e-10
    Nt = V.T @ Ch @ B @ Ch @ V
    Nt[np.ix_(~act, ~act)] = 0                      # impose P0 N P0 = 0
    lam = np.where(act, lam, 0)
    nd = np.diag(Nt)
    nu = np.sum(np.abs(np.linalg.eigvalsh(Nt[np.ix_(act, act)])))
    lstar, rk, trM, opM = lam[act].min(), act.sum(), lam.sum(), lam.max()
    full = integrate.quad(lambda s: det_integrand(s, lam, nd, e), 0, np.inf, limit=1000, epsabs=1e-14, epsrel=1e-12)[0]
    for U in (2.0, 6.0, 20.0):
        tail = abs(full - integrate.quad(lambda s: det_integrand(s, lam, nd, e), 0, U, limit=1000, epsabs=1e-14)[0])
        bt = CSTAR * nu / ((rk + 1) * (2 * lstar) ** (rk / 2 + 1)) * U ** (-rk - 1)
        ratios_t.append(tail / bt)
        for Np in (20, 200, 2000):
            h = U / Np
            mid = h * sum(det_integrand((k + 0.5) * h, lam, nd, e) for k in range(Np))
            exact = integrate.quad(lambda s: det_integrand(s, lam, nd, e), 0, U, limit=1000, epsabs=1e-14)[0]
            bd = CSTAR * U * U * nu / (4 * Np) * (np.pi * e / np.sqrt(2) + 2 * U * (trM + 2 * opM))
            ratios_d.append(abs(mid - exact) / bd)
            obs.append((U, Np, abs(mid - exact), bd))
check("(3.3) tail <= bound", max(ratios_t) <= 1, f"max tail/bound {max(ratios_t):.3f}, min {min(ratios_t):.2e}")
check("(3.4) midpoint error <= bound", max(ratios_d) <= 1, f"max err/bound {max(ratios_d):.2e}")
U, Np, er, bd = obs[-1]
print(f"  (3.4) e.g. U={U}, N={Np}: actual {er:.2e}, bound {bd:.2e} (bound is O(1/N); actual O(1/N^2))")
# what the certified rule costs: panels for total error 1e-6 relative at the first case
C, A, B = rand_case(6, 2)
Ch = sqrtm(C)
lam = np.clip(np.linalg.eigvalsh(Ch @ A @ Ch), 0, None)
act = lam > 1e-10
lstar, rk, trM, opM = lam[act].min(), act.sum(), lam.sum(), lam.max()
nu = 1.0
for tol in (1e-3, 1e-6):
    U = (CSTAR * nu / ((rk + 1) * (2 * lstar) ** (rk / 2 + 1)) / (tol / 2)) ** (1 / (rk + 1))
    Np = CSTAR * U * U * nu / (4 * tol / 2) * (2 * U * (trM + 2 * opM))
    print(f"  certified rule, rank {rk}, lambda*={lstar:.3f}, tol {tol:g}*nu, e=0: U={U:.1f}, panels={Np:.2e}")

# (3.5) rank-one sign case: individual tau_ai diverge at e=0, the class-contracted tangent is finite (§4.1)
m, M = 3, 4                                   # input positions u, block positions s
Ntr, Nh, Kc = 5, 3, 2                         # training rows, held rows, classes (K=2: U has rank 1)
F = rng.standard_normal(((Ntr + Nh) * M, 1))  # rank-one transport kernel Pi = F F'
Pi = (F @ F.T).reshape(Ntr + Nh, M, Ntr + Nh, M)
J = rng.standard_normal((1, M, m))            # one channel: A = J' P J has rank one, m-1 null directions
G = rng.standard_normal((m, m))
C = G @ G.T / m + 0.5 * np.eye(m)
w = rng.uniform(0.5, 1.5, Ntr)
cls = np.array([0, 1, 1, 0, 0])
U_ = np.zeros((Ntr + Nh, Kc))
U_[:Ntr] = w[:, None] * (1 / Kc - np.eye(Kc)[cls])
NC = J.shape[0]
T_adj = lambda X: np.einsum("asit,ai->st", Pi, X)           # T*(X)_{ss'}
T_fwd = lambda Q: np.einsum("asit,st->ai", Pi, Q)           # T(Q)_{ai}
P = T_adj(U_ @ U_.T)
A = sum(J[c].T @ P @ J[c] for c in range(NC))               # (4.3), alpha = sigma_o = 1
Ch = sqrtm(C)
lam, V = np.linalg.eigh(Ch @ A @ Ch)
act = lam > 1e-10 * lam.max()
print(f"  rank-one case: eigenvalues of C^1/2 A C^1/2 = {np.round(lam, 6)}")


def MA(e, project):
    """E[x x' L_e(x'Ax)] via the determinant form; project=True keeps only P+ (3.5)."""
    lamc = np.where(act, lam, 0)
    def ent(s, k):
        f = 1 + 2 * s * s * lamc
        return CSTAR * mu(np.sqrt(2) * e * s) * np.prod(f) ** -0.5 / f[k]
    D = np.zeros(m)
    for k in range(m):
        if project and not act[k]:
            continue
        D[k] = integrate.quad(lambda s: ent(s, k), 0, np.inf, limit=800, epsabs=1e-13)[0]
    return Ch @ V @ np.diag(D) @ V.T @ Ch


tauU = lambda Mx: T_fwd(sum(J[c] @ Mx @ J[c].T for c in range(NC))) @ U_
ref = tauU(MA(0.0, True))
for e in (1e-1, 1e-2, 1e-3, 1e-4):
    full = MA(e, False)
    print(f"  e={e:g}: max|tau_ai| (full) {np.abs(T_fwd(sum(J[c] @ full @ J[c].T for c in range(NC)))).max():.3f} "
          f"(diverges like log 1/e), "
          f"|tauU(full,e) - tauU(proj,0)| = {np.abs(tauU(full) - ref).max():.2e}")
d4 = np.abs(tauU(MA(1e-4, False)) - ref).max()
check("(3.5) projected sign tangent = lim_{e->0} full damped tangent (contracted)", d4 < 2e-2 * np.abs(ref).max(),
      f"diff at e=1e-4 {d4:.2e}, scale {np.abs(ref).max():.3f}")
# Monte Carlo at e=0 of the class-contracted integrand x' (sum_i U_ic B_ai) x L_0(x'Ax) (finite variance check by halves)
Bai = lambda: np.einsum("asit,csu,ctv->aiuv", Pi, J, J)      # B_ai[u,u'] (4.4 with alpha=sigma=1)
BU = np.einsum("aiuv,ic->acuv", Bai(), U_)
x = rng.standard_normal((1_000_000, m)) @ np.linalg.cholesky(C).T
L0 = np.sqrt(2 / np.pi / np.einsum("ni,ij,nj->n", x, A, x))
vals = np.einsum("ni,acij,nj->nac", x, BU, x) * L0[:, None, None]
z = (vals.mean(0) - ref) / (vals.std(0) / np.sqrt(len(x)) + 1e-300)
check("(3.5) MC of contracted sign integrand = projected determinant form", np.abs(z).max() < 4.5,
      f"max |z| {np.abs(z).max():.2f} over {z.size} (a,c) entries")
summary()
