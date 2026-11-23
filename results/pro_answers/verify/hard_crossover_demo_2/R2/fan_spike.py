"""Fan given a rank-one shared input direction of share s. Checks of the closed forms by seeded Monte Carlo.
A: T1.1 estimand 1/P_eff = E_d[d'S^2 d / d'S d]/tr S on S = (1-s) token blocks + s 11', real unigram counts.
B: direct sign-matrix MC of the in-batch action (P300 (8)) against A."""
import numpy as np
from scipy.special import erfc, erfcx
from numpy.polynomial.hermite_e import hermegauss
SP = "<scratch>"
p = np.load(SP + "/work/DATA/unigram.npy")
p = p / p.sum()
pi2, pi3 = float((p ** 2).sum()), float((p ** 3).sum())


def psi(c):
    return c * np.sqrt(np.pi / 2) * erfcx(c / np.sqrt(2))


def closed_white(s, invP0):
    """white cotangents, bulk concentrated: 1/P_eff = s + 2(1-s)/P0 - (s + (1-s)/P0) psi(sqrt((1-s)/s))"""
    if s == 0:
        return invP0
    return s + 2 * (1 - s) * invP0 - (s + (1 - s) * invP0) * psi(np.sqrt((1 - s) / s))


def roe_white(s, invP0):
    return s * s + (1 - s * s) * invP0


def closed_general(s, invP0, m3, gamma, P, deg=80):
    """cotangent d_p = sqrt(gamma) a + sqrt(1-gamma) eps_p (a shared by the row): 2-D Gauss-Hermite over (a, Z_eps)."""
    x, w = hermegauss(deg)
    w = w / w.sum()
    a, ze = np.meshgrid(x, x, indexing="ij")
    ww = np.outer(w, w)
    Z = np.sqrt(1 - gamma) * ze + np.sqrt(gamma * P) * a
    num = (s * s + 2 * s * (1 - s) * invP0) * Z ** 2 + (1 - s) ** 2 * ((1 - gamma) * invP0 + gamma * a * a * P * m3)
    den = s * Z ** 2 + (1 - s) * (1 - gamma + gamma * a * a * P * invP0)
    return float((ww * num / den).sum()), float((ww * num).sum() / (ww * den).sum())


def mc_quadratic(c, s, gamma, rng, draws=4000):
    """exact estimand for given token counts c (only c>0), Gaussian cotangents."""
    P = c.sum()
    rc = np.sqrt(c)
    ratios, nums, dens = [], [], []
    for _ in range(draws // 200):
        eps = rng.standard_normal((200, len(c)))
        a = rng.standard_normal((200, 1))
        D = np.sqrt(1 - gamma) * eps + np.sqrt(gamma) * a * rc
        z = D @ rc                                   # sum_p d_p
        MD = (1 - s) * c * D + s * z[:, None] * rc
        num = (MD ** 2).sum(1)
        den = (1 - s) * (c * D * D).sum(1) + s * z * z
        ratios.append(num / den / P)
        nums.append(num)
        dens.append(den)
    r = np.concatenate(ratios)
    return r.mean(), r.std() / np.sqrt(len(r)), np.concatenate(nums).mean() / np.concatenate(dens).mean() / P


rng = np.random.default_rng(0)
print(f"pi2 {pi2:.6f} pi3/pi2 {pi3/pi2:.5f}")
print("## A. exact estimand (MC over cotangents, one count draw) vs closed forms; P_eff and h=(pi/2)P_eff-1")
for P in (1024, 262144):
    c = rng.multinomial(P, p).astype(float)
    c = c[c > 0]
    invP0 = float((c ** 2).sum() / P ** 2)
    m3 = float((c ** 3).sum() / P ** 3)
    for gamma in (0.0, 0.0077):
        print(f"# P={P} in-batch 1/P0={invP0:.5f} (P0={1/invP0:.1f}) gamma={gamma}")
        print("   s     MC_exact(se)        closed_EoR  RoE_MC   RoE_form | P_exact  P_closed  P_roe  gap   h_exact")
        for s in (0.0, 0.01, 0.03, 0.1, 0.2, 0.31, 0.5, 0.64, 0.8, 0.97):
            m, se, roe = mc_quadratic(c, s, gamma, rng, draws=4000 if P == 1024 else 1000)
            if gamma == 0:
                cf, rf = closed_white(s, invP0), roe_white(s, invP0)
            else:
                cf, rf = closed_general(s, invP0, m3, gamma, P)
            print(f"  {s:.2f}  {m:.5f}({se:.5f})  {cf:.5f}    {roe:.5f}  {rf:.5f} | {1/m:7.2f}  {1/cf:7.2f}  {1/roe:7.2f}  {roe/m:.3f}  {np.pi/2/m-1:7.2f}")

print("## bound [proved, white Gaussian cotangents]: P_eff <= 1/(s(1-psi(sqrt((1-s)/s)))) ; RoE cap 1/s^2 ; signal side 1/s")
for s in (0.1, 0.2, 0.31, 0.5, 0.59, 0.64, 0.8, 0.97):
    U = 1 / (s * (1 - psi(np.sqrt((1 - s) / s))))
    print(f"  s={s:.2f}  P_eff<= {U:6.2f}  h<= {np.pi/2*U-1:6.2f}   1/s^2 {1/s**2:6.2f}   1/s {1/s:5.2f}")

print("## B. direct sign-matrix MC, n=512, P=1024, rows=96, 6 seeds; P_eff from A^2 = n<s>(1+(2/pi)(n-1)/P_eff)")
n, P, rows = 512, 1024, 96
for s in (0.0, 0.1, 0.31, 0.5, 0.8):
    est, pred, predroe = [], [], []
    for seed in range(6):
        r = np.random.default_rng(100 + seed)
        tok = r.choice(len(p), size=P, p=p)
        uniq, inv = np.unique(tok, return_inverse=True)
        E = r.standard_normal((len(uniq), n))
        e0 = r.standard_normal(n)
        X = np.sqrt(1 - s) * E[inv] + np.sqrt(s) * e0
        d = r.standard_normal((rows, P))
        U = np.sign(d @ X)
        A2 = ((U @ X.T) ** 2).mean()
        sbar = (X * X).mean()
        est.append((2 / np.pi) * (n - 1) / (A2 / (n * sbar) - 1))
        S = X @ X.T / n
        d2 = r.standard_normal((2000, P))
        Sd = d2 @ S
        R = (Sd * Sd).sum(1) / (Sd * d2).sum(1)
        pred.append(np.trace(S) / R.mean())
        predroe.append(np.trace(S) ** 2 / (S * S).sum())
    est, pred, predroe = map(np.array, (est, pred, predroe))
    c = np.bincount(inv).astype(float)
    print(f"  s={s:.2f}  sign-MC P_eff {est.mean():7.2f} ({est.std()/np.sqrt(6):.2f})   T1.1 exact {pred.mean():7.2f}   RoE {predroe.mean():7.2f}   closed {1/closed_white(s, (c**2).sum()/P**2):7.2f}")
