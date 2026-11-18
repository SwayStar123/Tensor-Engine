"""P131 referee: executed checks of the answer's proved claims on synthetic frozen models (numpy, float64, CPU).

Each check prints PASS/FAIL against a stated prediction; statistical checks carry a wrong-variant control that must
fire. Run: python synthetic.py  (about 2 minutes).
"""
import math
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import gamma

FAILS = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        FAILS.append(name)


def sym_fn(K, f):
    w, V = np.linalg.eigh(K)
    return (V * f(np.clip(w, 0, None))) @ V.T


# ---------------------------------------------------------------- S1: spectral identities (3), (8)/(9), D = H<h,e^{-2rhoHC}h>
def s1(rng):
    n, p = 60, 40
    A = rng.normal(size=(n, p)) / math.sqrt(n)          # empirical feature operator: (Aw)_i = phi_i.w / sqrt(n)
    e0 = rng.normal(size=n) / math.sqrt(n)
    K, C, h = A @ A.T, A.T @ A, A.T @ e0
    wK, VK = np.linalg.eigh(K)
    mu = 0.5 * (VK.T @ e0) ** 2                          # (1)/(4)
    wC, VC = np.linalg.eigh(C)
    om = (VC.T @ h) ** 2                                  # gradient-started measure
    # (3): on positive spectrum <h,E_C h> = 2 lambda mu
    pos = wK > 1e-10
    lhs = np.sort(om[wC > 1e-10] / wC[wC > 1e-10])
    rhs = np.sort(2 * mu[pos])
    check("S1 (3) gradient measure = 2*lambda*mu", np.allclose(np.sort(om[wC > 1e-10]), np.sort(2 * wK[pos] * mu[pos])),
          f"max dev {np.max(abs(np.sort(om[wC>1e-10]) - np.sort(2*wK[pos]*mu[pos]))):.2e}")
    tau = 0.03
    Q = np.sum(tau / (wK + tau) * mu)
    Q8 = 0.5 * (e0 @ e0 - h @ np.linalg.solve(C + tau * np.eye(p), h))
    check("S1 (8) resolvent identity", abs(Q - Q8) < 1e-12, f"{Q:.6e} vs {Q8:.6e}")
    H, rho = 50, 0.7
    D = 2 * H * np.sum(wK * np.exp(-2 * H * rho * wK) * mu)
    Dh = H * h @ sym_fn(C, lambda x: np.exp(-2 * rho * H * x)) @ h
    check("S1 D(rho) = H<h,exp(-2 rho H C)h>", abs(D - Dh) < 1e-12 * max(1, abs(D)), f"{D:.6e} vs {Dh:.6e}")


# ---------------------------------------------------------------- S2: frozen quadratic, D-root vs exact risk vs MC
def quad_model(rng, d=300, alpha=0.5, lam_min=1e-4, sigma2=1e-4, commute=False):
    lam = np.logspace(math.log10(lam_min), 0, d)
    U = np.linalg.qr(rng.normal(size=(d, d)))[0]
    K = (U * lam) @ U.T
    mu = 0.5 * lam ** alpha                               # mass per atom ~ lambda^alpha, log-uniform atoms
    e0 = U @ np.sqrt(2 * mu)
    if commute:
        Gam = sigma2 * K
    else:
        R = rng.normal(size=(d, d)) / math.sqrt(d)
        Gam = sigma2 * (R @ R.T + K)                     # does not commute with K
    return lam, U, K, e0, Gam


def risk27(rho, lam, U, e0, Gam, H, B):
    """(27) in K's eigenbasis; nu_j = (U^T Gam U)_jj."""
    mu = 0.5 * (U.T @ e0) ** 2
    nu = np.diag(U.T @ Gam @ U)
    f = (1 - rho * lam) ** 2
    bias = np.sum(f ** H * mu)
    geo = np.where(abs(1 - f) > 1e-14, (1 - f ** H) / np.where(abs(1 - f) > 1e-14, 1 - f, 1), H)
    return bias + rho ** 2 / (2 * B) * np.sum(geo * nu)


def risk22(rho, lam, U, e0, Gam, H, B):
    mu = 0.5 * (U.T @ e0) ** 2
    nu = np.diag(U.T @ Gam @ U)
    s = 2 * rho * H * lam
    return np.sum(np.exp(-s) * mu) + rho / (4 * B) * np.sum(-np.expm1(-s) / lam * nu)


def s2(rng):
    H, B = 400, 4
    lam, U, K, e0, Gam = quad_model(rng)
    s2_equilibrated(rng, H, B)
    # MC of the discrete recursion, non-commuting noise
    rho = 0.5
    L = np.linalg.cholesky(Gam + 1e-15 * np.eye(len(lam)))
    runs = 400
    E = np.repeat(e0[:, None], runs, 1)
    M = np.eye(len(lam)) - rho * K
    for _ in range(H):
        E = M @ E + rho / math.sqrt(B) * (L @ rng.normal(size=E.shape))
    mc = 0.5 * np.mean(np.sum(E ** 2, 0))
    se = 0.5 * np.std(np.sum(E ** 2, 0)) / math.sqrt(runs)
    ex = risk27(rho, lam, U, e0, Gam, H, B)
    check("S2 (27) exact discrete risk = MC (non-commuting Gamma)", abs(mc - ex) < 3 * se, f"MC {mc:.5f}±{se:.5f} vs (27) {ex:.5f}")
    # wrong variant: nu from diag(Gam) in the standard basis (ignores K's basis)
    nu_wrong = np.diag(Gam)
    mu = 0.5 * (U.T @ e0) ** 2
    f = (1 - rho * lam) ** 2
    wrong = np.sum(f ** H * mu) + rho ** 2 / (2 * B) * np.sum((1 - f ** H) / (1 - f) * nu_wrong)
    check("S2 control: nu taken in the wrong basis misses MC", abs(mc - wrong) > 3 * se, f"wrong {wrong:.5f}")
    # optimum: (6) root with b = 1/4 int nu/lambda vs argmin (22) vs argmin (27) vs (38) power law
    nu = np.diag(U.T @ Gam @ U)
    b = 0.25 * np.sum(nu / lam)
    q = b / B
    D = lambda r: 2 * H * np.sum(lam * np.exp(-2 * H * r * lam) * mu)
    r6 = brentq(lambda r: D(r) - q, 1e-6, 1.9)
    r22 = minimize_scalar(lambda r: risk22(r, lam, U, e0, Gam, H, B), bounds=(1e-4, 1.9), method="bounded", options={"xatol": 1e-7}).x
    r27 = minimize_scalar(lambda r: risk27(r, lam, U, e0, Gam, H, B), bounds=(1e-4, 1.9), method="bounded", options={"xatol": 1e-7}).x
    alpha, Mpl = 0.5, None
    # mu((0,x]) for log-uniform atoms with mass 0.5 lam^alpha: density per log10 = d/4; M x^alpha with M = 0.5*(d/4)/(alpha ln10)
    Mpl = 0.5 * (len(lam) / 4) / (alpha * math.log(10))
    r38 = (alpha * Mpl * gamma(alpha + 1) * B / (b * (2 * H) ** alpha)) ** (1 / (alpha + 1))
    # wrong variant: gradient-weighted measure omega = 2 lambda mu in D
    Dw = lambda r: 2 * H * np.sum(lam * np.exp(-2 * H * r * lam) * 2 * lam * mu)
    rw = brentq(lambda r: Dw(r) - q, 1e-9, 1.9) if Dw(1e-9) > q else 0.0
    print(f"      rho*: (6) root {r6:.4f} | argmin(22) {r22:.4f} | argmin(27) exact {r27:.4f} | (38) power law {r38:.4f} | wrong omega-weighted {rw:.4g}")
    check("S2 (38) power-law closed form = (6) root when mu is a power law (within 2%)", abs(math.log(r38 / r6)) < 0.02, f"{r38:.4f} vs {r6:.4f}")
    check("S2 (22) continuous = (27) discrete optimum within 2%", abs(math.log(r22 / r27)) < 0.02, "")
    # the answer's caveat (23)/(24): unequilibrated noise (nu/lambda mass below 1/(rho H)) makes the saturated root too small
    d24 = 1 / (4 * B) * np.sum((2 * r6 * H * lam - 1) * np.exp(-2 * r6 * H * lam) / lam * nu)
    check("S2 caveat (24): unequilibrated noise, (6) root below exact optimum, (24) sign predicts it", r6 < r27 and d24 < 0,
          f"(6)/(27) = {r6/r27:.3f}; (24) at root {d24:.3g} (<0: true slope below b/B)")
    check("S2 control: gradient-weighted measure is off by >2x", rw == 0 or abs(math.log(rw / r27)) > math.log(2), f"{rw:.4g}")
    # (23): saturated noise vs finite-horizon noise exact remainder
    rr = r6
    s = 2 * rr * H * lam
    noiseH = rr / (4 * B) * np.sum(-np.expm1(-s) / lam * nu)
    rem = rr / (4 * B) * np.sum(np.exp(-s) / lam * nu)
    check("S2 (23) remainder identity", abs(b * rr / B - noiseH - rem) < 1e-12, f"rem/noise {rem/noiseH:.3f}")
    return dict(r6=r6, r22=r22, r27=r27, r38=r38, rw=rw)


# ---------------------------------------------------------------- S3: (31) exact SGD moments vs MC; additive-noise model error
def kernel_data(rng, n, m, p=400, dx=6, noise=0.3):
    W = rng.normal(size=(dx, p))
    X = rng.normal(size=(n + m, dx))
    X[:, 0] *= np.where(rng.random(n + m) < 0.1, 4.0, 1.0)      # heavy-ish rows: heterogeneous k(x,x)
    Phi = np.cos(X @ W + rng.uniform(0, 2 * np.pi, p)) * math.sqrt(2.0 / p)
    ystar = np.sin(X[:, 0]) + 0.5 * X[:, 1] * X[:, 2]
    y = ystar + noise * rng.normal(size=n + m)
    return Phi, y


def moments31(eta, Ktr, Kev, r0, s0, H, B, n):
    """Exact second moments of (train residual r, eval residual s) under uniform with-replacement SGD; frozen features.
    Train block reduces to (31) with G = K/n, e = r/sqrt(n)."""
    Kc = np.vstack([Ktr, Kev])                       # (n+m) x n
    N = Kc.shape[0]
    z = np.concatenate([r0, s0])
    Q = np.outer(z, z)
    Mm = np.eye(N) - eta / n * np.hstack([Kc, np.zeros((N, N - n))])
    for _ in range(H):
        Qrr = Q[:n, :n]
        Q = Mm @ Q @ Mm.T + eta ** 2 / B * ((Kc * np.diag(Qrr)) @ Kc.T / n - Kc @ Qrr @ Kc.T / n ** 2)
    return 0.5 * np.trace(Q[:n, :n]) / n, 0.5 * np.trace(Q[n:, n:]) / (N - n)


def additive31(eta, Ktr, Kev, r0, s0, H, B, n):
    """Wrong-on-purpose: noise covariance frozen at init (state-independent, issue 2's additive approximation)."""
    Kc = np.vstack([Ktr, Kev])
    N = Kc.shape[0]
    z = np.concatenate([r0, s0])
    Q = np.outer(z, z)
    Mm = np.eye(N) - eta / n * np.hstack([Kc, np.zeros((N, N - n))])
    Sig = (Kc * r0 ** 2) @ Kc.T / n - np.outer(Kc @ r0, Kc @ r0) / n ** 2
    for _ in range(H):
        Q = Mm @ Q @ Mm.T + eta ** 2 / B * Sig
    return 0.5 * np.trace(Q[:n, :n]) / n, 0.5 * np.trace(Q[n:, n:]) / (N - n)


def sgd_mc(eta, Phi_tr, Phi_ev, y_tr, y_ev, H, B, runs, rng):
    n, p = Phi_tr.shape
    th = np.zeros((p, runs))
    for _ in range(H):
        idx = rng.integers(0, n, size=(B, runs))
        Pb = Phi_tr[idx]                                  # B x runs x p
        res = np.einsum("brp,pr->br", Pb, th) - y_tr[idx]
        th -= eta / B * np.einsum("brp,br->pr", Pb, res)
    rtr = Phi_tr @ th - y_tr[:, None]
    rev = Phi_ev @ th - y_ev[:, None]
    return 0.5 * np.mean(rtr ** 2, 0), 0.5 * np.mean(rev ** 2, 0)


def s2_equilibrated(rng, H, B):
    """Noise supported on lambda >= 30/(rho H): (23) remainder small, so (6) must match the exact discrete optimum."""
    d, alpha = 300, 0.5
    lam = np.logspace(-4, 0, d)
    mu = 0.5 * lam ** alpha
    D = lambda r: 2 * H * np.sum(lam * np.exp(-2 * H * r * lam) * mu)
    nu = np.where(lam > 0.05, 1.0, 0.0)
    nu *= D(0.2) * B / (0.25 * np.sum(nu / lam))          # level chosen so the root sits at rho = 0.2 (stable, 2 rho H lambda_n = 8)
    b = 0.25 * np.sum(nu / lam)
    r6 = brentq(lambda r: D(r) - b / B, 1e-6, 1.9)
    U, e0, Gam = np.eye(d), np.sqrt(2 * mu), np.diag(nu)
    r27 = minimize_scalar(lambda r: risk27(r, lam, U, e0, Gam, H, B), bounds=(1e-4, 1.9), method="bounded", options={"xatol": 1e-7}).x
    check("S2 equilibrated noise: (6) root = exact discrete optimum within 5%", abs(math.log(r6 / r27)) < 0.05,
          f"(6) {r6:.4f} vs (27) {r27:.4f}, rem bound e^(-2 rho H lambda_n) = {math.exp(-2*r6*H*0.05):.1e}")


def s3(rng):
    n, m, H, B = 120, 120, 60, 2
    Phi, y = kernel_data(rng, n, m)
    Ptr, Pev, ytr, yev = Phi[:n], Phi[n:], y[:n], y[n:]
    Ktr, Kev = Ptr @ Ptr.T, Pev @ Ptr.T
    r0, s0 = -ytr, -yev
    lmax = np.linalg.eigvalsh(Ktr).max()
    eta_big = 0.8 * n / lmax
    d_ex = moments31(eta_big, Ktr, Kev, r0, s0, H, B, n)[0]
    d_ad = additive31(eta_big, Ktr, Kev, r0, s0, H, B, n)[0]
    d_mc = sgd_mc(eta_big, Ptr, Pev, ytr, yev, H, B, 2000, rng)[0]
    check("S3 issue 2: at eta=0.8 n/lmax exact moments and MC diverge, additive-init-noise model stays finite",
          d_ex > 1e6 and np.median(d_mc) > 1e3 and d_ad < 10, f"exact {d_ex:.2e}, MC median {np.median(d_mc):.2e}, additive {d_ad:.3f}")
    eta = 0.1 * n / lmax
    ex_tr, ex_ev = moments31(eta, Ktr, Kev, r0, s0, H, B, n)
    mtr, mev = sgd_mc(eta, Ptr, Pev, ytr, yev, H, B, 4000, rng)
    se = mtr.std() / math.sqrt(len(mtr))
    check("S3 (31) exact train risk = MC SGD", abs(mtr.mean() - ex_tr) < 3 * se, f"MC {mtr.mean():.5f}±{se:.5f} vs (31) {ex_tr:.5f}")
    se2 = mev.std() / math.sqrt(len(mev))
    check("S3 (31)+held-out augmentation = MC SGD", abs(mev.mean() - ex_ev) < 3 * se2, f"MC {mev.mean():.5f}±{se2:.5f} vs {ex_ev:.5f}")
    ad_tr, _ = additive31(eta, Ktr, Kev, r0, s0, H, B, n)
    check("S3 control: init-frozen additive noise misses MC", abs(mtr.mean() - ad_tr) > 3 * se, f"additive {ad_tr:.5f}")
    # optimal rate: exact-moment vs additive model, on a grid (held-out risk)
    grid = n / lmax * 2.0 ** np.arange(-7, 0.01, 0.25)
    ex = [moments31(g, Ktr, Kev, r0, s0, H, B, n)[1] for g in grid]
    ad = [additive31(g, Ktr, Kev, r0, s0, H, B, n)[1] for g in grid]
    ex = np.where(np.isfinite(ex), ex, np.inf)
    ad = np.where(np.isfinite(ad), ad, np.inf)
    ge, ga = grid[int(np.argmin(ex))], grid[int(np.argmin(ad))]
    print(f"      held-out optimum eta*: exact moments {ge*lmax/n:.3f}, additive-init-noise {ga*lmax/n:.3f} (units n/lambda_max)")
    # MC at those two grid points to confirm the exact model ranks them right
    i = int(np.argmin(ex))
    mc = [sgd_mc(g, Ptr, Pev, ytr, yev, H, B, 1500, rng)[1].mean() for g in grid[max(0, i - 2): i + 3]]
    print("      MC held-out around exact optimum:", " ".join(f"{v:.4f}" for v in mc), "(exact:", " ".join(f"{v:.4f}" for v in ex[max(0, i-2): i+3]), ")")
    check("S3 MC argmin agrees with exact-moment argmin within one quarter-octave",
          abs(int(np.argmin(mc)) - min(2, i)) <= 1, f"MC argmin offset {int(np.argmin(mc)) - min(2, i)}")
    return dict(exact=ge * lmax / n, additive=ga * lmax / n)


def s3b(rng):
    """Counterexample (30): same C=1 and mu, optimum 1/(1+(1/p-1)/B) vs 1."""
    p, B, H = 0.2, 4, 5
    etas = np.linspace(0.05, 1.5, 291)
    out = []
    for eta in etas:
        a2 = np.where(rng.random((20000, B)) < p, 1 / p, 0.0).mean(1)      # batch-mean of a^2
        out.append(np.mean((1 - eta * a2) ** 2) ** H)
    pred = 1 / (1 + (1 / p - 1) / B)
    got = etas[int(np.argmin(out))]
    check("S3b counterexample (30): optimum 1/(1+(1/p-1)/B)", abs(got - pred) < 0.03, f"MC {got:.3f} vs {pred:.3f} (C=1 twin: 1)")


# ---------------------------------------------------------------- S4: overlapping groups; joint vs separate optima
def s4(rng):
    # exact 7.1: f = th1 + th2, Y in {0,2}: R(c1,c2) = 1/4 [1 + (2(c1+c2)-1)^2]
    c = np.linspace(0, 1, 101)
    R = lambda c1, c2: 0.5 * (1 + (c1 + c2 - 1) ** 2 + (c1 + c2) ** 2) - 0.5     # held-out excess, derived directly
    vals = np.array([[R(a, b) for b in c] for a in c])
    ans = np.array([[0.25 * (1 + (2 * (a + b) - 1) ** 2) for b in c] for a in c])
    check("S4 (7.1) excess risk formula", np.allclose(vals, ans), "")
    alone = c[int(np.argmin([R(a, 0) for a in c]))]
    check("S4 (7.1) alone optimum 1/2, both-at-alone gives c1+c2=1 (regret 1/4)", abs(alone - 0.5) < 1e-9 and abs(R(.5, .5) - R(.25, .25) - 0.25) < 1e-12)
    # kernel version: two groups of random features sharing half their directions; (31)-exact joint risk
    n, m, H, B = 100, 100, 40, 4
    Phi, y = kernel_data(rng, n, m, p=300)
    P1 = Phi[:, :200]
    P2 = Phi[:, 100:]                                     # overlap: features 100..199 in both groups
    Kt = [P[:n] @ P[:n].T for P in (P1, P2)]
    Ke = [P[n:] @ P[:n].T for P in (P1, P2)]
    r0, s0 = -y[:n], -y[n:]
    lm = max(np.linalg.eigvalsh(k).max() for k in Kt)
    grid = n / lm * 2.0 ** np.arange(-7, -0.99, 0.25)
    risk = lambda c1, c2: moments31(1.0, c1 * Kt[0] + c2 * Kt[1], c1 * Ke[0] + c2 * Ke[1], r0, s0, H, B, n)[1]
    al1 = grid[int(np.nanargmin([risk(g, 0) for g in grid]))]
    al2 = grid[int(np.nanargmin([risk(0, g) for g in grid]))]
    J = np.array([[risk(a, b) for b in grid] for a in grid])
    J = np.where(np.isfinite(J), J, np.inf)
    i, j = np.unravel_index(np.argmin(J), J.shape)
    sep = risk(al1, al2)
    print(f"      alone optima {al1*lm/n:.3f}, {al2*lm/n:.3f}; joint ({grid[i]*lm/n:.3f}, {grid[j]*lm/n:.3f}); risk separate {sep:.4f} vs joint {J[i,j]:.4f} vs init {0.5*np.mean(s0**2):.4f}")
    check("S4 separately computed optima applied together lose to the joint optimum", sep > J[i, j] * 1.02 or not np.isfinite(sep),
          f"regret {(sep - J[i,j]):.4f}")
    # global multiplier along the separate vector: joint along a ray recovers most of it
    ray = [risk(t * al1, t * al2) for t in 2.0 ** np.arange(-3, 0.01, 0.25)]
    t = 2.0 ** np.arange(-3, 0.01, 0.25)[int(np.nanargmin(ray))]
    print(f"      best global multiplier along the separate vector: {t:.3f} (risk {np.nanmin(ray):.4f})")


# ---------------------------------------------------------------- S5: Adam vs SGD response on a frozen linear model
def adam_run(lr, Phi_tr, y_tr, Phi_ev, y_ev, H, B, runs, rng, b1=0.9, b2=0.95, eps=1e-8, frozen_P=None):
    n, p = Phi_tr.shape
    th = np.zeros((p, runs))
    m1 = np.zeros_like(th)
    v = np.zeros_like(th)
    for t in range(1, H + 1):
        idx = rng.integers(0, n, size=(B, runs))
        Pb = Phi_tr[idx]
        res = np.einsum("brp,pr->br", Pb, th) - y_tr[idx]
        g = np.einsum("brp,br->pr", Pb, res) / B
        m1 = b1 * m1 + (1 - b1) * g
        if frozen_P is None:
            v = b2 * v + (1 - b2) * g * g
            th -= lr * (m1 / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
        else:
            th -= lr * (m1 / (1 - b1 ** t)) * frozen_P[:, None]
    return 0.5 * np.mean((Phi_ev @ th - y_ev[:, None]) ** 2, 0)


def s5(rng):
    # 9.1 exact
    O = np.array([[1, -1], [1, 1]]) / math.sqrt(2)
    e = np.array([1, 0.5])
    d1, d2 = np.sign(e), O @ np.sign(O.T @ e)
    check("S5 (9.1) sign directions (1,1) and (sqrt2,0)", np.allclose(d1, [1, 1]) and np.allclose(d2, [math.sqrt(2), 0]))
    # rotated parameterisation: same kernel, SGD identical, Adam different
    n, m, H, B = 150, 150, 150, 8
    Phi, y = kernel_data(rng, n, m, p=120)
    Phi = Phi @ np.linalg.svd(Phi[:n], full_matrices=False)[2].T     # coordinates = principal directions (heterogeneous scales)
    Orth = np.linalg.qr(rng.normal(size=(120, 120)))[0]
    res = {}
    grid = 2.0 ** np.arange(-9, -2.99, 0.5)
    for name, F in (("axis", Phi), ("rotated", Phi @ Orth)):
        Ptr, Pev = F[:n], F[n:]
        check(f"S5 kernel identical ({name})", np.allclose(Ptr @ Ptr.T, Phi[:n] @ Phi[:n].T))
        seed = 11
        ad = [adam_run(g, Ptr, y[:n], Pev, y[n:], H, B, 300, np.random.default_rng(seed)).mean() for g in grid]
        sg = [sgd_mc(g * 64, Ptr, Pev, y[:n], y[n:], H, B, 300, np.random.default_rng(seed))[1].mean() for g in grid]
        # frozen-preconditioner Adam linearisation: P_j = 1/sqrt(E g_j^2) at init (batch B), no second-moment tracking
        G = Ptr * (-y[:n])[:, None]                       # per-sample grads at theta=0
        v0 = (G.mean(0) ** 2) + G.var(0) / B
        fp = [adam_run(g, Ptr, y[:n], Pev, y[n:], H, B, 300, np.random.default_rng(seed), frozen_P=1 / np.sqrt(v0)).mean() for g in grid]
        res[name] = (ad, sg, fp)
        print(f"      {name}: Adam argmin lr {grid[int(np.nanargmin(ad))]:.4g}, frozen-P Adam {grid[int(np.nanargmin(fp))]:.4g}, SGD argmin {64*grid[int(np.nanargmin(sg))]:.4g}")
        print("        Adam curve", " ".join(f"{v:.4f}" for v in ad))
        print("        frozenP   ", " ".join(f"{v:.4f}" if np.isfinite(v) and v < 1e3 else "div" for v in fp))
    sa, sr = res["axis"][1], res["rotated"][1]
    check("S5 SGD curves identical under rotation (same seed)", np.allclose(sa, sr, rtol=1e-6, equal_nan=True))
    aa, ar = res["axis"][0], res["rotated"][0]
    rel = max(abs(a - b) / min(a, b) for a, b in zip(aa, ar))
    check("S5 Adam curves differ under rotation (kernel does not determine Adam)", rel > 0.05, f"max rel diff {rel:.3f}")
    return res


# ---------------------------------------------------------------- S6: remaining counterexamples and bounds
def s6(rng):
    R = lambda r: 1100 * math.exp(-r / 1000) + r * (1 - math.exp(-r))
    Rp = lambda r: 1 + (r - 1) * math.exp(-r) - 1.1 * math.exp(-r / 1000)
    lam, U = np.array([1 / 2000, 0.5]), np.eye(2)
    e0 = np.array([math.sqrt(2200), 0.0])
    Gam = np.diag([0.0, 2.0])
    ok = all(abs(risk22(r, lam, U, e0, Gam, 1, 1) - R(r)) < 1e-9 * R(r) for r in (0.5, 3, 50))
    signs = [np.sign(Rp(r)) for r in (0, 2, 10, 200)]
    check("S6 (5.4) R from (22) and signs -,+,-,+ (multimodal)", ok and signs == [-1, 1, -1, 1], str(signs))
    # 10.1 time ordering
    A = np.diag([1.0, 0])
    Bm = 0.5 * np.ones((2, 2))
    ex = lambda K, c: sym_fn(c * K, lambda x: np.exp(-x))
    for c in (0.3, 1.0, 2.5):
        s = math.exp(-c)
        e = np.array([1.0, 0])
        x1 = np.sum((ex(Bm, c) @ ex(A, c) @ e) ** 2)
        x2 = np.sum((ex(A, c) @ ex(Bm, c) @ e) ** 2)
        ok = abs(x1 - s * s * (1 + s * s) / 2) < 1e-12 and abs(x2 - (s * s * (1 + s) ** 2 + (1 - s) ** 2) / 4) < 1e-12 \
            and abs((x2 - x1) - (1 - s) ** 3 * (1 + s) / 4) < 1e-12
        check(f"S6 (10.1) time-ordering formulas c={c}", ok, f"{x1:.5f} {x2:.5f}")
    # 10.2 (44): optimum x_L/2 with x+Lx^p=1, exact one-step expectation
    for L, p in ((0, 3), (10, 3), (1e4, 5)):
        cs = np.linspace(1e-4, 0.6, 60001)
        x = 2 * cs + L * (2 * cs) ** p
        Rl = 0.25 * (1 + (x - 1) ** 2)
        xl = brentq(lambda z: z + L * z ** p - 1, 0, 1)
        check(f"S6 (44) L={L} p={p}: c*={cs[np.argmin(Rl)]:.4f} vs x_L/2={xl/2:.4f}, x_L<=L^-1/p",
              abs(cs[np.argmin(Rl)] - xl / 2) < 2e-5 and (L == 0 or xl <= L ** (-1 / p) + 1e-12))
    # 10.4: same first step, different second output
    c0, Aa, p = 0.4, 1e9, 7
    fA = lambda t: t
    fB = lambda t: t + Aa * t ** p * (t - c0) ** p
    dfB = lambda t: 1 + Aa * (p * t ** (p - 1) * (t - c0) ** p + p * t ** p * (t - c0) ** (p - 1))
    th1 = 0 - c0 * (fA(0) - 1) * 1                       # grad of (f-1)^2/2 at 0: (f-1) f' = -1
    ok = abs(th1 - c0) < 1e-15 and abs(dfB(0) - 1) < 1e-12 and abs(dfB(c0) - 1) < 1e-12
    th2A = th1 - c0 * (fA(th1) - 1) * 1
    th2B = th1 - c0 * (fB(th1) - 1) * dfB(th1)
    check("S6 (10.4) equal theta_2 = 2c0-c0^2, outputs differ", ok and abs(th2A - th2B) < 1e-12 and abs(th2A - (2*c0 - c0**2)) < 1e-12
          and abs(fB(th2B) - fA(th2A)) > 1, f"f_B-f_A at step 2 = {fB(th2B)-fA(th2A):.3g}")
    # (48) resolvent remainder bound, (49) Duhamel bound
    d = 30
    worst48 = worst49 = 0
    for _ in range(200):
        X = rng.normal(size=(d, d)); K0 = X @ X.T / d
        Y = rng.normal(size=(d, d)) * rng.uniform(0.01, 0.5); dK = Y @ Y.T / d
        e = rng.normal(size=d); z = rng.uniform(0.05, 1)
        R0 = np.linalg.inv(K0 + z * np.eye(d)); R1 = np.linalg.inv(K0 + dK + z * np.eye(d))
        err = 0.5 * e @ R1 @ e - 0.5 * e @ R0 @ e + 0.5 * (R0 @ e) @ dK @ (R0 @ e)
        worst48 = max(worst48, abs(err) / (e @ e * np.linalg.norm(dK, 2) ** 2 / (2 * z ** 3)))
        c, Hh, steps = rng.uniform(0.1, 2), 1.0, 200
        U = np.eye(d)
        dc = 0
        for k in range(steps):
            Kt = K0 + (k / steps) * dK
            U = sym_fn(c * Hh / steps * Kt, lambda x: np.exp(-x)) @ U
            dc += c * Hh / steps * np.linalg.norm(Kt - K0, 2)
        V = sym_fn(c * Hh * K0, lambda x: np.exp(-x))
        lhs = abs(0.5 * np.sum((U @ e) ** 2) - 0.5 * np.sum((V @ e) ** 2))
        worst49 = max(worst49, lhs / (e @ e * dc))
    check("S6 (48) resolvent remainder <= bound (200 draws)", worst48 <= 1, f"max ratio {worst48:.3f}")
    check("S6 (49) |R-R0| <= |e0|^2 d_c (200 draws, piecewise-constant path)", worst49 <= 1, f"max ratio {worst49:.3f}")
    # (11) sample bound for D: violation frequency at delta = 0.1
    p, Lam, Rr, H, rho = 20, 1.0, 1.0, 10, 0.3
    W = rng.normal(size=(p, 3))
    def draw(k):
        X = rng.normal(size=(k, 3))
        ph = np.cos(X @ W.T) / math.sqrt(p)              # |phi|^2 <= 1
        e = np.clip(np.sin(X[:, 0]) + 0.3 * rng.normal(size=k), -1, 1)
        return ph, e
    ph, e = draw(400000)
    C, h = ph.T @ ph / len(e), ph.T @ e / len(e)
    Dpop = H * h @ sym_fn(C, lambda x: np.exp(-2 * rho * H * x)) @ h
    n, dl = 200, 0.1
    qd = 1 + math.sqrt(2 * math.log(3 / dl))
    bound = H * Lam * Rr ** 2 * qd / math.sqrt(n) * (2 + 2 * rho * H * Lam)
    errs = []
    for _ in range(300):
        ph, e = draw(n)
        Ch, hh = ph.T @ ph / n, ph.T @ e / n
        errs.append(abs(H * hh @ sym_fn(Ch, lambda x: np.exp(-2 * rho * H * x)) @ hh - Dpop))
    errs = np.array(errs)
    check("S6 (11) |D^-D| <= bound in >= 90% of draws", np.mean(errs <= bound) >= 0.9,
          f"q90 err {np.quantile(errs, .9):.3g} vs bound {bound:.3g} (conservative by {bound/np.quantile(errs,.9):.0f}x)")
    # (35) stationary additive noise with preconditioner (discrete, small rate)
    d = 20
    X = rng.normal(size=(d, d)); Cq = X @ X.T / d
    Y = rng.normal(size=(d, d)); Sig = Y @ Y.T / d
    P = np.diag(np.repeat([0.02, 0.005], d // 2))
    M = np.eye(d) - P @ Cq
    Q = np.zeros((d, d))
    for _ in range(20000):
        Q = M @ Q @ M.T + P @ Sig @ P / 4
    lhs, rhs = 0.5 * np.trace(Cq @ Q), np.trace(P @ Sig) / (4 * 4)
    check("S6 (35) stationary 1/2 tr(CQ) = tr(P Sigma)/(4B) (continuous-time; discrete within 5%)", abs(lhs / rhs - 1) < 0.05, f"{lhs:.5g} vs {rhs:.5g}")


def main():
    rng = np.random.default_rng(0)
    print("== S1 spectral identities"); s1(rng)
    print("== S2 frozen quadratic optimum"); s2(rng)
    print("== S3 SGD moments (31) and additive-noise error"); s3(rng); s3b(rng)
    print("== S4 overlapping groups"); s4(rng)
    print("== S5 Adam vs SGD"); s5(rng)
    print("== S6 counterexamples and bounds"); s6(rng)
    print(f"FAIL count: {len(FAILS)}", FAILS)


if __name__ == "__main__":
    main()
